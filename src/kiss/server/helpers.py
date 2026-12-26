# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Helper utilities for Sorcar agent backends (autocomplete, model info, media dir)."""

from __future__ import annotations

import errno
import functools
import os
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

from kiss import apps
from kiss.core import singularity
from kiss.core.models.model_info import _OPENAI_PREFIXES

# The web app's static files (``kiss/webapp/media``), served by the web
# server and read by the standalone launcher for the app icon.
MEDIA_DIR = Path(__file__).resolve().parent.parent / "webapp" / "media"


def media_dirs() -> list[Path]:
    """Return the folders the web app's files are in: the released one first.

    The folders of the apps of the Apps panel (:mod:`kiss.apps`) follow
    it.  An installation with private features
    (:mod:`kiss.core.singularity`) has one folder more, of the files of
    those features.
    """
    folders = [MEDIA_DIR, *apps.media_folders()]
    private = singularity.module("webapp")
    return folders if private is None else [*folders, private.MEDIA]


def media_file(name: str) -> Path:
    """Return where the web app's file *name* is.

    Args:
        name: The file's path under a folder of :func:`media_dirs`.

    Returns:
        The file in the first folder that has it; where neither has it
        (and no update has moved a folder away: :func:`media_looks`),
        its path in the released folder, which is then no file.
    """
    for _ in media_looks():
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


_GENERATION_TRIES = 10
"""How often :func:`media_looks` has the web app's files looked at while an update replaces them."""
_GENERATION_PAUSE_SECONDS = 0.02
"""The pause between two of those looks: the renames of an update take far less."""
_Stamp = tuple[int, int, int, int] | None
_left_behind: list[_Stamp] | None = None
"""The folders (:func:`_stamp`) that the looks of :func:`media_looks` last waited for in vain."""


def _stamp(path: Path) -> _Stamp:
    """Return what tells the file or folder at *path* from one that takes its place.

    Its device, inode, size and time of change; ``None`` where there is none.
    """
    try:
        found = os.stat(path)
    except OSError:
        return None
    return (found.st_dev, found.st_ino, found.st_size, found.st_mtime_ns)


def media_looks(files: Sequence[Path] = ()) -> Iterator[None]:
    """Yield once for every look at the web app's files that is due: again while an update runs.

    An update moves new folders into their places under a running
    daemon (``copy_app_files`` of install.sh): the private package goes
    away first and its successor comes last, so a folder is missing for
    as long as the update is between two generations of the app, and
    what a look finds, or does not find, meanwhile is of neither.  A
    look counts when the folders were all there before it and they,
    and *files*, are the same after it.  Otherwise the caller looks
    again after a pause, a bounded number of times, and its last look
    counts: a daemon whose private package went for good, in an update
    to an app without one, answers as a daemon without the package,
    and waits for those folders only once.  A last look during which
    one of *files* or a folder changed does not count: what it put
    together is of two generations.

    A caller that found the file it looked for needs no second look
    and leaves the loop.

    Args:
        files: The files that the look puts together: it is repeated
            when one of them was replaced meanwhile, in the folder it
            is in.

    Raises:
        FileNotFoundError: *files* were named and still changed during
            the last look: there is nothing of one generation to read.
    """
    global _left_behind
    private = singularity.module("webapp")
    folders = [MEDIA_DIR] if private is None else [MEDIA_DIR, private.MEDIA, private.FRAGMENTS]
    changed = False
    for _ in range(_GENERATION_TRIES):
        before = [_stamp(path) for path in (*folders, *files)]
        yield
        there = before[: len(folders)]
        changed = before != [_stamp(path) for path in (*folders, *files)]
        if not changed and (None not in there or there == _left_behind):
            return
        time.sleep(_GENERATION_PAUSE_SECONDS)
    _left_behind = [_stamp(folder) for folder in folders]
    if files and changed:
        raise FileNotFoundError(
            errno.ENOENT, "the web app's files changed at every look", str(files[0]),
        )


def read_media(name: str, path: Path) -> bytes:
    """Return the released file *name*, read from *path*, as a page is to get it.

    The file and its private parts are two reads, and an update may
    replace the app, or either file, between them: the file of one
    generation with the parts of the other is a script that no page can
    run, or one that names a part there is none of.  So what was read
    counts only when the folders and both files were the same before
    and after (:func:`media_looks`); otherwise it is read again.

    Raises:
        OSError: There is no such file, it cannot be read, or it was
            replaced during every read.
        KeyError: The file names a private part that there is none of.
    """
    private = singularity.module("webapp")
    outcome: bytes | OSError | KeyError = b""
    for _ in media_looks([path] if private is None else [path, private.FRAGMENTS / name]):
        try:
            outcome = filled_media(name, path.read_bytes())
        except (OSError, KeyError) as failed:
            outcome = failed
    if isinstance(outcome, bytes):
        return outcome
    raise outcome


def media_bytes(name: str) -> bytes:
    """Return the content of the web app's file *name* as a page is to get it.

    Raises:
        OSError: There is no such file, or it cannot be read.
    """
    return read_media(name, media_file(name))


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


@functools.lru_cache(maxsize=4096)
def model_vendor(name: str) -> tuple[str, int]:
    """Return (vendor_display_name, sort_order) for a model name.

    The name alone decides, so the answers are kept: a model list asks
    twice for each of its several hundred names.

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
