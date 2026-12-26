# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Load and prefix-match user "Inject instruction" tricks.

The "Inject instruction" panel and the ghost-text fast-complete
suggestions both consume a single ordered list of trick strings
returned by :func:`read_tricks_data`, built from two sources:

1. ``$KISS_HOME/MY_INJECTION.md`` — user-curated tricks.  Auto-seeded on
   first read with the default starter

       ## Trick

       Write end-to-end 100% coverage tests for the feature first.  Then implement the feature.

   so a fresh install always shows at least one user-editable trick.
   Never overwritten once it exists — user edits survive every read.

2. The bundled ``src/kiss/INJECTIONS.md`` shipped with the package.
   Read **directly from the package**; no copy is ever written into
   the brand home (``$KISS_HOME``).  This way every package upgrade automatically
   delivers the latest bundled tricks without clobbering the user's
   curated list.

Order matters — user-curated tricks come first so a user who adds
their own trick at the top of MY_INJECTION.md sees it before the
bundled defaults in both the panel and ghost-text suggestions.

The bundled-file path can be overridden via the ``KISS_INJECTIONS_PATH``
environment variable, which the test suite uses to pin a known set of
bundled tricks for assertions.
"""

from __future__ import annotations

import os
import re
from contextlib import ExitStack
from pathlib import Path
from typing import TypedDict

from kiss.core import guest, user_context
from kiss.core.brand import HOME_DIR
from kiss.core.config import kiss_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.utils import (
    atomic_write_text,
    read_text_waiting_for_writer,
    seed_file_atomically,
)

_SENTENCE_BOUNDARY = re.compile(r"[.!?]\s+")

# CommonMark §2.4 backslash escapes: only ASCII punctuation may be
# escaped; a backslash before anything else is literal text.
_MARKDOWN_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!<>|~\"'$%&,/:;=?@^])")
# The inverse for writing: a backslash that *would* be read as an
# escape is doubled so the body round-trips through the parser above.
_MARKDOWN_ESCAPABLE_BACKSLASH = re.compile(
    r"\\(?=[\\`*_{}\[\]()#+\-.!<>|~\"'$%&,/:;=?@^])"
)
# A bare ``##`` that ends the file without a newline is text to the reader
# (``^##\s+`` needs the whitespace) but a heading once a rewrite puts a
# newline behind it; spelled ``\##`` it stays the text it was.
_UNTERMINATED_BARE_HEADING = re.compile(r"^##\Z", re.MULTILINE)
# The most seconds an add, edit or delete waits for the lock on the
# sidecar ``MY_INJECTION.lock`` that serialises their read-check-rewrite.
# The daemon runs client commands on a thread pool and every process
# sharing the brand home (a second daemon) rewrites the same file: two
# that read the same text would both pass the duplicate check, and the
# later rewrite would drop the earlier one's change.
_LOCK_TIMEOUT_S = 5.0

MY_INJECTION_DEFAULT_BODY = (
    "Write end-to-end 100% coverage tests for the feature first."
    "  Then implement the feature."
)


def _section_text(body: str) -> str:
    """Return *body* as a stored ``## Trick`` section (no trailing newline).

    Backslashes the reader (:func:`_parse_trick_sections`) would strip
    are doubled, so the body round-trips through the parser.
    """
    return "## Trick\n\n" + _MARKDOWN_ESCAPABLE_BACKSLASH.sub(r"\\\\", body)


DEFAULT_MY_INJECTION = _section_text(MY_INJECTION_DEFAULT_BODY) + "\n"


class TricksData(TypedDict):
    """The Inject promptlet list and how many leading entries the user owns."""

    tricks: list[str]
    userCount: int


def _parse_trick_sections(text: str) -> list[str]:
    """Return the body of every ``## Trick`` section in *text*.

    Bodies are trimmed and backslash-unescaped (``mdformat`` writes
    ``<<x>>`` as ``\\<<x>>`` and ``snake_case`` as ``snake\\_case``;
    the trick the author wrote is what every surface must show);
    empty bodies are skipped.  The panel and the daemon's ghost-text
    ``trick`` completions both read through this parser, so they
    offer the same text.
    """
    tricks: list[str] = []
    sections = re.split(r"^##\s+", text, flags=re.MULTILINE)
    for section in sections[1:]:
        lines = section.splitlines()
        if not lines or lines[0].strip() != "Trick":
            continue
        body = _MARKDOWN_ESCAPE.sub(r"\1", "\n".join(lines[1:]).strip())
        if body:
            tricks.append(body)
    return tricks


def _canonical_body(text: str) -> str:
    """Return *text* as the body :func:`_parse_trick_sections` lists once it is stored.

    Trimmed, with every line break the reader turns into LF spelled LF:
    CRLF, a lone CR (the file is read with universal newlines) and the
    other breaks of ``str.splitlines`` (form feed, U+2028, ...).  What a
    client sent then equals what the panel shows, and a ``##`` line
    behind any of them is one :func:`_reject_new_body` sees.
    """
    return "\n".join(text.splitlines()).strip()


def _ensure_my_injection() -> Path | None:
    """Return ``$KISS_HOME/MY_INJECTION.md``, seeded with :data:`DEFAULT_MY_INJECTION` if absent.

    The seed is :func:`kiss.core.utils.seed_file_atomically`: atomic and
    non-clobbering, so a concurrent reader (the autocomplete worker
    calling :func:`read_tricks_data` while a command-handler thread seeds
    the file) never observes an empty or partially written file, and
    an existing file always wins.

    A guest's file is in the guest's store, and is seeded only while
    that store is held open (:func:`kiss.core.guest.store_open`): the
    ``ready`` of a page reads the promptlets without a hold, also for
    a guest whose files are sealed or wait for their user key, and
    would make a folder with the default file beside the sealed store.

    Returns:
        The path when the file exists or was just created; ``None``
        when the brand home (``$KISS_HOME``) is not writable (read-only FS, missing
        ``HOME``, a guest's store that is closed) so callers can skip silently.
    """
    user_path = kiss_home() / "MY_INJECTION.md"
    ctx = user_context.current()
    try:
        with guest.store_open(None if ctx is None else ctx.store):
            seed_file_atomically(user_path, DEFAULT_MY_INJECTION)
    except OSError:
        return None
    return user_path


def _read_my_injection_tricks() -> list[str]:
    """Return the user-curated tricks from ``$KISS_HOME/MY_INJECTION.md``.

    Auto-seeds the file with :data:`DEFAULT_MY_INJECTION` on first read.
    Returns an empty list when the brand home (``$KISS_HOME``) is not writable (so the
    seed cannot be written) or when the file is unreadable / corrupt.
    """
    try:
        _, text = _read_my_injection("read")
    except _TrickError:
        return []
    return _parse_trick_sections(text)


def _bundled_injections_path() -> Path:
    """Return the path to the bundled ``src/kiss/INJECTIONS.md``.

    Honours the ``KISS_INJECTIONS_PATH`` env override (used by the test
    suite to pin a deterministic set of bundled tricks), falling back
    to the file shipped inside the package.
    """
    override = os.environ.get("KISS_INJECTIONS_PATH")
    if override:
        return Path(override)
    return Path(__file__).parent.parent / "INJECTIONS.md"


def _read_bundled_tricks() -> list[str]:
    """Return the tricks shipped in the bundled ``src/kiss/INJECTIONS.md``.

    Read directly from the package — no copy into the brand home (``$KISS_HOME``) ever
    happens.  Returns an empty list if the file is missing or
    unreadable (graceful degradation).
    """
    path = _bundled_injections_path()
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    return _parse_trick_sections(text)


def read_tricks_data() -> TricksData:
    """Return the Inject promptlet list plus how many entries the user owns.

    The list is built by concatenating, in order:

    1. ``$KISS_HOME/MY_INJECTION.md`` (user-curated, auto-seeded with the
       default test-first trick on first read).
    2. The bundled ``src/kiss/INJECTIONS.md`` (read directly from the
       package; never copied into the brand home (``$KISS_HOME``)).

    ``userCount`` is the length of the first part: the panel shows a
    delete button only on those leading rows, since only the user
    file can be edited.  Empty list if both files are unavailable so a
    deployment without either still degrades gracefully (no tricks
    rendered, no ghost suggestions).

    Returns:
        ``{"tricks": [...], "userCount": n}`` — the ordered trick
        strings (MY_INJECTION first then bundled) and the number of
        leading MY_INJECTION entries.  The shape of the ``tricksData``
        event and of the page's ``window.__TRICKS__`` /
        ``window.__MY_TRICKS_COUNT__`` globals.
    """
    user = _read_my_injection_tricks()
    return {"tricks": user + _read_bundled_tricks(), "userCount": len(user)}


class _TrickError(Exception):
    """User-facing refusal of a ``MY_INJECTION.md`` edit; ``str(e)`` is the message."""


def _read_my_injection(verb: str, held: ExitStack | None = None) -> tuple[Path, str]:
    """Seed ``$KISS_HOME/MY_INJECTION.md`` if missing and return ``(path, text)``.

    The shared prologue of the reader and of the add/delete/edit
    helpers.  The helpers pass *held*: the lock (see
    :data:`_LOCK_TIMEOUT_S`) is taken after the seed, which is atomic
    by itself, and stays in *held* until the caller's rewrite is done.
    Raises :class:`_TrickError` when the brand home is not writable
    (the message says the caller could not *verb* the file), when the
    file cannot be read, or when it is not UTF-8 text, and
    ``TimeoutError`` (an ``OSError``, as from a failed write) when
    another process kept the lock.
    """
    user_path = _ensure_my_injection()
    if user_path is None:
        raise _TrickError(f"Could not {verb} ~/{HOME_DIR}/MY_INJECTION.md")
    if held is not None:
        held.enter_context(
            exclusive_file_lock(user_path.with_suffix(".lock"), timeout=_LOCK_TIMEOUT_S)
        )
    try:
        # A pipe the user put there is refused unopened: it would never return.
        return user_path, read_text_waiting_for_writer(user_path, regular_only=True)
    except OSError:
        raise _TrickError(f"Could not read ~/{HOME_DIR}/MY_INJECTION.md") from None
    except UnicodeDecodeError:
        raise _TrickError(f"~/{HOME_DIR}/MY_INJECTION.md is not UTF-8 text") from None


def _keep_last_body(text: str) -> str:
    """Return *text* as a rewrite may put a newline behind it.

    A bare ``##`` that ends *text* without a newline is the last line of
    its last section, and a heading once a newline follows it.  In a
    ``## Trick`` section it is spelled ``\\##``
    (:data:`_UNTERMINATED_BARE_HEADING`): the promptlet stays the one the
    panel shows.  Any other text comes back as it is.
    """
    sections = _split_sections(text)[1]
    if not sections or not _parse_trick_sections(sections[-1]):
        return text
    return _UNTERMINATED_BARE_HEADING.sub(r"\\##", text)


def delete_my_injection_trick(text: str) -> str | None:
    """Remove the ``## Trick`` section(s) whose body is *text* from ``$KISS_HOME/MY_INJECTION.md``.

    Services the delete button of the Inject promptlet panel.  Every
    section whose parsed body (trimmed, backslash-unescaped — what the
    panel shows) equals *text* is dropped; everything else in the file
    (text before the first ``##`` heading, other ``##`` sections in
    their original order and spelling) is kept, ending in a single
    newline (an empty file when nothing is left, so the starter
    promptlet is not re-seeded behind the user's back); the rewrite
    goes through text mode, so CRLF line endings come out as LF.  The
    file is rewritten in place under the same cross-process lock as
    :func:`append_my_injection_trick`, so a concurrent add from another
    window is never lost.

    Args:
        text: The promptlet body as shown in the panel.  Surrounding
            whitespace is trimmed and every line break is read as LF
            (:func:`_canonical_body`).

    Returns:
        ``None`` on success, else a user-facing error message: an
        unreadable or missing file, a file that is not UTF-8 text, or
        a body that is not in the file (already deleted from another
        window, or a bundled promptlet).  ``OSError`` from the write
        propagates to the caller.
    """
    body = _canonical_body(text)
    with ExitStack() as held:
        try:
            user_path, existing = _read_my_injection("read", held)
        except _TrickError as e:
            return str(e)
        preamble, sections = _split_sections(existing)
        kept = [preamble]
        removed = 0
        for section in sections:
            if _parse_trick_sections(section) == [body]:
                removed += 1
            else:
                kept.append(section)
        if removed == 0:
            return f"That promptlet is not in ~/{HOME_DIR}/MY_INJECTION.md"
        # Trailing blank lines belonged to the dropped section's spacing;
        # one newline keeps add/delete cycles from growing the file.
        rest = _keep_last_body("".join(kept))
        rest = rest.rstrip("\n") + "\n" if rest.strip() else ""
        # Atomic: readers (panel, completions, bootstrap) take no lock
        # and must never observe a truncated file.
        atomic_write_text(user_path, rest)
    return None


def _split_sections(text: str) -> tuple[str, list[str]]:
    """Split *text* into what precedes the first ``##`` heading and its ``##`` sections.

    Each section runs from its heading line to the start of the next
    heading (or the end of the file), so ``preamble + "".join(sections)``
    is *text* itself.

    Returns:
        ``(preamble, sections)``; ``(text, [])`` when there is no heading.
    """
    starts = [m.start() for m in re.finditer(r"^##\s+", text, re.MULTILINE)]
    if not starts:
        return text, []
    ends = starts[1:] + [len(text)]
    return text[: starts[0]], [text[s:e] for s, e in zip(starts, ends, strict=True)]


def _reject_new_body(body: str) -> str | None:
    """Return why *body* cannot be stored as a ``## Trick`` section, or ``None``."""
    if not body:
        return "Promptlet must not be empty"
    # The lines the reader splits sections at (``^##\s+``, which takes the
    # newline after a bare ``##`` too), the trimmed body's last one included.
    if re.search(r"^##(\s|$)", body, flags=re.MULTILINE):
        return "Promptlet must not contain a line starting with '## '"
    return None


def edit_my_injection_trick(text: str, new_text: str) -> str | None:
    """Rewrite the ``## Trick`` section *text* of ``$KISS_HOME/MY_INJECTION.md`` as *new_text*.

    Services the edit (pencil) button of the Inject promptlet panel.
    The first section whose parsed body (trimmed, backslash-unescaped —
    what the panel shows) equals *text* has its body rewritten in
    place, so the promptlet keeps its position in the list; the rest of
    the file (preamble, other sections, the section's own trailing
    blank lines) is kept byte for byte, except that the rewrite goes
    through text mode, so CRLF line endings come out as LF.  The new
    body is stored Markdown-escaped like :func:`append_my_injection_trick`
    stores an added one.  The read-check-write runs under the same
    cross-process lock as the add and delete helpers.

    Args:
        text: The promptlet body as shown in the panel (trimmed, line
            breaks read as LF, like :func:`delete_my_injection_trick`).
        new_text: The replacement body, trimmed and read the same way.

    Returns:
        ``None`` on success (also when *new_text* equals *text*, which
        leaves the file untouched), else a user-facing error message: an
        empty new body, a new body that would itself start a ``##``
        section, a new body already stored as another promptlet of the
        file, an unreadable or missing file, a file that is not UTF-8
        text, or a body that is not in the file.  ``OSError`` from the
        write propagates to the caller.
    """
    body = _canonical_body(text)
    new_body = _canonical_body(new_text)
    if (error := _reject_new_body(new_body)) is not None:
        return error
    with ExitStack() as held:
        try:
            user_path, existing = _read_my_injection("read", held)
        except _TrickError as e:
            return str(e)
        preamble, sections = _split_sections(existing)
        bodies = [_parse_trick_sections(s) for s in sections]
        if [body] not in bodies:
            return f"That promptlet is not in ~/{HOME_DIR}/MY_INJECTION.md"
        if new_body == body:
            return None
        if [new_body] in bodies:
            return f"That promptlet is already in ~/{HOME_DIR}/MY_INJECTION.md"
        index = bodies.index([body])
        old = sections[index]
        # Keep the section's own spacing (usually one blank line) so the
        # file's layout survives the edit.
        trailing = "\n" * max(1, old[len(old.rstrip("\r\n")) :].count("\n"))
        sections[index] = _section_text(new_body) + trailing
        atomic_write_text(user_path, preamble + "".join(sections))
    return None


def append_my_injection_trick(text: str) -> str | None:
    """Append *text* as a new ``## Trick`` section of ``$KISS_HOME/MY_INJECTION.md``.

    Services the "Add" button of the Inject promptlet panel.  The file
    is seeded first when missing (so the user's default trick is never
    lost), then the new section is appended after the existing ones —
    the panel and the ghost-text completions list it in file order.

    The body is stored Markdown-escaped (backslashes that the reader
    would strip are doubled), so the panel shows exactly what the user
    typed after the reload.  The whole read-check-append runs under a
    cross-process lock: commands from different windows execute
    concurrently on the daemon's thread pool, and so do other daemons.

    Args:
        text: The promptlet body.  Surrounding whitespace is trimmed
            and every line break is stored as LF (:func:`_canonical_body`).

    Returns:
        ``None`` on success, else a user-facing error message: an
        empty body, a body that would itself start a new ``##``
        section (which the parser would split), a duplicate of a
        trick already in the file, an unwritable brand home, or a
        file that cannot be read or is not UTF-8 text.  ``OSError``
        from the write propagates to the caller.
    """
    body = _canonical_body(text)
    if (error := _reject_new_body(body)) is not None:
        return error
    with ExitStack() as held:
        try:
            user_path, existing = _read_my_injection("write", held)
        except _TrickError as e:
            return str(e)
        if body in _parse_trick_sections(existing):
            return f"That promptlet is already in ~/{HOME_DIR}/MY_INJECTION.md"
        separator = "" if existing == "" or existing.endswith("\n") else "\n"
        # Atomic like the delete and edit rewrites: readers (panel,
        # completions, bootstrap) take no lock and must never observe
        # a cut body.
        kept = _keep_last_body(existing)
        atomic_write_text(user_path, kept + separator + "\n" + _section_text(body) + "\n")
    return None


def current_sentence_partial(query: str) -> str:
    """Return the partial of *query* that lies at the current sentence start.

    The partial is everything after the *last* sentence-ending
    punctuation (``.``, ``?``, ``!``) followed by whitespace.  Leading
    whitespace at the very start of *query* is also trimmed so a user
    typing ``"  Reproduce"`` is still treated as being at the start of
    the first sentence.

    Args:
        query: The full input string from the chat textarea.

    Returns:
        Substring of *query* starting at the current sentence boundary.
        Empty string when *query* itself is empty.

    Examples:
        >>> current_sentence_partial("Reproduce the issue")
        'Reproduce the issue'
        >>> current_sentence_partial("Hello. Reproduce")
        'Reproduce'
        >>> current_sentence_partial("What is it? Use")
        'Use'
        >>> current_sentence_partial("Done.\\nReproduce")
        'Reproduce'
        >>> current_sentence_partial("  Reproduce")
        'Reproduce'
    """
    if not query:
        return ""
    last_boundary_end = 0
    for m in _SENTENCE_BOUNDARY.finditer(query):
        last_boundary_end = m.end()
    partial = query[last_boundary_end:]
    if last_boundary_end == 0:
        partial = partial.lstrip()
    return partial


def prefix_match_tricks(query: str) -> list[str]:
    """Return every trick whose prefix matches *query*'s current-sentence start.

    Identifies the partial currently being typed *at the start of the
    most recent sentence* (see :func:`current_sentence_partial`) and
    returns every trick whose case-sensitive prefix equals that
    partial.  Mirrors :func:`_prefix_match_tasks`'s case-sensitivity
    AND its "return up to N alternatives" contract so a dropdown menu
    can offer the user a choice when several tricks share a prefix
    (e.g. the bundled INJECTIONS.md ships two ``Reproduce the issue
    by writing …`` tricks — one for integration tests, one for
    end-to-end tests).

    Tricks are returned in file order (MY_INJECTION.md first, then
    bundled); deduplication handles the case where an editor
    inadvertently duplicates a trick.

    Args:
        query: The full input string from the chat textarea.

    Returns:
        Ordered list of full trick strings that the partial prefixes,
        empty when no trick matches (or the partial is too short, or
        the tricks files are unavailable).
    """
    partial = current_sentence_partial(query)
    # The same threshold ``_AutocompleteMixin._complete`` uses for ghost
    # text, so a single keystroke at the start of a sentence does not
    # pop suggestions.
    if len(partial) < 2:
        return []
    return [
        trick
        for trick in dict.fromkeys(read_tricks_data()["tricks"])
        if trick.startswith(partial) and len(trick) > len(partial)
    ]
