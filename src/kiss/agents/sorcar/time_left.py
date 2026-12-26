# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The time-left sentence of a task estimate: found in an answer, and written.

The finish-time predictor (the ``/eta`` SEA,
:mod:`kiss.agents.seas.eta.eta_sea`) ends its answer with one sentence
of a fixed form::

    Time left: 9-41 min, most likely 19 min (uncorrected estimate 8-20 min, most likely 12 min).

The first three numbers are the estimate the user is shown; the
bracket echoes what the answering agent itself said before the SEA
corrected it with the outcomes of earlier tasks.  An answer written
before the correction existed holds the agent's numbers alone, and an
agent that cannot tell writes ``Time left: unknown.``.

Three readers share this module, so that they agree on what the
sentence says: the task-info panel (:mod:`kiss.server.task_update`
cuts the sentence out of the text it shows and counts down to the
finish), the SEA (it reads the agent's sentence and writes the
corrected one) and the observation miner
(:mod:`kiss.agents.sorcar.eta_observations` reads both estimates back
from the stored answers to score them against the real finish).
:func:`split` reads the sentence; :func:`restate` writes the corrected
one in the place of the agent's.
"""

from __future__ import annotations

import html
import math
import re
from typing import NamedTuple

# The time-left sentence is looked for in a copy of the answer of the same
# length (:func:`_mask`) in which every character says what it is: a tag is
# one of the kind characters below followed by padding, a character reference
# is the character it stands for followed by padding, and any other character
# is itself.  An offset in the copy is an offset in the answer, and nothing
# inside a tag or a comment can match.
_PAD = "\x00"
_INLINE_OPEN = "\x01"
_INLINE_CLOSE = "\x02"
_BLOCK_CLOSE = "\x03"
_BLOCK_OPEN = "\x04"
# A comment or a doctype; also an element whose content is not markup,
# together with the rest of the answer.
_BREAK = "\x05"
# The tags a sentence runs on through (the elements that mark up words: text
# level, edits, and the formatting elements HTML keeps); any other tag ends it.
_INLINE_TAGS = frozenset(
    "a abbr b bdi bdo big cite code data del dfn em font i ins kbd mark nobr q s samp small span"
    " strike strong sub sup time tt u var".split()
)
# The elements whose content is not read as the markup of the answer's text.
_OPAQUE_TAGS = (
    "script|style|textarea|title|xmp|iframe|noembed|noframes|noscript|plaintext|template|svg|math"
)
# The white space of HTML markup, which a browser collapses.
_HTML_SPACE = "\t\n\f\r "
# A tag after its name, as the HTML tokenizer reads it: a quoted attribute
# value may hold anything but its quote, an unquoted one ends at white space
# or ">", and a quote anywhere else is an ordinary character.  A tag that is
# not closed runs to the end of the answer.
_TAG_REST = (
    rf"(?:[{_HTML_SPACE}/]++|[^{_HTML_SPACE}/>][^{_HTML_SPACE}/>=]*+"
    rf"(?:[{_HTML_SPACE}]*+=[{_HTML_SPACE}]*+"
    rf"""(?:"[^"]*+"?|'[^']*+'?|[^{_HTML_SPACE}>"'][^{_HTML_SPACE}>]*+)?+)?+)*+>?"""
)
# What the copy replaces, in this order: a comment (one that is not closed
# runs to the end of the answer); an opaque element and all that follows it;
# a tag; a doctype or what a browser reads as a comment ("<?xml ...>",
# "</3>"); a character reference, with or without its semicolon; a control
# character other than the white space of HTML (the copy's own alphabet is
# made of them, and Python takes some of them for white space).
_MARKUP = re.compile(
    r"<!--(?:-?>|.*?(?:--!?>|\Z))"
    rf"|(?ai:<(?:{_OPAQUE_TAGS}))(?=[{_HTML_SPACE}/>]).*"
    rf"|<(?P<close>/?)(?P<name>[a-zA-Z][^{_HTML_SPACE}/>]*+){_TAG_REST}"
    r"|<(?:[!?]|/(?!\Z))[^>]*+>?"
    r"|&(?:#[0-9]++|#[xX][0-9a-fA-F]++|[a-zA-Z][a-zA-Z0-9]*+);?"
    r"|[\x00-\x08\x0b\x0e-\x1f\x7f-\x9f]",
    re.DOTALL,
)
# A decimal reference: its leading zeros and its digits after the eighth do
# not change what it stands for (no character has a number that long), and
# ``int`` refuses a number of more than 4300 digits.
_LONG_DECIMAL = re.compile(r"&#0*([0-9]{1,8})[0-9]*")
# One tag of the copy.
_TAG = re.compile(f"[{_INLINE_OPEN}-{_BREAK}]{_PAD}*")
_TAG_NAME_END = re.compile(f"[{_HTML_SPACE}/>]")
# What displays nothing between two characters of the text: padding and
# inline tags.  The parts below look through it, so that they read the text
# as it is displayed (``<b>Time left:</b> 5-10 min``).
_INLINE = f"{_PAD}{_INLINE_OPEN}{_INLINE_CLOSE}"
# Between two parts of the sentence: white space or nothing.
_GAP = rf"[\s{_INLINE}]"
# Between two words of the sentence: white space.
_SPACE = rf"[{_INLINE}]*+\s{_GAP}*+"
# A sentence ends at a tag that is not inline, at a comment, and at a stop
# unless a letter, a digit or an underscore comes next: that stop is inside
# a word ("1.6 h", "run.sh", "self._lock").  Closing quotes and brackets
# after the stop belong to the sentence it ends.
_SENTENCE_BREAK = f"{_BLOCK_CLOSE}{_BLOCK_OPEN}{_BREAK}"
_STOP = "[.!?]"
_CLOSERS = r""")\]}"'\u2019\u201d"""
# Where a word of the sentence ends: white space, punctuation, a tag that is
# not inline or the end of the answer comes next.  A letter does not ("m" is
# no unit in "m<b>onths</b>"), and neither does a character that displays
# nothing or joins the letter before it (a zero-width space, a combining mark).
_WORD_END = (
    rf"(?![{_INLINE}]*+[^\s{_SENTENCE_BREAK}!-/:-@\[-^`{{-~\u2010-\u2027\u2212])"
)
# A hyphen or a dash, as it joins the bounds of the range.
_DASH = "[-\u2010-\u2015\u2212]"
_ETA_NUMBER = r"([0-9]++(?:\.[0-9]++)?+)"
_ETA_UNIT = rf"(s|secs?|seconds?|m|mins?|minutes?|h|hrs?|hours?|d|days?){_WORD_END}"
# "<low>-<high> min, most likely <best> min": a hyphen, a dash or "to" between
# the bounds; <low> may have a unit of its own, else it has <high>'s.  Each
# number stands right after the part before it and right before a unit, a
# dash or "to", so it is never the digits after a sign ("-7 min") and never
# a part of the digits displayed ("1<b>5</b> min").
_ETA_RANGE = (
    rf"{_ETA_NUMBER}{_GAP}*+(?:{_ETA_UNIT}{_GAP}*+)?(?:{_DASH}|to){_GAP}*+"
    rf"{_ETA_NUMBER}{_GAP}*+{_ETA_UNIT}{_GAP}*+(?:,{_GAP}*+)?most{_SPACE}likely{_SPACE}"
    rf"{_ETA_NUMBER}{_GAP}*+{_ETA_UNIT}"
)
# The whole answer, when its last sentence is the time-left sentence.  Every
# repeated part keeps what it took and no two neighbours can take the same
# character, so an answer of any shape costs linear time.
_ETA_SENTENCE = re.compile(
    # All that stands before the sentence, up to where the one before it ends
    # (at the last of its stops).
    rf"(?s:.*)(?:\A|[{_SENTENCE_BREAK}]{_PAD}*+|{_STOP}[{_CLOSERS}{_INLINE}]*+(?![\w.!?]))"
    # The sentence (group 1) with the white space before it: the label,
    # "unknown" or the range, whatever the agent added, its stops.
    rf"({_GAP}*+Time{_SPACE}left{_GAP}*+:{_GAP}*+(?:unknown{_WORD_END}|{_ETA_RANGE})"
    rf"(?:[^.!?{_SENTENCE_BREAK}]|{_STOP}[{_INLINE}]*+(?=\w))*+[.!?{_PAD}]*+)"
    # Nothing but closing tags and white space up to the end of the answer.
    rf"[\s{_PAD}{_INLINE_CLOSE}{_BLOCK_CLOSE}]*+\Z",
    re.IGNORECASE,
)
# Seconds per unit, by the unit's first letter, case-folded: ignoring case,
# Python reads the long s (U+017F) as an "s" too.
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
# No estimate reaches further (and a number of any length stays finite).
_ETA_MAX_S = 365 * 86400.0


def _mask(part: re.Match[str]) -> str:
    """Return what stands for *part* in the copy of the answer that is searched.

    Args:
        part: A match of :data:`_MARKUP` in the answer.

    Returns:
        As many characters as *part* has: for a tag its kind and padding;
        for a character reference the character it stands for, padding,
        and what the name goes on with after the reference ("&nbspleft"
        is a space and "left"; a name that is no reference stays as it
        is written); U+FFFD for a control character.
    """
    text = part.group()
    if text[0] == "&":
        char = html.unescape(_LONG_DECIMAL.sub(r"&#\1", text)) or "\ufffd"
        return char[0] + _PAD * (len(text) - len(char)) + char[1:]
    if text[0] != "<":
        return "\ufffd"
    name = part.group("name")
    if name is None:
        kind = _BREAK
    elif name.lower() in _INLINE_TAGS:
        kind = _INLINE_CLOSE if part.group("close") else _INLINE_OPEN
    else:
        kind = _BLOCK_CLOSE if part.group("close") else _BLOCK_OPEN
    return kind + _PAD * (len(text) - 1)


def _tag_name(tag: str) -> str:
    """Return the lower-case name of the opening or closing tag *tag*."""
    return _TAG_NAME_END.split(tag.lstrip("</"), maxsplit=1)[0].lower()


def _opening_tag(answer: str, masked: str, end: int, name: str) -> int:
    """Return where the opening tag *name* that ends at *end* starts in *answer*, else -1."""
    start = end - 1
    while start > 0 and masked[start] == _PAD:
        start -= 1
    opening = end and masked[start] in (_INLINE_OPEN, _BLOCK_OPEN)
    return start if opening and _tag_name(answer[start:end]) == name else -1


def _cut_sentence(answer: str, masked: str, start: int, end: int) -> str:
    """Return *answer* without the text of its last sentence, ``answer[start:end]``.

    The sentence's tags stay, and so does what follows it (closing tags
    and white space), except the elements this leaves empty: a closing
    tag that meets its own opening tag with nothing kept between them
    goes with it, from the innermost outwards, and so does the white
    space (:data:`_HTML_SPACE`) before the opening tag.  An element that
    was empty before is not looked at.  One pass over the tags from
    *start* on, as they are written: no element tree is built.

    Args:
        answer: The agent's answer (HTML).
        masked: Its copy (:func:`_mask`).
        start: Where the sentence starts, the white space before it included.
        end: Where it ends; only closing tags and white space follow.

    Returns:
        The answer without the sentence; when no tag is left after it,
        also without the white space that ended the answer.
    """
    kept, tail = start, end
    # The tags kept after ``answer[:kept]``; the last ``opened`` of them are
    # opening tags of the sentence that nothing has closed yet.
    after: list[str] = []
    opened = 0
    for tag in _TAG.finditer(masked, start):
        text = answer[tag.start():tag.end()]
        if masked[tag.start()] == _INLINE_OPEN:
            after.append(text)
            opened += 1
        elif opened and _tag_name(after[-1]) == _tag_name(text):
            after.pop()
            opened -= 1
        elif not after and (below := _opening_tag(answer, masked, kept, _tag_name(text))) >= 0:
            kept = below
            while kept and answer[kept - 1] in _HTML_SPACE:
                kept -= 1
        else:
            after.append(answer[tail:tag.start()] + text)
            opened = 0
        tail = max(end, tag.end())
    return answer[:kept] + "".join(after) + (answer[tail:] if after else "")


# The agent's own estimate, echoed in brackets inside the sentence after the
# one that is shown: "(uncorrected estimate 8-20 min, most likely 12 min)".
_ECHO = re.compile(
    rf"\({_GAP}*+uncorrected{_SPACE}estimate{_SPACE}{_ETA_RANGE}{_GAP}*+\)", re.IGNORECASE
)


class TimeLeft(NamedTuple):
    """An estimate of the time a task has left, in seconds from when the question was asked."""

    low: float
    """The earliest plausible finish."""
    best: float
    """The most likely finish."""
    high: float
    """The latest plausible finish."""


def is_estimate(estimate: TimeLeft) -> bool:
    """Return whether the sentence can state *estimate*.

    It can when ``0 <= low <= most likely <= high`` and none is beyond
    a year (:data:`_ETA_MAX_S`); numbers that are none (NaN) are not.
    """
    return 0 <= estimate.low <= estimate.best <= estimate.high <= _ETA_MAX_S


class Split(NamedTuple):
    """What :func:`split` read from an answer."""

    content: str
    """The answer without its time-left sentence; the answer itself when it has none."""
    found: bool
    """Whether the answer ends with the sentence."""
    estimate: TimeLeft | None
    """The estimate the sentence states; ``None`` for "unknown" and for numbers that are none."""
    agent: TimeLeft | None
    """The agent's own estimate the sentence echoes in brackets; ``None`` without the echo."""


def _seconds(number: str, unit: str) -> float:
    """Return the seconds that *number* (digits, with or without a fraction) of *unit* are.

    Computed exactly and rounded once, so that one time written in two
    units is one number: "0.55 h" are "33 min", where
    ``float("0.55") * 3600`` is a later time than ``33 * 60`` and
    "0.55-1 h, most likely 33 min" would be out of order.  A number of
    more digits than ``int`` reads or a float holds is infinite.
    """
    whole, _, fraction = number.partition(".")
    scale: int = 10 ** len(fraction)
    try:
        return int(whole + fraction) * _UNIT_SECONDS[unit[0].casefold()] / scale
    except (ValueError, OverflowError):
        return math.inf


def _estimate(parts: tuple[str | None, ...]) -> TimeLeft | None:
    """Return the estimate of the six groups of :data:`_ETA_RANGE`, or ``None`` for no estimate.

    No estimate: the groups are unset (the sentence says "unknown"), or
    the numbers are none the sentence can state (:func:`is_estimate`).
    ``low`` without a unit of its own has ``high``'s.
    """
    low, low_unit, high, high_unit, best, best_unit = parts
    if low is None or high is None or high_unit is None or best is None or best_unit is None:
        return None
    estimate = TimeLeft(
        _seconds(low, low_unit or high_unit), _seconds(best, best_unit), _seconds(high, high_unit)
    )
    return estimate if is_estimate(estimate) else None


def split(answer: str) -> Split:
    """Take the time-left sentence off the end of *answer* and read its estimates.

    The estimate is the answer's last sentence or it is nothing.  The
    sentence is "Time left: <low>-<high> min, most likely <best> min."
    or "Time left: unknown.", as the answer displays it: white space,
    inline tags and character references may stand between its words
    (``<b>Time left:</b> 5&ndash;10&nbsp;min, most likely 7 min.``), the
    numbers may be decimals in seconds, minutes, hours or days, and what
    is added to the sentence belongs to it ("Time left: unknown (the
    user has not answered).").  It starts where the sentence before it
    ends and only closing tags and white space follow it.  Anything else
    is ordinary text, wherever it stands and whatever it looks like: a
    label in the middle of a sentence, a sentence that text, an opening
    tag or a comment follows, a label followed by another form (a word
    that a tag or a character reference continues, "7 m<b>onths</b>",
    is the word it displays).  Nothing inside a tag or a comment is read.

    Args:
        answer: The agent's answer (HTML).

    Returns:
        The answer without the sentence (:func:`_cut_sentence`), whether
        it had one, the estimate it states and the agent's own estimate
        it echoes in brackets ("(uncorrected estimate 8-20 min, most
        likely 12 min)"), each ``None`` when the sentence has none.
    """
    masked = _MARKUP.sub(_mask, answer)
    found = _ETA_SENTENCE.match(masked)
    if found is None:
        return Split(answer, False, None, None)
    start, end = found.span(1)
    echo = _ECHO.search(masked, start, end)
    return Split(
        _cut_sentence(answer, masked, start, end),
        True,
        _estimate(found.groups()[1:]),
        _estimate(echo.groups()) if echo else None,
    )


def _minutes(seconds: float) -> str:
    """Return *seconds* (none below 0) in minutes, as the sentence writes them.

    Whole minutes from 100 on, one decimal under that and two under
    one minute, without the zeros that end them ("12", "7.5", "0.25").
    """
    minutes = abs(seconds) / 60.0  # of -0.0 too, which "-0" would stand for
    if minutes >= 100:
        return f"{minutes:.0f}"
    return f"{minutes:.{1 if minutes >= 1 else 2}f}".rstrip("0").rstrip(".")


def stated(estimate: TimeLeft) -> TimeLeft:
    """Return *estimate* as the sentence states it: each number rounded as it is written.

    What :func:`restate` writes of *estimate* is what :func:`split`
    reads back, so this is the estimate the user is shown.

    Args:
        estimate: An estimate the sentence can state (:func:`is_estimate`).
    """
    return TimeLeft(*(_seconds(_minutes(seconds), "m") for seconds in estimate))


def restate(answer: str, estimate: TimeLeft) -> str:
    """Return *answer* with the estimate of its time-left sentence replaced by *estimate*.

    The sentence keeps its place, its markup and what the agent added
    to it.  Its three numbers become *estimate*'s, in minutes
    (:func:`stated`), and the estimate it stated follows them in
    brackets, in the agent's own numbers and units ("(uncorrected
    estimate 8-20 min, most likely 12 min)"): :func:`split` cuts the
    same sentence out of the result as out of *answer* and reads both
    estimates from it.

    Args:
        answer: The agent's answer (HTML); its last sentence states an estimate.
        estimate: The estimate to state instead.

    Raises:
        ValueError: When the last sentence of *answer* states no
            estimate, or *estimate* is none (:func:`is_estimate`).
    """
    masked = _MARKUP.sub(_mask, answer)
    found = _ETA_SENTENCE.match(masked)
    if found is None or _estimate(found.groups()[1:]) is None:
        raise ValueError("the answer's last sentence states no estimate of the time left")
    if not is_estimate(estimate):
        raise ValueError(f"not an estimate of the time left: {estimate}")
    low, low_unit, high, high_unit, best, best_unit = found.groups()[1:]
    low_said = f"{low} {low_unit}" if low_unit else low
    said = f"{low_said}-{high} {high_unit}, most likely {best} {best_unit}"
    minutes = [_minutes(seconds) for seconds in (estimate.low, estimate.high, estimate.best)]
    parts: list[str] = []
    kept = 0
    # The six parts of the range: <low>, its unit, <high>, its unit, <best>, its unit.
    for group, text in enumerate((minutes[0], "min", minutes[1], "min", minutes[2], "min"), 2):
        start, end = found.span(group)
        if start < 0:  # <low> has no unit of its own: it has <high>'s
            continue
        while masked[end:end + 1] == _PAD:  # the rest of a character reference
            end += 1
        parts += [answer[kept:start], text]
        kept = end
    return "".join(parts) + f" (uncorrected estimate {said})" + answer[kept:]
