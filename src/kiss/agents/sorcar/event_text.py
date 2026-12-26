# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""An event that holds its JSON text, so that a replay writes a transcript's megabytes once.

A replay of a stored chat read each row's JSON text, decoded it,
serialised the event to measure it against the frame's budget
(``server._bound_replay_events``) and serialised it again into the
frame (``local_endpoint.frame_text``).  :class:`SerialisedEvent` is the
event with the text ``json.dumps`` writes for it: the replay measures
and sends that text (:func:`serialised`), and a long stored row keeps
the text it was read from (``persistence._decode_event_row``), which is
never written again.
"""

from __future__ import annotations

import json
import math
from typing import Any, Self


class SerialisedEvent(dict[str, Any]):
    """An event that holds the text ``json.dumps`` writes for it, until it is changed.

    ``local_endpoint.frame_text`` takes :attr:`text` for the event
    instead of serialising it.  Every method that changes a ``dict``
    empties the text first, so an event that a later stage changes is
    serialised as it is then; a number set under a new key is added to
    the text instead (the stamps a stored event is given: its row's
    ``_timestamp`` and the ``ts`` made of it).  What an event holds is
    not watched: a stage that changes a list or a dict inside an event
    replaces the event, as the stages of a replay do (the events of a
    recording are never changed in place).  The event compares and
    serialises as the ``dict`` it is; a copy and a pickle of it are
    that ``dict``, without the text.

    Attributes:
        text: What ``json.dumps`` writes for the event (for a stored
            row, the JSON text it was read from, which says the same);
            ``""`` once the event was changed.  Set by whoever makes
            the event.
    """

    __slots__ = ("text",)

    text: str

    def __reduce__(self) -> tuple[type, tuple[dict[str, Any]]]:
        """Copy and pickle as a plain ``dict``: what the copy holds may be changed in place."""
        return dict, (dict(self),)

    def __setitem__(self, key: str, value: Any) -> None:
        """Set *key* to *value*; the text takes a number under a new key and is dropped otherwise.

        The number is added as ``json.dumps`` writes the item behind
        the others.  A number that is not finite is none here: its
        ``repr`` is not what ``json.dumps`` writes for it.
        """
        text = self.text
        if (
            text
            and self  # an event without an item has none to put a comma behind
            and (type(value) is int or (type(value) is float and math.isfinite(value)))
            and type(key) is str
            and key not in self
        ):
            self.text = f"{text[:-1]}, {_dumps(key)}: {value!r}}}"
        else:
            self.text = ""
        super().__setitem__(key, value)

    def __delitem__(self, key: str) -> None:
        """Remove *key*, and drop the text."""
        self.text = ""
        super().__delitem__(key)

    # mypy holds ``__ior__`` to the signature of ``dict.__or__``, which returns a new dict.
    def __ior__(self, other: Any) -> Self:  # type: ignore[override, misc]
        """Add the items of *other*, and drop the text."""
        self.text = ""
        return super().__ior__(other)

    def clear(self) -> None:
        """Remove every key, and drop the text."""
        self.text = ""
        super().clear()

    def pop(self, key: str, *default: Any) -> Any:
        """Remove *key* and return its value (*default* when it is missing), and drop the text."""
        self.text = ""
        return super().pop(key, *default)

    def popitem(self) -> tuple[str, Any]:
        """Remove and return the last item, and drop the text."""
        self.text = ""
        return super().popitem()

    def setdefault(self, key: str, default: Any = None) -> Any:
        """Return the value of *key*, set to *default* when it is missing, and drop the text."""
        self.text = ""
        return super().setdefault(key, default)

    def update(self, *others: Any, **items: Any) -> None:
        """Add the items of *others* and *items*, and drop the text."""
        self.text = ""
        super().update(*others, **items)


def holding(event: dict[str, Any], text: str) -> SerialisedEvent:
    """Return a copy of *event* that holds *text*.

    Args:
        event: The event.  It is not changed.
        text: What ``json.dumps`` writes for *event*, or a JSON text
            that says the same.
    """
    kept = SerialisedEvent(event)
    kept.text = text
    return kept


def serialised(event: dict[str, Any]) -> SerialisedEvent:
    """Return *event* with the text ``json.dumps`` writes for it.

    Args:
        event: An event as it is sent.  It is not changed.

    Returns:
        *event* itself when it holds its text, else a copy that does.
    """
    if type(event) is SerialisedEvent and event.text:
        return event
    return holding(event, _dumps(event))


_dumps = json.JSONEncoder(check_circular=False).encode
"""``json.dumps`` without what each call spends on its options and on
looking for an object that holds itself (:func:`serialised`): an event
is decoded JSON or what a printer put together to be sent, and one
that did hold itself would end in a ``RecursionError`` here."""
