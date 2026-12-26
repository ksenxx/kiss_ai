# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Pytest plugin that starts pytest's log capture while no thread can create a logger.

Why
---
pytest 9.2.0 attaches its capture handlers at the start of every phase of
every test (``_pytest.logging.catching_logs.__enter__``).  To reach the
loggers that do not propagate it loops over ``logging``'s table of loggers,
without the lock that ``logging`` changes the table under.  A thread of a
live server that created a logger meanwhile (its first
``logging.getLogger(name)``) ended the phase with ``RuntimeError: dictionary
changed size during iteration``: under load a test errored at setup before
anything of its own had run (``test_sidebar_menus.py``, 2026-12-25).

How
---
The capture is entered under ``logging._lock``, the reentrant lock that
``logging.getLogger`` adds a logger under, so the table stands still for
the loop.

pytest's main branch loops over a copy of the table.  Delete this module
and its entry in ``pytest_plugins`` of the root ``conftest.py`` once the
project requires a release that does.
"""

from __future__ import annotations

import logging

from _pytest.logging import catching_logs

_enter = catching_logs.__enter__


def _enter_locked[H: logging.Handler](self: catching_logs[H]) -> H:
    """Enter the capture *self* while ``logging``'s lock is held."""
    with logging._lock:  # type: ignore[attr-defined]  # typeshed leaves it out
        return _enter(self)


catching_logs.__enter__ = _enter_locked  # type: ignore[method-assign]
