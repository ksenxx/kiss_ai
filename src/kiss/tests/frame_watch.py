# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Observe where another thread is, from its live frames.

A test that must act while an agent thread is inside one particular wait
reads that thread's stack (``sys._current_frames``) instead of guessing
with a sleep or with a count of the requests a server has seen.
"""

from __future__ import annotations

import sys


def back_off_deadline(thread_ident: int | None, seen: list[float]) -> float | None:
    """When the thread waits to re-send a refused model request, that wait's deadline.

    The agent loop waits in ``KISSAgent._back_off`` through
    ``tool_interrupt.wait_interruptible``; the wait's ``deadline`` local
    tells one wait from the next.

    Args:
        thread_ident: The agent thread's ident.
        seen: Deadlines of waits already acted on; such a wait counts as none.

    Returns:
        The deadline (``time.monotonic()`` based) of the wait the thread is
        in, or ``None`` when it is in no such wait or in one of *seen*.
    """
    frame = sys._current_frames().get(thread_ident or 0)
    while frame is not None:
        caller = frame.f_back
        if (
            frame.f_code.co_name == "wait_interruptible"
            and caller is not None
            and caller.f_code.co_name == "_back_off"
        ):
            deadline = frame.f_locals.get("deadline")
            return None if deadline in seen else deadline
        frame = caller
    return None
