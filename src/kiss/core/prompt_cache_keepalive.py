# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Keep a provider's prompt cache warm while a long tool call runs.

Anthropic's prompt cache lives 5 minutes, measured from the START of the
request that last wrote or read it, and every read renews it for free.
A tool call that runs longer than that (a test suite, a build, a
sub-agent fan-out) lets the cache expire, and the next step re-writes
the whole context at 1.25x the input price instead of reading it at
0.1x (0.025x on Claude Fable 5.1).  The 72 h audit of 2026-09-20
attributed 42 % of cache-miss spend to such gaps.  A Claude model
reached through OpenRouter has the same cache and, with the ``pings``
cache lever, the same pings.

:class:`PromptCacheKeepAlive` runs a daemon thread beside the tool call
that asks the model to re-read its cached prefix every
:data:`KEEP_ALIVE_INTERVAL_SECONDS` (via ``Model.keep_prompt_cache_warm``,
a no-op for providers that need none).  A ping costs one cache read of
the context plus a few output tokens; a miss costs the cache write of the
whole context, so pings are capped per model by :func:`keep_alive_max_pings`:
a little under ``(cache_write_price - cache_read_price) / cache_read_price``
pings cost less than the one rewrite they avert, and
:data:`KEEP_ALIVE_MAX_SECONDS` bounds the wall clock.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from kiss.core import stop_signal, user_context
from kiss.core.kiss_error import KISSError
from kiss.core.models.model import collect_transcription_fees, open_transcription_fees
from kiss.core.models.model_info import _lookup_model_info
from kiss.core.tool_interrupt import call_without_injection

logger = logging.getLogger(__name__)

KEEP_ALIVE_INTERVAL_SECONDS = 240.0
"""Seconds between cache touches: one minute inside the 5-minute TTL."""
KEEP_ALIVE_MAX_PINGS = 10
"""Pings per tool call for a model whose prices are unknown."""
KEEP_ALIVE_MAX_SECONDS = 4 * 3600.0
"""Wall-clock bound of the pings of one tool call, whatever the prices."""
PING_PRICE_MARGIN = 0.8
"""Fraction of the break-even ping count kept, so the pings' own output
tokens and the final rewrite still come in under one cold miss."""
LONG_TOOL_TIMEOUT_SECONDS = 300.0
"""A tool call whose ``timeout``/``timeout_seconds`` argument reaches this
may outlive the cache and gets a keep-alive."""
FAN_OUT_TOOLS = frozenset({"run_parallel", "run_commands_parallel", "run_agent"})
"""Tools that block on other agents or command batches for an unbounded time."""
WAITING_TOOLS = frozenset({"ask_user_question"})
"""Tools that wait on a person, however short their timeout."""
STOP_WAIT_SECONDS = 60.0
"""How long :meth:`PromptCacheKeepAlive.stop` waits for a ping in flight
before abandoning its thread.  A model's ping bounds itself well under
this (30 s for Anthropic, see ``KEEP_ALIVE_TIMEOUT_SECONDS`` there), so
the limit is only reached when its abort could not reach the socket."""

#: ``stop``: the stop event of the keep-alive whose thread this is.
_ping_thread = threading.local()


class PingFailedError(KISSError):
    """A keep-alive ping whose reply reports a failure of its own.

    The provider served the request, so what the reply says it read is
    billed, and nothing says the cache holds the prompt: the ping kept
    nothing warm.

    Attributes:
        response: The raw provider response of the ping, for cost accounting.
    """

    def __init__(self, message: str, response: Any) -> None:
        super().__init__(message)
        self.response = response


def ping_stop_event() -> threading.Event | None:
    """Return the stop event of the keep-alive that the calling thread pings for.

    For a model to hand to a slow, paid step of building a ping's request
    (audio whose transcript is not remembered is transcribed again): the
    step is cut, and none is started, once the tool call has ended, so
    the thread is gone and its fees are in when
    :meth:`PromptCacheKeepAlive.stop` returns.

    Returns:
        ``None`` on a thread that is no keep-alive's.
    """
    stop: threading.Event | None = getattr(_ping_thread, "stop", None)
    return stop


def ping_cancelled() -> bool:
    """Return whether the keep-alive that the calling thread pings for, or its task, was stopped.

    For a model to ask once the request of a ping is built: the tool
    call may have ended meanwhile, and what was still to be transcribed
    then is missing from the request.  A ping sent then would pay for a
    prefix no request reads, right before the next request of the
    model's owner goes through the same client.  A task stopped while a
    transcript was in flight sends no ping either (the ping thread's
    stop event is the task's: :meth:`PromptCacheKeepAlive._run`).

    Returns:
        ``False`` on a thread that is no keep-alive's.
    """
    stop = ping_stop_event()
    return stop is not None and (stop.is_set() or stop_signal.stop_requested())


def keep_alive_max_pings(model_name: str) -> int:
    """Return how many keep-alive pings one tool call may send on *model_name*.

    A ping re-reads the cached context at the cache-read price; letting
    the cache expire rewrites it at the cache-write price (the input
    price on a model that charges no write), so the break-even count
    is ``(write - read) / read`` and :data:`PING_PRICE_MARGIN` of it is
    kept: about 40 pings (2.7 hours) on claude-fable-5-1, 9 on a model
    reading at 0.1x.  The result is at least 1 and never more than
    :data:`KEEP_ALIVE_MAX_SECONDS` worth of intervals.

    Args:
        model_name: The model, with or without its provider prefix.

    Returns:
        The ping cap; :data:`KEEP_ALIVE_MAX_PINGS` when the model's
        prices are unknown or it has no cache-read price.
    """
    info = _lookup_model_info(model_name)
    wall_clock_cap = int(KEEP_ALIVE_MAX_SECONDS / KEEP_ALIVE_INTERVAL_SECONDS)
    if info is None or not info.cache_read_price_per_1M:
        return min(KEEP_ALIVE_MAX_PINGS, wall_clock_cap)
    read = info.cache_read_price_per_1M
    write = info.cache_write_price_per_1M or info.input_price_per_1M
    by_price = int(PING_PRICE_MARGIN * (write - read) / read)
    return max(1, min(by_price, wall_clock_cap))


def is_long_running_call(name: str, args: dict[str, Any]) -> bool:
    """Return whether the tool call *name(**args)* may outlive the prompt cache.

    Args:
        name: The tool name.
        args: The tool's keyword arguments as the model supplied them.

    Returns:
        ``True`` for fan-out tools, for the tools that wait on a person
        (:data:`WAITING_TOOLS`, whatever their timeout), for a
        ``bash_job`` or ``agent_job`` wait or ``wait_any`` (whatever its
        timeout: the job is another process or agent), and for calls whose
        ``timeout`` or ``timeout_seconds`` argument is at least
        :data:`LONG_TOOL_TIMEOUT_SECONDS`.
    """
    if name in FAN_OUT_TOOLS or name in WAITING_TOOLS:
        return True
    if name in ("bash_job", "agent_job") and args.get("action") in ("wait", "wait_any"):
        return True
    for key in ("timeout_seconds", "timeout"):
        try:
            if float(args.get(key)) >= LONG_TOOL_TIMEOUT_SECONDS:  # type: ignore[arg-type]
                return True
        except (TypeError, ValueError, OverflowError):  # OverflowError: an int past float range
            continue
    return False


class PromptCacheKeepAlive:
    """Context manager that pings the model's prompt cache while its body runs.

    Usage::

        with PromptCacheKeepAlive(model, function_map, tools_schema, touched_at) as keep_alive:
            run_the_long_tool()
        for response in keep_alive.responses:
            account_for(response)   # every ping is a billed request

    The first ping is due :data:`KEEP_ALIVE_INTERVAL_SECONDS` after
    *cache_touched_at* (the start of the request that last touched the
    cache), later ones the same interval after the previous ping.  A
    ping answered as failed (:class:`PingFailedError`) is billed like the
    others, so its reply joins ``responses``, and touched nothing:
    ``last_ping_at`` stays the start of the last ping that did.  The
    thread stops as soon as the body finishes, after a ping fails, when
    the model reports that it needs no keep-alive (``None``), after
    *max_pings*, or when *may_ping* refuses the next one: it is asked
    before each ping, on the ping thread, with the responses so far
    (which the caller bills only after the body, so its budget has to
    count them here).  ``__exit__`` joins the thread, so the body's caller may
    wait for a ping already in flight (bounded by the model's ping
    deadline, 30 s for Anthropic with retries off; typically 1-3 s),
    which keeps the model object single-threaded again once the body is
    left and gets the ping billed.  Responses are only appended by the
    thread and read by the caller after :meth:`stop` has joined it, so
    no lock is needed.

    A task Stop is a ``KeyboardInterrupt`` injected into the task thread
    (``PyThreadState_SetAsyncExc``), delivered at the next check point:
    that can be the entry of ``__enter__``'s ``start()`` return or of
    ``__exit__`` itself, before ``_stop`` is set, and the thread would
    then ping (and bill) for up to *max_pings* intervals after the task
    ended.  :meth:`stop` is therefore idempotent and the caller repeats
    it from a ``finally`` of its own, and the thread gives up by itself
    once the stop event of the thread that created it is set.  The
    thread also publishes that event as its own
    (:func:`~kiss.core.stop_signal.set_thread_stop_event`), so the
    model's request watchdog aborts a ping in flight the moment the task
    is stopped instead of letting it run to its deadline.

    A ping converts the conversation again, and audio in it whose
    transcript is no longer remembered is transcribed again, a paid
    call: the thread joins the transcription-fee collector the creating
    thread has open (``collect_transcription_fees``), so that fee is
    billed with the task's others.  The model hands that call this
    keep-alive's stop event (:func:`ping_stop_event`), which cuts it:
    the thread does not go on transcribing, and paying, after
    :meth:`stop`.
    """

    def __init__(
        self,
        model: Any,
        function_map: dict[str, Any],
        tools_schema: list[dict[str, Any]] | None,
        cache_touched_at: float,
        max_pings: int | None = None,
        may_ping: Callable[[list[Any]], bool] | None = None,
    ) -> None:
        self.responses: list[Any] = []
        self.last_ping_at: float | None = None
        self._model = model
        self._function_map = function_map
        self._tools_schema = tools_schema
        self._cache_touched_at = cache_touched_at
        # Read at call time so tests can shorten the module defaults.
        self._interval = KEEP_ALIVE_INTERVAL_SECONDS
        self._max_pings = KEEP_ALIVE_MAX_PINGS if max_pings is None else max_pings
        self._may_ping = may_ping
        self._stop = threading.Event()
        self._owner_stop = stop_signal.get_thread_stop_event()
        self._owner_fees = open_transcription_fees()
        self._thread = threading.Thread(
            target=self._run, name="prompt-cache-keepalive", daemon=True
        )

    def __enter__(self) -> PromptCacheKeepAlive:
        try:
            call_without_injection(self._thread.start)
        except BaseException:
            # ``__exit__`` never runs for an ``__enter__`` that raised,
            # and the Stop may have landed after the thread was spawned.
            call_without_injection(self._stop.set)
            raise
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    def stop(self) -> None:
        """Stop the ping thread and wait for a ping already in flight.

        Idempotent and safe before the thread started: ``__exit__``
        calls it, and the body's caller calls it again from a
        ``finally`` in case a Stop landed on ``__exit__``'s entry.  The
        wait is bounded by :data:`STOP_WAIT_SECONDS`; a thread that
        outlives it is abandoned with a warning.
        """
        # ``Event.set`` takes the event's lock in Python: a Stop raised
        # there leaves it held, and this thread's next ``stop()`` and the
        # ping thread's wait then block on it for good.
        call_without_injection(self._stop.set)
        if self._thread.is_alive():
            self._thread.join(STOP_WAIT_SECONDS)
            if self._thread.is_alive():
                logger.warning(
                    "Prompt-cache keep-alive ping still in flight after %.0fs; abandoned",
                    STOP_WAIT_SECONDS,
                )

    def _run(self) -> None:
        # The model's request watchdog reads this thread's stop event:
        # the task's, so a Stop aborts a ping in flight at once.
        stop_signal.set_thread_stop_event(self._owner_stop)
        _ping_thread.stop = self._stop  # read by ping_stop_event()
        # What a ping pays for a transcription goes to the owner's collector.
        with collect_transcription_fees(self._owner_fees):
            self._ping()

    def _owner_stopped(self) -> bool:
        """Return whether the task of the thread that created this keep-alive was stopped."""
        return self._owner_stop is not None and self._owner_stop.is_set()

    def _ping(self) -> None:
        """Send the pings, each one interval after the cache was last touched."""
        next_ping_at = self._cache_touched_at + self._interval
        for _ in range(self._max_pings):
            if self._stop.wait(max(0.0, next_ping_at - time.time())) or self._owner_stopped():
                return
            if self._may_ping is not None and not self._may_ping(self.responses):
                return
            # The budget hooks take their time: the tool call may have
            # ended, or the task been stopped, while they were asked.
            if self._stop.is_set() or self._owner_stopped():
                return
            started = time.time()
            try:
                response = self._model.keep_prompt_cache_warm(
                    self._function_map, self._tools_schema
                )
            except Exception as e:
                if isinstance(e, PingFailedError):
                    # Answered, though as failed: billed like a ping that hit.
                    self.responses.append(e.response)
                if self._owner_stopped():
                    logger.debug("Prompt-cache keep-alive ping aborted by the task's stop")
                else:
                    # The error's text is the provider's, and can quote the
                    # request the ping sent again: a guest's task has its
                    # kind logged (this thread works for the guest who
                    # started it in a daemon that serves guests).
                    logger.warning(
                        "Prompt-cache keep-alive ping failed; giving up: %s",
                        user_context.log_error(e),
                    )
                return
            if response is None:
                return
            self.responses.append(response)
            self.last_ping_at = started
            next_ping_at = started + self._interval
