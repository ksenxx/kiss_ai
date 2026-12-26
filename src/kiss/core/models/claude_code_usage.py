# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Claude plan usage for ``cc/`` models: the rows of Claude Code's ``/usage`` screen.

A ``cc/`` turn counts against the limits of the Claude plan the ``claude``
CLI is logged in to: a five-hour session limit, a weekly limit, weekly
limits of single models and, past those, usage credits.
:func:`claude_usage` asks the CLI for them with its ``get_usage`` control
request (the one a usage meter is meant to send; ``skip_behaviors`` keeps
it to the plan's limits, without the scan of local transcripts behind
"what's contributing") and returns the rows that screen shows, for the
model picker's tooltip.

The CLI calls the request experimental: a CLI that does not know it, or
that answers another shape, yields an ``error`` or fewer rows.
"""

import codecs
import contextlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import time
from collections import deque
from datetime import UTC, datetime
from typing import IO, Any, TypeGuard

from kiss.core.models.claude_code_model import claude_subscription_env
from kiss.core.processes import _pipe_readable, popen_process_group, terminate_process_group

_REQUEST_ID = "kiss-usage"
_REQUEST = {
    "type": "control_request",
    "request_id": _REQUEST_ID,
    "request": {"subtype": "get_usage", "skip_behaviors": True},
}

# The CLI as a bare engine, as for a turn (``ClaudeCodeModel._build_cli_args``):
# a usage read starts none of the user's hooks, plugins or MCP servers and
# leaves no session file behind.
_CLI_ARGS = (
    "--print",
    "--safe-mode",
    "--strict-mcp-config",
    "--no-session-persistence",
    "--input-format",
    "stream-json",
    "--output-format",
    "stream-json",
    "--verbose",
)

# Seconds the CLI has to exit once it is told to, before it is killed.
_EXIT_GRACE_SECONDS = 2.0

# How much of what the CLI printed instead of an answer is reported.
_OUTPUT_TAIL_LINES = 20

# The plans whose usage screen has a Sonnet-only weekly row ("": a login
# whose plan the CLI does not name), as in Claude Code.
_SONNET_ROW_PLANS = ("max", "team", "")

# The plans whose usage screen has a "Usage credits" row, as in Claude
# Code.  The first two are an account's own: without a monthly limit
# their credits are unlimited.  A seat of the other two may be under a
# limit of its organisation, which the CLI does not report.
_PERSONAL_PLANS = ("pro", "max")
_SEAT_PLANS = ("team", "enterprise")

_CURRENCY_CODE = re.compile(r"[A-Za-z]{3}")


def claude_usage(timeout: float = 20.0) -> dict[str, Any]:
    """Report the Claude plan usage a ``cc/`` turn counts against.

    Runs the ``claude`` CLI in :func:`claude_subscription_env` (the login
    a turn bills) and asks it what its ``/usage`` screen shows.  A CLI
    that is missing, cannot start or does not answer is reported as
    ``error``, not raised: the model picker's tooltip shows whatever this
    returns.

    Args:
        timeout: Seconds to wait for the CLI's answer.

    Returns:
        ``installed`` (the CLI is on PATH) and either ``error`` (why there
        is no report) or the report: ``plan`` (``pro``, ``max``, ``team``,
        ``enterprise``, or ``""`` for a login without one), ``available``
        (False when plan limits do not apply to the login: an API key, or
        a token without profile access), ``limits`` (the screen's rows in
        its order, each ``{"title", "percent", "resetsAt"}``: the share of
        the window used and the epoch seconds of its reset, ``None`` when
        the CLI names none) and ``credits`` (see :func:`_credits`).
    """
    path = shutil.which("claude")
    if path is None:
        return {"installed": False, "error": "Claude Code CLI ('claude') not found on PATH."}
    try:
        answer = _ask_cli(path, timeout)
    except OSError as e:
        return {"installed": True, "error": f"`claude` could not report the plan's usage: {e}"}
    if isinstance(answer, str):
        return {"installed": True, "error": answer}
    plan = answer.get("subscription_type")
    report: dict[str, Any] = {
        "installed": True,
        "plan": plan if isinstance(plan, str) else "",
        "available": answer.get("rate_limits_available") is True,
        "limits": [],
        "credits": None,
    }
    if not report["available"]:
        return report
    limits = answer.get("rate_limits")
    if not isinstance(limits, dict):
        return {"installed": True, "error": "Claude Code could not read the plan's usage."}
    report["limits"] = _limit_rows(report["plan"], limits)
    report["credits"] = _credits(report["plan"], limits.get("extra_usage"))
    return report


def _ask_cli(path: str, timeout: float) -> dict[str, Any] | str:
    """Send the usage request to a fresh CLI at *path* and return its answer.

    The CLI answers control requests for as long as its stdin is open, so
    the pipe is held until the answer (or *timeout*); the CLI is then told
    to exit and reaped with its whole process group.  Its stderr goes into
    the pipe that is read, so it can neither fill up unread nor be lost:
    what the CLI printed instead of an answer is the reason returned.

    Returns:
        The ``get_usage`` payload, or the reason there is none.

    Raises:
        OSError: When the CLI could not be started.
    """
    output: deque[str] = deque(maxlen=_OUTPUT_TAIL_LINES)
    proc = popen_process_group(
        [path, *_CLI_ARGS],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=claude_subscription_env(),
    )
    assert proc.stdin is not None and proc.stdout is not None  # both are pipes
    with proc.stdout:
        try:
            # A CLI that exited at once (an option it does not know) breaks
            # the pipe: what it printed says why.
            with contextlib.suppress(OSError):
                proc.stdin.write(json.dumps(_REQUEST).encode() + b"\n")
                proc.stdin.flush()
            reply = _read_reply(proc.stdout, time.monotonic() + timeout, output)
        except TimeoutError:
            return f"`claude` did not report the plan's usage within {timeout:g}s"
        finally:
            with contextlib.suppress(OSError):
                proc.stdin.close()
            terminate_process_group(proc, _EXIT_GRACE_SECONDS)
    if reply is None:
        detail = "\n".join(output).strip()[-300:] or "(no output)"
        return f"`claude` (exit {proc.returncode}) reported no plan usage: {detail}"
    answer = reply.get("response")
    if reply.get("subtype") != "success" or not isinstance(answer, dict):
        return f"Claude Code cannot report the plan's usage: {reply.get('error') or reply}"
    return answer


def _read_reply(stream: IO[bytes], deadline: float, output: deque[str]) -> dict[str, Any] | None:
    """Return the CLI's answer to the usage request; ``None`` at EOF without one.

    The lines read before it (the complaint about an unknown option, a
    login error, a progress message a carriage return ends) are kept in
    *output*: a line ends at ``\n``, ``\r\n`` or a bare ``\r``, as in a
    text-mode read, also one whose end is split over two reads.  Every
    read first waits for bytes, no longer than until *deadline*: a plain
    read stays blocked for as long as any process holds the pipe, also
    one the CLI started in a session of its own, which the kill of the
    CLI's group does not reach.

    Raises:
        TimeoutError: When ``time.monotonic()`` passes *deadline* first.
    """
    decoder = io.IncrementalNewlineDecoder(
        codecs.getincrementaldecoder("utf-8")("replace"), translate=True
    )
    pending = ""
    while (remaining := deadline - time.monotonic()) > 0 and _pipe_readable(stream, remaining):
        chunk = os.read(stream.fileno(), 65536)
        *lines, pending = (pending + decoder.decode(chunk, final=not chunk)).split("\n")
        # At EOF the rest is a line too: the last one, which no newline ended.
        for line in lines if chunk else [*lines, pending]:
            reply = _reply_in(line)
            if reply is not None:
                return reply
            output.append(line)
        if not chunk:
            return None
    raise TimeoutError


def _reply_in(line: str) -> dict[str, Any] | None:
    """Return the control response to the usage request that *line* carries, if it is one."""
    try:
        event = json.loads(line)
    except ValueError:
        return None
    reply = event.get("response") if isinstance(event, dict) else None
    if not isinstance(reply, dict) or event.get("type") != "control_response":
        return None
    return reply if reply.get("request_id") == _REQUEST_ID else None


def _limit_rows(plan: str, limits: dict[str, Any]) -> list[dict[str, Any]]:
    """The usage screen's limit rows for *limits*, in Claude Code's order and under its titles.

    A window the plan does not have (absent, ``null`` or without a
    ``utilization``) has no row, nor has a single model's window without
    the model's name, and the Sonnet row exists for the plans in
    :data:`_SONNET_ROW_PLANS` only.
    """
    windows: list[tuple[str, Any]] = [
        ("Current session", limits.get("five_hour")),
        ("Current week (all models)", limits.get("seven_day")),
    ]
    if plan in _SONNET_ROW_PLANS:
        windows.append(("Current week (Sonnet only)", limits.get("seven_day_sonnet")))
    scoped = limits.get("model_scoped")
    windows += [
        (f"Current week ({window['display_name']})", window)
        for window in (scoped if isinstance(scoped, list) else [])
        if isinstance(window, dict) and isinstance(window.get("display_name"), str)
    ]
    return [
        {
            "title": title,
            "percent": math.floor(window["utilization"]),
            "resetsAt": _epoch_seconds(window.get("resets_at")),
        }
        for title, window in windows
        if isinstance(window, dict) and _is_number(window.get("utilization"))
    ]


def _credits(plan: str, extra: Any) -> dict[str, Any] | None:
    """The usage screen's "Usage credits" row of *plan* for its *extra* usage, as in Claude Code.

    Returns:
        ``None`` when the screen has no such row: the plan is none of
        pro, max, team and enterprise, its usage credits are not turned
        on, or the CLI names no spend where the row shows one.  Else
        ``{"currency", "used", "limit", "percent"}``: the amount spent
        this month and the monthly limit, both in the currency's minor
        unit (cents) as the CLI reports them, and the share of the limit
        spent.  Without a monthly limit, ``limit`` and ``percent`` are
        ``None``: a team or enterprise seat then has its spend alone
        (its organisation may still cap it), and a pro or max plan's
        credits are unlimited, which the row says without a spend:
        ``used`` is ``None`` as well.
    """
    if plan not in _PERSONAL_PLANS + _SEAT_PLANS:
        return None
    if not isinstance(extra, dict) or extra.get("is_enabled") is not True:
        return None
    currency = extra.get("currency")
    used = extra.get("used_credits")
    limit = extra.get("monthly_limit")
    row: dict[str, Any] = {
        "currency": currency.upper() if _is_currency_code(currency) else "USD",
        "used": None,
        "limit": None,
        "percent": None,
    }
    if not _is_number(limit) and plan in _PERSONAL_PLANS:
        return row
    if not _is_number(used):
        return None
    if not _is_number(limit):
        return {**row, "used": used}
    share = extra.get("utilization")
    if not _is_number(share):
        share = min(100.0, max(0.0, used / limit * 100)) if limit > 0 else 100.0
    return {**row, "used": used, "limit": limit, "percent": math.floor(share)}


def _is_currency_code(value: Any) -> TypeGuard[str]:
    """Whether *value* is a well-formed ISO 4217 code (three letters)."""
    return isinstance(value, str) and _CURRENCY_CODE.fullmatch(value) is not None


def _is_number(value: Any) -> TypeGuard[float]:
    """Whether *value* is a finite JSON number (``true`` and ``false`` are not).

    Nor is an integer past the largest float: no share or amount is one,
    and the arithmetic on the rows is that of floats.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _epoch_seconds(iso: Any) -> int | None:
    """The epoch seconds of ISO 8601 timestamp *iso* (UTC when it names no zone), else ``None``."""
    if not isinstance(iso, str):
        return None
    try:
        moment = datetime.fromisoformat(iso)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return int(moment.timestamp())
