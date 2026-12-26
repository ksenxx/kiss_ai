# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Restarting the operating system of a machine, for the Machines pane's Reboot.

The owner of a machine restarts it from a page (``machineAction`` with
the action ``reboot``): the machine the page's daemon runs on, or a
registered one, whose daemon is asked over a connection of the machine
link (:func:`reboot_registered_machine`).  The daemon that reboots
answers twice (``ServerApi._reboot_this_machine``): first that the
machine is rebooting, so that the page reads it before the machine
goes down, then, once the command it ran :data:`REBOOT_DELAY_SECONDS`
later has ended, how it ended (a command that fails is answered with
what it wrote).

The command is the platform's (:func:`reboot_commands`), or the one the
environment variable :data:`REBOOT_COMMAND_ENV` names: a machine whose
user restarts it another way, and the test suite, which sets a command
that restarts nothing (``conftest.py``).
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from typing import Any

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection

from kiss.agents.sorcar import local_endpoint
from kiss.agents.sorcar.machines import REQUEST_TIMEOUT, Machine, MachineError, link_for
from kiss.core.processes import run_process_group

REBOOT_COMMAND_ENV = "KISS_REBOOT_COMMAND"
"""The environment variable naming the command to run in place of the platform's.

One command line, split as a POSIX shell splits it (``shlex``), run
without a shell.
"""
REBOOT_DELAY_SECONDS = 1.5
"""Seconds between the daemon's answer to a reboot and the command.

The answer travels to the page meanwhile (through another daemon, when
that one asked): the command takes the daemon down with the machine.
"""
REBOOT_COMMAND_TIMEOUT_SECONDS = 30.0
"""Seconds one reboot command may run before it is given up on.

A command that restarts the machine returns at once or never (the
machine goes down under it); one that fails, fails at once.  Nothing
is tried after one given up on (:func:`run_commands`): the machine may
have taken it.
"""
REBOOT_OUTCOME_SECONDS = REBOOT_DELAY_SECONDS + 2 * REBOOT_COMMAND_TIMEOUT_SECONDS + 10.0
"""Seconds a machine asked to reboot is listened to for how its command ended.

The delay, the whole time of each command of the platform that tries
the most (:func:`reboot_commands`: two, on Linux), and the answer's way
back: a failure said any later would leave the page at "is rebooting".
"""
TWO_MACHINES = (
    "{name} is the name of this machine and of a registered one: "
    "neither machine was rebooted"
)
"""Why a reboot by a name that this machine and a registered machine share restarts neither."""
UNKNOWN_ACTION = "unknown action 'reboot'"
"""What a daemon from before the reboot answers the request with."""
TOO_OLD = "{name} runs a version that cannot be rebooted from another machine: update it first"
"""What the page is told of the machine ``name`` whose daemon answered :data:`UNKNOWN_ACTION`."""


def reboot_commands(platform: str, override: str) -> list[list[str]]:
    """Return the commands that restart the operating system, to be tried in that order.

    Args:
        platform: The platform, as ``sys.platform`` names it.
        override: The value of :data:`REBOOT_COMMAND_ENV`; blank for none.

    Returns:
        *override* alone when it names a command.  Else the platform's:
        on Windows a restart in 5 seconds, which any signed-in user may
        ask for; on macOS ``shutdown`` through ``sudo``; elsewhere
        (Linux) ``systemctl reboot`` through ``sudo`` and then without
        it, for a user that polkit lets restart the machine.  ``sudo
        -n`` never asks for a password: it fails when one is needed.

    Raises:
        ValueError: When *override* cannot be split (a quote left open).
    """
    if override.strip():
        return [shlex.split(override)]
    if platform == "win32":
        return [["shutdown", "/r", "/t", "5"]]
    if platform == "darwin":
        return [["sudo", "-n", "shutdown", "-r", "now"]]
    return [["sudo", "-n", "systemctl", "reboot"], ["systemctl", "reboot"]]


def run_commands(commands: list[list[str]], timeout: float) -> str:
    """Run *commands* in order until one succeeds or does not end in time.

    A command that failed is followed by the next.  One that did not
    end within *timeout* is the last: what it asked for may have been
    taken, and the next would ask for it a second time.  It is ended
    with every process it started (:func:`run_process_group`): the
    command of a wrapper restarts nothing after its failure was said,
    and none of them keeps this thread at the pipes it wrote to.

    Args:
        commands: The commands, each as its arguments.
        timeout: Seconds each may run.

    Returns:
        ``""`` once a command exited with 0.  Else why every one that
        was run failed, in their order, joined with ``"; "``: what the
        command wrote to its standard error (or, when nothing, to its
        output), or its exit code when it wrote nothing; that it could
        not be started; that it did not end within *timeout*.
    """
    errors: list[str] = []
    for argv in commands:
        try:
            done = run_process_group(argv, timeout)
        except subprocess.TimeoutExpired:
            errors.append(f"{shlex.join(argv)} did not end within {timeout:g}s")
            break
        except OSError as exc:
            errors.append(f"{argv[0]}: {exc.strerror or exc}")
            continue
        if done.returncode == 0:
            return ""
        said = done.stderr.strip() or done.stdout.strip()
        errors.append(said or f"{shlex.join(argv)} exited with {done.returncode}")
    return "; ".join(errors)


def reboot(timeout: float = REBOOT_COMMAND_TIMEOUT_SECONDS) -> str:
    """Restart the operating system of this machine.

    Runs the command of :data:`REBOOT_COMMAND_ENV`, or the platform's
    (:func:`reboot_commands`).  Blocking: runs on a worker thread.

    Args:
        timeout: Seconds each command may run.

    Returns:
        ``""`` when a command worked (the machine is going down), else
        why none did (:func:`run_commands`), or that the variable's
        value cannot be split into a command (a quote left open).
    """
    try:
        commands = reboot_commands(sys.platform, os.environ.get(REBOOT_COMMAND_ENV, ""))
    except ValueError as exc:
        return f"{REBOOT_COMMAND_ENV} is not a command line: {exc}"
    return run_commands(commands, timeout)


def reboot_registered_machine(
    machine: Machine, wanted: Callable[[], bool], asker: dict[str, Any],
) -> Iterator[tuple[str, str]]:
    """Ask the daemon of the registered *machine* to restart its machine; yield what to answer.

    The request travels over a connection of its own (the socket the
    link's requests share hands out one reply per command, and the
    machine answers twice) and names who asks, as every command this
    daemon forwards does: the machine restarts for its own owner and
    refuses everybody else, the owner of this daemon among them.
    Blocking: every step runs on a worker thread.

    Args:
        machine: The registered machine.
        wanted: Whether whoever asked is still there to be answered,
            asked once the machine is reached (the dial is the long
            part): the machine is not sent the request of one who
            hung up meanwhile, and nothing is yielded.  A request that
            has left is not taken back: one who hangs up between it
            and the machine's answer is not told, and the machine
            restarts.
        asker: Whose request it is, as this daemon stamped the command
            that asked: its ``user`` and ``isOwner``.

    Yields:
        ``(error, info)`` for the page that asked, twice at most.
        First that the machine is rebooting (``info``), or why it is
        not (``error``): it cannot be reached, it refuses, it runs a
        version from before the reboot.  Then, only when its command
        failed, what the machine said of it (``error``).  Nothing more
        comes of a machine whose command worked or that went down.
    """
    try:
        ws = link_for(machine).open_connection()
    except MachineError as exc:
        yield str(exc), ""
        return
    try:
        if wanted():
            yield from _reboot_answers(ws, machine.name, asker)
    except (ConnectionClosed, OSError) as exc:
        yield f"{machine.name}: the connection is lost: {exc}", ""
    finally:
        ws.close()


def _reboot_answers(
    ws: ClientConnection, name: str, asker: dict[str, Any],
) -> Iterator[tuple[str, str]]:
    """Ask for the reboot over *ws* for *asker* and yield as :func:`reboot_registered_machine` does.

    Raises:
        ConnectionClosed, OSError: The connection ended before the
            machine's first answer.
    """
    joiner = local_endpoint.FrameJoiner()
    ask = {**asker, "type": "machineAction", "action": "reboot", "name": ""}
    local_endpoint.send(ws, json.dumps(ask), timeout=REQUEST_TIMEOUT)
    first = _next_answer(ws, joiner, REQUEST_TIMEOUT)
    error = str(first.get("error") or "") if first else "it did not answer"
    if error == UNKNOWN_ACTION:
        yield TOO_OLD.format(name=name), ""
    elif error:
        yield f"{name}: {error}", ""
    else:
        yield "", f"{name} is rebooting."
        try:
            outcome = _next_answer(ws, joiner, REBOOT_OUTCOME_SECONDS)
        except (ConnectionClosed, OSError):
            return  # The machine went down.
        if outcome.get("error"):
            yield f"{name}: {outcome['error']}", ""


def _next_answer(
    ws: ClientConnection, joiner: local_endpoint.FrameJoiner, timeout: float,
) -> dict[str, Any]:
    """Return the next answer to the reboot that *ws* brings (``{}``: none in *timeout* seconds).

    The machine pushes other events to the connection meanwhile (its
    own ``machines`` lists among them, whose ``action`` is empty):
    they are skipped, and none is read once the time is up (a ``recv``
    given no time still returns a frame that has arrived, so a machine
    that pushes without pause would be listened to without end).  An
    answer sent in parts is joined by *joiner*.

    Raises:
        ConnectionClosed, OSError: The connection ended.
    """
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            raw = ws.recv(timeout=remaining)
        except TimeoutError:
            break
        whole = joiner.feed(json.loads(raw))
        frame = whole[0] if whole else None
        if (
            isinstance(frame, dict)
            and frame.get("type") == "machines"
            and frame.get("action") == "reboot"
        ):
            return frame
    return {}
