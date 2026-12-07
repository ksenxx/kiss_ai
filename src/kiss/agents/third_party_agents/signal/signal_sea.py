# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Signal Agent — channel agent with Signal CLI tools.

Uses signal-cli subprocess to send/receive Signal messages. Stores
configuration in ``$KISS_HOME/third_party_agents/signal/config.json``.

Connecting works like linking Signal Desktop: ``authenticate_signal()``
without a phone number runs ``signal-cli link`` and renders the linking
QR code; the user scans it from Signal on their phone (Settings > Linked
devices) and ``finish_signal_auth()`` records the linked account.  No
registration code or password is ever typed into the agent.

A guest of the machine (:mod:`kiss.core.guest`) gets the machine's
``signal-cli`` on an account store of their own, in their KISS home
(:func:`_cli_command`): the Signal account of the OS account is never
read, and a file a guest attaches is one the guest may read
(:func:`_attachment`).

Usage::

    agent = SignalAgent()
    agent.run(prompt_template="Send 'Hello!' to +14155238886")
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from functools import partial
from html import escape
from pathlib import Path
from typing import Any

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
    write_private_file,
)
from kiss.agents.third_party_agents._device_auth import ConsentSession
from kiss.core import guest
from kiss.core.brand import PRODUCT_NAME
from kiss.core.browser_handoff import BROWSER_TAB, DEFAULT_BROWSER, open_for_user
from kiss.core.config import kiss_home
from kiss.core.processes import (
    exited_unreaped,
    kill_process_group,
    pid_handed_on,
    popen_process_group,
    start_process_group,
    terminate_process_group,
)
from kiss.core.tool_interrupt import call_without_injection, raise_if_interrupted

logger = logging.getLogger(__name__)

_SIGNAL_DIR = kiss_home() / "third_party_agents" / "signal"
_config = ChannelConfig(_SIGNAL_DIR, ("phone_number",))
_LINK_DEVICE_NAME = PRODUCT_NAME
# ``signal-cli link`` prints the provisioning URI first; once the phone
# has scanned it the command exits, newer versions announcing the account.
_LINK_URI_RE = re.compile(r"(sgnl://linkdevice\S+|tsdevice:/\S+)")
_ASSOCIATED_RE = re.compile(r"Associated with:\s*(\+\d{6,15})")
_ACCOUNT_RE = re.compile(r"Number:\s*(\+\d{6,15})")
# The provisioning URI is honored by the Signal servers for a few
# minutes only; the session stops waiting after this.
_LINK_LIFETIME = 10 * 60.0
# Characters one tool result may hold, as for the other channel tools.
_RESULT_MAX_CHARS = 8000
# Seconds between two looks at a running signal-cli.
_POLL_SECONDS = 0.05
# The ``opener`` that makes a capture file, which only its owner may read.
_PRIVATE_OPEN = partial(os.open, mode=0o600)
_SAVED_NOTE = (
    "'saved_to' is the file signal-cli printed into, kept as printed: 'total' lines in the "
    "order received, one message per line (JSON, or whatever else signal-cli printed). "
    "'messages' shows the first 'shown' of them, a line that is not JSON as text and a byte "
    "that is not valid UTF-8 as U+FFFD. The lines after those (from line 'shown' + 1) and "
    "the original bytes are in that file. Signal delivers a message only once, so the file "
    "is never deleted here; the user may delete it once it is no longer needed."
)
_UNREAD_NOTE = (
    "'saved_to' is the file signal-cli prints into, kept as printed: one message per line "
    "in the order received (JSON, or whatever else signal-cli printed). The call failed "
    "before it could show what the file holds: any line in it is a message that was not "
    "shown, so read the file. Signal delivers a message only once, so the file is never "
    "deleted here; the user may delete it once it is no longer needed."
)
_STOPPED_WARNING = (
    "signal-cli was still running after {seconds} s and was stopped: this is what it had "
    "printed by then, the last line possibly a message cut short. More messages may be "
    "waiting, so call receive_messages again."
)
_REAPED_ERROR = (
    "signal-cli's process was reaped outside this call (the program ignores SIGCHLD or "
    "waits for its children elsewhere), so what it started could not be ended and may "
    "still print into the file"
)
_GUEST_CLI_NOTE = (
    "signal_cli_path is ignored for a guest of this machine: the signal-cli installed "
    "on the machine is used, with the guest's own Signal account store"
)
# The options this module itself gives signal-cli after the account.
_OWN_OPTIONS = frozenset({"-o", "-m", "-a", "-n", "-g", "--note-to-self", "--timeout"})
# Raw lengths of a Signal group id (base64 in signal-cli): 16 bytes for a
# legacy (v1) group, 32 for a v2 group.
_GROUP_ID_BYTES = (16, 32)
_GROUP_CREATED_RE = re.compile(r'"([A-Za-z0-9+/]{22,}={0,2})"')


def _is_group_id(value: str) -> bool:
    """Return whether *value* is a Signal group id rather than a recipient.

    A group id is the base64 text of 16 or 32 bytes (24 or 44 characters);
    a phone number (``+`` and at most 15 digits) and a UUID (with ``-``)
    never decode to that.

    Args:
        value: A chat id: a phone number, a UUID or a group id.
    """
    if len(value) not in (24, 44):
        return False
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        return False
    return len(raw) in _GROUP_ID_BYTES


def _group_of(message: dict[str, Any]) -> str:
    """Return the group id of a signal-cli data or sent message, ``""`` for a direct one."""
    info = message.get("groupInfo")
    if not isinstance(info, dict):
        return ""
    return str(info.get("groupId") or "")


def _text_of(message: Any) -> str:
    """Return the text of a signal-cli data or sent message, ``""`` when it has none."""
    text = message.get("message") if isinstance(message, dict) else None
    return text if isinstance(text, str) else ""


def _envelope_entry(data: Any, own_number: str) -> dict[str, Any] | None:
    """Return the channel message of one ``signal-cli -o json receive`` line, or ``None``.

    Each entry has ``ts``, ``user`` (the sender), ``text`` (a string) and ``chat``:
    the group id for a message in a group, else the other party of the
    direct chat.  Besides the text messages other people send
    (``dataMessage``), a message the account's owner sent from another
    device of the account (their phone) arrives as a sync transcript
    (``syncMessage.sentMessage``): it is an entry, marked ``own``, when it
    went to a group or to Note to Self (``chat`` is then the account's own
    number), and is none when it went to another person, since that is a
    message to them, not a task.  A transcript counts only in an envelope
    the account itself sent: one that names another sender is not the
    owner writing, whatever it says, and is no entry.

    Args:
        data: The decoded JSON line.
        own_number: The account's phone number.
    """
    envelope = data.get("envelope") if isinstance(data, dict) else None
    if not isinstance(envelope, dict):
        return None
    sender = str(envelope.get("sourceNumber") or envelope.get("source") or "")
    message = envelope.get("dataMessage")
    text = _text_of(message)
    if isinstance(message, dict) and text:
        return {
            "ts": str(envelope.get("timestamp", "")),
            "user": sender,
            "text": text,
            "chat": _group_of(message) or sender,
        }
    sync = envelope.get("syncMessage")
    sent = sync.get("sentMessage") if isinstance(sync, dict) else None
    text = _text_of(sent)
    if not isinstance(sent, dict) or not text:
        return None
    if not own_number or sender != own_number:
        return None
    chat = _group_of(sent)
    if not chat:
        destination = str(sent.get("destinationNumber") or sent.get("destination") or "")
        if destination != own_number:
            return None
        chat = own_number
    return {
        "ts": str(sent.get("timestamp") or envelope.get("timestamp", "")),
        "user": own_number,
        "text": text,
        "chat": chat,
        "own": True,
    }


def _chat_of(entry: dict[str, Any]) -> Any:
    """Return the chat of a received entry; one parked before chats were kept has its sender."""
    return entry.get("chat") or entry.get("user")


class SignalSea(ChannelSea):
    """The ``/signal`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/signal help``."""
        return (
            "Sends and receives Signal messages and attachments and lists contacts and groups "
            "through the signal-cli subprocess, linking to your phone's Signal account with a "
            'QR code like Signal Desktop; use it as `run_agent(agent="signal", task="Send '
            "'Hello!' to +14155238886\")` or through the `kiss-signal` CLI."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Signal channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + SignalAgent()._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + SignalAgent.channel_system_prompt


def _qr_rows(text: str) -> list[list[bool]]:
    """Render *text* as a QR module matrix (True = dark module).

    Args:
        text: The payload to encode.

    Returns:
        Square matrix of modules including a quiet zone.
    """
    import qrcode
    from qrcode.constants import ERROR_CORRECT_M

    # A four-module quiet zone on every side, as the QR standard requires.
    qr = qrcode.QRCode(error_correction=ERROR_CORRECT_M, border=4)
    qr.add_data(text)
    qr.make(fit=True)
    return [[bool(cell) for cell in row] for row in qr.get_matrix()]


def _qr_text(rows: list[list[bool]]) -> str:
    """Render a module matrix as Unicode half-block text (dark = block).

    Args:
        rows: The QR module matrix.

    Returns:
        One line per two module rows, readable in any monospace font.
    """
    blocks = {
        (False, False): " ",
        (True, False): "\u2580",
        (False, True): "\u2584",
        (True, True): "\u2588",
    }
    if len(rows) % 2:
        rows = [*rows, [False] * len(rows[0])]
    lines = []
    for top, bottom in zip(rows[0::2], rows[1::2], strict=True):
        lines.append("".join(blocks[(a, b)] for a, b in zip(top, bottom, strict=True)))
    return "\n".join(lines)


def _qr_svg(rows: list[list[bool]], scale: int = 8) -> str:
    """Render a module matrix as an SVG document (black on white).

    Args:
        rows: The QR module matrix.
        scale: Pixels per module.

    Returns:
        The SVG source.
    """
    size = len(rows) * scale
    cells = "".join(
        f'<rect x="{x * scale}" y="{y * scale}" width="{scale}" height="{scale}"/>'
        for y, row in enumerate(rows)
        for x, dark in enumerate(row)
        if dark
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 {size} {size}" shape-rendering="crispEdges">'
        f'<rect width="{size}" height="{size}" fill="#fff"/><g fill="#000">{cells}</g></svg>'
    )


def _write_link_page(uri: str) -> Path:
    """Write the linking QR page and return its path.

    The page carries the QR as an inline SVG (black on white, the
    polarity a phone camera expects) and the provisioning URI itself.
    It lives next to the channel config (so ``KISS_HOME`` isolation
    applies), is created 0600 since the URI is a one-time linking
    secret, and is deleted again when the session ends.

    Args:
        uri: The ``sgnl://linkdevice`` provisioning URI.

    Returns:
        Path of the written HTML file.
    """
    rows = _qr_rows(uri)
    path = _config.path.parent / "link-qr.html"
    write_private_file(
        path,
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>Link Signal</title></head>"
        "<body style='font-family:sans-serif;text-align:center;padding-top:24px'>"
        "<h2>Link this computer to Signal</h2>"
        "<p>On your phone: Signal &rarr; Settings &rarr; Linked devices "
        "&rarr; Link new device &mdash; then scan this code:</p>"
        f"{_qr_svg(rows)}"
        f"<p style='font-size:12px;color:#555;word-break:break-all'>{escape(uri)}</p>"
        "</body></html>",
    )
    return path


def _cli_executable(signal_cli: str) -> str:
    """Resolve the signal-cli command the way a shell would.

    Windows distributes signal-cli as a ``signal-cli.bat`` launcher, and
    ``subprocess`` alone only ever appends ``.exe`` to a bare name, so the
    launcher is found through ``shutil.which`` (which honours ``PATHEXT``).
    A name that resolves nowhere is returned unchanged so the caller's
    error still names exactly what the user configured.

    Args:
        signal_cli: Bare command name or path of the signal-cli binary.

    Returns:
        The path to run, or *signal_cli* itself when nothing resolves.
    """
    return shutil.which(signal_cli) or signal_cli


def _guest_dir() -> Path:
    """Return the folder of a guest's signal-cli files, in the guest's KISS home."""
    return kiss_home() / "connectors" / "signal"


def _cli_command(signal_cli: str) -> list[str]:
    """Return the words every signal-cli command line starts with, for whoever is current.

    The owner runs the configured program on the account store of the OS
    account, as before.  A guest of this machine runs the machine's
    ``signal-cli`` (the one on the daemon's ``PATH``, whatever path was
    typed or stored) with ``--config``, signal-cli's option for its
    account store, naming a folder of the guest's KISS home: the account
    a guest links lives there, and the owner's is never read.

    Args:
        signal_cli: The configured command name or path of signal-cli.

    Returns:
        The program and its leading global options.
    """
    if not guest.active():
        return [_cli_executable(signal_cli)]
    return [_cli_executable("signal-cli"), "--config", str(_guest_dir() / "cli")]


@contextmanager
def _naming(program: str) -> Iterator[None]:
    """Have the ``OSError`` of a start of *program* that fails in the block name *program*.

    Windows reports a program that is not there as "The system cannot find
    the file specified" and leaves the file out, where POSIX names it: the
    error a tool returned did not say that it is signal-cli that is missing.
    """
    try:
        yield
    except OSError as e:
        # Only what Windows itself reports (``winerror``): what POSIX leaves
        # without a file (no pipe to be had) is not about the program.
        if getattr(e, "winerror", None) is not None and e.filename is None:
            e.filename = program
        raise


def _run_signal_cli(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    """Run one signal-cli command line to its end and return the finished process.

    signal-cli is a helper of the daemon (:func:`kiss.core.guest.helper`):
    the program is the machine's and the options that name files are
    this module's, so a guest's runs outside the sandbox too, without the
    machine's API keys in its environment.

    Args:
        cmd: The command line, starting with :func:`_cli_command`.
        timeout: Seconds after which the command is killed.

    Raises:
        OSError: When the program cannot be started.
        subprocess.TimeoutExpired: When it runs longer than *timeout*.
    """
    with guest.helper(), _naming(cmd[0]):
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            env=guest.helper_env(),
        )


@contextmanager
def _attachment(file_path: str) -> Iterator[str]:
    """Yield the path signal-cli is given for the attachment *file_path*.

    The owner's is *file_path* itself.  A guest's signal-cli runs outside
    the sandbox, as the OS account of the owner, and opens the attachment
    a second or more after any check made here: time enough for a program
    of the guest to put a symbolic link to a file of the owner in the
    path.  So a guest's file is opened here, as one the guest may read
    (:func:`kiss.core.guest.open_file`), and signal-cli is given a copy
    under the same name in the guest's KISS home, where no program of the
    guest writes; the copy is deleted when the block ends.

    Args:
        file_path: The attachment as the agent named it.

    Raises:
        kiss.core.guest.Refused: The guest may not read *file_path*.
        OSError: The file cannot be read or copied.
    """
    if not guest.active():
        yield file_path
        return
    outbox = _guest_dir() / "outbox"
    outbox.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=outbox) as folder:
        copy = os.path.join(folder, os.path.basename(file_path))
        opener = partial(guest.open_file, work_dir="")
        with open(file_path, "rb", opener=opener) as source, open(copy, "wb") as target:
            shutil.copyfileobj(source, target)
        yield copy


class SignalLinkSession(ConsentSession):
    """A pending ``signal-cli link`` waiting for the phone to scan the QR."""

    def __init__(self, signal_cli: str) -> None:
        """Start ``signal-cli link`` and capture its provisioning URI.

        Args:
            signal_cli: Path of the signal-cli binary.

        Raises:
            RuntimeError: When signal-cli cannot be started or prints no
                provisioning URI within a minute.
        """
        try:
            # stderr is merged into stdout: both are drained by one reader
            # thread, so a chatty signal-cli can never fill a pipe and
            # stall (its log output goes to stderr).  signal-cli is a
            # launcher script in front of java, so it runs in its own
            # process group and is ended as a group (see _terminate).
            with guest.helper():
                self._process = popen_process_group(
                    [*_cli_command(signal_cli), "link", "-n", _LINK_DEVICE_NAME],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=guest.helper_env(),
                )
        except OSError as e:
            raise RuntimeError(f"could not start {signal_cli!r}: {e}") from None
        self._output: list[str] = []
        self._output_done = threading.Event()
        self._reader = threading.Thread(target=self._read_output, daemon=True)
        self._reader.start()
        deadline = time.monotonic() + 60.0
        while (
            time.monotonic() < deadline and not self._find_uri() and not self._output_done.is_set()
        ):
            self._output_done.wait(0.1)
        uri = self._find_uri()
        if not uri:
            self._reap()
            raise RuntimeError(
                f"signal-cli link failed: {self._last_message('no provisioning URI')}"
            )
        super().__init__("signal", _LINK_LIFETIME, 1.0)
        self.signal_cli = signal_cli
        self.verification_uri = uri
        self.page = _write_link_page(uri)
        self.qr_text = _qr_text(_qr_rows(uri))

    def _read_output(self) -> None:
        assert self._process.stdout is not None
        for line in self._process.stdout:
            self._output.append(line.rstrip("\n"))
        self._output_done.set()

    def _find_uri(self) -> str:
        for line in list(self._output):
            match = _LINK_URI_RE.search(line)
            if match:
                return match.group(1)
        return ""

    def _last_message(self, default: str) -> str:
        """Return the last non-URI output line (signal-cli's error text)."""
        lines = [ln.strip() for ln in self._output if ln.strip() and not _LINK_URI_RE.search(ln)]
        return (lines[-1] if lines else default)[:300]

    def _terminate(self, sig: int = signal.SIGTERM) -> None:
        """Signal the whole ``signal-cli link`` process group, if still alive.

        Signalling only the launcher would leave the java process it
        started running (and holding the output pipe open); on Windows
        that is the only way to end ``signal-cli.bat`` at all.

        Args:
            sig: POSIX signal to send; Windows always ends the tree.
        """
        if self._process.poll() is None:
            try:
                kill_process_group(self._process.pid, sig)
            except ProcessLookupError:
                pass
            except OSError:
                self._process.kill()

    def _reap(self) -> None:
        """End the process if still running, wait for it, and release its pipe."""
        if self._process.poll() is None:
            self._terminate()
            try:
                self._process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                # Windows has no SIGKILL; there the group is force-ended anyway.
                self._terminate(getattr(signal, "SIGKILL", signal.SIGTERM))
                self._process.wait(timeout=5.0)
        self._reader.join(timeout=5.0)
        if self._process.stdout is not None:
            self._process.stdout.close()

    def _run(self) -> None:
        """Poll like any consent session, then always reap the process."""
        try:
            super()._run()
        finally:
            self._reap()
            page = getattr(self, "page", None)
            if page is not None:
                # The provisioning URI is single-use; do not leave it on disk.
                Path(page).unlink(missing_ok=True)

    def _poll_once(self) -> dict[str, Any] | None:
        """Report the linked account once ``signal-cli link`` has exited."""
        code = self._process.poll()
        if code is None:
            return None
        self._output_done.wait(5.0)
        if code != 0:
            raise RuntimeError(f"linking failed: {self._last_message(f'exit code {code}')}")
        match = _ASSOCIATED_RE.search("\n".join(self._output))
        number = match.group(1) if match else _single_account(self.signal_cli)
        if not number:
            raise RuntimeError(
                "linked, but signal-cli did not report the account number; run "
                "authenticate_signal(phone_number=...) with the linked number"
            )
        return {"phone_number": number}

    def cancel(self) -> None:
        """Stop waiting and end the ``signal-cli link`` process.

        The poll thread reaps the process on its way out.
        """
        super().cancel()
        self._terminate()


def _single_account(signal_cli: str) -> str:
    """Return the only account signal-cli knows, or ``""``.

    Args:
        signal_cli: Path of the signal-cli binary.

    Returns:
        The E.164 number when exactly one account is registered/linked.
    """
    try:
        result = _run_signal_cli([*_cli_command(signal_cli), "listAccounts"], 30)
    except (OSError, subprocess.SubprocessError):
        return ""
    numbers = _ACCOUNT_RE.findall(result.stdout)
    return numbers[0] if len(numbers) == 1 else ""


def _contact_summary(contact: dict[str, Any]) -> dict[str, Any]:
    """Keep the fields that identify a ``listContacts`` entry.

    signal-cli reports about 25 fields per contact, so a few dozen full
    entries overflow the tool's output cap and the later contacts are cut.
    """
    profile = contact.get("profile") or {}
    profile_name = " ".join(
        part for part in (profile.get("givenName"), profile.get("familyName")) if part
    )
    return {
        "number": contact.get("number"),
        "name": contact.get("name"),
        "profile_name": profile_name,
        "username": contact.get("username"),
    }


def _discard_empty(capture: Path) -> None:
    """Remove the capture file *capture* when it holds nothing.

    A file that holds a byte stays, whoever asks: the one capture removed
    with lines in it is a gateway's, once all of them have been handed on
    (:func:`_capture_entries`).  Called once nothing prints into the file
    any more: signal-cli could not be started, or its process group has
    been ended.  An empty file that cannot be removed, or that is gone
    already, is left at that: it holds no message.
    """
    with suppress(OSError):
        if not capture.stat().st_size:
            capture.unlink()


def _start_capture(process: subprocess.Popen[Any], cmd: list[str], capture: Path) -> None:
    """Start *process* running *cmd* with its stdout going straight into the new file *capture*.

    The operating system writes what the command prints into the file, so
    none of it depends on this process reading or decoding it, nor on the
    command ending by itself.  The file is created 0600 since it holds the
    user's messages; stderr (signal-cli's log) is discarded.  signal-cli
    may be a launcher script in front of java, so it runs in its own
    process group and is ended as a group (see :func:`_end_group`).  It
    is a helper of the daemon here as in :func:`_run_signal_cli`: a
    guest's runs outside the sandbox, without the machine's API keys.

    Args:
        process: ``object.__new__(subprocess.Popen)``, which the caller holds
            from before the start (see ``start_process_group``).
        cmd: The signal-cli command line.
        capture: The file to create; its folder is created when missing.

    Raises:
        Exception: When the file cannot be created or the command cannot
            be started: the command has not run, and the file, which is
            empty, is removed when it can be.
    """
    capture.parent.mkdir(parents=True, exist_ok=True)
    printed = open(capture, "xb", opener=_PRIVATE_OPEN)  # "x": a new file, this call's alone
    try:
        with guest.helper(), _naming(cmd[0]):
            start_process_group(
                process,
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=printed,
                stderr=subprocess.DEVNULL,
                env=guest.helper_env(),
            )
    except Exception:
        # The command has not run: it could not be started.  (A Stop is no ``Exception``:
        # raised once the command runs, it leaves the file.)  Our handle is closed first,
        # since Windows does not delete an open file.
        with suppress(OSError):
            printed.close()
        _discard_empty(capture)
        raise
    finally:
        # The command has its own handle on the file: an error closing ours changes
        # nothing for it, and does not stand in for the outcome of the launch.
        with suppress(OSError):
            printed.close()


def _ended_by_itself(process: subprocess.Popen[Any], limit: float) -> bool:
    """Wait at most *limit* seconds for *process* to end.

    The process is looked at without being reaped, which keeps its group
    id its own until :func:`_end_group` has ended the group.  A Stop of
    the tool call is raised between two looks (``ToolCallInterrupted``);
    one that arrives as the process ends is not raised here, and the
    call returns its result, which holds every message.

    Args:
        process: A process started by :func:`_start_capture`.
        limit: Seconds it may run.

    Returns:
        ``False`` when the process is still running after *limit* seconds.
    """
    deadline = time.monotonic() + limit
    while not exited_unreaped(process):
        if time.monotonic() >= deadline:
            return False
        raise_if_interrupted()
        time.sleep(_POLL_SECONDS)
    return True


def _end_group(process: subprocess.Popen[Any]) -> bool:
    """End what is left of the process group of *process*; return whether that could be done.

    Called once signal-cli has ended, has run out of time, or the call is
    being stopped or has failed; *process* may not have started.  Whatever
    its group still runs gets a ``SIGTERM`` first, so a signal-cli that
    handles it can finish the message it is printing, and is killed when
    it is still there 5 s later: nothing prints into the capture after
    this.  A Stop raised meanwhile waits for the end of it, so the kill is
    not skipped.  (A Stop raised while signal-cli is being started leaves
    nothing for this to end: ``start_process_group`` kills at once what
    it has just started, and what that printed is in the file all the
    same.)

    Returns:
        ``False`` for a process that was reaped already: by the launch
        that failed or by an earlier call of this, which leave nothing
        running, or by someone else (the kernel where the program ignores
        ``SIGCHLD``, another wait).  Its pid, the id of its group, may be
        a stranger's by then, so the group is not signalled, and what it
        started may still print.
    """
    if getattr(process, "pid", None) is None:
        return True  # not started
    if pid_handed_on(process):
        return False
    call_without_injection(terminate_process_group, process)
    return True


def _refuse_constant(name: str) -> Any:
    """Refuse *name* (``NaN``, ``Infinity``, ``-Infinity``), which ``json`` reads and JSON lacks."""
    raise ValueError(f"{name} is not JSON")


def _line_view(line: bytes) -> str:
    """Return the JSON text that shows *line*, a line of a capture, in a result.

    The line loses its terminator, a newline with the carriage return
    right before it when there is one, and nothing else; a byte that is
    not valid UTF-8 becomes U+FFFD.  A line that is JSON is shown as its
    value, any other as its text: whatever it is, signal-cli printed it
    for a message that cannot be received again.  Text it is as well when
    ``json`` cannot read it or write it back as JSON: an integer of more
    digits than the interpreter converts (a plain ``ValueError``), nesting
    too deep (``RecursionError``), a ``NaN`` or an ``Infinity`` (refused
    as the line is read, where a second value for the same key cannot
    hide it), a number too large for a float (it would be written back
    as ``Infinity``).  The line is encoded here, once: the result is put
    together from these texts, so no line can make it invalid.
    """
    ended = line[:-2] if line.endswith(b"\r\n") else line.removesuffix(b"\n")
    text = ended.decode("utf-8", errors="replace")
    try:
        return json.dumps(json.loads(text, parse_constant=_refuse_constant), allow_nan=False)
    except (ValueError, RecursionError):
        return json.dumps(text)


def _capture_result(capture: Path, stopped_after: int | None) -> str:
    """Return the ``receive_messages`` result for what signal-cli printed into *capture*.

    Called once signal-cli's process group is gone, so the file is
    complete.  Every line (signal-cli ends each message with a newline) is
    one message, in the order printed.  A capture that holds anything
    stays as it is, whatever the result shows of it, and the result names
    it; an empty one is removed when it can be.

    Args:
        capture: The file signal-cli printed into.
        stopped_after: Seconds after which signal-cli was stopped, ``None``
            when it ended by itself.

    Returns:
        JSON string with the messages, or with the error when signal-cli
        was stopped without having printed anything.

    Raises:
        OSError: When the capture cannot be read.
    """
    with capture.open("rb") as printed:
        lines = list(printed)  # split at newlines only: a lone carriage return ends no line
    _discard_empty(capture)  # nothing printed, nothing to keep; a file that holds anything stays
    if lines:
        warning: dict[str, str] = {}
        if stopped_after is not None:
            warning["warning"] = _STOPPED_WARNING.format(seconds=stopped_after)
        return _saved_batch_result(capture, [_line_view(line) for line in lines], warning)
    if stopped_after is None:
        return json.dumps({"ok": True, "messages": []})
    error = f"signal-cli printed nothing in {stopped_after} s and was stopped"
    return json.dumps({"ok": False, "error": error})


def _saved_batch_result(capture: Path, views: list[str], warning: dict[str, str]) -> str:
    """Return the result for *capture*, a file that holds something: a view of it, and its name.

    Args:
        capture: The file holding what signal-cli printed.
        views: The JSON text of every line of it (:func:`_line_view`), in the order printed.
        warning: The result's ``warning`` entry, empty when there is none.

    Returns:
        JSON string with the file's path and as many of the first
        messages as fit in ``_RESULT_MAX_CHARS`` characters.
    """
    report: dict[str, Any] = {
        "ok": True,
        "total": len(views),
        "shown": 0,
        "saved_to": capture.as_posix(),
        "note": _SAVED_NOTE,
        **warning,
    }
    # The length of the result without the digits of "shown" and with no message: each
    # message adds its JSON and, after the first, a ", ".
    size = len(json.dumps(report)) - len("0") + len(', "messages": []') - len(", ")
    shown = 0
    for view in views:
        size += len(view) + len(", ")
        if size + len(str(shown + 1)) > _RESULT_MAX_CHARS:
            break
        shown += 1
    report["shown"] = shown
    # Put together as ``json.dumps`` would write it: no message is encoded a second time.
    return f'{json.dumps(report)[:-1]}, "messages": [{", ".join(views[:shown])}]}}'


def _capture_entries(capture: Path, own_number: str) -> list[dict[str, Any]]:
    """Return the channel messages of what a gateway's signal-cli printed into *capture*.

    Called once :func:`_end_group` has reported signal-cli's process group
    ended: the file is taken as complete.  Every line that is JSON is
    handed to :func:`_envelope_entry`, in the order printed; a blank line
    is nothing.  As in a ``receive_messages`` result (:func:`_line_view`),
    a byte that is not valid UTF-8 becomes U+FFFD, and a line is not JSON
    when ``json`` cannot read it or when it holds a ``NaN`` or an
    ``Infinity``, which ``json`` reads and JSON lacks.  A line nested too
    deep for the interpreter to make an entry of what ``json`` read counts
    as not JSON too.  Such a line costs no other line.  A gateway receives
    every minute, so the file is removed here, once every line of it has
    been handed on as it was printed: its messages are the caller's now.
    (One that cannot be removed is left at that.)  A file with a line that
    was not, being no JSON (the last line of a signal-cli that was stopped,
    cut short) or having lost a byte to U+FFFD, stays; a warning names the
    file, which is not read again.

    Args:
        capture: The file signal-cli printed into.
        own_number: The account's phone number.

    Raises:
        OSError: When the capture cannot be read; it stays.
    """
    with capture.open("rb") as printed:
        lines = list(printed)  # split at newlines only, as in ``_capture_result``
    entries: list[dict[str, Any]] = []
    inexact = 0  # the lines that were not handed on as they were printed
    for line in lines:
        if not line.strip(b" \t\r\n"):  # JSON's white space
            continue
        text = line.decode("utf-8", errors="replace")
        try:
            data = json.loads(text, parse_constant=_refuse_constant)
            entry = _envelope_entry(data, own_number)
        except (ValueError, RecursionError):
            inexact += 1
            continue
        if text.encode() != line:  # a byte was replaced
            inexact += 1
        if entry is not None:
            entries.append(entry)
    if inexact:
        logger.warning(
            "%d of the %d line(s) signal-cli printed are not JSON, or not UTF-8: kept in %s",
            inexact,
            len(lines),
            capture,
        )
    else:
        with suppress(OSError):
            capture.unlink()
    return entries


def _link_instructions(session: SignalLinkSession, opened_in: str = "") -> str:
    """Build the agent-facing hand-off text for a started link session.

    The QR code is included as a fenced code block so that Markdown
    renderers keep it monospaced and its rows intact.

    Args:
        session: The pending link session.
        opened_in: Where :func:`~kiss.core.browser_handoff.open_for_user`
            put the black-on-white QR page: ``BROWSER_TAB`` (streamed to
            every KISS surface), ``DEFAULT_BROWSER`` (on this machine)
            or ``""`` (nowhere).
    """
    minutes = max(session.expires_in // 60, 1)
    scan = (
        "Ask them to open Signal on their phone > Settings > Linked devices > Link "
        "new device, scan the code, and reply here when done (the code is valid for "
        f"about {minutes} minutes). 2) Call finish_signal_auth(); if it returns "
        "'pending', wait a few seconds and call it again. Nothing has to be pasted "
        "back.\n\n```text\n" + session.qr_text + "\n```"
    )
    if opened_in == BROWSER_TAB:
        return (
            "Connect Signal the way Signal Desktop links: the USER scans a QR code "
            "with their phone; you only tell them where it is. Never ask for the "
            "user's phone number, PIN, or a verification code. The QR page is already "
            "open, black on white, in the Browser tab that every KISS surface has just "
            "switched to, so the user is looking at it: do NOT ask them to open a URL "
            "or a file. Steps: 1) Call ask_user_question() telling the user to scan the "
            "QR code shown in the Browser tab, and include the same QR code below "
            "EXACTLY as given inside the same fenced code block as a fallback (it must "
            f"stay monospaced with every row intact). {scan}"
        )
    if opened_in == DEFAULT_BROWSER:
        opened = (
            f"The QR page {session.page} has just been opened in the user's default "
            "browser on this machine, black on white and ready to scan. "
        )
    else:
        opened = ""
    return (
        "Connect Signal the way Signal Desktop links: the USER scans a QR code "
        "with their phone; you only relay it. Never ask for the user's phone "
        f"number, PIN, or a verification code. {opened}Steps: 1) Call "
        "ask_user_question() showing the user the QR code below EXACTLY as given, "
        "inside the same fenced code block (it must stay monospaced with every row "
        "intact; if the chat uses a dark theme and the phone cannot read it, tell "
        f"the user to open {session.page} on this computer, which shows it black on "
        f"white). {scan}"
    )


class SignalChannelBackend(ToolMethodBackend):
    """Channel backend for Signal via signal-cli."""

    # Cap on parked envelopes of other chats kept in the channel state;
    # beyond it the OLDEST of them are dropped (with a log).
    _QUEUE_MAX = 500
    # Seconds a gateway's ``signal-cli receive`` may run before it is stopped.
    _RECEIVE_DEADLINE: float = 30

    def __init__(self) -> None:
        self._phone_number: str = ""
        self._signal_cli: str = "signal-cli"
        self._connection_info: str = ""
        self._channel_state: dict[str, Any] | None = None

    def bind_channel_state(self, state: dict[str, Any]) -> None:
        """Receive the channel runner's state dict for envelope parking.

        Called by ``ChannelRunner._run_tick`` right before
        :meth:`poll_messages`.  ``signal-cli receive`` is destructive
        (the server acks every delivered envelope), so envelopes that
        cannot be returned this tick — foreign senders, overflow past
        the poll limit — are parked in ``state["pending_envelopes"]``,
        which the runner persists via ``save_channel_state``.

        Args:
            state: The runner's loaded channel-state dict.
        """
        self._channel_state = state

    def connect(self) -> bool:
        """Load Signal config."""
        cfg = _config.load()
        if not cfg:  # pragma: no branch
            self._connection_info = "No Signal config found."
            return False
        self._phone_number = cfg["phone_number"]
        self._signal_cli = cfg.get("signal_cli_path", "signal-cli")
        self._connection_info = f"Signal configured for {self._phone_number}"
        return True

    def _account_command(self, *args: str) -> list[str]:
        """Return the signal-cli command line that runs *args* as the configured account.

        Global options such as ``-o json`` go in *args* before the
        subcommand: signal-cli rejects them after it.

        Raises:
            kiss.core.guest.Refused: For a guest of the machine, when the
                account, a recipient, a name or a message starts with
                ``-``: signal-cli, which runs outside the sandbox, would
                read it as one of its options (``--attachment=<file>``).
        """
        if guest.active():
            for word in (self._phone_number, *args):
                if word.startswith("-") and word not in _OWN_OPTIONS:
                    raise guest.Refused(
                        f"{word!r} was not given to signal-cli: for a guest of this machine "
                        "an account, a recipient, a name or a message cannot start with '-' "
                        "(signal-cli would read it as one of its options)"
                    )
        return [*_cli_command(self._signal_cli), "-u", self._phone_number, *args]

    def _run_cli(self, *args: str, timeout: int = 30) -> tuple[str, str, int]:
        """Run signal-cli command and return (stdout, stderr, returncode).

        Raises:
            kiss.core.guest.Refused: See :meth:`_account_command`.
        """
        result = _run_signal_cli(self._account_command(*args), timeout)
        return result.stdout, result.stderr, result.returncode

    def _receive(self) -> list[dict[str, Any]]:
        """Run a gateway's ``signal-cli receive`` to its end and return the messages it printed.

        signal-cli prints straight into a new file under ``received/``, as
        for :meth:`receive_messages`, and gets ``_RECEIVE_DEADLINE`` seconds.
        Whether it ends by itself or is stopped then (a long backlog), the
        file is read only once :func:`_end_group` has reported its process
        group ended: every line it wrote until then is in the file, so a
        run that was stopped is handled like one that ended by itself
        (:func:`_capture_entries`).  An interrupt of the tick while
        signal-cli runs or is being ended has it ended as well
        (:func:`_end_group`, called once more if it raises) and leaves the
        file as it is, since nothing of it was handed on.

        Raises:
            Exception: When signal-cli could not be started, which received
                nothing and leaves at most an empty file; when its process
                was reaped elsewhere, so that what it started could not be
                ended and its file, which the error names, cannot be taken
                as complete; when the file cannot be read.  A file that is
                left is not read by a later call.
        """
        name = f"gateway-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex}.jsonl"
        capture = _config.path.parent / "received" / name
        # Held from before signal-cli is started, as in ``receive_messages``.
        process: subprocess.Popen[Any] = object.__new__(subprocess.Popen)
        try:
            cmd = self._account_command("-o", "json", "receive", "--timeout", "5")
            _start_capture(process, cmd, capture)
            ended = _ended_by_itself(process, self._RECEIVE_DEADLINE)
        finally:
            try:
                group_ended = _end_group(process)
            except BaseException:
                # Interrupted as the group was about to be ended: once more, then.
                _end_group(process)
                raise
        if not group_ended:
            raise ChildProcessError(f"{_REAPED_ERROR} {capture}")
        if not ended:
            logger.warning(
                "signal-cli receive was still running after %g s and was stopped; "
                "what it had printed by then is handled",
                self._RECEIVE_DEADLINE,
            )
        return _capture_entries(capture, self._phone_number)

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Receive pending Signal messages via signal-cli.

        ``signal-cli receive`` is a DESTRUCTIVE read: the server acks
        every delivered envelope, so any envelope this method consumes
        but does not surface would be lost permanently.  At the same
        time the channel runner replies to ``channel_id`` (the
        configured chat: a contact's number, a group id, or the
        account's own number for Note to Self), so surfacing an envelope
        of another chat would leak the reply to the wrong chat.  A
        message belongs to the chat it was written in
        (:func:`_envelope_entry`): a message in a group to that group,
        whoever sent it, and never to its sender's direct chat.
        Therefore:

        - With no *channel_id*, ALL received text messages are
          returned (legacy behaviour; the runner's allow-list decides
          which ones to act on).
        - With a *channel_id*, only that chat's envelopes are
          returned (at most *limit* per tick, queued ones first).  The
          rest of the consumed envelopes are parked in the channel
          state bound via :meth:`bind_channel_state`: matching overflow
          beyond *limit* is delivered on subsequent ticks, and
          envelopes of other chats are kept there (capped at
          ``_QUEUE_MAX``, oldest dropped with a log).  That state is
          this gateway's own (one file per chat,
          :func:`~kiss.agents.third_party_agents._channel_agent_utils.derive_state_path`):
          a gateway of another chat does not see what this one parked,
          so two gateways on one account take each other's messages.
        - With a *channel_id* but NO bound state (a custom stateless
          runner), envelopes of other chats are DROPPED with a warning
          log — cross-chat reply leakage must be impossible — and
          *limit* is ignored so matching envelopes are never truncated.

        signal-cli prints straight into a file under ``received/``
        (:meth:`_receive`), so what it has printed does not wait for this
        process to read it: a ``receive`` that is still running at
        ``_RECEIVE_DEADLINE`` (a long backlog) is stopped, and every line
        it wrote until it was ended is handled like those of a run that
        ended by itself.  The file is removed, when it can be, once all
        its lines have been handed on as printed.  One that stays is not
        read again; unless it merely could not be removed, it holds what
        was not handed on as printed (a line that is not JSON or not
        UTF-8; a ``receive`` that could not be ended or read, which
        returns no message; a tick that was interrupted or died).
        """
        try:
            received = self._receive()
        except Exception as e:
            logger.warning("signal-cli receive failed, no message was handled: %s", e)
            return [], oldest
        if not channel_id:
            return received, oldest
        state = self._channel_state
        queued: list[dict[str, Any]] = []
        if state is not None:
            queued = [e for e in state.get("pending_envelopes", []) if isinstance(e, dict)]
        matching = [e for e in queued if _chat_of(e) == channel_id]
        matching += [e for e in received if _chat_of(e) == channel_id]
        if state is None:
            dropped = [e for e in received if _chat_of(e) != channel_id]
            if dropped:
                logger.warning(
                    "Dropping %d Signal envelope(s) from sender(s) other than "
                    "the monitored contact %s (no channel state to park them in): %s",
                    len(dropped),
                    channel_id,
                    sorted({str(e["user"]) for e in dropped}),
                )
            return matching, oldest
        overflow = matching[max(limit, 0) :] if limit > 0 else []
        delivered = matching[: max(limit, 0)] if limit > 0 else matching
        foreign = [e for e in queued if _chat_of(e) != channel_id]
        foreign += [e for e in received if _chat_of(e) != channel_id and not self.is_from_bot(e)]
        if len(foreign) > self._QUEUE_MAX:
            logger.warning(
                "Dropping %d oldest foreign-sender Signal envelope(s): "
                "the pending-envelope queue is capped at %d",
                len(foreign) - self._QUEUE_MAX,
                self._QUEUE_MAX,
            )
            foreign = foreign[-self._QUEUE_MAX :]
        state["pending_envelopes"] = overflow + foreign
        return delivered, oldest

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a Signal message.

        Raises:
            RuntimeError: If signal-cli exits nonzero or reports an error on stderr.
        """
        _, stderr, returncode = self._run_cli("send", "-m", text, *self._recipient(channel_id))
        if returncode != 0 or (stderr and "error" in stderr.lower()):
            raise RuntimeError(f"signal-cli send failed (exit {returncode}): {stderr.strip()}")

    def _recipient(self, chat: str) -> list[str]:
        """Return the signal-cli ``send`` arguments that address *chat*.

        A group id is given with ``-g``; the account's own number is Note
        to Self (``--note-to-self``); anything else is a recipient.
        """
        if _is_group_id(chat):
            return ["-g", chat]
        if chat and chat == self._phone_number:
            return ["--note-to-self"]
        return [chat]

    def is_from_bot(self, msg: dict[str, Any]) -> bool:
        """Check if a message is from the bot (this linked device).

        The bot sends as the account itself, so a message of the account's
        number is the bot's, except a transcript of what the owner sent
        from their phone to a group or to Note to Self (``own``), which is
        the owner writing in the chat.
        """
        return bool(msg.get("user", "") == self._phone_number and not msg.get("own"))

    def send_signal_message(self, recipient: str, message: str) -> str:
        """Send a Signal text message.

        Args:
            recipient: Recipient phone number in E.164 format, a group id
                (from ``list_groups`` or ``create_group``) to post in that
                group, or the account's own number for Note to Self.
            message: Message text to send.

        Returns:
            JSON string with ok status.
        """
        try:
            self.send_message(recipient, message)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def receive_messages(self, timeout: int = 5) -> str:
        """Receive pending Signal messages.

        Signal delivers a message only once, so signal-cli prints straight
        into a file under ``received/`` next to the channel config, and the
        result is a view of that file: what signal-cli printed is still
        there when it has to be stopped at the deadline or by a Stop of
        the call, when a byte is not valid UTF-8 and when a line is not
        valid JSON.  A file that holds anything is never deleted here; the
        user may delete the files in ``received/`` that are no longer
        needed.

        Args:
            timeout: Seconds to wait for messages. Default: 5.

        Returns:
            JSON string.  When nothing was received, an empty "messages"
            list.  Otherwise "messages" holds the first "shown" of the
            "total" lines signal-cli printed (all of them unless the batch
            is too long for one result), one message per line, a line
            that is not valid JSON as text; "saved_to" names the file
            holding every line as printed, and a "warning" says when
            signal-cli had to be stopped.  A failure comes as an "error":
            without "saved_to" when signal-cli could not be started, or
            printed nothing and had to be stopped; with it when the call
            failed once signal-cli had run, since the file may then hold
            messages that were not shown.
        """
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex}.jsonl"
        capture = _config.path.parent / "received" / name
        # Held from before signal-cli is started: whatever is raised from then on, even
        # as the call that starts it returns, the ``finally`` has the process to end.
        process: subprocess.Popen[Any] = object.__new__(subprocess.Popen)
        started = False
        try:
            try:
                limit = max(30, timeout + 10)
                cmd = self._account_command("-o", "json", "receive", "--timeout", str(timeout))
                _start_capture(process, cmd, capture)
                started = True
                ended = _ended_by_itself(process, limit)
            finally:
                try:
                    group_ended = _end_group(process)
                except BaseException:
                    # A Stop that is pending as the group is about to be ended is raised
                    # before Stops are held back, with signal-cli still running: once
                    # more, then.  (After a Stop that was held back and raised at the
                    # end, nothing is left to end.)
                    _end_group(process)
                    raise
            if not group_ended:
                raise ChildProcessError(_REAPED_ERROR)
            return _capture_result(capture, None if ended else limit)
        except Exception as e:
            report = {"ok": False, "error": str(e)}
            if started:
                # signal-cli has run, so the file may hold messages that cannot be
                # received again: whatever went wrong, the result names it.
                # Nothing that can fail (a log call) comes before the return.
                report.update(saved_to=capture.as_posix(), note=_UNREAD_NOTE)
            return json.dumps(report)

    def send_attachment(self, recipient: str, message: str, file_path: str) -> str:
        """Send a Signal message with an attachment.

        Args:
            recipient: Recipient phone number, a group id, or the
                account's own number for Note to Self.
            message: Message text.
            file_path: Local path to the file to attach.  An image or
                file the user attached to the chat is saved in the task's
                scratch dir, and the prompt names its path: pass that.
                A guest of the machine attaches a file the guest may
                read, named by its absolute path.

        Returns:
            JSON string with ok status.
        """
        try:
            # The recipient goes first: signal-cli's ``-a`` takes every
            # word after it as an attachment, so a trailing recipient
            # would be read as a file ("No recipients given").
            with _attachment(file_path) as path:
                _, stderr, returncode = self._run_cli(
                    "send", *self._recipient(recipient), "-m", message, "-a", path
                )
            if returncode != 0 or (stderr and "error" in stderr.lower()):
                return json.dumps({"ok": False, "error": stderr.strip()})
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_contacts(self) -> str:
        """List Signal contacts.

        Returns:
            JSON string with the contact list: each contact's number,
            saved name, Signal profile name and username.
        """
        try:
            stdout, _, _ = self._run_cli("-o", "json", "listContacts")
            try:
                contacts = [_contact_summary(c) for c in json.loads(stdout)]
            except json.JSONDecodeError:
                contacts = []
            return json.dumps({"ok": True, "contacts": contacts})[:8000]
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def update_contact(self, recipient: str, name: str) -> str:
        """Save or rename a contact on the linked Signal account.

        After this the contact can be messaged by *name*: ``list_contacts``
        shows it with that name next to its number.

        Args:
            recipient: Contact phone number in E.164 format.
            name: Name to save the contact under.

        Returns:
            JSON string with ok status.
        """
        try:
            _, stderr, returncode = self._run_cli("updateContact", recipient, "-n", name)
            if returncode != 0:
                return json.dumps({"ok": False, "error": stderr.strip()})
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_groups(self) -> str:
        """List Signal groups.

        Returns:
            JSON string with group list.
        """
        try:
            stdout, _, _ = self._run_cli("-o", "json", "listGroups")
            try:
                groups = json.loads(stdout)
            except json.JSONDecodeError:
                groups = []
            return json.dumps({"ok": True, "groups": groups}, indent=2)[:8000]
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def create_group(self, name: str, members: str = "") -> str:
        """Create a Signal group with the linked account in it.

        The account's owner is a member (and admin) of the new group, which
        shows up on their phone; the group's id is what ``send_signal_message``
        and a task channel (``--channel``) take to post in it.

        Args:
            name: The group's name.
            members: Other members to add, as phone numbers in E.164
                format separated by commas; empty for a group of the
                owner alone.

        Returns:
            JSON string with ok status and the new group's "group_id".
        """
        try:
            name = name.strip()
            others = [m.strip() for m in members.split(",") if m.strip()]
            if not name:
                return json.dumps({"ok": False, "error": "a group needs a name"})
            # signal-cli would read such a word as one of its options: ``-g <id>``
            # among the members would rename an existing group instead.
            dashed = [word for word in (name, *others) if word.startswith("-")]
            if dashed:
                return json.dumps(
                    {"ok": False, "error": f"a name or member cannot start with '-': {dashed}"}
                )
            args = ["-o", "json", "updateGroup", "-n", name]
            if others:
                args += ["-m", *others]
            stdout, stderr, returncode = self._run_cli(*args, timeout=60)
            if returncode != 0:
                return json.dumps({"ok": False, "error": (stderr or stdout).strip()})
            group_id = ""
            with suppress(json.JSONDecodeError, AttributeError):
                group_id = str(json.loads(stdout).get("groupId") or "")
            if not group_id:
                found = _GROUP_CREATED_RE.search(stdout + stderr)
                group_id = found.group(1) if found else ""
            if not group_id:
                return json.dumps(
                    {"ok": True, "warning": "group created; find its id with list_groups"}
                )
            return json.dumps({"ok": True, "group_id": group_id, "name": name})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


class SignalAgent(BaseChannelAgent):
    """Channel agent with Signal CLI tools."""

    channel_system_prompt = (
        "## Signal Authentication\n"
        "1. Call check_signal_auth() first; if it reports ok, use the tools and never "
        "re-run authentication over a working configuration.\n"
        "2. To connect, call authenticate_signal() with no phone number. It runs "
        "`signal-cli link` and returns status 'consent_required' with a QR code "
        "(monospace text, also written to link-qr.html, which it opens for the user "
        "by itself: in the Browser tab on every KISS surface when 'opened_in' is "
        "'browser_tab', else in the user's default browser on this machine when it "
        "can) and its sgnl:// URI.\n"
        "3. The USER completes the linking, exactly like linking Signal Desktop: "
        "follow the tool's 'instructions' and call ask_user_question() telling them "
        "to scan the QR code (in the Browser tab when it is open there — never ask "
        "them to open a URL or file — and always also shown in the chat), by opening "
        "Signal on their phone > Settings > Linked devices > Link new device, then "
        "reply when done. Never ask for the user's phone number, Signal PIN, or an SMS "
        "verification code, and never run `signal-cli register` or `verify`.\n"
        "4. Then call finish_signal_auth(); if it returns 'pending', wait a few seconds "
        "and call it again. Confirm the result with check_signal_auth(). Only when "
        "signal-cli is already registered or linked on this machine may you instead "
        "record its number with authenticate_signal(phone_number=...)."
    )

    def __init__(self) -> None:
        super().__init__("Signal Agent")
        self._backend = SignalChannelBackend()
        cfg = _config.load()
        if cfg:  # pragma: no branch
            self._backend._phone_number = cfg["phone_number"]
            self._backend._signal_cli = cfg.get("signal_cli_path", "signal-cli")

    def _is_authenticated(self) -> bool:
        """Return True if the backend is authenticated."""
        return bool(self._backend._phone_number)

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_signal_auth() -> str:
            """Check if Signal is configured and signal-cli is available.

            Returns:
                Configuration status or instructions.
            """
            if not agent._backend._phone_number:  # pragma: no branch
                return (
                    "Not configured for Signal. Call authenticate_signal() with no phone "
                    "number to link this computer the way Signal Desktop links: it runs "
                    "`signal-cli link` and returns a QR code the user scans with Signal "
                    "on their phone (Settings > Linked devices > Link new device); then "
                    "call finish_signal_auth(). Never ask for the user's PIN or a "
                    "verification code. Requires signal-cli "
                    "(https://github.com/AsamK/signal-cli) to be installed; if it is "
                    "already registered or linked here, record its number with "
                    "authenticate_signal(phone_number=...)."
                )
            try:
                result = _run_signal_cli(
                    [*_cli_command(agent._backend._signal_cli), "--version"], 10
                )
                return json.dumps(
                    {
                        "ok": True,
                        "phone_number": agent._backend._phone_number,
                        "signal_cli_version": result.stdout.strip(),
                    }
                )
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def authenticate_signal(phone_number: str = "", signal_cli_path: str = "signal-cli") -> str:
            """Link this computer to the user's Signal account, or record a number.

            Without ``phone_number`` this runs ``signal-cli link`` and
            returns a ``consent_required`` answer carrying the linking QR
            code (as monospace text, and written to ``link-qr.html``):
            show it to the user (ask_user_question) to scan from Signal on
            their phone, then call finish_signal_auth().  With
            ``phone_number`` the already registered/linked signal-cli
            account is recorded directly.

            Args:
                phone_number: Optional Signal number in E.164 format of an
                    account signal-cli already has.
                signal_cli_path: Path to signal-cli binary. Default: "signal-cli".
                    Ignored for a guest of the machine, who gets the
                    machine's signal-cli (the answer then says so).

            Returns:
                A consent_required JSON answer, a configuration result, or
                an error message.
            """
            if phone_number and not phone_number.strip():
                return "phone_number cannot be empty."
            signal_cli = signal_cli_path.strip() or "signal-cli"
            note: dict[str, str] = {}
            if guest.active() and signal_cli != "signal-cli":
                signal_cli, note = "signal-cli", {"note": _GUEST_CLI_NOTE}
            if phone_number.strip():
                ConsentSession.cancel_active("signal")
                _config.save({"phone_number": phone_number.strip(), "signal_cli_path": signal_cli})
                agent._backend._phone_number = phone_number.strip()
                agent._backend._signal_cli = signal_cli
                return json.dumps(
                    {
                        "ok": True,
                        "message": "Signal configured.",
                        "phone_number": phone_number.strip(),
                        **note,
                    }
                )
            try:
                session = SignalLinkSession(signal_cli)
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})
            session.register()
            opened_in = open_for_user(session.page.as_uri())
            return json.dumps(
                {
                    "ok": True,
                    "status": "consent_required",
                    "verification_uri": session.verification_uri,
                    "qr_page": str(session.page),
                    "qr_text": session.qr_text,
                    "expires_in": session.expires_in,
                    "opened_in": opened_in,
                    "browser_opened": bool(opened_in),
                    "instructions": _link_instructions(session, opened_in),
                    **note,
                }
            )

        def finish_signal_auth() -> str:
            """Complete a linking started by authenticate_signal().

            Call after the user reports that they scanned the QR code;
            the linked account signal-cli reports is stored.

            Returns:
                The configuration result, a pending status while the phone
                has not scanned the code yet, or an error message.
            """
            session, status = ConsentSession.finish("signal")
            if status == "pending":
                return json.dumps(
                    {
                        "ok": False,
                        "status": "pending",
                        "error": "The phone has not linked yet; ask the user to scan the "
                        "code, then call this tool again.",
                    }
                )
            if not isinstance(session, SignalLinkSession) or session.result is None:
                return json.dumps({"ok": False, "error": f"Signal linking failed: {status}"})
            number = str(session.result["phone_number"])
            _config.save({"phone_number": number, "signal_cli_path": session.signal_cli})
            agent._backend._phone_number = number
            agent._backend._signal_cli = session.signal_cli
            return json.dumps({"ok": True, "message": "Signal linked.", "phone_number": number})

        def clear_signal_auth() -> str:
            """Clear the stored Signal configuration.

            Returns:
                Status message.
            """
            ConsentSession.cancel_active("signal")
            _config.clear()
            agent._backend._phone_number = ""
            return "Signal configuration cleared."

        return [check_signal_auth, authenticate_signal, finish_signal_auth, clear_signal_auth]


def _make_backend() -> SignalChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = SignalChannelBackend()
    cfg = _config.load()
    if not cfg:  # pragma: no branch
        print("Not configured. Run: kiss-signal -t 'authenticate'")
        sys.exit(1)
    backend._phone_number = cfg["phone_number"]
    backend._signal_cli = cfg.get("signal_cli_path", "signal-cli")
    return backend


def main() -> None:
    """Run the SignalAgent from the command line with chat persistence."""
    channel_main(
        SignalAgent,
        "kiss-signal",
        channel_name="Signal",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()
