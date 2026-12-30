# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Remote Sorcar machines: the registry and the cross-machine task history.

A *machine* is another ``kiss-web`` daemon the local daemon may query.
The registry lives in ``$KISS_HOME/machines.json`` (mode 0600): each
entry is a name, the ``https://`` URL the machine's daemon is dialled
at, the machine's public signing key and, for a machine that was added
over ssh, its login.  No password is kept there.

A machine is who its key says (:func:`own_key`: one signing key pair
per KISS home).  Adding a machine (:func:`add_and_introduce`) enrols
this one there with a single request: this machine's card (name, URL,
key), the cards of the machines registered here and the e-mail
addresses of this machine's users, which the caller names
(:func:`enrol_request`).  The other daemon registers the cards, lets
those users sign in and answers with its own card
(:func:`kiss.server.machine_enrolment.admit`).  The request reaches it
in one of two ways:

- ``user@host`` (an *SSH machine*): one ``ssh`` login puts the request
  into the inbox directory of the daemon's home and prints the reply
  the daemon writes there (:mod:`kiss.agents.sorcar.machine_inbox`).
  The login is the credential: only that account can write there.
  ssh is used for nothing else, and no port is forwarded.  The ``ssh``
  client's own configuration applies (``~/.ssh/config`` aliases, keys,
  agent), or the file named by ``$KISS_SSH_CONFIG``; the login must
  work non-interactively (``BatchMode``) and land in a POSIX shell (a
  Windows host whose OpenSSH logs in to PowerShell cannot be an SSH
  machine), and an unknown host key is accepted on first use.
- an ``https://`` URL and the daemon's remote password: both ends
  prove inside the handshake below that they know the password, which
  is neither sent nor stored.

Every later connection (:class:`MachineLink`, and the streams opened
through it) is a WebSocket to the machine's URL: its tunnel URL when
its daemon has one, verified by the system's trust store, else
``https://host:port`` with the daemon's certificate pinned under
``$KISS_HOME/machines/<name>.pem`` (hostname verification is off for a
pin: a daemon's own certificate names its LAN addresses, not
necessarily the one that is dialled).  Inside that WebSocket the two
daemons run the handshake of :mod:`kiss.agents.sorcar.machine_channel`
(a post-quantum key exchange that both machines sign, built from
:mod:`kiss.core.pqc`) and seal every later message with its keys.
What a tunnel's provider or anyone else on the path sees after the
handshake is ciphertext, and a daemon admits a link by the registered
key that signed it, whatever its remote password.

The machines form a mesh: a new machine is given the cards of the ones
registered before it, and each of those is told the new machine's card
over its link (:func:`_meet`; a machine that cannot be reached or has
no address is told after the next handshake with it,
:func:`queued_introductions`).  A new machine that has machines of its
own brings them along: they are added here, and each of them and each
machine registered here is owed the other's card (:func:`_join`).  The
registry holds
:data:`MAX_MACHINES` machines at most, and a machine that another one
introduces gets no name that means this machine (:func:`_free_name`).
:func:`remove_and_tell` ends one pair only: the machine is asked to
forget this one, and the entry, its pin and its queued introductions
go; the other machines keep their own links to it, and a machine that
could not be asked keeps this one registered until it is removed
there.  An entry written by an older version (no key) enrols itself
the first time it is dialled (:func:`_enrol_entry`): over ssh when it
has a login, with its stored password otherwise, which is then dropped
from the file; it and the other machines are then told of each other
as an added machine and the others are.

:func:`merged_history` is what the daemon's ``getHistory`` handler uses
to show the tasks of every machine in the CHATS panel: it asks each
remote daemon for the same page (same query and tag, its own rows only)
over a persistent authenticated WebSocket (:class:`MachineLink`),
stamps every row with its ``machine`` name and the machine's URL, keeps
one copy per task id (a database copied between machines yields the
same ids on both) and re-sorts the union the way the local list is
sorted: running tasks first, then newest first.  The ``/machine`` SEA
(:mod:`kiss.agents.seas.machine.machine_sea`) is the user-facing way to
edit the registry through :func:`add_and_introduce` and :func:`remove_and_tell`.
"""

from __future__ import annotations

import atexit
import http.client
import ipaddress
import json
import logging
import operator
import os
import re
import secrets
import shlex
import socket
import ssl
import subprocess
import threading
import time
import urllib.request
from collections.abc import Buffer, Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlsplit

from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException
from websockets.sync.client import ClientConnection
from websockets.sync.client import connect as _ws_connect

from kiss.agents.sorcar import machine_channel, machine_inbox
from kiss.agents.sorcar.history_columns import host_name
from kiss.agents.sorcar.local_endpoint import (
    LOCAL_ENDPOINT_FILE,
    FrameJoiner,
    call_off_thread,
    dial_off_thread,
    hang_up,
    read_endpoint,
    recv_auth_reply,
    send,
)
from kiss.core import machine_keys, pqc, tls_certs
from kiss.core.config import machine_home, machine_path, read_remote_urls, remote_url_file
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.locked import LockTimeoutError, locked, locked_call
from kiss.core.processes import kill_process_tree, popen_process_group
from kiss.core.utils import atomic_write_text, read_bytes_waiting_for_writer

logger = logging.getLogger(__name__)

MACHINES_FILE = "machines.json"
MACHINE_CERTS_DIR = "machines"
DEFAULT_PORT = 8787
HISTORY_PAGE = 50
"""Rows of a ``getHistory`` page that asks for no ``limit`` (``server._get_history``)."""
HISTORY_MAX_PAGE = 500
"""Most rows a page of the history stream holds, whatever ``limit`` it asks for."""
LOCAL_MACHINE = "__local__"
"""``getHistory``'s ``machine`` value asking for the daemon's own rows only."""
REQUEST_TIMEOUT = 8.0
"""Seconds one remote request may take before the machine counts as down."""
DAEMON_ID = secrets.token_hex(8)
"""This process, as its streams name it to the daemons they dial.

The ``userBrowser`` field of a stream's sealed finish
(:func:`_open_channel`): the daemon at the other end may then ask this
one to open a sign-in page in the browser of this machine
(:mod:`kiss.server.user_browser`).
"""
DIAL_GRACE = 5.0
"""Seconds past its handshake's deadline a link's dial may take to report.

Every step of the handshake ends by that deadline, and closing a socket
the daemon refused takes 2 more at most.  A dial silent after that is
where no timeout runs, in the lookup of the host's name above all, and
is given up on (:meth:`MachineLink._dial`)."""
DNS_TIMEOUT = 2.0
"""Seconds :func:`is_local_machine` waits for a lookup of this host's own name."""
PIN_TIMEOUT = 30.0
"""Seconds :func:`pin_certificate` may take in all, the lookup of the host's name included."""
CERT_MAX_BYTES = 1 << 20
"""The most bytes of ``/ca.crt`` :func:`pin_certificate` accepts (a CA is a few thousand)."""
CORRELATED_REPLIES = frozenset(
    {"models", "history", "myModelsData", "machines", "historyDeleted", "taskTags"},
)
"""The reply types the daemon answers with the request's ``generation`` echoed.

A frame of one of these types that echoes none is not the answer
(:meth:`MachineLink.request`): a list the daemon pushed to every
connection unasked (``myModelsData`` or ``taskTags`` for another
client's edit, ``machines`` for a change of its registry), or the answer to an
earlier request still on its way, which no drain of the frames
already received can tell from the answer.  A daemon says so with
``echoesGeneration`` in its ``auth_ok``; one that does not (an older
version) is read as before, the first frame of the type being the
answer.
"""
DOWN_BACKOFF = 30.0
"""Seconds a cached link waits before trying a machine again, at most.

The wait starts at :data:`FIRST_BACKOFF` and doubles with every
failure in a row up to this, so a machine that is only briefly out
of reach (the laptop just woke, Wi-Fi is not back yet) is tried again
within seconds while one that is really down is not dialled on every
CHATS refresh.  A rejected password waits the full time from the first
failure: the remote daemon locks a client out after a few wrong
passwords in a row."""
FIRST_BACKOFF = 5.0
"""Seconds a cached link waits after a first failure (see :data:`DOWN_BACKOFF`)."""
SLEEP_GAP = 30.0
"""Seconds the wall clock may run ahead of the monotonic clock before the host counts as slept.

:func:`forget_after_sleep` compares the two clocks: the monotonic one
(``mach_absolute_time`` on macOS, ``CLOCK_MONOTONIC`` on Linux) stops
while the host sleeps and the wall clock does not, so the difference
is the time slept.  Sleeps shorter than this leave the connections
alone: the remote daemon closes a socket whose pings go unanswered
for 25 s, so a shorter sleep may well have kept them.
"""
LINK_PING_INTERVAL = 20.0
"""Seconds between the keepalive pings a link's sockets send the remote daemon."""
LINK_PING_TIMEOUT = 20.0
"""Seconds a keepalive ping may go unanswered before the socket counts as dead."""
SSH_TIMEOUT = 30.0
"""Seconds an ``ssh`` login may take before the command it runs starts."""
REGISTRY_LOCK_TIMEOUT = 60.0
"""Seconds :func:`registry_lock` waits for another holder before giving up.

A holder rewrites the registry and closes the cached links, which may
wait for a dial in flight.
"""
REGISTRY_LOCK_SLICE = 0.2
"""Seconds a dial waits for the registry lock in one piece (:meth:`MachineLink._with_key`).

All that a card that was told waits to leave the queue (:func:`_took`)."""
ENROLL_TIMEOUT = SSH_TIMEOUT + machine_inbox.WAIT_SECONDS
"""Seconds an enrolment over ssh may take: the login, and the daemon's reply in its inbox."""
FORGET_TIMEOUT = 3.0
"""Seconds :func:`remove_and_tell` waits for the machine to forget this one."""
SSH_CONFIG_ENV = "KISS_SSH_CONFIG"
"""Environment variable naming an ``ssh`` config file to use instead of the user's."""
KEY_MAX_CHARS = 1 << 14
"""The most characters a card's ``key`` may have (a signing key is a few thousand)."""

URL_MAX_CHARS = 2048
"""The most characters a card's ``name`` or ``url`` may have."""

AT_MAX_CHARS = 20
"""The most digits a card's ``at`` may have (the nanoseconds since 1970 take 19)."""

SIG_MAX_CHARS = 1 << 14
"""The most characters a card's ``sig`` may have (a signature is a few thousand bytes)."""

CARD_CONTEXT = b"kiss-machine-card|v1"
"""What a machine's signature of its own card is for (:func:`own_card`), as
:func:`kiss.core.pqc.sign` is told."""

MAX_CARDS = 1000
"""The most machines one enrolment request or one introduction may name."""

RENAME_REFUSED = "Registered machines cannot be renamed."
"""The reply to an older client, or to an add of a registered key under a new name."""

MAX_MACHINES = 1000
"""The most machines the registry holds: no add, enrolment or introduction makes it larger."""

_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")


class MachineError(Exception):
    """A registry or connection problem, with a message fit for the user."""

    backoff = 0.0
    """Seconds the link that failed leaves its machine alone for, when the
    failure itself says so (:meth:`MachineLink._fail`): a refused key or
    password.  0.0 otherwise: the usual ladder."""


class AddedUnreachableError(MachineError):
    """A machine was added and its daemon cannot be dialled; the message says both.

    Raised by :func:`add_and_introduce` with the machine registered
    and introduced all the same.
    """


@dataclass
class Machine:
    """One registered remote daemon.

    Attributes:
        name: Short label shown in the CHATS panel (``[A-Za-z0-9._-]``).
        url: The ``https://`` URL the daemon is dialled at: its tunnel
            URL, or ``https://host:port`` for one reached directly.
            Empty for a machine that gave no address when it enrolled
            here (no daemon ran there): it may link to this machine,
            and cannot be dialled.
        password: The remote password an older version stored for a
            URL machine.  Read from such an entry only, used once to
            enrol it and dropped from the registry then; no password is
            stored for any other machine.
        ssh: ``user@host[:port]`` of a machine added over ssh, empty
            otherwise.  Kept for what runs plain ``ssh`` commands on
            the machine (``Bash(machine=)``, ``/install``,
            ``/sync_history_and_memory``); no link uses it once the
            machine is enrolled.
        key: Its public signing key as base64 text: who the machine is
            (:mod:`kiss.agents.sorcar.machine_channel`).  Empty only
            for an entry an older version wrote, which enrols at its
            first use (:meth:`MachineLink._with_key`).
        at: When the machine last told this one where it is dialled,
            by its own clock: the ``at`` of the newest card of its own
            that was taken here (:func:`own_card`).  Empty when it
            never said.  Not part of what makes two entries equal.
        sig: The machine's signature of *at* and *url*, when it signed
            the card that named them: the cards this machine gives of
            it carry the signature on (:func:`card_of`).  Empty for an
            address it did not sign, as one with a pinned certificate.
            Not part of what makes two entries equal.
    """

    name: str
    url: str = ""
    password: str = ""
    ssh: str = ""
    key: str = ""
    at: str = field(default="", compare=False)
    sig: str = field(default="", compare=False)

    def address(self) -> str:
        """Return the address the user registered (``ssh user@host`` or the URL)."""
        return f"ssh {self.ssh}" if self.ssh else self.url

    def cert_file(self) -> Path:
        """Return the path of the certificate pinned for this machine."""
        return machine_home() / MACHINE_CERTS_DIR / f"{self.name}.pem"

    def fingerprint(self) -> str:
        """Return the short fingerprint of the machine's key, for a person to compare.

        The first 16 hexadecimal characters of the digest of the key
        (:func:`key_fingerprint`); empty for an entry without a key.
        """
        return key_fingerprint(self.key)


def key_fingerprint(key: str) -> str:
    """Return the short fingerprint of the public signing key *key* (base64 text).

    Returns:
        The first 16 hexadecimal characters of the key's digest in
        groups of four (``1a2b-3c4d-5e6f-7a8b``); empty when *key* is
        empty or no base64 text.
    """
    try:
        digest = pqc.digest(machine_channel.decoded(key))[:16]
    except machine_channel.ChannelError:
        return ""
    return "-".join(digest[i:i + 4] for i in range(0, 16, 4))


def not_the_machine(machine: Machine, fingerprint: str, address: str) -> str:
    """Return why a command for the machine a page listed is not for *machine*.

    A page names a machine by the name its list showed.  Another
    machine may have that name by the time the command is run (the
    listed one was removed, and that one registered under the name
    since), so the page says the fingerprint and the address it
    listed too, and what its user confirmed for one machine is not
    done to another.  The two are one machine by the fingerprint, or
    by the address while either has no key (an entry of an older
    version, not reached since).

    Args:
        machine: The machine registered under the name now.
        fingerprint: The fingerprint the page listed
            (:meth:`Machine.fingerprint`); empty for a machine it
            listed without a key.
        address: The address the page listed (:meth:`Machine.address`).
            Empty, as *fingerprint* is, from a caller that means
            whichever machine has the name.

    Returns:
        The refusal for the user; empty when *machine* is the one meant.
    """
    if not fingerprint and not address:
        return ""
    known = machine.fingerprint()
    same = known == fingerprint if known and fingerprint else machine.address() == address
    if same:
        return ""
    return f"{machine.name} is another machine now than the one listed: nothing was done to it"


def ws_url(url: str) -> str:
    """Return the WebSocket endpoint of the daemon at *url* (``wss://host[:port]/ws``)."""
    return "wss://" + url[len("https://"):].rstrip("/") + "/ws"


@dataclass
class HistoryPage:
    """Rows of a history reply and the date range of the history they come from."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    date_min: float | None = None
    date_max: float | None = None


def machines_file() -> Path:
    """Return the registry path, ``$KISS_HOME/machines.json``.

    The same ``Path`` every time for the same home
    (:func:`~kiss.core.config.machine_path`): every frame of a link and
    every forwarded command ``stat`` the registry, and joining the path
    anew cost twice the ``stat``.
    """
    return machine_path(MACHINES_FILE)


def local_machine_name() -> str:
    """Return this host's short name, the label of the local daemon's rows."""
    return host_name()


def load_machines() -> list[Machine]:
    """Return the registered machines in registration order ([] when none).

    A read that meets :func:`save_machines` swapping the file in waits
    for it (:func:`~kiss.core.utils.read_bytes_waiting_for_writer`):
    Windows denies the ``open`` for that moment, and the registry must
    not read as empty then.
    """
    return _machines(_registry_file())


def _machines(registry: dict[str, Any]) -> list[Machine]:
    """Return the machines that the document *registry* lists (:func:`_registry_file`)."""
    listed = registry.get("machines")
    machines: list[Machine] = []
    for item in listed if isinstance(listed, list) else ():
        if not isinstance(item, dict) or not item.get("name"):
            continue
        key = str(item.get("key", ""))
        if not item.get("url") and not item.get("ssh") and not key:
            continue
        machines.append(Machine(
            name=str(item["name"]), url=str(item.get("url", "")),
            # Only an entry without a key (an older version's) still has
            # the password it enrols with.
            password="" if key else str(item.get("password", "")),
            ssh=str(item.get("ssh", "")), key=key,
            at=str(item.get("at", "")), sig=str(item.get("sig", "")),
        ))
    return machines


def _registry_file(strict: bool = False) -> dict[str, Any]:
    """Return what ``machines.json`` holds: ``{}`` when it is missing or no JSON object.

    ``machines`` is the list of the registered machines and
    ``introductions`` the cards each of them has yet to be told
    (:func:`queued_introductions`).

    Args:
        strict: Refuse a file that is there and cannot be read, or is
            no JSON, instead of taking it for ``{}`` as a listing
            does: for a caller that writes the registry back
            (:func:`_registry`), whose write would replace every
            machine and every card of that file.

    Raises:
        MachineError: *strict*, and the file cannot be read or is no JSON.
    """
    try:
        raw = _registry_json()
    except MachineError:
        if strict:
            raise
        return {}
    return raw if isinstance(raw, dict) else {}


def _registry_json() -> Any:
    """Return the JSON that ``machines.json`` holds: ``{}`` when there is no file.

    Raises:
        MachineError: The file is there and cannot be read or is no JSON.
    """
    try:
        return json.loads(read_bytes_waiting_for_writer(machines_file()).decode("utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise MachineError(f"the machine registry cannot be read: {exc}") from exc


def _checked_registry() -> dict[str, Any]:
    """Return what ``machines.json`` holds, for a caller that takes it for all the file has.

    A write of the registry replaces the file (:func:`save_machines`),
    and a host name observed before records named an address is bound
    to the address its name is registered at (:func:`_bound`).  A
    listing takes JSON of another shape than a registry's for no
    machine and no card, and so does an edit until it writes
    (:func:`_registry`): the write would put that over whatever the
    file holds, and the binding would find every name unregistered.

    Raises:
        MachineError: The file is there and cannot be read, is no
            JSON, or is no object whose ``machines`` is a list and
            whose ``introductions`` is an object.
    """
    raw = _registry_json()
    if not (
        isinstance(raw, dict)
        and isinstance(raw.get("machines", []), list)
        and isinstance(raw.get("introductions", {}), dict)
    ):
        raise MachineError(
            f"the machine registry cannot be read: {machines_file()} holds JSON of "
            "another shape; fix or remove it"
        )
    return raw


def _registry() -> tuple[list[Machine], dict[str, list[dict[str, Any]]]]:
    """Return the machines and the queued introductions, for a change of the registry.

    Both from one read of the file: what a caller that holds the
    registry lock (:func:`registry_lock`) writes back is that
    registry with its change.  JSON of another shape than a
    registry's reads as no machine and no card, as it lists: a change
    that finds nothing to write leaves it alone, and one that writes
    is refused then (:func:`save_machines`).

    Raises:
        MachineError: The file is there and cannot be read or is no
            JSON (:func:`_registry_file`): nothing is written over it.
    """
    registry = _registry_file(strict=True)
    return _machines(registry), _introductions(registry)


def queued_introductions() -> dict[str, list[dict[str, Any]]]:
    """Return the cards each registered machine has yet to be told, by the machine's key.

    The write that registers a machine queues its card for every
    other machine, and theirs for it (:func:`_replace`); a card
    leaves the queue once its machine took it (:func:`_took`).  A
    machine that could not be reached when another one was added
    (:func:`add_and_introduce`), or that has no address to be dialled
    at, is told about it after the next successful handshake with it
    (:meth:`MachineLink.request`).  By its key, which is what a
    machine is: its name and its address may change before it is
    told.  Only the machines with something to be told are listed.
    """
    return _introductions(_registry_file())


def _introductions(registry: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Return the cards that the document *registry* queues (:func:`_registry_file`)."""
    queued = registry.get("introductions")
    return {
        str(key): [card for card in cards if isinstance(card, dict)]
        for key, cards in (queued.items() if isinstance(queued, dict) else ())
        if isinstance(cards, list) and cards
    }


def _without(
    queued: dict[str, list[dict[str, Any]]], gone: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Return the cards of *queued* that are not in *gone*, both by the key of their machine."""
    left = {
        key: [card for card in cards if card not in gone.get(key, [])]
        for key, cards in queued.items()
    }
    return {key: cards for key, cards in left.items() if cards}


def machine_host(machine: Machine) -> str:
    """Return the host of *machine*'s address (the URL's hostname, or the SSH login's)."""
    return _hostname(machine.url or "ssh://" + machine.ssh)


def machine_hosts(machine: Machine) -> set[str]:
    """Return every host *machine* is known by: its URL's and, for an SSH machine, its login's.

    The two differ when the login names an ssh config alias that
    enrollment resolved (:func:`ssh_host`) into the URL.
    """
    hosts = {machine_host(machine)}
    if machine.ssh:
        hosts.add(_hostname("ssh://" + machine.ssh))
    hosts.discard("")
    return hosts


def _hostname(url: str) -> str:
    """Return the hostname of *url* ('' when it has none or is malformed)."""
    try:
        return urlsplit(url).hostname or ""
    except ValueError:
        return ""


def is_local_machine(name_or_host: str) -> bool:
    """Return whether *name_or_host* names this machine.

    True for :data:`LOCAL_MACHINE`, ``localhost``, this host's name
    (short or fully qualified, see :func:`local_machine_name`), a
    loopback address, or an address of one of this host's interfaces
    (whatever DNS says: a VPN or container bridge address counts).
    Case-insensitive; IPv6 brackets and spelling are normalised.

    The fully qualified name and a link-local IPv6 address are known
    through a lookup of this host's name, which a resolver may never
    answer: each lookup is waited for :data:`DNS_TIMEOUT` seconds
    (:func:`~kiss.agents.sorcar.local_endpoint.call_off_thread`), and
    one that has not answered by then, or had no thread to run on,
    matches nothing.
    """
    text = name_or_host.strip().strip("[]").lower()
    if not text:
        return False
    if text in {LOCAL_MACHINE, "localhost", local_machine_name().lower(),
                socket.gethostname().lower()}:
        return True
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        # A host name that is not the short name: only now pay for the
        # reverse lookup.
        try:
            return text == call_off_thread(socket.getfqdn, DNS_TIMEOUT).lower()
        except (OSError, RuntimeError):  # no answer in time; out of threads
            return False
    if address.is_loopback:
        return True
    # An address is this host's when a socket can be bound to it (no
    # packet is sent); the one portable way to ask the interfaces.
    family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_DGRAM) as probe:
            probe.bind((str(address), 0))
            return True
    except OSError:
        pass
    # A link-local IPv6 address cannot be bound without its interface
    # (`fe80::1%en0`); the host's own name still resolves to it, scope
    # and all, so ask DNS last.
    try:
        resolved = call_off_thread(
            partial(socket.getaddrinfo, socket.gethostname(), None), DNS_TIMEOUT,
        )
    except (OSError, RuntimeError):
        return False
    bare = ipaddress.ip_address(str(address).split("%")[0])
    return any(
        ipaddress.ip_address(str(info[4][0]).split("%")[0]) == bare for info in resolved
    )


def find_machine(name_or_host: str) -> Machine | None:
    """Return the registered machine called *name_or_host*, or the one at that host.

    A host (a name or an IP address, an IPv6 one with or without
    brackets) matches the hostname of a machine's URL or the host of an
    SSH machine's ``user@host`` login (:func:`machine_hosts`); a name
    wins over a host.  ``None`` when no machine matches.
    """
    text = name_or_host.strip()
    host = text.strip("[]").lower()
    machines = load_machines()
    for machine in machines:
        if machine.name == text:
            return machine
    for machine in machines:
        if host and host in {h.lower() for h in machine_hosts(machine)}:
            return machine
    return None


def _entry(machine: Machine) -> dict[str, str]:
    """Return *machine* as its entry of ``machines.json``: its name and the fields it has.

    No password beside a key: only an entry that has yet to enrol keeps
    the one an older version stored.
    """
    fields = {
        "url": machine.url, "ssh": machine.ssh, "key": machine.key,
        "at": machine.at, "sig": machine.sig,
    }
    if not machine.key:
        fields["password"] = machine.password
    return {"name": machine.name, **{name: value for name, value in fields.items() if value}}


def save_machines(
    machines: list[Machine], introductions: dict[str, list[dict[str, Any]]] | None = None,
    *, enrolment: tuple[MachineLink, Machine] | None = None,
) -> None:
    """Write the registry atomically (created 0600); drop the links of machines no longer in it.

    Args:
        machines: The registered machines, in registration order.
        introductions: The cards each machine has yet to be told
            (:func:`queued_introductions`); those the file holds by
            default.  Either way only a machine of *machines* keeps its
            cards: what was queued for a removed one goes with it.
        enrolment: The link enrolling an older entry and its new machine.
            The link takes the key only after the write succeeds, but
            before :func:`close_links` retires links to the old entry.

    Raises:
        MachineError: Nothing was written: the file that the write
            would replace is no registry (:func:`_checked_registry`),
            or the hosts file is no JSON object (:func:`_observations`).
        OSError: The registry was not written: the hosts file is
            locked by another writer (a ``TimeoutError``) or cannot be
            read, or the disk is full.
    """
    path = machines_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    hosts_path = machine_home() / HOSTS_FILE
    with exclusive_file_lock(hosts_path.with_suffix(".lock"), timeout=HOSTS_LOCK_TIMEOUT):
        replaced = _checked_registry()
        queued = _introductions(replaced) if introductions is None else introductions
        keys = {machine.key for machine in machines if machine.key}
        registry: dict[str, Any] = {"machines": [_entry(machine) for machine in machines]}
        kept = {key: cards for key, cards in queued.items() if key in keys and cards}
        if kept:
            registry["introductions"] = kept
        # Bind legacy observations while the old registry is still available.
        # With no known old address, discard them rather than authorise a new daemon.
        records = _bound(_observations(hosts_path), _machines(replaced))
        atomic_write_text(hosts_path, json.dumps(records, indent=2))
        _remember_hosts(records)
        atomic_write_text(path, json.dumps(registry, indent=2), mode=0o600)
    if enrolment is not None:
        link, enrolled = enrolment
        link.machine = enrolled
    close_links(keep=machines)


@contextmanager
def registry_lock(timeout: float = REGISTRY_LOCK_TIMEOUT) -> Iterator[None]:
    """Hold the cross-process lock serialising registry read-modify-writes.

    Raises:
        MachineError: When another holder kept the lock for *timeout*
            seconds (the callers show it as the action's error text).
    """
    path = machines_file().with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as held:
        try:
            held.enter_context(exclusive_file_lock(path, timeout=timeout))
        except TimeoutError as exc:
            raise MachineError("the machine registry is busy, try again") from exc
        yield


def normalize_url(url: str) -> str:
    """Return *url* as ``https://host[:port]``.

    Accepts ``host``, ``host:port``, ``https://host[:port][/path]`` and
    ``wss://host[:port][/ws]``.  A bare ``host`` means the daemon's
    own port, ``8787``; a URL that names no port keeps none (443: a
    tunnel's URL).

    Raises:
        MachineError: When *url* is malformed (a port, a bracket) or names no host.
    """
    text = url.strip()
    bare = "://" not in text
    if bare:
        text = "https://" + text
    try:
        parts = urlsplit(text)
        host, port = parts.hostname, parts.port
    except ValueError as exc:
        raise MachineError(f"'{url}' is not a machine address: {exc}") from exc
    if parts.scheme not in ("https", "wss", "http", "ws") or not host:
        raise MachineError(f"'{url}' is not a machine address; expected https://host:port")
    port = port or (DEFAULT_PORT if bare else 0)
    return f"https://{_bracketed(host)}" + (f":{port}" if port else "")


def _bracketed(host: str) -> str:
    """Return *host* bracketed when it is an IPv6 literal."""
    return f"[{host}]" if ":" in host else host


def is_ssh_address(address: str) -> bool:
    """Return True when *address* names an SSH login (``user@host`` or ``ssh://...``)."""
    text = address.strip()
    return text.startswith("ssh://") or ("@" in text and "://" not in text)


def _ssh_login_invalid(username: str | None, host: str | None) -> bool:
    """Whether parsed ``username``/``host`` are unsafe as an ``ssh`` destination."""
    if not host or host.startswith("-") or (username and username.startswith("-")):
        return True
    fields = host + (username or "")
    return any(ord(ch) <= 32 for ch in fields)


def normalize_ssh(address: str) -> str:
    """Return *address* as ``user@host`` or ``user@host:port``.

    Accepts ``user@host``, ``user@host:port`` and ``ssh://[user@]host[:port]``.

    Raises:
        MachineError: When *address* is malformed or names no host.
    """
    text = address.strip()
    try:
        parts = urlsplit(text if text.startswith("ssh://") else "ssh://" + text)
        host, port = parts.hostname, parts.port
    except ValueError as exc:
        raise MachineError(f"'{address}' is not an SSH address: {exc}") from exc
    if (
        parts.scheme != "ssh"
        or not host
        or _ssh_login_invalid(parts.username, host)
        or parts.path not in ("", "/")
    ):
        raise MachineError(f"'{address}' is not an SSH address; expected user@host[:port]")
    login = f"{parts.username}@{_bracketed(host)}" if parts.username else _bracketed(host)
    ssh = f"{login}:{port}" if port else login
    if not _hostname("ssh://" + ssh):  # as ssh_command and ssh_host read it back
        raise MachineError(f"'{address}' is not an SSH address; expected user@host[:port]")
    return ssh


def default_name(address: str) -> str:
    """Return the machine name implied by *address*: its host, made a valid name."""
    text = address.strip()
    if "://" not in text:
        text = ("ssh://" if is_ssh_address(text) else "https://") + text
    return re.sub(r"[^A-Za-z0-9._-]+", "-", _hostname(text)).strip("._-") or "machine"


def ssh_command(ssh: str, *options: str, command: str = "") -> list[str]:
    """Return the ``ssh`` command line logging into *ssh* (``user@host[:port]``).

    *options* go first (``ssh`` keeps the first value it sees of an
    option, so an ``-o`` among them overrides a default below), the
    destination after them, *command* (if any) last.  Key-based,
    non-interactive login only (``BatchMode``); an unknown host key is
    accepted and remembered on first use; the user's ssh configuration
    applies unless ``$KISS_SSH_CONFIG`` names another, except
    connection multiplexing (``ControlMaster``), which is off so that
    no master process outlives the login.
    """
    try:
        parts = urlsplit("ssh://" + ssh)
        port = parts.port
    except ValueError as exc:
        raise MachineError(f"'{ssh}' is not an SSH address: {exc}") from exc
    host = parts.hostname or ""
    if (
        "://" in ssh
        or _ssh_login_invalid(parts.username, host)
        or parts.path not in ("", "/")
    ):
        raise MachineError(f"'{ssh}' is not an SSH address: invalid host")
    cmd = [
        "ssh", *options, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
        "-o", "ControlMaster=no", "-o", "ControlPath=none", "-o", "LogLevel=ERROR",
    ]
    config = os.environ.get(SSH_CONFIG_ENV)
    if config:
        cmd += ["-F", config]
    if port:
        cmd += ["-p", str(port)]
    cmd.append(f"{parts.username}@{host}" if parts.username else host)
    return cmd + [command] if command else cmd


class _BudgetedSocket(ssl.SSLSocket):
    """A TLS socket whose reads take :data:`REQUEST_TIMEOUT` seconds in all.

    A socket's timeout bounds each read, and ``http.client`` makes as
    many as the peer has pieces to send: one that kept sending a few
    bytes of status line, headers or body held :func:`pin_certificate`
    for as long as it liked.
    """

    _read_by = 0.0  # the monotonic time every read ends by, set at the first

    def recv_into(self, buffer: Buffer, nbytes: int | None = None, flags: int = 0) -> int:
        """Read as ``ssl.SSLSocket.recv_into`` does, in what is left of the budget.

        Args:
            buffer: Where the bytes go.
            nbytes: How many to read at most (None: as many as *buffer* holds).
            flags: The ``recv`` flags; a TLS socket takes none.

        Returns:
            The number of bytes read.

        Raises:
            TimeoutError: When the reads have used the budget up.
        """
        now = time.monotonic()
        self._read_by = self._read_by or now + REQUEST_TIMEOUT
        if now >= self._read_by:
            raise TimeoutError("timed out")
        self.settimeout(self._read_by - now)
        return super().recv_into(buffer, nbytes, flags)


def pin_certificate(url: str) -> str:
    """Fetch and return the PEM to trust for the daemon at *url*.

    Prefers the daemon's local CA (``GET /ca.crt``) so the leaf
    certificate may be renewed later; when the daemon serves no CA (it
    was started with an explicit ``--certfile``), pins the leaf itself.
    The answer to ``/ca.crt`` may take :data:`REQUEST_TIMEOUT` seconds
    and :data:`CERT_MAX_BYTES` bytes at most, whatever sends it, and a
    redirect is not followed: its target could answer on a socket with
    no such budget, and is not the daemon.  The whole fetch has
    :data:`PIN_TIMEOUT` seconds: the lookup of the host's name (or the
    proxy's) comes before any socket and takes no timeout, so the fetch
    runs on a thread this call waits for that long
    (:func:`~kiss.agents.sorcar.local_endpoint.call_off_thread`).

    Raises:
        MachineError: When the daemon cannot be reached, or what answers
            in its place sends no certificate within those bounds.
    """
    try:
        return call_off_thread(partial(_fetch_certificate, url), PIN_TIMEOUT)
    except (TimeoutError, RuntimeError) as exc:  # RuntimeError: out of threads
        raise MachineError(f"Cannot reach {url}: {exc}") from exc


def _fetch_certificate(url: str) -> str:
    """Fetch the PEM for *url*: :func:`pin_certificate`'s work; it tells the bounds and errors."""
    insecure = tls_certs.apply_tls_policy(ssl.create_default_context())
    insecure.check_hostname = False
    insecure.verify_mode = ssl.CERT_NONE
    insecure.sslsocket_class = _BudgetedSocket
    opener = urllib.request.OpenerDirector()  # the environment's proxy and TLS, nothing more
    opener.add_handler(urllib.request.ProxyHandler())
    opener.add_handler(urllib.request.HTTPSHandler(context=insecure))
    try:
        with opener.open(url + "/ca.crt", timeout=REQUEST_TIMEOUT) as resp:
            if 200 <= resp.status < 300:
                pem = resp.read(CERT_MAX_BYTES + 1)
                if len(pem) > CERT_MAX_BYTES:
                    raise MachineError(
                        f"Cannot pin {url}: its /ca.crt is larger than {CERT_MAX_BYTES} bytes",
                    )
                return str(pem.decode("utf-8"))
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise MachineError(f"Cannot reach {url}: {exc}") from exc
    parts = urlsplit(url)
    assert parts.hostname is not None
    try:
        return ssl.get_server_certificate(
            (parts.hostname, parts.port or 443), timeout=REQUEST_TIMEOUT,
        )
    except OSError as exc:
        raise MachineError(f"Cannot read the TLS certificate of {url}: {exc}") from exc



def ssh_host(ssh: str) -> str:
    """Return the host name ``ssh`` (``user@host[:port]``) actually connects to.

    ``ssh -G`` prints the effective configuration, so an alias of the
    user's ssh config resolves to its ``HostName``; the host as typed
    when ssh cannot be asked.
    """
    typed = urlsplit("ssh://" + ssh).hostname or ""
    try:
        run = subprocess.run(
            ssh_command(ssh, "-G"), stdin=subprocess.DEVNULL, capture_output=True,
            timeout=10.0, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return typed
    for line in run.stdout.decode("utf-8", "replace").splitlines():
        key, _, value = line.partition(" ")
        if key == "hostname" and value.strip():
            return value.strip()
    return typed


def own_key() -> pqc.SignKey:
    """Return this machine's signing key pair: who it is to the machines it is linked with.

    Raises:
        MachineError: The machine home has no usable keys and none
            can be made (the reason follows).
    """
    try:
        return machine_keys.machine_sign_key()
    except (OSError, pqc.Unavailable, pqc.Tampered) as exc:
        raise MachineError(f"This machine has no usable key for machine links: {exc}") from exc


def own_fingerprint() -> str:
    """Return the short fingerprint of this machine's own key; empty while it has no usable one.

    What a person compares with the fingerprint another machine shows
    for this one (:func:`key_fingerprint`).
    """
    try:
        return key_fingerprint(machine_channel.encoded(own_key().public))
    except MachineError:
        return ""


def own_address() -> dict[str, Any]:
    """Return where the daemon of this machine is dialled, as that daemon published it.

    The daemon's two files are waited for while it publishes them again
    (on Windows a file cannot be opened while it is being replaced): an
    address read at that moment would name no URL, or no port and no
    certificate, and the machine given it in a card would keep the
    certificate it had pinned.

    Returns:
        ``tunnel``: its tunnel URL, empty without a tunnel.  ``direct``:
        the ``https://host:port`` it is dialled at without one.
        ``port``: its port.  ``cert``: the PEM of the certificate to
        trust for the direct URL (its local CA, or the certificate it
        was started with).  Empty, and 0 for the port, when no daemon
        runs on this machine.
    """
    urls = read_remote_urls(remote_url_file(), wait=True)
    tunnel, direct = urls.get("tunnel", ""), urls.get("direct", "")
    endpoint = read_endpoint(wait=True)
    port, cert = 0, ""
    if endpoint is not None:
        port = _port_of(endpoint.url)
        try:
            cert = Path(endpoint.ca).read_text(encoding="utf-8") if endpoint.ca else ""
        except (OSError, UnicodeError):
            logger.debug("the daemon's certificate %s cannot be read", endpoint.ca, exc_info=True)
    return {
        "tunnel": tunnel if isinstance(tunnel, str) else "",
        "direct": direct if isinstance(direct, str) else "",
        "port": port, "cert": cert,
    }


def _port_of(url: str) -> int:
    """Return the port *url* names, 0 when it names none or is malformed."""
    try:
        return urlsplit(url).port or 0
    except ValueError:
        return 0


def own_card() -> dict[str, str]:
    """Return this machine's card: its name, where its daemon is dialled and its public key.

    The URL is the daemon's tunnel URL while a tunnel runs, else its
    direct one, which comes with the certificate to pin for it
    (``cert``).  A machine whose daemon does not run gives no URL: the
    machine that takes the card can be linked from here, and cannot
    dial back.

    ``at`` says when the card was made, by this machine's clock (the
    nanoseconds since 1970, as text): of two things that a machine
    said of its address, the later one holds.  A card that names the
    tunnel URL is signed as well (``sig``: this machine's key over
    what :func:`_signed_part` returns), so a machine that passes the
    card on proves where this one said it is dialled, and a machine
    that holds an older address takes the new one from it
    (:func:`register_cards`).  The direct URL is not signed.  It is
    this machine's own idea of its address, that of an interface,
    which a machine on another network may not reach: one that
    dialled this machine at another address keeps that address,
    whatever a third machine passes on.

    Raises:
        MachineError: This machine has no usable key (:func:`own_key`),
            or its tunnel URL is no address (:func:`normalize_url`).
    """
    address = own_address()
    key = own_key()
    card = {
        "name": local_machine_name(), "url": address["direct"],
        "key": machine_channel.encoded(key.public), "at": str(time.time_ns()),
    }
    if address["tunnel"]:
        # Spelled the way every machine registers it: the text that is signed.
        card["url"] = normalize_url(address["tunnel"])
        signature = pqc.sign(key, _signed_part(card["at"], card["url"]), CARD_CONTEXT)
        card["sig"] = machine_channel.encoded(signature)
    elif address["cert"]:
        card["cert"] = address["cert"]
    return card


def _signed_part(at: str, url: str) -> bytes:
    """Return the bytes a machine signs of its card: when it made it and its URL.

    Not the name: each machine that registers another one names it
    itself.  No certificate: a card with one is not signed
    (:func:`own_card`), nor taken as signed (:func:`checked_card`).
    """
    return json.dumps([at, url]).encode("utf-8")


def _signed_by(key: bytes, card: Mapping[str, str]) -> bool:
    """Whether the machine with the public *key* signed what *card* says of its address.

    Its ``sig`` over its ``at`` and ``url`` (:func:`own_card`).
    """
    try:
        signature = machine_channel.decoded(card["sig"])
    except machine_channel.ChannelError:  # no signature: none given, or no base64 text
        return False
    try:
        return pqc.verify(key, _signed_part(card["at"], card["url"]), signature, CARD_CONTEXT)
    except pqc.Unavailable:  # pragma: no cover - not with the cryptography this project pins
        return False


def _made(at: str) -> int:
    """Return when the card with the ``at`` *at* was made; 0 for one that does not say."""
    return int(at) if at.isascii() and at.isdigit() else 0


def card_of(machine: Machine) -> dict[str, str]:
    """Return the card this machine gives of the registered *machine*.

    Its name, URL and key as registered here, and as ``cert`` the
    certificate pinned for it, when one is: what another machine needs
    to dial it the way this one does.  Where the machine signed that
    address, its ``at`` and ``sig`` as well (:func:`own_card`): the
    machine that takes the card sees that the machine itself said so.
    """
    return _card(machine, _pin_of(machine))


def _card(machine: Machine, pin: str) -> dict[str, str]:
    """Return the card of *machine* with the certificate *pin* (:func:`card_of`); empty: none.

    A machine signs an address that has no certificate
    (:func:`own_card`).  With a *pin* the card is not what it signed
    (the pin of its name is read now, and *machine* may have been
    read before the address changed), and carries no signature.
    """
    card = {"name": machine.name, "url": machine.url, "key": machine.key}
    if pin:
        card["cert"] = pin
    elif machine.sig:
        card["at"], card["sig"] = machine.at, machine.sig
    return card


def _pin_of(machine: Machine) -> str:
    """Return the certificate pinned for *machine*; empty when none is, or it is no text."""
    try:
        return machine.cert_file().read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return ""  # no pin: the system's trust store verifies its URL


def checked_card(card: object) -> dict[str, str]:
    """Return *card* as a card with every field checked.

    ``name``, ``url``, ``key``, ``cert``, ``at`` and ``sig``.  The
    name is made a valid machine name, the URL normalised
    (:func:`normalize_url`; it may be empty) and the key spelled the
    one way keys are compared in; ``cert`` is empty or a PEM
    certificate the TLS library loads.  ``at`` is empty or the digits
    that say when the machine made the card, and ``sig`` is kept only
    where the card has no certificate and the machine of its key
    signed the address with it (:func:`own_card`): a card that names
    another URL than the machine signed, or a certificate, comes
    back unsigned.

    Raises:
        MachineError: *card* is no object, a field of it is no text or
            too long, or it has no usable key, URL, certificate or
            ``at``.
    """
    if not isinstance(card, dict):
        raise MachineError("a machine's card is not an object")
    name, url, key, cert, at, sig = (
        card.get(part, "") for part in ("name", "url", "key", "cert", "at", "sig")
    )
    if not (
        isinstance(name, str) and isinstance(url, str) and isinstance(key, str)
        and isinstance(cert, str) and isinstance(at, str) and isinstance(sig, str)
    ):
        raise MachineError("a machine's card holds something that is not text")
    if (
        len(name) > URL_MAX_CHARS or len(url) > URL_MAX_CHARS or len(cert) > CERT_MAX_BYTES
        or len(at) > AT_MAX_CHARS or len(sig) > SIG_MAX_CHARS
    ):
        raise MachineError("a field of a machine's card is too long")
    if at and not (at.isascii() and at.isdigit()):
        raise MachineError("a machine's card does not say in digits when it was made")
    try:
        raw = machine_channel.decoded(key) if len(key) <= KEY_MAX_CHARS else b""
    except machine_channel.ChannelError:
        raw = b""
    if not raw:
        raise MachineError("a machine's card has no usable key")
    if cert:
        try:
            ssl.create_default_context(cadata=cert)
        except (ssl.SSLError, ValueError) as exc:
            raise MachineError(f"a machine's card has no usable certificate: {exc}") from exc
    checked = {
        "name": _usable_name(name), "url": normalize_url(url) if url else "",
        "key": machine_channel.encoded(raw), "cert": cert, "at": at, "sig": sig,
    }
    # A machine signs an address that has no certificate (:func:`own_card`).
    if cert or not (checked["url"] and _signed_by(raw, checked)):
        checked["sig"] = ""
    return checked


def _usable_name(name: str) -> str:
    """Return *name* made a valid machine name (``machine`` when nothing of it is usable)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name)[:63].strip("._-") or "machine"


def _own_names() -> set[str]:
    """Return, in lower case, the names that mean this machine (:func:`is_local_machine`).

    :data:`LOCAL_MACHINE`, ``localhost`` and this host's name, short
    and fully qualified; the latter when its lookup answers within
    :data:`DNS_TIMEOUT` seconds.
    """
    names = {LOCAL_MACHINE, "localhost", local_machine_name().lower(), socket.gethostname().lower()}
    try:
        names.add(call_off_thread(socket.getfqdn, DNS_TIMEOUT).lower())
    except (OSError, RuntimeError):  # no answer in time; out of threads
        pass
    return names


def _is_own_address(text: str) -> bool:
    """Whether *text* is an IP address of this host, a loopback one included."""
    try:
        ipaddress.ip_address(text)
    except ValueError:
        return False
    return is_local_machine(text)


def _free_name(name: str, taken: set[str], own: set[str]) -> str:
    """Return *name*, or the first of ``name-2``, ``name-3``, ... that a remote machine may have.

    One that is not in *taken* (the names registered) and does not
    mean this machine: none of *own* (:func:`_own_names`), whatever
    its case, and no address of this host.  A remote machine of such
    a name would be taken for this one (:func:`is_local_machine`),
    and a task for it would run here.

    A *name* that begins with this host's short name and a dot may be
    this host's fully qualified name, whatever *own* holds: which
    name that is takes a lookup (:func:`_own_names`) that may not
    answer while a card is registered and answer once a task is sent.
    It gets a number behind the host name (``node-2.lab`` for
    ``node.lab``), so that no name tried here begins as this host's
    does.
    """
    short = local_machine_name()
    if name.lower().startswith(short.lower() + "."):
        name = f"{name[:len(short)]}-2{name[len(short):]}"[:63]
    candidate, number = name, 1
    while candidate in taken or candidate.lower() in own or _is_own_address(candidate):
        number += 1
        suffix = f"-{number}"
        candidate = name[:63 - len(suffix)] + suffix
    return candidate


def _checked_room(machines: list[Machine], more: int) -> None:
    """Raise unless the registry *machines* has room for *more* machines (:data:`MAX_MACHINES`).

    A change that makes the registry no larger (*more* is not
    positive) always has room.

    Raises:
        MachineError: It has not.
    """
    if more > 0 and len(machines) + more > MAX_MACHINES:
        raise MachineError(
            f"the machine registry is full ({MAX_MACHINES} machines): "
            "remove a machine that is no longer used"
        )


def _put(
    machines: list[Machine],
    machine: Machine,
    pem: str | None,
    introductions: dict[str, list[dict[str, Any]]],
    enrolling: MachineLink | None = None,
) -> None:
    """Write the registry *machines* and the pin of its *machine*; the registry lock is held.

    The pin is published first; a Stop or an error that leaves the
    registry file as it was puts the previous pin back (or removes
    the new one), so the entry the registry still holds keeps the
    certificate it was registered with.

    Args:
        machines: The registry to write; it holds *machine*.
        machine: The machine whose pin changes with this write.
        pem: The certificate to pin for it; empty for none (the
            system's trust store verifies its URL); ``None`` leaves
            the pin as it is.
        introductions: The cards each machine has yet to be told,
            written with the registry (:func:`save_machines`).
        enrolling: The link to give *machine* once registered, if any.
    """
    cert = machine.cert_file()
    try:
        # Whatever bytes the pin holds: a broken one (no text at all) is
        # mended by registering the machine again.
        previous: str | None = cert.read_text(encoding="utf-8", errors="surrogateescape")
    except FileNotFoundError:
        previous = None
    registry = _pin_bytes(machines_file())
    try:
        if pem:
            cert.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(cert, pem)
        elif pem is not None:
            cert.unlink(missing_ok=True)
        enrolment = (enrolling, machine) if enrolling is not None else None
        save_machines(machines, introductions, enrolment=enrolment)
    except BaseException:
        # Unless the registry was written (what failed came after it),
        # it still names the daemon the previous pin verified.  Only
        # its bytes tell: a renewal's entry is listed before and after.
        if _pin_bytes(machines_file()) == registry:
            if previous is None:
                cert.unlink(missing_ok=True)
            else:
                atomic_write_text(cert, previous, errors="surrogateescape")
        raise


def _register(
    machine: Machine, pem: str | None, told: set[str],
    in_place_of: Machine | None = None, pinned: bytes | None = None,
) -> list[Machine]:
    """Register *machine* in place of any entry of its name.

    An add cannot rename a registered key.  *pem* is :func:`_put`'s and
    *told* is :func:`_replace`'s.  With *in_place_of*, the entry
    that is registered again, and *pinned*, what the caller found
    its pin to hold (:func:`_pin_bytes`), only while the registry
    still holds that registration: one that was removed or
    registered anew meanwhile stays as it is (as an entry enrolled
    by its dial does, :meth:`MachineLink._with_key`).

    Returns:
        The registry as it was written: the machines registered at
        that moment, *machine* last.

    Raises:
        MachineError: The registry is busy, cannot be read
            (:func:`_registry`), is full with a machine more
            (:data:`MAX_MACHINES`), the add would rename a registered
            machine, or the registry no longer holds *in_place_of* with
            the pin *pinned*.
        OSError: The pin of *in_place_of* cannot be read (nothing is
            written then), or a file of the registry cannot be
            written (:func:`_put`).
    """
    with registry_lock():
        current, queued = _registry()
        if in_place_of is not None and (
            in_place_of not in current or _pin_bytes(in_place_of.cert_file()) != pinned
        ):
            raise MachineError(
                f"the registration of {in_place_of.name} was changed or removed meanwhile, "
                "and is left as it is"
            )
        return _replace(current, queued, machine, pem, told, in_place_of=in_place_of)


def _replace(
    current: list[Machine],
    queued: dict[str, list[dict[str, Any]]],
    machine: Machine,
    pem: str | None,
    told: set[str],
    *,
    enrolling: MachineLink | None = None,
    in_place_of: Machine | None = None,
) -> list[Machine]:
    """Write the registry *current* with *machine* in place of its entries (:func:`_register`).

    An add cannot change a registered key's name.  A link *enrolling*
    an older entry keeps that entry's name, as does ``/kssync`` when
    it registers *in_place_of* again over its own login.  Another
    entry of the key they learn is a duplicate and goes with its pin.

    The registry lock is held, and *current* and *queued* are what
    the registry holds (:func:`_registry`).  The same write queues the
    introductions that the registration owes
    (:func:`queued_introductions`): the card of *machine* for every
    other machine that has a key, and for *machine* the card of each
    of those whose key is not in *told* (the machines its enrolment
    named to it).  From the moment the registry names *machine*, each
    of the two has a card of the other or has one queued, whatever
    becomes of the caller, which delivers them (:func:`_meet`,
    :func:`_tell_queued`).  A machine of *told* that was registered
    at another address since is not named again: a machine takes a
    new address of one it knows from that machine alone
    (:func:`register_cards`).
    """
    same = [m for m in current if m.name != machine.name and m.key == machine.key]
    if same and enrolling is None and (
        in_place_of is None or in_place_of.name != machine.name
        or in_place_of.address() != machine.address()
    ):
        raise MachineError(
            f"This machine is already registered as {same[0].name!r}. {RENAME_REFUSED}"
        )
    kept = [m for m in current if m.name != machine.name and m.key != machine.key]
    registry = [*kept, machine]
    _checked_room(current, len(registry) - len(current))
    others = [m for m in kept if m.key]
    card = _card(machine, _pin_of(machine) if pem is None else pem)
    owed = {other.key: [card] for other in others}
    owed[machine.key] = [card_of(other) for other in others if other.key not in told]
    _owe(queued, owed)
    _put(registry, machine, pem, queued, enrolling)
    for gone in same:
        # The registry names *machine* now: a pin that cannot go is left
        # behind, so an error of this call means the registry was not written.
        with suppress(OSError):
            gone.cert_file().unlink(missing_ok=True)
    return registry


def _owe(
    queued: dict[str, list[dict[str, Any]]], owed: Mapping[str, list[dict[str, str]]],
) -> None:
    """Queue, in *queued*, the cards *owed* to each machine, by the machine's key.

    A card takes the place of one of the same key that is queued already.
    """
    for key, cards in owed.items():
        named = {new["key"] for new in cards}
        waiting = [old for old in queued.get(key, []) if old.get("key") not in named]
        queued[key] = [*waiting, *cards]


def register_cards(
    cards: Iterable[object], sender: object = None, tell: Iterable[str] = (),
) -> list[str]:
    """Register the machines of *cards* that are not registered here; return the names they got.

    A machine is its key: a card whose key is registered already is
    known whatever its name, and the card of this machine itself is
    skipped.  A new machine gets the name of its card, or a variant
    of it (``name-2``) when another machine has that name or the name
    means this machine (:func:`_free_name`).  A machine that is known
    and has no address takes the one of its card: it gave none when
    it enrolled here, or did not answer at the one it gave
    (:func:`add_and_introduce`).  An address that is registered is
    replaced by the machine's own word alone: its own card
    (*sender*), or a card that it signed (:func:`own_card`) after
    the last thing it said of its address that was taken here
    (:attr:`Machine.at`), whoever passes that card on.  So a machine
    whose tunnel came up is dialled there by every machine that is
    told so, by the machine itself (:func:`announce`) or by a
    machine that added it again, and no other machine can move it:
    an older card that it signed, told once more, changes nothing.
    Every card is checked before any is registered, and none is
    registered when the registry has no room for all the new ones
    (:data:`MAX_MACHINES`).

    With *tell* the cards are one side of an add (:func:`_join`),
    and each machine of *tell* that was registered here before is
    owed them, its own apart: the write that registers the new
    machines queues the cards for it
    (:func:`queued_introductions`), and the caller has it told
    (:func:`tell_owed`).

    Args:
        cards: The cards (:func:`checked_card` says what one holds).
        sender: The card that the machine these cards come from gives
            of itself, from a caller that knows it to be that
            machine's own: the request it enrols with
            (:func:`kiss.server.machine_enrolment.admit`), or an
            introduction over the link that its key was admitted
            with (``machineIntroduce``,
            :meth:`kiss.server.sorcar.ServerApi.machine_introduce`);
            registered before *cards*.  Where it names a URL, a
            machine that is known takes that URL, the certificate
            that comes with it (without one the pin goes) and when
            the card was made, when one of them is not what is
            registered.
        tell: The keys of the machines registered here that are
            owed the cards; one that is not registered is passed
            over.

    Raises:
        MachineError: A card is no card or the registry is full
            (nothing was registered either way), this machine has no
            usable key, or the registry is busy or cannot be read.
    """
    checked = [checked_card(card) for card in ([] if sender is None else [sender]) + list(cards)]
    own = machine_channel.encoded(own_key().public)
    own_names = _own_names()
    added: list[str] = []
    known: list[Machine] = []
    with registry_lock():
        machines, queued = _registry()
        by_key = {machine.key: machine for machine in machines if machine.key}
        _checked_room(machines, len({card["key"] for card in checked} - by_key.keys() - {own}))
        owed: dict[str, list[dict[str, str]]] = {}
        for key in by_key.keys() & set(tell):
            if told := [card for card in checked if card["key"] not in (own, key)]:
                owed[key] = told
        _owe(queued, owed)
        unwritten = bool(owed)
        for index, card in enumerate(checked):
            if card["key"] == own:
                continue
            machine = by_key.get(card["key"])
            listed = machine is not None
            if machine is None:
                name = _free_name(card["name"], {m.name for m in machines}, own_names)
                machine = by_key[card["key"]] = Machine(name=name, key=card["key"])
                machines.append(machine)
                added.append(name)
            else:
                known.append(machine)
            # The machine's own word: its card from itself, or one that it signed
            # after the last thing it said here.
            newer = (sender is not None and index == 0) or (
                bool(card["sig"]) and _made(card["at"]) > _made(machine.at)
            )
            at, sig = (card["at"], card["sig"]) if newer else (machine.at, "")
            if listed and (
                not card["url"] or (machine.url and not newer)
                or (card["url"], card["cert"], at, sig)
                == (machine.url, _pin_of(machine), machine.at, machine.sig)
            ):
                continue
            machine.url, machine.at, machine.sig = card["url"], at, sig
            _put(machines, machine, card["cert"], queued)
            unwritten = False
        if unwritten:  # no card changed the registry: the cards queued are all there is to write
            save_machines(machines, queued)
    # Once for a machine that several cards of the batch name (:func:`_end_back_off`).
    for registration in dict.fromkeys(_registration(machine) for machine in known):
        locked_call(_links_lock, _dial_anew, registration)
    return added


def _dial_anew(registration: _Registration) -> None:
    """Forget the back-off of the cached links to the machine *registration* (under the lock).

    A linked machine named it once more (:func:`register_cards`), or
    it was added again and answered (:func:`add_and_introduce`): it
    knows this machine by now, whatever it refused a link with before.
    """
    _end_back_off(link for key, link in _links.items() if key[:4] == registration)


def _end_back_off(links: Iterable[MachineLink]) -> None:
    """End the back-off that *links* answer with: once for each record, which lanes share.

    A reset for every lane of a machine ended, with the second one,
    the back-off of a failure that the first one had made way for.
    """
    for health in {id(link._health): link._health for link in links}.values():
        health.reset()


def dial_anew(key: str) -> None:
    """End the back-off of the cached links to the registered machine with the key *key*.

    For the daemon that has just admitted a link of that machine
    (:meth:`ServerApi._admit_machine
    <kiss.server.sorcar.ServerApi._admit_machine>`): a machine that
    dials this one is up and has this machine registered, whatever a
    link to it failed or was refused with before.  A machine that is
    added dials the one that adds it as soon as it is enrolled, which
    may be before that one has registered it; refused, it would not
    dial again for :data:`DOWN_BACKOFF` seconds, although the next
    thing it hears is that machine's link.  The card of itself that
    the adding machine tells it then ends the back-off as well
    (:func:`register_cards`) where the card is taken
    (:func:`_send_cards`).

    Args:
        key: The machine's public key, as its registry entry holds it.
    """
    _end_back_off(locked_call(_links_lock, _links_to, key))


def _links_to(key: str) -> list[MachineLink]:
    """Return the cached links to the machine registered with *key* (under the lock).

    Those of every lane.
    """
    return [link for cached, link in _links.items() if cached[2] == key]


def forget_key(key: str) -> str:
    """Remove the registered machine whose key is *key*; return its name, empty when none is.

    Its pin and what was queued for it go with it.

    Raises:
        MachineError: The registry is busy or cannot be read.
    """
    with registry_lock():
        machines, queued = _registry()
        gone = [m for m in machines if m.key == key]
        if not gone:
            return ""
        save_machines([m for m in machines if m.key != key], queued)
        for machine in gone:
            machine.cert_file().unlink(missing_ok=True)
    return gone[0].name


def enrol_request(
    peers: Iterable[Machine] = (), emails: Iterable[str] = (), owner: str = "",
    providers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return what this machine sends to be enrolled on another one.

    Who the users of this machine are is known to the server layer
    alone (:mod:`kiss.server.users`): *emails*, *owner* and
    *providers* are what the caller of :func:`add_and_introduce` gave
    it.

    Args:
        peers: The machines registered here that the other machine is
            to learn.
        emails: The users of this machine that the other one is to
            let sign in.
        owner: Which of *emails* is this machine's owner; empty when
            it has none or sends no users.
        providers: Who vouches for each of *emails* here, by address
            (``google``, ``okta``): the other machine lets that
            provider's account in, not another one's that carries the
            address.  An address it leaves out names none.

    Returns:
        ``card`` (:func:`own_card`), ``peers`` (the cards of *peers*,
        :func:`card_of`), ``users`` (*emails*), ``owner`` and
        ``providers``.  The users stay a list of addresses, which a
        machine from before the providers were told apart reads as it
        always did.

    Raises:
        MachineError: This machine has no usable key.
    """
    return {
        "card": own_card(), "peers": [card_of(peer) for peer in peers],
        "users": list(emails), "owner": owner, "providers": dict(providers or {}),
    }


def _checked_reply(reply: object, where: str) -> dict[str, Any]:
    """Return the *reply* of the daemon at *where* to an enrolment request, checked.

    Returns:
        The reply of :func:`kiss.server.machine_enrolment.admit` with
        its card checked (:func:`checked_card`), its port one that a
        daemon listens on (0 for none), its lists as lists of text
        and its ``peers`` as the list they came in (none from a
        daemon older than them; :func:`_join` has the cards
        checked).

    Raises:
        MachineError: The daemon refused the request (the reply's
            ``error``), or what answered is no such reply.
    """
    if isinstance(reply, dict) and isinstance(reply.get("error"), str):
        raise MachineError(f"{where} refused the enrolment: {reply['error']}")
    not_a_daemon = f"{where} did not answer the enrolment as a Sorcar daemon"
    if not isinstance(reply, dict):
        raise MachineError(not_a_daemon)
    try:
        card = checked_card(reply.get("card"))
    except MachineError as exc:
        raise MachineError(f"{not_a_daemon}: {exc}") from exc
    tunnel, port, cert = reply.get("tunnel", ""), reply.get("port", 0), reply.get("cert", "")
    peers = reply.get("peers", [])
    if not (
        isinstance(tunnel, str) and type(port) is int and 0 <= port <= 65535
        and isinstance(cert, str) and isinstance(peers, list) and len(peers) <= MAX_CARDS
    ):
        raise MachineError(not_a_daemon)
    return {
        "card": card, "tunnel": tunnel, "port": port, "cert": cert, "peers": peers,
        **{part: _texts(reply.get(part)) for part in ("machines", "users", "refused")},
    }


def _texts(value: object) -> list[str]:
    """Return the texts of the list *value* (none when it is no list)."""
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _with_last_line(message: str, stderr: bytes) -> str:
    """Return *message* followed by the last line of *stderr*, if any."""
    lines = stderr.decode("utf-8", "replace").strip().splitlines()
    return f"{message}: {lines[-1]}" if lines else message


_KNOWN_HOSTS_RE = re.compile(r"^Offending \S+ key in (.+):\d+\r?$", re.MULTILINE)
"""The line of ``ssh`` that names, after the type of the host key it expected, the
known-hosts file holding that key and its line there."""

_HOST_KEY_CHANGED_RE = re.compile(
    r"^Host key for (.+) has changed and you have requested strict checking\.\r?$", re.MULTILINE,
)
"""The line of ``ssh`` that names the host whose key changed, as the known-hosts file spells it."""


def _host_key_advice(stderr: bytes) -> str:
    """Return what to do when *stderr* of ``ssh`` says that the host's key changed, else nothing.

    ``ssh`` refuses a host whose key is not the one it remembers
    (``StrictHostKeyChecking=accept-new`` of :func:`ssh_command`), as
    it must: a machine that was rebuilt has a new key, and so has
    whatever answers in a machine's place.  Only the user knows which
    of the two it is, so the old key is theirs to forget: with the
    command whose parts ``ssh`` names, the known-hosts file that holds
    the key and the host as that file spells it.
    """
    text = stderr.decode("utf-8", "replace")
    known_hosts, host = _KNOWN_HOSTS_RE.search(text), _HOST_KEY_CHANGED_RE.search(text)
    if not (known_hosts and host):
        return ""
    forget = f"ssh-keygen -f {shlex.quote(known_hosts[1])} -R {shlex.quote(host[1])}"
    return (
        f" This machine remembers another ssh host key for {host[1]}. A machine that was "
        f"rebuilt has a new one: if this one was, forget the old key with `{forget}` and add "
        "the machine again. If it was not, something else answers at that address."
    )


def _enrol_over_ssh(
    ssh: str, request: dict[str, Any], timeout: float = ENROLL_TIMEOUT,
) -> dict[str, Any]:
    """Hand *request* to the daemon of the SSH machine *ssh* through its inbox; return its reply.

    One ``ssh`` login, no port forward: it runs
    :data:`machine_inbox.REQUEST_COMMAND
    <kiss.agents.sorcar.machine_inbox.REQUEST_COMMAND>` with the
    request on its stdin, which puts it into the inbox of the daemon's
    home and prints the reply the daemon writes there.  Whoever can
    log in to that account may write there, which is what makes the
    request the account's.

    Args:
        ssh: ``user@host[:port]``.
        request: The enrolment request (:func:`enrol_request`).
        timeout: Seconds the login may take, the daemon's answer included.

    Raises:
        MachineError: When ``ssh`` is missing or fails (with what to
            do about a host key that changed, :func:`_host_key_advice`),
            no daemon runs on the machine, its daemon is too old to
            have an inbox or does not answer, or what it answers is no
            reply.
    """
    command = machine_inbox.request_command(secrets.token_hex(16))
    try:
        proc = popen_process_group(
            ssh_command(ssh, command=command), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except OSError as exc:  # no ssh, or one that cannot be run
        raise MachineError(f"ssh is not installed on this machine: {exc}") from exc
    try:
        stdout, stderr = proc.communicate(json.dumps(request).encode("utf-8"), timeout=timeout)
    except BaseException as exc:
        # ssh's whole group: a ``ProxyCommand`` of the user's ssh
        # configuration is a child of ssh that a timeout (or a Stop)
        # must take down with it, or it lives on, re-parented.
        kill_process_tree(proc)
        with suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5.0)
        if isinstance(exc, subprocess.TimeoutExpired):
            raise MachineError(f"ssh {ssh} did not answer in time") from exc
        raise
    if proc.returncode != 0:
        older = "is older than machine links over a tunnel: update it"
        message = {
            1: f"no Sorcar daemon is running on {ssh} (cannot find its {LOCAL_ENDPOINT_FILE})",
            2: f"cannot hand the request to the Sorcar daemon on {ssh}",
            3: f"the Sorcar daemon on {ssh} {older}",
            4: f"the Sorcar daemon on {ssh} did not answer: it is not running, or it {older}",
        }.get(proc.returncode, f"ssh {ssh} failed")
        raise MachineError(_with_last_line(message, stderr) + _host_key_advice(stderr))
    try:
        reply = json.loads(stdout)
    except ValueError as exc:
        raise MachineError(f"{ssh} did not answer the enrolment as a Sorcar daemon") from exc
    return _checked_reply(reply, ssh)


def _enrol_by_password(
    machine: Machine, password: str, request: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Enrol this machine with the daemon at *machine*'s URL, which knows *password* as it does.

    The link proves to the daemon that this machine knows its remote
    password and takes the daemon's key only once the daemon proved
    the same (:mod:`kiss.agents.sorcar.machine_channel`); the request
    and the reply then travel inside the sealed link, and the reply's
    card must carry the key that answered the handshake.

    The URL's certificate is verified with the system's trust store,
    as a tunnel's is; a daemon reached directly serves one that store
    does not know, which is then fetched and pinned
    (:func:`pin_certificate`).  The pin is staged in a file of this
    call's own, removed however the call ends.

    Args:
        machine: The name and the URL the machine is being registered with.
        password: The daemon's remote password.
        request: The enrolment request (:func:`enrol_request`).

    Returns:
        The PEM to pin for the URL (empty when the system verifies it)
        and the daemon's reply (:func:`_checked_reply`).

    Raises:
        MachineError: The daemon is unreachable, refuses the link (a
            wrong password, no password set there, a daemon too old)
            or the request, or answers as another machine.
    """
    cert = machine.cert_file()
    staged = cert.with_name(f".{cert.name}.{os.getpid()}.{secrets.token_hex(4)}.new")
    try:
        try:
            return "", _enrol_through(MachineLink(machine, staged, password=password), request)
        except MachineError as exc:
            if not isinstance(exc.__cause__, ssl.SSLCertVerificationError):
                raise
        pem = pin_certificate(machine.url)
        cert.parent.mkdir(parents=True, exist_ok=True)
        # Bytes as the PEM came: a text write would give the pin CRLF
        # line ends on Windows.
        staged.write_bytes(pem.encode("utf-8"))
        return pem, _enrol_through(MachineLink(machine, staged, password=password), request)
    finally:
        staged.unlink(missing_ok=True)


def _enrol_through(link: MachineLink, request: dict[str, Any]) -> dict[str, Any]:
    """Send the enrolment *request* through *link*, a link made to enrol; return the reply.

    The link's handshake has proved the password both ways by the time
    the request goes out (:meth:`MachineLink.open_connection`).  The
    daemon closes the connection behind its reply.

    Raises:
        MachineError: The link's handshake failed, the daemon did not
            answer or refused the request, or its reply carries
            another key than the one that answered the handshake.
    """
    where = link.machine.url
    ws = link.open_connection()
    try:
        send(ws, json.dumps({"type": "machineEnrol", "request": request}))
        answer = call_off_thread(
            partial(recv_auth_reply, ws, timeout=machine_inbox.WAIT_SECONDS),
            machine_inbox.WAIT_SECONDS + DIAL_GRACE,
        )
    except (ConnectionClosed, OSError, ValueError, RuntimeError) as exc:
        # RuntimeError: out of threads, the request or the read could not start.
        raise MachineError(f"{where} did not answer the enrolment: {exc}") from exc
    finally:
        hang_up(ws)
    reply = _checked_reply(answer, where)
    if machine_channel.decoded(reply["card"]["key"]) != link.presented:
        raise MachineError(f"{where} answered the enrolment as another machine")
    return reply


def _dialled_after_ssh(ssh: str, reply: dict[str, Any]) -> tuple[str, str]:
    """Return the URL the SSH machine *ssh* is dialled at after its *reply*, and the PEM to pin.

    Its tunnel URL when the reply names one (the system's trust store
    verifies it: no pin), else ``https://<ssh host>:<daemon port>``
    with the certificate of the reply.

    Raises:
        MachineError: The reply names neither.
    """
    if reply["tunnel"]:
        return normalize_url(reply["tunnel"]), ""
    if not reply["port"]:
        raise MachineError(f"{ssh} did not say where its Sorcar daemon is dialled")
    return f"https://{_bracketed(ssh_host(ssh))}:{reply['port']}", reply["cert"]


@dataclass
class Added:
    """What adding a machine did, for the user to read (:func:`add_and_introduce`).

    Attributes:
        machine: The machine as registered.
        introduced: The other machines of the registry that were told
            about it, by name.
        queued: Those that did not take its card (they could not be
            reached, have no address, or answered with an error): they
            are told after the next handshake with them.
        users: The addresses the machine now lets sign in because this
            machine's users were sent to it.
        refused: ``"address: reason"`` for each user it did not add.
        tunnel_error: Why the machine, added by a URL, is not dialled
            at the tunnel URL it names; empty when it names none or
            is dialled there.
        mesh: The machines that were registered on it and are
            registered here as well from now on, by the names they
            got here (:func:`_join`).
        mesh_error: Why its machines were not registered here, or
            why it did not take the request to tell them this machine
            and the machines registered here; empty when it took the
            request (it tells them afterwards, each one once it
            answers), or when it had none.
        reachable: Whether the machine answered when it was dialled
            last, at the address it is registered with.  False as
            well for one added over ssh that did not answer at the
            address its daemon gave: that one is registered without
            an address (:attr:`Machine.url` is empty).
    """

    machine: Machine
    introduced: list[str] = field(default_factory=list)
    queued: list[str] = field(default_factory=list)
    users: list[str] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    tunnel_error: str = ""
    mesh: list[str] = field(default_factory=list)
    mesh_error: str = ""
    reachable: bool = True


def add_and_introduce(
    name: str, address: str, password: str = "", users: Iterable[str] = (), owner: str = "",
    providers: Mapping[str, str] | None = None, in_place_of: Machine | None = None,
) -> Added:
    """Add the machine at *address* as *name* and make it one of the machines linked here.

    *address* is ``user@host[:port]`` (``ssh://...``) for a machine
    this account can log in to over ssh, or the ``https://`` URL the
    machine's daemon is dialled at (its tunnel URL, or
    ``https://host:port``; a bare ``host[:port]`` means port 8787)
    with the daemon's remote *password*.  An empty *name* defaults to
    the host.

    Either way this machine is enrolled on the other one with one
    request (:func:`enrol_request`): its own card, the cards of every
    machine registered here and *users*, the users of this machine.
    The other machine registers them
    (:func:`kiss.server.machine_enrolment.admit`) and answers with
    its card.  Over ssh the request goes through the inbox of the
    machine's daemon (:func:`_enrol_over_ssh`) and the machine is then
    dialled at the tunnel URL its reply names, else at
    ``https://<ssh host>:<daemon port>`` with the certificate of the
    reply pinned; by URL it goes through a link that both ends proved
    the password on (:func:`_enrol_by_password`), and the machine is
    then dialled at the tunnel URL its reply names once it answered
    there (:func:`_answering_tunnel`), else at the URL it was added
    by.  The password is not kept.

    An add of a key already registered under another name is refused
    (except for a duplicate on re-registration, below).  Otherwise
    the machine takes the place of any entry of the same name.  The
    write queues what it and every other machine the registry
    holds at that moment have yet to be told of each other
    (:func:`_replace`): a machine that was registered here while the
    enrolment ran, by another add, was not in the request.  The
    machine is dialled once and the introductions are delivered
    (:func:`_meet`; ``machineIntroduce`` over each one's link, at the
    same time): the ones that took the card can dial the new machine
    and are admitted by it; one that could not be reached or has no
    address is told after the next handshake with it
    (:func:`queued_introductions`).  An introduction is this
    daemon's own business with the other machine, not a user's
    (:func:`_send_cards`): every machine that has this one
    registered takes it, whoever owns it, so the new machine and
    each of the others reach each other both ways.

    A machine that has machines of its own names the ones with a key
    in its reply.  Once it answers at its URL they are added here as
    well, the machines registered here are told them, and it is
    asked to tell them this machine and the machines registered here
    (:func:`_join`): a machine of either side that answers is told
    every machine of the other, and one that does not keeps them
    queued where it is registered (:func:`queued_introductions`).
    Not when the machine is registered again *in_place_of* its
    entry: that mends one registration, and brings back no machine
    that was removed here since.

    A wrong address or password changes nothing here, and neither
    does an add that the registry has no room for
    (:data:`MAX_MACHINES`; a machine that is registered under the
    name or at the address takes no room).  Of two adds of one name
    at the same time the registry keeps the one that registered
    last, and the other is not failed by it: an add dials and
    presents its machine with the certificate it registered
    (:func:`_staged_pin`), whatever pin the name has by
    then.  One that finds, after its dial, its name registered with
    another key or its key under another name ends there, without an
    error and without an introduction, and so does one whose dial
    failed and whose entry is no longer as it wrote it.

    With *in_place_of*, the registry entry that a caller registers
    again on its own (``/kssync``), the machine is dialled at the
    address it is to be registered with before the registry is
    written.  It takes the entry's place only when it answers there:
    the entry in place may work again (a machine whose tunnel
    restarts names no tunnel URL meanwhile), and one that cannot be
    dialled must not take its place.  And only while the registry
    still holds that entry with the pin that this add found beside
    it when it started (:func:`_register`): whoever removed the
    machine or registered it anew meanwhile, were it with the same
    entry and a new pin, is not undone.  When the name and login
    are unchanged, a duplicate entry of the key the daemon answers
    with is removed.  The other machine has registered this one by
    then all the same.

    Args:
        name: The name the machine is registered under; empty: its host.
        address: The machine's ssh login, or the URL of its daemon.
        password: The remote password of the daemon at a URL.
        users: The e-mail addresses of this machine's users, which
            the other machine is to let sign in.  The caller
            supplies them: who they are is known to the server layer
            (:func:`kiss.server.users.machine_users`), not to this
            module.  None are sent when none are given.
        owner: This machine's owner
            (:func:`kiss.server.users.owner`): which of *users* that
            is; empty when it has none.
        providers: Who vouches for each of *users* here, by address
            (:func:`kiss.server.users.machine_user_providers`): the
            other machine lets that provider's account sign in.
        in_place_of: The registry entry that is registered again:
            the machine is registered only once its daemon answered
            at the address it is to be dialled at, and only in place
            of that entry and its pin as they are.

    Raises:
        MachineError: On a bad name (one that means this machine
            too) or address, a registry that is full or cannot be
            read, an unreachable daemon, a failed
            enrolment or a rejected password, or, with *in_place_of*,
            a daemon that answered the enrolment and cannot be dialled
            or a registration that the registry no longer holds: the
            machine is not registered.
        OSError: The pin of *in_place_of* could not be read, or a
            file of the registry could not be written or removed
            (another writer holds the lock of its hosts file, the
            disk is full, the pin of another entry of the machine
            stays).  It says neither whether the machine is
            registered by then nor with which pin: the registry and
            a dial do.
        AddedUnreachableError: With the machine registered and introduced
            all the same, when its daemon answered the enrolment and
            cannot be dialled at its URL.  The one error of an add
            that registered its machine: a registry that is busy or
            cannot be written from then on only keeps cards queued
            that were told.
    """
    # A name given that means this machine would run its tasks here
    # (:func:`is_local_machine`).  The default of a second daemon on this
    # host (``127.0.0.1``), and the name of the entry registered again, stay.
    if name and is_local_machine(name) and (in_place_of is None or name != in_place_of.name):
        raise MachineError(f"'{name}' is a name of this machine")
    name = name or default_name(address)
    if not _NAME_RE.fullmatch(name):
        raise MachineError(
            f"'{name}' is not a valid machine name: letters, digits, '.', '_' and '-' only"
        )
    over_ssh = is_ssh_address(address)
    where = normalize_ssh(address) if over_ssh else normalize_url(address)
    # The pin of the entry that is registered again, as this add finds it.
    pinned = _pin_bytes(in_place_of.cert_file()) if in_place_of is not None else None
    # As the write will find it: a registry that it could not write back
    # refuses the machine before anything is asked of it.
    machines = _machines(_checked_registry())
    # Before the other machine registers this one; again when this one
    # registers it, which knows by the key whether it is a machine more.
    # One registered under the name or at the address takes no room.
    if not any(m.name == name or (m.ssh if over_ssh else m.url) == where for m in machines):
        _checked_room(machines, 1)
    peers = [m for m in machines if m.name != name and m.key]
    request = enrol_request(peers, users, owner, providers)
    tunnel_error = ""
    if over_ssh:
        reply = _enrol_over_ssh(where, request)
        url, pem = _dialled_after_ssh(where, reply)
        machine = Machine(name=name, url=url, ssh=where, key=reply["card"]["key"])
    else:
        machine = Machine(name=name, url=where)
        pem, reply = _enrol_by_password(machine, password, request)
        machine.key = reply["card"]["key"]
        tunnel, tunnel_error = _answering_tunnel(machine, reply["tunnel"])
        if tunnel:
            machine.url, pem = tunnel, ""
    # A tunnel helps the machine that has none: the one added over
    # ssh whose daemon is dialled at the ssh host.
    advice = (
        "Turn on a tunnel on that machine (in its Settings) and add it again."
        if machine.ssh and not reply["tunnel"]
        else "Make sure that this machine reaches that address, then add it again."
    )
    # When the machine said where it is dialled, and its signature of that
    # address where it is the one registered (:func:`own_card`).
    machine.at = reply["card"]["at"]
    if (machine.url, pem) == (reply["card"]["url"], reply["card"]["cert"]):
        machine.sig = reply["card"]["sig"]
    dialled = machine.url
    with _staged_pin(machine, pem) as pin:
        # The enrolment did not go through the address of a machine added over
        # ssh, or of an entry that is registered again: the machine is dialled
        # there before the registry names that address.
        status = "reachable"
        if over_ssh or in_place_of is not None:
            status = machine_status(machine, pin)
        if status != "reachable":
            if in_place_of is not None:
                raise MachineError(
                    f"the daemon of {name} answered the enrolment and cannot be dialled at "
                    f"{dialled} ({status}). {advice}"
                )
            # Registered by its key and its login alone: no machine is given
            # an address that did not answer.
            machine.url, machine.sig, pem = "", "", ""
        registered = _register(machine, pem, {m.key for m in peers}, in_place_of, pinned)
        if machine.url:
            status = machine_status(machine, pin)
        current = load_machines()
        # Another add took the name or the key meanwhile, and the registration
        # that won introduces its machine.  A new address of the machine itself,
        # an entry that is gone or a registry that cannot be read is no such
        # sign: the dial says how the machine answers.
        taken = any((m.name == machine.name) != (m.key == machine.key) for m in current)
        if taken or (status != "reachable" and machine not in current):
            return Added(
                machine, users=reply["users"], refused=reply["refused"],
                tunnel_error=tunnel_error, reachable=status == "reachable",
            )
        if status == "reachable":
            # A link kept to the machine from before the add, when the add changed
            # neither its address nor its key, was refused until now and waits.
            locked_call(_links_lock, _dial_anew, _registration(machine))
            # Left by the dial, which verified the machine with a pin of its own.
            link = MachineLink(machine, pin)
            try:
                _deliver_queued(link, _card(machine, pem))
            finally:
                link.close()
        introduced, queued = _meet(
            machine, pem, pin, registered, request["card"], status == "reachable",
        )
        mesh, mesh_error = (
            _join(machine, pin, reply["peers"])
            if status == "reachable" and in_place_of is None else ([], "")
        )
    added = Added(
        machine, introduced, queued, reply["users"], reply["refused"], tunnel_error,
        mesh, mesh_error, status == "reachable",
    )
    if not added.reachable:
        raise AddedUnreachableError(
            f"{name} is added, but its daemon answered the enrolment and cannot be dialled at "
            f"{dialled} ({status}). {advice} {added_summary(added)}"
        )
    return added


@contextmanager
def _staged_pin(machine: Machine, pem: str) -> Iterator[Path]:
    """Stage *pem* in a file of the add's own, the pin its links to *machine* verify with.

    Not the pin registered under the machine's name: another add
    that takes the name publishes its pin there, before its entry and
    whether its registration lasts or not, and a link checked against
    that pin says nothing about this machine.  The file is staged
    before the machine is registered, so that a directory it cannot
    be written to registers nothing, and removed however the block
    ends; an empty *pem* stages none (the system's trust store
    verifies the URL).

    Yields:
        The path of the file.
    """
    cert = machine.cert_file()
    own = cert.with_name(f".{cert.name}.{os.getpid()}.{secrets.token_hex(4)}.own")
    try:
        if pem:
            cert.parent.mkdir(parents=True, exist_ok=True)
            # Bytes, as the registered pin is written (_put).
            own.write_bytes(pem.encode("utf-8"))
        yield own
    finally:
        try:
            own.unlink(missing_ok=True)
        except OSError as exc:
            # A file left over fails no add: once an add registered its
            # machine, AddedUnreachableError is the one error it raises.
            logger.info("The certificate staged for %s stays at %s: %s", machine.name, own, exc)


def _answering_tunnel(machine: Machine, tunnel: str) -> tuple[str, str]:
    """Return the *tunnel* URL the enrolled *machine* names, once the machine answered there.

    A machine added by the URL of its daemon in a local network names
    its tunnel in its reply.  The tunnel is where it is dialled from
    then on, as a machine added over ssh is, and what the other
    machines are told: they may not reach the URL it was added by.
    It is dialled there first, with the system's trust store alone
    (the pin of the URL it was added by says nothing about a
    tunnel's certificate), and must answer with the key it enrolled
    with.

    Returns:
        The tunnel URL and no error; or no URL and why the machine is
        not dialled there (the URL names nothing, or the machine did
        not answer there).  Neither when the machine names no tunnel,
        or the URL it was added by.
    """
    if not tunnel:
        return "", ""
    try:
        url = normalize_url(tunnel)
    except MachineError as exc:
        return "", str(exc)
    if url == machine.url:
        return "", ""
    cert = machine.cert_file()
    no_pin = cert.with_name(f".{cert.name}.{os.getpid()}.{secrets.token_hex(4)}.none")
    status = machine_status(Machine(name=machine.name, url=url, key=machine.key), no_pin)
    return (url, "") if status == "reachable" else ("", status)


def _meet(
    machine: Machine, pem: str, pin: Path, registered: list[Machine], own: dict[str, str],
    reachable: bool,
) -> tuple[list[str], list[str]]:
    """Deliver the introductions that the registration of *machine* queued (:func:`_replace`).

    Every other machine of *registered* that has a key is told the
    card of *machine*, all at once (:func:`_present`); one that
    cannot be reached, does not take it or has no address keeps it
    queued.  The card
    is the one that was queued, with the certificate *pem*: the pin
    of the machine's name is another machine's once another add
    takes the name (:func:`_staged_pin`).  *machine*,
    when it answers, is then told this machine's card and the cards
    of the others that took its own: it has known them since its
    enrolment and may have dialled one before that one was told, and,
    refused, would not dial it again for a while.  The cards that
    its enrolment did not name (of a machine registered here while
    the enrolment ran) it was told when it answered the dial that
    found it reachable (:func:`_tell_queued`), or has queued.

    Nothing here fails the addition: what is not delivered is queued.

    Args:
        machine: The machine that was registered.
        pem: The certificate it was registered with; empty for none.
        pin: The file the add staged *pem* in, which *machine* is
            told over (:func:`_staged_pin`).
        registered: The registry as that registration wrote it
            (:func:`_register`).
        own: This machine's card (:func:`own_card`).
        reachable: Whether *machine* answers at its URL.

    Returns:
        The names of the other machines that took the card of
        *machine*, and of those it stays queued for.
    """
    others = [m for m in registered if m.key and m.key != machine.key]
    told = _present(_card(machine, pem), others)
    if reachable:
        _tell([own, *(card_of(m) for m in others if m.name in told)], machine, pin)
    return (
        [m.name for m in others if m.name in told],
        [m.name for m in others if m.name not in told],
    )


def _join(machine: Machine, pin: Path, theirs: list[object]) -> tuple[list[str], str]:
    """Add the machines that the added *machine* has; have each side told the other's machines.

    Whoever adds a machine adds the machines added to it: every
    machine of one side of the add is given every machine of the
    other.  Two machines of one side are not introduced to each
    other, so a removal between them holds.  The machines of
    *theirs* that are not registered here are registered.  Every
    other machine registered here, *machine* apart, is then owed
    the cards of *theirs* but its own
    (:func:`register_cards`), and *machine* is asked to tell each
    machine of *theirs* this machine's card and the cards of those
    machines (``machineIntroduce`` with ``spread``): it queues them
    for its machines and tells them once it has answered.  The
    machines registered here are told last (:func:`tell_owed`).  A
    machine of one side that dials one of the other before that one
    was told is refused, and dialled anew once that one is told and
    dials it (:func:`dial_anew`).

    A machine that both sides have is told by both, so an add also
    joins the machines that an earlier add or a removal left apart.
    The machines registered here are read once those of *theirs* are
    registered: one that another add registers before is told as
    these are, and one that it registers after is given the machines
    of *theirs* by that add.

    Nothing here fails the addition.  What stops half way (the
    registry has no room for *theirs*, or *machine* does not take
    the request) is repeated by adding *machine* again once the
    cause is gone: its reply names its machines each time.  That
    *machine* took the request says that it queued the cards for
    its machines, not that they have them: it tells them afterwards,
    and on either side a machine that does not answer keeps its
    cards queued (:func:`queued_introductions`).  *machine* tells
    its machines only when asked, by a machine that it answers at
    its URL: an add that fails before, the add of a machine older
    than this exchange, or a machine that is registered again in
    place of its entry (``/kssync``) leaves them as they were.

    Args:
        machine: The machine that was registered, which answers.
        pin: The file the add staged its certificate in
            (:func:`_staged_pin`).
        theirs: The ``peers`` of its reply to the enrolment: the
            cards of the machines with a key that are registered on
            it, this one and the ones that the enrolment registered
            there apart.

    Returns:
        The names that the machines of *theirs* registered here got,
        and why the exchange stopped half way (the registry has no
        room for *theirs*, or *machine* did not take the cards for
        its machines); empty when *machine* took them, or has no
        machines.
    """
    if not theirs:
        return [], ""
    mesh: list[str] = []
    try:
        mesh = register_cards(theirs)
        mine = [
            known for known in load_machines()
            if known.key not in ("", machine.key) and known.name not in mesh
        ]
        register_cards(theirs, tell=[known.key for known in mine])
    except (MachineError, OSError) as exc:
        return mesh, str(exc)
    error = ""
    link = MachineLink(machine, pin)
    try:
        _send_cards(
            link, [own_card(), *map(card_of, mine)],
            spread=[checked_card(card)["key"] for card in theirs],
        )
    except (MachineError, OSError) as exc:
        error = str(exc)
    finally:
        link.close()
    tell_owed()
    return mesh, error


def added_summary(added: Added) -> str:
    """Return, in plain words, what :func:`add_and_introduce` did: the text the user reads."""
    machine = added.machine
    if added.reachable:
        parts = [f"Added {machine.name}: dialled at {machine.url}, key {machine.fingerprint()}."]
    else:
        where = f"at {machine.url}" if machine.url else "without an address"
        parts = [f"Registered {machine.name} {where}, key {machine.fingerprint()}."]
    if added.tunnel_error:
        parts.append(f"Not dialled at its tunnel: {added.tunnel_error}.")
    if added.introduced:
        parts.append(f"Introduced to {', '.join(added.introduced)}.")
    if added.queued:
        parts.append(
            f"Not yet introduced to {', '.join(added.queued)}: "
            "they are told the next time they answer."
        )
    if added.mesh:
        parts.append(f"Also added the machines registered there: {', '.join(added.mesh)}.")
    if added.mesh_error:
        parts.append(
            "Its machines and the machines registered here were not all introduced to each "
            f"other: {added.mesh_error}. Add {machine.name} again to finish."
        )
    count = len(added.users)
    if count:
        parts.append(
            f"{count} user{'s' if count != 1 else ''} of this machine can now "
            f"sign in there: {', '.join(added.users)}."
        )
    if added.refused:
        parts.append(f"Not added there: {'; '.join(added.refused)}.")
    return " ".join(parts)


def _present(
    card: dict[str, str], others: list[Machine], origin: MachineLink | None = None,
) -> set[str]:
    """Tell each of *others* that has an address the *card* of a machine, all at once.

    The card leaves the queue of every machine that took it
    (:func:`_took`).  A registry that is busy just then keeps it in
    its file: a machine that took it is told it once more after the
    next handshake with it, which changes nothing there.

    Args:
        card: The card to tell.
        others: The machines to tell it.
        origin: The link whose handshake led here (:func:`_tell`).

    Returns:
        The names of the machines that took the card.
    """
    told = _tell_all([card], [m for m in others if m.url], origin)
    try:
        _took({m.key: [card] for m in others if m.name in told})
    except (MachineError, OSError) as exc:
        logger.info(
            "The registry keeps the card of %s where it was taken: %s", card["name"], exc,
        )
    return told


def _took(cards: dict[str, list[dict[str, Any]]]) -> None:
    """Take off the queue the *cards* that were taken, by the key of their machine.

    The registry lock is waited for
    :data:`REGISTRY_LOCK_SLICE` seconds and no longer: the cards are
    delivered, and one that was taken and stays queued is only told
    once more.

    Raises:
        MachineError: The registry is busy or cannot be read.
        OSError: The registry was not written (:func:`save_machines`).
    """
    if not any(cards.values()):
        return
    with registry_lock(REGISTRY_LOCK_SLICE):
        machines, queued = _registry()
        left = _without(queued, cards)
        if left != queued:
            save_machines(machines, left)


def _tell_all(
    cards: list[dict[str, Any]], machines: list[Machine], origin: MachineLink | None = None,
) -> set[str]:
    """Tell each of *machines* the *cards* (:func:`_tell`), all at once.

    Returns:
        The names of the machines that took them.
    """
    if not machines:
        return set()
    with ThreadPoolExecutor(max_workers=min(8, len(machines))) as pool:
        answers = list(pool.map(partial(_tell, cards, origin=origin), machines))
    return {machine.name for machine, took in zip(machines, answers) if took}


def _tell(
    cards: list[dict[str, Any]],
    machine: Machine,
    pin: Path | None = None,
    origin: MachineLink | None = None,
) -> bool:
    """Introduce the machines of *cards* to *machine* over a link of this call's own.

    Args:
        cards: The cards to tell.
        machine: The machine to tell them.
        pin: The pin the link verifies the machine with, instead of
            the one registered for it (:class:`MachineLink`).
        origin: The link whose handshake led to this call
            (:func:`_tell_queued`).  Once it is retired the machine is
            not dialled: the retirement is looked at here, as the dial
            starts, and not only where the calls that lead here begin.

    Returns:
        Whether the machine took them; ``False`` when it could not be
        told or did not take them (:func:`_send_cards`).
    """
    if origin is not None and origin._retired:
        return False
    link = MachineLink(machine, pin)
    try:
        _send_cards(link, cards)
    except MachineError as exc:
        logger.info("%s was not told about a new machine: %s", machine.name, exc)
        return False
    finally:
        link.close()
    return True


def _send_cards(
    link: MachineLink, cards: list[dict[str, Any]], spread: Iterable[str] = (),
) -> None:
    """Introduce the machines of *cards* to the machine of *link* (``machineIntroduce``).

    The command is this daemon's own business with that machine, as
    a removal is (``machineForget``), and names no user: the machine
    takes the cards from any machine that it has registered, whoever
    owns either machine, so that the machines one adds and the ones
    it had reach each other both ways.  No page can send it: a
    daemon takes it from the link of a registered machine alone.

    With *spread*, the keys of machines that it has registered, the
    machine is asked to tell each of those the cards as well, its
    own apart (:func:`_join`).

    Raises:
        MachineError: The machine did not answer, or did not take the
            cards (a card that is none, a registry that is full or
            busy, a daemon of an older version that takes cards from
            its own owner alone): they stay queued for it.
    """
    command: dict[str, Any] = {"type": "machineIntroduce", "cards": cards}
    if spread := list(spread):
        command["spread"] = spread
    reply = link.request(command, "machineIntroduced", errors=True)
    if reply.get("error"):
        said = str(reply["error"])[:200]
        raise MachineError(f"{link.machine.name} did not take the cards: {said}")


def _tell_queued(link: MachineLink) -> None:
    """Tell the machine of *link* the cards queued for it; forget the ones it took.

    Called after the first request on a socket the link just opened
    (:meth:`MachineLink.request`), whoever it was for: the machine
    answers now.  The cards go out :data:`MAX_CARDS` at a time, the
    most that a machine takes in one message, and each lot it took
    leaves the queue (:func:`_took`).  Whatever fails here leaves
    the other cards queued for the next handshake and is no failure
    of the request that led here.

    The machines of the cards it took are then told its card once
    more (:func:`_present`), as a new machine is at the end of its
    addition (:func:`add_and_introduce`): each has known it since its
    own enrolment and may have dialled it while it was down or before
    it was told, and would not dial it again for a while.  One that
    had the card queued has it no longer.  The machine is then named
    the ones that took its card once more in its turn: one of them
    may not have known it until now, and have refused it meanwhile
    (the machine of an older version's entry, which this dial
    enrolled: :meth:`MachineLink._with_key`).

    A link with a pin of its own, as the dial of an add
    (:func:`_staged_pin`), leaves all of that to the add, which does
    it once it knows that its registration holds, with the card it
    registered (:func:`add_and_introduce`).

    A link that was retired meanwhile (:meth:`MachineLink.call_off`:
    a Stop gave its dial up, or the registry changed its entry) tells
    the machine no more cards and dials none of the other machines:
    such a dial would start after the Stop, or with a card that is
    out of date.
    """
    if link._cert_file == link.machine.cert_file():
        _deliver_queued(link, card_of(link.machine))


def _deliver_queued(link: MachineLink, card: dict[str, str]) -> None:
    """Do what :func:`_tell_queued` says over *link*, with *card* the card of its machine."""
    machine = link.machine
    told: set[str] = set()
    try:
        while cards := queued_introductions().get(machine.key, [])[:MAX_CARDS]:
            _send_cards(link, cards)
            told.update(str(card.get("key")) for card in cards)
            _took({machine.key: cards})
    except (MachineError, OSError) as exc:
        logger.info("%s was not told about the machines queued for it: %s", machine.name, exc)
    if told:
        others = [m for m in load_machines() if m.key in told]
        took = _present(card, others, link)
        if took:
            _tell([card_of(m) for m in others if m.name in took], machine, link._cert_file, link)


def tell_owed() -> None:
    """Dial every registered machine that is owed cards, all at once: one that answers is told.

    The cards queued for a machine go out after the first request on
    a socket that a link to it opened (:func:`_tell_queued`), and the
    links a daemon keeps open send no such request.  So each machine
    that has cards queued and an address is dialled on a link of this
    call's own (:func:`machine_status`).  One that does not answer
    keeps its cards queued for the next handshake with it.
    """
    owed = queued_introductions()
    waiting = [machine for machine in load_machines() if machine.url and machine.key in owed]
    if waiting:
        with ThreadPoolExecutor(max_workers=min(8, len(waiting))) as pool:
            list(pool.map(machine_status, waiting))


def announce() -> list[str]:
    """Tell every registered machine where this machine is dialled now: its tunnel URL.

    For the daemon whose tunnel came up or got another URL
    (:meth:`kiss.server.web_server.RemoteAccessServer._publish_tunnel_url`):
    the machines that registered this one before hold the address it
    had then, or none.  Each one that has a key and an address is
    told this machine's card on a link of this call's own, all at
    once, and takes the URL from it (:func:`register_cards`); it
    passes the card on with the signature whenever it introduces
    this machine, so the machines that it cannot reach from here
    learn the URL from the ones that do.

    A machine without a tunnel announces nothing: its direct URL is
    its own idea of its address (:func:`own_card`), and would take
    the place of the address that another machine dialled it at.

    Returns:
        The names of the machines that took the card, sorted; none
        when this machine has no tunnel URL or no machine to tell.

    Raises:
        MachineError: This machine has no usable key, or its tunnel
            URL is no address (:func:`own_card`); the registry is
            busy or cannot be read.
    """
    machines = [machine for machine in load_machines() if machine.url and machine.key]
    card = own_card() if machines else {}
    if "sig" not in card:  # no machine to tell, or no tunnel: the card names the direct URL
        return []
    return sorted(_tell_all([card], machines))


def _pin_bytes(pin: Path) -> bytes | None:
    """Return what the file *pin* (a pin, or the registry) holds; ``None`` when there is none."""
    try:
        return pin.read_bytes()
    except FileNotFoundError:
        return None


def remove_and_tell(name: str, fingerprint: str = "", address: str = "") -> str | None:
    """Forget the machine *name* and ask it to forget this one; say whether it was told.

    The entry goes first, with what was queued for it and with its
    pin, which leaves its name while the registry lock is held: a
    machine registered under that name from then on has a pin of its
    own, which this removal never touches.  The machine is then
    asked, for :data:`FORGET_TIMEOUT` seconds at most and with no
    second try, to remove the entry of this machine's key
    (``machineForget``), so neither end admits the other's links any
    more; the request is verified with the pin that was taken away,
    which is deleted then.  The other machines keep their own links
    to the removed one.

    A machine that was not told keeps this machine registered: it
    still admits this machine's key and names this machine to the
    machines added there.  Nothing tells it later; the person who
    removed it has to remove this machine there (:func:`removed_summary`).

    Returns:
        ``None`` when no machine of that name is registered.  Else
        why the machine was not told; empty when it answered that it
        forgot this machine, or never knew it (an entry without a key).

    Raises:
        MachineError: The registry is busy or cannot be read; the
            machine called *name* is not the one a page listed with
            *fingerprint* and *address* (:func:`not_the_machine`), and
            stays registered.
    """
    with registry_lock():
        machines, queued = _registry()
        gone = [m for m in machines if m.name == name]
        if not gone:
            return None
        if refusal := not_the_machine(gone[0], fingerprint, address):
            raise MachineError(refusal)
        save_machines([m for m in machines if m.name != name], queued)
        cert = gone[0].cert_file()
        pin = cert.with_name(f".{cert.name}.{os.getpid()}.{secrets.token_hex(4)}.removed")
        with suppress(FileNotFoundError):  # no pin: the system's trust store verifies its URL
            os.replace(cert, pin)
    try:
        return _told_to_forget(gone[0], pin)
    finally:
        pin.unlink(missing_ok=True)


def _told_to_forget(machine: Machine, pin: Path) -> str:
    """Ask the removed *machine* to forget this one; return why it was not told, if so.

    Args:
        machine: The entry that was removed.
        pin: Where the certificate pinned for it was moved to (a
            file that is not there when it had none).

    Returns:
        Empty when the machine answered that it forgot this one, or
        has no key: an older version's entry never enrolled this
        machine there.  Else the reason: it has no address, did not
        answer, or answered with an error.
    """
    if not machine.key:
        return ""
    if not machine.url:
        return f"{machine.name} gave no address when it was added and cannot be dialled"
    link = MachineLink(machine, pin)
    try:
        reply = link.request({"type": "machineForget"}, "machineForgotten", FORGET_TIMEOUT)
    except MachineError as exc:
        logger.info("%s was not asked to forget this machine: %s", machine.name, exc)
        return str(exc)
    finally:
        link.close()
    return str(reply.get("error") or "")


def removed_summary(name: str, untold: str) -> str:
    """Return, in plain words, what :func:`remove_and_tell` did: the text the user reads.

    Args:
        name: The machine that was removed.
        untold: Why it was not told (what :func:`remove_and_tell` returned).
    """
    if not untold:
        return f"Removed machine '{name}'."
    return (
        f"Removed machine '{name}' from this machine only. It could not be told ({untold}), so "
        "it still has this machine registered: remove this machine there as well."
    )


def ping_machine(
    machine: Machine, cert_file: Path | None = None, specs: bool = False,
    asker: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the ``pong`` of the machine's daemon, dialled on a link of its own.

    Args:
        machine: The machine to dial.
        cert_file: The pin to verify its TLS with, instead of the one
            registered for it (:class:`MachineLink`).
        specs: Whether to ask what the machine is made of: the
            ``specs`` of the ``pong``
            (:func:`kiss.server.machine_specs.specs`), which a daemon
            older than the question leaves out.
        asker: Whose question it is, as every command a daemon
            forwards for a user names it (``user`` and ``isOwner``):
            the machine answers what that user may know of it, its
            specs to its own owner alone.  ``None`` for a probe that
            reads nothing of the ``pong`` (:func:`machine_status`):
            *specs* takes an asker that names its ``user``.

    Raises:
        ValueError: *specs* is asked for nobody.  The machine is not
            dialled: a question about it that names no user is not
            sent.
        MachineError: The daemon cannot be used, or refuses *asker*.
    """
    stamps = asker or {}
    if specs and "user" not in stamps:
        raise ValueError(f"A probe of the specs of {machine.name} names the user who asks.")
    return _ping(MachineLink(machine, cert_file), specs, stamps)


def _ping(
    link: MachineLink, specs: bool = False, stamps: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the ``pong`` of the daemon that *link* dials, then close the link.

    *specs* is :func:`ping_machine`'s, *stamps* its *asker*: what names
    the user who asks, nothing for a probe that reads nothing of the
    ``pong`` (:func:`link_status`).

    Raises:
        MachineError: The daemon cannot be used, or refuses the asker.
    """
    try:
        pong = link.request({**(stamps or {}), "type": "ping", "specs": specs}, "pong", errors=True)
    finally:
        link.close()
    if "error" in pong:
        machine = link.machine
        raise MachineError(f"{machine.name} ({machine.address()}) refused: {pong['error']}")
    return pong


def machine_status(machine: Machine, cert_file: Path | None = None) -> str:
    """Return ``"reachable"`` or the reason the daemon cannot be used.

    Args:
        machine: The machine to dial.
        cert_file: The pin to verify its TLS with, instead of the one
            registered for it (:class:`MachineLink`).
    """
    return link_status(MachineLink(machine, cert_file))


def link_status(link: MachineLink) -> str:
    """Return ``"reachable"`` or the reason the daemon that *link* dials cannot be used.

    :func:`machine_status` on a link that the caller made, and can
    therefore call off while the dial is under way
    (:meth:`MachineLink.call_off`).

    Args:
        link: A link of the caller's own, which is closed here: not a
            cached one (:func:`link_for`).
    """
    try:
        _ping(link)
        return "reachable"
    except MachineError as exc:
        return str(exc)


def _enrol_entry(entry: Machine, peers: list[Machine]) -> tuple[Machine, str | None]:
    """Enrol this machine with the machine of *entry*, a registry entry without a key.

    An entry an older version wrote has no key.  It is enrolled with
    what it has: over ssh when it has an ssh login
    (:func:`_enrol_over_ssh`; it is dialled from then on as
    :func:`add_and_introduce` says), else with the remote password
    that version stored (:func:`_enrol_through`, through the pin the
    entry was registered with).  The request names *peers*, the
    machines registered here that have a key, as the request of an
    added machine does.  It names no user: the entry is not being
    added, and nobody asked for the users of its machine to change.

    Returns:
        The entry to register in its place, which has the key and no
        password, and the PEM to pin for it (:func:`_put`: ``None``
        keeps its pin).

    Raises:
        MachineError: The enrolment failed.
    """
    pem: str | None
    request = enrol_request(peers)
    if entry.ssh:
        reply = _enrol_over_ssh(entry.ssh, request)
        url, pem = _dialled_after_ssh(entry.ssh, reply)
    else:
        link = MachineLink(entry, password=entry.password)
        url, pem, reply = entry.url, None, _enrol_through(link, request)
    return Machine(name=entry.name, url=url, ssh=entry.ssh, key=reply["card"]["key"]), pem


def _tls_context(cert_file: Path) -> ssl.SSLContext:
    """Return the TLS context a link verifies a daemon's certificate with.

    While *cert_file* is there, the certificate pinned in it is the
    only one trusted, whatever name it carries (a daemon reached
    directly); else the system's trust store verifies the name that
    is dialled (a tunnel).  Either way under the daemon's TLS policy
    (:func:`kiss.core.tls_certs.apply_tls_policy`).

    Raises:
        OSError: The pin cannot be read or is no certificate
            (``ssl.SSLError`` included).
    """
    if cert_file.exists():
        ctx = ssl.create_default_context(cafile=str(cert_file))
        ctx.check_hostname = False
    else:
        ctx = ssl.create_default_context()
    return tls_certs.apply_tls_policy(ctx)


def _open_channel(
    ws: machine_channel.SealedClientConnection, role: dict[str, Any], key: pqc.SignKey,
    registered: bytes | None, password: str | None, deadline: float,
) -> tuple[object, bytes]:
    """Run the dialling end of a link's handshake on *ws*, until the monotonic *deadline*.

    The steps of :mod:`kiss.agents.sorcar.machine_channel`: the hello
    in the ``auth`` frame, the daemon's answer in the clear, and from
    there every message sealed: this machine's finish, then the
    daemon's ``auth_ok``.  The ``auth`` frame holds the hello and
    nothing else; what the connection is for (*role*) is said in the
    finish, where nobody between the two machines can change it.  Once
    the daemon admitted this machine the channel takes messages of
    :data:`machine_channel.MESSAGE_MAX_BYTES
    <kiss.agents.sorcar.machine_channel.MESSAGE_MAX_BYTES>`; until
    then only what a handshake needs.  The socket reads no answer to
    the hello that is longer than that; it reads frames of the full
    size from the moment the finish goes out (:meth:`MachineLink._dial`).
    A daemon whose ``auth_ok`` says that it opens Zstandard is sent
    long texts compressed with it (:func:`machine_channel.opens_zstd
    <kiss.agents.sorcar.machine_channel.opens_zstd>`); an older one
    says nothing and gets them deflated, as before.

    Args:
        ws: The socket, just opened.
        role: What the connection is for: the ``link``, ``parts`` and
            ``userBrowser`` of :func:`machine_channel.finish
            <kiss.agents.sorcar.machine_channel.finish>`.
        key: This machine's signing key.
        registered: The key registered for the daemon; ``None`` to
            enrol, when the key it presents is taken once it proved
            *password*.
        password: The daemon's remote password to enrol with, which
            is proved and never sent; ``None`` for a registered machine.
        deadline: When the handshake gives up.

    Returns:
        The daemon's last answer and the key it presented.  The answer
        is its sealed ``auth_ok`` when it admitted this machine (and,
        while enrolling, proved the password), else the frame it
        refused with.

    Raises:
        ChannelError: The daemon knows no such handshake (an older
            version), answered it wrongly or with another key than
            *registered*, or did not prove the password.
        ConnectionClosed: The daemon closed the connection.
        OSError: A frame was not written or read in time.
        ValueError: A frame is not JSON.
    """
    hello, kem = machine_channel.new_hello(local_machine_name(), key.public, password is not None)
    send(
        ws, json.dumps({"type": "auth", "machine": hello.fields()}), timeout=_remaining(deadline),
    )
    answer = recv_auth_reply(ws, timeout=_remaining(deadline))
    kind = answer.get("type") if isinstance(answer, dict) else None
    if kind in ("auth_ok", "auth_required"):
        # What a daemon that reads no hello answers an ``auth`` frame
        # without a password with.
        raise machine_channel.ChannelError(
            "its kiss-web is older than machine links over a tunnel: update it"
        )
    if not isinstance(answer, dict) or kind != machine_channel.ANSWER_TYPE:
        return answer, b""
    session, presented = machine_channel.accept(hello, kem, answer, registered)
    ws.channel = session.channel(client=True)
    # Before the finish goes out: a frame's size is checked against the
    # bound of the moment its first bytes come, and what a daemon sends
    # right behind its ``auth_ok`` must not be cut.
    ws.protocol.max_size = machine_channel.MESSAGE_MAX_BYTES + machine_channel.SEALED_EXTRA_BYTES
    finish = machine_channel.finish(session, key, password, role)
    send(ws, json.dumps(finish), timeout=_remaining(deadline))
    answer = recv_auth_reply(ws, timeout=_remaining(deadline))
    admitted = isinstance(answer, dict) and answer.get("type") == "auth_ok"
    if admitted and password is not None and not session.proves(
        password, False, cast(dict[str, Any], answer).get("proof"),
    ):
        raise machine_channel.ChannelError("the daemon did not prove that it knows the password")
    if admitted:
        ws.channel.limit = machine_channel.MESSAGE_MAX_BYTES
        ws.channel.zstd = machine_channel.opens_zstd(answer)
    return answer, presented


def _refusal(where: str, answer: object) -> tuple[str, float]:
    """Return what a link reports for the frame *answer* a daemon refused it with.

    Returns:
        The message, and the seconds to back off for (0.0: the usual
        ladder).  A refused key or password waits
        :data:`DOWN_BACKOFF`: every one counts toward the daemon's
        lockout of failed sign-ins.
    """
    kind = answer.get("type") if isinstance(answer, dict) else None
    if kind == machine_channel.REFUSAL_TYPE:
        refused = cast(dict[str, Any], answer)
        if refused.get("code") == "password":
            return f"{where} rejected the password", DOWN_BACKOFF
        # The text is the peer's, and before the handshake anybody's who
        # answers at that URL: a short quotation, nothing more.
        return f"{where} refused the link: {str(refused.get('reason', ''))[:200]}", DOWN_BACKOFF
    if kind == "auth_locked":
        return f"{where} takes no sign-in for a while: too many failed ones", DOWN_BACKOFF
    return f"{where} refused the connection: {repr(answer)[:200]}", 0.0


_health_lock = threading.RLock()


@dataclass
class LinkHealth:
    """A machine's back-off record: the last failure and when to dial again.

    Shared by every lane's link to the machine (:func:`link_for`), so
    a machine found down on one lane is reported down on the others
    without each dialling it in turn.  The lanes have a lock each, so
    the record changes under one of its own (:meth:`fail`,
    :meth:`reset`): a failure on one lane and a failure or an answer
    on another leave what one of them after the other does.
    """

    retry_at: float = 0.0
    last_error: str = ""
    failures: int = 0
    """Failures in a row; sets the next back-off (see :data:`DOWN_BACKOFF`)."""

    @locked(_health_lock)
    def fail(self, message: str, backoff: float) -> None:
        """Count a failure and start its back-off (:meth:`MachineLink._fail`).

        The message is stored before the back-off: the lanes read the
        record without the lock, in the order
        :meth:`MachineLink._check_available` reads it, so one that
        sees the new back-off never reports the previous (on a first
        failure, empty) message.
        """
        self.last_error = message
        self.failures += 1
        # The exponent is capped: the ladder tops out at DOWN_BACKOFF
        # after a few steps, and a machine down for days must not
        # overflow the power.
        doublings = min(self.failures - 1, 8)
        wait = backoff or min(DOWN_BACKOFF, FIRST_BACKOFF * 2**doublings)
        self.retry_at = time.monotonic() + wait

    @locked(_health_lock)
    def reset(self) -> None:
        """Start the ladder over and end the back-off under way."""
        self.failures = 0
        self.retry_at = 0.0


class MachineLink:
    """One persistent, authenticated WebSocket to a remote daemon.

    Connects lazily on the first :meth:`request`, re-connects after a
    failure and serialises requests, so the daemon keeps one socket per
    machine across CHATS refreshes.  After a failure the link reports
    the machine down without trying again for a while
    (:data:`FIRST_BACKOFF` seconds, doubling with every failure in a
    row up to :data:`DOWN_BACKOFF`), so an offline machine does not add
    a connection timeout to every CHATS refresh, and a refused key or
    password waits :data:`DOWN_BACKOFF` from the first failure so it is
    not retried often enough to trip the remote daemon's brute-force
    lockout.
    """

    def __init__(
        self, machine: Machine, cert_file: Path | None = None,
        health: LinkHealth | None = None, password: str | None = None,
    ) -> None:
        """A link to *machine*, whose TLS is verified with the pin *cert_file* when it exists.

        Args:
            machine: The machine to dial.
            cert_file: The certificate pinned for it; its registered
                pin by default (:func:`_tls_context` tells what a
                missing file means).
            health: The back-off record to share with the machine's
                other lanes (:func:`link_for`); a link of its own by
                default.
            password: The remote password of the machine's daemon, for
                a link that enrols this machine there instead of being
                registered (:func:`add_and_introduce`): both ends
                prove it in the handshake, and :attr:`presented` is
                the key the daemon is then known by.
        """
        self.machine = machine
        self._cert_file = cert_file if cert_file is not None else machine.cert_file()
        self._password = password
        self.presented = b""  # the key the daemon answered the last handshake with
        self._ws: ClientConnection | None = None
        # RLock: :func:`locked_call` needs the owner check on release.
        # Every lock here is taken on task threads too (the ``/machine``
        # SEA's tools), where the runner's Stop injects
        # ``KeyboardInterrupt`` at any check point, including the one
        # right after a ``with lock:``'s ``__enter__`` (gh-74174).
        self._lock = threading.RLock()
        self._fresh = False  # the request socket has yet to answer its first request
        self._generation = 0
        self._echoes = False  # the daemon's ``echoesGeneration`` (see CORRELATED_REPLIES)
        self._health = health if health is not None else LinkHealth()
        self._retired = False
        self._abandoned: ClientConnection | None = None  # the socket :meth:`abandon` shut down
        # Stream handshakes in flight (:meth:`open_connection`), one
        # token each, which run outside the lock; :meth:`retire` waits
        # for them.  Kept under a lock of their own: the request lock is
        # held for a whole exchange, which a stream must not wait behind.
        self._dialing: set[object] = set()
        self._idle = threading.Condition(threading.RLock())

    def _check_available(self) -> None:
        """Raise the error a retired or backed-off link answers with, if any.

        Drops the socket first when the host has slept since the last
        check (:func:`forget_after_sleep`): the socket is dead and so is
        the back-off a failed poll during the sleep may have left.  The
        drop takes the lock (re-entered by a caller holding it); the
        checks themselves read without it, like the machine's other
        lanes read :class:`LinkHealth`.
        """
        if forget_after_sleep():
            locked_call(self._lock, self._drop)
        if self._retired:
            raise self._retired_error()
        if time.monotonic() < self._health.retry_at:
            raise MachineError(self._health.last_error)

    def _retired_error(self) -> MachineError:
        """Return the error every request of a retired link fails with (no back-off)."""
        return MachineError(f"{self.machine.name}: the machine registry changed, try again")

    def _fail(self, message: str, backoff: float = 0.0) -> MachineError:
        """Record *message* as the link's failure, start the backoff, return the error.

        The back-off is *backoff* seconds when given, else
        :data:`FIRST_BACKOFF` doubled for every failure in a row, up to
        :data:`DOWN_BACKOFF` (:meth:`LinkHealth.fail`).
        """
        self._health.fail(message, backoff)
        error = MachineError(message)
        error.backoff = backoff
        return error

    def abandon(self) -> None:
        """Shut the socket's connection down, without the lock.

        For a host back from sleep (:func:`forget_connections`): the
        daemon at the far end closed the socket while its pings went
        unanswered, so a close handshake would only wait out
        ``close_timeout`` on a dead connection.  The shutdown wakes a
        request in flight on the socket with ``ConnectionClosed``: it
        fails as a sleep of the host, not as a failure of the machine
        (:meth:`_exchange` knows the socket), so the back-off that
        :func:`forget_connections` then clears is not armed again; the
        next request finds the socket closed and reconnects
        (:meth:`request`).  The socket is forgotten by whoever holds
        the lock next.
        """
        ws = self._ws
        if ws is not None:
            self._abandoned = ws
            hang_up(ws)

    def _connect(self, timeout: float) -> None:
        """Open, authenticate and keep the request socket (under the lock); see :meth:`_dial`.

        A :meth:`retire` that ran during the handshake could not reach
        a socket not yet kept: the socket is dropped here instead,
        and the request fails without going out.
        """
        self._check_available()
        self._dial(timeout, stream=False)
        if self._retired:
            self._drop()
            raise self._retired_error()

    def _dial(
        self, timeout: float, stream: bool, bundle: bool = False, views: bool = False,
        slices: bool = False,
    ) -> ClientConnection:
        """Open and authenticate a socket; the handshake has *timeout* seconds.

        Takes no lock: the shared request socket's connect holds the
        link's lock through :meth:`_connect`, while a stream socket
        (:meth:`open_connection`) is the caller's own and connects
        beside a request in flight or another stream's handshake.
        What is shared, the machine's :class:`LinkHealth`, is written
        as :meth:`_fail` describes.

        The socket is opened and authenticated on a thread of its own
        (:meth:`_handshake`, through
        :func:`~kiss.agents.sorcar.local_endpoint.dial_off_thread`,
        which tells what a Stop raised inside those calls used to
        do): a Stop of the calling task ends the wait at once, and the
        dial it gave up on closes its socket and records nothing.
        So does a dial that has not reported :data:`DIAL_GRACE` seconds
        after the handshake's deadline: the lookup of the machine's
        name (or the proxy's) takes no timeout, and held the request,
        and the link's lock with it, for as long as the resolver tried.
        The outcome is recorded here, on the caller's thread.

        The new socket has an owner at every instant.  The dialling
        thread hands it over in a local variable of this thread, and a
        Stop raised before the link kept it left it open with nobody
        to close it, its threads answering the daemon's pings.  So
        whatever cuts this method short hangs up the socket the dial
        reported (:func:`hang_up`), and the request socket (*stream*
        false) is kept as the link's here, not by the caller.  A
        stream's socket is its caller's once this method returns.

        The machine is dialled at its registered URL: its tunnel URL,
        or the ``https://host:port`` of a daemon reached directly
        (past ``$https_proxy`` when the machine was added over ssh,
        through it otherwise).
        The TLS of that URL is verified (:func:`_tls_context`: the
        pinned certificate when the machine has one, else the system's
        trust store), and proves little: behind a tunnel it ends at
        the tunnel's provider.  Who the daemon is, and that nobody in
        between reads or alters a frame, is the work of the channel
        inside the WebSocket (:func:`_open_channel`,
        :mod:`kiss.agents.sorcar.machine_channel`): the daemon must
        answer with the key registered for the machine, this machine
        signs with its own, which the daemon has registered, and
        every frame after that is sealed.  No password is sent, in
        the handshake or after it.  An entry without a key (an older
        version's) is enrolled first (:meth:`_with_key`); a link made
        to enrol (*password* of the constructor) takes the key the
        daemon presents once both ends proved the password.

        The shared request socket (*stream* false) announces itself
        as a daemon link (``"link": true`` in its sealed finish, see
        :func:`_open_channel`): the
        daemon answers its requests but leaves it out of the
        task-event fan-out, so another user's history click on the
        machine does not push a whole transcript at a socket that
        only wants its replies.  A stream socket
        (:meth:`open_connection`) relays a tab's events and stays an
        ordinary peer; one whose reader takes the frames of a burst in
        one says so (*bundle*, ``"bundle": true`` in the same finish),
        as does one whose reader gathers the slices of a transcript
        (*slices*, ``"slices": true``),
        and one that shows no chat tab (the machine's terminals and
        browser pages) says that (*views*, ``"views": true``): the
        daemon sends it nothing that is sent for a chat tab.

        The WebSocket reads no answer to the hello that is longer
        than a handshake needs (``max_size``): whoever answers at the
        URL has proved nothing yet, and that answer is read in the
        clear.  Once it has come, the handshake raises the bound to
        the longest sealed message an admitted daemon may send
        (:func:`_open_channel`; 64 MiB, the daemon's own bound for a
        message, and what sealing adds): with the library default of
        1 MiB a transcript larger than that closed the socket with
        1009 and reported the machine unreachable for
        :data:`DOWN_BACKOFF` seconds.  The channel has the closer
        limit from there (:attr:`machine_channel.Channel.limit
        <kiss.agents.sorcar.machine_channel.Channel.limit>`): what a
        handshake needs until the daemon admitted this machine (a
        longer message is not decrypted), 64 MiB from then on.

        The WebSocket itself compresses nothing (``compression``
        ``None``): it would see sealed bytes only.  The channel
        compresses a text before it seals it
        (:class:`~kiss.agents.sorcar.machine_channel.Channel`): the
        frames a link carries are JSON, and a machine's CHATS page
        (``history``) or a relayed transcript (``task_events``) is
        three to six times smaller compressed, which is what a slow
        network between the two daemons notices.

        The request socket's receive queue is unbounded (``max_queue``
        ``None``).  The daemon's watchdog pushes a ``heartbeat`` frame
        at every socket every 15 s, and the request socket only reads
        between requests: with the library default of 16 queued
        frames the reader paused after four idle minutes, stopped
        handling the pongs of this socket's own keepalive pings, and
        the keepalive closed the socket ("keepalive ping timeout").
        The next request then failed.  The queued frames cost a few
        bytes each and :meth:`request` drains them.  A stream socket
        reads continuously and keeps the default.
        """
        machine = self.machine
        if not machine.key and self._password is None:
            try:
                machine = self._with_key()
            except (MachineError, OSError) as exc:
                # The back-off of the link that enrolled, which had a
                # record of its own: a password the daemon refused
                # counts toward its lockout whoever sent it.
                raise self._fail(
                    f"{machine.name} ({machine.address()}) was added by an older version "
                    f"and could not be enrolled: {exc}",
                    getattr(exc, "backoff", 0.0),
                ) from exc
        where = f"{machine.name} ({machine.address()})"
        if not machine.url:
            raise self._fail(
                f"{where} gave no address when it was added: it can link to this machine, "
                "and cannot be dialled from here"
            )
        try:
            key = own_key()
        except MachineError as exc:
            raise self._fail(f"{where}: {exc}") from exc
        try:
            registered = None if self._password is not None else machine_channel.decoded(
                machine.key,
            )
        except machine_channel.ChannelError as exc:
            raise self._fail(
                f"{where} has no usable key in the registry: remove it and add it again"
            ) from exc
        try:
            ctx = _tls_context(self._cert_file)
        except OSError as exc:  # ssl.SSLError included
            raise self._fail(f"{where} has no usable pinned certificate: {exc}") from exc
        # The direct address of a machine added over ssh is dialled as
        # the login was, past ``$https_proxy``: a proxy that serves the
        # internet refuses a ``CONNECT`` to an internal host's daemon
        # port.  A tunnel URL (no pin) and a machine added by its URL
        # follow the environment.
        proxy: Literal[True] | None = (
            None if machine.ssh and self._cert_file.exists() else True
        )
        # ``parts``: the link joins the parts of a big frame (a
        # transcript, a picture) the daemon sends in pieces, see
        # ``local_endpoint.frame_parts``.  ``bundle``: the reader of
        # this socket takes the frames of a burst in one
        # (``local_endpoint.bundle_frames``).  ``slices``: it gathers
        # the slices of a transcript (``local_endpoint.FrameJoiner``).
        # ``views``: the socket shows no chat tab, so no chat tab's
        # frames are sent to it.
        role: dict[str, Any] = {
            "link": not stream, "parts": True, "bundle": bundle, "slices": slices,
            "views": views,
        }
        if stream:
            role["userBrowser"] = DAEMON_ID
        deadline = time.monotonic() + timeout
        connect = cast(Callable[[], machine_channel.SealedClientConnection], partial(
            _ws_connect, ws_url(machine.url), ssl=ctx, proxy=proxy,
            open_timeout=_remaining(deadline),
            close_timeout=2.0, compression=None,
            max_size=machine_channel.HANDSHAKE_MAX_BYTES + machine_channel.SEALED_EXTRA_BYTES,
            max_queue=16 if stream else None,
            ping_interval=LINK_PING_INTERVAL, ping_timeout=LINK_PING_TIMEOUT,
            create_connection=machine_channel.SealedClientConnection,
        ))
        handed: list[tuple[ClientConnection, object, bytes]] = []
        try:
            try:
                ws = dial_off_thread(
                    partial(
                        self._handshake, connect, role, key, registered, self._password,
                        deadline, handed,
                    ),
                    timeout + DIAL_GRACE,
                )
            except ssl.SSLError as exc:
                raise self._fail(f"{where} refused the TLS handshake: {exc}") from exc
            except InvalidStatus as exc:  # 403: no password set there, no machine registered
                raise self._fail(f"{where} refused the connection: {exc}") from exc
            except (OSError, WebSocketException, ImportError) as exc:
                # WebSocketException: a failed handshake, or a URL or ``$https_proxy``
                # the client cannot use; ImportError: a SOCKS proxy without python-socks.
                raise self._fail(f"{where} is unreachable: {exc}") from exc
            except RuntimeError as exc:  # out of threads: the dial's did not start, or the client's
                raise self._fail(f"{where}: the connection could not start: {exc}") from exc
            _, answer, presented = handed[0]
            if isinstance(answer, Exception):
                raise self._fail(f"{where} did not complete the handshake: {answer}") from answer
            if not (isinstance(answer, dict) and answer.get("type") == "auth_ok"):
                raise self._fail(*_refusal(where, answer))
            self._echoes = answer.get("echoesGeneration") is True
            self.presented = presented
            # The machine answered: the ladder starts over, and the
            # back-off a handshake beside this one (a stream's) may
            # have left goes with it.
            self._health.reset()
            if not stream:
                self._ws = ws
                self._fresh = True
            return ws
        except BaseException:
            # Cut short with the socket open, by a Stop of the calling
            # task above all (a refusal's socket is closed already).
            for opened, _, _ in handed:
                hang_up(opened)
            raise

    def _with_key(self) -> Machine:
        """Give the link its machine with a key: the registry's entry, enrolled when it has none.

        For a link to an entry an older version wrote, at its first
        dial (:func:`_enrol_entry`).  Another process may have
        enrolled the entry meanwhile: the link takes the registry's
        then.  The enrolled entry is registered in place of the one
        that was enrolled, and only while the registry still holds
        that one: an entry removed during its enrolment stays removed.
        The link takes the enrolled machine once the registry is
        written and before it retires the links of the old entry
        (:func:`save_machines`).

        The enrolled machine and the other machines that have a key
        are to meet as an added machine and the others do: the write
        that registers it queues for each the other's card
        (:func:`_replace`), the cards the enrolment named and those
        of the machines registered here since.  They are told once
        the request this dial is for has its answer, outside the
        link's turn (:func:`_tell_queued`); a stream's dial leaves
        that to the machine's next request.  Nothing is told from
        inside the dial: a card that was taken leaves the queue under
        the registry lock, and whoever holds that lock may be waiting
        for this dial.

        The registry lock is waited for :data:`REGISTRY_LOCK_SLICE`
        seconds at a time, and not at all by a retired link.  Whoever
        writes the registry retires the entry's links under that lock
        (:func:`save_machines`), which waits for the dial this method
        runs in (:meth:`retire`): a removal of the entry, or the
        machine's other lane registering its own enrolment.  Waiting
        for the lock in one piece, each waited for the other until
        the lock's minute was up.

        Raises:
            MachineError: The registry no longer holds the entry (it
                was removed, or registered again at another address),
                the enrolment failed, or the registry is busy or
                cannot be read or written.
            OSError: A registry file or certificate cannot be read,
                written or removed (:func:`_put`); the link keeps the
                entry it had.
        """
        legacy = self.machine
        entry = next((m for m in load_machines() if m.name == legacy.name), None)
        if entry is None or (entry.ssh or entry.url) != (legacy.ssh or legacy.url):
            raise self._retired_error()
        if entry.key:
            self.machine = entry
            return entry
        peers = [m for m in load_machines() if m.key]
        fresh, pem = _enrol_entry(entry, peers)
        deadline = time.monotonic() + REGISTRY_LOCK_TIMEOUT
        with ExitStack() as held:
            while True:
                if self._retired:
                    raise self._retired_error()
                try:
                    held.enter_context(registry_lock(REGISTRY_LOCK_SLICE))
                    break
                except MachineError:
                    if time.monotonic() >= deadline:
                        raise
            current, queued = _registry()
            if self._retired or entry not in current:
                raise self._retired_error()
            # Told none: the machine is named every other one once more, and
            # each of those that it takes is then told its card.
            _replace(current, queued, fresh, pem, set(), enrolling=self)
        return fresh

    @staticmethod
    def _handshake(
        connect: Callable[[], machine_channel.SealedClientConnection], role: dict[str, Any],
        key: pqc.SignKey, registered: bytes | None, password: str | None, deadline: float,
        handed: list[tuple[ClientConnection, object, bytes]],
    ) -> ClientConnection:
        """Open a socket with *connect* and run the handshake on it: :meth:`_dial`'s blocking part.

        Runs on the dialling thread
        (:func:`~kiss.agents.sorcar.local_endpoint.dial_off_thread`)
        and touches nothing of the link, so a dial its requester gave
        up on leaves no trace.  The socket is appended to *handed*
        with the daemon's answer (:func:`_open_channel`, which the
        other arguments are for), awaited until the monotonic
        *deadline*, or with the error the exchange ended with, and
        with the key the daemon presented.  The socket is returned
        open for a sealed ``auth_ok`` only and closed otherwise (here,
        not on the requester's thread, where a Stop could land in the
        close).

        Raises:
            Exception: What *connect* raised: the socket did not open.
        """
        ws = connect()
        answer: object = None
        presented = b""
        try:
            answer, presented = _open_channel(ws, role, key, registered, password, deadline)
        except (
            ConnectionClosed, OSError, ValueError, RuntimeError, machine_channel.ChannelError,
        ) as exc:
            # RuntimeError: out of threads, ``send`` could not start its writer.
            answer = exc
        finally:
            if not (isinstance(answer, dict) and answer.get("type") == "auth_ok"):
                ws.close()
        handed.append((ws, answer, presented))
        return ws

    def request(
        self, cmd: dict[str, Any], reply_type: str, timeout: float = REQUEST_TIMEOUT,
        *, errors: bool = False, close_after: bool = False, taken: bool = False,
        also: str = "",
    ) -> dict[str, Any]:
        """Send *cmd* and return the first *reply_type* event answering it.

        An empty *reply_type* is for a command the daemon does not
        answer (``recordFileUsage``): ``{}`` is returned once it is sent.
        A command the daemon answers with one of two events (a
        ``saveProject``: ``projectSaved``, or ``projectError`` for a
        save it does not make) names the second as *also*: the first
        of the two to come is returned as it is.

        With *taken*, the command goes out between two ``ping``s of
        this link's own (they name no user: the daemon answers them
        whoever the command is for).  The daemon runs a connection's
        commands in order, so what it says of the command, it says
        between their two ``pong``s.  An ``error`` frame read before
        the first ``pong`` refuses an earlier command, one that has no
        reply and was not waited for: it is skipped, not taken for
        this command's.  A command that has no reply returns at the
        second ``pong``, when the daemon has done it or refused it; one
        that has a reply is followed by no second ``ping``, its reply
        ends the exchange.

        The command is stamped with a fresh ``generation``; a reply that
        echoes a ``generation`` must echo this one, and one of the
        :data:`CORRELATED_REPLIES` must echo it when the daemon said it
        does (``echoesGeneration`` in its ``auth_ok``); frames already
        buffered from before the command are discarded and other
        frames the daemon pushes meanwhile are skipped.  A
        reply the daemon sent in pieces (a ``fileContent`` of many MB:
        every frame but the last flagged ``more``) comes back joined
        into one.  With
        *errors*, an ``error`` frame answering the command (a refused
        custom-model name, say) comes back as a *reply_type* reply
        carrying its text as ``error``, and whatever else it says as
        it is, instead of being skipped.  The refusal of a command
        that has no reply (*taken*) is the ``error`` frame between the
        two ``pong``s, returned at the second: the link's next request
        finds nothing of this one on the socket.
        *timeout*
        bounds the wait for the reply, however many frames arrive or
        are already buffered; connecting first, when the socket is not
        up, has a budget of *timeout* of its own for the handshake.

        A socket kept from an earlier request may have died meanwhile
        (the daemon restarted, a network blip, its idle keepalive
        failed): when that shows before the command went out, it is
        sent again over a fresh socket before the machine counts as
        down, so a stale socket alone never starts the back-off.  A
        close while waiting for the answer fails the request: the
        machine may have run the command, and a paste or a cherry-pick
        must not run twice.  One kept across a sleep of the
        host is dropped before use (:func:`forget_after_sleep`): it is
        dead, and a request on it would hang for its whole budget.

        The link's turn is waited for *timeout* seconds at most, too:
        a request queued behind a slow one on the same link (the
        remote app probe on the panels lane, say) fails as ``busy``
        when its own budget is up instead of waiting for the whole
        queue, so the thread it runs on is never held longer than its
        caller allowed for.  That failure starts no back-off: the
        machine is not down.

        With *close_after*, the socket is closed once the answer has
        arrived, in the same turn: for a command the daemon goes on
        working on after its answer (a ``saveConfig``: it lists its
        models), on the connection the command came in on, whose next
        frame it reads only when that work has ended.  The request
        that has the link's next turn, one that waited for this turn
        included, opens a connection of its own instead of waiting
        there for its whole budget.

        The first request answered on a socket the link opened,
        whoever it is for (the owner's, a guest's, a probe), is
        followed, outside the link's turn, by what was queued for the
        machine while it could not be reached (:func:`_tell_queued`):
        it answers now.  Not a ``machineIntroduce``, which tells the
        machine cards itself: whoever sent it takes them off the
        queue.

        Raises:
            MachineError: When the daemon is unreachable, refuses this
                machine, does not answer within *timeout* seconds,
                or the link's turn did not come within them.
        """
        try:
            reply, first = locked_call(
                self._lock,
                self._request_locked,
                cmd,
                reply_type,
                timeout,
                errors,
                close_after,
                taken,
                also,
                acquire_timeout=timeout,
            )
        except LockTimeoutError:
            # A command that has no reply waited for its turn alone.
            missed = f"no {reply_type}" if reply_type else f"{cmd.get('type')} not sent"
            raise MachineError(
                f"{self.machine.name} ({self.machine.address()}) is busy: "
                f"{missed} within {timeout:g}s"
            ) from None
        if first:
            _tell_queued(self)
        return reply

    def _request_locked(
        self, cmd: dict[str, Any], reply_type: str, timeout: float, errors: bool,
        close_after: bool, taken: bool, also: str,
    ) -> tuple[dict[str, Any], bool]:
        """:meth:`request`'s body, under the lock.

        The handshake, when the socket is not up, has
        :data:`REQUEST_TIMEOUT` at most even for a longer *timeout*: a
        host that drops packets makes a reachable daemon's handshake
        no longer, and the long budget of a slow exchange must not keep
        the request's thread in a dial that will not succeed.

        An exchange that ends in anything but its answer leaves the
        link no socket.  The errors handled here and in
        :meth:`_exchange` have dropped it.  Anything else is an
        exchange cut short, by a Stop of the calling task above all
        (``KeyboardInterrupt`` raised asynchronously in its thread),
        and its socket cannot be used again: the answer may still
        arrive and pass for the next request's, and a Stop raised
        inside the socket's own receive leaves it unusable (CPython
        3.14 raises it with the frame assembler's mutex held, where
        the next request waited for good; 3.13 with the mark of a
        receive in progress set, where the next request failed and
        backed the machine off).  The socket is forgotten and its
        connection shut down (:meth:`_discard`); no failure is
        recorded, the machine did nothing wrong.  The handler is
        around the calls of :meth:`_exchange`, not in it: the back
        edge of a loop is not always inside the exception table of a
        ``try`` around the loop (see ``local_endpoint._await``), and
        an exception raised there reaches a caller's handler only.

        With *close_after* the socket is closed before the lock is
        given up, so no other request is sent on it (:meth:`request`).

        Returns:
            The answer, and whether it is the first one on a socket
            the link opened, a ``machineIntroduce`` aside
            (:meth:`request` says what follows it).  One request is
            told so, under the lock: two that were answered on the
            socket one after the other both found it new once they
            had given the lock up, and both told the machine what was
            queued for it.
        """
        # A dial runs the sleep check itself (``_check_available``);
        # only a kept socket needs it here.
        if self._ws is not None and forget_after_sleep():
            self._drop()
        kept = self._ws is not None
        if self._ws is None:
            self._connect(min(timeout, REQUEST_TIMEOUT))
        deadline = time.monotonic() + timeout
        try:
            try:
                reply = self._exchange(cmd, reply_type, deadline, timeout, errors, taken, also)
            except ConnectionClosed as exc:
                if not kept:
                    self._drop()
                    raise self._fail(
                        f"{self.machine.name} ({self.machine.address()}) did not answer: {exc}"
                    ) from exc
                logger.info("%s: the link's socket had closed, reconnecting", self.machine.name)
                self._drop()
                self._connect(min(_remaining(deadline), REQUEST_TIMEOUT))
                try:
                    reply = self._exchange(
                        cmd, reply_type, deadline, timeout, errors, taken, also,
                    )
                except ConnectionClosed as again:
                    self._drop()
                    raise self._fail(
                        f"{self.machine.name} ({self.machine.address()}) did not answer: {again}"
                    ) from again
        except BaseException:
            self._discard()
            raise
        finally:
            if close_after:
                self._drop()
        first = self._fresh and cmd.get("type") != "machineIntroduce"
        if first:
            self._fresh = False
        return reply, first

    def _exchange(
        self, cmd: dict[str, Any], reply_type: str, deadline: float, timeout: float,
        errors: bool, taken: bool, also: str = "",
    ) -> dict[str, Any]:
        """Send *cmd* on the open socket and return its *reply_type* answer (under the lock).

        *deadline* bounds the exchange (*timeout* only names the budget
        in the error); *errors*, *taken* and *also* are :meth:`request`'s.

        Raises:
            ConnectionClosed: When the socket was found closed before the
                command went out (the caller may send it again on a
                fresh socket).
            MachineError: When the daemon did not answer before
                *deadline*, or the socket closed after the command went
                out: the machine may have run it, so it must not be sent
                again (the link then backs off); or the link was
                retired (:meth:`retire` closed the socket): the
                registry-changed error, with no back-off; or the host
                slept (:meth:`abandon` shut the socket down): no
                back-off either.
        """
        assert self._ws is not None
        self._generation += 1
        generation = self._generation
        sent = False
        try:
            # Bounded like the reads: a plain ``ws.send`` has no
            # deadline, and one stuck under this lock (the daemon
            # stopped reading) would wedge every later request to
            # the machine, and the link's close at exit.
            frame = cmd | {"generation": generation}
            ping = json.dumps({"type": "ping", "generation": generation})
            # Frames the daemon pushed since the last request (a
            # ``myModelsData`` broadcast for another client's edit,
            # say) are stale: drained first, they can neither pass for
            # this request's answer nor delay it.
            self._drain_buffered(deadline)
            if taken:
                send(self._ws, ping, timeout=_send_budget(deadline))
            send(self._ws, json.dumps(frame), timeout=_send_budget(deadline))
            sent = True
            if not reply_type:
                if not taken:
                    return {}
                send(self._ws, ping, timeout=_send_budget(deadline))
            # *taken*: the daemon speaks of the command after the
            # ``pong`` of the first ``ping`` (``opened``).  A command
            # that has no reply ends at the ``pong`` of the second,
            # with the ``error`` frame that came before it, if any.
            awaited = reply_type or "pong"
            opened = not taken
            refusal: dict[str, Any] = {}
            # A reply sent in pieces (a big file's ``fileContent``, see
            # ``web_server._reply_frames``): every piece but the last
            # carries ``more``.  Joined here, so the caller sees one
            # reply, as from a daemon that sent it whole; each piece
            # proves the daemon is answering and buys the next one the
            # whole *timeout* again.  So does each part of a big frame
            # (``local_endpoint.frame_parts``: a replayed transcript, a
            # picture), joined the same way.
            head: dict[str, Any] | None = None
            pieces: list[str] = []
            joiner = FrameJoiner()
            while True:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"no {awaited} within {timeout:g}s")
                try:
                    text = self._ws.recv(timeout=min(_READ_SLICE, _remaining(deadline)))
                except TimeoutError:
                    continue  # the end of a slice, or of the budget (reported above)
                whole = joiner.feed(json.loads(text))
                if whole is None:
                    deadline = time.monotonic() + timeout
                    continue
                msg = whole[0]
                if not isinstance(msg, dict):
                    continue
                if msg.get("generation", generation) != generation:
                    continue  # another request's answer
                kind = msg.get("type")
                if not opened and kind == "pong":
                    opened = True
                    continue
                if kind == awaited or (also and opened and kind == also):
                    if self._echoes and kind in CORRELATED_REPLIES and "generation" not in msg:
                        continue  # pushed for another client's edit, not an answer
                    if kind == also:
                        return msg
                    if not reply_type:
                        return refusal
                    if head is None and msg.get("more") is not True:
                        return msg
                    if head is None:
                        head = msg
                    pieces.append(str(msg.get("content") or ""))
                    if msg.get("more") is True:
                        deadline = time.monotonic() + timeout
                        continue
                    head["content"] = "".join(pieces)
                    del head["more"]
                    return head
                if msg.get("type") != "error":
                    continue
                # The daemon no longer admits this machine (it was
                # removed there since the link was made): the link is
                # down, as at connect time.
                if msg.get("code") == "auth_failed":
                    self._drop()
                    raise self._fail(
                        f"{self.machine.name} ({self.machine.address()}) no longer admits "
                        "this machine: add it again",
                        DOWN_BACKOFF,
                    )
                # The daemon refused the command (a rejected custom
                # model name, say): for a caller that asked for it,
                # that is the answer, as a reply of the expected type
                # carrying the ``error`` and whatever else the refusal
                # says (what a question of it is about, say), not a
                # timeout that would count the machine as down.  One
                # that came before the command was opened refuses an
                # earlier command, whose sender did not wait for it.
                if errors and opened:
                    error = str(msg.pop("text", "") or "error")
                    answer = msg | {"type": reply_type, "error": error}
                    if reply_type:
                        return answer
                    # Of a command that has no reply: returned at the
                    # ``pong``, which is then not left on the socket
                    # for the link's next request.
                    refusal = refusal or answer
        except (ConnectionClosed, ValueError, OSError, RuntimeError) as exc:
            # OSError: a reply not read in time (``TimeoutError``) among others.
            # RuntimeError: out of threads, ``send`` could not start its writer.
            if self._retired:  # retire() shut the socket down under the request
                self._drop()
                raise self._retired_error() from exc
            # A close before the command went out is the caller's to retry
            # on a fresh socket.  After it, the machine may have the command
            # (a paste, a cherry-pick, an auto-commit): sending it again
            # could run it twice.
            if isinstance(exc, ConnectionClosed) and not sent:
                raise
            abandoned = self._ws is self._abandoned
            self._drop()
            if abandoned:
                # abandon() shut the socket down under the request: the
                # host slept, which is no failure of the machine and
                # starts no back-off.  A command that has no reply was
                # still being written, or waited for (*taken*).
                doing = f"waiting for {reply_type}" if reply_type else f"sending {cmd.get('type')}"
                raise MachineError(
                    f"{self.machine.name} ({self.machine.address()}): the host slept "
                    f"while {doing}; try again"
                ) from exc
            raise self._fail(
                f"{self.machine.name} ({self.machine.address()}) did not answer: {exc}"
            ) from exc

    def _drain_buffered(self, deadline: float) -> None:
        """Discard the frames already received on the open socket (under the lock).

        Bounded by *deadline* but never fails on it: a budget already
        spent (a reconnect that used it up, a caller's zero *timeout*)
        leaves the frames in place and lets :meth:`_exchange` report
        the accurate ``no <reply> within <N>s`` instead of blaming a
        backlog that may not exist.
        """
        assert self._ws is not None
        while time.monotonic() < deadline:
            try:
                self._ws.recv(timeout=0)
            except TimeoutError:
                return

    def _drop(self) -> None:
        """Close and forget the socket (no error is recorded).

        Forgotten whatever ends the close (:meth:`_discard`): a Stop
        raised in the closing handshake left the link a socket that
        was still open, and on CPython 3.14 one with its protocol
        mutex held, where the link's next request waited for good.
        """
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                logger.debug("closing link to %s failed", self.machine.name, exc_info=True)
            finally:
                self._discard()

    def _discard(self) -> None:
        """Forget the socket and shut its connection down, under the lock (no error is recorded).

        For a socket in a state nobody knows (:meth:`_request_locked`
        tells how a Stop leaves one), where :meth:`_drop`'s closing
        handshake would take locks of the socket that may be held
        for good; :func:`hang_up` takes none.  Nothing is left to
        shut down after a close that completed.
        """
        ws, self._ws = self._ws, None
        if ws is not None:
            hang_up(ws)

    def open_connection(
        self, timeout: float = REQUEST_TIMEOUT, bundle: bool = False, views: bool = False,
        slices: bool = False,
    ) -> ClientConnection:
        """Open a fresh authenticated socket to the daemon for a long-lived stream.

        A stream (a chat tab running on the machine, see
        :mod:`kiss.server.remote_tabs`) relays frames for as long as it
        lives, so it cannot take turns on the socket :meth:`request`
        shares.  Unlike that socket it is an ordinary peer of the daemon
        (it needs the tab's task events).  The caller owns the returned
        socket and closes it.

        The handshake runs outside the link's lock (the availability
        check takes it only to drop the shared socket after a sleep,
        and the handshake is counted under the dial lock, where
        :meth:`retire` is checked for again): a stream
        connects beside a request in flight on the shared socket, and
        two streams to the machine (a chat tab's and the machine's view
        stream, opened together by a bind) connect at the same time
        instead of one after the other.

        The handshake is counted in inside the ``try`` that counts it
        out, as a token of its own: a Stop of the calling task is
        raised where the dial lock is released, and with the count
        taken ahead of the ``try`` it stayed, for :meth:`retire` to
        wait its whole bound on.  A Stop raised as the handshake is
        counted out finds the new socket in *opened* and hangs it up:
        returned by the ``try`` itself, it was dropped open, with its
        threads answering the daemon's pings and nobody to close it.

        Args:
            timeout: Seconds the handshake may take.
            bundle: Whether the caller takes the frames of a burst in
                one (:func:`~kiss.agents.sorcar.local_endpoint.bundle_frames`):
                the daemon then sends the frames that queued for the
                socket while it was busy as one bundle, else one by one.
            slices: Whether the caller gathers the slices of a
                transcript
                (:class:`~kiss.agents.sorcar.local_endpoint.FrameJoiner`):
                the daemon then sends a replayed transcript as its
                slices, else in parts as any big frame.  A caller that
                reads the socket frame by frame leaves it off.
            views: Whether the stream shows no chat tab (the machine's
                terminals and browser pages only): the daemon then
                sends it nothing that is sent for a chat tab, which a
                stream gets otherwise, whichever tab it relays.

        Raises:
            MachineError: When the daemon is unreachable or refuses the
                link (the link backs off as after a failed request).
        """
        self._check_available()
        dial = object()
        opened: list[ClientConnection] = []
        try:
            try:
                locked_call(self._idle, self._start_dial, dial)
                opened.append(
                    self._dial(timeout, stream=True, bundle=bundle, views=views, slices=slices)
                )
            finally:
                locked_call(self._idle, self._end_dial, dial)
            return opened[0]
        except BaseException:
            for ws in opened:
                hang_up(ws)
            raise

    def _start_dial(self, dial: object) -> None:
        """Count the stream handshake *dial* in, unless the link is retired (under the dial lock).

        The check is under the lock :meth:`retire` waits under, after
        the one :meth:`_check_available` made without it: a handshake
        counted in is one the retirement waits for, and one the
        retirement has stopped waiting for never starts.
        """
        if self._retired:
            raise self._retired_error()
        self._dialing.add(dial)

    def _end_dial(self, dial: object) -> None:
        """Count *dial* out, counted in or not; wake a waiting :meth:`retire` (dial lock held)."""
        self._dialing.discard(dial)
        self._idle.notify_all()

    def close(self) -> None:
        """Close the socket; the next :meth:`request` re-connects."""
        locked_call(self._lock, self._drop)

    def call_off(self) -> None:
        """Retire the link without waiting for what is under way on it.

        For a caller that gives a dial up and must not wait for it: a
        Stop of ``/kssync`` leaves the dials of its machine check
        running on their own threads.  The link is retired and its
        request socket, when it has one, is shut down
        (:func:`hang_up`): what :meth:`retire` does before it waits.
        A dial under way ends on its own from there.  A request in
        flight fails with the registry-changed error.  A handshake
        that ends afterwards drops its socket (:meth:`_connect`).  An
        enrolment (of an entry that an older version wrote) does not
        write the registry (:meth:`_with_key`).

        What follows a request that already had its answer
        (:func:`_tell_queued`) stops as well: no more of the cards
        queued for the machine go out on this link, and the machines
        of the cards it took by then are not dialled.

        A registry write that has already started is not called off
        and finishes: the one of :meth:`_with_key`, past its check
        under the registry lock, and the one that takes off the queue
        the cards that the machine took (:func:`_took`).
        """
        self._retired = True
        ws = self._ws
        if ws is not None:
            hang_up(ws)

    def retire(self) -> None:
        """Close for good: every later :meth:`request` fails instead of re-connecting.

        Used when the link leaves the daemon-wide cache, so a caller
        that fetched it just before cannot re-open a socket nothing
        closes any more.  Does not wait for a request in flight: the
        socket's connection is shut down first, outside the lock, which
        wakes the request's read with ``ConnectionClosed`` (the request
        then fails with the registry-changed error, sent or not, and
        never re-connects), and only then the lock is taken to close
        and forget the socket.  The shutdown is :func:`hang_up`'s,
        not the socket's own close: a registry change runs on a task's
        thread, and a Stop raised in a close outside the lock left the
        retired link its socket, open, and on CPython 3.14 with the
        protocol mutex held, where a request still on the link never
        ended.  A request still in its handshake, which the shutdown
        cannot reach, is waited for (:data:`REQUEST_TIMEOUT` at most:
        it fails at the end of the handshake, :meth:`_connect`, and
        never sends its command), and so is a stream handshake
        (:meth:`open_connection`, outside the lock; the enrolment of
        an older version's entry, :data:`ENROLL_TIMEOUT`, more): the
        socket it opens is its caller's, who must not be handed one
        after the caller of this method was told the link is closed.
        """
        self.call_off()
        locked_call(self._lock, self._drop)
        locked_call(
            self._idle, self._idle.wait_for, self._dials_done, ENROLL_TIMEOUT + REQUEST_TIMEOUT,
        )

    def _dials_done(self) -> bool:
        """Whether no stream handshake is in flight (under the dial lock)."""
        return not self._dialing


def _remaining(deadline: float) -> float:
    """Seconds left before the monotonic *deadline* (a small positive floor)."""
    return max(0.001, deadline - time.monotonic())


#: The least a request's command write waits, whatever is left of the
#: request's budget.  The write itself takes microseconds (a frame into
#: the kernel's buffer), but the helper thread that performs it
#: (``local_endpoint.send``) may wait longer than a spent budget's
#: floor for a core on a loaded box; a write that lost that race is no
#: daemon that stopped reading, and reporting it as one closed a sound
#: socket and hid the reply's ``no <reply> within <N>s`` (full-suite
#: run of 2026-11-05, a zero *timeout*).  The request's deadline still
#: bounds the reply (:meth:`MachineLink._exchange` checks it before
#: every read); the handshake's ``auth`` frame keeps the handshake's
#: own budget, which :meth:`MachineLink._dial` promises.
_SEND_FLOOR = 1.0

#: The longest a request blocks in one read of its answer.  A Stop of
#: the calling task is raised when a blocking read returns, not while
#: it waits: read to the end of its budget in one piece, a request
#: the daemon did not answer kept a stopped task for the whole budget.
_READ_SLICE = 0.2


def _send_budget(deadline: float) -> float:
    """Seconds a command's write gets: the time to *deadline*, :data:`_SEND_FLOOR` at least.

    Args:
        deadline: The request's monotonic deadline.
    """
    return max(_SEND_FLOOR, deadline - time.monotonic())


_Registration = tuple[str, str, str, str]
"""A machine as registered (name, URL, key, ssh login): what a link
(with its lane), a fetch and a remembered page are keyed by, so a name
registered again for another daemon or at another address shares
none of them with the previous registration."""


def _registration(machine: Machine) -> _Registration:
    """Return *machine*'s :data:`_Registration`."""
    return (machine.name, machine.url, machine.key, machine.ssh)


_links: dict[tuple[str, str, str, str, str], MachineLink] = {}
_links_lock = threading.RLock()


def _cached_link(machine: Machine, lane: str) -> MachineLink | None:
    """Return the cached *lane* link to *machine*, made on first use (under the lock).

    A new lane's link shares the machine's back-off record with the
    lanes already cached, so a machine found down on one lane is not
    dialled again by each of the others.  ``None`` when the registry
    no longer holds *machine* as given (see :func:`link_for`).
    """
    key = (*_registration(machine), lane)
    link = _links.get(key)
    if link is None:
        if machine not in load_machines():
            return None
        health = next(
            (other._health for other_key, other in _links.items() if other_key[:4] == key[:4]),
            None,
        )
        link = _links[key] = MachineLink(machine, health=health)
    return link


def link_for(machine: Machine, lane: str = "") -> MachineLink:
    """Return the daemon-wide cached link to *machine*.

    A link answers one request at a time, so a slow exchange (a
    machine's app probe, a long spend report) holds up every other
    request behind it.  *lane* names a separate link of its own for
    such traffic (the sidebar subpanels' polls use ``"panels"``), so
    the interactive requests (a submit's stream, the settings sheet,
    the Explorer) on the default lane never wait for it.  Every lane
    is retired together by :func:`close_links`.

    A machine the registry no longer holds as given (a
    :class:`Machine` read before a ``/machine remove`` or a
    re-registration) gets a retired link of its own, which answers
    every request with "the machine registry changed, try again" as a
    link the change retired does: a cached one would open a socket
    after the change's sweep (:func:`close_links`), and nothing would
    close it.  The registry is read under the cache's lock, under which
    the sweep evicts after the registry is written, so a change either
    shows in that read or evicts the link.

    Args:
        machine: The registered machine.
        lane: The link's lane; "" for the default one.
    """
    link = locked_call(_links_lock, _cached_link, machine, lane)
    if link is None:
        link = MachineLink(machine)
        link.retire()
    return link


def _evict_links(kept: set[_Registration]) -> list[MachineLink]:
    """Forget and return the cached links of every machine not in *kept* (under the lock).

    A link is judged by what its machine is now, and cached under it
    from here on: the link that enrolled an older version's entry
    (:meth:`MachineLink._with_key`) is the enrolled entry's.  Of two
    links that are the same machine's on the same lane now, the one
    made later goes.
    """
    cached = list(_links.items())
    _links.clear()
    gone: list[MachineLink] = []
    for key, link in cached:
        now = (*_registration(link.machine), key[4])
        if now[:4] in kept and now not in _links:
            _links[now] = link
        else:
            gone.append(link)
    return gone


def close_links(keep: Iterable[Machine] = ()) -> None:
    """Retire and forget the cached links of every machine not in *keep*.

    :func:`save_machines` passes the registry it wrote, so only a
    machine whose entry changed or vanished loses its links (an open
    stream to any other machine survives the change); the ``atexit``
    call keeps nothing.  A machine registered again gets a fresh link
    (its key or its address may have changed).  The history pages
    remembered for the registrations not kept go too: they were kept
    for the daemon's lifetime, one set per key or address a machine
    ever had.
    """
    kept = {_registration(m) for m in keep}
    links: list[MachineLink] = locked_call(_links_lock, _evict_links, kept)
    for link in links:
        link.retire()
    locked_call(_last_pages_lock, _forget_pages, kept)


atexit.register(close_links)


def forget_connections() -> None:
    """Abandon every cached link's socket and clear the back-offs.

    For a host back from sleep (:func:`forget_after_sleep`): every
    socket to a remote daemon is dead (the daemon closed it when its
    pings went unanswered), but nothing here can tell until a request
    has hung on it for its whole budget and backed the machine off.
    The links stay cached and dial afresh on their next use
    (:meth:`MachineLink.abandon`).  The back-offs go once every socket
    is shut down: what a request failed with on a socket still to be
    abandoned goes with them.
    """
    links: list[MachineLink] = locked_call(_links_lock, list, _links.values())
    for link in links:
        link.abandon()
    _end_back_off(links)


_clock_lock = threading.RLock()  # see MachineLink: taken through locked_call
_clocks = (time.time(), time.monotonic())
"""The wall and monotonic clocks at the last :func:`forget_after_sleep` check."""


def _slept(wall: float, mono: float) -> float:
    """Return the wall clock's lead over the monotonic one since the last check (under the lock)."""
    global _clocks
    last_wall, last_mono = _clocks
    _clocks = (wall, mono)
    return (wall - last_wall) - (mono - last_mono)


def forget_after_sleep() -> float:
    """Drop every cached connection when the host slept since the last call.

    The monotonic clock stops while the host sleeps and the wall clock
    does not, so their drift since the last call is the time slept
    (:data:`SLEEP_GAP` names how much counts).  Called before a link
    uses a cached socket and from the daemon's watchdog, so a request
    after a wake dials afresh instead of hanging on a dead socket for
    its whole budget, and nothing a poll during the sleep failed on is
    held against the machine.

    Returns:
        The seconds slept, 0.0 when the host did not sleep (or for
        less than :data:`SLEEP_GAP`).
    """
    slept = locked_call(_clock_lock, _slept, time.time(), time.monotonic())
    if slept < SLEEP_GAP:
        return 0.0
    logger.info("the host slept for %.0fs: dropping the cached links", slept)
    forget_connections()
    return slept


# The short host name each registered machine's daemon last gave of
# itself (registered name -> (host, address)), from the ``machine`` of its
# ``pong`` and the ``localMachine`` of its ``history`` replies; kept
# while the machine is down, and across restarts in HOSTS_FILE, so the
# CHATS rows synced in from a machine that is down still name it.
# Each is remembered with the address of the registration it was
# observed on, as one immutable pair: a name registered again for another
# daemon does not inherit the previous daemon's host name (_host_of).
HOSTS_FILE = "machine_hosts.json"
HOSTS_LOCK_TIMEOUT = 10.0
"""Seconds :func:`note_host` waits for another writer of :data:`HOSTS_FILE`.

A holder reads and rewrites the small file and nothing else, so a
wait this long means a wedged holder: the name is kept in memory only
and saved by a later observation.
"""


def _observations(path: Path) -> dict[str, tuple[str, str]]:
    """Return what the hosts file *path* holds for each name: a host, and where it was observed.

    For a caller that holds the lock of the file.  The address is
    empty in a legacy observation, a bare host name of before a
    record named the address it was observed at (:func:`_bound`).
    No file holds no observation.

    Raises:
        OSError: The file is there and cannot be read.
        MachineError: It is no JSON object.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError as exc:
        raise MachineError(f"the host names saved in {path} cannot be read: {exc}") from exc
    if not isinstance(raw, dict):
        raise MachineError(f"the host names saved in {path} cannot be read: no JSON object")
    found: dict[str, tuple[str, str]] = {}
    for name, saved in raw.items():
        host, address = saved if isinstance(saved, list) and len(saved) == 2 else (saved, "")
        if isinstance(host, str) and isinstance(address, str):
            found[str(name)] = (host, address)
    return found


def _bound(
    found: dict[str, tuple[str, str]], registry: list[Machine],
) -> dict[str, tuple[str, str]]:
    """Return the observations *found* as records: each host with the address it was observed at.

    A legacy observation is bound to the address *registry* holds its
    name at: the registry as it is, whole (:func:`_checked_registry`),
    read under the lock of the hosts file, which a registry
    replacement holds too, so that an old bare host is not paired
    with a new address.  One of a name that is not registered is
    dropped, not inherited by the next machine of that name.
    """
    registered = {machine.name: machine.address() for machine in registry}
    bound = {
        name: (host, address or registered.get(name, ""))
        for name, (host, address) in found.items()
    }
    return {name: record for name, record in bound.items() if record[1]}


def _saved_records() -> dict[str, tuple[str, str]]:
    """Return the records that the hosts file holds, for a reader: none when it cannot be read.

    The first reader of a legacy observation binds it for good
    (:func:`_bound`): the binding is written back.  While the
    registry cannot be read, the legacy observations stay in the file
    as they are and are no record yet.
    """
    path = machine_home() / HOSTS_FILE
    try:
        with exclusive_file_lock(path.with_suffix(".lock"), timeout=HOSTS_LOCK_TIMEOUT):
            found = _observations(path)
            if all(address for _host, address in found.values()):
                return found
            try:
                registry = _machines(_checked_registry())
            except MachineError:
                return _bound(found, [])
            records = _bound(found, registry)
            atomic_write_text(path, json.dumps(records, indent=2))
            return records
    except (OSError, MachineError):
        return {}


_hosts: dict[str, tuple[str, str]] = {}
# Machines whose host name is known in memory only (its save failed): the
# next observation of the same name saves it again.
_unsaved_hosts: set[str] = set()
_hosts_lock = threading.RLock()


def _remember_hosts(records: dict[str, tuple[str, str]], written: str = "") -> None:
    """Take into memory the *records* that the hosts file holds.

    *written* is the name whose record the caller has just saved
    there: it is unsaved no longer.  Any other name that is marked
    unsaved keeps the record that memory has, which is newer than the
    file's, and its mark: the save of another name does not stand
    for the one it is still owed.
    """
    locked_call(_hosts_lock, _take_hosts, records, written)


def _take_hosts(records: dict[str, tuple[str, str]], written: str) -> None:
    """Do what :func:`_remember_hosts` says, under the lock of the remembered hosts."""
    for name, record in records.items():
        if name == written or name not in _unsaved_hosts:
            _hosts[name] = record
    _unsaved_hosts.discard(written)


def _take_unsaved_host(name: str, record: tuple[str, str]) -> None:
    """Take into memory a *record* that the hosts file did not take (under the lock)."""
    _hosts[name] = record
    _unsaved_hosts.add(name)


def _host_is_saved(name: str, record: tuple[str, str]) -> bool:
    """Whether memory holds *record* for *name* as saved (under the lock): one look at both."""
    return _hosts.get(name) == record and name not in _unsaved_hosts


_remember_hosts(_saved_records())


def _host_of(machine: Machine) -> str:
    """Return the host name remembered for *machine* as registered ("" when none).

    A name observed at another address is the host of the daemon the
    machine's name was registered for before, not *machine*'s. An observation
    with no known registration cannot identify a daemon.
    """
    host, address = _hosts.get(machine.name, ("", ""))
    return host if address and address == machine.address() else ""


def _registered_elsewhere(machine: Machine, registry: list[Machine]) -> bool:
    """Whether *registry* holds *machine*'s name for another address than *machine*'s."""
    address = machine.address()
    return bool(address) and any(
        other.name == machine.name and other.address() != address for other in registry
    )


def note_host(machine: Machine, host: Any) -> None:
    """Record the host name *host* that *machine*'s daemon gave of itself.

    Ignored unless a non-empty string; a new name is saved to
    :data:`HOSTS_FILE` (best-effort).  The file is rewritten under a
    file lock from the names it holds plus this one, never from this
    process's whole mapping: the fan-out workers, the sidebar's machine
    rows and a ``/sync_history_and_memory`` process note names at the
    same time, and a writer putting its older mapping over a newer
    file lost the other's name for good (a later identical observation
    found it in memory and wrote nothing).  The names read back are
    taken into memory with it.

    The name is remembered for *machine*'s address
    (:meth:`Machine.address`), which :func:`_host_of` compares.  An
    observation that lands once the registry holds the machine's name
    for another address (the history reply of a registration replaced
    meanwhile) is dropped, under the same file lock: it would put the
    previous daemon's host name over the one the new daemon gave.

    A hosts file or a registry that cannot be read, or holds
    something else than what it is read for, is not taken for an
    empty one: nothing is written over the names of the one, and no
    name is bound to or dropped for the other (:func:`_bound`).  The
    name waits in memory, as when the file is busy.
    """
    if not (isinstance(host, str) and host):
        return
    name, record = machine.name, (host, machine.address())
    if locked_call(_hosts_lock, _host_is_saved, name, record):
        return
    path = machine_home() / HOSTS_FILE
    try:
        with exclusive_file_lock(path.with_suffix(".lock"), timeout=HOSTS_LOCK_TIMEOUT):
            registry = _machines(_checked_registry())
            if _registered_elsewhere(machine, registry):
                return
            records = {**_bound(_observations(path), registry), name: record}
            atomic_write_text(path, json.dumps(records, indent=2))
            _remember_hosts(records, name)
    except (OSError, MachineError):
        # Known in memory, but the next identical observation retries the save.
        locked_call(_hosts_lock, _take_unsaved_host, name, record)


def machine_on_host(host: str, machines: list[Machine]) -> Machine | None:
    """Return the machine of *machines* whose daemon runs on *host*, a short host name.

    The host name its daemon gave of itself (:func:`note_host`) wins;
    otherwise the machine's name, or a host of its address
    (:func:`machine_hosts`) that is *host* or starts with ``host.``.
    Case-insensitive; ``None`` when no machine matches.
    """
    wanted = host.strip().lower()
    if not wanted:
        return None
    for machine in machines:
        if _host_of(machine).lower() == wanted:
            return machine
    for machine in machines:
        names = {machine.name.lower(), *(h.lower() for h in machine_hosts(machine))}
        if any(n == wanted or n.startswith(wanted + ".") for n in names):
            return machine
    return None


def label_synced_rows(sessions: list[dict[str, Any]], machines: list[Machine]) -> None:
    """Attribute the history rows a history sync copied in to the machines they ran on.

    A row of this daemon's history carries ``origin``: the host name of
    the machine its task ran on ('' for this one), which
    ``kiss.scripts.sync_db`` stamps on the rows it copies between
    databases.  The field is removed from every row; a row whose
    origin is a registered machine gets that machine's ``machine`` and
    ``machine_url``, as :func:`fetch_history` stamps the rows it brings,
    so the CHATS panel shows it as that machine's and resumes it there.
    A row whose machine is not registered stays this daemon's.  The
    host names saved by another process (a ``/sync_history_and_memory``
    run, which asks each machine its host name over ssh) are taken in
    first, so a machine whose daemon has never answered maps too; so
    is one saved for another address than the one this process
    remembers (the name was registered again, and only the other
    process has heard the new daemon), unless this process's own is
    the one not saved yet.
    """
    for name, record in _saved_records().items():
        remembered = _hosts.get(name)
        if remembered is None or remembered[1] != record[1]:
            _remember_hosts({name: record})
    for session in sessions:
        machine = machine_on_host(str(session.pop("origin", "") or ""), machines)
        if machine is not None:
            session["machine"] = machine.name
            session["machine_url"] = machine.url


def machine_label(machine: Machine) -> str:
    """Return what to call *machine* on screen.

    Its daemon's own host name (:func:`note_host`) when it was
    registered under the default name, the host of its address
    (:func:`default_name`), so an address-registered machine reads
    ``gpu-box`` rather than ``10.0.0.7``; a name the user chose is
    kept, as is the name while the daemon has never answered.
    """
    if machine.name == default_name(machine.ssh or machine.url):
        return _host_of(machine) or machine.name
    return machine.name


def fetch_history(
    machine: Machine, query: str, tag: str, limit: int, user: str = "", scope: str = "",
    project: str = "", offset: int = 0,
) -> HistoryPage:
    """Return up to *limit* history rows of *machine* matching *query* and *tag*.

    With *project*, the rows of the chats in that project of the
    machine, from the *offset*-th on: what a project row of the CHATS
    panel lists when the project is the machine's.

    The request names *user*, the address of whom the rows are for, as
    every command forwarded to the machine names its sender: the
    machine's daemon lists what that person may see there (all of it
    for its owner; for a guest of it their own tasks and what is shared
    with them) and says on each row what they may do with it.  *scope*
    picks among those rows as on this daemon: ``"mine"``, ``"shared"``,
    ``""`` for both.  An empty *user* names nobody: the machine answers
    whoever holds its password or its SSH account, its owner.  A daemon
    from before there were users knows neither field and sends all its
    rows, which say nothing of access: they are its owner's, so for
    ``"shared"`` such a machine has no rows.

    Asks the remote ``getHistory`` for all the rows still wanted in one
    request, and again while the machine sends as many as it grants: the
    reply's ``limit`` (``HISTORY_MAX_PAGE`` at most), or ``HISTORY_PAGE``
    of a daemon too old to name one, which sends a page whatever it is
    asked for.  It asks for the machine's own rows only (``machine:
    LOCAL_MACHINE``) so two daemons registered with each other do not
    query each other without end, and stamps every row with ``machine``
    (the name) and ``machine_url`` (the machine's URL).  The page's
    date range is
    the remote history's.  The reply's ``localMachine`` is the
    machine's own host name (:func:`note_host`).

    A machine that refuses the request (it does not let *user* in:
    an ``error`` frame, :meth:`MachineLink.request`) lists nothing
    for them: the page is empty, as soon as the refusal comes.  The
    machine answered, so its link stays up: waited out as a
    ``history`` that never comes, the refusal dropped the connection
    and backed off a machine that answers, which then counted as
    unreachable.

    Raises:
        MachineError: When the machine cannot be queried.
    """
    link = link_for(machine)
    page = HistoryPage()
    # Named only when there is one: the request for every row is the
    # one a daemon from before there were projects knows.
    of_project = {"project": project} if project else {}
    while len(page.rows) < limit:
        reply = link.request({
            "type": "getHistory", "query": query, "tag": tag,
            "offset": offset + len(page.rows),
            "limit": limit - len(page.rows), "machine": LOCAL_MACHINE,
            "user": user, "scope": scope, **of_project,
        }, "history", errors=True)
        if "error" in reply:
            logger.info(
                "CHATS: %s (%s) lists nothing for %s: %s",
                machine.name, machine.address(), user or "a user signed in nowhere", reply["error"],
            )
            return HistoryPage()
        note_host(machine, reply.get("localMachine"))
        rows = [s for s in reply.get("sessions") or [] if isinstance(s, dict)]
        if scope == "shared" and any("access" not in s for s in rows):
            # A daemon from before there were users: every row is its owner's.
            return HistoryPage()
        for session in rows:
            session["machine"] = machine.name
            session["machine_url"] = machine.url
        page.rows.extend(rows)
        date_range = reply.get("dateRange")
        if isinstance(date_range, dict):
            page.date_min, page.date_max = _float_or_none(date_range.get("min")), _float_or_none(
                date_range.get("max"),
            )
        granted = reply.get("limit")
        if len(rows) < (granted if isinstance(granted, int) and granted > 0 else HISTORY_PAGE):
            break
    del page.rows[limit:]
    return page


def _float_or_none(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


# The history page each registration of a machine last answered a view
# with ((registration, query, tag, user, scope) -> the page), shown while the
# machine does not answer; of a registration's filtered views only the
# latest answered is kept (see _fetch_quietly), and a registration's
# pages go when it leaves the registry (close_links).  Read and written
# under _last_pages_lock: the fan-out workers store their pages at
# once, and one pruning the dict while another inserts into it would
# raise RuntimeError (dictionary changed size during iteration).
# Reentrant for locked_call: close_links runs on task threads too.
_PageKey = tuple[str, str, str, str, str, str, str, str]
_last_pages: dict[_PageKey, HistoryPage] = {}
_last_pages_lock = threading.RLock()
# Under the same lock: the signed-in user the pages are remembered
# for, whoever asked last (_remember_for).
_remembered_user = ""


def _forget_pages(kept: set[_Registration]) -> None:
    """Forget the pages remembered for every registration not in *kept* (under the lock)."""
    for key in [key for key in _last_pages if key[:4] not in kept]:
        del _last_pages[key]


HISTORY_FANOUT_WAIT = 2.0
"""Seconds a history reply waits for the registered machines' pages.

A machine that has not answered by then (its link is being dialled
again after a failure, the network to it is slow) contributes the
page it last answered with, as a machine that does not answer does
(:func:`_fetch_quietly`), and the reply
goes out: the CHATS rows of this daemon and of the machines that did
answer are not held back for it.  Its fetch runs on, and when the
page it brings differs from the one served in its place, the reply's
``late`` callback asks the pages to refresh (:func:`merged_history`).
"""

# The fetches under way, by (registration, query, tag, user, scope, limit): a reply
# that comes while a machine's page is still being fetched for the same
# view waits for that fetch instead of starting another.
_FetchKey = tuple[str, str, str, str, str, str, str, str, int]
_fetches: dict[_FetchKey, Future[HistoryPage]] = {}
_fetches_lock = threading.Lock()
_fetch_pool = ThreadPoolExecutor(thread_name_prefix="chats-fan-out")


def _last_page(
    machine: Machine, query: str, tag: str, limit: int, user: str = "", scope: str = "",
) -> HistoryPage:
    """Return the page *machine* last answered *query* and *tag* with, trimmed to *limit*.

    An empty page for a view the machine, as registered, has not
    answered (or not since another filtered view: see
    :func:`_fetch_quietly`), and so for a name registered again for
    another daemon (another address or login: another daemon's chats).
    The page of one *user* is never another's, and each *scope* has a
    page of its own, exactly what the machine last answered that view:
    this is what a reply is given while a fetch outlasts
    :data:`HISTORY_FANOUT_WAIT`, and what the fetch leaves here is
    compared with it (:func:`_landed_late`).  A scope not answered
    yet is read off the page of everything (:func:`_in_scope`).
    """
    view = (*_registration(machine), query, tag, user)
    with _last_pages_lock:
        last = _last_pages.get((*view, scope))
        if last is None and scope:
            last = _last_pages.get((*view, ""))
            if last is not None:
                rows = [row for row in last.rows if _in_scope(row, scope)]
                last = HistoryPage(rows, last.date_min, last.date_max)
    if last is None:
        return HistoryPage()
    return HistoryPage(last.rows[:limit], last.date_min, last.date_max)


def _in_scope(row: dict[str, Any], scope: str) -> bool:
    """Whether *row* of a machine's page is of the list *scope* of the page's user.

    By what the machine said the user may do with the row
    (``access``): their own rows are of ``"mine"``, the others of
    ``"shared"``, every row of ``""``.  A row that says nothing is its
    machine's owner's (:func:`fetch_history`).
    """
    return not scope or (row.get("access", "owner") == "owner") == (scope == "mine")


def _offline_page(
    machine: Machine, query: str, tag: str, limit: int, user: str = "", scope: str = "",
) -> HistoryPage:
    """Return the page that stands in for *machine* when it cannot be queried.

    Made of what the machine last said of each of the two parts of a
    user's rows, their own (``"mine"``) and what is shared with them
    (``"shared"``): of the pages remembered for the view, the part's
    own and the one of everything, the one answered last holds the
    part.  So a task the machine's newest answer no longer lists
    (deleted, or no longer shared with the user) does not come back
    from an older page, whatever the order and the length of the
    pages; a row that answer did not reach is not shown either.  The
    rows of one page stay in the machine's order, so a view answered
    after every other is stood in for by its own page as it came;
    those of two pages are ordered like the merged list
    (:func:`_history_order`).  Trimmed to *limit*.
    """
    view = (*_registration(machine), query, tag, user)
    with _last_pages_lock:
        # In the order they were answered in (see _fetch_quietly).
        answered = {key[7]: page for key, page in _last_pages.items() if key[:7] == view}
    held = {
        part: next((s for s in reversed(answered) if s in ("", part)), None)
        for part in ("mine", "shared") if scope in ("", part)
    }
    holders = dict.fromkeys(holder for holder in held.values() if holder is not None)
    rows = [
        row
        for holder in holders
        for row in answered[holder].rows
        if any(held[part] == holder and _in_scope(row, part) for part in held)
    ]
    if len(holders) > 1:
        rows.sort(key=_history_order, reverse=True)
    mins = [page.date_min for page in answered.values() if page.date_min is not None]
    maxs = [page.date_max for page in answered.values() if page.date_max is not None]
    return HistoryPage(rows[:limit], min(mins) if mins else None, max(maxs) if maxs else None)


def _remember_for(user: str) -> None:
    """Remember the machines' pages for *user* from now on, when *user* is somebody.

    Only the owner of this daemon asks the machines, with the address
    they are signed in with, and a program on this machine, as nobody
    (``""``): the pages of an address the owner signed in with before
    are of no use any more and would stay for the daemon's life.  They
    go when another address asks, and a fetch of theirs that lands
    after that is not remembered (:func:`_fetch_quietly`): by the
    order the fetches end in, the page of a former user took the
    place of the pages of the user signed in now.
    """
    global _remembered_user
    with _last_pages_lock:
        if user and user != _remembered_user:
            _remembered_user = user
            for key in [key for key in _last_pages if key[6] not in ("", user)]:
                del _last_pages[key]


def _fetch_quietly(
    machine: Machine, query: str, tag: str, limit: int, user: str = "", scope: str = "",
) -> HistoryPage:
    """Return *machine*'s history page, or its last one while it does not answer.

    A machine that cannot be queried (the host is down or asleep, the
    SSH tunnel timed out, the link is backing off after a failure)
    must not make its chats vanish from the CHATS panel for that
    reply: the page is remembered per registration and view and served
    again, trimmed to *limit*, while the machine does not answer (a
    warning is logged; :func:`_last_page`).  A filtered view (a *query*
    or a *tag*) is remembered too, else one whose fetch outlasts
    :data:`HISTORY_FANOUT_WAIT` never shows: the refresh its late
    callback asks for (:func:`merged_history`) would serve the empty
    fallback and fetch afresh, without end.  Only the latest filtered
    view answered is kept per registration (a page per query typed
    would grow without bound), beside the unfiltered one.  A view has
    a page per user and scope, which are few: three scopes, and the
    owner of this daemon and nobody (:func:`_remember_for`; the page
    of a user who is no longer the one remembered is returned and not
    kept).  While the machine cannot be queried the view is shown what
    its newest pages hold (:func:`_offline_page`).

    The page of a registration that left the registry while it was on
    its way is returned but not remembered: the sweep of that
    registration's pages (:func:`close_links`) has run, and nothing
    would drop the page, or its key with the registration's password,
    for the daemon's life.  The registry is read under the cache's
    lock, under which the sweep runs after the registry is written, so
    a change either shows in that read or sweeps the page.
    """
    try:
        page = fetch_history(machine, query, tag, limit, user, scope)
    except MachineError as exc:
        logger.warning("CHATS: %s", exc)
        return _offline_page(machine, query, tag, limit, user, scope)
    key = (*_registration(machine), query, tag, user, scope)
    with _last_pages_lock:
        if machine not in load_machines() or user not in ("", _remembered_user):
            return page
        if query or tag:
            kept = (("", ""), key[4:6])
            for other in [k for k in _last_pages if k[:4] == key[:4] and k[4:6] not in kept]:
                _last_pages.pop(other, None)
        # Put last: the dict keeps the pages in the order they were answered in.
        _last_pages.pop(key, None)
        _last_pages[key] = page
    return page


def _shared_fetch(
    machine: Machine, query: str, tag: str, limit: int, user: str = "", scope: str = "",
) -> Future[HistoryPage]:
    """Return the fetch of *machine*'s page for this view under way, starting one if none is.

    The fetch is shared by registration (:func:`_registration`) as
    well as view: a name registered again for another daemon, or with
    other credentials, does not join the fetch of the previous one, and
    the fetch for one *user* or *scope* is not another's.
    """
    key = (*_registration(machine), query, tag, user, scope, limit)
    with _fetches_lock:
        future = _fetches.get(key)
        started = future is None
        if future is None:
            future = _fetch_pool.submit(_fetch_quietly, machine, query, tag, limit, user, scope)
            _fetches[key] = future
    if started:
        # Outside the lock: a fetch already done (a failure cached in
        # back-off) runs the callback here and now, which takes it.
        future.add_done_callback(partial(_forget_fetch, key))
    return future


def _forget_fetch(key: _FetchKey, future: Future[HistoryPage]) -> None:
    """Drop the finished *future* from the fetches under way."""
    with _fetches_lock:
        if _fetches.get(key) is future:
            del _fetches[key]


def _landed_late(
    served: HistoryPage, late: Callable[[], None],
    view: tuple[Machine, str, str, int, str, str], future: Future[HistoryPage],
) -> None:
    """A fetch that ended after its reply went out: call *late* when it brought another page.

    *served* is the page of *view* (the arguments of
    :func:`_last_page`) the reply was given, and it is compared with
    that page as it is now: the one the fetch left there.  A fetch
    that failed left none and asks for nothing.  What it returns, to
    the replies still waiting for it, is the offline page
    (:func:`_fetch_quietly`), which differs from the view's last page
    whenever a newer answer for another scope holds one of its parts:
    compared with that, every failure of a busy machine asked the
    pages to refresh again, with no new answer to show them.
    """
    if _last_page(*view).rows != served.rows:
        late()


def merged_history(
    local: HistoryPage, machines: list[Machine], query: str, tag: str, offset: int, limit: int,
    late: Callable[[], None] | None = None, user: str = "", scope: str = "",
) -> HistoryPage:
    """Return page *offset*..*offset+limit* of the union of all machines' history.

    Each machine is asked for the rows of *user* and of *scope*, as
    *local* holds this daemon's (:func:`fetch_history`); a *scope*
    that is neither ``"mine"`` nor ``"shared"`` is ``""``, everything.

    *local* must hold the local rows ``0 .. offset+limit`` (not just the
    requested page) so the union can be re-paginated; its date range is
    widened by the remote histories'.  Rows are ordered running first,
    then pinned, then the rest, newest first inside each, like the
    local list (:func:`_history_order`); rows that tie keep their
    source's order, local before remote, earlier machine first.  Of
    several copies of one task id the one that sorts first is kept; it
    is of a running chat (``chat_running``) when any copy says so, as
    the copy a history sync left here is stamped by this daemon, where
    the chat does not run.
    Because every source is itself ordered that way and the ranking of
    a copy never depends on what else is loaded, the page is the same
    whichever pages were loaded before it: a task never shows twice or
    goes missing across pages.  A machine that does not answer
    contributes the page it last answered the view with, if any
    (:func:`_fetch_quietly`; a warning is logged), and so does one that
    has not answered within :data:`HISTORY_FANOUT_WAIT` seconds: its
    fetch runs on and *late*, when given, is called once the page it
    brings differs from the one served in its place, so the caller can
    have the CHATS panels refresh.
    """
    need = offset + limit
    if scope not in ("mine", "shared"):
        scope = ""
    _remember_for(user)
    futures = [_shared_fetch(m, query, tag, need, user, scope) for m in machines]
    wait(futures, timeout=HISTORY_FANOUT_WAIT)
    pages = [local]
    for machine, future in zip(machines, futures, strict=True):
        if future.done():
            pages.append(future.result())
            continue
        view = (machine, query, tag, need, user, scope)
        served = _last_page(*view)
        pages.append(served)
        if late is not None:
            future.add_done_callback(partial(_landed_late, served, late, view))
    best: dict[str, tuple[tuple[int, float, int, int], dict[str, Any]]] = {}
    of_running_chat: set[str] = set()
    for source, page in enumerate(pages):
        for rank, session in enumerate(page.rows):
            key = str(session.get("task_id") or session.get("id") or id(session))
            if session.get("chat_running"):
                of_running_chat.add(key)
            order = (*_history_order(session), -source, -rank)
            if key not in best or order > best[key][0]:
                best[key] = (order, session)
    for key in of_running_chat:
        order, session = best[key]
        if not session.get("chat_running"):
            # A row of its own: the pages are kept and served again.
            best[key] = (order, {**session, "chat_running": True})
    ranked = sorted(best.values(), key=operator.itemgetter(0), reverse=True)
    mins = [p.date_min for p in pages if p.date_min is not None]
    maxs = [p.date_max for p in pages if p.date_max is not None]
    return HistoryPage(
        [session for _order, session in ranked[offset:need]],
        min(mins) if mins else None, max(maxs) if maxs else None,
    )


def _history_order(session: dict[str, Any]) -> tuple[int, float]:
    """Sort key of the merged list: running tasks, then pinned rows, then the rest.

    A row is pinned when its task (``is_pinned``) or its chat
    (``chat_is_pinned``) is; one that runs sorts as running.  Inside
    each of the three the latest completed row comes first: the
    completion time is ``endTs`` (epoch ms) when set, else the launch
    ``timestamp`` (epoch seconds).  The same key the local list sorts
    by (``persistence._history_order_sql``).  The matches a search
    finds in the archive of a history (``archived``) come after all
    of these, as each machine lists them after its live matches: a
    live task of a chat still in use may be older than they are.
    """
    end_ms = float(session.get("endTs") or 0)
    done = end_ms / 1000.0 if end_ms > 0 else float(session.get("timestamp") or 0.0)
    if session.get("archived"):
        return -1, done
    if session.get("is_running"):
        return 2, done
    pinned = session.get("is_pinned") or session.get("chat_is_pinned")
    return (1 if pinned else 0), done
