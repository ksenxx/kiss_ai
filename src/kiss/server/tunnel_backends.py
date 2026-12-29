# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The tunneling modes, the sign-in they need, and the tunnels that are not cloudflared's.

:class:`kiss.server.web_server.RemoteAccessServer` runs ``cloudflared`` itself,
as a free quick tunnel (``cloudflare``) or as a named tunnel with a token
(``cloudflare-named``, :func:`named_tunnel`).  For another provider it keeps
one :class:`ProcessTunnel`: a client process that forwards a public
``https://`` name to the web app's loopback port and prints that name once
visitors can reach it.  ``kiss-web`` picks the mode from the
``KISS_TUNNEL_PROVIDER`` environment variable or the ``tunnel_provider`` key of
``$KISS_HOME/config.json`` (:func:`resolve_provider`).  Whatever the mode, it
runs a tunnel only while somebody is signed in with Google or Okta
(:func:`account`).

* ``tailscale`` (:class:`TailscaleFunnelTunnel`) runs ``tailscale funnel
  <port>`` in the foreground, so the funnel exists exactly as long as the
  process does.
* ``kiss-relay`` (:class:`KissRelayTunnel`) runs the KISS tunnel server's
  client, ``kiss-relay client``.  TLS ends in that client, on this machine:
  the relay forwards ciphertext it cannot read.

Both hand a visitor's request to the web app from a loopback socket with the
public ``Host``, the visitor's address in ``X-Forwarded-For``, and
``X-Forwarded-Host`` and ``X-Forwarded-Proto``.  Any of the three headers makes
the web app ask for the remote password instead of trusting the loopback peer
(``_forwarded_client_ip`` in :mod:`kiss.server.web_server`).

A client never outlives the daemon: :meth:`ProcessTunnel.stop` ends it, and a
daemon that dies without stopping it (``SIGKILL``, a crash) still takes it
along (:data:`kiss.server.services.TIED`; not on Windows, which has no ``sh``).
The next daemon starts a fresh client.  The KISS relay's URL survives that:
the client keeps its name and credentials in ``$KISS_HOME/relay``.

The Settings sheet's "Access my machine from the Internet" subpanel is served
from here too: :func:`settings_status` lists the tunneling modes and names the
one in force, :func:`set_mode` stores another one, :func:`start_login` signs
the sheet's user in to the KISS relay (:class:`RelayLogin`) and :func:`logout`
signs them out.

A relay that has a signing key signs what it says of a sign-in, and the daemon
holds it to the key it pinned at first use (:mod:`kiss.server.relay_key`): the
saved login counts only while that key vouches for it (:func:`account`).
"""

from __future__ import annotations

import abc
import contextlib
import hashlib
import http.client
import json
import logging
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlsplit

from kiss.agents.sorcar import http_deadline
from kiss.core import pqc
from kiss.core.config import machine_home, machine_path
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.processes import (
    exit_status_unreaped,
    exited_unreaped,
    pid_handed_on,
    popen_process_group,
    terminate_process_group,
)
from kiss.core.remote_password import ensure_password
from kiss.core.user_config import load_config, save_config
from kiss.server import relay_key
from kiss.server.services import TIED

logger = logging.getLogger(__name__)

CLOUDFLARE = "cloudflare"
"""The free Cloudflare quick tunnel: a ``*.trycloudflare.com`` address that changes."""
CLOUDFLARE_NAMED = "cloudflare-named"
"""A Cloudflare named tunnel: the fixed address of the user's own token (:func:`named_tunnel`)."""
TAILSCALE = "tailscale"
KISS_RELAY = "kiss-relay"
DEFAULT_RELAY_URL = "https://relay.projectberkeley.ai"
LOGIN_PROVIDERS = ("google", "okta")
"""Who the KISS relay's client can log its user in with; the first is the default."""
LOGIN_SECONDS = 900.0
"""How long the KISS relay keeps a login open for its user."""
LOGIN_GRACE_SECONDS = 120.0
"""How much longer the relay's client may take to end by itself: it learns that the relay
closed the login from a poll, which it makes every half minute at most and gives a minute."""
LOGIN_PROMPT_SECONDS = 60.0
"""How long :func:`start_login` waits for the client to print where its user approves the login:
the time the client gives the relay to answer."""
STOP_GRACE_SECONDS = 5.0
POLL_SECONDS = 0.1
"""How often :meth:`ProcessTunnel.start` checks for the URL or the client's exit."""
DOWNLOAD_TIMEOUT_SECONDS = 30.0
DOWNLOAD_SECONDS = 600.0
"""How long one download may take in all, the redirects it follows included, whatever it
waits for when they are over (:class:`~kiss.agents.sorcar.http_deadline.Deadline`).
:data:`DOWNLOAD_TIMEOUT_SECONDS` bounds each wait for the relay (for a connection, for the
start of an answer, for more of it), which a body that keeps trickling in never exceeds."""
_CLIENT_DOWNLOAD_MAX_BYTES = 64 * 1024 * 1024
"""The most one download may hold.  A client is 16 to 19 MB as the relay
publishes it and 25 to 27 MB built without ``-ldflags "-s -w"`` (2026-12)."""
_CLIENT_OUTPUT_LINE_MAX = 64 * 1024
OUTPUT_TAIL_LINES = 20
"""How many of a client's latest lines are searched for the URL and reported when it fails."""


class ProcessTunnel(abc.ABC):
    """A tunnel kept up by one client process that prints its public URL.

    A subclass names its provider, builds the client's command line
    (:meth:`command`) and gives the pattern of the output that announces the
    URL (:attr:`ready`).

    Attributes:
        url: The public ``https://`` URL the running client announced;
            ``None`` before that and after :meth:`stop`.
        notify: Called with a notice for the user's message board when the
            client waits for its user before it can announce the URL (the
            KISS relay's login, :func:`login_notice`); ``None`` leaves that
            to the log.  It runs on the thread that reads the client's
            output, which reads on once it returns.
    """

    provider: str
    """The ``tunnel_provider`` value that selects this tunnel; it labels the logs."""
    ready: re.Pattern[str]
    """Searched in the client's output; group 1 is the public URL."""
    ready_timeout = 60.0
    """Seconds :meth:`start` waits for :attr:`ready`."""

    def __init__(self) -> None:
        """Create the tunnel; nothing runs until :meth:`start`."""
        self.url: str | None = None
        self.notify: Callable[[str], None] | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._starting = threading.Lock()
        self._stops = 0
        self._wait = 0.0  # seconds the start in flight waits for the URL

    @abc.abstractmethod
    def command(self, local_port: int) -> list[str] | None:
        """Return the client's command line, or ``None`` (logged) when it cannot be run.

        Args:
            local_port: The web app's port on ``127.0.0.1``.
        """

    def start(self, local_port: int, superseded: Callable[[], bool] | None = None) -> str | None:
        """Start the client and wait until it announces the public URL.

        A client left by an earlier start is stopped first, so this also
        restarts a client that died.  Concurrent calls run one after another.

        Args:
            local_port: The web app's port on ``127.0.0.1``.
            superseded: Asked once, before the client's command is
                prepared: whether the caller asked for this tunnel to be
                stopped.  It tells of a :meth:`stop` that ran before this
                start could see one (it found no client, and this start
                would run one all the same).

        Returns:
            The public ``https://`` URL.  ``None`` when the client cannot be
            run, exits or announces no URL within :attr:`ready_timeout`
            seconds (it is stopped then; a client whose user has to log in
            is given the time of the login as well), or when :meth:`stop`
            is called meanwhile.
        """
        with self._starting:
            with self._lock:
                stops = self._stops
            self._terminate()
            if superseded is not None and superseded():
                return None
            command = self._prepared(local_port, stops)
            if command is None:
                return None
            with self._lock:
                if self._stops != stops:  # stop() ran as the command was ready
                    return None
                logger.info("Starting the %s tunnel: %s", self.provider, " ".join(command))
                try:
                    proc = self._proc = _spawn(self.provider, command)
                except OSError as exc:
                    logger.warning("%s tunnel: cannot run %s: %s", self.provider, command[0], exc)
                    return None
            lines: deque[str] = deque(maxlen=OUTPUT_TAIL_LINES)
            reader = threading.Thread(
                target=self._drain,
                args=(proc, lines),
                name=f"{self.provider}-tunnel-output",
                daemon=True,
            )
            self._wait = self.ready_timeout
            try:
                reader.start()
            except RuntimeError as exc:  # no thread: nothing would read what the client prints
                logger.warning("%s tunnel: cannot follow its client: %s", self.provider, exc)
                self._terminate()
                assert proc.stdout is not None
                proc.stdout.close()
                return None
            started = time.monotonic()
            while (
                self.url is None
                and not exited_unreaped(proc)
                and time.monotonic() - started < self._wait
            ):
                time.sleep(POLL_SECONDS)
            with self._lock:
                if self._proc is not proc or self.url is not None:
                    return self.url  # None when stop() took the client
            status = exit_status_unreaped(proc)
            self._terminate()
            reader.join(STOP_GRACE_SECONDS)  # the client's last lines, for the report below
            with self._lock:
                output = "".join(lines).rstrip()
            logger.warning(
                "%s tunnel not started: the client %s. Its last output:\n%s",
                self.provider,
                f"announced no URL within {self._wait:g}s"
                if status is None
                else f"exited with status {status}",
                output,
            )
            return None

    def _prepared(self, local_port: int, stops: int) -> list[str] | None:
        """Return :meth:`command`'s command line, or ``None`` as soon as :meth:`stop` runs.

        The command can take minutes to prepare (the KISS relay's client is
        downloaded at its first use, :func:`download_client`), and what stops
        the tunnel must not wait that long.  So it is prepared on a thread of
        its own, which a stop leaves to end by itself: a client it installs is
        there for the next start.  Where no thread can be started there is no
        command (logged): prepared here, it would keep a stop waiting.

        Args:
            local_port: The web app's port on ``127.0.0.1``.
            stops: :attr:`_stops` when this start began.
        """
        prepared: Future[list[str] | None] = Future()
        thread = threading.Thread(
            target=self._prepare,
            args=(local_port, prepared),
            name=f"{self.provider}-tunnel-command",
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError as exc:
            logger.warning("%s tunnel: cannot prepare its client: %s", self.provider, exc)
            return None
        while thread.is_alive():
            thread.join(POLL_SECONDS)
            with self._lock:
                if self._stops != stops:
                    return None
        return prepared.result()

    def _prepare(self, local_port: int, prepared: Future[list[str] | None]) -> None:
        """Give *prepared* what :meth:`command` returns or raises: :meth:`_prepared`'s thread."""
        try:
            prepared.set_result(self.command(local_port))
        except BaseException as exc:  # noqa: BLE001 - raised again by the start that waits
            prepared.set_exception(exc)

    def is_alive(self) -> bool:
        """Whether the client of the last :meth:`start` is still running."""
        proc = self._proc
        return proc is not None and not exited_unreaped(proc)

    def stop(self) -> None:
        """Stop the client with everything it started; a :meth:`start` in flight gives up.

        ``SIGTERM`` to its process group, ``SIGKILL`` after
        :data:`STOP_GRACE_SECONDS`.  Does nothing when no client runs.
        """
        with self._lock:
            self._stops += 1
        self._terminate()

    def _terminate(self) -> None:
        """Stop the running client, if any, and forget its URL."""
        with self._lock:
            proc, self._proc, self.url = self._proc, None, None
        if proc is None:
            return
        terminate_process_group(proc, STOP_GRACE_SECONDS)
        if proc.stdin is not None:  # the tie, once nothing is left for it to stop
            proc.stdin.close()

    def _drain(self, proc: subprocess.Popen[str], lines: deque[str]) -> None:
        """Read *proc*'s output until it ends and publish the URL it announces.

        The pipe is read for as long as anything holds its write end: a Go
        client blocked on a full pipe would stop serving, and one whose pipe
        lost its reader dies of ``SIGPIPE`` at its next line.  Every line
        goes to :meth:`_note`.  Until the announcement the latest lines are
        also kept in *lines*, under the lock, for :meth:`start` to report
        when the client fails.
        """
        assert proc.stdout is not None
        announced = False
        with proc.stdout:
            while True:
                line = _read_client_line(proc.stdout)
                if not line:
                    break
                self._note(proc, line.rstrip())
                if announced:
                    continue
                with self._lock:
                    lines.append(line)
                    match = self.ready.search("".join(lines))
                    if match is not None and self._proc is proc:
                        self.url = match.group(1)
                announced = match is not None

    def _note(self, proc: subprocess.Popen[str], line: str) -> None:
        """Log *line* of *proc*'s output, at debug level.

        The KISS relay's client reports each scanner that probes its
        public name.
        """
        logger.debug("%s client: %s", self.provider, line)


def _read_client_line(stream: IO[str]) -> str:
    """Read one physical line with bounded memory, truncating an overlong line."""
    line = stream.readline(_CLIENT_OUTPUT_LINE_MAX + 1)
    if len(line) <= _CLIENT_OUTPUT_LINE_MAX:
        return line
    if not line.endswith("\n"):
        while True:
            remainder = stream.readline(_CLIENT_OUTPUT_LINE_MAX + 1)
            if not remainder or remainder.endswith("\n"):
                break
    marker = "...[truncated]"
    return line[: _CLIENT_OUTPUT_LINE_MAX - len(marker)] + marker + "\n"


def _spawn(
    provider: str, command: list[str], tie: bool = True, env: dict[str, str] | None = None
) -> subprocess.Popen[str]:
    """Start *command* in its own process group, its life tied to this daemon's.

    Standard output and error are merged into one pipe.  The tie
    (:data:`kiss.server.services.TIED`) is left out where that module leaves
    it out: on Windows and for a daemon that is PID 1.

    Args:
        provider: Labels the process (the tie's ``$0``).
        command: The command line.
        tie: False for a command that ends by itself and whose output must
            end with it: the tie leaves a subshell that holds the pipe open.
        env: Environment for this client only, or inherit the daemon's.
    """
    tied = tie and sys.platform != "win32" and os.getpid() != 1
    proc: subprocess.Popen[str] = popen_process_group(
        ["sh", "-c", TIED, provider, *command] if tied else command,
        env=env,
        stdin=subprocess.PIPE if tied else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",  # one undecodable byte must not end the drain thread
    )
    return proc


class TailscaleFunnelTunnel(ProcessTunnel):
    """Tailscale Funnel: ``https://<machine>.<tailnet>.ts.net``, served by ``tailscaled``.

    ``tailscale funnel <port>`` runs in the foreground: ``tailscaled`` drops
    the funnel when the command ends, so nothing is left configured (``--bg``
    would keep it across reboots).  On a tailnet whose policy does not allow
    Funnel the command prints the admin-console link that enables it and then
    exits or waits; either way :meth:`start` returns ``None`` with that
    output in the log.
    """

    provider = TAILSCALE
    ready = re.compile(r"Available on the internet:\s+(https://[\w.-]+\.ts\.net)")

    def command(self, local_port: int) -> list[str] | None:
        """Return ``tailscale funnel <local_port>``, or ``None`` when ``tailscale`` is missing."""
        tailscale = shutil.which("tailscale")
        if tailscale is None:
            logger.warning("tailscale tunnel not started: tailscale is not on PATH")
            return None
        return [tailscale, "funnel", str(local_port)]


class KissRelayTunnel(ProcessTunnel):
    """The KISS relay: ``https://<name>.<relay domain>``, TLS ending in the local client.

    The first start logs in with the relay: the client prints a page and a
    code, and its user has :data:`LOGIN_SECONDS` seconds to approve the login
    there with a Google or Okta account (:meth:`_note`).  Then a certificate
    is issued for the name (an ACME DNS-01 challenge, whose DNS propagation
    wait alone may take three minutes), hence the long
    :attr:`ready_timeout`.  Later starts reuse the credentials and
    certificate in ``$KISS_HOME/relay`` and are ready in a second or two.
    """

    provider = KISS_RELAY
    ready = re.compile(r"^kiss-relay: ready (https://\S+)", re.MULTILINE)
    ready_timeout = 240.0

    def __init__(
        self,
        relay_url: str = DEFAULT_RELAY_URL,
        name: str = "",
        mode: str = "",
        login_provider: str = LOGIN_PROVIDERS[0],
    ) -> None:
        """Create the tunnel.

        Args:
            relay_url: The relay's ``https://`` origin.
            name: The name to ask the relay for; empty lets it make one
                from the account's e-mail address.  Either way the client
                remembers it in ``$KISS_HOME/relay/credentials.json``.
            mode: The client's transport, ``yamux`` or ``frp``; empty is
                the client's default (``yamux``).
            login_provider: Who the first start logs its user in with, one
                of :data:`LOGIN_PROVIDERS`.
        """
        super().__init__()
        self.relay_url = relay_url.rstrip("/")
        self.name = name
        self.mode = mode
        self.login_provider = login_provider

    def command(self, local_port: int) -> list[str] | None:
        """Return the ``kiss-relay client`` command line, or ``None`` without a client binary.

        The binary is the one of :func:`client_binary`.
        """
        binary = client_binary(self.relay_url)
        if binary is None:
            return None
        command = [binary, "client", "-relay", self.relay_url]
        command += ["-local", f"http://127.0.0.1:{local_port}"]
        command += ["-state-dir", str(machine_home() / "relay")]
        command += ["-login-provider", self.login_provider]
        if self.name:
            command += ["-name", self.name]
        if self.mode:
            command += ["-mode", self.mode]
        return command

    def _note(self, proc: subprocess.Popen[str], line: str) -> None:
        """Log *line*; hand a login prompt to the user and let :meth:`start` wait for the login.

        A client without saved credentials prints ``kiss-relay: login
        required: open <page> and enter code <code>`` and then waits for
        its user to approve the login on that page, for as long as the
        relay keeps the login open (:data:`LOGIN_SECONDS`).  The prompt is
        logged as a warning, :attr:`notify` is told where to find it
        (:func:`login_notice`), and the start in flight waits that much
        longer: stopped at :attr:`ready_timeout`, the client would be
        started again and ask for a new login.  The prompt of a client
        that was stopped meanwhile is only logged.
        """
        if line.startswith("kiss-relay: login required: "):
            logger.warning("%s client: %s", self.provider, line)
            with self._lock:
                waiting = self._proc is proc
                if waiting:
                    self._wait = self.ready_timeout + LOGIN_SECONDS
            if waiting and self.notify is not None:
                self.notify(login_notice())
        elif line.startswith("kiss-relay: logged in as "):
            logger.info("%s client: %s", self.provider, line)
        else:
            super()._note(proc, line)


def login_notice() -> str:
    """Return what the message board is told when the relay's client asks for a login.

    Never the client's prompt.  The board is a notification channel, not an
    authenticated one: a reader who received the page and the code could
    approve the login with their own Google or Okta account first and claim
    the tenant.  The prompt stays in the daemon's log, and the notice says
    where that is: ``kiss-web-stderr.log`` in the KISS home, the file the
    installed daemon's standard error is appended to (``install.sh``,
    ``windows_install.py``).
    """
    log = machine_home() / "kiss-web-stderr.log"
    home = os.path.expanduser("~")
    if log.is_relative_to(home):  # the account name stays off the board
        log = "~" / log.relative_to(home)
    return (
        "KISS relay login required. On this machine, open the local kiss-web "
        f"log ({log}, or the terminal that runs kiss-web) and follow the "
        "'kiss-relay: login required' instructions there. The one-time code "
        "and approval link are not posted here."
    )


def client_binary(relay_url: str) -> str | None:
    """Return the ``kiss-relay`` program to run, or ``None`` (logged) when there is none.

    ``kiss-relay`` on ``PATH``, else ``$KISS_HOME/bin/kiss-relay[.exe]``,
    downloaded from the relay (:func:`download_client`) when it is not there
    yet.  An installed client is never replaced, not by a download that began
    before it was there either: delete the file to fetch the relay's current one.

    Args:
        relay_url: The relay's origin, without a trailing slash.
    """
    binary = shutil.which("kiss-relay")
    if binary is not None:
        return binary
    exe = "kiss-relay.exe" if sys.platform == "win32" else "kiss-relay"
    path = machine_home() / "bin" / exe
    if not path.is_file() and not download_client(relay_url, path):
        return None
    return str(path)


def download_client(relay_url: str, path: Path) -> bool:
    """Install the relay's ``kiss-relay`` client for this platform at *path*.

    Downloads ``<relay_url>/dl/kiss-relay-<os>-<arch>[.exe]`` and keeps it
    only when its SHA-256 is the one ``<relay_url>/dl/SHA256SUMS`` lists for
    that file (lines ``<hex>  <file name>``).  The file appears at *path*
    complete and executable, or not at all.  Plain ``http://`` is accepted
    for a relay on this machine only: anyone on the way could replace a
    program fetched in the clear, checksums and all.

    Args:
        relay_url: The relay's origin, without a trailing slash.
        path: Where to install the client.

    Returns:
        True when *path* holds the verified client; False (logged) otherwise.
    """
    goos = {"linux": "linux", "darwin": "darwin", "win32": "windows"}.get(sys.platform)
    goarch = {"x86_64": "amd64", "amd64": "amd64", "arm64": "arm64", "aarch64": "arm64"}.get(
        platform.machine().lower()
    )
    if goos is None or goarch is None:
        logger.warning(
            "kiss-relay tunnel: the relay has no client for %s/%s; put kiss-relay on PATH",
            sys.platform,
            platform.machine(),
        )
        return False
    if not _client_download_url_is_safe(relay_url):
        logger.warning("kiss-relay tunnel: no client download from %s: not https", relay_url)
        return False
    name = f"kiss-relay-{goos}-{goarch}" + (".exe" if goos == "windows" else "")
    # Of this call alone: a tunnel start and a sign-in may install the client at once.
    partial = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        sums = _fetch(f"{relay_url}/dl/SHA256SUMS").decode("utf-8", "replace")
        listed = _listed_sha256(sums, name)
        data = _fetch(f"{relay_url}/dl/{name}")
        actual = hashlib.sha256(data).hexdigest()
        if actual != listed:
            logger.warning(
                "kiss-relay tunnel: refusing %s/dl/%s: its SHA-256 is %s, SHA256SUMS lists %s",
                relay_url,
                name,
                actual,
                listed,
            )
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(data)
        partial.chmod(0o755)
        lock = path.with_name(f"{path.name}.lock")  # of every process that installs here
        with exclusive_file_lock(lock, timeout=DOWNLOAD_TIMEOUT_SECONDS):
            if path.is_file():  # installed meanwhile by another call: that client stays
                return True
            os.replace(partial, path)
    except (OSError, RuntimeError, http.client.HTTPException) as exc:
        logger.warning("kiss-relay tunnel: cannot download %s/dl/%s: %s", relay_url, name, exc)
        return False
    finally:
        with contextlib.suppress(OSError):  # none was written, or its folder is none
            partial.unlink()
    logger.info("kiss-relay tunnel: installed %s (SHA-256 %s) from %s", path, actual, relay_url)
    return True


def _client_download_url_is_safe(url: str) -> bool:
    """Whether *url* uses HTTPS, or cleartext HTTP only to a loopback relay."""
    try:
        parsed = urlsplit(url)
        # Accessing port rejects malformed authorities before a redirect can
        # hand them to a different URL parser.
        _ = parsed.port
    except ValueError:
        return False
    return parsed.scheme == "https" or (
        parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "::1", "localhost")
    )


class _ClientDownloadRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Apply the download's transport policy again at every redirect."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Refuse a redirect that downgrades or leaves the approved schemes.

        The body of the redirect itself is dropped unread: ``urllib`` reads all of it
        before it follows the redirect, however much there is and however slowly it comes.
        """
        if not _client_download_url_is_safe(newurl):
            raise urllib.error.URLError(
                f"client download redirect to {newurl!r} refused: not https "
                "(or loopback HTTP)"
            )
        fp.close()
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch(url: str) -> bytes:
    """Return the body of *url*, validating every redirect target.

    An ``https`` server is spoken to under the TLS policy of first-party
    connections (:func:`kiss.core.tls_certs.apply_tls_policy`): TLS 1.3
    or not at all.  The connections of the download are shut down when its
    time is up, whatever it waits for then: the start of an answer, more of
    its body, or what follows the body.

    Raises:
        OSError: The body is longer than :data:`_CLIENT_DOWNLOAD_MAX_BYTES`.
        TimeoutError: The download took longer than :data:`DOWNLOAD_SECONDS`.
        http.client.IncompleteRead: The connection ended before the body did.
        RuntimeError: The process cannot start the thread of the download's deadline.
    """
    deadline = http_deadline.Deadline(DOWNLOAD_SECONDS)
    body = bytearray()
    missing: int | None = None
    try:
        opener = http_deadline.opener(deadline, _ClientDownloadRedirectHandler())
        with opener.open(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            # Piece by piece: the timeout bounds each wait, the deadline their sum.
            while len(body) <= _CLIENT_DOWNLOAD_MAX_BYTES:
                piece = response.read1(64 * 1024)
                if not piece:
                    break
                body += piece
            # A body that was cut short ends like a whole one instead of raising;
            # ``length`` is what its Content-Length still owes.
            missing = response.length
    except (OSError, http.client.HTTPException):
        if not deadline.expired:
            raise
    finally:
        deadline.close()
    if deadline.expired:  # what was read until then, or what the cut raised, is no download
        raise TimeoutError(f"the download took longer than {DOWNLOAD_SECONDS:g}s")
    if len(body) > _CLIENT_DOWNLOAD_MAX_BYTES:
        limit = _CLIENT_DOWNLOAD_MAX_BYTES // (1024 * 1024)
        raise OSError(f"client download is too large ({limit} MiB limit)")
    if missing:
        raise http.client.IncompleteRead(bytes(body), missing)
    return bytes(body)


def _listed_sha256(sums: str, name: str) -> str | None:
    """Return the digest the ``SHA256SUMS`` text *sums* lists for file *name*, if any."""
    for line in sums.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1].lstrip("*") == name:
            return fields[0]
    return None


def named_tunnel() -> tuple[str, str]:
    """Return the Cloudflare named tunnel the settings hold: its token and its public URL.

    Each from its environment variable first (``CLOUDFLARE_TUNNEL_TOKEN``,
    ``CLOUDFLARE_TUNNEL_URL``), else from ``$KISS_HOME/config.json``
    (``tunnel_token``, ``tunnel_url``); empty when neither has it.  The
    daemon runs that tunnel in the mode ``cloudflare-named`` only.
    """
    cfg = load_config()
    token = os.environ.get("CLOUDFLARE_TUNNEL_TOKEN") or cfg.get("tunnel_token") or ""
    url = os.environ.get("CLOUDFLARE_TUNNEL_URL") or cfg.get("tunnel_url") or ""
    return str(token), str(url)


def resolve_provider() -> str:
    """Return the tunneling mode in force.

    ``KISS_TUNNEL_PROVIDER`` first, else the ``tunnel_provider`` key of
    ``$KISS_HOME/config.json``.  With neither, a configured named-tunnel
    token (:func:`named_tunnel`) means ``cloudflare-named``, so that a named
    tunnel set up before there were modes keeps running, and no token means
    ``cloudflare``, the free tunnel.  ``cloudflare-named`` without a token
    is the free tunnel too.  An unknown value is logged and replaced by
    ``cloudflare``.
    """
    configured = os.environ.get("KISS_TUNNEL_PROVIDER") or load_config().get("tunnel_provider")
    token = named_tunnel()[0]
    provider = str(configured or (CLOUDFLARE_NAMED if token else CLOUDFLARE)).strip().lower()
    known = (CLOUDFLARE, CLOUDFLARE_NAMED, TAILSCALE, KISS_RELAY)
    if provider not in known:
        logger.warning(
            "Unknown tunnel provider %r (expected one of %s); using %s",
            provider,
            ", ".join(known),
            CLOUDFLARE,
        )
        return CLOUDFLARE
    if provider == CLOUDFLARE_NAMED and not token:
        return CLOUDFLARE
    return provider


def _login_provider(cfg: dict[str, Any]) -> str:
    """Return who the KISS relay logs this installation's user in with, per the settings *cfg*.

    ``KISS_RELAY_LOGIN_PROVIDER`` first, else the ``kiss_relay_login_provider``
    key of *cfg* (``$KISS_HOME/config.json``; a sign-in stores it there), else
    ``google``.  A value that is none of :data:`LOGIN_PROVIDERS` is logged
    and replaced by ``google``.
    """
    configured = os.environ.get("KISS_RELAY_LOGIN_PROVIDER") or cfg.get("kiss_relay_login_provider")
    provider = str(configured or LOGIN_PROVIDERS[0]).strip().lower()
    if provider not in LOGIN_PROVIDERS:
        logger.warning(
            "Unknown KISS relay login provider %r (expected %s); using %s",
            provider,
            " or ".join(LOGIN_PROVIDERS),
            LOGIN_PROVIDERS[0],
        )
        return LOGIN_PROVIDERS[0]
    return provider


def create(provider: str) -> ProcessTunnel | None:
    """Return the tunnel of *provider*; ``None`` for the two that the web server runs itself.

    Those are ``cloudflare`` and ``cloudflare-named``, both ``cloudflared``.
    The KISS relay's options are resolved here, each from its environment
    variable first, else from ``$KISS_HOME/config.json``: ``KISS_RELAY_URL``
    / ``kiss_relay_url`` (default :data:`DEFAULT_RELAY_URL`),
    ``KISS_RELAY_NAME`` / ``kiss_relay_name`` (default: a name the relay
    makes from the account's e-mail address), ``KISS_RELAY_MODE`` /
    ``kiss_relay_mode`` (``yamux`` by default, or ``frp``) and the login
    provider (:func:`_login_provider`).

    Raises:
        ValueError: *provider* is not one :func:`resolve_provider` returns.
    """
    if provider in (CLOUDFLARE, CLOUDFLARE_NAMED):
        return None
    if provider == TAILSCALE:
        return TailscaleFunnelTunnel()
    if provider == KISS_RELAY:
        cfg = load_config()
        mode = os.environ.get("KISS_RELAY_MODE") or cfg.get("kiss_relay_mode") or ""
        return KissRelayTunnel(*_relay_address(cfg), str(mode), _login_provider(cfg))
    raise ValueError(f"unknown tunnel provider: {provider!r}")


def _relay_address(cfg: dict[str, Any]) -> tuple[str, str]:
    """Return the KISS relay's URL and the name asked of it, as :func:`create` resolves them.

    Args:
        cfg: The settings (:func:`load_config <kiss.core.user_config.load_config>`), read
            once by a caller that tells more of them.
    """
    url = str(os.environ.get("KISS_RELAY_URL") or cfg.get("kiss_relay_url") or DEFAULT_RELAY_URL)
    name = str(os.environ.get("KISS_RELAY_NAME") or cfg.get("kiss_relay_name") or "")
    return url.rstrip("/"), name


def modes() -> list[dict[str, Any]]:
    """Return the tunneling modes the Settings sheet offers, in the order it lists them.

    Each has the ``id`` that ``tunnel_provider`` stores and a ``label``.
    ``token`` marks the mode that needs the token of the user's own tunnel
    (:func:`named_tunnel`) and ``server`` the one that goes through a tunnel
    server (the KISS relay); ``unavailable`` says why a mode cannot be
    picked on this machine.
    """
    tailscale: dict[str, Any] = {"id": TAILSCALE, "label": "Tailscale Funnel"}
    if shutil.which("tailscale") is None:
        tailscale["unavailable"] = "tailscale is not installed"
    return [
        {"id": CLOUDFLARE, "label": "Free Cloudflare tunnel"},
        {"id": CLOUDFLARE_NAMED, "label": "Cloudflare tunnel", "token": True},
        tailscale,
        {"id": KISS_RELAY, "label": "KISS tunnel server", "server": True},
    ]


def _fixed_mode() -> str:
    """Return why the Settings sheet cannot change the tunneling mode; empty when it can."""
    if os.environ.get("KISS_TUNNEL_PROVIDER"):
        return "The KISS_TUNNEL_PROVIDER environment variable sets the tunneling mode."
    return ""


def saved_login_path() -> Path:
    """Return where the relay's client saves its login: ``$KISS_HOME/relay/credentials.json``."""
    return machine_path("relay", "credentials.json")


def _stored_login() -> dict[str, Any]:
    """Return the JSON object of the file at :func:`saved_login_path`; empty without one.

    A file that cannot be read tells nothing either: one that is cut
    short, and one nested deeper than JSON is decoded (``RecursionError``).
    """
    try:
        stored = json.loads(saved_login_path().read_text("utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    return stored if isinstance(stored, dict) else {}


_UNPROVEN = (
    "The tunnel server {relay} did not sign the sign-in saved on this machine with the key "
    "that was saved for it in {pins}.  Sign in again.  If that fails too, the kiss-relay "
    "client on this machine is older than signed sign-ins: update the one on PATH, or delete "
    "the one in {bin} (the current one is then downloaded), and sign in again.  If the tunnel "
    "server's key was replaced, delete its entry in {pins} first."
)


def _unproven(stored: dict[str, Any]) -> str:
    """Return why the login *stored* by the relay's client is not believed; empty when it is.

    A relay whose signing key is pinned (:func:`relay_key.pinned
    <kiss.server.relay_key.pinned>`) must have signed the login, unless
    it is the unsigned one that was in force when the key was pinned
    (:func:`relay_key.vouched <kiss.server.relay_key.vouched>`).  A login
    of a relay without a pinned key is believed as it is, and so is no
    login at all.
    """
    relay = str(stored.get("relay") or "").rstrip("/")
    pin = relay_key.pinned(relay) if stored.get("token") else None
    if pin is None or relay_key.vouched(pin, stored):
        return ""
    return _UNPROVEN.format(relay=relay, pins=relay_key.pins_path(), bin=machine_home() / "bin")


def _saved_login() -> dict[str, str]:
    """Return what the relay's client saved of its last login; every value empty without one.

    The ``relay``, the ``name`` it granted, the name ``requested``, the
    ``email``, the ``provider`` that vouched for it and the ``token`` of
    the file at :func:`saved_login_path`.  A login that its relay's
    pinned key does not vouch for (:func:`_unproven`) is no login.
    """
    stored = _stored_login()
    return _believed(stored, _unproven(stored))


def _login_settings(cfg: dict[str, Any]) -> tuple[tuple[str, str], object]:
    """Return what the settings *cfg* say of a login: its relay and name, and its provider."""
    return _relay_address(cfg), cfg.get("kiss_relay_login_provider")


def _settings_and_login(tries: int = 3) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the settings and the stored login (:func:`_stored_login`) of one sign-in.

    A sign-in writes the two files one after the other.  The login is read
    between two reads of the settings, and all three again when those differ
    in what they say of a login (:func:`_login_settings`): another sign-in
    came meanwhile.  Settings that differ in each of the *tries* vouch for
    no provider: they are returned without theirs.
    """
    before, stored, cfg = load_config(), _stored_login(), load_config()
    if _login_settings(before) == _login_settings(cfg):
        return cfg, stored
    if tries > 1:
        return _settings_and_login(tries - 1)
    return {**cfg, "kiss_relay_login_provider": ""}, stored


def _believed(stored: dict[str, Any], unproven: str) -> dict[str, str]:
    """Return what :func:`_saved_login` tells of the login *stored*: nothing when *unproven*."""
    keys = ("relay", "name", "requested", "email", "provider", "token")
    return {key: "" if unproven else str(stored.get(key) or "") for key in keys}


def _unproven_at_login() -> str:
    """Return why the login the relay's client just saved is not believed; empty when it is.

    A login that carries its relay's signature is the first use of that
    relay's key: the key is asked for and pinned now (:func:`relay_key.learn
    <kiss.server.relay_key.learn>`), and the signature must be of it.  A
    relay that cannot be asked this moment is asked at a later use of its
    key; until then its login is believed as before.  A login without a
    signature is of a relay or a client from before signed answers:
    nothing is asked now.
    """
    stored = _stored_login()
    relay = str(stored.get("relay") or "").rstrip("/")
    if relay and stored.get("sig"):
        try:
            relay_key.learn(relay)
        except OSError as exc:  # its text names the relay and the failure, no secret
            logger.warning("%s; it is asked again at a later use of its key", exc)
    return _unproven(stored)


def account() -> str:
    """Return the account signed in to the KISS relay this installation is set up for.

    Its e-mail address (the granted name for a login that has none); empty
    when nobody is signed in: there is no saved login, it holds no token, its
    relay's pinned key does not vouch for it (:func:`_unproven`), or it is
    for another relay or another name than the settings ask for, as the
    relay's client decides whether to log in again.  The daemon runs a
    tunnel only while this is not empty, but for the free tunnel that its
    owner turned on with the remote password alone (:func:`password_only`).
    """
    return _account(_saved_login(), *_relay_address(load_config()))


PASSWORD_ONLY = "tunnel_password_only"
"""The setting that says the free tunnel may run for nobody: on the remote password alone.

True once the machine's owner chose so in the Settings sheet
(:func:`set_mode`), and nothing but ``true`` counts: a value that somebody
typed into ``config.json`` as text is no choice.  A sign-in, a sign-out
(:func:`logout`, which is also the sheet's "Stop") and the choice of
another mode take it back.
"""

_ONLY_FREE = "Only the free Cloudflare tunnel runs without a sign-in."
"""Why another mode than the free tunnel is not stored as the choice of :data:`PASSWORD_ONLY`."""

_NOT_SAVED = (
    "The free Cloudflare tunnel was not turned on: the remote password could not "
    "be saved, or was changed meanwhile. Check the password and try again."
)
"""Why the choice of :data:`PASSWORD_ONLY` is not stored for another remote password than the
one in the settings (:func:`set_mode`)."""


def password_only() -> bool:
    """Whether the free Cloudflare tunnel may publish this machine without a sign-in.

    Its owner chose so (:data:`PASSWORD_ONLY`) and the mode in force is the
    free tunnel (:func:`resolve_provider`): whoever has the tunnel's
    address and the remote password gets in, as on the LAN.  Every other
    mode needs somebody signed in (:func:`account`).
    """
    return load_config().get(PASSWORD_ONLY) is True and resolve_provider() == CLOUDFLARE


def may_publish(free: bool = True) -> bool:
    """Whether the daemon may run a tunnel: somebody is signed in, or the free one needs nobody.

    The remote password, which every tunnel needs as well, is the daemon's
    to ask for.

    Args:
        free: Whether the tunnel in question is the free Cloudflare one, as
            it is when it is the one the settings name
            (:func:`password_only`).  A daemon asks of the tunnel it
            would run, which is the one the settings named when it last
            read them: false for another, and only a sign-in lets that
            one run, whatever the settings say by now.
    """
    return bool(account()) or (free and password_only())


def _account(saved: dict[str, str], url: str, name: str) -> str:
    """Return the account of the login *saved*; empty unless it is for the relay *url* and *name*.

    The rule of :func:`account`, for a caller that tells more of that one login.
    """
    if (
        not saved["token"]
        or saved["relay"].rstrip("/") != url
        or name not in ("", saved["name"], saved["requested"])
    ):
        return ""
    return saved["email"] or saved["name"]


def account_provider() -> str:
    """Return who vouched for the account signed in (:func:`account`); empty when nobody is.

    The saved login names its provider; one saved by an older client does
    not, and then it is the provider the sign-in stored in the settings
    (``kiss_relay_login_provider``).  ``KISS_RELAY_LOGIN_PROVIDER`` names
    the provider of the next login, so it decides only when neither is known.
    """
    cfg, stored = _settings_and_login()
    saved = _believed(stored, _unproven(stored))
    return _provider(saved, cfg) if _account(saved, *_relay_address(cfg)) else ""


def _provider(saved: dict[str, str], cfg: dict[str, Any]) -> str:
    """Return who vouched for the login *saved*, the rule of :func:`account_provider`.

    Args:
        saved: The login, as :func:`_saved_login` tells it.
        cfg: The settings the caller told the login's account by.
    """
    named = saved["provider"] or str(cfg.get("kiss_relay_login_provider") or "")
    provider = named.strip().lower()
    return provider if provider in LOGIN_PROVIDERS else _login_provider(cfg)


def relay_token() -> tuple[str, str]:
    """Return the relay signed in to and the token its API accepts from this machine.

    Both empty when nobody is signed in (:func:`account`), or to a relay
    that a token must not be sent to: one whose address is not ``https://``
    (plain ``http://`` is accepted for a relay on this machine only).  The
    token is the tenant's secret: it goes to that relay and nowhere else,
    and is never logged.
    """
    saved = _saved_login()
    relay = saved["relay"].rstrip("/")
    if not (
        _account(saved, *_relay_address(load_config())) and _client_download_url_is_safe(relay)
    ):
        return "", ""
    return relay, saved["token"]


def settings_status() -> dict[str, Any]:
    """Return what the Settings sheet shows of the tunnel: the fields of its ``tunnelStatus``.

    The ``modes`` on offer (:func:`modes`), the ``mode`` in force
    (:func:`resolve_provider`) and why the sheet cannot change it
    (``locked``, empty when it can); the KISS relay's ``server`` address and
    ``name`` as :func:`create` resolves them, the ``providers`` it logs in
    with, the ``account`` signed in there under that name (:func:`account`;
    empty: nobody) and the ``provider`` that signed it in (empty for
    nobody); whether a named-tunnel token is configured (``tokenSet``; the
    token itself is never told) and that tunnel's address (``tunnelUrl``);
    and the state of the login the sheet started: ``login`` (``pending``
    while it waits for its user) and ``loginError``, which also says why a
    saved login is not believed (:func:`_unproven`).  ``passwordOnly`` says
    that nobody is signed in and the free tunnel runs on the remote
    password alone (:func:`password_only`); a daemon older than that
    choice sends no such field, which is how a sheet knows not to offer it.
    """
    # Read as one: a sign-out or a sign-in meanwhile must not mix two logins.
    cfg, stored = _settings_and_login()
    url, name = _relay_address(cfg)
    unproven = _unproven(stored)
    saved = _believed(stored, unproven)
    signed_in = _account(saved, url, name)
    token, tunnel_url = named_tunnel()
    login = _login
    mode = resolve_provider()
    return {
        "modes": modes(),
        "mode": mode,
        "passwordOnly": not signed_in and cfg.get(PASSWORD_ONLY) is True and mode == CLOUDFLARE,
        "locked": _fixed_mode(),
        "server": url,
        "name": saved["name"] if signed_in else name,
        "providers": list(LOGIN_PROVIDERS),
        "account": signed_in,
        "provider": _provider(saved, cfg) if signed_in else "",
        "tokenSet": bool(token),
        "tunnelUrl": tunnel_url,
        "login": "pending" if login is not None and login.pending else "",
        "loginError": (login.error if login is not None else "") or unproven,
    }


def set_mode(
    mode: str, token: str = "", url: str = "", password_only: bool = False,
    remote_password: str | None = None,
) -> str:
    """Store *mode* as the tunneling mode, for the Settings sheet.

    Args:
        mode: The ``id`` of one of :func:`modes`.
        token: For ``cloudflare-named``, the token of the tunnel to run;
            empty keeps the configured one.
        url: For ``cloudflare-named``, the tunnel's public address, an
            ``https://`` origin or its host name alone; empty keeps the
            configured one.
        password_only: The owner's choice to run *mode*, which must be the
            free Cloudflare tunnel, without a sign-in: on the remote
            password alone (:data:`PASSWORD_ONLY`).  It is stored with the
            mode, also for nobody, and where the environment names that
            very mode.
        remote_password: With *password_only*, the remote password the
            choice is made for: the one in the box of the Settings sheet,
            which the sheet saves just before it asks when it was typed
            there.  The choice is stored only when that is the remote
            password in the settings.  A save that failed (the settings
            could not be written, a registered machine did not take it)
            left another one there, or none, as did a change made
            elsewhere since the sheet read the settings, and the tunnel
            is not to be reached with a password other than the one its
            owner turned it on with.  ``None`` names no password: the
            choice is for the one in the settings.

    Returns:
        Why nothing was stored, empty when *mode* was: the environment fixes
        the mode, *mode* is unknown, *password_only* is asked of another
        mode than the free tunnel or for another remote password than the
        one in the settings, nobody is signed in (:func:`account`)
        and *mode* is not the free tunnel that needs nobody (chosen so
        now or before), *mode* is unavailable on this machine, or it is
        ``cloudflare-named`` with no token given or configured, an address
        that is no ``https://`` origin, or a token or address that its
        environment variable overrides.

    Raises:
        OSError: The settings could not be written.
    """
    refusal = _fixed_mode()
    if refusal and not (password_only and mode == CLOUDFLARE == resolve_provider()):
        return refusal
    offered = {entry["id"]: entry for entry in modes()}
    if mode not in offered:
        return f"Unknown tunneling mode: {mode}"
    if password_only and mode != CLOUDFLARE:
        return _ONLY_FREE
    if password_only and remote_password is not None:
        stored = str(load_config().get("remote_password") or "")
        if not pqc.tokens_equal(remote_password, stored):
            return _NOT_SAVED
    chosen = load_config().get(PASSWORD_ONLY) is True
    if not account() and not (mode == CLOUDFLARE and (password_only or chosen)):
        return "Sign in first."
    if offered[mode].get("unavailable"):
        return f"{offered[mode]['label']}: {offered[mode]['unavailable']}"
    settings: dict[str, Any] = {"tunnel_provider": mode}
    if password_only:
        settings[PASSWORD_ONLY] = True
    elif chosen and mode != CLOUDFLARE:
        # The choice was of the free tunnel: it does not wait for that mode to come back.
        settings[PASSWORD_ONLY] = False
    if mode == CLOUDFLARE_NAMED:
        token, origin = token.strip(), _https_origin(url)
        if origin is None:
            return "The tunnel's address must be an https:// address without a path."
        fixed_token = os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
        if token and fixed_token and not pqc.tokens_equal(token, fixed_token):
            return "The CLOUDFLARE_TUNNEL_TOKEN environment variable sets the tunnel's token."
        fixed_url = os.environ.get("CLOUDFLARE_TUNNEL_URL", "").rstrip("/")
        if origin and fixed_url and origin != fixed_url:
            return f"The CLOUDFLARE_TUNNEL_URL environment variable sets the address: {fixed_url}"
        if not (token or named_tunnel()[0]):
            return "Enter the tunnel's token first."
        if token:
            settings["tunnel_token"] = token
        if origin:
            settings["tunnel_url"] = origin
    save_config(settings)
    return ""


def _https_origin(url: str) -> str | None:
    """Return *url* as an ``https://`` origin; empty for an empty one, ``None`` when it is none.

    A host name alone is the origin at that name.
    """
    url = url.strip()
    if not url:
        return ""
    try:
        parsed = urlsplit(url if "://" in url else f"https://{url}")
        _ = parsed.port  # raises for a port that is none
    except ValueError:
        return None
    if parsed.scheme != "https" or not parsed.hostname or "@" in parsed.netloc:
        return None
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        return None
    return f"https://{parsed.netloc}"


def browser_login_url(relay: str, address: object) -> str:
    """Return a one-use browser link for this HTTPS relay, or an empty string.

        Unlike a device prompt, this link opens automatically. Only the relay's
        own launch route can supply it: the same origin as the relay's address
        (however that is cased, and with or without the default port) and
        nothing but a ticket. The relay redirects to the selected provider.

    Args:
        relay: The configured HTTPS origin, without a trailing slash.
        address: The link the relay returned for this sign-in.
    """
    if not isinstance(address, str):
        return ""
    try:
        relay_origin, link_origin = _origin(relay), _origin(address)
    except ValueError:  # a host or port that is no address at all
        return ""
    if not relay_origin or relay_origin != link_origin or not _BROWSER_LINK.fullmatch(address):
        return ""
    return address


def _origin(url: str) -> str:
    """Return the canonical HTTPS origin of *url*; empty when it is none.

    A browser makes no difference between a host name in capitals and in
    lower case, or between an implicit and a written ``:443``.
    """
    parsed = urlsplit(url)
    port = parsed.port
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or port == 0
    ):
        return ""
    host = parsed.hostname if ":" not in parsed.hostname else f"[{parsed.hostname}]"
    return f"https://{host}" + (f":{port}" if port is not None and port != 443 else "")


_BROWSER_PROMPT = "kiss-relay: browser login: open "
_BROWSER_LINK = re.compile(r"https://[^\s@/?#\\]+/v1/login/browser\?ticket=[A-Za-z0-9_-]+")
_LOGIN_PROMPT = re.compile(
    r"kiss-relay: login required: open (\S+) and enter code (\S+)(?: \(or open (\S+)\))?"
)
"""The client's line for its user: the approval page, the one-time code and, when the
provider has one, the page with the code filled in."""

_LOGIN_CANCELLED = "The sign-in was cancelled."
"""The ``error`` of a :class:`RelayLogin` that was abandoned."""


class RelayLogin:
    """One ``kiss-relay login`` that the Settings sheet started.

    The client asks the relay for a login, prints a link to open in the
    browser (or a legacy device prompt), waits for the approval for as long
    as the relay keeps the login open (:data:`LOGIN_SECONDS`) and saves the
    credentials in ``$KISS_HOME/relay``. The instructions go to the
    sheet that asked and nowhere else, the log included: whoever reads them
    can approve the login with an account of their own and take the name
    (see :func:`login_notice`).  A login that :meth:`cancel` abandoned runs
    no client and changes no setting, whatever its client still does.  Every
    login ends: a client that tells no page in time, or that still runs when
    the relay has long closed the login, is stopped (:meth:`_watch`).

    Attributes:
        request: The provider, the relay's URL and the name the login asks for.
        prompt: The ``browserUrl`` or the older ``url``, ``code`` and
            ``completeUrl``. Empty until the client printed the instructions.
        error: Why the login failed; empty while it waits and once it succeeded.
        pending: Whether the login still waits, for its client or for its user.
        done: What the login calls once it succeeded; it tells the daemon that
            began the login from another one (:func:`cancel_login`).
    """

    def __init__(self, provider: str, relay_url: str, name: str, done: Callable[[], None]) -> None:
        """Create the login; nothing runs until :meth:`start`.

        Args:
            provider: One of :data:`LOGIN_PROVIDERS`.
            relay_url: The relay's ``https://`` origin, without a trailing slash.
            name: The name to ask the relay for; empty lets it choose one.
            done: Called, on the thread that follows the client, once the
                login succeeded and the settings hold it.
        """
        self.request = (provider, relay_url, name)
        self.prompt: dict[str, str] = {}
        self.error = ""
        self.pending = True
        self.done = done
        self._proc: subprocess.Popen[str] | None = None
        # Held to run the client, to take its page, to stop it and to end the login,
        # which so ends once: abandoned (cancel()), or with what its client came to
        # (_follow()), and takes no page after that.
        self._lock = threading.Lock()
        self._told = threading.Event()  # the prompt is known, or the login ended
        self._over = threading.Event()  # the login ended

    def start(self) -> None:
        """Run the client's ``login``; follow its output and watch its time, on two threads.

        A machine without a client downloads one first (:func:`client_binary`),
        from the relay this installation is set up for (:func:`_relay_address`)
        and never from the relay of the ``request``: the address a page sends
        says where the client logs in, not which program the daemon runs.  A
        login that was cancelled meanwhile runs none.  The client is not tied
        to the daemon (:func:`_spawn`): it ends by itself when the relay
        closes the login, and :func:`cancel_login` ends it when the daemon
        stops.  A login that cannot start ends with the reason as its ``error``,
        whatever kept it.
        """
        error = "The sign-in could not be started."  # what an exception leaves of it
        try:
            error = self._run()
        finally:
            if error:
                self.cancel(error)

    def _run(self) -> str:
        """Run the client and the two threads of :meth:`start`; return why not, empty when done."""
        source = _relay_address(load_config())[0]
        binary = client_binary(source)
        if binary is None:
            return f"No tunnel client could be downloaded from {source}."
        provider, relay_url, name = self.request
        command = [binary, "login", "-relay", relay_url, "-provider", provider]
        command += ["-state-dir", str(machine_home() / "relay")]
        if name:
            command += ["-name", name]
        try:
            with self._lock:
                if not self.pending:
                    return _LOGIN_CANCELLED
                # An environment switch, not a new flag: older installed
                # binaries ignore it and can still start a device login.
                env = {**os.environ, "KISS_RELAY_BROWSER_LOGIN": "1"}
                self._proc = _spawn(KISS_RELAY, command, tie=False, env=env)
            threading.Thread(
                target=self._follow, args=(self._proc,), name="kiss-relay-login", daemon=True
            ).start()
            threading.Thread(target=self._watch, name="kiss-relay-login-time", daemon=True).start()
        except (OSError, RuntimeError, ValueError) as exc:
            # No process (a ValueError: a NUL in what the page sent cannot be an
            # argument), or no thread to follow it or to watch its time.
            return f"Cannot run {binary}: {exc}"
        return ""

    def told(self) -> dict[str, str]:
        """Return the browser link, device prompt or ``error`` once the client told it.

        However long the client takes to download: its time to tell runs from its
        start (:meth:`_watch`), for a request that joined the login as well.  A
        login that ended with an ``error`` tells that, whatever page it had.
        """
        self._told.wait()
        with self._lock:  # a login that ended with an error has no page any more
            if self.prompt and not self.error:
                return dict(self.prompt)
            return {"error": self.error or "The tunnel client asked for no sign-in."}

    def cancel(self, error: str = _LOGIN_CANCELLED) -> None:
        """Abandon the login: its client is stopped, or never run, and it changes no setting.

        It ends at once, also while its client is still downloaded.  A login that
        ended already stays as it ended.

        Args:
            error: Why, as the login's ``error``.
        """
        with self._lock:
            if not self.pending:
                return
            proc = self._proc
            try:
                # Also a client that is gone and not reaped: what it started holds
                # its output, and so the thread that reads it (_follow()).
                if proc is not None and not pid_handed_on(proc):
                    terminate_process_group(proc, STOP_GRACE_SECONDS)
            finally:
                self._end(error)

    def _end(self, error: str) -> None:
        """Record, under the lock, that the login ended, with *error* unless it succeeded."""
        self.error, self.pending = error, False
        self._told.set()
        self._over.set()

    def _watch(self) -> None:
        """Stop a client that tells no page in time, or that outlives the relay's login.

        :data:`LOGIN_PROMPT_SECONDS` for the page and the code, then the
        :data:`LOGIN_SECONDS` its user has and the :data:`LOGIN_GRACE_SECONDS` in
        which a client ends by itself: one that still runs then never will.
        """
        if not self._told.wait(LOGIN_PROMPT_SECONDS):
            self.cancel("The tunnel server did not answer in time.")
        elif not self._over.wait(LOGIN_SECONDS + LOGIN_GRACE_SECONDS):
            self.cancel("The sign-in was not approved in time.")

    def _follow(self, proc: subprocess.Popen[str]) -> None:
        """Read the client's output to its end, then record how the login ended.

        A login that succeeded is put in the settings (:meth:`_save`)
        and calls ``done``, both before it stops being ``pending``: what
        ``done`` starts is under way by the time the login reads as over.  A
        client that failed said why in its last line.  A cancelled login does
        neither, even when its client was approved just as it was stopped.
        A login that its relay's pinned key does not vouch for ends with
        the reason (:func:`_unproven_at_login`) and changes no setting.
        """
        last = ""
        assert proc.stdout is not None
        with proc.stdout:
            while line := _read_client_line(proc.stdout):
                text = line.strip()
                if text.startswith(_BROWSER_PROMPT):
                    address = browser_login_url(self.request[1], text.removeprefix(_BROWSER_PROMPT))
                    if not address:
                        self.cancel("The tunnel server returned an invalid sign-in link.")
                        break
                    prompt = {"browserUrl": address}
                elif match := _LOGIN_PROMPT.fullmatch(text):
                    url, code, complete = match.groups()
                    prompt = {"url": url, "code": code, "completeUrl": complete or ""}
                else:
                    last = text.removeprefix("kiss-relay: ") or last
                    continue
                with self._lock:  # a page read after the login ended is nobody's
                    if self.pending:
                        self.prompt = prompt
                        self._told.set()
        # Outside the lock, which cancel() takes to stop a client that closed its output
        # and stays; unreaped, so that cancel() never signals a group that is gone.
        while not exited_unreaped(proc):
            time.sleep(POLL_SECONDS)
        with self._lock:  # cancel() ended the login before this, or finds it ended
            status = proc.wait()
            if not self.pending:
                return
            if status != 0:
                error = last or f"The tunnel client exited with status {status}."
            else:
                error = _unproven_at_login() or self._save()
            if not error:
                self.done()
            self._end(error)

    def _save(self) -> str:
        """Put the relay the client logged in to in the settings; return why not, empty when done.

        Its URL, the name it granted and the provider that logged the user
        in.  The tunneling mode stays the one in force: the sign-in is what
        the modes need, not a choice of the relay's tunnel.  The account
        publishes the machine from here on, so a free tunnel that ran on
        the remote password alone (:data:`PASSWORD_ONLY`) does so no more:
        a sign-out then leaves the machine unpublished, as it says.  A
        machine without a remote password gets a random one: nobody
        reaches it from outside without one.
        """
        provider, relay_url, _ = self.request
        try:
            ensure_password()
            settings: dict[str, Any] = {
                "kiss_relay_url": relay_url,
                "kiss_relay_name": _saved_login()["name"],
                "kiss_relay_login_provider": provider,
            }
            if load_config().get(PASSWORD_ONLY):
                settings[PASSWORD_ONLY] = False
            save_config(settings)
        except OSError as exc:  # a TimeoutError on the settings' lock too
            return f"Signed in, but the settings could not be saved: {exc}"
        return ""


_login: RelayLogin | None = None
"""The login the Settings sheet started last; :func:`settings_status` reports how it stands."""
_login_lock = threading.Lock()
"""Guards :data:`_login`, and is held while the login that leaves it is cancelled: the
one it names is the only one that may still run a client.  Never held for a download."""


def start_login(
    provider: str,
    relay_url: str,
    name: str,
    done: Callable[[], None],
    stopping: Callable[[], bool] | None = None,
) -> dict[str, str]:
    """Sign the Settings sheet's user in to the KISS relay; return where they approve it.

    Blocks until the client printed the approval page, at most
    :data:`LOGIN_PROMPT_SECONDS` after the download of a client that is not
    installed yet (:meth:`RelayLogin.start`). One login at a time: identical
    requests can share a download or device prompt, but a browser link may
    already have been used, so a new click gets a new one. A different
    request replaces the login without waiting for its download, and
    :func:`cancel_login` ends every login that was begun
    before it.  A request begins its login once it has read the settings,
    and begins none for a daemon that is ``stopping`` by then.

    Args:
        provider: One of :data:`LOGIN_PROVIDERS`.
        relay_url: The relay's ``https://`` origin, or its host name alone;
            empty for the relay this installation is set up for
            (:data:`DEFAULT_RELAY_URL` unless the settings name another).
        name: The name to ask the relay for.  Empty asks for the name this
            machine has at that relay, in the settings or in the saved
            login, else for one made from its host name
            (:func:`_machine_name`): each machine of an account gets a
            name, and so an address, of its own, and keeps it.
        done: Called once the login succeeded and the settings hold it
            (see :class:`RelayLogin`).
        stopping: Whether the daemon that asks is stopping, asked as the
            login is begun.  Such a daemon says so before its
            :func:`cancel_login`, which finds no login in a request that
            has not begun its own yet: no client is run that would
            outlive the daemon.

    Returns:
        A ``browserUrl`` to open, the older approval page's ``url``, ``code``
        and ``completeUrl``, or the ``error`` that kept the login from starting.
    """
    global _login
    in_force, configured_name = _relay_address(load_config())
    relay_url = relay_url.strip().rstrip("/") or in_force
    if "://" not in relay_url:
        relay_url = f"https://{relay_url}"
    saved = _saved_login()
    name = (
        name.strip()
        or (configured_name if relay_url == in_force else "")
        or (saved["name"] if saved["relay"].rstrip("/") == relay_url else "")
        or _machine_name()
    )
    refusal = _login_refusal(provider, relay_url, name)
    if refusal:
        return {"error": refusal}
    with _login_lock:
        if stopping is not None and stopping():
            return {"error": _LOGIN_CANCELLED}
        replaced = _login
        if (
            replaced is not None
            and replaced.pending
            and replaced.request == (provider, relay_url, name)
            and "browserUrl" not in replaced.prompt
        ):
            login = replaced
        else:
            if replaced is not None:
                replaced.cancel()
            # Known to cancel_login() before its client is fetched and run.
            login = _login = RelayLogin(provider, relay_url, name, done)
    if login is not replaced:
        login.start()
    return login.told()


def _machine_name() -> str:
    """Return a name for the relay made from this machine's host name; empty when it gives none.

    The first label of the host name in lower case, every run of other
    characters than ``a-z`` and ``0-9`` a hyphen: 3 to 32 characters that
    begin and end with a letter or a digit, which is what the relay accepts.
    """
    label = socket.gethostname().split(".")[0].lower()
    name = re.sub(r"[^a-z0-9]+", "-", label).strip("-")[:32].strip("-")
    return name if len(name) >= 3 else ""


def _login_refusal(provider: str, relay_url: str, name: str) -> str:
    """Return why the Settings sheet cannot log in with these values; empty when it can.

    A login that the environment overrides would sign nobody in: the
    installation keeps the relay and the name that its variables set.
    """
    if provider not in LOGIN_PROVIDERS:
        return f"Unknown sign-in provider: {provider}"
    fixed_url = os.environ.get("KISS_RELAY_URL", "").rstrip("/")
    if fixed_url and fixed_url != relay_url:
        return f"The KISS_RELAY_URL environment variable sets the tunnel server to {fixed_url}."
    fixed_name = os.environ.get("KISS_RELAY_NAME", "")
    if fixed_name and fixed_name != name:
        return f"The KISS_RELAY_NAME environment variable sets the name to {fixed_name}."
    return ""


def cancel_login(done: Callable[[], None] | None = None) -> None:
    """Abandon and forget the login the Settings sheet started.

    For the Cancel of the card that shows its page and code (whichever
    sheet presses it: there is one login at a time) and for a daemon that
    stops.  A login that waits for its user is stopped, and one whose client
    :func:`start_login` is still downloading runs none.  It does not wait
    for that download.  A login that :func:`start_login` begins after this
    (a daemon that stops has it begin none) ends by itself when the relay
    closes it.

    Args:
        done: For a daemon that stops, the ``done`` it gives
            :func:`start_login`: a login that another daemon of the
            process began stays, with that daemon.
    """
    global _login
    with _login_lock:
        login = _login
        if login is None or done not in (None, login.done):
            return
        _login = None
        login.cancel()


def logout() -> None:
    """Sign the Settings sheet's user out of the KISS relay.

    A login that still waits for its user is abandoned, and the relay's
    token leaves this machine: ``credentials.json`` and ``frpc.toml`` of
    ``$KISS_HOME/relay`` are deleted, as ``kiss-relay logout`` does.  The
    name stays the account's at the relay and in the settings, so the next
    sign-in asks for it again, and the relay's pinned signing key stays
    (:mod:`kiss.server.relay_key`), so the next sign-in is held to it.  From
    here on :func:`account` is empty, so the daemon stops its tunnel.

    The choice of the free tunnel on the remote password alone
    (:data:`PASSWORD_ONLY`) is taken back first, signed in or not: the
    sheet's "Stop" is this sign-out, and after either the machine is
    published to nobody.

    Raises:
        OSError: The setting could not be written, or a file not deleted.
    """
    cancel_login()
    if load_config().get(PASSWORD_ONLY):
        save_config({PASSWORD_ONLY: False})
    for name in ("credentials.json", "frpc.toml"):
        (machine_home() / "relay" / name).unlink(missing_ok=True)
