# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the tunneling modes and the sign-in they need (``kiss.server.tunnel_backends``).

The tunnel clients are real processes: shell scripts named ``kiss-relay``
and ``tailscale``, first on ``PATH``, that print what the real clients
print (the KISS tunnel server's client; ``tailscale funnel``) and then stay
up.  The relay's download area is a real HTTP server on loopback.  A test
whose daemon is to run a tunnel signs its KISS home in first (``sign_in``).

Not reachable on the machines these tests run on, so not covered: the
spawn without the tie on Windows or in a daemon that is PID 1 (``_spawn``),
the ``.exe`` file names, ``download_client`` on a platform the
relay builds no client for, and a sign-in that asks for no name (the host's
name is shorter than three characters).  Not reachable without a test double either:
a login whose client no thread can follow or watch (``RuntimeError`` under
thread pressure), and one whose client lookup or whose stop raises
(``RelayLogin.start``, ``RelayLogin.cancel``).
"""

from __future__ import annotations

import asyncio
import hashlib
import http.server
import json
import logging
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Coroutine, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import AsyncExitStack
from functools import partial
from pathlib import Path
from types import CodeType, FrameType
from typing import Any, cast
from unittest import IsolatedAsyncioTestCase

import pytest
from playwright.async_api import expect
from websockets.asyncio.client import connect
from websockets.typing import Origin

from kiss.agents.sorcar import machine_inbox
from kiss.core.processes import pid_alive, run_process_group
from kiss.core.user_config import load_config, save_config
from kiss.core.utils import atomic_write_text
from kiss.server import tunnel_backends, web_server
from kiss.server.tunnel_backends import (
    DEFAULT_RELAY_URL,
    KissRelayTunnel,
    RelayLogin,
    TailscaleFunnelTunnel,
    create,
    login_notice,
    resolve_provider,
)
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import (
    install_fake_cloudflared,
    is_root,
    posix_only,
    source_pinned_env,
    wait_for,
)
from kiss.tests.server import sign_in_card_page
from kiss.tests.server._ntfy_emulator import NtfyHandler, NtfyServerContext, unroutable_base_url
from kiss.tests.server.conftest import environ, find_free_port, run_workers, sign_in
from kiss.tests.server.pause import Pause, Pauses, any_call, noted

pytestmark = posix_only("the tunnel clients of these tests are shell scripts")

PASSWORD = "Correct-Horse-Battery-1"

NOT_SAVED = (
    "The free Cloudflare tunnel was not turned on: the remote password could not "
    "be saved, or was changed meanwhile. Check the password and try again."
)
"""What a daemon says of the free tunnel chosen for another remote password than the stored one."""

RELAY_CLIENT = """\
echo "$$" >> "$0.pids"
printf '%s\\n' "$@" > "$0.args"
if [ -e "$0.down" ]; then
    echo "kiss-relay: sign up: relay unreachable" >&2
    exit 1
fi
echo "kiss-relay: ready https://t$(wc -l < "$0.pids" | tr -d ' ').example.test" >&2
exec sleep 300
"""
"""A ``kiss-relay`` whose n-th start is ready at once as ``https://t<n>.example.test``.

It records its process ids in ``<script>.pids`` and its arguments in
``<script>.args``, and fails like a client without a relay while
``<script>.down`` exists.
"""

LOGIN_PROMPT = (
    "kiss-relay: login required: open https://idp.example.test/activate and enter code WDJBMJHT"
    " (or open https://idp.example.test/activate?user_code=WDJBMJHT)"
)
"""What a ``kiss-relay client`` without saved credentials prints before anything else."""

LOGIN_CLIENT = f"""\
echo "$$" >> "$0.pids"
echo "{LOGIN_PROMPT}" >&2
sleep 1.5
echo "kiss-relay: logged in as jane@example.test, tenant jane" >&2
echo "kiss-relay: ready https://jane.example.test" >&2
exec sleep 300
"""
"""A ``kiss-relay`` whose user approves the login 1.5 seconds after the prompt."""

FUNNEL = """\
printf '%s\\n' "$@" > "$0.args"
cat <<EOF
Available on the internet:

https://mybox.tail1234.ts.net/
|-- proxy http://127.0.0.1:$2

Press Ctrl+C to exit.
EOF
exec sleep 300
"""
"""``tailscale funnel <port>`` on a tailnet that allows Funnel."""

FUNNEL_NOT_ENABLED = """\
cat <<EOF

Funnel is not enabled on your tailnet.
To enable, visit:

         https://login.tailscale.com/f/funnel?node=nABCDEF1CNTRL

EOF
"""
"""``tailscale funnel <port>`` on a tailnet whose policy does not allow Funnel."""

CLIENT_FILES = [
    f"kiss-relay-{goos}-{goarch}" + (".exe" if goos == "windows" else "")
    for goos in ("linux", "darwin", "windows")
    for goarch in ("amd64", "arm64")
]
"""The client binaries a relay publishes under ``/dl/``."""


def _script(directory: Path, name: str, body: str) -> Path:
    """Install the shell script *body* as the executable *name* in *directory*."""
    path = directory / name
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return path


def _pids(client: Path) -> list[int]:
    """The process ids the ``RELAY_CLIENT`` at *client* recorded, one per start."""
    record = Path(f"{client}.pids")
    return [int(pid) for pid in record.read_text().split()] if record.exists() else []


def _running(pid: int) -> bool:
    """Whether *pid* runs (an orphan that exited is a zombie until its init reaps it)."""
    if not pid_alive(pid):
        return False
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=10
    ).stdout
    return not state.strip().startswith("Z")


def _args(client: Path) -> list[str]:
    """The arguments of the latest start of the script at *client*."""
    return Path(f"{client}.args").read_text().splitlines()


def _wait_until(condition: Callable[[], object], timeout: float = 10.0) -> None:
    """Return once *condition* holds; fail when it does not within *timeout* seconds."""
    assert wait_for(lambda: bool(condition()), timeout), "condition not met in time"


def _advertised(url_file: Path) -> str | None:
    """The tunnel URL in the server's URL file *url_file*."""
    tunnel: str | None = json.loads(url_file.read_text()).get("tunnel")
    return tunnel


def _without_kiss_relay(path: str) -> str:
    """*path*, for a test that needs no ``kiss-relay`` on it; the test is skipped where one is."""
    if shutil.which("kiss-relay", path=path):
        pytest.skip(f"a kiss-relay is installed on {path}")
    return path


def _in_a_tunnel_start() -> bool:
    """Whether a thread is in ``ProcessTunnel.start``, waiting there for its turn or its client."""
    start = tunnel_backends.ProcessTunnel.start.__code__
    return any(frame.f_code is start for frame in sys._current_frames().values())


def _threads_in(code: CodeType) -> int:
    """How many threads are in a call of *code*, whatever that call itself waits in."""
    count = 0
    for top in sys._current_frames().values():
        frame: FrameType | None = top
        while frame is not None and frame.f_code is not code:
            frame = frame.f_back
        count += frame is not None
    return count


@pytest.fixture(autouse=True)
def settings(kiss_home: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every test starts in an empty ``KISS_HOME`` with none of the tunnel variables set.

    The sign-in a test leaves pending is cancelled while its home is still
    in force, so no later test's sign-in joins it.
    """
    for name in (
        "KISS_TUNNEL_PROVIDER",
        "KISS_RELAY_URL",
        "KISS_RELAY_NAME",
        "KISS_RELAY_MODE",
        "KISS_RELAY_LOGIN_PROVIDER",
        "CLOUDFLARE_TUNNEL_TOKEN",
        "CLOUDFLARE_TUNNEL_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    try:
        yield
    finally:
        tunnel_backends.cancel_login()


@pytest.fixture
def bin_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty directory put first on ``PATH``, for the tunnel clients of a test."""
    directory = tmp_path / "bin"
    directory.mkdir()
    monkeypatch.setenv("PATH", f"{directory}{os.pathsep}{os.environ['PATH']}")
    return directory


# --- the KISS relay's client -------------------------------------------------


def test_kiss_relay_start_and_stop(bin_dir: Path, kiss_home: Path) -> None:
    """start() runs the client with the relay options and returns the URL it announces."""
    client = _script(bin_dir, "kiss-relay", RELAY_CLIENT)
    tunnel = KissRelayTunnel("https://relay.example.test/", "t1", "frp", login_provider="okta")
    assert tunnel.url is None and not tunnel.is_alive()
    try:
        assert tunnel.start(8787) == "https://t1.example.test"
        assert tunnel.url == "https://t1.example.test" and tunnel.is_alive()
        assert _args(client) == [
            "client", "-relay", "https://relay.example.test",
            "-local", "http://127.0.0.1:8787",
            "-state-dir", str(kiss_home / "relay"),
            "-login-provider", "okta",
            "-name", "t1", "-mode", "frp",
        ]  # fmt: skip
        (pid,) = _pids(client)
    finally:
        tunnel.stop()
    assert tunnel.url is None and not tunnel.is_alive() and not pid_alive(pid)
    tunnel.stop()  # nothing left to stop


def test_client_output_line_is_bounded(
    bin_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A malfunctioning client cannot make the drain thread buffer an endless line."""
    _script(
        bin_dir,
        "kiss-relay",
        "python3 -c 'import sys; sys.stderr.write(\"x\" * 1000000 + \"\\n\")'\n"
        'echo "kiss-relay: ready https://bounded.example.test" >&2\n'
        "exec sleep 300\n",
    )
    caplog.set_level(logging.DEBUG, logger="kiss.server.tunnel_backends")
    tunnel = KissRelayTunnel()
    try:
        assert tunnel.start(8787) == "https://bounded.example.test"
    finally:
        tunnel.stop()
    messages = [record.getMessage() for record in caplog.records]
    assert max(map(len, messages)) <= 65536 + 32
    assert any("[truncated]" in message for message in messages)


def test_start_replaces_the_client_it_finds(bin_dir: Path) -> None:
    """A second start stops the running client first; a crashed one is replaced too."""
    client = _script(bin_dir, "kiss-relay", RELAY_CLIENT)
    tunnel = KissRelayTunnel()
    try:
        assert tunnel.start(8787) == "https://t1.example.test"
        # No name and no mode: the client's own defaults, and the default relay and login.
        assert _args(client)[:3] == ["client", "-relay", DEFAULT_RELAY_URL]
        assert _args(client)[-2:] == ["-login-provider", "google"]
        assert "-name" not in _args(client) and "-mode" not in _args(client)
        assert tunnel.start(8787) == "https://t2.example.test"
        first, second = _pids(client)
        assert not pid_alive(first) and tunnel.is_alive()
        os.kill(second, signal.SIGKILL)
        _wait_until(lambda: not tunnel.is_alive())
        assert tunnel.start(8787) == "https://t3.example.test"
    finally:
        tunnel.stop()


def test_client_that_exits_before_announcing(
    bin_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A client's fatal error is start()'s None, with the client's message in the log."""
    client = _script(bin_dir, "kiss-relay", RELAY_CLIENT)
    Path(f"{client}.down").touch()
    tunnel = KissRelayTunnel()
    assert tunnel.start(8787) is None
    assert tunnel.url is None and not tunnel.is_alive()
    assert "kiss-relay tunnel not started: the client exited with status 1" in caplog.text
    assert "kiss-relay: sign up: relay unreachable" in caplog.text


def test_client_that_never_announces_is_stopped(
    bin_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """After ready_timeout seconds without a URL the client is stopped and start() is None."""
    client = _script(
        bin_dir, "kiss-relay", 'echo "$$" > "$0.pids"\necho "still issuing" >&2\nexec sleep 300\n'
    )
    tunnel = KissRelayTunnel()
    tunnel.ready_timeout = 0.5
    assert tunnel.start(8787) is None
    assert not pid_alive(_pids(client)[0])
    assert "the client announced no URL within 0.5s. Its last output:\nstill issuing" in caplog.text


def test_login_is_waited_for_and_logged(bin_dir: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A client that asks for a login is not stopped at ready_timeout; its prompt is a warning."""
    _script(bin_dir, "kiss-relay", LOGIN_CLIENT)
    caplog.set_level(logging.INFO, logger="kiss.server.tunnel_backends")
    tunnel = KissRelayTunnel()
    tunnel.ready_timeout = 1.0  # less than the login takes
    try:
        assert tunnel.start(8787) == "https://jane.example.test"
    finally:
        tunnel.stop()
    levels = {record.getMessage(): record.levelname for record in caplog.records}
    assert levels[f"kiss-relay client: {LOGIN_PROMPT}"] == "WARNING"
    logged_in = "kiss-relay client: kiss-relay: logged in as jane@example.test, tenant jane"
    assert levels[logged_in] == "INFO"


def test_login_prompt_of_a_stopped_client_reaches_nobody(
    bin_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A prompt read after stop() took the client is not passed on: nobody waits for that login."""
    client = _script(
        bin_dir,
        "kiss-relay",
        f"trap 'echo \"{LOGIN_PROMPT}\"; echo stopped; exit 0' TERM\n"
        'echo "$$" > "$0.pids"\nsleep 300 &\nwait\n',
    )
    caplog.set_level(logging.DEBUG, logger="kiss.server.tunnel_backends")
    tunnel = KissRelayTunnel()
    prompts: list[str] = []
    tunnel.notify = prompts.append
    with ThreadPoolExecutor(1) as pool:
        starting = pool.submit(tunnel.start, 8787)
        _wait_until(lambda: _pids(client))
        tunnel.stop()
        assert starting.result(timeout=10) is None
    _wait_until(lambda: "kiss-relay client: stopped" in caplog.text)  # read after the prompt
    assert LOGIN_PROMPT in caplog.text and prompts == []


def test_stop_ends_a_start_in_flight(bin_dir: Path, caplog: pytest.LogCaptureFixture) -> None:
    """stop() during start() stops the client; start() returns None and reports no failure."""
    client = _script(bin_dir, "kiss-relay", 'echo "$$" > "$0.pids"\nexec sleep 300\n')
    tunnel = KissRelayTunnel()
    with ThreadPoolExecutor(1) as pool:
        starting = pool.submit(tunnel.start, 8787)
        _wait_until(lambda: _pids(client))
        tunnel.stop()
        assert starting.result(timeout=10) is None
    assert not pid_alive(_pids(client)[0])
    assert "not started" not in caplog.text


def test_start_without_a_shell(
    bin_dir: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A client that cannot be spawned (no ``sh`` to tie it to the daemon) is start()'s None."""
    client = _script(bin_dir, "kiss-relay", RELAY_CLIENT)
    monkeypatch.setenv("PATH", str(bin_dir))
    assert KissRelayTunnel().start(8787) is None
    assert f"kiss-relay tunnel: cannot run {client}" in caplog.text
    assert not _pids(client)


# --- Tailscale Funnel --------------------------------------------------------


def test_tailscale_funnel(bin_dir: Path) -> None:
    """The URL is the one ``tailscale funnel <port>`` prints as available on the internet."""
    client = _script(bin_dir, "tailscale", FUNNEL)
    tunnel = TailscaleFunnelTunnel()
    try:
        assert tunnel.start(8787) == "https://mybox.tail1234.ts.net"
        assert _args(client) == ["funnel", "8787"]
        assert tunnel.is_alive()
    finally:
        tunnel.stop()
    assert not tunnel.is_alive()


def test_tailscale_not_installed(
    bin_dir: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Without ``tailscale`` on PATH nothing is run."""
    monkeypatch.setenv("PATH", str(bin_dir))
    assert TailscaleFunnelTunnel().start(8787) is None
    assert "tailscale tunnel not started: tailscale is not on PATH" in caplog.text


def test_tailscale_funnel_not_enabled(bin_dir: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The link that enables Funnel for the tailnet is no tunnel URL; it is logged."""
    _script(bin_dir, "tailscale", FUNNEL_NOT_ENABLED)
    assert TailscaleFunnelTunnel().start(8787) is None
    assert "tailscale tunnel not started: the client exited with status 0" in caplog.text
    assert "https://login.tailscale.com/f/funnel?node=nABCDEF1CNTRL" in caplog.text


# --- the client download -----------------------------------------------------


class _Relay(http.server.ThreadingHTTPServer):
    """A relay's download area on loopback.

    Attributes:
        files: The bodies served, by request path; any other path is a 404.
        requested: The request paths, in order.
        sent_bytes: When set, the connection ends after that many bytes of each body.
        pace: When set, a body is sent 20 bytes at a time, that many seconds apart.
        trailers: When set, a body is sent whole as one chunk, and that many trailer
            lines after it, ``pace`` seconds apart.
        redirect_to: When set, the origin every request is redirected to.
        redirect_body: The body such a redirect comes with.
        proceed: Cleared to hold every answer back until it is set again.
        held_too_long: Set when an answer was held back 30 seconds and given up.
    """

    def __init__(self) -> None:
        """Bind a free loopback port and serve it on a thread of its own until :meth:`close`."""
        super().__init__(("127.0.0.1", 0), _DownloadHandler)
        self.socket.settimeout(5)  # an accept of a connection gone meanwhile does not block
        self.held_too_long = False
        self.files: dict[str, bytes] = {}
        self.requested: list[str] = []
        self.sent_bytes: int | None = None
        self.pace = 0.0
        self.trailers = 0
        self.redirect_to = ""
        self.redirect_body = b""
        self.proceed = threading.Event()
        self.proceed.set()
        self.url = f"http://127.0.0.1:{self.server_address[1]}"
        self._serving = threading.Thread(target=self.serve_forever, daemon=True)
        self._serving.start()

    def close(self) -> None:
        """Answer every held request, stop serving and close the port."""
        self.proceed.set()
        self.shutdown()
        self._serving.join(10)
        self.server_close()

    def publish(self, client: bytes, digest: str) -> None:
        """Serve *client* as every client binary, listed in SHA256SUMS with *digest*."""
        self.files = {f"/dl/{name}": client for name in CLIENT_FILES}
        # Both forms sha256sum writes: text mode ("  name") and binary mode (" *name").
        sums = "".join(f"{digest} {mode}{name}\n" for name in CLIENT_FILES for mode in " *")
        self.files["/dl/SHA256SUMS"] = sums.encode()


class _DownloadHandler(http.server.BaseHTTPRequestHandler):
    """Answers a GET with the file its :class:`_Relay` serves at that path."""

    timeout = 30  # a request that never arrives whole does not park its thread

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        """Record the path, wait for the relay's go-ahead, send the file, a 404 or a redirect.

        An answer held back 30 seconds is not sent at all: the connection
        closes and the relay's ``held_too_long`` is set.
        """
        relay = cast(_Relay, self.server)
        relay.requested.append(self.path)
        if not relay.proceed.wait(30):
            relay.held_too_long = True
            return
        if relay.redirect_to:
            body: bytes | None = relay.redirect_body
            self.send_response(307)
            self.send_header("Location", relay.redirect_to + self.path)
        else:
            body = relay.files.get(self.path)
            self.send_response(404 if body is None else 200)
        if relay.trailers:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", str(len(body or b"")))
        self.end_headers()
        sent = (body or b"")[: relay.sent_bytes]
        if not relay.pace:
            self.wfile.write(sent)
            return
        try:
            if relay.trailers:
                self.wfile.write(b"%x\r\n%s\r\n0\r\n" % (len(sent), sent))
                for number in range(relay.trailers):
                    self.wfile.write(b"X-Trailer-%d: late\r\n" % number)
                    time.sleep(relay.pace)
                self.wfile.write(b"\r\n")
                return
            for start in range(0, len(sent), 20):
                self.wfile.write(sent[start : start + 20])
                time.sleep(relay.pace)
        except OSError:  # the client gave the download up
            pass

    def log_message(self, format: str, *args: object) -> None:
        """Keep the access log out of the test output."""


@pytest.fixture
def relay(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Relay]:
    """A running :class:`_Relay`, on a machine with no ``kiss-relay`` on ``PATH``."""
    monkeypatch.setenv("PATH", _without_kiss_relay(os.defpath))
    server = _Relay()
    try:
        yield server
    finally:
        server.close()
    assert not server.held_too_long, "an answer was held back until it was given up"


CLIENT_BINARY = ("#!/bin/sh\n" + RELAY_CLIENT).encode()
CLIENT_DIGEST = hashlib.sha256(CLIENT_BINARY).hexdigest()


PUBLISHED_CLIENT_BYTES = 18_867_536
"""The largest client ``DEFAULT_RELAY_URL`` served on 2026-12-01: ``kiss-relay-darwin-amd64``."""


def test_client_is_downloaded_verified_and_reused(relay: _Relay, kiss_home: Path) -> None:
    """Without a client on PATH the relay's is installed in $KISS_HOME/bin, once."""
    # As large as a published client: the download's size limit has to admit it.
    client = CLIENT_BINARY + b"#" * (PUBLISHED_CLIENT_BYTES - len(CLIENT_BINARY))
    relay.publish(client, hashlib.sha256(client).hexdigest())
    installed = kiss_home / "bin" / "kiss-relay"
    tunnel = KissRelayTunnel(relay.url)
    try:
        assert tunnel.start(8787) == "https://t1.example.test"
        sums, binary = relay.requested
        assert sums == "/dl/SHA256SUMS" and binary.removeprefix("/dl/") in CLIENT_FILES
        assert installed.read_bytes() == client and os.access(installed, os.X_OK)
        assert not list(installed.parent.glob("*.tmp"))
        assert _args(installed)[:3] == ["client", "-relay", relay.url]
        assert tunnel.start(8787) == "https://t2.example.test"
        assert len(relay.requested) == 2  # the installed client is not fetched again
    finally:
        tunnel.stop()


@pytest.mark.parametrize("digest", ["0" * 64, None], ids=["another digest", "not listed"])
def test_client_that_fails_verification_is_refused(
    relay: _Relay, kiss_home: Path, caplog: pytest.LogCaptureFixture, digest: str | None
) -> None:
    """A binary SHA256SUMS does not vouch for is neither installed nor run."""
    relay.publish(CLIENT_BINARY, digest or CLIENT_DIGEST)
    if digest is None:
        relay.files["/dl/SHA256SUMS"] = f"{CLIENT_DIGEST}  kiss-relay-plan9-mips\n".encode()
    assert KissRelayTunnel(relay.url).start(8787) is None
    assert len(relay.requested) == 2
    assert not list((kiss_home / "bin").glob("*"))
    assert f"its SHA-256 is {CLIENT_DIGEST}, SHA256SUMS lists {digest}" in caplog.text


def test_client_download_refuses_a_redirect_to_an_unsafe_url(
    relay: _Relay, kiss_home: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A loopback relay cannot redirect the executable and its checksum to cleartext HTTP.

    A redirect that keeps to https, or to loopback, is followed: where a
    relay keeps its files is its own business.
    """
    attacker = _Relay()
    tunnel = KissRelayTunnel(relay.url)
    try:
        attacker.publish(CLIENT_BINARY, CLIENT_DIGEST)
        relay.redirect_to = attacker.url.replace("127.0.0.1", "0.0.0.0")
        assert tunnel.start(8787) is None
        assert attacker.requested == []
        assert not (kiss_home / "bin" / "kiss-relay").exists()
        assert "download redirect" in caplog.text and "not https" in caplog.text
        relay.redirect_to = attacker.url
        assert tunnel.start(8787) == "https://t1.example.test"
        assert attacker.requested[0] == "/dl/SHA256SUMS" and len(attacker.requested) == 2
    finally:
        tunnel.stop()
        attacker.close()


def test_client_download_refuses_an_oversized_body(
    relay: _Relay, kiss_home: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A relay cannot make the daemon buffer an unbounded executable in memory."""
    oversized = b"x" * (tunnel_backends._CLIENT_DOWNLOAD_MAX_BYTES + 1)
    relay.publish(oversized, hashlib.sha256(oversized).hexdigest())
    assert KissRelayTunnel(relay.url).start(8787) is None
    assert not (kiss_home / "bin" / "kiss-relay").exists()
    assert "client download is too large" in caplog.text


def test_client_download_that_fails(
    relay: _Relay, kiss_home: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """No files, an answer that breaks off, a relay not reached over https: no client."""
    assert KissRelayTunnel(relay.url).start(8787) is None  # 404
    assert "HTTP Error 404" in caplog.text
    relay.publish(CLIENT_BINARY, CLIENT_DIGEST)
    relay.sent_bytes = 100  # a broken connection, not a file that fails verification
    assert KissRelayTunnel(relay.url).start(8787) is None
    assert "IncompleteRead(100 bytes read" in caplog.text and "SHA-256" not in caplog.text
    assert KissRelayTunnel("http://relay.example.test").start(8787) is None
    assert "no client download from http://relay.example.test: not https" in caplog.text
    assert relay.requested == ["/dl/SHA256SUMS"] * 2
    assert not (kiss_home / "bin").exists()


def test_stop_while_the_client_is_downloaded(relay: _Relay, kiss_home: Path) -> None:
    """A stop() ends a start whose client is still downloaded, and that client is never run.

    The relay answers only once the start has ended: the start used to wait
    for the download (two, of up to ten minutes each) before it saw the stop.
    The download goes on by itself and installs the client for the next start.
    """
    relay.publish(CLIENT_BINARY, CLIENT_DIGEST)
    relay.proceed.clear()
    tunnel = KissRelayTunnel(relay.url)
    with ThreadPoolExecutor(1) as pool:
        starting = pool.submit(tunnel.start, 8787)
        _wait_until(lambda: relay.requested)
        tunnel.stop()
        try:
            assert starting.result(timeout=10) is None
        finally:
            relay.proceed.set()
    installed = kiss_home / "bin" / "kiss-relay"
    _wait_until(installed.is_file)
    assert not _pids(installed)


@pytest.mark.parametrize("trailers", [0, 40], ids=["its body", "the trailers after its body"])
def test_client_download_that_keeps_arriving_ends_at_the_total(
    relay: _Relay,
    kiss_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    trailers: int,
) -> None:
    """A download whose bytes keep coming, none of them late, is given up at the total.

    The trailers come after all of the body, in the one read that ends it.
    """
    relay.publish(CLIENT_BINARY, CLIENT_DIGEST)
    relay.trailers = trailers
    relay.pace = 0.05  # never idle, and SHA256SUMS alone takes seconds
    monkeypatch.setattr(tunnel_backends, "DOWNLOAD_SECONDS", 0.3)
    assert KissRelayTunnel(relay.url).command(8787) is None
    assert "took longer than 0.3s" in caplog.text
    assert not (kiss_home / "bin").exists()


def test_client_download_does_not_wait_for_what_a_redirect_says(
    relay: _Relay,
    kiss_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A redirect is followed without its own body, and none is waited for past the total."""
    elsewhere = _Relay()
    installed = kiss_home / "bin" / "kiss-relay"
    try:
        elsewhere.publish(CLIENT_BINARY, CLIENT_DIGEST)
        relay.redirect_to = elsewhere.url
        relay.redirect_body, relay.pace = b"moved " * 1000, 0.05  # 15 seconds to send, each
        started = time.monotonic()
        assert tunnel_backends.client_binary(relay.url) == str(installed)
        assert time.monotonic() - started < 15
        # The download ends when its time is up, while the relay still answers nothing.
        installed.unlink()
        elsewhere.requested.clear()
        monkeypatch.setattr(tunnel_backends, "DOWNLOAD_SECONDS", 0.3)
        relay.proceed.clear()
        with ThreadPoolExecutor(1) as pool:
            fetching = pool.submit(tunnel_backends.client_binary, relay.url)
            _wait_until(lambda: len(relay.requested) == 3)
            try:
                assert fetching.result(timeout=10) is None
            finally:
                relay.proceed.set()
        assert "took longer than 0.3s" in caplog.text and elsewhere.requested == []
    finally:
        elsewhere.close()


def test_two_installs_at_once_each_stage_a_file_of_their_own(
    relay: _Relay, kiss_home: Path
) -> None:
    """A tunnel start and a sign-in that both find no client both get one, whole, the same.

    The first is held (a :class:`Pause` hook) with its staging file written,
    and the second installs meanwhile what the relay has by then.  That
    client stays: the first does not put its own in its place.
    """
    relay.publish(CLIENT_BINARY, CLIENT_DIGEST)
    later = CLIENT_BINARY + b"# a later build\n"
    installed = kiss_home / "bin" / "kiss-relay"
    staging = Pause(Path.chmod.__code__, lambda local: local["self"].name.endswith(".tmp"))
    with staging as first, ThreadPoolExecutor(1) as pool:
        held = pool.submit(tunnel_backends.client_binary, relay.url)
        try:
            assert first.paused.wait(30)
            relay.publish(later, hashlib.sha256(later).hexdigest())
            assert tunnel_backends.client_binary(relay.url) == str(installed)
        finally:
            first.release()  # before the pool's exit waits for it
        assert held.result(timeout=30) == str(installed)
    assert installed.read_bytes() == later
    assert sorted(os.listdir(installed.parent)) == ["kiss-relay", "kiss-relay.lock"]


START_WITHOUT_A_THREAD = """\
import resource, sys, threading
from kiss.server.tunnel_backends import KissRelayTunnel


def starve():
    sys.stdin.readline()  # the test's go-ahead, or the end of its input
    threading.stack_size(1 << 30)  # more address space than the limit below leaves
    with open("/proc/self/statm") as statm:
        limit = int(statm.read().split()[0]) * resource.getpagesize() + (256 << 20)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    print("starved", flush=True)


starving = threading.Thread(target=starve)
starving.start()
if sys.argv[2] == "before the start":
    starving.join()
tunnel = KissRelayTunnel(sys.argv[1])
print(tunnel.start(8787), tunnel.is_alive())
"""
"""Starts the tunnel of the KISS relay ``argv[1]`` in a process that cannot start another thread.

From ``before the start`` on, or else from the test's go-ahead (a line of input) on.
"""


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc and an enforced RLIMIT_AS")
def test_start_that_no_thread_can_prepare_gives_up(relay: _Relay, kiss_home: Path) -> None:
    """Without a thread to prepare the client's command on, a start fails and downloads nothing.

    It downloaded the client on the starting thread instead, where no stop
    ends it: the relay here would hold its answer back.
    """
    relay.publish(CLIENT_BINARY, CLIENT_DIGEST)
    relay.proceed.clear()
    try:
        ran = subprocess.run(
            [sys.executable, "-c", START_WITHOUT_A_THREAD, relay.url, "before the start"],
            env=source_pinned_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        )
    finally:
        relay.proceed.set()
    assert ran.stdout == "starved\nNone False\n", ran.stdout + ran.stderr
    assert "kiss-relay tunnel: cannot prepare its client: can't start new thread" in ran.stderr
    assert relay.requested == []


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc and an enforced RLIMIT_AS")
@pytest.mark.parametrize(
    ("of_the_client", "failure"),
    [(True, "cannot follow its client"), (False, "cannot download")],
    ids=["while the client is downloaded", "while the list of the clients is"],
)
def test_client_that_no_thread_can_follow_is_stopped(
    relay: _Relay, kiss_home: Path, of_the_client: bool, failure: str
) -> None:
    """A client whose output no thread can read is stopped: nothing would drain its pipe.

    The process runs out of threads while its last one downloads the client:
    the relay's answer is held back (a :class:`Pause` hook) until then.  One
    that runs out sooner, while the list of the clients is downloaded, has no
    thread for the deadline of the client's own download: it downloads none.
    """
    relay.publish(CLIENT_BINARY, CLIENT_DIGEST)
    asked = Pause(
        _DownloadHandler.do_GET.__code__,
        lambda local: (local["self"].path != "/dl/SHA256SUMS") is of_the_client,
    )
    with asked, subprocess.Popen(
        [sys.executable, "-c", START_WITHOUT_A_THREAD, relay.url, "during the start"],
        env=source_pinned_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as starter:
        try:
            try:
                assert asked.paused.wait(60)
                assert starter.stdin is not None and starter.stdout is not None
                starter.stdin.write("\n")
                starter.stdin.flush()
                assert select.select([starter.stdout], [], [], 60)[0], "the child never starved"
                assert starter.stdout.readline() == "starved\n"
            finally:
                asked.release()
            out, err = starter.communicate(timeout=120)
        finally:
            starter.kill()  # a no-op once it exited; the context's wait then returns
    assert out == "None False\n", out + err
    assert f"kiss-relay tunnel: {failure}" in err and ": can't start new thread\n" in err, err
    assert (kiss_home / "bin" / "kiss-relay").is_file() is of_the_client


# --- the provider setting ----------------------------------------------------


def test_resolve_provider(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """KISS_TUNNEL_PROVIDER, else config.json's tunnel_provider, else cloudflare.

    ``kiss-web`` gives its server that provider's tunnel, and none for cloudflare.
    A named tunnel's token makes ``cloudflare-named`` the mode of settings that name
    none, and is what that mode needs; ``cloudflare`` is the free tunnel whatever is stored.
    """
    assert resolve_provider() == "cloudflare"
    assert web_server._configured_tunnel_backend() is None
    save_config({"tunnel_provider": "cloudflare-named"})
    assert resolve_provider() == "cloudflare"  # no token: nothing to run but the free tunnel
    save_config({"tunnel_provider": "", "tunnel_token": "tok", "tunnel_url": "https://a.test"})
    assert resolve_provider() == "cloudflare-named"
    assert web_server._resolve_tunnel_settings() == ("tok", "https://a.test")
    assert web_server._configured_tunnel_backend() is None
    save_config({"tunnel_provider": "cloudflare"})
    assert resolve_provider() == "cloudflare"
    assert web_server._resolve_tunnel_settings() == (None, None)
    save_config({"tunnel_token": ""})
    monkeypatch.setenv("CLOUDFLARE_TUNNEL_TOKEN", "env-tok")
    save_config({"tunnel_provider": ""})
    assert resolve_provider() == "cloudflare-named"
    assert tunnel_backends.named_tunnel() == ("env-tok", "https://a.test")
    monkeypatch.delenv("CLOUDFLARE_TUNNEL_TOKEN")
    save_config({"tunnel_provider": " Tailscale "})
    assert resolve_provider() == "tailscale"
    assert isinstance(web_server._configured_tunnel_backend(), TailscaleFunnelTunnel)
    monkeypatch.setenv("KISS_TUNNEL_PROVIDER", "kiss-relay")
    assert resolve_provider() == "kiss-relay"
    assert "Unknown tunnel provider" not in caplog.text
    monkeypatch.setenv("KISS_TUNNEL_PROVIDER", "ngrok")
    assert resolve_provider() == "cloudflare"
    assert "Unknown tunnel provider 'ngrok'" in caplog.text


def test_create(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """One tunnel per provider; the relay's options come from the environment, else the config."""
    assert create("cloudflare") is None and create("cloudflare-named") is None
    assert isinstance(create("tailscale"), TailscaleFunnelTunnel)
    tunnel = create("kiss-relay")
    assert isinstance(tunnel, KissRelayTunnel)
    assert (tunnel.relay_url, tunnel.name, tunnel.mode) == (DEFAULT_RELAY_URL, "", "")
    assert tunnel.login_provider == "google"
    save_config({"kiss_relay_url": "https://r1.example.test/", "kiss_relay_name": "n1"})
    save_config({"kiss_relay_mode": "frp", "kiss_relay_login_provider": " Okta "})
    monkeypatch.setenv("KISS_RELAY_NAME", "n2")
    tunnel = create("kiss-relay")
    assert isinstance(tunnel, KissRelayTunnel)
    assert (tunnel.relay_url, tunnel.name, tunnel.mode) == ("https://r1.example.test", "n2", "frp")
    assert tunnel.login_provider == "okta" and "login provider" not in caplog.text
    monkeypatch.setenv("KISS_RELAY_LOGIN_PROVIDER", "github")
    tunnel = create("kiss-relay")
    assert isinstance(tunnel, KissRelayTunnel) and tunnel.login_provider == "google"
    assert "login provider 'github' (expected google or okta); using google" in caplog.text
    with pytest.raises(ValueError, match="unknown tunnel provider: 'ngrok'"):
        create("ngrok")


# --- the sign-in every mode needs ---------------------------------------------


def test_account_is_the_login_the_settings_ask_for(
    kiss_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Somebody is signed in while the saved login is for the relay and the name in force."""
    credentials = kiss_home / "relay" / "credentials.json"
    assert tunnel_backends.account() == "" and tunnel_backends.relay_token() == ("", "")
    assert tunnel_backends.account_provider() == ""
    tunnel_backends.logout()  # signed out already: nothing to delete
    sign_in(kiss_home)
    assert tunnel_backends.account() == "owner@example.com"
    assert tunnel_backends.relay_token() == (DEFAULT_RELAY_URL, "tenant-token")
    sign_in(kiss_home, email="")  # a login without an address is known by its name
    assert tunnel_backends.account() == "box"
    # Who vouched for it: the saved login says so, else the settings a sign-in wrote.
    # The environment names the provider of the next login, not of this one.
    assert tunnel_backends.account_provider() == "google"
    save_config({"kiss_relay_login_provider": "okta"})
    monkeypatch.setenv("KISS_RELAY_LOGIN_PROVIDER", "google")
    assert tunnel_backends.account_provider() == "okta"
    saved = json.loads(credentials.read_text())
    credentials.write_text(json.dumps({**saved, "provider": "Google"}))
    assert tunnel_backends.account_provider() == "google"
    monkeypatch.delenv("KISS_RELAY_LOGIN_PROVIDER")
    save_config({"kiss_relay_login_provider": ""})
    # A saved login without its token signs nobody in.
    credentials.write_text(json.dumps({**saved, "token": ""}))
    assert tunnel_backends.account() == "" and tunnel_backends.account_provider() == ""
    sign_in(kiss_home, email="")
    for other in ({"kiss_relay_url": "https://r1.example.test"}, {"kiss_relay_name": "n1"}):
        save_config(other)
        assert tunnel_backends.account() == "", other
        assert tunnel_backends.relay_token() == ("", "")
        save_config(dict.fromkeys(other, ""))
    # The name asked for counts too: the relay granted another one because it was taken.
    credentials.write_text(json.dumps({
        "relay": "http://relay.example.test", "name": "n1-2", "requested": "n1",
        "email": "jane@example.test", "token": "t",
    }))
    monkeypatch.setenv("KISS_RELAY_URL", "http://relay.example.test/")
    monkeypatch.setenv("KISS_RELAY_NAME", "n1")
    assert tunnel_backends.account() == "jane@example.test"
    # Its token goes to no relay in the clear, but to one on this machine.
    assert tunnel_backends.relay_token() == ("", "")
    for unreadable in ("[]", "{", "[" * 100_000 + "]" * 100_000):  # the last: nested too deep
        credentials.write_text(unreadable)
        assert tunnel_backends.account() == "", unreadable[:40]
        assert tunnel_backends.account_provider() == "", unreadable[:40]
    monkeypatch.delenv("KISS_RELAY_NAME")
    monkeypatch.setenv("KISS_RELAY_URL", "http://127.0.0.1:9")
    sign_in(kiss_home, relay="http://127.0.0.1:9")
    assert tunnel_backends.relay_token() == ("http://127.0.0.1:9", "tenant-token")
    (kiss_home / "relay" / "frpc.toml").write_text("token = 'tenant-token'\n")
    tunnel_backends.logout()
    assert tunnel_backends.account() == "" and not list((kiss_home / "relay").iterdir())


def test_set_mode_needs_a_sign_in_and_the_named_tunnel_its_token(
    kiss_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No mode is stored for nobody; the named tunnel is stored with a token and an address."""
    set_mode, named = tunnel_backends.set_mode, "cloudflare-named"
    for mode in ("cloudflare", named, "kiss-relay"):
        assert set_mode(mode, "CF-1") == "Sign in first.", mode
    assert set_mode("ngrok") == "Unknown tunneling mode: ngrok"
    assert "tunnel_provider" not in load_config()
    sign_in(kiss_home)
    assert set_mode(named) == set_mode(named, " ") == "Enter the tunnel's token first."
    not_an_address = "The tunnel's address must be an https:// address without a path."
    for url in ("http://a.test", "https://a.test/path", "https://a.test?q=1", "https://"):
        assert set_mode(named, "CF-1", url) == not_an_address, url
    for url in ("https://user@a.test", "https://a.test:port", "ftp://a.test"):
        assert set_mode(named, "CF-1", url) == not_an_address, url
    assert "tunnel_provider" not in load_config()
    status = tunnel_backends.settings_status()
    assert (status["mode"], status["tokenSet"], status["tunnelUrl"]) == ("cloudflare", False, "")

    assert set_mode(named, " CF-1 ", "a.test/") == ""  # a host name alone is its https address
    config = load_config()
    assert [config[key] for key in ("tunnel_provider", "tunnel_token", "tunnel_url")] == [
        named, "CF-1", "https://a.test",
    ]
    assert set_mode(named) == "" and load_config()["tunnel_token"] == "CF-1"  # both are kept
    assert set_mode(named, "", "https://b.test:8443") == ""
    assert tunnel_backends.named_tunnel() == ("CF-1", "https://b.test:8443")
    status = tunnel_backends.settings_status()
    assert (status["mode"], status["tokenSet"]) == (named, True)
    assert status["tunnelUrl"] == "https://b.test:8443" and "CF-1" not in json.dumps(status)

    # A token or an address that the environment sets is not overruled, but may be repeated.
    monkeypatch.setenv("CLOUDFLARE_TUNNEL_TOKEN", "env-tok")
    monkeypatch.setenv("CLOUDFLARE_TUNNEL_URL", "https://env.test/")
    assert set_mode(named, "CF-2") == (
        "The CLOUDFLARE_TUNNEL_TOKEN environment variable sets the tunnel's token."
    )
    assert set_mode(named, "", "https://c.test") == (
        "The CLOUDFLARE_TUNNEL_URL environment variable sets the address: https://env.test"
    )
    assert set_mode(named, "env-tok", "env.test") == ""


def test_the_free_tunnel_takes_the_password_alone_once_its_owner_says_so(
    kiss_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Signed out, one mode can be chosen: the free tunnel, on the remote password alone."""
    set_mode, password_only = tunnel_backends.set_mode, tunnel_backends.password_only
    said = "tunnel_password_only"

    def told() -> tuple[bool, bool]:
        """What the daemon's gate and the Settings sheet are told of the choice."""
        return password_only(), tunnel_backends.settings_status()["passwordOnly"]

    assert told() == (False, False) and said not in load_config()
    # The free tunnel alone is to be had so: no other mode is stored for the asking.
    for mode in ("cloudflare-named", "tailscale", "kiss-relay"):
        assert set_mode(mode, "CF-1", password_only=True) == (
            "Only the free Cloudflare tunnel runs without a sign-in."
        ), mode
    assert told() == (False, False) and "tunnel_provider" not in load_config()
    assert set_mode("cloudflare", password_only=True) == ""
    assert (load_config()["tunnel_provider"], load_config()[said]) == ("cloudflare", True)
    assert told() == (True, True)
    # The choice can be repeated, and is no sign-in: every other mode still takes one.
    assert set_mode("cloudflare") == set_mode("cloudflare", password_only=True) == ""
    for mode in ("cloudflare-named", "kiss-relay"):
        assert set_mode(mode, "CF-1") == "Sign in first.", mode
    assert told() == (True, True)
    # A mode that the environment names is not replaced, so the choice is not in force.
    monkeypatch.setenv("KISS_TUNNEL_PROVIDER", "kiss-relay")
    assert told() == (False, False)
    assert set_mode("cloudflare", password_only=True) == (
        "The KISS_TUNNEL_PROVIDER environment variable sets the tunneling mode."
    )
    monkeypatch.delenv("KISS_TUNNEL_PROVIDER")

    # Signed in, the account is what publishes the machine: the sheet is told of no choice.
    sign_in(kiss_home)
    assert told() == (True, False)
    # Another mode is stored: the choice is gone, and does not come back with the free tunnel.
    assert set_mode("cloudflare-named", "CF-1") == "" and load_config()[said] is False
    assert set_mode("cloudflare") == "" and told() == (False, False)
    # A sign-out takes the choice back with the sign-in.
    assert set_mode("cloudflare", password_only=True) == "" and password_only()
    tunnel_backends.logout()
    assert told() == (False, False) and load_config()[said] is False
    assert set_mode("cloudflare") == "Sign in first."
    # The free tunnel that the environment names is the owner's to choose all the same.
    monkeypatch.setenv("KISS_TUNNEL_PROVIDER", "cloudflare")
    assert set_mode("cloudflare", password_only=True) == "" and told() == (True, True)


def test_the_free_tunnel_is_chosen_for_the_remote_password_that_is_stored(kiss_home: Path) -> None:
    """The choice names the remote password the machine is to be reached with: it takes no other.

    The Settings sheet saves the password in its box and then asks for the
    tunnel.  A save that failed (the settings could not be written, a
    registered machine did not answer in time) leaves the password stored
    before, or none: turned on all the same, the tunnel was reached with
    that one while the sheet showed the one typed.
    """
    set_mode, password_only = tunnel_backends.set_mode, tunnel_backends.password_only
    said, not_saved = "tunnel_password_only", NOT_SAVED
    for stored in ("pw-old", ""):
        save_config({"remote_password": stored})
        assert set_mode("cloudflare", password_only=True, remote_password="pw-new") == not_saved
        assert not password_only() and said not in load_config(), stored
        assert "tunnel_provider" not in load_config(), stored
    save_config({"remote_password": "pw-new"})
    assert set_mode("cloudflare", password_only=True, remote_password="pw-new") == ""
    assert password_only() and load_config()[said] is True
    # The choice stands until it is taken back: a later one for a password that is not the
    # stored one changes nothing of it.
    assert set_mode("cloudflare", password_only=True, remote_password="pw-other") == not_saved
    assert password_only()
    # A mode picked from the list names no password, and none is asked of it.
    sign_in(kiss_home)
    assert set_mode("cloudflare", remote_password="pw-other") == ""
    assert set_mode("cloudflare-named", "CF-1", remote_password="pw-other") == ""


def test_sign_in_asks_for_this_machines_name_and_keeps_the_mode(
    bin_dir: Path, kiss_home: Path
) -> None:
    """A first sign-in asks for the host's name, stores a remote password and picks no mode."""
    relay = _script(bin_dir, "kiss-relay", SETTINGS_CLIENT)
    Path(f"{relay}.approve").touch()
    done = threading.Event()
    assert tunnel_backends.start_login("google", "", "", done.set)["code"] == "WDJBMJHT"
    assert done.wait(10)
    host = re.sub(r"[^a-z0-9]+", "-", socket.gethostname().split(".")[0].lower()).strip("-")
    host = host[:32].strip("-")
    expected_name = host if len(host) >= 3 else "jane"  # the relay names a short one itself
    asked = ["-name", host] if len(host) >= 3 else []
    assert _args(relay) == [
        "login", "-relay", DEFAULT_RELAY_URL, "-provider", "google",
        "-state-dir", str(kiss_home / "relay"), *asked,
    ]
    config = load_config()
    assert "tunnel_provider" not in config and resolve_provider() == "cloudflare"
    assert len(config["remote_password"]) >= 12  # a visitor's sign-in hands this one out
    assert tunnel_backends.account() == "jane@example.test"
    status = tunnel_backends.settings_status()
    assert (status["name"], status["provider"]) == (expected_name, "google")

    # The next sign-in, with Okta, asks for the name the machine has, and keeps the password.
    Path(f"{relay}.grant").write_text("taken-2")
    save_config({"kiss_relay_name": ""})  # the saved login alone names it
    done.clear()
    tunnel_backends.start_login("okta", "", "", done.set)
    assert done.wait(10)
    assert _args(relay)[-2:] == ["-name", expected_name]
    assert load_config()["remote_password"] == config["remote_password"]
    status = tunnel_backends.settings_status()
    assert (status["name"], status["provider"]) == ("taken-2", "okta")
    tunnel_backends.logout()
    status = tunnel_backends.settings_status()
    assert (status["account"], status["provider"], status["name"]) == ("", "", "taken-2")


def test_sign_in_client_that_closes_its_output_and_stays_is_stopped(
    bin_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A client that can say nothing more but does not exit is stopped at the prompt's deadline.

    The deadline's thread is held (a :class:`Pause` hook) until the client has
    closed its output and the thread that follows it has read that to its end.
    """
    mute = 'echo "$$" >> "$0.pids"\nexec >&- 2>&-\ntouch "$0.mute"\n'
    client = _script(bin_dir, "kiss-relay", mute + 'sleep 20\ntouch "$0.outlived"\n')
    monkeypatch.setattr(tunnel_backends, "LOGIN_PROMPT_SECONDS", 0.2)
    done = threading.Event()
    reading = tunnel_backends._read_client_line.__code__
    watch = Pause(RelayLogin._watch.__code__, lambda local: True)
    with watch, ThreadPoolExecutor(1) as pool:
        asked = pool.submit(tunnel_backends.start_login, "google", "", "", done.set)
        try:
            assert watch.paused.wait(30)
            _wait_until(Path(f"{client}.mute").exists)
            _wait_until(lambda: not _threads_in(reading))
        finally:
            watch.release()
        assert asked.result(timeout=30) == {"error": "The tunnel server did not answer in time."}
    assert not pid_alive(_pids(client)[0]), "the client was left running"
    assert not Path(f"{client}.outlived").exists(), "the sign-in waited for the client's own end"
    _wait_until(lambda: not tunnel_backends.settings_status()["login"])
    assert not done.is_set()


@pytest.mark.parametrize(
    "then",
    ["exec sleep 300", "exec >&- 2>&-\nexec sleep 300", 'sleep 300 &\necho "$!" >> "$0.pids"'],
    ids=["silent", "output closed", "gone, its child holds the output"],
)
def test_sign_in_client_that_outlives_its_login_is_stopped(
    bin_dir: Path, monkeypatch: pytest.MonkeyPatch, then: str
) -> None:
    """A client that still runs when the relay has closed its login for good is stopped.

    With everything it started: a child that it left behind holds its output
    open, and so the thread that reads it.
    """
    client = _script(
        bin_dir, "kiss-relay", f'echo "$$" >> "$0.pids"\necho "{LOGIN_PROMPT}" >&2\n{then}\n'
    )
    monkeypatch.setattr(tunnel_backends, "LOGIN_SECONDS", 0.5)
    monkeypatch.setattr(tunnel_backends, "LOGIN_GRACE_SECONDS", 0.0)
    done = threading.Event()
    assert tunnel_backends.start_login("google", "", "", done.set)["code"] == "WDJBMJHT"
    _wait_until(lambda: not tunnel_backends.settings_status()["login"])
    status = tunnel_backends.settings_status()
    assert status["loginError"] == "The sign-in was not approved in time."
    _wait_until(lambda: not any(map(_running, _pids(client))))
    _wait_until(lambda: not _threads_in(RelayLogin._follow.__code__))
    assert not done.is_set()


def test_sign_in_page_read_after_a_cancel_is_told_to_nobody(bin_dir: Path) -> None:
    """A page that the client printed before a cancel and that is read after it reaches nobody.

    The thread that follows the client is held (a :class:`Pause` hook) before
    its first read, and the request where it waits for the page.  The client
    prints the page, the cancel comes, and then the follower reads what the
    pipe still holds.
    """
    said = f'echo "{LOGIN_PROMPT}" >&2\ntouch "$0.said"\nexec sleep 300\n'
    client = _script(bin_dir, "kiss-relay", said)
    done = threading.Event()
    reading = Pause(tunnel_backends._read_client_line.__code__, lambda local: True)
    asking = Pause(RelayLogin.told.__code__, lambda local: True)
    with Pauses(reading, asking), ThreadPoolExecutor(1) as pool:
        asked = pool.submit(tunnel_backends.start_login, "google", "", "", done.set)
        try:
            assert reading.paused.wait(30) and asking.paused.wait(30)
            _wait_until(Path(f"{client}.said").exists)
            tunnel_backends.cancel_login()
            reading.release()
            _wait_until(lambda: not _threads_in(RelayLogin._follow.__code__))
        finally:
            reading.release()
            asking.release()
        assert asked.result(timeout=30) == {"error": "The sign-in was cancelled."}
    assert tunnel_backends.settings_status()["login"] == "" and not done.is_set()


def test_sign_in_whose_client_cannot_be_installed_ends_at_once(
    relay: _Relay, kiss_home: Path
) -> None:
    """A KISS home whose ``bin`` is no folder fails the sign-in with the reason, the retry too."""
    relay.publish(CLIENT_BINARY, CLIENT_DIGEST)
    save_config({"kiss_relay_url": relay.url})
    (kiss_home / "bin").write_text("no folder")
    done = threading.Event()
    for _ in range(2):
        reply = tunnel_backends.start_login("google", "", "one", done.set)
        assert reply == {"error": f"No tunnel client could be downloaded from {relay.url}."}
        status = tunnel_backends.settings_status()
        assert (status["login"], status["loginError"]) == ("", reply["error"])


def test_sign_in_that_cannot_be_launched_ends_at_once(bin_dir: Path) -> None:
    """A name no command line can carry fails the sign-in, and the retry is not left waiting."""
    client = _script(bin_dir, "kiss-relay", SETTINGS_CLIENT)
    done = threading.Event()
    for _ in range(2):
        reply = tunnel_backends.start_login("google", "", "bad\0name", done.set)
        assert reply == {"error": f"Cannot run {client}: embedded null byte"}
        status = tunnel_backends.settings_status()
        assert (status["login"], status["loginError"]) == ("", reply["error"])
    assert _pids(client) == []


def test_sign_ins_that_download_the_client_run_none_after_a_cancel(
    relay: _Relay, kiss_home: Path
) -> None:
    """Two sign-ins asked for before a cancel both end with it, whichever fetches the client.

    The second is not kept waiting for the first's download: it replaces the
    first at once and is the one the cancel finds.
    """
    client = ("#!/bin/sh\n" + SETTINGS_CLIENT).encode()
    relay.publish(client, hashlib.sha256(client).hexdigest())
    save_config({"kiss_relay_url": relay.url})
    relay.proceed.clear()  # the downloads hang
    done = threading.Event()
    with ThreadPoolExecutor(2) as pool:
        try:
            first = pool.submit(tunnel_backends.start_login, "google", "", "one", done.set)
            _wait_until(lambda: len(relay.requested) == 1)
            second = pool.submit(tunnel_backends.start_login, "okta", "", "one", done.set)
            _wait_until(lambda: len(relay.requested) == 2)
            tunnel_backends.cancel_login()
        finally:
            relay.proceed.set()  # before the pool's exit waits for the downloads
        cancelled = {"error": "The sign-in was cancelled."}
        assert first.result(timeout=30) == second.result(timeout=30) == cancelled
    installed = kiss_home / "bin" / "kiss-relay"
    assert installed.is_file() and not _pids(installed)
    # A sign-in asked for after the cancel runs its client as ever.
    assert tunnel_backends.start_login("google", "", "one", done.set)["code"] == "WDJBMJHT"
    tunnel_backends.cancel_login()
    assert not pid_alive(_pids(installed)[0]) and not done.is_set()


def test_cancel_ends_a_sign_in_that_another_is_just_replacing(
    relay: _Relay, kiss_home: Path
) -> None:
    """A cancel does not return while a sign-in asked for before it can still run a client.

    The first downloads the client.  The second is held (a :class:`Pause`
    hook) where it has taken the first's place and is about to abandon it.
    The cancel comes then, and the first's download ends.
    """
    client = ("#!/bin/sh\n" + SETTINGS_CLIENT).encode()
    relay.publish(client, hashlib.sha256(client).hexdigest())
    save_config({"kiss_relay_url": relay.url})
    relay.proceed.clear()
    installed = kiss_home / "bin" / "kiss-relay"
    done = threading.Event()
    handoff = Pause(RelayLogin.cancel.__code__, lambda local: True)
    with handoff, ThreadPoolExecutor(3) as pool:
        try:
            first = pool.submit(tunnel_backends.start_login, "google", "", "one", done.set)
            _wait_until(lambda: len(relay.requested) == 1)
            second = pool.submit(tunnel_backends.start_login, "okta", "", "one", done.set)
            assert handoff.paused.wait(30)
            cancelling = pool.submit(tunnel_backends.cancel_login)
            # Under way, or over, before the first's download ends: not a cancel still to come.
            in_cancel = tunnel_backends.cancel_login.__code__
            _wait_until(lambda: cancelling.done() or _threads_in(in_cancel))
            relay.proceed.set()
            _wait_until(lambda: _pids(installed))  # the first's client: nothing has ended it yet
            returned = cancelling.done()
        finally:  # before the pool's exit waits for the held threads
            relay.proceed.set()
            handoff.release()
        cancelling.result(timeout=30)
        assert not returned, "the cancel returned while an earlier sign-in ran its client"
        for asked in (first, second):
            asked.result(timeout=30)
    assert not any(map(pid_alive, _pids(installed))) and not done.is_set()
    assert tunnel_backends.settings_status()["login"] == ""


def test_cancel_answers_a_sign_in_that_joined_one_still_downloading(
    relay: _Relay, kiss_home: Path
) -> None:
    """A cancel ends a sign-in at once, not after its download, for a request that joined it too."""
    relay.publish(CLIENT_BINARY, CLIENT_DIGEST)
    save_config({"kiss_relay_url": relay.url})
    relay.proceed.clear()  # the download hangs
    done = threading.Event()
    cancelled = {"error": "The sign-in was cancelled."}
    with ThreadPoolExecutor(2) as pool:
        asked = [
            pool.submit(tunnel_backends.start_login, "google", "", "one", done.set)
            for _ in range(2)
        ]
        try:
            _wait_until(lambda: relay.requested and _threads_in(RelayLogin.told.__code__))
            tunnel_backends.cancel_login()
            answered, _ = wait(asked, timeout=10, return_when=FIRST_COMPLETED)
            assert [reply.result() for reply in answered] == [cancelled]
            assert tunnel_backends.settings_status()["login"] == ""
        finally:
            relay.proceed.set()  # before the pool's exit waits for the downloads
        assert [reply.result(timeout=30) for reply in asked] == [cancelled] * 2
    installed = kiss_home / "bin" / "kiss-relay"
    assert installed.is_file() and not _pids(installed)


def test_sign_in_that_joins_one_still_downloading_waits_for_its_client(
    relay: _Relay, kiss_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The prompt's deadline starts when the client runs, for a request that joins too."""
    client = ("#!/bin/sh\n" + SETTINGS_CLIENT).encode()
    relay.publish(client, hashlib.sha256(client).hexdigest())
    save_config({"kiss_relay_url": relay.url})
    monkeypatch.setattr(tunnel_backends, "LOGIN_PROMPT_SECONDS", 2.0)
    relay.proceed.clear()
    done = threading.Event()
    with ThreadPoolExecutor(2) as pool:
        asked = [
            pool.submit(tunnel_backends.start_login, "google", "", "one", done.set)
            for _ in range(2)
        ]
        # One downloads the client, the other has joined it and waits for its page.
        try:
            _wait_until(lambda: relay.requested and _threads_in(RelayLogin.told.__code__))
            time.sleep(2.5)  # longer than the prompt may take, all of it download
        finally:
            relay.proceed.set()  # before the pool's exit waits for the downloads
        assert [reply.result(timeout=30).get("code") for reply in asked] == ["WDJBMJHT"] * 2
    assert len(relay.requested) == 2 and len(_pids(kiss_home / "bin" / "kiss-relay")) == 1


def _sign_out(home: Path) -> None:
    """Sign the KISS home in force out."""
    tunnel_backends.logout()


def _sign_another_in(home: Path) -> None:
    """Replace the login saved in *home* by another account's, signed in with Google."""
    sign_in(home, email="other@example.com")
    save_config({"kiss_relay_login_provider": "google"})


@pytest.mark.parametrize("overtake", [_sign_out, _sign_another_in])
def test_status_tells_of_one_saved_login(kiss_home: Path, overtake: Callable[[Path], None]) -> None:
    """A status that a sign-out or a sign-in overtakes names one login's account, name, provider."""
    sign_in(kiss_home)
    save_config({"kiss_relay_login_provider": "okta"})
    with Pause(tunnel_backends.modes.__code__, lambda local: True) as held:
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(tunnel_backends.settings_status)
            try:
                assert held.paused.wait(30)
                overtake(kiss_home)
            finally:
                held.release()  # before the pool's exit waits for it
            status = asked.result(timeout=30)
    assert (status["account"], status["name"], status["provider"]) == (
        "owner@example.com",
        "box",
        "okta",
    )


def test_login_is_told_by_the_settings_of_its_own_sign_in(kiss_home: Path) -> None:
    """A sign-in that comes between the two reads has neither told with the other's half.

    Each is held (a :class:`Pause` hook) with one of the settings and the
    saved login read, while another account signs in at another relay.
    """
    other = "http://127.0.0.1:9"
    for ask, second_read in (
        (tunnel_backends.settings_status, tunnel_backends._stored_login),
        (tunnel_backends.account_provider, load_config),
    ):
        sign_in(kiss_home)
        save_config({"kiss_relay_url": "", "kiss_relay_login_provider": "okta"})
        held = Pause(second_read.__code__, lambda local: True)
        with held, ThreadPoolExecutor(1) as pool:
            asked: Any = pool.submit(ask)
            try:
                assert held.paused.wait(30)
                sign_in(kiss_home, relay=other, email="other@example.com")
                save_config({"kiss_relay_url": other, "kiss_relay_login_provider": "google"})
            finally:
                held.release()  # before the pool's exit waits for it
            told = asked.result(timeout=30)
        if ask is tunnel_backends.settings_status:
            told = (told["account"], told["server"], told["provider"])
            assert told == ("other@example.com", other, "google")
        else:
            assert told == "google"


def test_login_read_while_the_settings_keep_changing_is_told_without_their_provider(
    kiss_home: Path,
) -> None:
    """Settings that change at every read vouch for no provider: the default is told."""
    sign_in(kiss_home)
    names = iter(range(100))

    def changed(local: dict[str, Any]) -> bool:
        save_config({"kiss_relay_name": f"box-{next(names)}", "kiss_relay_login_provider": "okta"})
        sign_in(kiss_home, name=load_config()["kiss_relay_name"])
        return False

    with Pause(tunnel_backends._stored_login.__code__, changed):
        assert tunnel_backends.account_provider() == "google"
    assert tunnel_backends.account_provider() == "okta"


# --- RemoteAccessServer with the KISS relay as its tunnel --------------------


async def _reply(ws: Any) -> dict[str, Any]:
    """The next frame from the daemon that is not one of its unsolicited broadcasts.

    Within 10 seconds in all, however many broadcasts come first.
    """
    async with asyncio.timeout(10):
        return await _first_reply(ws)


async def _first_reply(ws: Any) -> dict[str, Any]:
    """The first frame from the daemon that is not one of its unsolicited broadcasts."""
    while True:
        reply = dict(json.loads(await ws.recv()))
        if reply["type"] not in ("update_available", "seaCommands"):
            return reply


RACE_SECONDS = 240
"""What a stop regression is given in all: its race, its cleanup and the close of its loop."""

RACE_PROCESS_SECONDS = RACE_SECONDS + 120
"""What the pytest process of a stop regression is given, from its start to its exit."""

RACE_PROCESS = "KISS_TUNNEL_STOP_RACE"
"""Set in the pytest process that a stop regression starts for its race."""

Race = Callable[[AsyncExitStack], Coroutine[Any, Any, None]]
"""A stop regression: it pushes its cleanups on the stack it is given."""


def _run_race(race: Race, errors: list[BaseException]) -> None:
    """Run *race* and the cleanups it pushed on a loop of this thread's own, then close the loop.

    The loop is in debug mode, as the one of a test case is.  What the
    race or a cleanup raises is in *errors* before the loop closes: the
    close gathers every task still there, and a shutdown that hangs
    keeps it from returning.
    """
    with asyncio.Runner(debug=True) as runner:
        try:
            runner.run(_with_cleanups(race))
        except BaseException as exc:  # raised again by the thread of the test
            errors.append(exc)


async def _with_cleanups(race: Race) -> None:
    """Run *race*, then the cleanups it pushed on its stack, the last one first."""
    async with AsyncExitStack() as cleanups:
        await race(cleanups)


class TestServerWithRelayTunnel(IsolatedAsyncioTestCase):
    """``RemoteAccessServer(tunnel_backend=create("kiss-relay"))``, from start to stop."""

    @pytest.fixture(autouse=True)
    def _fixtures(
        self,
        settings: None,
        tmp_path: Path,
        bin_dir: Path,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A ``kiss-relay`` on PATH, a remote password, a sign-in, and a server not started yet."""
        self.caplog = caplog
        self.monkeypatch = monkeypatch
        self.tmp_path = tmp_path
        self.client = _script(bin_dir, "kiss-relay", RELAY_CLIENT)
        self.url_file = tmp_path / "remote-url.json"
        save_config({"remote_password": PASSWORD})
        sign_in(web_server.machine_home())
        self.server = self._server(unroutable_base_url())

    def _server(
        self, ntfy_base_url: str, tunnel: KissRelayTunnel | None = None
    ) -> RemoteAccessServer:
        """A server, not started yet, with the message board at *ntfy_base_url* and *tunnel*."""
        return RemoteAccessServer(
            host="127.0.0.1",
            port=0,  # the bound port is recorded at the start: none is given up before it
            work_dir=str(self.tmp_path),
            use_tunnel=True,
            url_file=self.url_file,
            local_endpoint_file=self.tmp_path / "local-endpoint.json",
            ntfy_base_url=ntfy_base_url,
            scheduler=False,
            tunnel_backend=tunnel or create("kiss-relay"),
        )

    async def _start(self) -> None:
        """Start the server; it is stopped when the test ends."""
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    def _race(self, race: Race) -> None:
        """Run the stop regression *race* in a pytest process of its own, under two deadlines.

        The shutdown is one shielded task that outlives its caller's
        deadline (``stop_async``), and a loop that closes gathers it
        for as long as it waits for the lifecycle lock.  The close of
        the test runner's loop is under no deadline, so the race has a
        loop of its own, on a daemon thread that is given
        ``RACE_SECONDS`` for the race, its cleanup (:meth:`_ended`)
        and the close of that loop.  A shutdown that hangs fails its
        test then, and is left to the thread.

        That thread, its loop and the stop they wait for end only with
        their process, whose exit a worker of the loop's executor can
        hold up in turn.  So the process is one this test starts for
        the race: pytest, for this test alone, which ``RACE_PROCESS``
        tells to run the race.  It is killed with its group at
        ``RACE_PROCESS_SECONDS``, and a client it left running is
        ended by its tie to a daemon that is gone.
        """
        if RACE_PROCESS in os.environ:
            errors: list[BaseException] = []
            try:
                errors += run_workers([partial(_run_race, race, errors)], RACE_SECONDS)
            finally:
                for error in errors:  # also of a race whose loop did not close in time
                    raise error
            return
        test = f"{__file__}::{type(self).__name__}::{self._testMethodName}"
        env = source_pinned_env(**{RACE_PROCESS: "1"})
        env.pop("PYTEST_ADDOPTS", None)  # the options of this run are not that one's
        try:
            child = run_process_group(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", test],
                RACE_PROCESS_SECONDS,
                env=env,
            )
        except subprocess.TimeoutExpired as late:
            self.fail(f"{late}, and was killed:\n{late.output.decode(errors='replace')[-4000:]}")
        self.assertEqual(child.returncode, 0, child.stdout[-4000:] + child.stderr[-2000:])
        self.assertIn("1 passed", child.stdout)

    async def _ended(self, starting: asyncio.Future[None]) -> None:
        """Cleanup of a stop regression: the stop and *starting* end in a minute, or the test fails.

        A cleanup that only calls ``stop_async`` waits without a
        deadline for a shutdown that hangs, which is what these tests
        are for.  Here the tunnel is stopped first, on a thread of its
        own (that ends the wait a start may be in, whatever the loop's
        executor is busy with), and what has not ended at the deadline
        is cancelled and not awaited again: the cancelled start gives
        up the lifecycle lock its stop waits for.  The thread has the
        rest of the same minute to end.
        """
        deadline = time.monotonic() + 60
        ender = threading.Thread(target=self.server._stop_tunnel, daemon=True)
        ender.start()
        stopping = asyncio.ensure_future(self.server.stop_async())
        _, late = await asyncio.wait({stopping, starting}, timeout=60)
        for task in late:
            task.cancel()
        self.assertFalse(late, "the stop or the start it met had not ended a minute after the test")
        while ender.is_alive() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        self.assertFalse(ender.is_alive(), "the stop of the tunnel had not ended either")
        await stopping  # ended: this only tells what it raised

    async def _tick_until(self, condition: Callable[[], object]) -> None:
        """Run the watchdog's tunnel check until *condition* holds."""
        deadline = time.monotonic() + 20
        while True:
            await self.server._check_and_restart_tunnel()
            if condition():
                return
            assert time.monotonic() < deadline, "the watchdog did not get there"
            await asyncio.sleep(0.05)

    async def test_url_is_advertised_and_a_dead_client_restarted(self) -> None:
        """The relay URL is the advertised one; the watchdog replaces a client that died."""
        await self.server.start_async()
        try:
            self.assertEqual(_advertised(self.url_file), "https://t1.example.test")
            self.assertEqual(self.server._current_tunnel_url(), "https://t1.example.test")
            await self.server._check_and_restart_tunnel()
            self.assertEqual(len(_pids(self.client)), 1, "a running client was restarted")

            os.kill(_pids(self.client)[0], signal.SIGKILL)
            await self._tick_until(lambda: len(_pids(self.client)) > 1)
            latest = len(_pids(self.client))
            self.assertEqual(_advertised(self.url_file), f"https://t{latest}.example.test")
        finally:
            await self.server.stop_async()
        self.assertFalse(pid_alive(_pids(self.client)[-1]), "stop_async() left the client running")

    async def test_login_notice_is_posted_without_the_device_code(self) -> None:
        """A topic reader gets directions to the local log, never a code it can approve first."""
        ntfy = NtfyServerContext()
        self.addCleanup(ntfy.stop)
        self.server = self._server(ntfy.base_url)
        _script(self.client.parent, "kiss-relay", LOGIN_CLIENT)
        await self._start()
        (topic, notice, headers), (_, url, _) = ntfy.posts  # the URL follows the login
        self.assertEqual(topic, web_server._get_machine_topic())
        self.assertEqual(notice, web_server._ntfy_message(login_notice()))
        self.assertNotIn("WDJBMJHT", notice)
        self.assertNotIn("https://idp.example.test/activate", notice)
        self.assertEqual(headers["Title"], f"{web_server.PRODUCT_NAME} tunnel login")
        self.assertEqual(url, web_server._ntfy_message("https://jane.example.test"))
        # The log named is the one install.sh appends the daemon's stderr to, in this
        # test's own KISS_HOME; the user's home directory is written "~", not by its name.
        log = web_server.machine_home() / "kiss-web-stderr.log"
        with environ(HOME=str(self.tmp_path / "other")):  # the KISS home is not in it
            self.assertIn(f"kiss-web log ({log}, or the terminal", login_notice())
        with environ(HOME=str(self.tmp_path)):  # the KISS home is ~/.kiss
            self.assertIn("kiss-web log (~/.kiss/kiss-web-stderr.log, or", login_notice())

    async def test_login_goes_on_when_the_prompt_cannot_be_posted(self) -> None:
        """With ntfy out of reach the prompt is in the log only; the client is served as before."""
        _script(self.client.parent, "kiss-relay", LOGIN_CLIENT)
        await self._start()
        self.assertEqual(_advertised(self.url_file), "https://jane.example.test")
        self.assertIn(f"kiss-relay client: {LOGIN_PROMPT}", self.caplog.text)

    async def test_failed_restart_withdraws_the_url_and_backs_off(self) -> None:
        """A client that cannot come back: no advertised URL, and no retry before the backoff."""
        await self._start()
        Path(f"{self.client}.down").touch()
        os.kill(_pids(self.client)[0], signal.SIGKILL)
        await self._tick_until(lambda: _advertised(self.url_file) is None)
        starts = len(_pids(self.client))
        self.assertIn("Failed to restart tunnel (attempt 1); backing off 60s", self.caplog.text)
        await self.server._check_and_restart_tunnel()
        self.assertEqual(len(_pids(self.client)), starts, "restarted inside the backoff")

    async def _switch_while_published(self, at: CodeType) -> list[str | None]:
        """Ask for another tunnel while the check that restarted the client publishes its address.

        The watchdog's check is held as it enters *at* (a :class:`Pause`
        hook) with the restarted client's address in force; the request
        is what a Settings sheet's command makes.

        Returns:
            The tunnel URL of every write of the URL file from the request on.
        """
        backend = self.server._tunnel_backend
        assert backend is not None
        restarted = f"https://t{len(_pids(self.client)) + 1}.example.test"
        written: list[str | None] = []
        held = Pause(at, lambda local: self.server._active_url == restarted)
        writes = Pause(atomic_write_text.__code__, partial(_note_tunnel, self.url_file, written))
        with Pauses(held, writes):
            os.kill(_pids(self.client)[-1], signal.SIGKILL)
            await asyncio.to_thread(_wait_until, lambda: not backend.is_alive())
            self.server._start_tunnel_check()  # the watchdog's tick: the client is restarted
            self.assertTrue(await asyncio.to_thread(held.paused.wait, 30))
            written.clear()
            self.server._switch_tunnel_from_thread()
            held.release()
            check = self.server._tunnel_check_task
            assert check is not None
            await check
        return written

    async def test_switch_asked_for_while_a_url_is_published_has_it_told_to_nobody(self) -> None:
        """The address of a client that a switch is about to stop reaches no page, file or board.

        The watchdog restarted the client, and its check publishes the
        new address when a Settings sheet asks for another tunnel: as
        the check is about to write the URL file, as that write has
        the machine's own addresses and is about to name the tunnel's,
        and as the message board is asked for its last message.  The
        check went on to write, broadcast and post the address of the
        client that the switch then stopped.
        """
        ntfy = NtfyServerContext()
        self.addCleanup(ntfy.stop)
        self.server = self._server(ntfy.base_url)
        save_config({"tunnel_provider": "kiss-relay"})  # the tunnel a switch reads
        await self._start()
        host = f"127.0.0.1:{self.server.port}"
        page = await connect(f"ws://{host}/ws", origin=Origin(f"http://{host}"))
        self.addAsyncCleanup(page.close)
        await page.send(json.dumps({"type": "auth", "password": ""}))
        self.assertEqual((await _reply(page))["type"], "auth_ok")
        url = [f"https://t{n}.example.test" for n in range(8)]  # of the client's n-th start
        written = await self._switch_while_published(
            RemoteAccessServer._write_url_file_sync.__code__
        )
        told = [frame["url"] for frame in await _remote_urls(page, url[3])]
        self.assertNotIn(url[2], told + written)
        self.assertIn(self.server._local_url, told, "the address in force was not withdrawn")
        written = await self._switch_while_published(RemoteAccessServer._direct_url.__code__)
        self.assertNotIn(url[4], written)
        await self._switch_while_published(NtfyHandler.do_GET.__code__)
        posted = [message for _, message, _ in ntfy.posts]
        self.assertEqual(posted, [web_server._ntfy_message(url[n]) for n in (1, 3, 5, 7)])
        self.assertEqual(_advertised(self.url_file), url[7])

    async def test_cleared_password_stops_the_client(self) -> None:
        """Without a remote password there is no tunnel: the watchdog stops the client."""
        await self._start()
        save_config({"remote_password": ""})
        await self._tick_until(lambda: _advertised(self.url_file) is None)
        self.assertFalse(pid_alive(_pids(self.client)[0]))
        self.assertIn(
            "the remote password was cleared; stopping the kiss-relay tunnel", self.caplog.text
        )
        await self.server._check_and_restart_tunnel()  # nor does a later tick start one
        self.assertEqual(len(_pids(self.client)), 1)

    async def test_sign_out_stops_the_client(self) -> None:
        """With nobody signed in there is no tunnel: the watchdog stops the client."""
        await self._start()
        tunnel_backends.logout()  # as ``kiss-relay logout`` in a terminal
        await self._tick_until(lambda: _advertised(self.url_file) is None)
        self.assertFalse(pid_alive(_pids(self.client)[0]))
        self.assertIn("nobody is signed in (Settings > \"Access my machine", self.caplog.text)
        self.assertIn(
            "with the remote password); stopping the kiss-relay tunnel", self.caplog.text
        )
        await self.server._check_and_restart_tunnel()  # nor does a later tick start one
        self.assertEqual(len(_pids(self.client)), 1)
        sign_in(web_server.machine_home())  # signed in again, the next tick starts the tunnel
        await self._tick_until(lambda: _advertised(self.url_file) == "https://t2.example.test")

    async def test_detach_stops_the_client_for_good(self) -> None:
        """A daemon going down takes its client along, and starts no other afterwards."""
        await self._start()
        self.server._detach_tunnel()
        self.assertFalse(pid_alive(_pids(self.client)[0]))
        self.assertIsNone(self.server._start_tunnel())
        self.assertEqual(len(_pids(self.client)), 1)

    async def test_stop_during_a_restart_leaves_no_client(self) -> None:
        """A tunnel start still in flight when the server stops ends without a client."""
        await self._start()
        # A client that never announces: the stop, not its URL, ends the start.
        _script(self.client.parent, "kiss-relay", 'echo "$$" >> "$0.pids"\nexec sleep 300\n')
        with ThreadPoolExecutor(1) as pool:
            starting = pool.submit(self.server._start_tunnel)
            await asyncio.to_thread(_wait_until, lambda: len(_pids(self.client)) == 2)
            await asyncio.to_thread(self.server._stop_tunnel)
            self.assertIsNone(await asyncio.to_thread(starting.result))
        self.assertFalse(any(map(pid_alive, _pids(self.client))))

    def test_stop_ends_a_server_start_that_waits_for_its_tunnel(self) -> None:
        """A stop asked while the server's start waits for the client is not kept waiting by it.

        The start holds the lifecycle lock for as long as the client
        takes to announce its URL (minutes, and a quarter of an hour
        more for a sign-in), and the stop took that lock before it
        stopped the client.  The start is not cancelled here: it ends
        by itself, with nothing started.

        The loop is an embedder's, and its executor has one worker:
        the start's wait for the client must not hold the worker that
        the stop of the client needs (P201-10).
        """
        self._race(self._stop_while_the_start_waits_for_its_tunnel)

    async def _stop_while_the_start_waits_for_its_tunnel(self, cleanups: AsyncExitStack) -> None:
        """The race of the test above: the stop comes once the start's client runs."""
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        _script(self.client.parent, "kiss-relay", 'echo "$$" >> "$0.pids"\nexec sleep 300\n')
        starting = asyncio.ensure_future(self.server.start_async())
        cleanups.push_async_callback(self._ended, starting)
        async with asyncio.timeout(20):
            while len(_pids(self.client)) != 1:
                await asyncio.sleep(0.02)
        stopping = asyncio.ensure_future(self.server.stop_async())
        prompt, _ = await asyncio.wait({stopping}, timeout=20)
        if not prompt:  # the stop waits for the start: end the start's wait for it
            threading.Thread(target=self.server._stop_tunnel, daemon=True).start()
        async with asyncio.timeout(60):
            await stopping
            await starting
        self.assertTrue(prompt, "the stop waited for the tunnel the start was waiting for")
        self.assertFalse(pid_alive(_pids(self.client)[0]))
        self.assertIsNone(self.server._ws_server)
        self.assertFalse(self.url_file.exists())
        self.assertFalse((self.tmp_path / "local-endpoint.json").exists())

    def test_stop_ends_that_start_while_a_machine_is_being_enrolled(self) -> None:
        """Nor is that stop kept waiting by the enrolment of a machine that is being carried out.

        An enrolment waits up to a minute for the registry of machines.
        On the one worker of the loop's executor it kept the stop of
        the client in the queue behind it, and the server listening
        and advertised meanwhile (P201-5).
        """
        self._race(self._stop_while_a_machine_is_being_enrolled)

    async def _stop_while_a_machine_is_being_enrolled(self, cleanups: AsyncExitStack) -> None:
        """The race of the test above: the stop comes once the enrolment holds the one worker."""
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        _script(self.client.parent, "kiss-relay", 'echo "$$" >> "$0.pids"\nexec sleep 300\n')
        endpoint = self.tmp_path / "local-endpoint.json"
        with Pause(RemoteAccessServer._admit_enrolment.__code__, any_call) as enrolling:
            starting = asyncio.ensure_future(self.server.start_async())
            cleanups.push_async_callback(self._ended, starting)
            async with asyncio.timeout(20):
                while len(_pids(self.client)) != 1:
                    await asyncio.sleep(0.02)
            inbox = machine_inbox.inbox(web_server.machine_home())
            (inbox / f"{uuid.uuid4().hex}.request").write_bytes(b"no request")
            async with asyncio.timeout(20):
                while not enrolling.paused.is_set():
                    await asyncio.sleep(0.02)
            listener = self.server._ws_server
            stopping = asyncio.ensure_future(self.server.stop_async())
            try:
                deadline = time.monotonic() + 20
                while (listener.is_serving() or endpoint.exists()) and time.monotonic() < deadline:
                    await asyncio.sleep(0.05)
                served, advertised = listener.is_serving(), endpoint.exists()
            finally:
                enrolling.release()
            async with asyncio.timeout(60):
                await stopping
                await starting
        self.assertFalse(served, "the stop waited for the enrolment, still listening")
        self.assertFalse(advertised, "the stop waited for the enrolment, still advertised")
        self.assertFalse(pid_alive(_pids(self.client)[0]))

    def test_stop_ends_a_server_start_that_still_downloads_the_client(self) -> None:
        """Nor is a stop kept waiting by the download of a client the machine has none of yet.

        The relay answers only once the stop has ended.  The download
        goes on by itself, and the client it installs is not run.
        """
        _without_kiss_relay(os.defpath)  # skipped here, not in the process of the race
        self._race(self._stop_while_the_client_is_downloaded)

    async def _stop_while_the_client_is_downloaded(self, cleanups: AsyncExitStack) -> None:
        """The race of the test above: the stop comes once the relay was asked for the client."""
        relay = _Relay()
        self.addCleanup(relay.close)
        relay.publish(CLIENT_BINARY, CLIENT_DIGEST)
        relay.proceed.clear()
        self.monkeypatch.setenv("PATH", _without_kiss_relay(os.defpath))
        self.server = self._server(unroutable_base_url(), KissRelayTunnel(relay.url))
        starting = asyncio.ensure_future(self.server.start_async())
        cleanups.push_async_callback(self._ended, starting)
        try:
            await asyncio.to_thread(_wait_until, lambda: relay.requested)
            stopping = asyncio.ensure_future(self.server.stop_async())
            prompt, _ = await asyncio.wait({stopping}, timeout=10)
        finally:
            relay.proceed.set()
        async with asyncio.timeout(60):
            await stopping
            await starting
        self.assertTrue(prompt, "the stop waited for the download of the tunnel's client")
        installed = web_server.machine_home() / "bin" / "kiss-relay"
        await asyncio.to_thread(_wait_until, installed.is_file)
        self.assertEqual(_pids(installed), [])
        self.assertIsNone(self.server._ws_server)
        self.assertFalse(self.url_file.exists())

    def test_stop_asked_before_the_start_ran_its_client_has_none_run(self) -> None:
        """A stop that found no client to end is not missed by the start that then runs one.

        The server's start is held where it waits for its turn at the
        tunnel (the starts of one tunnel run one after another), past
        its own look for a stop.  The stop comes then.
        """
        self._race(self._stop_before_the_start_ran_its_client)

    async def _stop_before_the_start_ran_its_client(self, cleanups: AsyncExitStack) -> None:
        """The race of the test above: the stop comes while the start waits for its turn."""
        _script(self.client.parent, "kiss-relay", 'echo "$$" >> "$0.pids"\nexec sleep 300\n')
        backend = self.server._tunnel_backend
        assert isinstance(backend, KissRelayTunnel)
        with backend._starting:
            starting = asyncio.ensure_future(self.server.start_async())
            cleanups.push_async_callback(self._ended, starting)
            await asyncio.to_thread(_wait_until, _in_a_tunnel_start)
            stopping = asyncio.ensure_future(self.server.stop_async())
            await asyncio.to_thread(_wait_until, lambda: backend._stops)
        prompt, _ = await asyncio.wait({stopping}, timeout=10)
        async with asyncio.timeout(60):
            if not prompt:  # the start ran a client and waits for it: end that wait
                await asyncio.to_thread(self.server._stop_tunnel)
            await stopping
            await starting
        self.assertTrue(prompt, "the stop waited for a client run after it")
        self.assertEqual(_pids(self.client), [])

    async def test_cloudflared_of_an_earlier_daemon_is_not_adopted(self) -> None:
        """A cloudflared left running for adoption is terminated: the relay is the tunnel."""
        fake = install_fake_cloudflared(self.client.parent, "import time; time.sleep(300)\n")
        cloudflared = subprocess.Popen([str(fake)], start_new_session=True)
        self.addCleanup(cloudflared.wait)
        self.addCleanup(cloudflared.kill)
        web_server._save_cloudflared_pidfile(cloudflared.pid, find_free_port(), None)
        await self._start()
        self.assertIsNotNone(await asyncio.to_thread(cloudflared.wait, 10))
        self.assertIsNone(self.server._tunnel_adopted_pid)
        self.assertEqual(_advertised(self.url_file), "https://t1.example.test")
        self.assertIn(
            "the tunnel provider is kiss-relay; terminating the cloudflared tunnel",
            self.caplog.text,
        )

    async def test_relayed_visitor_needs_the_password(self) -> None:
        """What the relay's client or Funnel hands over is a visitor, not this machine's browser.

        Both connect from loopback, with the public name as ``Host`` and
        the visitor's address in ``X-Forwarded-For``.
        """
        await self._start()
        for marks in (
            {"X-Forwarded-Host": "t1.example.test", "X-Forwarded-Proto": "https"},
            {"Tailscale-Funnel-Request": "?1"},
        ):
            async with connect(
                "ws://t1.example.test/ws",
                host="127.0.0.1",
                port=self.server.port,
                origin=Origin("https://t1.example.test"),
                additional_headers={"X-Forwarded-For": "203.0.113.9", **marks},
            ) as ws:
                assert ws.request is not None
                self.assertEqual(ws.request.headers["Host"], "t1.example.test")
                await ws.send(json.dumps({"type": "auth", "password": ""}))
                self.assertEqual((await _reply(ws))["type"], "auth_required", marks)
                await ws.send(json.dumps({"type": "auth", "password": PASSWORD}))
                self.assertEqual((await _reply(ws))["type"], "auth_ok", marks)


# --- the Settings sheet's "Access my machine from the Internet" subpanel -----

QUICK_URL = "https://quick.trycloudflare.com"
QUICK_TUNNEL = f"""\
import sys, time
from pathlib import Path
Path(sys.argv[0]).with_name("cloudflared.args").write_text("\\n".join(sys.argv[1:]))
named = "--token" in sys.argv
sys.stderr.write("INF Registered tunnel connection connIndex=0\\n" if named else "{QUICK_URL}\\n")
sys.stderr.flush()
time.sleep(300)
"""
"""A ``cloudflared`` whose tunnel is up at once: a quick one as :data:`QUICK_URL`, a named
one (``run --token``) as registered.  It records its arguments in ``cloudflared.args``."""

EVERY_RUN = """\
import sys
from pathlib import Path
with Path(sys.argv[0]).with_name("cloudflared.runs").open("a") as runs:
    runs.write(" ".join(sys.argv[1:]) + "\\n")
"""
"""What a ``cloudflared`` does first to keep every run, not the last: a line of
``cloudflared.runs`` with the run's arguments."""

SLOW_TUNNEL = """\
import sys, time
from pathlib import Path
go, deadline = Path(sys.argv[0]).with_name("cloudflared.go"), time.monotonic() + 60
while not go.exists():
    if time.monotonic() > deadline:
        sys.exit("never told to come up")
    time.sleep(0.05)
sys.stderr.write("https://slow.trycloudflare.com\\n")
sys.stderr.flush()
time.sleep(300)
"""
"""A ``cloudflared`` whose quick tunnel comes up only once ``cloudflared.go`` exists beside it
(and never, after a minute without it)."""

FUNNEL_URL = "https://mybox.tail1234.ts.net"
"""The address of the :data:`FUNNEL`."""

SETTINGS_CLIENT = f"""\
echo "$$" >> "$0.pids"
printf '%s\\n' "$@" > "$0.args"
command=$1
shift
while [ $# -gt 1 ]; do
    case $1 in
        -state-dir) state=$2 ;;
        -relay) relay=$2 ;;
        -name) name=$2 ;;
    esac
    shift 2
done
if [ "$command" = client ]; then
    if [ -e "$state/credentials.json" ] && [ ! -e "$0.expired" ]; then
        granted=$(sed -n 's/.*"name": "\\([^"]*\\)".*/\\1/p' "$state/credentials.json")
        echo "kiss-relay: ready https://$granted.example.test" >&2
    else
        echo "{LOGIN_PROMPT}" >&2
    fi
    exec sleep 300
fi
if [ -e "$0.refuse" ]; then
    echo "kiss-relay: start login: name \\"$name\\" is reserved" >&2
    exit 1
fi
[ -e "$0.late" ] && trap 'approved=1; touch "$0.late.$$"' TERM
[ -e "$0.silent" ] || echo "{LOGIN_PROMPT}" >&2
while [ ! -e "$0.approve" ] && [ -z "$approved" ]; do sleep 0.05; done
granted=${{name:-jane}}
[ -e "$0.grant" ] && granted=$(cat "$0.grant")
mkdir -p "$state"
printf '{{"relay": "%s", "name": "%s", "requested": "%s", "email": "jane@example.test", %s}}\\n' \\
    "$relay" "$granted" "$name" '"token": "tenant-token"' > "$state/credentials.json"
echo "kiss-relay: logged in as jane@example.test, tenant $granted" >&2
"""
"""A ``kiss-relay`` with the ``login`` and ``client`` commands of the real one.

``login`` prints the prompt (not while ``<script>.silent`` exists), waits
until ``<script>.approve`` exists and saves the credentials of
``jane@example.test`` under the name asked for (``jane`` when none is, the
content of ``<script>.grant`` when that exists); while ``<script>.refuse``
exists it fails as the relay refuses a reserved name, and one started while
``<script>.late`` exists takes being stopped for the approval (its user
approved it at that very moment) and leaves ``<script>.late.<pid>``.
``client`` is ready at once under the saved name; without saved
credentials, or with ones the relay no longer accepts (while
``<script>.expired`` exists), it prints the prompt and waits for a login of
its own.
"""


async def _frame(ws: Any, kind: str) -> dict[str, Any]:
    """The daemon's next frame of type *kind*."""
    async with asyncio.timeout(30):
        while True:
            frame = dict(json.loads(await ws.recv()))
            if frame["type"] == kind:
                return frame


async def _ask(ws: Any, command: str, **fields: Any) -> dict[str, Any]:
    """Send the settings command *command* with *fields*; return the daemon's reply to it."""
    await ws.send(json.dumps({"type": command, **fields}))
    return await _frame(ws, "tunnelLogin" if command == "startTunnelLogin" else "tunnelStatus")


def _note_tunnel(url_file: Path, written: list[str | None], local: dict[str, Any]) -> bool:
    """Note the tunnel URL a write of *url_file* names: a ``Pause`` *matching* that holds none."""
    if local["target"] == url_file:
        written.append(json.loads(local["content"]).get("tunnel"))
    return False


async def _remote_urls(ws: Any, url: str) -> list[dict[str, Any]]:
    """The ``remote_url`` frames the daemon broadcasts, up to the one that announces *url*.

    Within 30 seconds in all, however many other frames come meanwhile.
    """
    frames: list[dict[str, Any]] = []
    async with asyncio.timeout(30):
        while not frames or frames[-1]["url"] != url:
            frames.append(await _frame(ws, "remote_url"))
    return frames


async def _ask_for_switch(
    ws: Any, url: str, command: str, /, **fields: Any
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Send *command*, which replaces the tunnel; return its reply and the ``remote_url`` frames.

    The reply is the frame :func:`_ask` would return for *command*.

    The frames are the ones broadcast up to the one that announces *url*
    (positional only: a command has a ``url`` field of its own).
    The reply comes from the worker thread that asked for the switch, the
    broadcasts from the event loop that makes it: a thread kept waiting
    answers after the old address was withdrawn, or after the new tunnel
    is up.  So the frames of both kinds are kept as they come, whichever
    is first (:func:`_ask` would drop a broadcast that precedes the reply).
    """
    await ws.send(json.dumps({"type": command, **fields}))
    kind = "tunnelLogin" if command == "startTunnelLogin" else "tunnelStatus"
    reply: dict[str, Any] | None = None
    urls: list[dict[str, Any]] = []
    async with asyncio.timeout(30):
        while reply is None or not urls or urls[-1]["url"] != url:
            frame = dict(json.loads(await ws.recv()))
            if frame["type"] == kind and reply is None:
                reply = frame
            elif frame["type"] == "remote_url":
                urls.append(frame)
    return reply, urls


CARD_OPACITIES_JS = """
(card) => {
  window.cardOpacities = new Promise((resolve) => {
    const seen = [];
    const frame = () => {
      const node = document.querySelector(card);
      if (node) seen.push(parseFloat(getComputedStyle(node).opacity));
      if (seen.at(-1) === 1) resolve(seen);
      else requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  });
}
"""
"""Keep in ``window.cardOpacities`` the opacity of *card* in each frame, from its first to full."""


class TestTunnelSettings(IsolatedAsyncioTestCase):
    """The Settings sheet's tunnel commands, sent by a page to a running server."""

    SERVER: type[RemoteAccessServer] = RemoteAccessServer
    """The daemon the commands are sent to: here the one that serves one user."""

    @pytest.fixture(autouse=True)
    def _fixtures(
        self,
        settings: None,
        kiss_home: Path,
        tmp_path: Path,
        bin_dir: Path,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A ``kiss-relay``, ``tailscale`` and ``cloudflared`` on PATH, and a remote password."""
        caplog.set_level(logging.INFO)
        self.caplog = caplog
        self.monkeypatch = monkeypatch
        self.home = kiss_home
        self.tmp_path = tmp_path
        self.bin_dir = bin_dir
        self.relay = _script(bin_dir, "kiss-relay", SETTINGS_CLIENT)
        _script(bin_dir, "tailscale", FUNNEL)
        install_fake_cloudflared(bin_dir, QUICK_TUNNEL)
        self.url_file = tmp_path / "remote-url.json"
        save_config({"remote_password": PASSWORD})

    def _server(self, use_tunnel: bool = True) -> RemoteAccessServer:
        """A server on the settings as they are, not started yet; stopped when the test ends.

        Built as ``kiss-web`` builds its own: with the named tunnel and
        the provider that the settings name at that moment.
        """
        token, url = web_server._resolve_tunnel_settings()
        self.server = self.SERVER(
            host="127.0.0.1",
            port=0,  # the bound port is recorded at the start: none is given up before it
            work_dir=str(self.tmp_path),
            use_tunnel=use_tunnel,
            url_file=self.url_file,
            local_endpoint_file=self.tmp_path / "local-endpoint.json",
            ntfy_base_url=unroutable_base_url(),
            scheduler=False,
            tunnel_token=token,
            tunnel_url=url,
            tunnel_backend=web_server._configured_tunnel_backend(),
        )
        self.addAsyncCleanup(self.server.stop_async)
        return self.server

    async def _page(self) -> Any:
        """A page of the server in a browser on its machine; closed when the test ends."""
        origin = f"http://127.0.0.1:{self.server.port}"
        page = await connect(f"ws://127.0.0.1:{self.server.port}/ws", origin=Origin(origin))
        self.addAsyncCleanup(page.close)
        await page.send(json.dumps({"type": "auth", "password": ""}))
        self.assertEqual((await _reply(page))["type"], "auth_ok")
        return page

    async def _start(self, use_tunnel: bool = True) -> Any:
        """Start a server and return a page of it."""
        await self._server(use_tunnel).start_async()
        return await self._page()

    async def _signed_in(self, page: Any, owner: str) -> None:
        """What *page* is told once *owner* signed the machine in: nothing, where one user works."""

    async def _signed_out(self, page: Any) -> dict[str, Any]:
        """The ``tunnelStatus`` that answers the ``tunnelLogout`` of *page*."""
        return await _frame(page, "tunnelStatus")

    async def test_modes_are_listed_and_the_picked_one_replaces_the_tunnel(self) -> None:
        """Picking a mode stops the tunnel that runs, starts the picked one and changes the URL."""
        sign_in(self.home)
        page = await self._start()
        status = await _ask(page, "getTunnelStatus")
        modes = status["modes"]
        self.assertEqual(
            [(mode["id"], mode["label"]) for mode in modes],
            [
                ("cloudflare", "Free Cloudflare tunnel"),
                ("cloudflare-named", "Cloudflare tunnel"),
                ("tailscale", "Tailscale Funnel"),
                ("kiss-relay", "KISS tunnel server"),
            ],
        )
        self.assertEqual([mode.get("token", False) for mode in modes], [False, True, False, False])
        self.assertEqual([mode.get("server", False) for mode in modes], [False, False, False, True])
        self.assertEqual([mode.get("unavailable", "") for mode in modes], [""] * 4)
        self.assertEqual(
            (status["mode"], status["url"], status["locked"]), ("cloudflare", QUICK_URL, "")
        )
        self.assertEqual(
            (status["server"], status["name"], status["account"], status["provider"]),
            (DEFAULT_RELAY_URL, "box", "owner@example.com", "google"),
        )
        self.assertEqual(status["providers"], ["google", "okta"])
        self.assertEqual((status["login"], status["loginError"]), ("", ""))
        self.assertEqual(
            (status["signInRequired"], status["tokenSet"], status["tunnelUrl"]), (False, False, "")
        )
        # A status repeats the number its command carried, 0 for none: the
        # sheet tells the answer to its poll's question from a status that
        # was on its way before (that of a Cancel, say).
        self.assertEqual(status["generation"], 0)
        for command in ("getTunnelStatus", "cancelTunnelLogin"):
            await page.send(json.dumps({"type": command, "generation": 7}))
            self.assertEqual((await _frame(page, "tunnelStatus"))["generation"], 7, command)
        cloudflared = self.server._tunnel_proc
        assert cloudflared is not None

        status, urls = await _ask_for_switch(page, FUNNEL_URL, "setTunnelMode", mode="tailscale")
        # The tunnel that is being replaced is no address of the machine any more: the
        # reply names none, or the new tunnel's when that was up before the reply was made.
        self.assertEqual((status["mode"], status.get("error")), ("tailscale", None))
        self.assertIn(status["url"], ("", FUNNEL_URL))
        # The address that stopped working is withdrawn before the new tunnel is up.
        *withdrawn, funnel_up = urls
        self.assertIn(self.server._local_url, [frame["url"] for frame in withdrawn])
        # The URLs follow the mode: Funnel's address stays the same and is shown itself once
        # it is up; cloudflared's changes and is found on the ntfy topic's page.
        self.assertTrue(all("ntfyUrl" in frame for frame in withdrawn), withdrawn)
        self.assertNotIn("ntfyUrl", funnel_up)
        self.assertIsNotNone(cloudflared.poll(), "cloudflared was left running")
        self.assertEqual(_advertised(self.url_file), FUNNEL_URL)
        self.assertEqual(load_config()["tunnel_provider"], "tailscale")
        self.assertIn("The tunnel's settings changed; switching to tailscale", self.caplog.text)

        funnel = self.server._tunnel_backend
        assert funnel is not None
        for mode, error in (
            ("cloudflare-named", "Enter the tunnel's token first."),
            ("ngrok", "Unknown tunneling mode: ngrok"),
            ("tailscale", None),  # in force already: nothing to restart
        ):
            status = await _ask(page, "setTunnelMode", mode=mode)
            self.assertEqual(
                (status["mode"], status["url"], status.get("error")),
                ("tailscale", FUNNEL_URL, error),
            )
        self.assertFalse(self.server._tunnel_switch_wanted)
        self.assertIs(self.server._tunnel_backend, funnel)

        (self.bin_dir / "tailscale").unlink()
        with environ(PATH=str(self.bin_dir)):  # a machine without tailscale
            status = await _ask(page, "setTunnelMode", mode="tailscale")
        self.assertEqual(status["modes"][2]["unavailable"], "tailscale is not installed")
        self.assertEqual(status["error"], "Tailscale Funnel: tailscale is not installed")

        # The user's own Cloudflare tunnel: its token is stored, run, and told to no page.
        named_url, args = "https://mybox.example.test", self.bin_dir / "cloudflared.args"
        own = {"mode": "cloudflare-named", "token": "CF-TOKEN-1", "url": "mybox.example.test"}
        status, _ = await _ask_for_switch(page, named_url, "setTunnelMode", **own)
        self.assertEqual((status["mode"], status.get("error")), ("cloudflare-named", None))
        self.assertFalse(funnel.is_alive(), "the funnel was left running")
        self.assertIsNone(self.server._tunnel_backend)
        self.assertIn("--token\nCF-TOKEN-1", args.read_text())
        status = await _ask(page, "getTunnelStatus")
        self.assertEqual(
            (status["url"], status["tokenSet"], status["tunnelUrl"]), (named_url, True, named_url)
        )
        self.assertNotIn("CF-TOKEN-1", json.dumps(status))
        await page.send(json.dumps({"type": "getConfig"}))
        self.assertNotIn("CF-TOKEN-1", json.dumps(await _frame(page, "configData")))
        named = self.server._tunnel_proc
        assert named is not None
        await _ask(page, "setTunnelMode", **own)  # in force already: nothing to restart
        self.assertFalse(self.server._tunnel_switch_wanted)
        self.assertIs(self.server._tunnel_proc, named)
        await _ask_for_switch(  # another address is another tunnel
            page, "https://b.example.test", "setTunnelMode",
            mode="cloudflare-named", url="https://b.example.test",
        )
        self.assertIsNotNone(named.poll(), "the tunnel of the old address was left running")

        # The free tunnel again: the token stays stored and runs no tunnel.
        status, urls = await _ask_for_switch(page, QUICK_URL, "setTunnelMode", mode="cloudflare")
        self.assertEqual((status["mode"], status.get("error")), ("cloudflare", None))
        quick_up = urls[-1]
        self.assertEqual(quick_up["ntfyUrl"], web_server._get_ntfy_url(self.server._ntfy_base_url))
        self.assertNotIn("--token", args.read_text())
        self.assertEqual(load_config()["tunnel_token"], "CF-TOKEN-1")
        self.assertEqual(_advertised(self.url_file), QUICK_URL)

    async def test_tunnel_runs_only_while_somebody_is_signed_in(self) -> None:
        """The watchdog stops cloudflared once the sign-in is gone and starts it when it is back."""
        sign_in(self.home)
        page = await self._start()
        cloudflared = self.server._tunnel_proc
        assert cloudflared is not None
        tunnel_backends.logout()  # as ``kiss-relay logout`` in a terminal
        await self.server._check_and_restart_tunnel()
        self.assertIsNotNone(cloudflared.poll(), "cloudflared was left running")
        self.assertIsNone(_advertised(self.url_file))
        self.assertIn(
            "with the remote password); terminating the live cloudflared tunnel", self.caplog.text
        )
        status = await _ask(page, "getTunnelStatus")
        self.assertEqual((status["url"], status["signInRequired"]), ("", True))
        await self.server._check_and_restart_tunnel()  # nor does a later tick start one
        self.assertIsNone(self.server._tunnel_proc)
        sign_in(self.home)
        await self.server._check_and_restart_tunnel()
        self.assertEqual(_advertised(self.url_file), QUICK_URL)

    async def test_free_tunnel_runs_on_the_password_alone_once_its_owner_chooses_it(self) -> None:
        """Signed out, the owner's choice starts the free tunnel; taking it back stops it."""

        async def tick() -> None:
            """A watchdog tick, once the check that a command asked for has ended.

            The daemon runs one check at a time; a tick made by hand must not overlap it.
            """
            asked = self.server._tunnel_check_task
            if asked is not None:
                await asked
            await self.server._check_and_restart_tunnel()

        page = await self._start()
        status = await _ask(page, "getTunnelStatus")
        self.assertEqual(
            (status["url"], status["signInRequired"], status["passwordOnly"]), ("", True, False)
        )
        self.assertIsNone(self.server._tunnel_proc)
        # The choice, as the sheet's button makes it: it names the free tunnel.
        status, _ = await _ask_for_switch(
            page, QUICK_URL, "setTunnelMode", mode="cloudflare", passwordOnly=True
        )
        self.assertEqual(
            (status["mode"], status.get("error"), status["signInRequired"], status["passwordOnly"]),
            ("cloudflare", None, True, True),
        )
        self.assertEqual(_advertised(self.url_file), QUICK_URL)
        cloudflared = self.server._tunnel_proc
        assert cloudflared is not None
        await tick()  # it leaves the tunnel running
        self.assertIsNone(cloudflared.poll())
        status = await _ask(page, "getTunnelStatus")
        self.assertEqual((status["url"], status["account"]), (QUICK_URL, ""))
        # No other mode is to be had without a sign-in, and a refusal changes nothing.
        status = await _ask(page, "setTunnelMode", mode="tailscale")
        self.assertEqual((status["error"], status["passwordOnly"]), ("Sign in first.", True))
        status = await _ask(page, "setTunnelMode", mode="kiss-relay", passwordOnly=True)
        self.assertEqual(
            status["error"], "Only the free Cloudflare tunnel runs without a sign-in."
        )
        # Not a true ``passwordOnly``: the mode is asked for as by anybody who is signed out.
        status = await _ask(page, "setTunnelMode", mode="kiss-relay", passwordOnly="yes")
        self.assertEqual(status["error"], "Sign in first.")
        self.assertIsNone(cloudflared.poll())
        self.assertEqual(_advertised(self.url_file), QUICK_URL)

        # "Stop", the sheet's sign-out: the choice is taken back, and the tunnel with it.
        # Nobody was signed in, so the machine keeps the owner it had, none: no page is
        # told of another, and the answer is all there is (not ``_signed_out``).
        status = await _ask(page, "tunnelLogout")
        self.assertEqual(
            (status["url"], status["signInRequired"], status["passwordOnly"]), ("", True, False)
        )
        self.assertNotIn("error", status)
        await asyncio.to_thread(_wait_until, lambda: _advertised(self.url_file) is None)
        self.assertIsNotNone(await asyncio.to_thread(cloudflared.wait, 10))
        self.assertEqual(load_config()["remote_password"], PASSWORD)
        await tick()  # nor does a later one start a tunnel
        self.assertIsNone(self.server._tunnel_proc)

        # The sheet's button names the password in its box, which it saved first.  A save
        # that failed left another one stored: the tunnel is not turned on to be reached
        # with that one, and is with the one that is stored.
        chosen = {"mode": "cloudflare", "passwordOnly": True}
        status = await _ask(page, "setTunnelMode", **chosen, remotePassword="typed, not saved")
        self.assertEqual(status["error"], NOT_SAVED)
        self.assertEqual((status["url"], status["passwordOnly"]), ("", False))
        self.assertIs(load_config()["tunnel_password_only"], False)
        await tick()
        self.assertIsNone(self.server._tunnel_proc)
        status, _ = await _ask_for_switch(
            page, QUICK_URL, "setTunnelMode", **chosen, remotePassword=PASSWORD
        )
        self.assertEqual((status.get("error"), status["passwordOnly"]), (None, True))
        self.assertEqual(_advertised(self.url_file), QUICK_URL)
        cloudflared = self.server._tunnel_proc
        assert cloudflared is not None
        status = await _ask(page, "tunnelLogout")
        self.assertEqual((status["url"], status["passwordOnly"]), ("", False))
        await asyncio.to_thread(_wait_until, lambda: _advertised(self.url_file) is None)
        self.assertIsNotNone(await asyncio.to_thread(cloudflared.wait, 10))
        await tick()
        self.assertIsNone(self.server._tunnel_proc)

        # Without a remote password the choice runs no tunnel, and does once there is one.
        save_config({"remote_password": ""})
        status = await _ask(page, "setTunnelMode", mode="cloudflare", passwordOnly=True)
        self.assertEqual((status.get("error"), status["passwordOnly"]), (None, True))
        await tick()
        self.assertIsNone(self.server._tunnel_proc)
        save_config({"remote_password": PASSWORD})
        await tick()
        self.assertEqual(_advertised(self.url_file), QUICK_URL)

    async def test_sign_in_starts_the_tunnel_and_sign_out_stops_it(self) -> None:
        """Signed out, the daemon runs no tunnel; the approved sign-in starts the mode's one."""
        orphan = subprocess.Popen(  # left by a daemon of before the sign-in was needed
            [str(self.bin_dir / "cloudflared")], start_new_session=True, stderr=subprocess.DEVNULL
        )
        self.addCleanup(orphan.wait)
        self.addCleanup(orphan.kill)
        web_server._save_cloudflared_pidfile(orphan.pid, find_free_port(), None)
        (self.home / "relay").mkdir()  # a credentials file that holds no login is nobody's
        (self.home / "relay" / "credentials.json").write_text("[]")
        page = await self._start()
        self.assertIsNotNone(await asyncio.to_thread(orphan.wait, 10))
        self.assertIn(
            'nobody is signed in (Settings > "Access my machine from the Internet" signs in'
            " with Google or Okta, or turns the free Cloudflare tunnel on with the remote"
            " password); refusing to start the tunnel.  The machine is reachable on this"
            " network only until one or the other is done.",
            self.caplog.text,
        )
        status = await _ask(page, "setTunnelMode", mode="tailscale")
        self.assertEqual(
            (status["mode"], status["url"], status["error"]), ("cloudflare", "", "Sign in first.")
        )
        self.assertEqual((status["account"], status["signInRequired"]), ("", True))
        await self.server._check_and_restart_tunnel()  # no tick starts a tunnel for nobody
        self.assertIsNone(self.server._tunnel_proc)
        self.assertIsNone(_advertised(self.url_file))

        asked = {"provider": "okta", "server": "https://relay.example.test/", "name": "mybox"}
        prompt = await _ask(page, "startTunnelLogin", **asked)
        self.assertEqual(
            prompt,
            {
                "type": "tunnelLogin",
                "url": "https://idp.example.test/activate",
                "code": "WDJBMJHT",
                "completeUrl": "https://idp.example.test/activate?user_code=WDJBMJHT",
                "generation": 0,
            },
        )
        self.assertEqual(
            _args(self.relay),
            ["login", "-relay", "https://relay.example.test", "-provider", "okta"]
            + ["-state-dir", str(self.home / "relay"), "-name", "mybox"],
        )
        self.assertNotIn("WDJBMJHT", self.caplog.text)  # the code is no log's business
        status = await _ask(page, "getTunnelStatus")
        self.assertEqual(
            (status["mode"], status["login"], status["account"]), ("cloudflare", "pending", "")
        )
        # The same request again is answered by the login that waits, not by a
        # second one, and repeats its own number: the sheet drops a replaced one's.
        again = await _ask(page, "startTunnelLogin", **asked, generation=3)
        self.assertEqual(again, {**prompt, "generation": 3})
        self.assertEqual(len(_pids(self.relay)), 1)

        # The sign-in picks no mode: the one in force, the free tunnel, starts.
        Path(f"{self.relay}.approve").touch()
        # The machine has an owner now, before the tunnel is replaced.
        await self._signed_in(page, "jane@example.test")
        await _remote_urls(page, QUICK_URL)
        status = await _ask(page, "getTunnelStatus")
        self.assertEqual(
            (status["mode"], status["url"], status["login"], status["loginError"]),
            ("cloudflare", QUICK_URL, "", ""),
        )
        self.assertEqual(
            (status["server"], status["name"], status["account"], status["provider"]),
            ("https://relay.example.test", "mybox", "jane@example.test", "okta"),
        )
        self.assertFalse(status["signInRequired"])
        config = load_config()
        self.assertEqual(
            [config.get(key) for key in ("tunnel_provider", "kiss_relay_url", "kiss_relay_name")],
            [None, "https://relay.example.test", "mybox"],
        )
        self.assertEqual(config["kiss_relay_login_provider"], "okta")
        self.assertEqual(_advertised(self.url_file), QUICK_URL)

        # The sign-in stays, with its tunnel, while another one waits for its user and
        # when that one is cancelled on its card: only a login that still waits is abandoned.
        Path(f"{self.relay}.approve").unlink()
        await _ask(page, "startTunnelLogin", **{**asked, "name": "otherbox"})
        # A sign-in asked right after a Cancel starts once the cancel is done: the
        # cancel never reaches the sign-in that replaced the one cancelled.
        started = threading.Event()
        cancel = Pause(RemoteAccessServer._cancel_tunnel_login.__code__, any_call)
        with Pauses(
            cancel, Pause(RemoteAccessServer._start_tunnel_login.__code__, partial(noted, started)),
        ):
            await page.send(json.dumps({"type": "cancelTunnelLogin"}))
            self.assertTrue(await asyncio.to_thread(cancel.paused.wait, 30))
            await page.send(json.dumps({"type": "startTunnelLogin", **asked, "name": "thirdbox"}))
            self.assertFalse(
                await asyncio.to_thread(started.wait, 1.0), "started before the cancel",
            )
            cancel.release()
            self.assertEqual((await _frame(page, "tunnelStatus"))["login"], "")
            await _frame(page, "tunnelLogin")
        self.assertTrue(started.is_set())
        self.assertEqual((await _ask(page, "getTunnelStatus"))["login"], "pending")
        self.assertEqual(tunnel_backends.account(), "jane@example.test")
        status = await _ask(page, "cancelTunnelLogin")
        self.assertEqual(
            (status["login"], status["account"], status["url"]),
            ("", "jane@example.test", QUICK_URL),
        )
        self.assertEqual(load_config()["kiss_relay_name"], "mybox")
        Path(f"{self.relay}.approve").touch()

        # Signed in, the tunnel server's own tunnel is one pick away.
        cloudflared = self.server._tunnel_proc
        assert cloudflared is not None
        status, _ = await _ask_for_switch(
            page, "https://mybox.example.test", "setTunnelMode", mode="kiss-relay"
        )
        self.assertEqual((status["mode"], status.get("error")), ("kiss-relay", None))
        self.assertIsNotNone(cloudflared.poll(), "cloudflared was left running")

        # A new sign-in restarts the client, which the server stopped accepting.
        client = _pids(self.relay)[-1]
        Path(f"{self.relay}.grant").write_text("mybox-2")  # the name asked for is taken
        await _ask_for_switch(  # approved at once: the new address may precede the reply
            page, "https://mybox-2.example.test",
            "startTunnelLogin", provider="google", server="https://relay.example.test",
        )
        # The old client is stopped as the switch is asked for, on a thread of its own:
        # it is dead by now, and reaped (until then its pid still answers) a moment later.
        await asyncio.to_thread(_wait_until, lambda: not pid_alive(client))
        self.assertEqual(load_config()["kiss_relay_name"], "mybox-2")
        status = await _ask(page, "getTunnelStatus")
        self.assertEqual((status["name"], status["provider"]), ("mybox-2", "google"))

        # Signing out stops the tunnel at once; the password stays, for the devices on the LAN.
        client = _pids(self.relay)[-1]
        await page.send(json.dumps({"type": "tunnelLogout"}))
        # Nobody owns the machine any more, and the sheet is answered.
        status = await self._signed_out(page)
        self.assertEqual(
            (status["account"], status["provider"], status["url"], status["signInRequired"]),
            ("", "", "", True),
        )
        self.assertNotIn("error", status)
        await asyncio.to_thread(_wait_until, lambda: _advertised(self.url_file) is None)
        await asyncio.to_thread(_wait_until, lambda: not pid_alive(client))
        self.assertEqual(list((self.home / "relay").iterdir()), [])
        config = load_config()
        self.assertEqual(config["remote_password"], PASSWORD)
        self.assertEqual(config["tunnel_provider"], "kiss-relay")
        await self.server._check_and_restart_tunnel()
        self.assertEqual(_pids(self.relay)[-1], client, "a client was run for nobody")

    async def _refused(self, page: Any, **fields: str) -> str:
        """Why the daemon started no sign-in for *fields* (with Google, unless they say)."""
        reply = await _ask(page, "startTunnelLogin", **{"provider": "google", **fields})
        self.assertEqual(set(reply), {"type", "error", "generation"})
        return str(reply["error"])

    async def _settled(self, page: Any) -> dict[str, Any]:
        """The tunnel status once no sign-in waits for its user any more."""
        async with asyncio.timeout(30):
            while (status := await _ask(page, "getTunnelStatus"))["login"]:
                await asyncio.sleep(0.05)
        return status

    async def test_sign_in_that_fails_changes_nothing(self) -> None:
        """Every way a sign-in can fail is told to the page; nobody is signed in by it."""
        page = await self._start()
        self.assertEqual(
            await self._refused(page, provider="github"), "Unknown sign-in provider: github"
        )
        self.assertEqual(_pids(self.relay), [], "a client was run")

        Path(f"{self.relay}.refuse").touch()  # the tunnel server refuses the name
        reserved = 'start login: name "admin" is reserved'
        self.assertEqual(await self._refused(page, name="admin"), reserved)
        self.assertEqual((await self._settled(page))["loginError"], reserved)
        Path(f"{self.relay}.refuse").unlink()

        Path(f"{self.relay}.silent").touch()  # a client that says nothing is stopped
        silent = "The tunnel server did not answer in time."
        with self.monkeypatch.context() as patch:
            patch.setattr(tunnel_backends, "LOGIN_PROMPT_SECONDS", 0.5)
            self.assertEqual(await self._refused(page), silent)
        self.assertFalse(pid_alive(_pids(self.relay)[-1]), "the silent client was left running")
        self.assertEqual((await self._settled(page))["loginError"], silent)
        Path(f"{self.relay}.silent").unlink()

        # A sign-in for other values replaces the one that waits for its user, for good: one
        # that is approved at the very moment it is replaced still changes no setting.
        Path(f"{self.relay}.late").touch()
        other = {"server": "https://other.example.test", "name": "one"}
        await _ask(page, "startTunnelLogin", provider="google", **other)
        replaced = _pids(self.relay)[-1]
        await _ask(page, "startTunnelLogin", provider="okta", **other)
        self.assertFalse(pid_alive(replaced), "the replaced sign-in was left waiting")
        self.assertTrue(Path(f"{self.relay}.late.{replaced}").exists(), "it was not approved")
        self.assertEqual(_args(self.relay)[4], "okta")
        status = await _ask(page, "getTunnelStatus")
        self.assertEqual(
            (status["mode"], status["login"], status["loginError"]), ("cloudflare", "pending", "")
        )

        # Cancel on the card that shows the page and the code abandons the sign-in that
        # waits: its client is stopped, nobody is signed in by it (not even when it is
        # approved at that very moment) and nothing is told as failed.  With no sign-in
        # waiting, Cancel is answered just the same.
        waiting = _pids(self.relay)[-1]
        for _ in range(2):
            status = await _ask(page, "cancelTunnelLogin")
            self.assertEqual(
                (status["login"], status["loginError"], status["account"]), ("", "", "")
            )
            self.assertFalse(pid_alive(waiting), "the cancelled sign-in was left waiting")
        self.assertTrue(Path(f"{self.relay}.late.{waiting}").exists(), "it was not approved")
        self.assertEqual(_pids(self.relay)[-1], waiting, "a client was run")

        broken = _script(self.bin_dir, "kiss-relay", "exit 3\n")  # a client that just dies
        self.assertEqual(await self._refused(page), "The tunnel client exited with status 3.")
        broken.write_text("#!/nonexistent/interpreter\n")  # one that cannot be run
        cannot_run = await self._refused(page)
        self.assertTrue(cannot_run.startswith(f"Cannot run {broken}: "), cannot_run)
        broken.unlink()  # and none at all, nor one to download: the server in force is not https
        save_config({"kiss_relay_url": "http://relay.example.test"})
        with environ(PATH=str(self.bin_dir)):
            self.assertEqual(
                await self._refused(page),
                "No tunnel client could be downloaded from http://relay.example.test.",
            )

        status = await _ask(page, "getTunnelStatus")
        self.assertEqual((status["mode"], status["url"], status["account"]), ("cloudflare", "", ""))
        self.assertTrue(status["signInRequired"])
        await self.server._check_and_restart_tunnel()
        self.assertIsNone(self.server._tunnel_proc, "a tunnel was started for nobody")
        self.assertFalse(load_config().get("tunnel_provider"))

        _script(self.bin_dir, "kiss-relay", SETTINGS_CLIENT)
        await _ask(page, "startTunnelLogin", provider="google")
        # Another server of the process, which began no sign-in, stops: this one's waits on.
        idle = self.SERVER(
            use_tunnel=False,
            url_file=self.tmp_path / "idle-url.json",
            local_endpoint_file=self.tmp_path / "idle-endpoint.json",
        )
        await idle.stop_async()
        self.assertEqual((await _ask(page, "getTunnelStatus"))["login"], "pending")
        self.assertTrue(pid_alive(_pids(self.relay)[-1]), "another server ended the sign-in")
        await self.server.stop_async()  # a daemon that stops abandons the sign-in that waits
        self.assertFalse(pid_alive(_pids(self.relay)[-1]), "the sign-in outlived the daemon")

    async def test_sign_in_not_begun_when_the_server_stops_runs_no_client(self) -> None:
        """A request that has not begun its login when the server stops begins none.

        It is held (a :class:`Pause` hook) with the settings read: the stop
        finds no login to abandon, and the request goes on after it.
        """
        page = await self._start()
        request = tunnel_backends.start_login.__code__
        try:
            with Pause(tunnel_backends._login_refusal.__code__, lambda local: True) as held:
                await page.send(json.dumps({"type": "startTunnelLogin", "provider": "google"}))
                self.assertTrue(await asyncio.to_thread(held.paused.wait, 30))
                await self.server.stop_async()
                held.release()
                await asyncio.to_thread(_wait_until, lambda: not _threads_in(request))
            self.assertEqual(_pids(self.relay), [], "a client was run for a server that stopped")
            self.assertEqual(tunnel_backends.settings_status()["login"], "")
        finally:
            tunnel_backends.cancel_login()  # the client that a failure left waiting

    async def test_browser_prompt_is_the_launch_page_of_the_relay_itself(self) -> None:
        """A sign-in that prints a link opens only the launch page of the relay itself.

        The relay's address may be spelled in capitals or with its default
        port; a link that is anything but that address and one ticket, or that
        is no address at all, ends the sign-in instead of raising.
        """
        page = await self._start()
        self.addCleanup(tunnel_backends.cancel_login)
        relay = "https://relay.example.test"
        tail = "/v1/login/browser?ticket=Ab_1-2"
        invalid = {
            "type": "tunnelLogin",
            "error": "The tunnel server returned an invalid sign-in link.",
        }
        for server, printed, valid in (
            (relay, relay + tail, True),
            ("https://RELAY.Example.Test:443/", relay + tail, True),
            ("https://[::1]:8443", "https://[::1]:8443" + tail, True),
            ("https://[::1]:8443", "https://[::1:8443]" + tail, False),
            (relay, "https://other.example.test" + tail, False),
            (relay, "http://relay.example.test" + tail, False),
            (relay, relay + ":0" + tail, False),
            (relay, "https://@relay.example.test" + tail, False),
            (relay, relay + tail + "#x", False),
            (relay, relay + tail + "&next=wrong", False),
            (relay, " " + relay + tail, False),
            (relay, "https://[relay.example.test" + tail, False),
        ):
            client = f'echo "kiss-relay: browser login: open {printed}" >&2\nexec sleep 300\n'
            _script(self.bin_dir, "kiss-relay", client)
            reply = await _ask(
                page, "startTunnelLogin", provider="google", server=server, name="mybox"
            )
            want = {"type": "tunnelLogin", "browserUrl": printed} if valid else invalid
            # The reply repeats its command's generation: 0, as these carry none.
            self.assertEqual(reply, {**want, "generation": 0}, printed)
            tunnel_backends.cancel_login()

    async def test_browser_shows_the_page_and_the_code_on_a_card_until_cancel(self) -> None:
        """Chromium on the Settings sheet: the card under the pressed button, which Cancel ends."""
        await self._server().start_async()
        google, okta, line = "#tunnel-login-google", "#tunnel-login-okta", "#tunnel-login-status"
        activate = "https://idp.example.test/activate"
        async with sign_in_card_page.open_page(f"http://127.0.0.1:{self.server.port}/") as page:
            await page.click("#settings-row")
            await page.evaluate(CARD_OPACITIES_JS, f"{line} .sign-in-card")
            await page.click(okta)
            facts = await sign_in_card_page.card_facts(page, line, f"{google}, {okta}")
            sign_in_card_page.check_prominent(facts)
            # The card fades in where it comes: it is not there whole in its first frame.
            opacities = await page.evaluate("window.cardOpacities")
            self.assertLess(opacities[0], 1, opacities)
            self.assertEqual(opacities, sorted(opacities))
            self.assertEqual(
                (facts["urlText"], facts["urlHref"], facts["codeText"], facts["expiry"]),
                (activate, f"{activate}?user_code=WDJBMJHT", "WDJBMJHT", ""),
            )
            self.assertEqual(len(facts["buttons"]), 2)

            # Each copy button puts on the clipboard what it names: the page that
            # carries the code, then the code.
            copies = await page.locator(f"{line} .sign-in-card-copy").all()
            copied = [await sign_in_card_page.copied(page, copy) for copy in copies]
            self.assertEqual(copied, [f"{activate}?user_code=WDJBMJHT", "WDJBMJHT"])

            # Cancel on the card reaches the daemon: the client that waited is stopped.
            waiting = _pids(self.relay)[-1]
            await page.click(f"{line} .sign-in-card-cancel")
            for button in (google, okta):
                await expect(page.locator(button)).to_have_attribute("aria-disabled", "false")
                await expect(page.locator(button)).to_be_enabled()
            await expect(page.locator(f"{line} .sign-in-card")).to_have_count(0)
            await asyncio.to_thread(_wait_until, lambda: not pid_alive(waiting))
        status = await _ask(await self._page(), "getTunnelStatus")
        self.assertEqual((status["login"], status["loginError"]), ("", ""))

    async def test_browser_turns_the_free_tunnel_on_with_the_password_and_stops_it(self) -> None:
        """Chromium on the sheet of a machine nobody is signed in on: the ask, the tunnel, Stop."""
        await self._server().start_async()
        ask, use, running = "#tunnel-ask-note", "#tunnel-free-use", "#tunnel-free-on"
        sign_ins = ("#tunnel-login-google", "#tunnel-login-okta")
        async with sign_in_card_page.open_page(f"http://127.0.0.1:{self.server.port}/") as page:
            await page.click("#settings-row")
            # The sheet asks for a sign-in or for the free tunnel, with the machine's
            # password in its box, and offers no mode to nobody.
            await expect(page.locator(ask)).to_contain_text(
                "Sign in to the KISS tunnel server with Google or Okta, or set the remote password"
            )
            for button in (*sign_ins, use):
                await expect(page.locator(button)).to_be_visible()
            await expect(page.locator("#cfg-remote-password")).to_have_value(PASSWORD)
            for absent in ("#cfg-tunnel-mode", running, "#tunnel-sign-in-note"):
                await expect(page.locator(absent)).to_be_hidden()
            self.assertIsNone(_advertised(self.url_file))

            # The button turns the free tunnel on: the sheet says what the machine is
            # reached with, and the sign-in stays on offer.  (The address of a quick
            # tunnel changes with every start: the sheet names the page it is posted
            # on, with or without a tunnel, so the daemon is asked for the address.)
            await page.click(use)
            await expect(page.locator(running)).to_have_text(
                "Free Cloudflare tunnel, reached with the remote password"
            )
            for button in (*sign_ins, "#tunnel-free-stop"):
                await expect(page.locator(button)).to_be_visible()
            for absent in (ask, use, "#cfg-tunnel-mode"):
                await expect(page.locator(absent)).to_be_hidden()
            await asyncio.to_thread(
                _wait_until, lambda: _advertised(self.url_file) == QUICK_URL
            )
            self.assertIs(load_config()["tunnel_password_only"], True)

            # Stop takes the choice back: the tunnel goes, and the sheet asks again.
            await page.click("#tunnel-free-stop")
            await expect(page.locator(ask)).to_be_visible()
            await expect(page.locator(use)).to_be_enabled()
            await expect(page.locator(running)).to_be_hidden()
            await asyncio.to_thread(_wait_until, lambda: _advertised(self.url_file) is None)
        self.assertIs(load_config()["tunnel_password_only"], False)
        status = await _ask(await self._page(), "getTunnelStatus")
        self.assertEqual(
            (status["url"], status["signInRequired"], status["passwordOnly"]), ("", True, False)
        )

    async def test_client_of_a_sign_in_comes_from_the_server_in_force_alone(self) -> None:
        """A page's server address is where the client signs in, never where it is fetched from.

        A machine without a client downloads the one of the tunnel server its settings name.
        A daemon that stops during that download runs no client afterwards.
        """
        self.relay.unlink()
        path = f"{self.bin_dir}{os.pathsep}{_without_kiss_relay(os.defpath)}"
        self.monkeypatch.setenv("PATH", path)
        in_force, typed = _Relay(), _Relay()
        self.addCleanup(in_force.close)
        self.addCleanup(typed.close)
        client, rogue = ("#!/bin/sh\n" + SETTINGS_CLIENT).encode(), b"#!/bin/sh\nexit 7\n"
        in_force.publish(client, hashlib.sha256(client).hexdigest())
        typed.publish(rogue, hashlib.sha256(rogue).hexdigest())
        save_config({"kiss_relay_url": in_force.url})
        page = await self._start()
        prompt = await _ask(page, "startTunnelLogin", provider="google", server=typed.url)
        self.assertEqual(prompt.get("code"), "WDJBMJHT", prompt)
        installed = self.home / "bin" / "kiss-relay"
        self.assertEqual(installed.read_bytes(), client)
        self.assertEqual(_args(installed)[:3], ["login", "-relay", typed.url])
        self.assertEqual(typed.requested, [], "a program was fetched from the page's address")

        installed.unlink()
        in_force.proceed.clear()  # the download of the next sign-in's client hangs
        asked = {"type": "startTunnelLogin", "provider": "okta", "server": typed.url}
        await page.send(json.dumps(asked))
        await asyncio.to_thread(_wait_until, lambda: len(in_force.requested) == 3)
        login = tunnel_backends._login
        assert login is not None
        try:
            await self.server.stop_async()
        finally:
            in_force.proceed.set()
        # The sign-in's worker ends once its client is downloaded, and runs it or not.
        await asyncio.to_thread(_wait_until, lambda: not _threads_in(RelayLogin._run.__code__))
        self.assertTrue(installed.exists() and not login.pending)
        self.assertEqual(len(_pids(installed)), 1, "a client was run after the daemon stopped")

    async def test_settings_the_environment_fixes_are_not_overruled(self) -> None:
        """A variable that fixes a setting is named to the page; the sheet changes nothing."""
        self.monkeypatch.setenv("KISS_TUNNEL_PROVIDER", "tailscale")
        sign_in(self.home)
        page = await self._start()
        locked = "The KISS_TUNNEL_PROVIDER environment variable sets the tunneling mode."
        status = await _ask(page, "getTunnelStatus")
        self.assertEqual(
            (status["mode"], status["url"], status["locked"]), ("tailscale", FUNNEL_URL, locked)
        )
        status = await _ask(page, "setTunnelMode", mode="cloudflare")
        self.assertEqual((status["mode"], status["error"]), ("tailscale", locked))
        self.assertEqual(tunnel_backends.set_mode("cloudflare"), locked)

        # A sign-in, which a fixed mode needs as well, keeps to what the variables say.
        self.monkeypatch.setenv("KISS_RELAY_URL", "https://r1.example.test/")
        self.monkeypatch.setenv("KISS_RELAY_NAME", "n1")
        self.assertEqual(
            await self._refused(page, server="r2.example.test", name="n1"),
            "The KISS_RELAY_URL environment variable sets the tunnel server to"
            " https://r1.example.test.",
        )
        self.assertEqual(
            await self._refused(page, server="r1.example.test", name="n2"),
            "The KISS_RELAY_NAME environment variable sets the name to n1.",
        )
        self.assertEqual(_pids(self.relay), [], "a client was run")
        asked = {"provider": "google", "server": "r1.example.test", "name": "n1"}
        self.assertEqual((await _ask(page, "startTunnelLogin", **asked))["code"], "WDJBMJHT")
        # A host name alone is the https address of the tunnel server.
        self.assertEqual(_args(self.relay)[:3], ["login", "-relay", "https://r1.example.test"])
        self.assertFalse(load_config().get("tunnel_provider"))

    async def test_server_without_a_tunnel_changes_no_setting(self) -> None:
        """A server started without a tunnel says so, stores nothing and runs no client."""
        sign_in(self.home)
        page = await self._start(use_tunnel=False)
        locked = "This server runs without a tunnel."
        status = await _ask(page, "getTunnelStatus")
        self.assertEqual(
            (status["mode"], status["url"], status["locked"]), ("cloudflare", "", locked)
        )
        status = await _ask(page, "tunnelLogout")  # signing out works: there is no tunnel to stop
        self.assertEqual((status["account"], status["signInRequired"]), ("", False))
        status = await _ask(page, "setTunnelMode", mode="tailscale")
        self.assertEqual((status["mode"], status["error"]), ("cloudflare", locked))
        self.assertEqual(await self._refused(page), locked)
        self.assertFalse(load_config().get("tunnel_provider"))
        self.assertEqual(_pids(self.relay), [], "a client was run")

    async def test_settings_that_cannot_be_saved_leave_the_tunnel_alone(self) -> None:
        """A mode or a sign-in that cannot be stored is told to the page; the tunnel stays."""
        if is_root():
            self.skipTest("root writes to a directory without write permission")
        sign_in(self.home)
        page = await self._start()
        await _ask(page, "startTunnelLogin", provider="google", name="mybox")
        self.home.chmod(0o500)
        self.addCleanup(self.home.chmod, 0o700)
        status = await _ask(page, "setTunnelMode", mode="tailscale")
        self.assertTrue(status["error"].startswith("Could not save the settings: "), status)
        Path(f"{self.relay}.approve").touch()
        status = await self._settled(page)
        saved = "Signed in, but the settings could not be saved: "
        self.assertTrue(status["loginError"].startswith(saved), status)
        self.assertEqual((status["mode"], status["url"]), ("cloudflare", QUICK_URL))
        (self.home / "relay").chmod(0o500)  # nor can the sign-in be deleted
        self.addCleanup((self.home / "relay").chmod, 0o700)
        status = await _ask(page, "tunnelLogout")
        self.assertTrue(status["error"].startswith("Could not sign out: "), status)
        self.assertEqual((status["account"], status["url"]), ("jane@example.test", QUICK_URL))

    async def test_free_tunnel_is_not_turned_on_for_a_password_that_could_not_be_saved(
        self,
    ) -> None:
        """The two commands of the sheet's button, when the daemon cannot make the first.

        The button saves the remote password in its box and asks for the free tunnel, to
        be reached with it.  The settings could not be written for a moment (a lock held
        too long, a full disk), and can be again when the tunnel is asked for: the
        password stored before is the one in force, and the tunnel is not turned on to
        be reached with that one while the sheet shows the one typed.  The same two
        commands turn it on once the save is made.
        """
        if is_root():
            self.skipTest("root writes to a directory without write permission")
        page = await self._start()
        save = {"type": "saveConfig", "config": {"remote_password": "typed-in-the-box"}}
        chosen = {"mode": "cloudflare", "passwordOnly": True, "remotePassword": "typed-in-the-box"}
        self.home.chmod(0o500)
        self.addCleanup(self.home.chmod, 0o700)
        await page.send(json.dumps(save))
        refused = await _frame(page, "error")
        self.assertTrue(refused["text"].startswith("Could not save the settings: "), refused)
        self.home.chmod(0o700)
        status = await _ask(page, "setTunnelMode", **chosen)
        self.assertEqual(status["error"], NOT_SAVED)
        self.assertEqual((status["url"], status["passwordOnly"]), ("", False))
        self.assertEqual(load_config()["remote_password"], PASSWORD)
        self.assertNotIn("tunnel_password_only", load_config())
        await self.server._check_and_restart_tunnel()
        self.assertIsNone(self.server._tunnel_proc)
        self.assertIsNone(_advertised(self.url_file))

        await page.send(json.dumps(save))
        stored = await _frame(page, "configData")
        self.assertEqual(stored["config"]["remote_password"], "typed-in-the-box")
        status, _ = await _ask_for_switch(page, QUICK_URL, "setTunnelMode", **chosen)
        self.assertEqual((status.get("error"), status["passwordOnly"]), (None, True))
        self.assertEqual(_advertised(self.url_file), QUICK_URL)

    async def test_mode_picked_during_a_tunnel_check_is_switched_to_as_it_ends(self) -> None:
        """A switch asked for while the watchdog restarts the tunnel follows in that check."""
        sign_in(self.home)
        page = await self._start()
        dead = self.server._tunnel_proc
        assert dead is not None
        install_fake_cloudflared(self.bin_dir, SLOW_TUNNEL)
        self.addCleanup((self.bin_dir / "cloudflared.go").touch)
        dead.kill()
        dead.wait()
        self.server._start_tunnel_check()  # the watchdog's tick: cloudflared is restarted
        check = self.server._tunnel_check_task
        assert check is not None
        await asyncio.to_thread(
            _wait_until, lambda: self.server._tunnel_proc not in (None, dead)
        )
        slow = self.server._tunnel_proc
        assert slow is not None
        told = asyncio.ensure_future(_remote_urls(await self._page(), FUNNEL_URL))
        self.addCleanup(told.cancel)  # a no-op once it is done
        status = await _ask(page, "setTunnelMode", mode="tailscale")
        (self.bin_dir / "cloudflared.go").touch()  # the check's cloudflared comes up now
        self.assertEqual((status["mode"], status.get("error")), ("tailscale", None))
        # While the switch waits for the check, no status names the tunnel it will replace.
        async with asyncio.timeout(30):
            while not (status := await _ask(page, "getTunnelStatus"))["url"]:
                await asyncio.sleep(0.05)
        self.assertEqual(status["url"], FUNNEL_URL)
        await check
        self.assertIs(self.server._tunnel_check_task, check, "the switch waited for a tick")
        self.assertIsNotNone(slow.poll(), "the cloudflared of the check was left running")
        # That cloudflared came up after the switch was asked for: no page is told its address.
        self.assertNotIn("https://slow.trycloudflare.com", [frame["url"] for frame in await told])

    async def test_switch_asked_for_during_a_tunnel_check_restarts_no_tunnel_of_the_old_mode(
        self,
    ) -> None:
        """A check that a switch overtakes starts the tunnel of the mode in force alone.

        The check has found the tunnel dead and waits for a worker
        thread when another mode is picked.  It went on to restart the
        tunnel of the old mode, for as long as that took to come up,
        before it honoured the switch.
        """
        sign_in(self.home)
        await self._start()
        dead = self.server._tunnel_proc
        assert dead is not None
        dead.kill()
        dead.wait()
        started = self.bin_dir / "cloudflared.args"  # written by a cloudflared as it starts
        started.unlink()
        self.assertEqual(tunnel_backends.set_mode("tailscale"), "")
        # The thread that clears the dead tunnel away is held (a :class:`Pause` hook) as it
        # starts.  Left alone it may end before the check waits for it (a thread's future
        # that is done when it is awaited takes no turn of the loop), and the check is
        # then starting the old tunnel when the switch is asked for.
        with Pause(RemoteAccessServer._terminate_tunnel_proc.__code__, any_call) as held:
            self.server._start_tunnel_check()  # the watchdog's tick
            self.assertTrue(await asyncio.to_thread(held.paused.wait, 30))
            self.server._switch_tunnel_from_thread()  # what the Settings sheet's command does
        check = self.server._tunnel_check_task
        assert check is not None
        await check
        self.assertEqual(_advertised(self.url_file), FUNNEL_URL)
        self.assertFalse(started.exists(), "the check restarted the cloudflared that was to go")

    async def test_switch_asked_for_before_a_check_ran_its_client_has_none_run(self) -> None:
        """A check held at the tunnel when another mode is picked runs no client of the old one.

        The check found the client dead and waits for its turn to run
        another.  The switch's stop comes then, and finds none to end.
        """
        sign_in(self.home)
        self.assertEqual(tunnel_backends.set_mode("tailscale"), "")
        await self._start()
        backend = self.server._tunnel_backend
        assert isinstance(backend, TailscaleFunnelTunnel)
        client = backend._proc
        assert client is not None
        os.kill(client.pid, signal.SIGKILL)
        await asyncio.to_thread(_wait_until, lambda: not backend.is_alive())
        started = self.bin_dir / "tailscale.args"  # written by a client as it starts
        started.unlink()
        stops = backend._stops
        with backend._starting:
            self.server._start_tunnel_check()  # the watchdog's tick
            await asyncio.to_thread(_wait_until, _in_a_tunnel_start)
            self.assertEqual(tunnel_backends.set_mode("cloudflare"), "")
            self.server._switch_tunnel_from_thread()  # what the Settings sheet's command does
            await asyncio.to_thread(_wait_until, lambda: backend._stops > stops)
        check = self.server._tunnel_check_task
        assert check is not None
        await check
        self.assertFalse(started.exists(), "the check ran the client that was to go")
        self.assertEqual(_advertised(self.url_file), QUICK_URL)

    async def test_modes_picked_one_right_after_the_other_are_taken_up_in_that_order(self) -> None:
        """Of two modes picked in quick succession the second waits for the first.

        The first pick is held (a :class:`Pause` hook) as it starts, and
        the page picks again: the second pick waits for the first, while
        a status asked meanwhile is answered.  Each on a thread of its
        own, the pick held was taken up last, so a daemon with a tunnel
        stored the first pick over the second.  No tunnel client is
        needed to tell: this daemon runs without a tunnel and refuses
        both picks, and a refusal repeats the ``generation`` of its pick.
        """
        page = await self._start(use_tunnel=False)
        pick = {"type": "setTunnelMode", "mode": "tailscale", "generation": 1}
        picking = self.SERVER._set_tunnel_mode.__code__
        with Pause(picking, lambda local: local["mode"] == "tailscale") as first:
            await page.send(json.dumps(pick))
            self.assertTrue(await asyncio.to_thread(first.paused.wait, 30))
            await page.send(json.dumps({**pick, "mode": "cloudflare", "generation": 2}))
            self.assertNotIn("error", await _ask(page, "getTunnelStatus"))
            first.release()
            refused = [await _frame(page, "tunnelStatus") for _ in range(2)]
        locked = "This server runs without a tunnel."
        self.assertEqual(
            [(reply["generation"], reply["error"]) for reply in refused], [(1, locked), (2, locked)]
        )

    async def test_stop_sent_right_after_the_free_tunnel_was_chosen_is_the_one_kept(self) -> None:
        """A "Stop" that follows the choice of the free tunnel waits for it: no tunnel runs on.

        The choice is held (a :class:`Pause` hook) as it starts, and
        the page stops the tunnel: the stop waits for the choice, while
        a status asked meanwhile is answered.  Queued apart from the
        mode picks, the stop was taken first, and the choice held was
        stored after it: the tunnel its owner had stopped ran on, for
        anybody who knew the remote password.
        """
        page = await self._start()
        choice = {"type": "setTunnelMode", "mode": "cloudflare", "passwordOnly": True}
        replies: list[dict[str, Any]] = []
        with Pause(self.SERVER._set_tunnel_mode.__code__, any_call) as chosen:
            await page.send(json.dumps({**choice, "generation": 1}))
            self.assertTrue(await asyncio.to_thread(chosen.paused.wait, 30))
            await page.send(json.dumps({"type": "tunnelLogout", "generation": 2}))
            await page.send(json.dumps({"type": "getTunnelStatus", "generation": 3}))
            while not replies or replies[-1]["generation"] != 3:
                replies.append(await _frame(page, "tunnelStatus"))
            chosen.release()
            while len(replies) < 3:
                replies.append(await _frame(page, "tunnelStatus"))
        self.assertEqual(
            [(reply["generation"], reply["passwordOnly"]) for reply in replies],
            [(3, False), (1, True), (2, False)],
        )
        asked = self.server._tunnel_check_task  # the check the choice and the stop asked for
        if asked is not None:
            await asked
        await self.server._check_and_restart_tunnel()  # nor does a later tick start a tunnel
        self.assertIsNone(self.server._tunnel_proc)
        self.assertIsNone(_advertised(self.url_file))
        self.assertIs(load_config()["tunnel_password_only"], False)
        status = await _ask(page, "getTunnelStatus")
        self.assertEqual((status["url"], status["passwordOnly"]), ("", False))

    async def test_mode_picked_while_the_first_tunnel_starts_is_the_one_advertised(self) -> None:
        """The tunnel a starting daemon brought up after another mode was picked is told nobody."""
        sign_in(self.home)
        install_fake_cloudflared(self.bin_dir, SLOW_TUNNEL)
        self.addCleanup((self.bin_dir / "cloudflared.go").touch)
        starting = asyncio.create_task(self._server().start_async())
        await asyncio.to_thread(_wait_until, lambda: self.server._tunnel_proc is not None)
        told = asyncio.ensure_future(_remote_urls(await self._page(), FUNNEL_URL))
        status = await _ask(await self._page(), "setTunnelMode", mode="tailscale")
        (self.bin_dir / "cloudflared.go").touch()  # the first cloudflared comes up now
        self.assertEqual((status["mode"], status.get("error")), ("tailscale", None))
        self.assertNotIn("https://slow.trycloudflare.com", [frame["url"] for frame in await told])
        await starting
        self.assertEqual(_advertised(self.url_file), FUNNEL_URL)

    async def _waits_for_a_password(self) -> tuple[asyncio.Task[None], Any]:
        """Start a server that is set up for a tunnel of the user's own and has no password.

        Nobody is signed in.  Every ``cloudflared`` it runs from here
        on is a line of ``cloudflared.runs`` (:data:`EVERY_RUN`).

        Returns:
            The start, which waits for a remote password, and a page of the server.
        """
        save_config({
            "remote_password": "", "tunnel_token": "CF-TOKEN-1",
            "tunnel_url": "https://mybox.example.test",
        })
        install_fake_cloudflared(self.bin_dir, EVERY_RUN + QUICK_TUNNEL)
        starting = asyncio.create_task(self._server().start_async())
        self.assertEqual(self.server.tunnel_token, "CF-TOKEN-1")
        # Written once the server listens, right before it waits for the password.
        endpoint = self.tmp_path / "local-endpoint.json"
        await asyncio.to_thread(_wait_until, endpoint.exists)
        return starting, await self._page()

    async def _tunnels_run(self) -> list[bool]:
        """Wait for the tunnel check that was asked for; return the tunnels that were run.

        One entry for each ``cloudflared`` in the order they were
        started: whether it ran the user's own tunnel (``--token``), not
        the free one, which is up by now.
        """
        check = self.server._tunnel_check_task
        if check is not None:
            await check
        self.assertEqual(_advertised(self.url_file), QUICK_URL)
        runs = (self.bin_dir / "cloudflared.runs").read_text().splitlines()
        return ["--token" in run.split() for run in runs]

    async def test_free_tunnel_chosen_while_a_starting_daemon_waits_is_the_one_it_starts(
        self,
    ) -> None:
        """The first tunnel of a daemon is the one the settings name when it starts it.

        The daemon waits for a remote password.  Meanwhile its owner
        turns the free tunnel on with the remote password, and types
        one.  The daemon had read the token of the user's own tunnel
        when it was built, and ran that tunnel first, for nobody, until
        the switch that the choice asked for replaced it.
        """
        starting, page = await self._waits_for_a_password()
        status = await _ask(page, "setTunnelMode", mode="cloudflare", passwordOnly=True)
        self.assertEqual(
            (status["mode"], status["passwordOnly"], status.get("error")),
            ("cloudflare", True, None),
        )
        self.assertFalse(starting.done(), "the start did not wait for a remote password")
        save_config({"remote_password": PASSWORD})
        await starting
        self.assertEqual(await self._tunnels_run(), [False])
        self.assertIsNone(self.server.tunnel_token)

    async def test_free_tunnel_chosen_as_a_starting_daemon_gets_its_password_runs_alone(
        self,
    ) -> None:
        """Nor is the user's own tunnel run for nobody when the choice is not yet followed up.

        The choice is stored, and the thread that stored it is held (a
        :class:`Pause` hook) before it asks for the switch.  The
        password comes now: the daemon finds the choice of the free
        tunnel in the settings, which is what lets it run a tunnel
        for nobody, and holds the token of another one.  It started
        that one.
        """
        starting, page = await self._waits_for_a_password()
        choice = {"type": "setTunnelMode", "mode": "cloudflare", "passwordOnly": True}
        with Pause(self.SERVER._switch_tunnel_from_thread.__code__, any_call) as asking:
            await page.send(json.dumps(choice))
            self.assertTrue(await asyncio.to_thread(asking.paused.wait, 30))
            self.assertIs(load_config()["tunnel_password_only"], True)
            self.assertFalse(self.server._tunnel_switch_wanted)
            save_config({"remote_password": PASSWORD})
            await asyncio.to_thread(_wait_until, lambda: self.server._tunnel_proc is not None)
            asking.release()
        status = await _frame(page, "tunnelStatus")
        self.assertEqual((status["passwordOnly"], status.get("error")), (True, None))
        await starting
        self.assertNotIn(True, await self._tunnels_run())

    async def test_free_tunnel_chosen_is_the_only_one_a_check_starts_before_its_switch(
        self,
    ) -> None:
        """Nor does the watchdog of a running daemon start the user's own tunnel for nobody.

        The daemon holds the token of that tunnel and runs none: nobody
        is signed in.  The choice of the free tunnel is stored, and the
        thread that stored it is held (a :class:`Pause` hook) before it
        asks for the switch.  A tick of the watchdog comes in between:
        the choice it found in the settings let it start the tunnel it
        held, which is not the free one.
        """
        save_config({"tunnel_token": "CF-TOKEN-1", "tunnel_url": "https://mybox.example.test"})
        install_fake_cloudflared(self.bin_dir, EVERY_RUN + QUICK_TUNNEL)
        page = await self._start()
        self.assertEqual(self.server.tunnel_token, "CF-TOKEN-1")
        choice = {"type": "setTunnelMode", "mode": "cloudflare", "passwordOnly": True}
        with Pause(self.SERVER._switch_tunnel_from_thread.__code__, any_call) as asking:
            await page.send(json.dumps(choice))
            self.assertTrue(await asyncio.to_thread(asking.paused.wait, 30))
            self.assertIs(load_config()["tunnel_password_only"], True)
            await self.server._check_and_restart_tunnel()
            self.assertIsNone(self.server._tunnel_proc)
            asking.release()
        status = await _frame(page, "tunnelStatus")
        self.assertEqual((status["passwordOnly"], status.get("error")), (True, None))
        self.assertEqual(await self._tunnels_run(), [False])

    async def test_sign_in_while_the_first_tunnel_start_waits_for_one(self) -> None:
        """The client a starting daemon runs waits for a sign-in: the sheet's one ends the wait."""
        save_config({"tunnel_provider": "kiss-relay", "kiss_relay_name": "mybox"})
        sign_in(self.home, name="mybox")
        Path(f"{self.relay}.expired").touch()  # a login the tunnel server accepts no more
        starting = asyncio.create_task(self._server().start_async())
        await asyncio.to_thread(_wait_until, lambda: _pids(self.relay))
        page = await self._page()
        status = await _ask(page, "getTunnelStatus")
        self.assertEqual((status["mode"], status["url"]), ("kiss-relay", ""))
        self.assertFalse(starting.done(), "the start did not wait for the client")
        await _ask(page, "startTunnelLogin", provider="google", name="mybox")
        Path(f"{self.relay}.expired").unlink()
        Path(f"{self.relay}.approve").touch()
        await _remote_urls(page, "https://mybox.example.test")
        await starting
        waited = _pids(self.relay)[0]
        # Stopped on a thread of its own as the switch was asked for: dead by now, and
        # reaped (until then its pid still answers) a moment later.
        await asyncio.to_thread(_wait_until, lambda: not pid_alive(waited))
        self.assertEqual(_advertised(self.url_file), "https://mybox.example.test")
