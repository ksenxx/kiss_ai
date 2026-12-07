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
a login whose follower thread cannot be started (``RuntimeError`` under
thread pressure, ``RelayLogin.start``).
"""

from __future__ import annotations

import asyncio
import hashlib
import http.server
import json
import logging
import os
import re
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast
from unittest import IsolatedAsyncioTestCase

import pytest
from websockets.asyncio.client import connect
from websockets.typing import Origin

from kiss.core.user_config import load_config, save_config
from kiss.server import tunnel_backends, web_server
from kiss.server.tunnel_backends import (
    DEFAULT_RELAY_URL,
    KissRelayTunnel,
    TailscaleFunnelTunnel,
    create,
    login_notice,
    resolve_provider,
)
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import install_fake_cloudflared, is_root, posix_only
from kiss.tests.server._ntfy_emulator import NtfyServerContext, unroutable_base_url
from kiss.tests.server.conftest import environ, find_free_port, sign_in

pytestmark = posix_only("the tunnel clients of these tests are shell scripts")

PASSWORD = "Correct-Horse-Battery-1"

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


def _args(client: Path) -> list[str]:
    """The arguments of the latest start of the script at *client*."""
    return Path(f"{client}.args").read_text().splitlines()


def _running(pid: int) -> bool:
    """Whether process *pid* exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_until(condition: Callable[[], object], timeout: float = 10.0) -> None:
    """Return once *condition* holds; fail when it does not within *timeout* seconds."""
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.02)


@pytest.fixture(autouse=True)
def settings(kiss_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts in an empty ``KISS_HOME`` with none of the tunnel variables set."""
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
    assert tunnel.url is None and not tunnel.is_alive() and not _running(pid)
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
        assert not _running(first) and tunnel.is_alive()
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
    assert not _running(_pids(client)[0])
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
    assert not _running(_pids(client)[0])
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
        proceed: Cleared to hold every answer back until it is set again.
    """

    def __init__(self) -> None:
        """Bind a free loopback port; :meth:`serve_forever` is the caller's to run."""
        super().__init__(("127.0.0.1", 0), _DownloadHandler)
        self.files: dict[str, bytes] = {}
        self.requested: list[str] = []
        self.sent_bytes: int | None = None
        self.redirect_to = ""
        self.proceed = threading.Event()
        self.proceed.set()
        self.url = f"http://127.0.0.1:{self.server_address[1]}"

    def publish(self, client: bytes, digest: str) -> None:
        """Serve *client* as every client binary, listed in SHA256SUMS with *digest*."""
        self.files = {f"/dl/{name}": client for name in CLIENT_FILES}
        # Both forms sha256sum writes: text mode ("  name") and binary mode (" *name").
        sums = "".join(f"{digest} {mode}{name}\n" for name in CLIENT_FILES for mode in " *")
        self.files["/dl/SHA256SUMS"] = sums.encode()


class _DownloadHandler(http.server.BaseHTTPRequestHandler):
    """Answers a GET with the file its :class:`_Relay` serves at that path."""

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        """Record the path, wait for the relay's go-ahead, send the file or a 404."""
        relay = cast(_Relay, self.server)
        relay.requested.append(self.path)
        relay.proceed.wait(30)
        if relay.redirect_to:
            self.send_response(307)
            self.send_header("Location", relay.redirect_to + self.path)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = relay.files.get(self.path)
        self.send_response(404 if body is None else 200)
        self.send_header("Content-Length", str(len(body or b"")))
        self.end_headers()
        self.wfile.write((body or b"")[: relay.sent_bytes])

    def log_message(self, format: str, *args: object) -> None:
        """Keep the access log out of the test output."""


@pytest.fixture
def relay(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Relay]:
    """A running :class:`_Relay`, on a machine with no ``kiss-relay`` on ``PATH``."""
    monkeypatch.setenv("PATH", os.defpath)
    server = _Relay()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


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
    threading.Thread(target=attacker.serve_forever, daemon=True).start()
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
        attacker.shutdown()
        attacker.server_close()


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
    """A stop() that lands before the client is spawned leaves it unspawned."""
    relay.publish(CLIENT_BINARY, CLIENT_DIGEST)
    relay.proceed.clear()
    tunnel = KissRelayTunnel(relay.url)
    with ThreadPoolExecutor(1) as pool:
        starting = pool.submit(tunnel.start, 8787)
        _wait_until(lambda: relay.requested)
        tunnel.stop()
        relay.proceed.set()
        assert starting.result(timeout=30) is None
    installed = kiss_home / "bin" / "kiss-relay"
    assert installed.is_file() and not _pids(installed)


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
    for unreadable in ("[]", "{"):
        credentials.write_text(unreadable)
        assert tunnel_backends.account() == "", unreadable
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
    assert (status["name"], status["provider"]) == (host or "jane", "google")

    # The next sign-in, with Okta, asks for the name the machine has, and keeps the password.
    Path(f"{relay}.grant").write_text("taken-2")
    save_config({"kiss_relay_name": ""})  # the saved login alone names it
    done.clear()
    tunnel_backends.start_login("okta", "", "", done.set)
    assert done.wait(10)
    assert _args(relay)[-2:] == ["-name", host or "jane"]
    assert load_config()["remote_password"] == config["remote_password"]
    status = tunnel_backends.settings_status()
    assert (status["name"], status["provider"]) == ("taken-2", "okta")
    tunnel_backends.logout()
    status = tunnel_backends.settings_status()
    assert (status["account"], status["provider"], status["name"]) == ("", "", "taken-2")


# --- RemoteAccessServer with the KISS relay as its tunnel --------------------


async def _reply(ws: Any) -> dict[str, Any]:
    """The next frame from the daemon that is not one of its unsolicited broadcasts."""
    while True:
        reply = dict(json.loads(await asyncio.wait_for(ws.recv(), timeout=10)))
        if reply["type"] not in ("update_available", "seaCommands"):
            return reply


class TestServerWithRelayTunnel(IsolatedAsyncioTestCase):
    """``RemoteAccessServer(tunnel_backend=create("kiss-relay"))``, from start to stop."""

    @pytest.fixture(autouse=True)
    def _fixtures(
        self, settings: None, tmp_path: Path, bin_dir: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A ``kiss-relay`` on PATH, a remote password, a sign-in, and a server not started yet."""
        self.caplog = caplog
        self.tmp_path = tmp_path
        self.client = _script(bin_dir, "kiss-relay", RELAY_CLIENT)
        self.url_file = tmp_path / "remote-url.json"
        save_config({"remote_password": PASSWORD})
        sign_in(web_server.machine_home())
        self.server = self._server(unroutable_base_url())

    def _server(self, ntfy_base_url: str) -> RemoteAccessServer:
        """A server, not started yet, whose ntfy message board is at *ntfy_base_url*."""
        return RemoteAccessServer(
            host="127.0.0.1",
            port=find_free_port(),
            work_dir=str(self.tmp_path),
            use_tunnel=True,
            url_file=self.url_file,
            local_endpoint_file=self.tmp_path / "local-endpoint.json",
            ntfy_base_url=ntfy_base_url,
            scheduler=False,
            tunnel_backend=create("kiss-relay"),
        )

    async def _start(self) -> None:
        """Start the server; it is stopped when the test ends."""
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    def _advertised(self) -> str | None:
        """The tunnel URL in the server's URL file."""
        tunnel: str | None = json.loads(self.url_file.read_text()).get("tunnel")
        return tunnel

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
            self.assertEqual(self._advertised(), "https://t1.example.test")
            self.assertEqual(self.server._current_tunnel_url(), "https://t1.example.test")
            await self.server._check_and_restart_tunnel()
            self.assertEqual(len(_pids(self.client)), 1, "a running client was restarted")

            os.kill(_pids(self.client)[0], signal.SIGKILL)
            await self._tick_until(lambda: len(_pids(self.client)) > 1)
            latest = len(_pids(self.client))
            self.assertEqual(self._advertised(), f"https://t{latest}.example.test")
        finally:
            await self.server.stop_async()
        self.assertFalse(_running(_pids(self.client)[-1]), "stop_async() left the client running")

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
        self.assertEqual(self._advertised(), "https://jane.example.test")
        self.assertIn(f"kiss-relay client: {LOGIN_PROMPT}", self.caplog.text)

    async def test_failed_restart_withdraws_the_url_and_backs_off(self) -> None:
        """A client that cannot come back: no advertised URL, and no retry before the backoff."""
        await self._start()
        Path(f"{self.client}.down").touch()
        os.kill(_pids(self.client)[0], signal.SIGKILL)
        await self._tick_until(lambda: self._advertised() is None)
        starts = len(_pids(self.client))
        self.assertIn("Failed to restart tunnel (attempt 1); backing off 60s", self.caplog.text)
        await self.server._check_and_restart_tunnel()
        self.assertEqual(len(_pids(self.client)), starts, "restarted inside the backoff")

    async def test_cleared_password_stops_the_client(self) -> None:
        """Without a remote password there is no tunnel: the watchdog stops the client."""
        await self._start()
        save_config({"remote_password": ""})
        await self._tick_until(lambda: self._advertised() is None)
        self.assertFalse(_running(_pids(self.client)[0]))
        self.assertIn(
            "the remote password was cleared; stopping the kiss-relay tunnel", self.caplog.text
        )
        await self.server._check_and_restart_tunnel()  # nor does a later tick start one
        self.assertEqual(len(_pids(self.client)), 1)

    async def test_sign_out_stops_the_client(self) -> None:
        """With nobody signed in there is no tunnel: the watchdog stops the client."""
        await self._start()
        tunnel_backends.logout()  # as ``kiss-relay logout`` in a terminal
        await self._tick_until(lambda: self._advertised() is None)
        self.assertFalse(_running(_pids(self.client)[0]))
        self.assertIn("nobody is signed in (Settings > \"Access my machine", self.caplog.text)
        self.assertIn("Okta); stopping the kiss-relay tunnel", self.caplog.text)
        await self.server._check_and_restart_tunnel()  # nor does a later tick start one
        self.assertEqual(len(_pids(self.client)), 1)
        sign_in(web_server.machine_home())  # signed in again, the next tick starts the tunnel
        await self._tick_until(lambda: self._advertised() == "https://t2.example.test")

    async def test_detach_stops_the_client_for_good(self) -> None:
        """A daemon going down takes its client along, and starts no other afterwards."""
        await self._start()
        self.server._detach_tunnel()
        self.assertFalse(_running(_pids(self.client)[0]))
        self.assertIsNone(self.server._start_tunnel())
        self.assertEqual(len(_pids(self.client)), 1)

    async def test_stop_during_a_restart_leaves_no_client(self) -> None:
        """A tunnel start still in flight when the server stops ends without a client."""
        await self._start()
        slow = 'echo "$$" >> "$0.pids"\nsleep 1\necho "kiss-relay: ready https://slow.example.test"'
        _script(self.client.parent, "kiss-relay", slow + "\nexec sleep 300\n")
        with ThreadPoolExecutor(1) as pool:
            starting = pool.submit(self.server._start_tunnel)
            await asyncio.to_thread(_wait_until, lambda: len(_pids(self.client)) == 2)
            await asyncio.to_thread(self.server._stop_tunnel)
            self.assertIsNone(await asyncio.to_thread(starting.result))
        self.assertFalse(any(map(_running, _pids(self.client))))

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
        self.assertEqual(self._advertised(), "https://t1.example.test")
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

SLOW_TUNNEL = """\
import sys, time
time.sleep(1.5)
sys.stderr.write("https://slow.trycloudflare.com\\n")
sys.stderr.flush()
time.sleep(300)
"""
"""A ``cloudflared`` whose quick tunnel takes a second and a half to come up."""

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
[ -e "$0.silent" ] || echo "{LOGIN_PROMPT}" >&2
[ -e "$0.late" ] && trap 'approved=1' TERM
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
approved it at that very moment).  ``client`` is ready at once under the
saved name; without saved credentials, or with ones the relay no longer
accepts (while ``<script>.expired`` exists), it prints the prompt and waits
for a login of its own.
"""


async def _frame(ws: Any, kind: str) -> dict[str, Any]:
    """The daemon's next frame of type *kind*."""
    async with asyncio.timeout(30):
        while True:
            frame = dict(json.loads(await ws.recv()))
            if frame["type"] == kind:
                return frame


async def _frames(ws: Any, *kinds: str) -> list[dict[str, Any]]:
    """The daemon's next frame of each of *kinds*, in the order of *kinds*.

    For what a command is answered with and what every page is told because
    of it: the reply comes from the worker thread that served the command,
    the event through the daemon's printer, and either reaches the page
    first.  One frame of each kind is kept as it comes (two :func:`_frame`
    in a row would drop the one that came before the one waited for).
    """
    found: dict[str, dict[str, Any]] = {}
    async with asyncio.timeout(30):
        while len(found) < len(kinds):
            frame = dict(json.loads(await ws.recv()))
            if frame["type"] in kinds and frame["type"] not in found:
                found[frame["type"]] = frame
    return [found[kind] for kind in kinds]


async def _ask(ws: Any, command: str, **fields: str) -> dict[str, Any]:
    """Send the settings command *command* with *fields*; return the daemon's reply to it."""
    await ws.send(json.dumps({"type": command, **fields}))
    return await _frame(ws, "tunnelLogin" if command == "startTunnelLogin" else "tunnelStatus")


async def _remote_urls(ws: Any, url: str) -> list[dict[str, Any]]:
    """The ``remote_url`` frames the daemon broadcasts, up to the one that announces *url*."""
    frames: list[dict[str, Any]] = []
    while not frames or frames[-1]["url"] != url:
        frames.append(await _frame(ws, "remote_url"))
    return frames


async def _ask_for_switch(
    ws: Any, url: str, command: str, /, **fields: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Send *command*, which replaces the tunnel; return its reply and the ``remote_url`` frames.

    The frames are the ones broadcast up to the one that announces *url*
    (positional only: a command has a ``url`` field of its own).
    The reply comes from the worker thread that asked for the switch, the
    broadcasts from the event loop that makes it: a thread kept waiting
    answers after the old address was withdrawn, or after the new tunnel
    is up.  So the frames of both kinds are kept as they come, whichever
    is first (:func:`_ask` would drop a broadcast that precedes the reply).
    """
    await ws.send(json.dumps({"type": command, **fields}))
    reply: dict[str, Any] | None = None
    urls: list[dict[str, Any]] = []
    async with asyncio.timeout(30):
        while reply is None or not urls or urls[-1]["url"] != url:
            frame = dict(json.loads(await ws.recv()))
            if frame["type"] == "tunnelStatus" and reply is None:
                reply = frame
            elif frame["type"] == "remote_url":
                urls.append(frame)
    return reply, urls


class TestTunnelSettings(IsolatedAsyncioTestCase):
    """The Settings sheet's tunnel commands, sent by a page to a running server."""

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
        """A server on the settings as they are, not started yet; stopped when the test ends."""
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=find_free_port(),
            work_dir=str(self.tmp_path),
            use_tunnel=use_tunnel,
            url_file=self.url_file,
            local_endpoint_file=self.tmp_path / "local-endpoint.json",
            ntfy_base_url=unroutable_base_url(),
            scheduler=False,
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

    def _advertised(self) -> str | None:
        """The tunnel URL in the server's URL file."""
        tunnel: str | None = json.loads(self.url_file.read_text()).get("tunnel")
        return tunnel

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
        self.assertEqual(self._advertised(), FUNNEL_URL)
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
        self.assertEqual(self._advertised(), QUICK_URL)

    async def test_tunnel_runs_only_while_somebody_is_signed_in(self) -> None:
        """The watchdog stops cloudflared once the sign-in is gone and starts it when it is back."""
        sign_in(self.home)
        page = await self._start()
        cloudflared = self.server._tunnel_proc
        assert cloudflared is not None
        tunnel_backends.logout()  # as ``kiss-relay logout`` in a terminal
        await self.server._check_and_restart_tunnel()
        self.assertIsNotNone(cloudflared.poll(), "cloudflared was left running")
        self.assertIsNone(self._advertised())
        self.assertIn("Okta); terminating the live cloudflared tunnel", self.caplog.text)
        status = await _ask(page, "getTunnelStatus")
        self.assertEqual((status["url"], status["signInRequired"]), ("", True))
        await self.server._check_and_restart_tunnel()  # nor does a later tick start one
        self.assertIsNone(self.server._tunnel_proc)
        sign_in(self.home)
        await self.server._check_and_restart_tunnel()
        self.assertEqual(self._advertised(), QUICK_URL)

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
            " with Google or Okta); refusing to start the tunnel",
            self.caplog.text,
        )
        status = await _ask(page, "setTunnelMode", mode="tailscale")
        self.assertEqual(
            (status["mode"], status["url"], status["error"]), ("cloudflare", "", "Sign in first.")
        )
        self.assertEqual((status["account"], status["signInRequired"]), ("", True))
        await self.server._check_and_restart_tunnel()  # no tick starts a tunnel for nobody
        self.assertIsNone(self.server._tunnel_proc)
        self.assertIsNone(self._advertised())

        asked = {"provider": "okta", "server": "https://relay.example.test/", "name": "mybox"}
        prompt = await _ask(page, "startTunnelLogin", **asked)
        self.assertEqual(
            prompt,
            {
                "type": "tunnelLogin",
                "url": "https://idp.example.test/activate",
                "code": "WDJBMJHT",
                "completeUrl": "https://idp.example.test/activate?user_code=WDJBMJHT",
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
        # The same request again is answered by the login that waits, not by a second one.
        self.assertEqual(await _ask(page, "startTunnelLogin", **asked), prompt)
        self.assertEqual(len(_pids(self.relay)), 1)

        # The sign-in picks no mode: the one in force, the free tunnel, starts.
        Path(f"{self.relay}.approve").touch()
        # The machine has an owner now, which its pages are told before the tunnel is replaced.
        told = await _frame(page, "users")
        self.assertEqual(
            (told["me"], told["isOwner"], told["chat"], [user["email"] for user in told["users"]]),
            ("jane@example.test", True, True, ["jane@example.test"]),
        )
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
        self.assertEqual(self._advertised(), QUICK_URL)

        # The sign-in stays while another one waits for its user, and when the daemon
        # stops (cancel_login): only a login that still waits is abandoned.
        Path(f"{self.relay}.approve").unlink()
        await _ask(page, "startTunnelLogin", **{**asked, "name": "otherbox"})
        self.assertEqual(tunnel_backends.account(), "jane@example.test")
        tunnel_backends.cancel_login()
        self.assertEqual(tunnel_backends.account(), "jane@example.test")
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
        await _ask(page, "startTunnelLogin", provider="google", server="https://relay.example.test")
        await _remote_urls(page, "https://mybox-2.example.test")
        # The old client is stopped as the switch is asked for, on a thread of its own:
        # it is dead by now, and reaped (until then its pid still answers) a moment later.
        await asyncio.to_thread(_wait_until, lambda: not _running(client))
        self.assertEqual(load_config()["kiss_relay_name"], "mybox-2")
        status = await _ask(page, "getTunnelStatus")
        self.assertEqual((status["name"], status["provider"]), ("mybox-2", "google"))

        # Signing out stops the tunnel at once; the password stays, for the devices on the LAN.
        client = _pids(self.relay)[-1]
        await page.send(json.dumps({"type": "tunnelLogout"}))
        # Nobody owns the machine any more: its pages are told and the sheet is answered,
        # whichever comes first.
        told, status = await _frames(page, "users", "tunnelStatus")
        self.assertEqual((told["me"], told["chat"], told["users"]), ("", False, []))
        self.assertEqual(
            (status["account"], status["provider"], status["url"], status["signInRequired"]),
            ("", "", "", True),
        )
        self.assertNotIn("error", status)
        await asyncio.to_thread(_wait_until, lambda: self._advertised() is None)
        await asyncio.to_thread(_wait_until, lambda: not _running(client))
        self.assertEqual(list((self.home / "relay").iterdir()), [])
        config = load_config()
        self.assertEqual(config["remote_password"], PASSWORD)
        self.assertEqual(config["tunnel_provider"], "kiss-relay")
        await self.server._check_and_restart_tunnel()
        self.assertEqual(_pids(self.relay)[-1], client, "a client was run for nobody")

    async def _refused(self, page: Any, **fields: str) -> str:
        """Why the daemon started no sign-in for *fields* (with Google, unless they say)."""
        reply = await _ask(page, "startTunnelLogin", **{"provider": "google", **fields})
        self.assertEqual(set(reply), {"type", "error"})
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
        self.assertFalse(_running(_pids(self.relay)[-1]), "the silent client was left running")
        self.assertEqual((await self._settled(page))["loginError"], silent)
        Path(f"{self.relay}.silent").unlink()

        # A sign-in for other values replaces the one that waits for its user, for good: one
        # that is approved at the very moment it is replaced still changes no setting.
        Path(f"{self.relay}.late").touch()
        other = {"server": "https://other.example.test", "name": "one"}
        await _ask(page, "startTunnelLogin", provider="google", **other)
        replaced = _pids(self.relay)[-1]
        await _ask(page, "startTunnelLogin", provider="okta", **other)
        self.assertFalse(_running(replaced), "the replaced sign-in was left waiting")
        self.assertEqual(_args(self.relay)[4], "okta")
        status = await _ask(page, "getTunnelStatus")
        self.assertEqual(
            (status["mode"], status["login"], status["loginError"]), ("cloudflare", "pending", "")
        )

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
        await self.server.stop_async()  # a daemon that stops abandons the sign-in that waits
        self.assertFalse(_running(_pids(self.relay)[-1]), "the sign-in outlived the daemon")

    async def test_client_of_a_sign_in_comes_from_the_server_in_force_alone(self) -> None:
        """A page's server address is where the client signs in, never where it is fetched from.

        A machine without a client downloads the one of the tunnel server its settings name.
        A daemon that stops during that download runs no client afterwards.
        """
        self.relay.unlink()
        self.monkeypatch.setenv("PATH", f"{self.bin_dir}{os.pathsep}{os.defpath}")
        in_force, typed = _Relay(), _Relay()
        for relay in (in_force, typed):
            threading.Thread(target=relay.serve_forever, daemon=True).start()
            self.addCleanup(relay.server_close)
            self.addCleanup(relay.shutdown)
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
        await self.server.stop_async()
        in_force.proceed.set()
        # start_login holds the lock from before the download until its client runs or not.
        await asyncio.to_thread(tunnel_backends._login_lock.acquire)
        tunnel_backends._login_lock.release()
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

    async def test_mode_picked_during_a_tunnel_check_is_switched_to_as_it_ends(self) -> None:
        """A switch asked for while the watchdog restarts the tunnel follows in that check."""
        sign_in(self.home)
        page = await self._start()
        dead = self.server._tunnel_proc
        assert dead is not None
        install_fake_cloudflared(self.bin_dir, SLOW_TUNNEL)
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
        status = await _ask(page, "setTunnelMode", mode="tailscale")
        self.assertEqual((status["mode"], status.get("error")), ("tailscale", None))
        # While the switch waits for the check, no status names the tunnel it will replace.
        while not (status := await _ask(page, "getTunnelStatus"))["url"]:
            await asyncio.sleep(0.05)
        self.assertEqual(status["url"], FUNNEL_URL)
        await check
        self.assertIs(self.server._tunnel_check_task, check, "the switch waited for a tick")
        self.assertIsNotNone(slow.poll(), "the cloudflared of the check was left running")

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
        await asyncio.to_thread(_wait_until, lambda: not _running(waited))
        self.assertEqual(self._advertised(), "https://mybox.example.test")
