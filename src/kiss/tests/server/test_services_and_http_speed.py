# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End to end: a daemon's ``services.d`` helpers, its page, and its gzip / immutable-media answers.

A real kiss-web daemon runs in its own process and ``KISS_HOME``
(:func:`kiss.tests.remote_daemon.start_remote_daemon`) and is reached over
plain HTTP on loopback, the way a browser on the same machine, or the s10s
hub's relay agent, reaches it.  It is stopped with ``SIGTERM``, as systemd or
launchd stop it.

The page's template and the answers the daemon stores for hashed media URLs
(:class:`kiss.server.http_speed.StoredAnswers`) are asked of a daemon in the
test's own process (:class:`Served`), over a copy of the app's files that a
test may change, and through plain sockets: a request is written, exactly
one answer is read, and the next request goes out on the same connection.

Not reached here: :class:`kiss.server.http_speed.GzipCache` dropping its
oldest entries (64 MB of distinct compressed bodies) or a compression that
fails while a second request waits for it (gzip of bytes in memory does not
fail), the restart delay going back to one second after a
service ran for a minute, the races :class:`kiss.server.services.Services`
guards against (``start`` after ``stop``, a service spawned or exiting in the
instant the daemon stops), and a connection made without a TLS context (every
listener of a daemon has one), which has no transport under its own.
"""

from __future__ import annotations

import _thread
import asyncio
import contextlib
import gzip
import hashlib
import http.client
import io
import ipaddress
import json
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
from pathlib import Path
from typing import Any

import pytest
from websockets.http11 import MAX_LINE_LENGTH, MAX_NUM_HEADERS

from kiss.core.user_config import save_config
from kiss.server import helpers, http_speed, web_server
from kiss.server.helpers import MEDIA_DIR, media_bytes
from kiss.server.http_speed import IMMUTABLE
from kiss.server.services import Services
from kiss.server.speech import MODEL_NAME
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import (
    is_root,
    nproc_limit_lowered_to_one,
    posix_only,
    source_pinned_env,
    thread_start_can_be_starved,
)
from kiss.tests.remote_daemon import RemoteDaemon, start_remote_daemon
from kiss.tests.server.conftest import no_verify_ssl

RECORDER = """#!/bin/sh
cp "$KISS_HOME/sorcar-local.json" "$KISS_HOME/endpoint-seen.tmp"
mv "$KISS_HOME/endpoint-seen.tmp" "$KISS_HOME/endpoint-seen.json"
echo "started $$ in $(pwd)"
exec sleep 600
"""
FLAKY = """#!/bin/sh
echo run >> "$KISS_HOME/flaky-runs"
exit 3
"""
HIDDEN = """#!/bin/sh
touch "$KISS_HOME/hidden-ran"
"""
FORKER = """#!/bin/sh
sleep 600 &
echo $! >> "$KISS_HOME/forker-children"
"""  # breaks the rule that a service stays in the foreground
STAYER = """#!/bin/sh
trap 'echo asked >> "$KISS_HOME/stayer-asked"' TERM
echo $$ > "$KISS_HOME/stayer-pid"
i=0
while [ $i -lt 180 ]; do sleep 1 & wait; i=$((i + 1)); done
"""  # records a SIGTERM and lives on (3 minutes at most): only SIGKILL ends it sooner
OWNER = """import time
from kiss.server.services import Services
Services().start()
time.sleep(600)
"""  # a daemon as far as its services can tell
PID_1 = """import os, subprocess, time
from kiss.server.services import Services
services = Services()
services.start()
while not os.path.exists(os.environ["KISS_HOME"] + "/flaky-runs"):
    time.sleep(0.05)
services.stop()
print(subprocess.run(["ps", "-A", "-o", "stat="], capture_output=True, text=True).stdout)
"""  # prints the state of every process left in its PID namespace
PIPED = f"""#!/bin/sh
exec "{sys.executable}" -c 'import os, time
print("blocking", os.get_blocking(1), flush=True)
time.sleep(600)'
"""  # logs whether a write to its log waits for a slow reader


def wait_until(check: Callable[[], Any], seconds: float = 30.0) -> Any:
    """Poll *check* until it returns something truthy."""
    deadline = time.monotonic() + seconds
    while not (result := check()):
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.1)
    return result


def text_of(path: Path) -> str:
    """The file's text, or ``""`` while it does not exist."""
    return path.read_text() if path.is_file() else ""


def alive(pid: int) -> bool:
    """Whether process *pid* still runs (a zombie waiting to be reaped does not).

    ``ps`` rather than ``/proc``, which macOS does not have: its state
    column starts with ``Z`` for a zombie and is empty for a pid that
    is gone.
    """
    probe = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=30
    )
    # Exit status 1 with no output is "no such process"; anything else is a broken probe.
    assert probe.returncode in (0, 1) and not probe.stderr.strip(), f"ps failed: {probe}"
    state = probe.stdout.strip()
    return bool(state) and not state.startswith("Z")


def executable(path: Path, text: str) -> None:
    """Write a script and make it executable."""
    path.write_text(text)
    path.chmod(0o755)


def stop(daemon: RemoteDaemon) -> None:
    """Stop the daemon as its service manager does, and wait for it to exit."""
    daemon.process.send_signal(signal.SIGTERM)
    try:
        daemon.process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        daemon.stop()
        raise


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """The daemon's ``KISS_HOME``."""
    return tmp_path / "home"


@posix_only("sh scripts and process groups")
@pytest.mark.skipif(not thread_start_can_be_starved(), reason="Thread.start cannot be starved")
def test_a_service_thread_that_cannot_start_leaves_the_supervisor_usable(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A supervising thread the OS refuses is not kept: ``stop`` and a retried ``start`` work."""
    services = home / "services.d"
    services.mkdir(parents=True)
    executable(
        services / "recorder", "#!/bin/sh\ntouch \"$KISS_HOME/recorder-ran\"\nexec sleep 600\n"
    )
    monkeypatch.setenv("KISS_HOME", str(home))
    supervisor = Services()
    try:
        with nproc_limit_lowered_to_one(), pytest.raises(RuntimeError, match="can't start"):
            supervisor.start()
        assert supervisor.threads == []  # the thread that never started is not joined later
        supervisor.start()  # the failure did not count as "already started"
        assert len(supervisor.threads) == 1
        wait_until(lambda: (home / "recorder-ran").exists())
    finally:
        supervisor.stop()  # must not raise for a thread that never started
    assert not any(thread.is_alive() for thread in supervisor.threads)


@posix_only("chmod-based permission denial")
@pytest.mark.skipif(is_root(), reason="root ignores directory permissions")
def test_a_services_directory_that_cannot_be_read_starts_nothing(
    home: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The daemon's startup calls ``start``: it logs the directory it cannot list and returns."""
    services = home / "services.d"
    services.mkdir(parents=True)
    executable(services / "helper", "#!/bin/sh\nexec sleep 600\n")
    services.chmod(0)
    monkeypatch.setenv("KISS_HOME", str(home))
    supervisor = Services()
    try:
        supervisor.start()
        assert supervisor.threads == []
        assert f"Services directory {services} cannot be read" in caplog.text
    finally:
        supervisor.stop()
        services.chmod(0o755)  # pytest removes the directory


@pytest.fixture
def log_fifo(home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The log of the service ``piped`` of *home*, made a FIFO before the service first runs."""
    services = home / "services.d"
    services.mkdir(parents=True)
    executable(services / "piped", PIPED)
    fifo = home / "logs" / "services" / "piped.log"
    fifo.parent.mkdir(parents=True)
    os.mkfifo(fifo)
    monkeypatch.setenv("KISS_HOME", str(home))
    return fifo


@posix_only("a FIFO")
def test_a_log_fifo_nobody_reads_does_not_block_stop(
    log_fifo: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Opening such a log waits for a reader without limit: ``stop`` must not wait behind it."""
    supervisor = Services()
    supervisor.start()
    stopper = threading.Thread(target=supervisor.stop, daemon=True)
    try:
        with contextlib.suppress(AssertionError):  # an open that waits logs nothing
            wait_until(lambda: "Service piped could not start" in caplog.text, seconds=5)
        stopper.start()
        stopper.join(timeout=10)
        assert not stopper.is_alive(), "stop() waits for a reader of the service's log"
        assert not any(thread.is_alive() for thread in supervisor.threads)
    finally:
        # A reader lets an open that waits for one return, so that a
        # regression fails above without leaving its thread and lock behind.
        reader = os.open(log_fifo, os.O_RDONLY | os.O_NONBLOCK)
        supervisor.stop()
        os.close(reader)


@posix_only("a FIFO, sh scripts and process groups")
def test_a_service_writes_to_a_log_fifo_that_has_a_reader(log_fifo: Path) -> None:
    """The service starts at once, and its writes wait for the reader as on any pipe."""
    reader = os.open(log_fifo, os.O_RDONLY | os.O_NONBLOCK)
    supervisor = Services()
    try:
        supervisor.start()
        assert select.select([reader], [], [], 30)[0], "the service wrote nothing to its log"
        assert os.read(reader, 100) == b"blocking True\n"
    finally:
        supervisor.stop()
        os.close(reader)


@posix_only("sh scripts, process groups and ps")
def test_the_daemon_runs_its_services_while_it_runs(home: Path) -> None:
    services = home / "services.d"
    services.mkdir(parents=True)
    executable(services / "recorder", RECORDER)
    executable(services / "flaky", FLAKY)
    executable(services / "forker", FORKER)
    executable(services / "broken", "#!/nonexistent/interpreter\n")  # cannot start
    executable(services / ".hidden", HIDDEN)  # dot files are not services
    (services / "notes.txt").write_text("not executable\n")
    (services / "subdir").mkdir()
    daemon = start_remote_daemon(home)
    try:
        # Started once the endpoint file it reads is written, in KISS_HOME.
        seen = wait_until(lambda: text_of(home / "endpoint-seen.json"))
        assert json.loads(seen)["pid"] == daemon.pid
        log = home / "logs" / "services" / "recorder.log"
        match = wait_until(lambda: re.search(r"started (\d+) in (.*)", text_of(log)))
        recorder, cwd = int(match.group(1)), match.group(2)
        assert Path(cwd).resolve() == home.resolve() and alive(recorder)
        # A service that exits is started again (after 1 s, then 2 s, ...).
        wait_until(lambda: len(text_of(home / "flaky-runs").split()) >= 2)
        assert not (home / "hidden-ran").exists()
        # What a service leaves running when it exits is stopped with it.
        child = int(wait_until(lambda: text_of(home / "forker-children").split())[0])
        wait_until(lambda: not alive(child), 20)
    finally:
        stop(daemon)
    # Stopping the daemon stops its services, and nothing restarts them.
    wait_until(lambda: not alive(recorder), 20)
    runs = (home / "flaky-runs").read_text()
    time.sleep(2.5)
    assert (home / "flaky-runs").read_text() == runs


@posix_only("sh scripts, process groups and ps")
def test_services_die_with_a_daemon_that_is_killed(home: Path) -> None:
    """A daemon that dies without ``stop`` (SIGKILL) still takes its services with it."""
    (home / "services.d").mkdir(parents=True)
    executable(home / "services.d" / "stayer", STAYER)
    owner = subprocess.Popen(
        [sys.executable, "-c", OWNER], env=source_pinned_env(KISS_HOME=str(home))
    )
    try:
        stayer = int(wait_until(lambda: text_of(home / "stayer-pid").strip()))
        assert alive(stayer)
        owner.kill()
        owner.wait(timeout=60)
        # Its pid is not ours to signal: a stayer nothing kills ends itself after 3 minutes.
        wait_until(lambda: not alive(stayer), 60)
        assert text_of(home / "stayer-asked")  # asked to stop first, killed for staying
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=60)


@posix_only("sh scripts and ps")
def test_a_daemon_that_is_pid_1_leaves_no_zombie_service(home: Path) -> None:
    """As PID 1 (a container without an init) the daemon reaps no orphan: a service leaves none."""
    namespace = ["unshare", "-Urpf", "--kill-child", "--mount-proc"]
    try:
        subprocess.run([*namespace, "true"], capture_output=True, check=True, timeout=60)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("no unprivileged PID namespace here")
    (home / "services.d").mkdir(parents=True)
    executable(home / "services.d" / "flaky", FLAKY)
    states = subprocess.run(
        [*namespace, sys.executable, "-c", PID_1],
        env=source_pinned_env(KISS_HOME=str(home)),
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout.split()
    assert states and not any(state.startswith("Z") for state in states)


def get(port: int, target: str, accept_encoding: str = "") -> tuple[int, dict[str, str], bytes]:
    """One GET from a browser on this machine (``Accept-Encoding: identity`` when none given)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    headers = {"Accept-Encoding": accept_encoding} if accept_encoding else {}
    conn.request("GET", target, headers=headers)
    response = conn.getresponse()
    body = response.read()
    conn.close()
    return response.status, {k.lower(): v for k, v in response.getheaders()}, body


@pytest.fixture
def daemon(home: Path) -> Iterator[RemoteDaemon]:
    """A daemon with no services."""
    running = start_remote_daemon(home)
    yield running
    stop(running)


def test_text_answers_are_compressed_and_hashed_media_kept(daemon: RemoteDaemon) -> None:
    status, headers, body = get(daemon.port, "/", "gzip, deflate, br")
    assert (status, headers["content-encoding"]) == (200, "gzip")
    assert headers["vary"] == "Accept-Encoding"
    assert int(headers["content-length"]) == len(body) and "no-store" in headers["cache-control"]
    page = gzip.decompress(body).decode()
    main_js = re.search(r'src="(/media/main\.js\?v=[0-9a-f]+)"', page)
    assert main_js is not None
    original = media_bytes("main.js")
    # A hashed media URL: compressed, and the browser may keep it for a year.
    status, headers, body = get(daemon.port, main_js.group(1), "gzip")
    assert (status, headers["content-encoding"]) == (200, "gzip")
    assert headers["cache-control"] == IMMUTABLE
    assert "pragma" not in headers and "expires" not in headers
    assert gzip.decompress(body) == original and len(body) < len(original) / 2
    # A browser that does not take gzip (or refuses it with q=0) gets the bytes as they are.
    # The space before ``q=`` may be a tab (RFC 9110 5.6.3).
    for accept in ("", "gzip;q=0", "gzip;\tq=0", "br"):
        status, headers, body = get(daemon.port, main_js.group(1), accept)
        assert (status, body, headers["cache-control"]) == (200, original, IMMUTABLE)
        assert "content-encoding" not in headers and headers["vary"] == "Accept-Encoding"
        # The parser's answer closes its connection; the next ones are the stored answer.
        assert headers.get("connection") == ("close" if accept == "" else None)
    assert get(daemon.port, main_js.group(1), "gzip;q=junk")[1]["content-encoding"] == "gzip"
    # ``*`` admits every coding not listed (RFC 9110 12.5.3) -- gzip
    # included -- unless a ``gzip`` member of its own refuses it.
    for accept in ("*", "br, *;q=0.5", "*, gzip;q=junk"):
        assert get(daemon.port, main_js.group(1), accept)[1]["content-encoding"] == "gzip", accept
    for accept in ("*;q=0", "*; \tq=0", "gzip;q=0, *", "*, gzip;q=0"):
        assert "content-encoding" not in get(daemon.port, main_js.group(1), accept)[1], accept
    # The coding list may come as several header lines.
    conn = http.client.HTTPConnection("127.0.0.1", daemon.port, timeout=30)
    conn.putrequest("GET", main_js.group(1), skip_accept_encoding=True)
    conn.putheader("Accept-Encoding", "br")
    conn.putheader("Accept-Encoding", "gzip")
    conn.endheaders()
    response = conn.getresponse()
    assert (response.status, response.getheader("Content-Encoding")) == (200, "gzip")
    assert gzip.decompress(response.read()) == original
    conn.close()
    # Without its hash the same file stays uncached; a small file is not worth compressing.
    status, headers, body = get(daemon.port, "/media/main.js", "gzip")
    assert (headers["content-encoding"], "no-store" in headers["cache-control"]) == ("gzip", True)
    status, headers, body = get(daemon.port, "/media/brand.css", "gzip")
    assert (status, body) == (200, (MEDIA_DIR / "brand.css").read_bytes())
    assert "content-encoding" not in headers
    # An answer other than 200 is left alone.
    status, headers, _ = get(daemon.port, "/media/no-such-file.js", "gzip")
    assert status != 200 and "content-encoding" not in headers


CLOSE = b"Connection: close\r\n"
"""The field of every answer of the parser, which then closes; a stored answer goes without it."""


def request(target: str, *fields: str, method: str = "GET") -> bytes:
    """One HTTP/1.1 request without a body, as a browser writes it to its connection."""
    return "\r\n".join([f"{method} {target} HTTP/1.1", "Host: localhost", *fields, "", ""]).encode()


@contextlib.contextmanager
def connected(
    port: int, host: str = "127.0.0.1", tls: bool = False
) -> Iterator[io.BufferedRWPair]:
    """A connection to the daemon at *port*, as a file of the bytes that go either way."""
    sock = socket.create_connection((host, port), timeout=30)
    if tls:
        sock = no_verify_ssl().wrap_socket(sock)
    with sock, sock.makefile("rwb") as wire:
        yield wire


def ask(wire: io.BufferedRWPair, data: bytes) -> bytes:
    """Send *data* and read exactly one answer: its head, and the body of its ``Content-Length``."""
    wire.write(data)
    wire.flush()
    head = b""
    while not head.endswith(b"\r\n\r\n"):
        line = wire.readline()
        assert line, f"the connection ended after {head!r}"
        head += line
    return head + wire.read(int(head.lower().partition(b"content-length:")[2].split()[0]))


def last(wire: io.BufferedRWPair, data: bytes) -> bytes:
    """Send *data* and read all the daemon sends before it closes the connection."""
    wire.write(data)
    wire.flush()
    return wire.read()


def once(port: int, data: bytes, host: str = "127.0.0.1", tls: bool = False) -> bytes:
    """All the daemon sends for *data* on a connection of its own, which it has to close."""
    with connected(port, host, tls) as wire:
        return last(wire, data)


def head_of(answer: bytes) -> bytes:
    """The head of one answer: its status line and its fields."""
    return answer[: answer.index(b"\r\n\r\n") + 2]


def body_of(answer: bytes) -> bytes:
    """The body of one answer."""
    return answer[answer.index(b"\r\n\r\n") + 4 :]


def stored(parsed: bytes) -> bytes:
    """What the store sends where the parser answered *parsed*: the same bytes less ``CLOSE``."""
    assert CLOSE in head_of(parsed)
    return parsed.replace(CLOSE, b"", 1)


def is_stored(port: int, url: str) -> bool:
    """Whether a GET of *url* is answered from the store (if not, it is from now on, room given)."""
    with connected(port) as wire:
        return CLOSE not in head_of(ask(wire, request(url)))


def hashed_url(page: str, name: str) -> str:
    """The one URL by which *page* names the app's file *name*: with the hash of its bytes."""
    urls: set[str] = set(re.findall(rf'"(/media/{re.escape(name)}\?v=[0-9a-f]{{16}})"', page))
    (url,) = urls
    return url


def lan_address() -> str | None:
    """An address of this machine other than loopback (no packet is sent), or ``None``."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            address = str(probe.getsockname()[0])
    except OSError:
        return None
    return None if ipaddress.ip_address(address).is_loopback else address


class Served:
    """A daemon in this process: its loop runs in a thread, the app's files are the copy *media*."""

    def __init__(self, folder: Path, media: Path) -> None:
        self.media = media
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.server = RemoteAccessServer(
            port=0, work_dir=str(folder), url_file=folder / "remote-url.json",
            local_endpoint_file=folder / "sorcar-local.json",
        )
        self.thread.start()
        self.call(self.server.start_async())
        self.port = self.server.port

    def call(self, work: Coroutine[Any, Any, None]) -> None:
        """Run *work* on the daemon's loop, for a minute at most."""
        asyncio.run_coroutine_threadsafe(work, self.loop).result(60)

    def add(self, name: str, size: int) -> str:
        """Add an app file of *size* bytes that no daemon has served, and return its hashed URL."""
        data = uuid.uuid4().hex.encode().ljust(size, b"x")
        (self.media / name).write_bytes(data)
        return f"/media/{name}?v={hashlib.sha256(data).hexdigest()[:16]}"

    def stop(self) -> None:
        """Stop the daemon, then its loop and thread; a second call does nothing."""
        if self.thread.is_alive():
            self.call(self.server.stop_async())
            self.call(self.loop.shutdown_default_executor())
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join()
            self.loop.close()


@pytest.fixture
def served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Served]:
    """A daemon in this process, whose ``main.js`` and ``main.css`` no daemon has served before."""
    media = tmp_path / "media"
    shutil.copytree(MEDIA_DIR, media)
    for name in ("main.js", "main.css"):  # the store is the process's: these URLs are not in it
        with (media / name).open("a") as file:
            file.write(f"/* {uuid.uuid4()} */")
    monkeypatch.setattr(helpers, "MEDIA_DIR", media)
    monkeypatch.setattr(web_server, "MEDIA_DIR", media)
    interval = sys.getswitchinterval()  # a daemon shortens it for its process, and leaves it so
    try:
        running = Served(tmp_path, media)
        try:
            yield running
        finally:
            running.stop()
    finally:
        sys.setswitchinterval(interval)


def test_the_page_is_its_template_filled_as_the_file_is_now(served: Served) -> None:
    """No slot is left, the daemon serves that text, and a change of the file shows at once."""
    page = web_server._build_html()
    assert web_server._build_html() == page and not re.search(r"\{\{[A-Z_]+\}\}", page)
    for _ in range(2):
        assert body_of(once(served.port, request("/"))) == page.encode()
    with (served.media / "chat.html").open("a") as template:
        template.write("<!-- {{NO_SUCH_SLOT}} -->")
    changed = page + "<!-- {{NO_SUCH_SLOT}} -->"  # a slot nothing fills stays as it is written
    assert web_server._build_html() == changed
    assert body_of(once(served.port, request("/"))) == changed.encode()


def packed_key(name: str) -> bytes:
    """The key under which the compressed bytes of the app's file *name* are kept."""
    return hashlib.sha256(media_bytes(name)).digest()


def test_a_warmed_daemon_has_compressed_what_the_first_browser_asks_for(served: Served) -> None:
    """The page and the files it loads are compressed by the warm-up; their requests add nothing."""
    with (served.media / "vosk.js").open("a") as file:  # loaded on demand; a copy nobody compressed
        file.write(f"/* {uuid.uuid4()} */")
    kept = http_speed._GZIP.entries
    assert packed_key("main.js") not in kept and packed_key("main.css") not in kept
    web_server.warm_page()
    page = web_server._build_html()
    packed = {name: kept[packed_key(name)] for name in ("main.js", "main.css")}
    assert gzip.decompress(packed["main.js"]) == media_bytes("main.js")
    assert gzip.decompress(kept[hashlib.sha256(page.encode()).digest()]) == page.encode()
    assert packed_key("vosk.js") not in kept, "a file loaded on demand waits for its request"
    assert packed_key("brand.css") not in kept, "a small file is not worth compressing"
    before = len(kept)
    for name, body in packed.items():
        answer = once(served.port, request(hashed_url(page, name), "Accept-Encoding: gzip"))
        assert body_of(answer) == body
    answer = once(served.port, request("/", "Accept-Encoding: gzip"))
    assert gzip.decompress(body_of(answer)) == page.encode()
    assert len(kept) == before, "the requests found every body compressed"


def _deny_thread_start(frame: object, event: str, arg: object) -> None:
    """Forbid the calling thread to start a new thread, before the system call."""
    if event == "c_call" and arg is _thread.start_joinable_thread:
        raise RuntimeError("thread creation is disabled")


def test_a_start_warms_the_page_in_a_thread_and_goes_on_where_it_gets_none(
    served: Served, caplog: pytest.LogCaptureFixture
) -> None:
    """The thread ``page-warm`` compresses the page; a thread the system refuses is only told."""
    kept = http_speed._GZIP.entries
    assert packed_key("main.js") not in kept
    web_server.warm_page_soon()
    for thread in threading.enumerate():
        if thread.name == "page-warm":
            thread.join(60)
    assert gzip.decompress(kept[packed_key("main.js")]) == media_bytes("main.js")
    with contextlib.ExitStack() as restore:
        if sys.platform == "win32":
            # Windows rejects a stack that large before Thread.start can try it.
            restore.callback(sys.setprofile, sys.getprofile())
            sys.setprofile(_deny_thread_start)
        else:
            restore.callback(threading.stack_size, threading.stack_size())
            threading.stack_size(2**48)  # a stack no mmap grants: ``Thread.start`` raises
        web_server.warm_page_soon()  # the daemon's start goes on from here
    assert "The page is not compressed ahead" in caplog.text
    page = web_server._build_html()
    answer = once(served.port, request("/", "Accept-Encoding: gzip"))
    assert gzip.decompress(body_of(answer)) == page.encode()


def compress_when_told(
    cache: http_speed.GzipCache, body: bytes, start: threading.Barrier, out: list[bytes],
) -> None:
    """Compress *body* with *cache* from the moment both threads are ready, and note the result."""
    start.wait()
    out.append(cache.compress(body))


def test_bytes_two_requests_ask_for_at_once_are_compressed_once() -> None:
    """The second caller waits for the compression under way and gets its result, the kept one."""
    cache = http_speed.GzipCache()
    body = b"".join(uuid.uuid4().hex.encode() for _ in range(100_000))  # 3.2 MB: some 0.1 s of gzip
    start = threading.Barrier(2)
    out: list[bytes] = []
    threads = [
        threading.Thread(target=compress_when_told, args=(cache, body, start, out))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    (kept,) = cache.entries.values()
    assert len(out) == 2 and out[0] is kept and out[1] is kept
    assert gzip.decompress(kept) == body and cache.size == len(kept) and not cache.under_way
    assert cache.compress(body) is kept


def test_a_stored_answer_is_the_parsers_and_leaves_the_connection_open(served: Served) -> None:
    """The parser answers a hashed file once and closes; then the connection answers, and stays."""
    page = once(served.port, request("/")).decode()
    script, style = hashed_url(page, "main.js"), hashed_url(page, "main.css")
    forms: tuple[tuple[str, ...], ...] = ((), ("Accept-Encoding: gzip",))
    parsed = {
        (url, form): once(served.port, request(url, *form))
        for form in forms for url in (script, style)
    }
    for form in forms:  # each is stored apart: a client is never sent the other's body
        body = body_of(parsed[script, form])
        assert (gzip.decompress(body) if form else body) == media_bytes("main.js")
        for tls in (False, True):
            with connected(served.port, tls=tls) as wire:
                for url, more in ((script, ()), (style, ()), (script, ("Connection: keep-alive",))):
                    assert ask(wire, request(url, *form, *more)) == stored(parsed[url, form])


def test_what_is_not_one_whole_get_of_a_stored_file_is_the_parsers(served: Served) -> None:
    """It answers as it did and closes, on a new connection and on one a stored answer left open."""
    port = served.port
    url = hashed_url(once(port, request("/")).decode(), "main.css")
    file = url.partition("?")[0]
    parsed = once(port, request(url))
    upgrade = (
        "Upgrade: websocket", "Connection: Upgrade",
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==", "Sec-WebSocket-Version: 13",
    )
    answers = {
        request(f"{file}?v={'0' * 16}"): parsed,  # not the hash of the file's bytes
        request(url, "Connection: close"): parsed,
        request(url, *upgrade): parsed,
        # Two requests at once, a body, HTTP/1.0: the parser hangs up on them.
        request(url) + request(url): b"",
        request(url, "Content-Length: 4") + b"\r\n\r\n": b"",
        request(url).replace(b"HTTP/1.1", b"HTTP/1.0"): b"",
        # A line longer, and more fields, than the parser reads: it hangs up on them as well.
        request(url, "X-Long: " + "x" * MAX_LINE_LENGTH): b"",
        request(url, *(f"X-{n}: y" for n in range(MAX_NUM_HEADERS))): b"",
    }
    for other in (request(file), request("/"), request("/sw.js"), request(url, method="HEAD")):
        answer = answers[other] = once(port, other)
        assert answer.startswith(b"HTTP/1.1 200 OK\r\n") and CLOSE in head_of(answer)
    assert answers[request(file)] != parsed and body_of(answers[request(file)]) == body_of(parsed)
    assert body_of(answers[request(url, method="HEAD")]) == b""
    for kept in (False, True):
        for data, answer in answers.items():
            with connected(port) as wire:
                if kept:
                    assert ask(wire, request(url)) == stored(parsed)
                assert last(wire, data) == answer, data
    data = request(url)
    with connected(port) as wire:  # not whole when its first line is: the parser waits for the rest
        wire.write(data[:-9])
        wire.flush()
        served.call(asyncio.sleep(0.2))
        assert last(wire, data[-9:]) == parsed
    with connected(port) as wire:  # a first line that comes in two pieces is answered all the same
        wire.write(data[:9])
        wire.flush()
        assert body_of(ask(wire, data[9:])) == body_of(parsed)
    with connected(port) as wire:  # the app's WebSocket opens on a connection that was left open
        assert ask(wire, request(url)) == stored(parsed)
        wire.write(request("/ws", *upgrade))
        wire.flush()
        assert wire.readline() == b"HTTP/1.1 101 Switching Protocols\r\n"


def test_a_stored_answer_is_sent_only_where_the_file_is_served(served: Served) -> None:
    """A peer on another address gets it while a remote password is set, else the refusal."""
    address = lan_address()
    if address is None:
        pytest.skip("this machine has no address but loopback")
    save_config({"remote_password": ""})
    url = hashed_url(once(served.port, request("/")).decode(), "main.css")
    parsed = once(served.port, request(url))
    refusal = once(served.port, request("/media/main.css"), address, tls=True)
    assert refusal.startswith(b"HTTP/1.1 403 Forbidden\r\n")
    assert once(served.port, request(url), address, tls=True) == refusal
    save_config({"remote_password": "correct-horse-battery-staple"})
    with connected(served.port, address, tls=True) as wire:
        assert ask(wire, request(url)) == stored(parsed)
        save_config({"remote_password": ""})  # asked of every request, not once of a connection
        assert last(wire, request(url)) == refusal


def test_the_store_keeps_the_answers_used_last_within_its_bytes(
    served: Served, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past ``STORED_BYTES`` the answer used longest ago leaves; a larger one is never kept."""
    monkeypatch.setattr(http_speed, "STORED_BYTES", 50_000)
    urls = {name: served.add(f"{name}.css", 60_000 if name == "d" else 20_000) for name in "abcd"}
    # Two of a, b and c fit: c pushes out b, which a was used after; b then pushes out a.
    kept = [is_stored(served.port, urls[name]) for name in "abacacbdd"]
    assert kept == [False, False, True, False, True, True, False, False, False]


def test_a_connection_is_answered_from_the_store_for_a_time_only(
    served: Served, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past ``_STORED_ANSWER_SECONDS`` of its life, its next request is the parser's."""
    url = hashed_url(once(served.port, request("/")).decode(), "main.css")
    parsed = once(served.port, request(url))
    monkeypatch.setattr(web_server, "_STORED_ANSWER_SECONDS", 1.0)
    with connected(served.port, tls=True) as wire:  # made before its TLS handshake is over
        began = time.monotonic()
        assert ask(wire, request(url)) == stored(parsed), "a young connection: from the store"
        time.sleep(began + 1.1 - time.monotonic())
        assert last(wire, request(url)) == parsed


def test_a_slow_tls_reader_gets_the_whole_wake_word_archive(daemon: RemoteDaemon) -> None:
    """The model must outlive websockets' 10 s close timeout behind a slow proxy."""
    archive = os.urandom(41 * 1024 * 1024)  # larger than the socket buffers at both ends
    cache = daemon.home / "models" / f"{MODEL_NAME}.tar.gz"
    cache.parent.mkdir(exist_ok=True)
    cache.write_bytes(archive)
    with connected(daemon.port, tls=True) as wire:
        wire.write(request("/voice-model.tar.gz"))
        wire.flush()
        status = wire.readline()
        assert status.startswith(b"HTTP/1.1 200 ")
        # An extra request from a proxy must not start the closing timer either.
        wire.write(request("/"))
        wire.flush()
        # TLS has handed the bytes to TCP, not necessarily to its reader.
        time.sleep(11)
        answer = status + wire.read()
    assert f"Content-Length: {len(archive)}\r\n".encode() in head_of(answer)
    body = body_of(answer)
    assert len(body) == len(archive)
    assert body == archive
    assert b"opening handshake failed" not in (daemon.home / "daemon-stderr.log").read_bytes()


def test_a_client_that_does_not_read_is_sent_one_stored_answer_at_a_time(served: Served) -> None:
    """While an answer waits to be written, the next request is the parser's, which closes."""
    if sys.platform == "win32":
        # Winsock queues the first 16 MB write even with a much smaller send buffer.
        # Disable that buffering so the transport still has bytes to write.
        assert served.server._ws_server is not None
        for listener in served.server._ws_server.sockets:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 0)
    url = served.add("big.css", 16_000_000)  # more than the socket buffers of both ends take
    parsed = once(served.port, request(url))
    for tls in (False, True):  # under TLS it is the socket's transport that has it unsent
        with connected(served.port, tls=tls) as wire:
            wire.write(request(url))
            wire.flush()
            first = wire.readline()  # the stored answer is under way
            both = first + last(wire, request(url))
            assert both.startswith(stored(parsed)) and both.endswith(parsed)
            assert len(both) == 2 * len(parsed) - len(CLOSE)


def test_a_changed_file_has_a_new_url_and_an_answer_of_its_own(served: Served) -> None:
    """The document names the new hash; what is stored for the old URL is not sent for the new."""
    old = hashed_url(once(served.port, request("/")).decode(), "main.css")
    before = once(served.port, request(old))
    with (served.media / "main.css").open("a") as file:
        file.write("/* changed */")
    new = hashed_url(once(served.port, request("/")).decode(), "main.css")
    after = once(served.port, request(new))
    assert new != old and body_of(after) == media_bytes("main.css") != body_of(before)
    with connected(served.port) as wire:
        assert ask(wire, request(new)) == stored(after)
        assert ask(wire, request(old)) == stored(before)


def test_stopping_the_daemon_closes_a_connection_a_stored_answer_left_open(served: Served) -> None:
    """Such a connection is idle in its opening handshake, which nothing else ends for minutes."""
    url = hashed_url(once(served.port, request("/")).decode(), "main.css")
    parsed = once(served.port, request(url))
    with connected(served.port) as wire, connected(served.port, tls=True) as secure:
        assert ask(wire, request(url)) == ask(secure, request(url)) == stored(parsed)
        served.stop()
        assert wire.read() == secure.read() == b""
