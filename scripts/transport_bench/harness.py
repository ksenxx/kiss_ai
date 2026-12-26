# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The processes of a transport benchmark: two real daemons, a stand-in model, the viewers.

``B`` is the daemon the benchmark's tasks run on; ``A`` is a second
daemon that has ``B`` registered as its machine ``box``, so a page of
``A`` watches a tab that runs on ``B`` across a machine link.  Every
process runs in a ``KISS_HOME`` and a ``HOME`` of its own under the
benchmark's temporary directory.

A *pair* names who talks to whom:

``page-ws``   a page on this machine: plain WebSocket on loopback (V8, ``page_viewer.mjs``).
``page-wss``  a page elsewhere (a phone): TLS, the password, permessage-deflate; it dials this
              machine's address on its network (:func:`network_host`), so the daemon sees a
              peer that is not loopback.
``local``     a local client (``run_agent``, the CLI, cron): ``local_viewer.py``.
``link``      a page of ``A`` watching a tab of ``B``: ``B`` -> link stream -> ``A`` -> page;
              ``A`` dials ``B`` at the network address too, as it dials another machine.
``browser``   a headless Chromium page running the real ``media/transport.js``.
"""

from __future__ import annotations

import json
import os
import queue
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PASSWORD = secrets.token_hex(24)
"""The remote password of both daemons, fresh per run: they listen on every interface.
Hexadecimal: it is a command-line argument of the daemons, and must not begin with a dash."""
MACHINE = "box"


@dataclass(frozen=True)
class Pair:
    """Who the viewers of a workload are and which daemon they connect to."""

    viewer: str
    """``page``, ``local`` or ``browser``."""
    daemon: str
    """``A`` or ``B``: the daemon the viewers connect to."""
    tls: bool = False
    machine: str = ""
    """The machine the viewers' tab runs on: "" for the viewers' own daemon."""


PAIRS = {
    "page-ws": Pair("page", "B"),
    "page-wss": Pair("page", "B", tls=True),
    "local": Pair("local", "B"),
    "link": Pair("page", "A", machine=MACHINE),
    "browser": Pair("browser", "B"),
    "browser-link": Pair("browser", "A", machine=MACHINE),
}


def network_host() -> str:
    """Return this machine's address on its network, ``127.0.0.1`` when it has none.

    A peer that dials it is to the daemon what a phone or another
    machine is: not loopback, so it needs the password and gets TLS
    and compression as any remote peer does, although its packets
    never leave this machine.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))  # picks the route; a datagram socket sends nothing
        except OSError:
            return "127.0.0.1"
        return str(probe.getsockname()[0])


def free_port() -> int:
    """Return a TCP port nothing listens on."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class Child:
    """A child process driven line by line; a thread queues what it prints."""

    quit_line = ""
    """The line that asks the child to end; without one the child is terminated."""

    def __init__(self, cmd: list[str], env: dict[str, str], log: Path, cwd: Path) -> None:
        self.log = log
        with log.open("w", encoding="utf-8") as stderr:
            self.proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                text=True, bufsize=1, env=env, cwd=str(cwd),
            )
        self.lines: queue.SimpleQueue[str | None] = queue.SimpleQueue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.put(line.rstrip("\n"))
        self.lines.put(None)

    def write(self, line: str) -> None:
        """Send one line to the child."""
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read(self, timeout: float) -> str:
        """Return the child's next line; raise when it exited or stays silent."""
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"{self.log.name}: no answer within {timeout:.0f}s") from None
        if line is None:
            tail = self.log.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"{self.log.name}: the process exited\n{tail}")
        return line

    def stop(self) -> None:
        """Ask the child to quit; kill it when it does not."""
        try:
            if self.quit_line:
                self.write(self.quit_line)
            else:
                self.proc.terminate()
            self.proc.wait(timeout=15)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()


class Viewer(Child):
    """A viewer process obeying the JSON line protocol of ``page_viewer.mjs``."""

    quit_line = '{"op": "quit"}'

    def tell(self, **op: Any) -> None:
        """Send one command."""
        self.write(json.dumps(op))

    def answer(self, timeout: float = 60.0) -> dict[str, Any]:
        """Return the viewer's next answer; raise on its ``error``."""
        reply: dict[str, Any] = json.loads(self.read(timeout))
        if reply.get("op") == "error":
            raise RuntimeError(f"{self.log.name}: {reply.get('error')}")
        return reply

    def ask(self, timeout: float = 60.0, **op: Any) -> dict[str, Any]:
        """Send one command and return its answer."""
        self.tell(**op)
        return self.answer(timeout)


class Daemon(Child):
    """A benchmark daemon (``bench_daemon.py``) in a home of its own."""

    quit_line = "quit"

    def __init__(self, bench: Bench, name: str, seeds: list[str], config: dict[str, Any]) -> None:
        self.name = name
        self.port = free_port()
        home = bench.tmp / name
        (home / "work").mkdir(parents=True)
        self.work_dir = home / "work"
        cmd = [
            sys.executable, str(bench.scripts(name) / "bench_daemon.py"),
            "--work-dir", str(self.work_dir),
            "--port", str(self.port), "--password", PASSWORD, "--config", json.dumps(config),
        ]
        for seed in seeds:
            cmd += ["--seed-chat", seed]
        env = {**bench.env_of(name), "KISS_HOME": str(home / ".kiss"), "HOME": str(home)}
        super().__init__(cmd, env, bench.logs / f"daemon-{name}.log", home)
        ready = json.loads(self.expect("READY", 600.0))
        self.pid: int = ready["pid"]
        self.endpoint: str = ready["endpoint"]
        self.chats: list[dict[str, str]] = ready["chats"]

    def expect(self, word: str, timeout: float = 60.0) -> str:
        """Return what follows *word* on the daemon's next line starting with it."""
        while True:
            line = self.read(timeout)
            if line.startswith(word + " "):
                return line[len(word) + 1:]
            if line.startswith("ERROR "):
                raise RuntimeError(f"{self.log.name}: {line}")

    def cpu_ns(self) -> int:
        """Return the daemon's CPU time so far, over all its threads."""
        self.write("cpu")
        return int(self.expect("CPU"))

    def loop_ns(self) -> int:
        """Return the CPU time of the daemon's event-loop thread so far."""
        self.write("loop")
        return int(self.expect("LOOP"))

    def stops(self) -> dict[str, Any]:
        """Return what the daemon's stop probe noted since the last call (``bench_daemon``)."""
        self.write("stops")
        noted: dict[str, Any] = json.loads(self.expect("STOPS"))
        return noted

    def heap(self) -> dict[str, Any]:
        """Return the census of the daemon's tracked containers (``bench_daemon.heap_census``)."""
        self.write("heap")
        census: dict[str, Any] = json.loads(self.expect("HEAP", 120.0))
        return census

    def rss_kb(self) -> int:
        """Return the daemon's resident set size in kibibytes (``VmRSS`` of ``/proc``)."""
        status = Path(f"/proc/{self.pid}/status").read_text(encoding="utf-8")
        found = re.search(r"VmRSS:\s+(\d+) kB", status)
        return int(found.group(1)) if found else 0

    def link_spans(self, machine: str, count: int) -> list[int]:
        """Time *count* fresh machine links from this daemon, dial to first reply."""
        self.write(f"link {machine} {count}")
        spans: list[int] = json.loads(self.expect("LINK", 300.0))
        return spans

    def sent_bytes(self) -> dict[str, int]:
        """Return the bytes this daemon has sent on each of its open connections.

        Read from the kernel (``ss``: ``bytes_sent`` of every TCP socket
        whose local port is the daemon's), so TLS records, WebSocket
        framing and compression are all counted as they go on the wire.
        """
        out = subprocess.run(
            ["ss", "-tinHO", f"sport = :{self.port}"], capture_output=True, text=True, check=True,
        ).stdout
        sent: dict[str, int] = {}
        for line in out.splitlines():
            peer = line.split()[4]
            found = re.search(r"bytes_sent:(\d+)", line)
            sent[peer] = int(found.group(1)) if found else 0
        return sent


def sent_since(before: dict[str, int], after: dict[str, int]) -> int:
    """Return the bytes sent between two :meth:`Daemon.sent_bytes` readings."""
    return sum(count - before.get(peer, 0) for peer, count in after.items())


class Bench:
    """The stand-in model and the two daemons, ``B`` registered on ``A`` as ``box``.

    *trees* names the checkout a party runs from when it is not this
    one: ``A`` and ``B`` are the daemons, ``clients`` the viewers (the
    page and the local client).  A run of two versions shows that one
    still talks to the other.  *src* names the checkout whose product
    code (``src`` and ``projects``) every party runs, with this
    checkout's benchmark scripts: two versions of the product are then
    measured by one and the same harness.  *probe* false runs the
    daemons without the timer of their stop probe
    (``bench_daemon.StopProbe``), which costs each about 1% of a core.
    """

    def __init__(
        self, tmp: Path, logs: Path, seeds: list[str], trees: dict[str, Path] | None = None,
        src: Path | None = None, probe: bool = True,
    ) -> None:
        self.tmp = tmp
        self.logs = logs
        self.trees = trees or {}
        self.src = src or REPO
        self.probe = probe
        logs.mkdir(parents=True, exist_ok=True)
        self.sea_dir = tmp / "sea"
        self.sea_dir.mkdir(parents=True)
        shutil.copy(HERE / "bench_sea.py", self.sea_dir / "bench_sea.py")
        path = os.pathsep.join([str(self.src / "src"), str(self.src / "projects")])
        self.env = {**os.environ, "PYTHONPATH": path, "PYTHONUNBUFFERED": "1"}
        self.env.pop("KISS_SORCAR_LOCAL", None)
        self.env.pop("BENCH_NO_PROBE", None)
        if not probe:
            self.env["BENCH_NO_PROBE"] = "1"
        self.children: list[Child] = []
        self.daemons: dict[str, Daemon] = {}
        self.remote_host = network_host()
        try:
            self._start(seeds)
        except BaseException:
            self.stop()
            raise

    def scripts(self, party: str) -> Path:
        """Return the benchmark scripts of the checkout *party* runs from."""
        return self.trees.get(party, REPO) / "scripts" / "transport_bench"

    def env_of(self, party: str) -> dict[str, str]:
        """Return the environment of a process of *party*: Python finds its checkout's code."""
        tree = self.trees.get(party, self.src)
        path = os.pathsep.join([str(tree / "src"), str(tree / "projects")])
        return {**self.env, "PYTHONPATH": path}

    def _start(self, seeds: list[str]) -> None:
        """Start the model and the daemons and register ``B`` on ``A``."""
        model = Child(
            [sys.executable, str(HERE / "fake_model.py"), "--chunks", "0"],
            self.env, self.logs / "model.log", self.tmp,
        )
        self.children.append(model)
        self.model_url = f"http://127.0.0.1:{int(model.read(60.0).split()[1])}/v1"
        config = {"max_budget": 100}
        for name, its_seeds in (("B", seeds), ("A", [])):
            self.daemons[name] = Daemon(self, name, its_seeds, config)
            self.children.append(self.daemons[name])
        self._register_machine()

    def _register_machine(self) -> None:
        """Register ``B`` on ``A`` as the machine ``box`` (a page's ``machineAction``)."""
        page = self.viewer("link")
        page.ask(op="open")
        added = page.ask(
            120.0, op="rr", count=1, reply="machines",
            cmd={"type": "machineAction", "action": "add", "name": MACHINE,
                 "address": f"https://{self.remote_host}:{self.daemons['B'].port}",
                 "machinePassword": PASSWORD},
            match={"action": "add", "name": MACHINE},
        )
        self.close(page)
        if added["error"]:
            raise RuntimeError(f"machine registration failed: {added['error']}")

    def viewer(self, pair: str) -> Viewer:
        """Start one viewer process of *pair* (not yet connected)."""
        spec = PAIRS[pair]
        daemon = self.daemons[spec.daemon]
        log = self.logs / f"viewer-{pair}-{len(self.children)}.log"
        env = self.env_of("clients")
        scripts = self.scripts("clients")
        if spec.viewer == "local":
            cmd = [sys.executable, str(scripts / "local_viewer.py"), daemon.endpoint]
        elif spec.viewer == "browser":
            cmd = [sys.executable, str(scripts / "browser_viewer.py"),
                   f"http://127.0.0.1:{daemon.port}/"]
        elif spec.tls:
            cmd = ["node", str(scripts / "page_viewer.mjs"),
                   f"wss://{self.remote_host}:{daemon.port}/ws", "-", PASSWORD]
        else:
            cmd = ["node", str(scripts / "page_viewer.mjs"), f"ws://127.0.0.1:{daemon.port}/ws",
                   f"http://127.0.0.1:{daemon.port}", ""]
        viewer = Viewer(cmd, env, log, self.tmp)
        self.children.append(viewer)
        return viewer

    def page_loader(self) -> Viewer:
        """Start the process that loads the daemons' real page in Chromium (``page_load.py``)."""
        log = self.logs / f"page-load-{len(self.children)}.log"
        loader = Viewer(
            [sys.executable, str(HERE / "page_load.py")], self.env_of("clients"), log, self.tmp,
        )
        self.children.append(loader)
        return loader

    def page_url(self, tls: bool, daemon: str = "B") -> str:
        """Return the address of *daemon*'s page: loopback, or TLS at the network address."""
        port = self.daemons[daemon].port
        return f"https://{self.remote_host}:{port}/" if tls else f"http://127.0.0.1:{port}/"

    def close(self, viewer: Viewer) -> None:
        """Stop *viewer* and forget it."""
        viewer.stop()
        self.children.remove(viewer)

    def run_command(self, pair: str, tab_id: str) -> dict[str, Any]:
        """Return the ``run`` command of a benchmark task in *tab_id*, as *pair* sends it."""
        spec = PAIRS[pair]
        cmd: dict[str, Any] = {
            "type": "run", "tabId": tab_id, "prompt": "transport benchmark",
            "model": "gpt-4o-mini",
            "modelConfig": {"base_url": self.model_url, "api_key": "bench"},
            "workDir": str(self.daemons["B"].work_dir), "useWebTools": False,
            "autoClassify": False, "useMemory": False,
            "seaPath": str(self.sea_dir / "bench_sea.py"),
        }
        if spec.machine:
            cmd["machine"] = spec.machine
        return cmd

    def wait_for(self, name: str, timeout: float = 120.0) -> Path:
        """Wait until the benchmark SEA has written the file *name*; return its path."""
        path = self.sea_dir / name
        deadline = time.monotonic() + timeout
        while not path.exists():
            if time.monotonic() > deadline:
                raise TimeoutError(f"the benchmark task never wrote {name}")
            time.sleep(0.002)
        return path

    def settle(self, timeout: float = 30.0) -> None:
        """Wait until both daemons are idle, so that what one workload left is not the next one's.

        A daemon that has just started, or whose task has just ended,
        still works for a while (its start-up, the task's summary and
        its history rows); idle is under 1% of a core over a quarter of
        a second, twice in a row, not counting the timer of the stop
        probe (allowed 2% of a core: it takes 0.85% in a small process
        and up to 1.8% in a daemon with a large heap).
        """
        idle_ns = 7_500_000 if self.probe else 2_500_000
        deadline = time.monotonic() + timeout
        calm = 0
        while calm < 2 and time.monotonic() < deadline:
            before = [daemon.cpu_ns() for daemon in self.daemons.values()]
            time.sleep(0.25)
            after = [daemon.cpu_ns() for daemon in self.daemons.values()]
            calm = calm + 1 if all(b - a < idle_ns for a, b in zip(before, after)) else 0

    def stop(self) -> None:
        """Stop every process, the viewers first."""
        for child in reversed(self.children):
            child.stop()
