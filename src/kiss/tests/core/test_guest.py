# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: what code that runs for a guest may start and touch (:mod:`kiss.core.guest`).

Real processes in the real sandbox of this machine: a guest's command
gets the policy's environment and cannot read the machine home, another
user's store or a key folder of the OS account; the file checks decide
on the real path; the wrappers of :mod:`kiss.core.processes` sandbox a
guest's command themselves; the scratch folder and the redaction follow
the guest.  The same calls outside a guest context do what they did
before.

:func:`kiss.core.guest.install` changes the whole process for good (an
audit hook, thread starts that carry the guest context), so its tests
run in a process of their own (:data:`DAEMON`), like the daemon that
calls it once: a pytest process that had it installed would no longer
show what a plain thread does without it.

Not reachable here: the branches of :func:`kiss.core.guest.open_file`
and :func:`kiss.core.guest.make_dirs` that catch a symbolic link put in
the path between the check and the open (a race against a second
process), the branches of the other system (macOS's on Linux, Linux's on
a Mac), and a machine without a sandbox, where every test of this file
is skipped.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from kiss.core import guard_proxy, guest, processes, sandbox, user_context
from kiss.core.config import kiss_home
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.core.secret_redaction import redact_secrets

pytestmark = pytest.mark.skipif(
    sandbox.available() != "", reason=f"no sandbox on this machine: {sandbox.available()}"
)

SECRET = "machine secret\n"
GUEST_KEY = "guest-own-key-123456"
MACHINE_KEY = "machine-key-abcdefgh"
PROCESS_KEY = "canary-of-the-test-process"
USER = "ada@example.com"

DENIED = "Operation not permitted" if sys.platform == "darwin" else "Permission denied"
"""What a program is told of a file its sandbox keeps from it: Seatbelt's error, or Linux's."""

LAUNCHER = "sandbox-exec" if sys.platform == "darwin" else "python"
"""The program a sandboxed command starts with (``sandbox.wrap``), as a refusal names it."""


@dataclass
class World:
    """A machine home with one guest, and what that guest must not reach."""

    machine: Path
    home: Path
    store: Path
    ctx: user_context.UserContext
    canary: Path  # a file of the machine home
    outside: Path  # a folder of the OS account outside the machine home
    canaries: list[Path]  # the machine's file, another user's key file, a key of the OS account


@pytest.fixture(scope="module", autouse=True)
def _stop_the_guard_proxy() -> Iterator[None]:
    """End the proxy helper the policies of this module started."""
    yield
    guard_proxy._stop()


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    """Return a machine home of the test's own, with the guest ``ada`` and three canaries."""
    root = tmp_path.resolve()
    machine, outside = root / "machine", root / "outside"
    store, home = machine / "users" / "ada" / "store", machine / "users" / "ada" / "home"
    other = machine / "users" / "bob" / "store"
    for folder in (store, home, other, outside / ".ssh"):
        folder.mkdir(parents=True)
    canaries = [machine / "secret.txt", other / "api_keys.env", outside / ".ssh" / "id_ed25519"]
    for canary in canaries:
        canary.write_text(SECRET)
    (machine / "api_keys.env").write_text(f"GEMINI_API_KEY={MACHINE_KEY}\n")
    (store / "api_keys.env").write_text(f"OPENAI_API_KEY={GUEST_KEY}\n")
    monkeypatch.setenv("KISS_HOME", str(machine))
    monkeypatch.setenv("ANTHROPIC_API_KEY", PROCESS_KEY)
    monkeypatch.setenv("GEMINI_API_KEY", MACHINE_KEY)
    # No daemon here keeps records of shares: one an earlier test ran in this process
    # (``guest.install`` from ``web_server``) left its records installed for good.
    monkeypatch.setattr(guest, "_shared_folders", None)
    ctx = user_context.UserContext(USER, store, home)
    return World(machine, home, store, ctx, canaries[0], outside, canaries)


def run_for_guest(argv: list[str], work: str) -> subprocess.CompletedProcess[str]:
    """Run *argv* as the current guest's program in *work* and return the completed call."""
    command, env = guest.command(argv, work)
    assert env == {} and guest.sandboxed(command) and not guest.sandboxed(argv)
    return subprocess.run(command, env=env, cwd=work, capture_output=True, text=True, timeout=60)


def test_the_owner_gets_every_call_back_unchanged(world: World, tmp_path: Path) -> None:
    assert not guest.active() and not guest.confined()
    assert guest.policy(str(tmp_path)) is None
    assert guest.command(["cat", str(world.canary)], "anywhere") == (
        ["cat", str(world.canary)], None,
    )
    assert guest.work_dir("any/folder") == "any/folder"
    assert guest.readable(str(world.canary), "") == "" == guest.writable(str(world.canary), "")
    guest.make_dirs(tmp_path / "a" / "b", "")
    fd = guest.open_file(tmp_path / "a" / "b" / "file", os.O_WRONLY | os.O_CREAT, "")
    assert guest.readable_fd(fd, "") == "" == guest.writable_fd(fd, "")
    os.close(fd)
    assert guest.helper_env() == dict(os.environ)
    with guest.helper():
        assert not guest.confined()
    assert kiss_home() == world.machine and world.home not in kiss_tmp_dir().parents
    capped = processes.run_capped(["cat", str(world.canary)], limit=100, timeout=30)
    assert capped.stdout == SECRET.encode()


def test_a_guests_command_runs_in_the_sandbox_with_the_policy_environment(world: World) -> None:
    with user_context.use(world.ctx):
        assert guest.active() and guest.confined()
        work = guest.work_dir("")
        done = run_for_guest(["bash", "-c", "env; cat " + " ".join(map(str, world.canaries))], work)
        built = guest.policy(work)
    assert built is not None
    env = dict(line.split("=", 1) for line in done.stdout.splitlines() if "=" in line)
    # Exactly the policy's variables, plus the ones bash sets itself.
    bash_sets = {"PWD", "SHLVL", "_", "OLDPWD"}
    assert set(env) - bash_sets == set(built.env) - bash_sets
    assert env["HOME"] == str(world.home) and env["OPENAI_API_KEY"] == GUEST_KEY
    assert env["HTTP_PROXY"].startswith("http://127.0.0.1:") and env["KISS_WORKDIR"] == work
    for leaked in (PROCESS_KEY, MACHINE_KEY, SECRET.strip()):
        assert leaked not in done.stdout
    assert done.stderr.count(DENIED) == len(world.canaries)


def test_a_guests_program_reaches_no_port_of_this_machine_unless_the_owner_names_it(
    world: World,
) -> None:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    port = listener.getsockname()[1]
    script = (
        f"(exec 3<>/dev/tcp/127.0.0.1/{port}) 2>/dev/null && echo direct=open || echo direct=shut;"
        " exec 4<>/dev/tcp/127.0.0.1/${HTTP_PROXY##*:};"
        f" printf 'GET http://127.0.0.1:{port}/ HTTP/1.0\\r\\n\\r\\n' >&4; head -1 <&4"
    )
    try:
        with user_context.use(world.ctx):
            work = guest.work_dir("")
            shut = run_for_guest(["bash", "-c", script], work).stdout
            (world.machine / "config.json").write_text(json.dumps({"guest_tcp_ports": [port]}))
            opened = run_for_guest(["bash", "-c", script], work).stdout
    finally:
        listener.close()
    # Neither directly nor through the guard proxy, which is the guest's only network.
    assert "direct=shut" in shut and " 403 " in shut
    assert "direct=open" in opened


def test_a_policy_is_made_only_for_folders_the_guest_may_work_in(world: World) -> None:
    with user_context.use(world.ctx):
        work = guest.work_dir("")
        assert work == str(world.home / "work") and os.path.isdir(work)
        assert guest.work_dir("/etc") == work == guest.work_dir("relative")
        assert guest.work_dir(str(world.outside)) == work
        # Of the guest's home, ``work`` and what is in it; a program may start anywhere in it.
        project, inside = world.home / "projects" / "x", Path(work, "a", "b")
        project.mkdir(parents=True)
        inside.mkdir(parents=True)
        assert guest.work_dir(str(project)) == work == guest.work_dir(str(world.home))
        assert guest.work_dir(str(inside)) == str(inside)
        assert guest.policy(str(project)) is not None
        chosen = {"OPENAI_API_KEY": "the-callers", "TMPDIR": "/x", "HTTP_PROXY": "http://evil"}
        env = guest.policy(work, extra_env=chosen).env  # type: ignore[union-attr]
        assert env["OPENAI_API_KEY"] == "the-callers" and "ANTHROPIC_API_KEY" not in env
        assert env["TMPDIR"] == str(world.home / "tmp")
        assert env["HTTP_PROXY"].startswith("http://127.0.0.1:")
        link = world.home / "link"
        link.symlink_to(world.outside)
        for folder, why in (
            (str(world.machine), "may work in"),
            (str(world.outside), "may work in"),
            (str(link), "real path"),
            ("work", "real path"),
        ):
            with pytest.raises(guest.Refused, match=why):
                guest.policy(folder)
            with pytest.raises(guest.Refused, match=why):
                guest.command(["true"], folder)
        with pytest.raises(guest.Refused, match="scratch"):
            guest.policy(work, str(world.outside))
        settings = {"guest_dirs": [str(world.outside), "relative/is/ignored"]}
        (world.machine / "config.json").write_text(json.dumps(settings))
        assert guest.work_dir(str(world.outside)) == str(world.outside)
        made = run_for_guest(["touch", "made-by-the-guest"], str(world.outside))
    assert made.returncode == 0 and (world.outside / "made-by-the-guest").exists()


def held(folder: Path) -> int | None:
    """Return how many descriptors this process holds on *folder*; ``None`` without ``/proc``."""
    if not os.path.isdir("/proc/self/fd"):
        return None
    names, count = (str(folder), f"{folder} (deleted)"), 0
    for fd in os.listdir("/proc/self/fd"):
        with contextlib.suppress(OSError):  # the descriptor of the listing itself is closed by now
            count += os.readlink(f"/proc/self/fd/{fd}") in names
    return count


def test_a_grant_stays_with_the_folder_it_first_named(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    granted, moved, private, link, removed = (
        world.outside / name for name in ("granted", "moved", "private", "link", "removed")
    )
    for folder in (granted, private, removed):
        folder.mkdir()
    keys = world.outside / ".ssh"  # a folder of the owner's that nothing grants
    link.symlink_to(keys)
    settings = {"guest_dirs": [str(granted), str(removed)]}
    (world.machine / "config.json").write_text(json.dumps(settings))
    # What is shared with the guest in full mode, as the daemon's records name it at every call.
    shared = [str(private), str(link), str(moved), "relative", str(world.outside / ("n" * 300))]
    with user_context.use(world.ctx), caplog.at_level(logging.WARNING, logger="kiss.core.guest"):
        work = guest.work_dir("")
        assert guest.work_dir(str(granted), shared) == str(granted)
        assert guest.work_dir(str(private), shared) == str(private)
        # A grant is not what a link leads to, and a folder that is not there grants nothing yet.
        assert guest.work_dir(str(link), shared) == work == guest.work_dir(str(moved), shared)
        # A program of the guest puts a link to another folder under the granted name.
        granted.rename(moved)
        granted.symlink_to(keys)
        assert guest.work_dir(str(granted), shared) == work
        with pytest.raises(guest.Refused, match="may work in"):
            guest.policy(str(keys))  # given no share, and it asks no records: it ends none
        assert guest.work_dir(str(moved), shared) == str(moved)
        # The name grants nothing any more, the first folder back under it included.
        granted.unlink()
        moved.rename(granted)
        assert guest.work_dir(str(granted), shared) == work
        # Nor is another folder under a granted name the folder that was granted.
        private.rename(world.outside / "old")
        private.mkdir()
        assert guest.work_dir(str(private), shared) == work
        # Nor one made under the name once the granted folder is removed: the daemon holds
        # the folder it bound, so the file system gives its numbers to no other meanwhile.
        assert guest.work_dir(str(removed), shared) == str(removed)
        numbers = (removed.stat().st_dev, removed.stat().st_ino)
        removed.rmdir()
        removed.mkdir()
        assert guest.work_dir(str(removed), shared) == work
        assert (removed.stat().st_dev, removed.stat().st_ino) != numbers
    # The owner is told once about each name that grants nothing any more.
    warned = [record.getMessage() for record in caplog.records]
    for name in (granted, private, link, removed, "relative"):
        assert sum(f"work in {name} until" in text for text in warned) == 1
    assert len(warned) == 5  # a name too long to look at is no folder yet, and no news


def test_a_grant_ends_when_nothing_names_it_any_more(world: World) -> None:
    listed, lent, other = (world.outside / name for name in ("listed", "lent", "other"))
    for folder in (listed, lent, other):
        folder.mkdir()
    config = world.machine / "config.json"
    config.write_text(json.dumps({"guest_dirs": [str(listed)]}))
    bob = dataclasses.replace(world.ctx, user="bob@example.com")
    with user_context.use(bob):
        assert guest.work_dir(str(lent), [str(lent)]) == str(lent)
    with user_context.use(world.ctx):
        work = guest.work_dir("")
        assert guest.work_dir(str(lent), [str(lent)]) == str(lent)
        # The daemon holds the folder of each grant in use: the owner's, the guest's and bob's.
        assert held(listed) in (1, None) and held(lent) in (2, None)
        # Another folder under the name: this grant gives nothing from now on.
        lent.rename(world.outside / "old")
        lent.mkdir()
        assert guest.work_dir(str(lent), [str(lent)]) == work
        # The owner takes the folder off the list, and the share ends: both grants end with it.
        config.write_text("{}")
        assert guest.work_dir(str(listed), [str(other)]) == work
        assert guest.work_dir(str(lent), [str(other)]) == work
        assert held(listed) in (0, None) and held(world.outside / "old") in (1, None)  # bob's
        # The same names given again are new grants, of the folders that are there by then.
        listed.rename(world.outside / "older")
        listed.mkdir()
        config.write_text(json.dumps({"guest_dirs": [str(listed)]}))
        assert guest.work_dir(str(listed), [str(lent)]) == str(listed)
        assert guest.work_dir(str(lent), [str(lent)]) == str(lent)
    # What ended was the guest's share: bob's is still the folder it first named.
    with user_context.use(bob):
        assert guest.work_dir(str(lent), [str(lent)]) == work


def records_read_slowly(
    names: list[str], reading: threading.Event, read: threading.Event
) -> Iterator[str]:
    """Yield *names* as records that take their time: *reading* is set, then *read* awaited."""
    reading.set()
    assert read.wait(30)
    yield from names


def test_a_call_that_read_the_records_earlier_ends_no_grant_made_since(world: World) -> None:
    lent, other = world.outside / "lent", world.outside / "other"
    lent.mkdir()
    other.mkdir()
    reading, read = threading.Event(), threading.Event()
    # One call reads what is shared with the guest, and is answered from before the share.
    early = threading.Thread(target=user_context.run_in, args=(
        world.ctx, guest.work_dir, str(other), records_read_slowly([str(other)], reading, read),
    ))
    with user_context.use(world.ctx):
        work = guest.work_dir("")
        early.start()
        assert reading.wait(30)
        # Meanwhile the folder is shared, used, and another folder put under its name.
        assert guest.work_dir(str(lent), [str(lent), str(other)]) == str(lent)
        lent.rename(world.outside / "old")
        lent.mkdir()
        read.set()
        early.join(30)
        assert not early.is_alive()
        # The early call ended nothing: the grant is still the folder it first named.
        assert guest.work_dir(str(lent), [str(lent), str(other)]) == work


def test_only_a_command_made_for_the_guest_counts_as_one_of_the_sandbox(world: World) -> None:
    canary = str(world.canary)
    with user_context.use(world.ctx):
        work = guest.work_dir("")
        built = guest.policy(work)
        assert built is not None
        # The launcher's command, with a policy its maker chose: the whole machine readable.
        forged = sandbox.wrap(["cat", canary], dataclasses.replace(built, read=(Path("/"),)))
        assert not guest.sandboxed(forged)
        assert not guest.sandboxed([guest._PYTHON, "-V", sandbox._LAUNCHER])
        assert not guest.sandboxed([]) and not guest.sandboxed("cat") and not guest.sandboxed([1])
        ran = processes.run_capped(forged, limit=100, timeout=30, cwd=work)
        made, _ = guest.command(["cat", canary], work)
        assert guest.sandboxed(made) and guest.sandboxed(tuple(map(os.fsencode, made)))
        assert not guest.sandboxed([*made, "another-file"])
    assert SECRET.encode() not in ran.stdout
    # A command made for one guest is none for another, nor for the owner.
    with user_context.use(dataclasses.replace(world.ctx, user="bob@example.com")):
        assert not guest.sandboxed(made)
    assert not guest.sandboxed(made)


def test_the_file_checks_decide_on_the_real_path(world: World) -> None:
    with user_context.use(world.ctx):
        work = guest.work_dir("")
        mine = os.path.join(work, "notes.txt")
        Path(mine).write_text("mine")
        os.symlink(world.canary, os.path.join(work, "link"))
        os.symlink(world.machine, os.path.join(work, "linkdir"))
        assert guest.readable(mine, work) == "" == guest.writable(mine, work)
        assert guest.readable("/usr/bin/env", work) == ""
        assert "may write" in guest.writable("/usr/bin/env", work)
        for path in (
            *map(str, world.canaries),
            os.path.join(work, "link"),
            os.path.join(work, "linkdir", "secret.txt"),
            os.path.join(work, "..", "..", "..", "..", "secret.txt"),
        ):
            assert "may read" in guest.readable(path, work)
            assert "may write" in guest.writable(path, work)
            for flags in (os.O_RDONLY, os.O_WRONLY | os.O_TRUNC, os.O_WRONLY | os.O_CREAT):
                with pytest.raises(guest.Refused):
                    guest.open_file(path, flags, work)
        with open(world.canary) as held:
            assert "may read" in guest.readable_fd(held.fileno(), work)
            assert "may write" in guest.writable_fd(held.fileno(), work)
        fd = guest.open_file(mine, os.O_RDONLY, work)
        assert os.read(fd, 10) == b"mine" and guest.readable_fd(fd, work) == ""
        os.close(fd)
        fd = guest.open_file(os.path.join(work, "new.txt"), os.O_WRONLY | os.O_CREAT, work, 0o600)
        assert guest.writable_fd(fd, work) == ""
        os.close(fd)
        deep = os.path.join(work, "a", "b", "c")
        guest.make_dirs(deep, work)
        guest.make_dirs(deep, work)  # there already
        assert os.path.isdir(deep)
        for folder in (str(world.machine / "made"), os.path.join(work, "linkdir", "made")):
            with pytest.raises(guest.Refused):
                guest.make_dirs(folder, work)
    assert all(canary.read_text() == SECRET for canary in world.canaries)
    assert not (world.machine / "made").exists()


def test_a_helper_of_the_daemon_gets_the_guests_store_and_none_of_the_machines_keys(
    world: World, tmp_path: Path
) -> None:
    # Two programs that stand where Bash is asked for its version, a probe of the machine
    # (:func:`kiss.core.processes.bash_version`): each writes down the environment it got.
    for name in ("guests", "owners"):
        probe = tmp_path / name
        probe.write_text(f'#!/bin/sh\nenv > "{probe}.env"\nprintf 5.2\n')
        probe.chmod(0o755)
    with user_context.use(world.ctx):
        env = guest.helper_env()
        with guest.helper():
            assert guest.active() and not guest.confined()
        assert guest.confined()
        assert processes.bash_version(str(tmp_path / "guests")) == (5, 2)
    assert processes.bash_version(str(tmp_path / "owners")) == (5, 2)
    probed, owners = (
        dict(line.split("=", 1) for line in (tmp_path / name).read_text().splitlines())
        for name in ("guests.env", "owners.env")
    )
    for given in (env, probed):
        assert given["KISS_HOME"] == str(world.store) and given["KISS_MUSE_AUTH"] == "0"
        assert "ANTHROPIC_API_KEY" not in given and "GEMINI_API_KEY" not in given
        assert given["PATH"] == os.environ["PATH"]
    assert owners["ANTHROPIC_API_KEY"] == PROCESS_KEY and owners["KISS_HOME"] == str(world.machine)


def test_the_process_wrappers_put_a_guests_command_in_the_sandbox(world: World) -> None:
    canary = str(world.canary)
    with user_context.use(world.ctx):
        work = guest.work_dir("")
        capped = processes.run_capped(  # stderr bytes: room for the path and what the system says
            ["cat", canary], limit=100, timeout=30, cwd=work,
            keep_stderr=len(os.fsencode(canary)) + 100,
        )
        assert capped.returncode != 0 and capped.stdout == b""
        assert DENIED in capped.stderr
        # No work folder: the guest's home alone.  The caller's environment is the daemon's.
        ran = processes.run_process_group(
            ["bash", "-c", f"pwd; echo key=$ANTHROPIC_API_KEY; cat {canary}"],
            timeout=30, env={"ANTHROPIC_API_KEY": "from-the-caller"},
        )
        # It starts in the guest's home, not in the folder the daemon runs in.
        assert ran.stdout == f"{world.home}\nkey=\n" and DENIED in ran.stderr
        shell = processes.popen_process_group(
            f"pwd; cat {canary}", shell=True, cwd=work, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        out, err = shell.communicate(timeout=30)
        assert out == work + "\n" and DENIED in err
        for refused in (
            {"args": ["cat", canary], "cwd": str(world.machine)},  # not a folder to work in
            {"args": ["cat", canary], "executable": "/bin/cat"},
        ):
            with pytest.raises(guest.SpawnRefused) as caught:
                processes.popen_process_group(**refused)
            assert isinstance(caught.value, PermissionError)
        with guest.helper():  # the daemon's own program: not confined
            helped = processes.run_capped(["cat", canary], limit=100, timeout=30)
    assert helped.stdout == SECRET.encode()


def test_the_scratch_folder_and_the_redaction_follow_the_guest(world: World) -> None:
    text = f"a {GUEST_KEY} b {MACHINE_KEY} c"
    owners = kiss_tmp_dir()
    with user_context.use(world.ctx):
        scratch = kiss_tmp_dir()
        assert scratch == world.home / "tmp" / "kiss-tmp" and scratch.is_dir()
        assert guest.policy(guest.work_dir(""), str(scratch / "task")) is not None
        redacted = redact_secrets(text)
    assert GUEST_KEY not in redacted and MACHINE_KEY not in redacted
    assert kiss_tmp_dir() == owners != scratch
    assert GUEST_KEY in redact_secrets(text) and MACHINE_KEY not in redact_secrets(text)


DAEMON = r'''
import dataclasses, json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from kiss.agents.sorcar.useful_tools import UsefulTools
from kiss.core import guest, sandbox, user_context
from kiss.core.config import kiss_home
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.server.terminal_tab import TerminalService

args = json.loads(sys.argv[1])
ctx = user_context.UserContext(args["user"], Path(args["store"]), Path(args["home"]))
canary, shared = args["canary"], args["shared"]
out = {}


def shared_folders(user):
    return [shared] if user == args["user"] else []


def attempt(name, start):
    try:
        start()
    except guest.Refused as e:
        out[name] = [type(e).__name__, isinstance(e, PermissionError), str(e)]
    else:
        out[name] = "started"


def fork():
    if os.fork() == 0:
        os._exit(0)


def forkpty():
    if os.forkpty()[0] == 0:
        os._exit(0)


def home_seen(seen):
    seen.append(str(kiss_home()))


class Shown:
    """The printer of a terminal: keeps what its shell prints."""

    text = ""

    def broadcast(self, event):
        if event["type"] == "terminalData":
            self.text += event["data"]


def shell_home(work):
    """Open a terminal in *work* and return the HOME its shell reports (30 s at most)."""
    shown, deadline = Shown(), time.monotonic() + 30
    terminal = TerminalService(shown)
    terminal.open("tab", "page", work, 80, 24)
    terminal.input("tab", "page", "echo shell-home=$HOME\n")
    while "\n" not in shown.text.partition("shell-home=/")[2] and time.monotonic() < deadline:
        time.sleep(0.05)
    terminal.shutdown()
    return shown.text.partition("shell-home=/")[2].split()[:1]


def home_in_a_thread():
    seen = []
    thread = threading.Thread(target=home_seen, args=(seen,))
    thread.start()
    thread.join()
    return seen[0]


guest.install(shared_folders)
start = threading.Thread.start
guest.install()
out["second_install"] = threading.Thread.start is start
out["owner"] = [subprocess.run(["true"]).returncode, os.system("true"), home_in_a_thread()]
owners_pool = ThreadPoolExecutor(1)
owners_pool.submit(kiss_home).result()
with user_context.use(ctx):
    work = guest.work_dir("")
    attempt("subprocess", partial(subprocess.run, ["cat", canary]))
    attempt("system", partial(os.system, "cat " + canary))
    attempt("fork", fork)
    attempt("forkpty", forkpty)
    attempt("posix_spawn", partial(os.posix_spawn, "/bin/cat", ["cat", canary], {}))
    attempt("spawn", partial(os.spawnv, os.P_WAIT, "/bin/cat", ["cat", canary]))
    attempt("exec", partial(os.execv, "/bin/cat", ["cat", canary]))
    everything = dataclasses.replace(guest.policy(work), read=(Path("/"),))
    attempt("forged", partial(subprocess.run, sandbox.wrap(["cat", canary], everything), env={}))
    with guest.helper():
        helped = subprocess.run(["cat", canary], capture_output=True, text=True,
                                env=guest.helper_env())
    out["helper"] = helped.stdout
    argv, env = guest.command(["cat", canary], work)
    done = subprocess.run(argv, env=env, cwd=work, capture_output=True, text=True)
    out["launcher"] = [done.returncode, done.stdout, done.stderr]
    guests_pool = ThreadPoolExecutor(1)
    out["guest_homes"] = [home_in_a_thread(), str(guests_pool.submit(kiss_home).result()),
                          str(owners_pool.submit(kiss_home).result())]
    out["shared_work_dir"] = guest.work_dir(shared)
    argv, env = guest.command(["touch", "made-by-the-guest"], shared)
    out["shared_write"] = subprocess.run(argv, env=env, cwd=shared).returncode
    tools = UsefulTools(work_dir=work, scratch_dir=str(kiss_tmp_dir() / "task"))
    out["bash"] = tools.Bash("echo in-the-sandbox; cat " + canary, "the Bash tool")
    out["bash_parallel"] = tools.run_commands_parallel(
        json.dumps(["echo one", "cat " + canary]), description="two commands")
    out["read"] = tools.Read(canary)
    out["terminal"] = shell_home(work)
# A pool thread born under the guest takes the owner's job as the owner's.
out["owner_after"] = [str(guests_pool.submit(kiss_home).result()), home_in_a_thread()]
print(json.dumps(out))
'''
"""A daemon that serves a guest: installs the backstops, then acts as the owner and as the guest."""


def test_the_backstops_of_a_daemon_refuse_what_nobody_foresaw(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHELL", str(processes.find_bash()))
    shared = world.outside / "shared-in-full"
    shared.mkdir()
    args = {
        "user": USER, "store": str(world.store), "home": str(world.home),
        "canary": str(world.canary), "shared": str(shared),
    }
    done = subprocess.run(
        [sys.executable, "-c", DAEMON, json.dumps(args)],
        capture_output=True, text=True, timeout=240,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    out = json.loads(done.stdout.splitlines()[-1])
    machine, store = str(world.machine), str(world.store)
    assert out["second_install"] is True
    assert out["owner"] == [0, 0, machine]
    # Every start outside the sandbox is refused, as a PermissionError that names the program.
    for name, program in (
        ("subprocess", "cat"), ("system", "cat"), ("fork", "os.fork"), ("forkpty", "os.forkpty"),
        ("posix_spawn", "cat"), ("spawn", "os.fork"), ("exec", "cat"),
        ("forged", LAUNCHER),  # the launcher's command with a policy the daemon did not make
    ):
        kind, is_permission_error, text = out[name]
        assert kind == "SpawnRefused" and is_permission_error, name
        assert program in text and "in the sandbox only" in text, name
    assert out["helper"] == SECRET  # a helper is the daemon's own program, unconfined
    assert out["launcher"][:2] == [1, ""] and DENIED in out["launcher"][2]
    # A thread and a job run for whoever started or submitted them, not for who made the pool.
    assert out["guest_homes"] == [store, store, store]
    assert out["owner_after"] == [machine, machine]
    assert out["shared_work_dir"] == str(shared) and out["shared_write"] == 0
    assert (shared / "made-by-the-guest").exists()
    for report in (out["bash"], out["bash_parallel"]):
        assert DENIED in report and SECRET.strip() not in report
    assert "in-the-sandbox" in out["bash"] and "one" in out["bash_parallel"]
    assert "may read" in out["read"] and SECRET.strip() not in out["read"]
    # The guest's shell, forked by the daemon itself, is up in the guest's home.
    assert out["terminal"] == [str(world.home)[1:]]
