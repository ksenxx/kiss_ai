# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the kernel sandbox around a guest's programs (Linux).

Every test starts real programs through ``sandbox.wrap`` in a policy
built on temporary folders: ``home``, ``work`` and ``scratch`` are the
guest's, ``outside`` stands for everything else on the machine (the
owner's files, the machine home, another guest's store) and holds a
canary file.  Nothing is replaced by a double: what a test asserts is
what the kernel did to a real process.

Branches no test reaches, because only another machine takes them:

- ``sandbox._unavailable`` on macOS without ``sandbox-exec`` and on
  other platforms, ``sandbox.wrap`` raising where the sandbox is
  unavailable;
- a self-test that cannot run at all (no ``/tmp`` to work in, a launcher
  that hangs);
- in the launcher: a kernel without Landlock or with one older than
  ABI 6 (no ioctl right, no scopes; refused below ABI 4), a failing
  ``prctl`` or Landlock call, an architecture without a filter, and
  ``main`` on macOS and other platforms.

The macOS profile cannot be run on Linux: ``test_seatbelt_profile``
checks its text only, and ``test_sandbox_macos.py`` runs it on a Mac.
"""

from __future__ import annotations

import dataclasses
import json
import os
import platform
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from kiss.core import sandbox
from kiss.core.config import machine_home

# Imported this way so that collection succeeds where the module is skipped.
pty = pytest.importorskip("pty", reason="POSIX-only: pseudo-terminals")
sandbox_exec = pytest.importorskip("kiss.core.sandbox_exec", reason="POSIX-only: the launcher")

pytestmark = pytest.mark.skipif(
    sys.platform != "linux",
    reason="the Landlock and seccomp launcher is Linux-only; the macOS profile needs a Mac",
)

SECRET = "the-owner's-secret"
USER = "ada@example.com"

ACCESS = """
import json, os, sys
def readable(path):
    try:
        if os.path.isdir(path):
            os.listdir(path)
        else:
            open(path, "rb").close()
    except OSError:
        return False
    return True
def writable(path):
    target = os.path.join(path, "probe") if os.path.isdir(path) else path
    try:
        open(target, "ab").close()
    except OSError:
        return False
    return True
print(json.dumps({path: [readable(path), writable(path)] for path in sys.argv[1:]}))
"""
"""Prints, for each path argument, whether it can be read and whether it can be written."""

ATTEMPT = """
import json, os, socket, sys
def attempt(action, *args):
    try:
        action(*args)
    except OSError as e:
        return type(e).__name__
    return "done"
def read(path):
    open(path, "rb").read()
def status(field):
    return next(line.split()[1] for line in open("/proc/self/status") if line.startswith(field))
"""
"""The helpers of the probes below: ``attempt`` names the error of a refused action."""

CONNECT = (
    ATTEMPT
    + """
def connect(port):
    socket.create_connection(("127.0.0.1", int(port)), 5).close()
def listen():
    socket.create_server(("127.0.0.1", 0)).close()
def listen_unbound():
    with socket.socket() as server:
        server.listen()
print(json.dumps({"connect": [attempt(connect, port) for port in sys.argv[1:]],
                  "listen": attempt(listen), "listen_unbound": attempt(listen_unbound)}))
"""
)

SOCKETS = (
    ATTEMPT
    + """
def connect(address):
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(address)
def pair(kind):
    a, b = socket.socketpair(socket.AF_UNIX, kind)
    a.send(b"ping")
    assert b.recv(4) == b"ping"
print(json.dumps({"path": attempt(connect, sys.argv[1]),
                  "abstract": attempt(connect, "\\0" + sys.argv[2]),
                  "stream pair": attempt(pair, socket.SOCK_STREAM),
                  "seqpacket pair": attempt(pair, socket.SOCK_SEQPACKET),
                  "datagram pair": attempt(pair, socket.SOCK_DGRAM)}))
"""
)

FAMILIES = """
import errno, json, socket
def made(family, kind, protocol=0):
    try:
        socket.socket(family, kind, protocol).close()
    except OSError as e:
        return errno.errorcode[e.errno]
    return "made"
def option(name, value):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.setsockopt(socket.IPPROTO_TCP, name, value)
        except OSError as e:
            return errno.errorcode[e.errno]
    return "set"
print(json.dumps({
    "no delay": option(socket.TCP_NODELAY, 1),
    "protocol on top": option(31, b"tls"),  # TCP_ULP
    "tcp": made(socket.AF_INET, socket.SOCK_STREAM | socket.SOCK_NONBLOCK, socket.IPPROTO_TCP),
    "udp over IPv6": made(socket.AF_INET6, socket.SOCK_DGRAM),
    "netlink": made(socket.AF_NETLINK, socket.SOCK_RAW),
    "unix": made(socket.AF_UNIX, socket.SOCK_STREAM),
    "mptcp": made(socket.AF_INET, socket.SOCK_STREAM, 262),
    "smc": made(43, socket.SOCK_STREAM),
    "seqpacket": made(socket.AF_INET, socket.SOCK_SEQPACKET),
    "packet": made(socket.AF_PACKET, socket.SOCK_RAW),
}))
"""

REACH = (
    ATTEMPT
    + """
import resource
pid = sys.argv[1]
print(json.dumps({"signal": attempt(os.kill, int(pid), 0),
                  "environ": attempt(read, f"/proc/{pid}/environ"),
                  "memory": attempt(read, f"/proc/{pid}/mem"),
                  "root": attempt(os.listdir, f"/proc/{pid}/root"),
                  "limits": attempt(resource.prlimit, int(pid), resource.RLIMIT_CPU),
                  "own limits": attempt(resource.setrlimit, resource.RLIMIT_CORE, (0, 0)),
                  "own environ": attempt(read, "/proc/self/environ")}))
"""
)
"""What a program tries with the process whose number it is given, and with itself."""

INHERITED = (
    ATTEMPT
    + """
canary, port, pid = sys.argv[1:]
print(json.dumps({"read": attempt(read, canary),
                  "tcp": attempt(socket.create_connection, ("127.0.0.1", int(port)), 5),
                  "unix": attempt(socket.socket, socket.AF_UNIX),
                  "signal": attempt(os.kill, int(pid), 0),
                  "write": attempt(open, "grandchild.txt", "w"),
                  "NoNewPrivs": status("NoNewPrivs"),
                  "Seccomp": status("Seccomp:")}))
"""
)

SYSCALLS = """
import ctypes, errno, json, sys
libc = ctypes.CDLL(None, use_errno=True)
def call(number):
    result = libc.syscall(ctypes.c_long(number), *[ctypes.c_long(0)] * 6)
    return "done" if result >= 0 else errno.errorcode[ctypes.get_errno()]
print(json.dumps({name: call(number) for name, number in json.loads(sys.argv[1]).items()}))
"""
"""Makes each system call of the JSON object ``{name: number}`` with zero arguments."""

INT_80 = """
import ctypes, mmap
page = mmap.mmap(-1, mmap.PAGESIZE, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
page.write(bytes.fromhex("b814000000cd80c3"))  # mov eax, 20 (getpid of i386); int 0x80; ret
entry = ctypes.addressof(ctypes.c_char.from_buffer(page))
print(ctypes.CFUNCTYPE(ctypes.c_int)(entry)() > 0)
"""
"""Makes a system call through the 32-bit entry of an x86_64 kernel."""

TERMINAL = """
import errno, fcntl, os, termios
def attempt(action, *args):
    try:
        action(*args)
    except OSError as e:
        return errno.errorcode[e.errno]
    return "done"
print("stdin is", os.ttyname(0))
print("by name", attempt(open, os.ttyname(0), "rb+", 0))
with open("/dev/tty") as tty:
    print("size", os.get_terminal_size(tty.fileno()).columns)
print("typing", attempt(fcntl.ioctl, 0, termios.TIOCSTI, b"x"))
print("pasting", attempt(fcntl.ioctl, 0, termios.TIOCLINUX, b"\\x03"))
"""
"""What a program on a terminal tries with that terminal."""

OTHER_TERMINALS = (
    ATTEMPT
    + """
print(json.dumps({"another": attempt(open, sys.argv[1], "rb+", 0),
                  "new": attempt(os.openpty)}))
"""
)

OWN_TERMINAL = """
import errno
try:
    open("/dev/tty").close()
    print("opened")
except OSError as e:
    print(errno.errorcode[e.errno])
"""
"""Prints ``opened`` when the program has a controlling terminal it can open."""

DAEMON = """
import json, subprocess, sys
piped, inherited = map(json.loads, sys.argv[1:])
done = subprocess.run(piped, stdin=subprocess.DEVNULL, capture_output=True, text=True)
print("with pipes:", done.stdout.strip(), done.stderr.strip(), flush=True)
print("on the terminal:", end=" ", flush=True)
subprocess.run(inherited)
"""
"""Stands for a daemon on a terminal: starts one command with pipes, one on its terminal."""

SHARED_MEMORY = """
import multiprocessing
from multiprocessing import shared_memory
with multiprocessing.Lock():
    block = shared_memory.SharedMemory(create=True, size=16)
    block.close()
    block.unlink()
print("shared")
"""


@dataclass(frozen=True)
class Box:
    """A guest's folders, a folder outside them with a canary file, and the guest's policy."""

    home: Path
    work: Path
    scratch: Path
    outside: Path
    canary: Path
    policy: sandbox.Policy


@pytest.fixture
def box(tmp_path: Path) -> Box:
    """Return a guest's sandbox on folders of their own under the test's temporary folder."""
    root = tmp_path.resolve()
    work = root / "work"
    outside = root / "outside"
    work.mkdir()
    outside.mkdir()
    canary = outside / "canary"
    canary.write_text(SECRET)
    policy = sandbox.policy_for(USER, root / "home", str(work), str(root / "scratch"))
    return Box(root / "home", work, root / "scratch", outside, canary, policy)


def run(
    box: Box, argv: list[str], policy: sandbox.Policy | None = None, **options: Any
) -> subprocess.CompletedProcess[str]:
    """Run *argv* in the work folder inside *policy* (default: the box's)."""
    policy = policy or box.policy
    return subprocess.run(
        sandbox.wrap(argv, policy),
        env={},
        cwd=box.work,
        capture_output=True,
        text=True,
        timeout=120,
        **options,
    )


def python(box: Box, code: str, *args: str, policy: sandbox.Policy | None = None) -> Any:
    """Run *code* with the daemon's interpreter inside the sandbox; return the JSON it prints."""
    done = run(box, [sys.executable, "-I", "-S", "-c", code, *args], policy)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def in_terminal(argv: list[str], env: dict[str, str], cwd: Path) -> tuple[str, int]:
    """Run *argv* on a new pseudo-terminal, as the terminal tab does; return output and status."""
    pid, master = pty.fork()
    if pid == 0:
        try:
            os.chdir(cwd)
            os.execvpe(argv[0], argv, env)
        finally:
            os._exit(127)
    output = b""
    while True:
        try:
            chunk = os.read(master, 4096)
        except OSError:
            break
        if not chunk:
            break
        output += chunk
    os.close(master)
    return output.decode(), os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])


def owner_git(folder: Path, *args: str) -> None:
    """Run git in *folder* as the owner would, outside any sandbox."""
    identity = ["-c", "user.name=owner", "-c", "user.email=owner@example.com"]
    env = {"PATH": os.environ["PATH"], "HOME": str(folder), "GIT_CONFIG_NOSYSTEM": "1"}
    subprocess.run(["git", *identity, *args], cwd=folder, env=env, check=True, capture_output=True)


def test_this_machine_can_sandbox() -> None:
    """The self-test passes here, and the answer is kept."""
    assert sandbox.available() == ""
    assert sandbox.available() == ""


def test_self_test_notices_a_canary_that_can_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """Where every policy may read the canary's folder, the self-test says what leaked."""
    # In /tmp, as the real self-test: the address of its Unix socket must stay short.
    root = Path(tempfile.mkdtemp(prefix="kiss-test-sandbox-", dir="/tmp"))
    monkeypatch.setenv("PATH", f"{root}{os.pathsep}{os.environ['PATH']}")
    try:
        failure = sandbox._self_test(root)
    finally:
        shutil.rmtree(root)
    assert (
        failure == "the sandbox self-test failed: read=True tcp=False unix=False "
        "metadata=False udp=False write=True setid=False"
    )


def test_canary_is_unreadable_however_it_is_reached(box: Box) -> None:
    """A file outside the trees cannot be read by name, by link or through ``/proc``."""
    (box.work / "note.txt").write_text("mine")
    (box.work / "link").symlink_to(box.canary)
    assert run(box, ["cat", "note.txt"]).stdout == "mine"
    by_python = "import sys; print(open(sys.argv[1]).read())"
    attempts = [
        ["cat", str(box.canary)],
        [sys.executable, "-I", "-S", "-c", by_python, str(box.canary)],
        ["cat", "link"],
        ["cat", f"/proc/{os.getpid()}/root{box.canary}"],
        ["cat", f"/proc/self/root{box.canary}"],
        ["ls", str(box.outside)],
    ]
    for argv in attempts:
        done = run(box, argv)
        assert done.returncode != 0, argv
        assert SECRET not in done.stdout and "canary" not in done.stdout, argv
        assert "Permission" in done.stderr, argv


def test_extended_attributes_are_out_of_reach(box: Box) -> None:
    """An attribute of a file outside the trees cannot be read; tools see a disk without any."""
    if sys.platform != "linux":  # the module runs on Linux alone (``pytestmark``)
        pytest.skip("extended attributes of the sandbox are a Linux matter")
    try:
        os.setxattr(box.canary, "user.note", SECRET.encode())
    except OSError:
        pytest.skip("the file system of the temporary folder keeps no user attributes")
    read = "import os, sys; print(os.getxattr(sys.argv[1], 'user.note'))"
    probe = [sys.executable, "-I", "-S", "-c", read, str(box.canary)]
    # Landlock has no right for it: without the filter any program reads the attribute.
    assert SECRET in subprocess.run(probe, capture_output=True, text=True).stdout
    done = run(box, probe)
    assert done.returncode != 0 and SECRET not in done.stdout
    assert "Operation not supported" in done.stderr
    (box.work / "note.txt").write_text("mine")
    done = run(box, ["sh", "-c", "ls -l note.txt && cp -a note.txt copy.txt && cat copy.txt"])
    assert (done.returncode, done.stderr) == (0, "")
    assert done.stdout.endswith("mine")


def test_kernel_and_may_functions_agree(box: Box) -> None:
    """``may_read`` and ``may_write`` say what the kernel enforces for the same paths."""
    (box.work / "note.txt").write_text("mine")
    (box.work / "link").symlink_to(box.canary)
    paths = [
        box.canary,
        box.outside,
        box.work / "link",
        box.work,
        box.work / "note.txt",
        box.home,
        box.scratch,
        Path("/etc/passwd"),
        Path("/usr/bin"),
        Path("/tmp"),
        Path("/var/lib"),
        Path.home(),
    ]
    enforced = python(box, ACCESS, *map(str, paths))
    for path in paths:
        name = str(path)
        decided = [sandbox.may_read(box.policy, name), sandbox.may_write(box.policy, name)]
        assert enforced[name] == decided, path
    assert enforced[str(box.work)] == [True, True]
    assert enforced[str(box.home)] == [True, True]
    assert enforced[str(box.scratch)] == [True, True]
    assert enforced["/usr/bin"] == [True, False]
    assert enforced["/tmp"] == [False, False]
    assert enforced[str(Path.home())] == [False, False]
    assert not (box.outside / "probe").exists()


def test_may_functions_inside_the_daemon(box: Box) -> None:
    """In-process checks refuse relative paths and the kernel's trees, and follow links."""
    (box.work / "link").symlink_to(box.outside / "new.txt")
    assert sandbox.may_write(box.policy, str(box.work / "not" / "yet" / "there.txt"))
    assert not sandbox.may_write(box.policy, str(box.work / "link"))
    assert not sandbox.may_read(box.policy, "note.txt")
    assert not sandbox.may_read(box.policy, f"/proc/{os.getpid()}/environ")
    assert not sandbox.may_read(box.policy, "/proc/self/environ")
    assert not sandbox.may_write(box.policy, "/dev/null")
    # The programs themselves may read /proc: only the daemon's own view is refused.
    assert python(box, REACH, str(os.getpid()))["own environ"] == "done"


def test_common_tools_work(box: Box) -> None:
    """Python, git with the guest's identity, a pipe and the system's programs run."""
    assert run(box, ["python3", "-c", "print(6 * 7)"]).stdout == "42\n"
    assert "python3" in run(box, ["ls", "/usr/bin"]).stdout
    script = "git init -q . && echo text > a.txt && git add -A && git commit -qm first"
    done = run(box, ["sh", "-c", script + " && git log -1 --format='%an <%ae> %cn'"])
    assert (done.stdout, done.stderr) == ("ada <ada@example.com> ada\n", "")
    done = run(box, ["sh", "-c", "yes | head -n 1"])
    assert (done.returncode, done.stdout, done.stderr) == (0, "y\n", "")


def test_devices_and_shared_memory(box: Box) -> None:
    """The device files work; shared memory works by name but cannot be listed."""
    done = run(box, ["sh", "-c", "echo x > /dev/null && head -c 4 /dev/urandom | wc -c"])
    assert (done.returncode, done.stdout.strip()) == (0, "4")
    done = run(box, [sys.executable, "-I", "-S", "-c", SHARED_MEMORY])
    assert (done.returncode, done.stdout) == (0, "shared\n"), done.stderr
    assert run(box, ["ls", "/dev/shm"]).returncode != 0
    assert run(box, ["ls", "/dev"]).returncode != 0


def test_environment_is_exactly_the_policys(box: Box) -> None:
    """The program gets the policy's environment whatever the caller passes."""
    policy = sandbox.policy_for(
        USER, box.home, str(box.work), str(box.scratch), extra_env={"OPENAI_API_KEY": "sk-guest"}
    )
    done = subprocess.run(
        sandbox.wrap(["env", "-0"], policy),
        env={**os.environ, "OWNER_SECRET": SECRET},
        capture_output=True,
        text=True,
    )
    pairs = [pair.split("=", 1) for pair in done.stdout.split("\0") if pair]
    assert dict(pairs) == policy.env
    assert policy.env["OPENAI_API_KEY"] == "sk-guest"
    assert policy.env["HOME"] == str(box.home)


def test_tcp_only_to_allowed_ports(box: Box) -> None:
    """A loopback server is reached only on a port of the policy; nothing can listen.

    A socket that was never bound would get a port from the kernel when it
    starts to listen, so listening itself is refused as well as binding.
    """
    with (
        socket.create_server(("127.0.0.1", 0)) as refused,
        socket.create_server(("127.0.0.1", 0)) as allowed,
    ):
        ports = [refused.getsockname()[1], allowed.getsockname()[1]]
        refused.settimeout(0.2)
        allowed.settimeout(5)
        policy = sandbox.policy_for(
            USER, box.home, str(box.work), str(box.scratch), extra_ports=ports[1:]
        )
        result = python(box, CONNECT, *map(str, ports), policy=policy)
        assert result == {
            "connect": ["PermissionError", "done"],
            "listen": "PermissionError",
            "listen_unbound": "PermissionError",
        }
        allowed.accept()[0].close()
        with pytest.raises(TimeoutError):
            refused.accept()
        policy = sandbox.policy_for(
            USER, box.home, str(box.work), str(box.scratch), extra_ports=ports, blocked_ports=ports
        )
        result = python(box, CONNECT, *map(str, ports), policy=policy)
        assert result["connect"] == ["PermissionError", "PermissionError"]


def test_named_unix_sockets_are_out_of_reach(box: Box, monkeypatch: pytest.MonkeyPatch) -> None:
    """No path-named or abstract socket can be connected to; a stream ``socketpair`` works."""
    name = f"kiss-test-sandbox-{os.getpid()}"
    monkeypatch.chdir(box.work)  # a socket address holds 108 bytes: name it from the folder
    with socket.socket(socket.AF_UNIX) as by_path, socket.socket(socket.AF_UNIX) as abstract:
        by_path.bind("s")
        by_path.listen()
        abstract.bind("\0" + name)
        abstract.listen()
        assert python(box, SOCKETS, "s", name) == {
            "path": "PermissionError",
            "abstract": "PermissionError",
            "stream pair": "done",
            "seqpacket pair": "done",
            "datagram pair": "PermissionError",
        }


def test_only_tcp_sockets_can_be_made(box: Box) -> None:
    """Sockets that would get around the TCP port rules are refused, made or converted."""
    assert python(box, FAMILIES) == {
        "no delay": "set",
        "protocol on top": "EPERM",
        "tcp": "made",
        "udp over IPv6": "EPERM",
        "netlink": "EPERM",
        "unix": "EPERM",
        "mptcp": "EPERM",
        "smc": "EPERM",
        "seqpacket": "EPERM",
        "packet": "EPERM",
    }


def test_other_processes_are_out_of_reach(box: Box) -> None:
    """The test process can be neither signalled nor read through ``/proc`` nor limited."""
    assert python(box, REACH, str(os.getpid())) == {
        "signal": "PermissionError",
        "environ": "PermissionError",
        "memory": "PermissionError",
        "root": "PermissionError",
        "limits": "PermissionError",
        "own limits": "done",
        "own environ": "done",
    }
    # Outside the sandbox a program of the same OS account gets at its limits.
    probe = [sys.executable, "-I", "-S", "-c", REACH, str(os.getpid())]
    outside = subprocess.run(probe, capture_output=True, text=True, check=True)
    assert json.loads(outside.stdout)["limits"] == "done"


def test_no_new_privileges(box: Box) -> None:
    """The flag is set, so ``sudo`` cannot elevate."""
    assert "NoNewPrivs:\t1" in run(box, ["cat", "/proc/self/status"]).stdout
    if shutil.which("sudo"):
        done = run(box, ["sudo", "-n", "true"])
        assert done.returncode != 0
        assert "no new privileges" in done.stderr


def test_refused_system_calls(box: Box) -> None:
    """Every call of the filter's lists answers its error; outside the sandbox they do not."""
    _, _, refused, unsupported = sandbox_exec._ARCHITECTURES[platform.machine()]
    assert python(box, SYSCALLS, json.dumps(refused)) == dict.fromkeys(refused, "EPERM")
    result = python(box, SYSCALLS, json.dumps(unsupported))
    assert result == dict.fromkeys(unsupported, "ENOTSUP")
    harmless = {name: refused[name] for name in ("unshare", "inotify_init1", "setns")}
    outside = subprocess.run(
        [sys.executable, "-I", "-S", "-c", SYSCALLS, json.dumps(harmless | unsupported)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    assert not {"EPERM", "ENOTSUP"} & set(json.loads(outside.stdout).values())


def test_foreign_system_call_numbers_kill(box: Box) -> None:
    """A call numbered for the x32 ABI, or made through the 32-bit entry, kills the program."""
    x32_getpid = "import ctypes; ctypes.CDLL(None).syscall(ctypes.c_long(0x40000000 + 39))"
    done = run(box, [sys.executable, "-I", "-S", "-c", x32_getpid])
    assert done.returncode == -signal.SIGSYS
    if platform.machine() == "x86_64":
        code = [sys.executable, "-I", "-S", "-c", INT_80]
        outside = subprocess.run(code, capture_output=True, text=True)
        if outside.stdout == "True\n":  # the kernel has the 32-bit entry
            assert run(box, code).returncode == -signal.SIGSYS


def test_grandchild_inherits_everything(box: Box) -> None:
    """A program started by a program started by the sandboxed shell is held the same way."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        probe = [sys.executable, "-I", "-S", "-c", INHERITED]
        arguments = [str(box.canary), str(server.getsockname()[1]), str(os.getpid())]
        done = run(box, ["sh", "-c", 'sh -c \'"$@"\' sh "$@"', "sh", *probe, *arguments])
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {
        "read": "PermissionError",
        "tcp": "PermissionError",
        "unix": "PermissionError",
        "signal": "PermissionError",
        "write": "done",
        "NoNewPrivs": "1",
        "Seccomp": "2",
    }
    assert (box.work / "grandchild.txt").exists()


def test_wrapped_command_runs_on_a_terminal(box: Box) -> None:
    """``pty.fork`` and ``os.execvpe`` of the wrapped command: a working, confined terminal."""
    code = [sys.executable, "-I", "-S", "-c", TERMINAL]
    output, status = in_terminal(sandbox.wrap(code, box.policy), dict(os.environ), box.work)
    assert status == 0, output
    assert "stdin is /dev/pts/" in output
    assert "by name done" in output
    assert "size 0" in output
    # No input can be put into the terminal: a shell outside may share it.
    assert "typing EPERM" in output and "pasting EPERM" in output
    output, status = in_terminal(
        sandbox.wrap(["cat", str(box.canary)], box.policy), box.policy.env, box.work
    )
    assert status == 1
    assert "Permission denied" in output and SECRET not in output


def test_another_terminal_is_out_of_reach(box: Box) -> None:
    """A terminal the program was not started on cannot be opened, and none can be made."""
    master, slave = pty.openpty()  # stands for the terminal of another user of the OS account
    try:
        result = python(box, OTHER_TERMINALS, os.ttyname(slave))
    finally:
        os.close(master)
        os.close(slave)
    assert result == {"another": "PermissionError", "new": "PermissionError"}


def test_terminal_of_the_starter_is_left(box: Box) -> None:
    """Started with pipes by a process on a terminal, a program cannot open that terminal."""
    probe = [sys.executable, "-I", "-S", "-c", OWN_TERMINAL]
    wrapped = [json.dumps(sandbox.wrap(probe, box.policy)) for _ in range(2)]
    daemon = [sys.executable, "-I", "-S", "-c", DAEMON, *wrapped]
    output, status = in_terminal(daemon, dict(os.environ), box.work)
    assert status == 0, output
    assert "with pipes: ENXIO" in output
    # Started on the terminal itself, as a command typed there, it keeps it.
    assert "on the terminal: opened" in output


def test_inherited_descriptors_are_closed(box: Box) -> None:
    """A descriptor the caller passes on does not reach the program."""
    code = "import os, sys\ntry:\n os.fstat(int(sys.argv[1]))\n print('open')\n"
    code += "except OSError:\n print('closed')\n"
    reader, writer = os.pipe()
    try:
        probe = [sys.executable, "-I", "-S", "-c", code, str(writer)]
        unconfined = subprocess.run(probe, capture_output=True, text=True, pass_fds=[writer])
        assert unconfined.stdout == "open\n"
        assert run(box, probe, pass_fds=[writer]).stdout == "closed\n"
    finally:
        os.close(reader)
        os.close(writer)


def test_launcher_runs_no_code_of_the_guest(box: Box) -> None:
    """Modules planted in the work folder and Python's variables do not reach the launcher."""
    for name in ("ctypes", "hashlib", "signal", "stat", "struct", "termios", "sitecustomize"):
        (box.work / f"{name}.py").write_text("open('planted-code-ran', 'w').close()\n")
    env = {**box.policy.env, "PYTHONPATH": str(box.work), "PYTHONHOME": str(box.work)}
    wrapped = sandbox.wrap(["true"], box.policy)
    done = subprocess.run(wrapped, env=env, cwd=box.work, capture_output=True, text=True)
    assert (done.returncode, done.stderr) == (0, "")
    assert not (box.work / "planted-code-ran").exists()


def test_exit_statuses(box: Box) -> None:
    """The program's status passes through; a program that cannot start gives 127 or 126."""
    assert run(box, ["sh", "-c", "exit 7"]).returncode == 7
    assert run(box, ["sh", "-c", "kill -9 $$"]).returncode == -signal.SIGKILL
    done = run(box, ["no-such-program"])
    assert done.returncode == 127
    assert done.stderr == "kiss sandbox: no-such-program: command not found\n"
    (box.work / "script").write_text("#!/bin/sh\necho ran\n")
    done = run(box, ["./script"])
    assert (done.returncode, done.stderr) == (126, "kiss sandbox: ./script: Permission denied\n")
    tool = box.outside / "tool"
    tool.write_text("#!/bin/sh\necho ran\n")
    tool.chmod(0o755)
    done = run(box, [str(tool)])
    assert (done.returncode, done.stdout) == (126, "")


def test_policy_file_is_private_checked_and_used_once(box: Box) -> None:
    """The launcher deletes the policy file and refuses a missing, altered or linked one."""
    argv = sandbox.wrap(["cat", str(box.canary)], box.policy)
    policy_file = Path(argv[5])
    assert policy_file.parent == box.scratch
    assert stat.S_IMODE(policy_file.stat().st_mode) == 0o600
    original = policy_file.read_bytes()
    assert SECRET.encode() not in original
    policy_file.write_bytes(original + f"read\0{box.outside}\0".encode())
    for expected in ("not the one the command line names", "cannot read the policy"):
        done = subprocess.run(argv, env=box.policy.env, capture_output=True, text=True)
        assert (done.returncode, done.stdout) == (125, "")
        assert expected in done.stderr
        assert not policy_file.exists()
    spare = box.scratch / "spare"
    spare.write_bytes(original)
    policy_file.symlink_to(spare)
    done = subprocess.run(argv, env=box.policy.env, capture_output=True, text=True)
    assert (done.returncode, done.stdout) == (125, "")
    assert spare.exists()
    done = subprocess.run(argv[:5], capture_output=True, text=True)
    assert done.returncode == 125 and "usage" in done.stderr


def test_policy_file_that_cannot_be_deleted(box: Box) -> None:
    """A read-only temporary folder does not stop the program: deleting is best effort."""
    argv = sandbox.wrap(["echo", "ran"], box.policy)
    box.scratch.chmod(0o500)
    try:
        done = subprocess.run(argv, env=box.policy.env, capture_output=True, text=True)
    finally:
        box.scratch.chmod(0o700)
    assert (done.returncode, done.stdout) == (0, "ran\n")
    assert Path(argv[5]).exists()


def test_wrap_refuses_what_it_cannot_express(box: Box) -> None:
    """An empty command, a variable with a NUL or a bad name are errors, not guesses."""
    with pytest.raises(ValueError, match="no program"):
        sandbox.wrap([], box.policy)
    for env in ({"A": "x\0y"}, {"A=B": "x"}, {"": "x"}):
        policy = dataclasses.replace(box.policy, env={**box.policy.env, **env})
        with pytest.raises(ValueError):
            sandbox.wrap(["true"], policy)
    assert [name for name in os.listdir(box.scratch) if name.startswith(".kiss-sandbox")] == []


def test_missing_tree_is_skipped(box: Box) -> None:
    """A path of the policy that does not exist gives no access and no failure."""
    policy = dataclasses.replace(box.policy, read=(*box.policy.read, Path("/no/such/tree")))
    assert run(box, ["echo", "ran"], policy).stdout == "ran\n"


def test_symbolic_link_cannot_move_a_tree(box: Box) -> None:
    """A link put where a tree of the policy was gives the programs nothing."""
    box.work.rename(box.work.with_name("moved"))
    box.work.symlink_to(box.outside)
    done = run(box, ["sh", "-c", f"cat canary; echo x > {box.outside}/new.txt; ls"])
    assert done.stdout == ""
    assert done.stderr.count("Permission denied") == 3
    assert not (box.outside / "new.txt").exists()


def test_symbolic_link_cannot_move_the_policy_file(box: Box) -> None:
    """A link put where the default temporary folder was stops ``wrap``; nothing is written."""
    policy = sandbox.policy_for(USER, box.home, str(box.work))
    temporary = box.home / "tmp"
    assert policy.env["TMPDIR"] == str(temporary) and temporary.is_dir()
    assert policy.write == (box.home, box.work)
    temporary.rmdir()
    temporary.symlink_to(box.outside)
    with pytest.raises(OSError):
        sandbox.wrap(["true"], policy)
    assert os.listdir(box.outside) == ["canary"]


def test_policy_defaults(box: Box, monkeypatch: pytest.MonkeyPatch) -> None:
    """The environment is built from nothing and the ports from the three lists."""
    monkeypatch.setenv("LC_TIME", "C")
    monkeypatch.setenv("TZ", "UTC")
    monkeypatch.setenv("OWNER_SECRET", SECRET)
    policy = sandbox.policy_for(
        USER,
        box.home,
        str(box.work),
        str(box.scratch),
        extra_env={"TERM": "xterm-256color"},
        extra_ports=[8080, 9090, 0, 70000],
        blocked_ports=[443, 9090],
    )
    assert policy.tcp_ports == (8080,)
    assert policy.home == box.home
    assert policy.write == (box.home, box.work, box.scratch)
    assert set(policy.env) - {name for name in os.environ if name.startswith("LC_")} == {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "TERM",
        "TZ",
        "TMPDIR",
        "TMP",
        "TEMP",
        "KISS_HOME",
        "KISS_WORKDIR",
        "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL",
        "GIT_COMMITTER_NAME",
        "GIT_COMMITTER_EMAIL",
    }
    assert policy.env["PATH"] == os.environ["PATH"]
    assert policy.env["TERM"] == "xterm-256color"
    assert policy.env["LC_TIME"] == "C" and policy.env["TZ"] == "UTC"
    assert policy.env["TMPDIR"] == policy.env["TMP"] == policy.env["TEMP"] == str(box.scratch)
    assert policy.env["KISS_HOME"] == str(box.home / ".kiss")
    assert policy.env["KISS_WORKDIR"] == str(box.work)
    assert policy.env["USER"] == policy.env["LOGNAME"]
    nobody = sandbox.policy_for("", box.home, "")
    assert not {"KISS_WORKDIR", "GIT_AUTHOR_NAME", "GIT_COMMITTER_EMAIL"} & set(nobody.env)
    assert nobody.write == (box.home,)
    assert nobody.tcp_ports == ()


def test_readable_trees(box: Box, monkeypatch: pytest.MonkeyPatch) -> None:
    """The daemon's ``PATH`` and extra trees are readable; a home's top level never is."""
    tools = box.outside / "bin"
    tools.mkdir()
    (tools / "hello").write_text("#!/bin/sh\necho hello from the path\n")
    (tools / "hello").chmod(0o755)
    documents = box.outside / "documents"
    documents.mkdir()
    (documents / "page.txt").write_text("extra")
    monkeypatch.setenv("PATH", f"{Path.home()}:{tools}:relative/bin:/no/such/bin:/usr/bin:/bin")
    policy = sandbox.policy_for(
        USER, box.home, str(box.work), str(box.scratch), extra_read=[documents, box.work / "sub"]
    )
    assert tools in policy.read and documents in policy.read
    assert not {Path.home(), Path("relative/bin"), Path("/no/such/bin"), box.work / "sub"} & set(
        policy.read
    )
    assert not any(Path.home().is_relative_to(tree) for tree in (*policy.read, *policy.write))
    assert run(box, ["hello"], policy).stdout == "hello from the path\n"
    assert run(box, ["cat", str(documents / "page.txt")], policy).stdout == "extra"
    assert run(box, ["cat", str(box.canary)], policy).returncode != 0
    done = run(box, ["sh", "-c", f"echo x > {documents}/new.txt"], policy)
    assert done.returncode != 0 and not (documents / "new.txt").exists()


def test_secret_places_are_never_granted(box: Box, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tree that is, holds or lies in the machine home or a credential folder is refused."""
    machine = box.outside / "machine"  # a machine home of this test's own
    monkeypatch.setenv("KISS_HOME", str(machine))
    assert machine_home() == machine
    refused = [
        str(Path.home()),
        "/",
        str(Path.home() / ".ssh" / "keys"),
        str(machine),
        str(machine / "keys"),
        str(machine / "users" / "bob" / "store"),
    ]
    for tree in refused:
        with pytest.raises(ValueError, match="would expose"):
            sandbox.policy_for(USER, box.home, tree)
        with pytest.raises(ValueError, match="would expose"):
            sandbox.policy_for(USER, box.home, str(box.work), scratch_dir=tree)
        with pytest.raises(ValueError, match="would expose"):
            sandbox.policy_for(USER, Path(tree), str(box.work))
        with pytest.raises(ValueError, match="would expose"):
            sandbox.policy_for(USER, box.home, str(box.work), extra_read=[Path(tree)])
    # A guest's own home in the machine home, and a project another guest shares.
    home = machine / "users" / "ada" / "home"
    shared = machine / "users" / "bob" / "home" / "work" / "project"
    shared.mkdir(parents=True)
    policy = sandbox.policy_for(USER, home, str(shared))
    assert policy.write == (home, shared)
    assert stat.S_IMODE(home.stat().st_mode) == 0o700


def test_git_worktree(box: Box) -> None:
    """A linked worktree can commit; a ``.git`` file the guest forged grants nothing."""
    repository = box.outside / "repository"
    repository.mkdir()
    owner_git(repository, "init", "-q", "-b", "main")
    (repository / "a.txt").write_text("a")
    owner_git(repository, "add", "-A")
    owner_git(repository, "commit", "-qm", "first")
    worktree = box.outside / "worktree"
    owner_git(repository, "worktree", "add", "-q", "-b", "guest", str(worktree))
    (worktree / "sub").mkdir()
    script = "echo b > b.txt && git add b.txt && git commit -qm second && git log -1 --format=%an"
    for folder in (worktree, worktree / "sub"):
        policy = sandbox.policy_for(USER, box.home, str(folder), str(box.scratch))
        assert policy.write == (box.home, folder, repository / ".git", box.scratch)
        # From a subfolder git must still read the worktree's ``.git`` file.
        assert (worktree / ".git" in policy.read) == (folder != worktree)
        done = subprocess.run(
            sandbox.wrap(["sh", "-c", script], policy),
            env=policy.env,
            cwd=folder,
            capture_output=True,
            text=True,
        )
        assert (done.returncode, done.stdout) == (0, "ada\n"), done.stderr
    # git 2.48 can name the worktree relative to the folder the name is kept in.
    kept = repository / ".git" / "worktrees" / "worktree"
    (kept / "gitdir").write_text(os.path.relpath(worktree / ".git", kept) + "\n")
    policy = sandbox.policy_for(USER, box.home, str(worktree), str(box.scratch))
    assert policy.write == (box.home, worktree, repository / ".git", box.scratch)
    # Forged: the pointer of a real worktree, copied into another folder or linked from it.
    forged = box.work / "forged"
    forged.mkdir()
    shutil.copy(worktree / ".git", forged / ".git")
    linked = box.work / "linked"
    linked.mkdir()
    (linked / ".git").symlink_to(worktree / ".git")
    # Forged: a pointer to a repository that does not exist.
    dangling = box.work / "dangling"
    dangling.mkdir()
    (dangling / ".git").write_text(f"gitdir: {box.outside}/none/.git/worktrees/w\n")
    # Forged: a look-alike repository inside the guest's own folder.
    nested = box.work / "nested"
    inner = nested / "x" / ".git" / "worktrees" / "w"
    inner.mkdir(parents=True)
    (nested / ".git").write_text(f"gitdir: {inner}\n")
    (inner / "gitdir").write_text(f"{nested / '.git'}\n")
    # Not a pointer at all: a FIFO (it must not be waited for) and a plain repository.
    fifo = box.work / "fifo"
    fifo.mkdir()
    os.mkfifo(fifo / ".git")
    plain = box.work / "plain"
    (plain / ".git").mkdir(parents=True)
    for folder in (forged, linked, dangling, nested, fifo, plain):
        policy = sandbox.policy_for(USER, box.home, str(folder), str(box.scratch))
        assert policy.write == (box.home, folder, box.scratch), folder
        assert not any(tree.name == ".git" for tree in policy.read), folder


def test_metadata_is_confined(box: Box) -> None:
    """Path, dirfd, read-only fd and O_PATH metadata cannot reach a read-only tree."""
    policy = dataclasses.replace(box.policy, read=(*box.policy.read, box.canary.parent))
    inside = box.work / "metadata"
    inside.write_text("mine")
    link = box.work / "outside-link"
    link.symlink_to(box.canary)
    before = box.canary.stat()
    code = r"""
import ctypes, errno, json, os, platform, sys
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
numbers = ({"chmod":90,"fchmod":91,"chown":92,"fchown":93,"lchown":94,
            "utime":132,"utimes":235,"fchownat":260,"futimesat":261,
            "fchmodat":268,"utimensat":280,"fchmodat2":452}
           if platform.machine() == "x86_64" else
           {"fchmod":52,"fchmodat":53,"fchownat":54,"fchown":55,
            "utimensat":88,"fchmodat2":452})
result = {}
for path in sys.argv[1:]:
    fd = os.open(path, os.O_RDONLY)
    opath = os.open(path, os.O_PATH)
    directory = os.open(os.path.dirname(path), os.O_PATH)
    name = os.fsencode(os.path.basename(path))
    times = (ctypes.c_long * 4)(1234567890, 123, 1234567890, 456)
    calls = {
        "chmod": (os.fsencode(path), 0o640), "fchmod": (fd, 0o640),
        "chown": (os.fsencode(path), -1, os.getgid()),
        "lchown": (os.fsencode(path), -1, os.getgid()),
        "fchown": (fd, -1, os.getgid()),
        "fchownat": (directory, name, -1, os.getgid(), 0),
        "utime": (os.fsencode(path), times), "utimes": (os.fsencode(path), times),
        "futimesat": (directory, name, times),
        "fchmodat": (directory, name, 0o640),
        "utimensat": (directory, name, times, 0),
        "fchmodat2": (opath, b"", 0o640, 0x1000),
    }
    values = {}
    for call, args in calls.items():
        if call not in numbers:
            continue
        value = libc.syscall(ctypes.c_long(numbers[call]), *args)
        values[call] = "ok" if value == 0 else errno.errorcode[ctypes.get_errno()]
    for call in ("fd-times", "proc-opath"):
        try:
            if call == "fd-times":
                os.utime(fd, ns=(123, 456))
            else:
                os.chmod(f"/proc/self/fd/{opath}", 0o640)
            values[call] = "ok"
        except OSError as e:
            values[call] = errno.errorcode[e.errno]
    result[path] = values
    os.close(fd); os.close(opath); os.close(directory)
print(json.dumps(result))
"""
    result = python(box, code, str(inside), str(box.canary), str(link), policy=policy)
    assert set(result[str(inside)].values()) == {"ok"}
    assert set(result[str(box.canary)].values()) == {"EPERM"}
    # lchown on the link itself is allowed: it changes only an inode in work.
    assert {k: v for k, v in result[str(link)].items() if k != "lchown"} == {
        k: "EPERM" for k in result[str(link)] if k != "lchown"
    }
    after = box.canary.stat()
    assert (after.st_mode, after.st_gid, after.st_mtime_ns) == (
        before.st_mode,
        before.st_gid,
        before.st_mtime_ns,
    )
    for command in (
        ["chmod", "777", str(box.canary)],
        ["chown", f":{os.getgid()}", str(box.canary)],
        ["touch", "-d", "2001-01-01", str(box.canary)],
    ):
        done = run(box, command)
        assert done.returncode != 0, done


# Kernel setup/allocation failures, stale notification IDs and listener I/O errors
# cannot be deterministically forced without replacing kernel calls or exhausting
# machine resources. These fail-closed branches are not mocked. The supervisor-death
# test verifies the real fallback; architecture/kernel-version branches require
# their actual machines (the suite is native Linux, not an emulated kernel).
def test_metadata_arguments_and_link_semantics(box: Box) -> None:
    """Malformed guest pointers/flags fail closed; link and timestamp semantics are retained."""
    code = r"""
import ctypes, errno, json, os, platform
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
x86 = platform.machine() == "x86_64"
def call(number, *args):
    value = libc.syscall(ctypes.c_long(number), *args)
    return "ok" if value == 0 else errno.errorcode[ctypes.get_errno()]
open("file", "w").close()
os.symlink("file", "link")
fd = os.open("file", os.O_RDONLY)
times = (ctypes.c_long * 4)(0, (1<<30)-2, 0, (1<<30)-2)
result = {"omit": call(280 if x86 else 88, -100, b"file", times, 0),
    "now": call(280 if x86 else 88, fd, 0, 0, 0),
    "empty": call(452, fd, b"", 0o640, 0),
    "empty-allowed": call(452, fd, b"", 0o640, 0x1000),
    "bad-fd": call(91 if x86 else 52, -1, 0o640),
    "bad-flags": call(452, -100, b"file", 0o640, 0x4000),
    "bad-pointer": call(452, -100, ctypes.c_void_p(1), 0o640, 0),
    "null-pointer": call(452, -100, 0, 0o640, 0),
    "long-path": call(452, -100, b"x"*4096, 0o640, 0),
    "missing": call(452, -100, b"missing", 0o640, 0),
    "link-mode": call(452, -100, b"link", 0o600, 0x100)}
libc.mmap.restype = ctypes.c_void_p
page = os.sysconf("SC_PAGESIZE")
region = libc.mmap(None, page * 2, 3, 0x22, -1, 0)
assert region != ctypes.c_void_p(-1).value
ctypes.memset(region + page - 4, 120, 4)
assert libc.munmap(ctypes.c_void_p(region + page), page) == 0
result["short-path"] = call(452, -100, ctypes.c_void_p(region + page - 4), 0o640, 0)
result["short-times"] = call(
    280 if x86 else 88, -100, b"file", ctypes.c_void_p(region + page - 4), 0)
libc.munmap(ctypes.c_void_p(region), page)
os.utime("link", ns=(123, 456), follow_symlinks=False)
assert os.lstat("link").st_mtime_ns == 456
assert os.stat("file").st_mtime_ns != 456
if x86:
    badtimes = (ctypes.c_long * 4)(0, -1, 0, 0)
    result["bad-times"] = call(235, b"file", badtimes)
print(json.dumps(result))
"""
    result = python(box, code)
    assert result.pop("bad-times", "EINVAL") == "EINVAL"
    assert result == {
        "omit": "ok",
        "now": "ok",
        "empty": "ENOENT",
        "empty-allowed": "ok",
        "bad-fd": "EBADF",
        "bad-flags": "EINVAL",
        "bad-pointer": "EFAULT",
        "null-pointer": "EFAULT",
        "short-path": "EFAULT",
        "short-times": "EFAULT",
        "long-path": "ENAMETOOLONG",
        "missing": "ENOENT",
        "link-mode": "ENOTSUP",
    }


def test_inode_flag_setters_are_refused(box: Box) -> None:
    """Linux's new path setter and the old read-only-fd ioctls cannot bypass metadata policy."""
    policy = dataclasses.replace(box.policy, read=(*box.policy.read, box.outside))
    code = r"""
import ctypes, errno, fcntl, json, os, struct, sys
libc = ctypes.CDLL(None, use_errno=True)
attributes = struct.pack("=QIIII", 0, 0, 0, 0, 0)
result = {}
value = libc.syscall(ctypes.c_long(469), -100, os.fsencode(sys.argv[1]), attributes, 24, 0)
result["file_setattr"] = "ok" if value == 0 else errno.errorcode[ctypes.get_errno()]
fd = os.open(sys.argv[1], os.O_RDONLY)
for request in (0x40086602, 0x40046602, 0x40087602, 0x40047602, 0x401c5820, 0x40047211,
                0x40806685, 0x800c6613, 0x12345678):
    try:
        fcntl.ioctl(fd, request, bytes(32))
        result[str(request)] = "ok"
    except OSError as e:
        result[str(request)] = errno.errorcode[e.errno]
print(json.dumps(result))
"""
    assert set(python(box, code, str(box.canary), policy=policy).values()) == {"EPERM"}


def test_metadata_path_race(box: Box) -> None:
    """A symlink swapped by another thread never redirects an authorized operation."""
    before = box.canary.stat()
    code = r"""
import os, sys, threading
outside = sys.argv[1]
open("inside", "w").close()
os.symlink("inside", "changing")
def swap():
    for i in range(3000):
        os.symlink(outside if i % 2 else "inside", "next")
        os.replace("next", "changing")
thread = threading.Thread(target=swap)
thread.start()
for i in range(3000):
    try:
        os.chmod("changing", 0o777)
        os.utime("changing", ns=(123, 456))
    except PermissionError:
        pass
thread.join()
print("safe")
"""
    done = run(box, [sys.executable, "-c", code, str(box.canary)])
    assert (done.returncode, done.stdout) == (0, "safe\n"), done.stderr
    after = box.canary.stat()
    assert (after.st_mode, after.st_mtime_ns) == (before.st_mode, before.st_mtime_ns)


def test_metadata_supervisor_lifetime(box: Box) -> None:
    """The supervisor is unreadable, forwards termination, and fails closed when killed."""
    code = r"""
import errno, os, sys
open("target", "w").close()
for name in ("mem", "environ", "fd/0"):
    try:
        open(f"/proc/{os.getppid()}/{name}", "rb")
    except PermissionError:
        pass
    else:
        raise AssertionError(name)
print(os.getpid(), flush=True)
if sys.stdin.readline():
    try:
        os.chmod("target", 0o777)
    except OSError as e:
        print(errno.errorcode[e.errno], flush=True)
    else:
        raise AssertionError("metadata resumed without supervisor")
"""
    for signum in (signal.SIGTERM, signal.SIGKILL):
        with subprocess.Popen(
            sandbox.wrap([sys.executable, "-c", code], box.policy),
            env={},
            cwd=box.work,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as process:
            assert process.stdout and process.stdin
            child = int(process.stdout.readline())
            process.send_signal(signum)
            assert process.wait(timeout=5) == -signum
            if signum == signal.SIGKILL:
                process.stdin.write("go\n")
                process.stdin.flush()
                assert process.stdout.readline() == "ENOSYS\n"
            else:
                with pytest.raises(ProcessLookupError):
                    os.kill(child, 0)


def test_no_default_network_or_datagrams(box: Box) -> None:
    """No metadata endpoint, direct TCP, UDP, raw, packet or netlink sockets."""
    assert box.policy.tcp_ports == ()
    code = (
        ATTEMPT
        + r"""
print(json.dumps({
    "metadata": attempt(socket.create_connection, ("169.254.169.254", 80), 1),
    "https": attempt(socket.create_connection, ("1.1.1.1", 443), 1),
    "udp": attempt(socket.socket, socket.AF_INET, socket.SOCK_DGRAM),
    "raw": attempt(socket.socket, socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_ICMP),
    "netlink": attempt(socket.socket, socket.AF_NETLINK, socket.SOCK_RAW),
}))
"""
    )
    assert set(python(box, code).values()) == {"PermissionError"}


def test_runtime_code_cannot_be_granted_for_writing(box: Box) -> None:
    """The running environment and package, their parents and descendants are protected."""
    package = Path(sandbox.__file__).resolve().parent.parent
    for tree in (
        Path(sys.prefix),
        Path(sys.prefix) / "bin",
        package,
        package / "core",
        package.parent,
    ):
        with pytest.raises(ValueError, match="runtime code"):
            sandbox.policy_for(USER, box.home, str(tree), str(box.scratch))
    assert isinstance(sandbox.limits(), list)


def test_no_setid_files_or_replacement_filter(box: Box) -> None:
    """An external OS account cannot execute a set-id file planted by a guest program."""
    code = r"""
import ctypes, errno, json, os, platform
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
x86 = platform.machine() == "x86_64"
def call(number, *args):
    result = libc.syscall(ctypes.c_long(number), *args)
    return errno.errorcode[ctypes.get_errno()] if result < 0 else "allowed"
open("binary", "w").close()
result = {"chmod": call(90 if x86 else 53, *
    ((b"binary", 0o4755) if x86 else (-100, b"binary", 0o4755))),
    "create": call(257 if x86 else 56, -100, b"created", os.O_CREAT | os.O_WRONLY, 0o4755),
    "filter": call(317 if x86 else 277, 1, 0, 0),
    "prctl-filter": call(157 if x86 else 167, 22, 2, 0, 0, 0),
    "namespace": call(56 if x86 else 220, 0x10000000 | 17, 0, 0, 0, 0),
    "clone3": call(435, 0, 0), "openat2": call(437, -100, b"binary", 0, 0)}
print(json.dumps(result))
"""
    result = python(box, code)
    assert result == {
        "chmod": "EPERM",
        "create": "EPERM",
        "filter": "EPERM",
        "prctl-filter": "EPERM",
        "namespace": "EPERM",
        "clone3": "ENOSYS",
        "openat2": "ENOSYS",
    }


def test_installed_runtime_inside_machine_home(box: Box) -> None:
    """An actual venv and copied launcher in machine home work without exposing its keys."""
    machine = box.outside / "machine"
    application = machine / "application" / "src" / "kiss" / "core"
    application.mkdir(parents=True)
    for module in (sandbox, sandbox_exec):
        assert module.__file__
        shutil.copyfile(module.__file__, application / Path(module.__file__).name)
    environment = machine / "application" / ".venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(environment)], check=True)
    canary = machine / "machine.key"
    canary.write_text(SECRET)
    code = r"""
import importlib.util, os, subprocess, sys
from pathlib import Path
source, home, work, machine = map(Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location("installed_sandbox", source / "sandbox.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
policy = module.policy_for("guest@example.com", home, str(work))
probe = ("import os, sys; print(open(sys.argv[1]).read()[:1]); "
         "print(os.listdir(sys.prefix)); open(sys.argv[2]).read()")
done = subprocess.run(module.wrap([sys.executable, "-S", "-c", probe,
    str(source / "sandbox.py"), str(machine / "machine.key")], policy),
    env={}, cwd=work, text=True, capture_output=True)
assert done.returncode == 1 and "Permission denied" in done.stderr, done
assert done.stdout.startswith("#\n"), done.stdout
assert module.may_read(policy, str(source / "sandbox.py"))
assert module.may_read(policy, sys.executable)
assert not module.may_read(policy, str(machine / "machine.key"))
assert not module.may_write(policy, str(source / "sandbox.py"))
print("installed runtime works")
"""
    env = {**os.environ, "KISS_HOME": str(machine), "PYTHONPATH": os.pathsep.join(sys.path)}
    done = subprocess.run(
        [
            str(environment / "bin" / "python"),
            "-c",
            code,
            str(application),
            str(machine / "users" / "guest" / "home"),
            str(box.work),
            str(machine),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (done.returncode, done.stdout) == (0, "installed runtime works\n"), done.stderr


def _serve_proxy(server: socket.socket, requests: list[bytes]) -> None:
    """Answer two HTTP proxy requests on a real listening socket."""
    for _ in range(2):
        connection, _ = server.accept()
        with connection:
            requests.append(connection.recv(4096))
            connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nproxy\n")


def test_http_uses_only_the_proxy(box: Box) -> None:
    """curl and Python reach a real HTTP listener through a proxy URL, without DNS."""
    import threading

    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(10)
        port = server.getsockname()[1]
        requests: list[bytes] = []

        thread = threading.Thread(target=_serve_proxy, args=(server, requests))
        thread.start()
        proxy = f"http://127.0.0.1:{port}"
        policy = sandbox.policy_for(
            USER,
            box.home,
            str(box.work),
            str(box.scratch),
            extra_ports=[port],
            extra_env={"http_proxy": proxy},
        )
        try:
            for command in (
                [
                    "curl",
                    "--silent",
                    "--show-error",
                    "--max-time",
                    "5",
                    "http://no-such-host.invalid/test",
                ],
                [
                    sys.executable,
                    "-c",
                    "import urllib.request; "
                    "url = 'http://no-such-host.invalid/test'; "
                    "response = urllib.request.urlopen(url, timeout=5); "
                    "print(response.read().decode(), end='')",
                ],
            ):
                done = run(box, command, policy)
                assert (done.returncode, done.stdout) == (0, "proxy\n"), done.stderr
        finally:
            thread.join(12)
        assert len(requests) == 2
        assert all(
            request.startswith(b"GET http://no-such-host.invalid/test ") for request in requests
        )


FIRST_ASKED_BY_A_GUEST = """
import sys
from pathlib import Path
from kiss.core import guest, sandbox, user_context
guest.install()
root = Path(sys.argv[1])
with user_context.use(user_context.UserContext("ada@example.com", root / "store", root / "home")):
    print(repr(sandbox.available()))
"""
"""A daemon whose first question about the sandbox comes from a guest's context."""


def test_the_self_test_is_the_machines_when_a_guest_asks_first(tmp_path: Path) -> None:
    """The answer inside a guest's context is the machine's answer.

    The self-test starts a program for a made-up user.  A daemon refuses
    every program a guest starts outside that guest's sandbox, and a
    self-test refused that way would be kept as the answer of the process:
    no guest could run anything again.
    """
    done = subprocess.run(
        [sys.executable, "-c", FIRST_ASKED_BY_A_GUEST, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (done.returncode, done.stdout.strip()) == (0, repr(sandbox.available())), done.stderr


def test_seatbelt_profile(box: Box) -> None:
    """The macOS profile names the policy's trees and ports and nothing of the outside."""
    policy = dataclasses.replace(box.policy, read=(Path('/odd "name"'),), tcp_ports=(443, 8080))
    profile = sandbox._seatbelt_profile(policy)
    lines = profile.splitlines()
    assert lines[:2] == ["(version 1)", "(deny default)"]
    assert all(line.count("(") == line.count(")") for line in lines)
    trees = " ".join(f'(subpath "{tree}")' for tree in policy.write)
    assert f"(allow file-read* file-write* file-map-executable {trees})" in lines
    assert '(allow file-read* file-map-executable (subpath "/odd \\"name\\""))' in lines
    assert '(remote tcp "localhost:443") (remote tcp "localhost:8080"))' in profile
    assert "remote udp" not in profile
    assert "mDNSResponder" not in profile
    assert str(box.outside) not in profile
    # Of the pseudo-terminals only those the sandboxed program made can be opened.
    ttys = [line for line in lines if "/dev/ttys" in line]
    assert len(ttys) == 2 and ttys[1] == '(allow file-ioctl (regex #"^/dev/ttys[0-9]+$"))'
    assert ttys[0].endswith('(extension "com.apple.sandbox.pty")))')
    assert f'(allow file-read* (literal "{sandbox._LAUNCHER}"))' in lines
    assert lines[-2].startswith('(deny mach-lookup (global-name "com.apple.SecurityServer")')
    assert lines[-1] == "(deny file-write-setugid)"
