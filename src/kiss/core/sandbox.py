# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The kernel sandbox around the programs of a guest.

Every guest of a machine runs under the owner's OS account, so the
operating system's file permissions do not keep a guest's programs (the
Bash tools, the terminal tab, MCP stdio servers, git) away from the
owner's files or another guest's.  A :class:`Policy` says what the
programs of one guest may touch, and :func:`wrap` turns a command into
one the kernel holds to it::

    policy = policy_for("ada@example.com", home, work_dir, scratch_dir)
    subprocess.Popen(wrap(["git", "status"], policy), env={}, cwd=work_dir)

The wrapped command needs no ``preexec_fn``: it is an argument vector, as
good for :class:`subprocess.Popen` as for ``pty.fork()`` and
``os.execvpe``.  It starts the launcher :mod:`kiss.core.sandbox_exec`,
which starts the confined program and, on Linux, supervises its metadata calls.  The policy reaches
the launcher in a file of the policy's temporary folder, mode 0600, that
the launcher deletes; the command line carries the file's SHA-384, so a
file an earlier program of the guest put in its place is refused.

What a policy allows:

- **Files.**  Reading and executing in the trees of ``read``, also
  writing in the trees of ``write``; nothing else.  :func:`policy_for`
  makes ``read`` from the system trees, the directories of the daemon's
  ``PATH``, the interpreter and package trees the daemon runs from and
  the well-known tool trees of the owner's home that hold no
  credentials, each only when it exists and exposes no secret place
  (:func:`_exposed`).  ``/tmp`` is not among them: temporary files go to
  the policy's own folder (``TMPDIR``).  Extended attributes do not
  work (``ENOTSUP``, as on a file system without them): the kernel
  would hand out those of any file.
- **Environment.**  Exactly ``env``, built from nothing; no variable of
  the daemon reaches the programs unless it is listed in
  :func:`policy_for`.
- **Network.**  TCP connections to ``tcp_ports`` only, no listening
  port, no Unix socket that has a name (path-named or abstract); a
  stream/seqpacket ``socketpair`` works. No ports are open by default;
  pass only the guard proxy's port. UDP, raw sockets and direct DNS are refused.
- **Processes.** No new privileges or set-id files; no tracing of and
  no resource limits on processes outside the sandbox. Signals are scoped
  on Linux ABI 6 and later (see :func:`limits` for older kernels); no kernel
  keyring, no System V shared memory, semaphores or message queues.
  Every wrapped command is a sandbox of its own: a later command of
  the same guest cannot signal the processes of an earlier one, so a
  caller that must stop them does it itself.
- **Terminals.**  The one the program is started on, nothing else of
  ``/dev/pts``: every user's terminal belongs to the same OS account.

On Linux the launcher enforces this with Landlock and seccomp (its
docstring has the details).  What the kernel cannot keep away, and a
caller must therefore not rely on:

- A port of ``tcp_ports`` is open on every address, the loopback ones
  and the link-local metadata service of a cloud machine
  (``169.254.169.254:80``, which hands out the machine's cloud
  credentials) included.  Keeping a guest away from those takes a
  proxy: block 80 and 443, allow the proxy's port, name it in
  ``extra_env``.
- The command line and status of every process can be read in
  ``/proc``: nothing secret may be put on a command line.
- Of a file outside the trees, what ``stat`` and ``readlink`` return
  can be read. Its mode, ownership and timestamps cannot be changed:
  the Linux supervisor checks a pinned inode and performs the operation
  itself, never resuming a path call the guest can race. Descriptor forms
  are checked too: even a read-only descriptor otherwise permits chmod.
- A shared-memory object of another program can be opened by a program
  that knows its name.
- Availability: a guest's program can use up the processor, the
  memory, the disk and the process table of the OS account, and can
  lower the priority of its other processes (``nice``, CPU affinity,
  I/O priority).

A write tree may not overlap the running interpreter environment or
application source. Installed code under the machine home receives only
exact read-tree grants, not access to the rest of the machine home.

On macOS the policy is a Seatbelt profile (:func:`_seatbelt_profile`) for
``sandbox-exec``. The Linux metadata supervisor is not used there.
:func:`limits` lists the remaining privacy, availability and compatibility
limits; this is not a container or a separate OS account.

:func:`available` says whether this machine can enforce a policy.  It
runs a self-test once per process: a sandboxed child must fail to read
a file in a folder the policy does not name, fail to connect to a
loopback TCP port and to a Unix socket, fail to send a UDP datagram, to
change an outside file's mode and to make a set-user-ID file, and succeed
in writing and setting metadata in its work folder.  When it is not
``''``, :func:`wrap` raises: a guest's program never runs unconfined.

:func:`may_read` and :func:`may_write` answer the same question for file
tools that run inside the daemon.  They decide on the real path, but
the answer is about the path at the time of the call: a tool must open
the file and check the path of what it opened, or a program of the
guest could put a symbolic link there in between.

The module imports nothing of ``kiss.server``, and a policy never comes
from :mod:`kiss.core.user_context`: the caller names the guest.  Only
the self-test looks at the context, to leave it (:func:`available`).
"""

from __future__ import annotations

import getpass
import hashlib
import importlib.util
import json
import os
import secrets
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from kiss.core import config, user_context


def _launcher_path() -> str:
    """Return the launcher's file as the import system finds it.

    That is ``sandbox_exec.py`` in a checkout and ``sandbox_exec.pyc`` in
    an install that ships only bytecode; Python runs either as a script.
    """
    spec = importlib.util.find_spec("kiss.core.sandbox_exec")
    assert spec is not None and spec.origin is not None
    return os.path.realpath(spec.origin)


_LAUNCHER = _launcher_path()
_SANDBOX_EXEC = "/usr/bin/sandbox-exec"

_SYSTEM_TREES = {
    "linux": (
        "/usr",
        "/bin",
        "/sbin",
        "/lib",
        "/lib32",
        "/lib64",
        "/libx32",
        "/etc",
        "/opt",
        "/proc",
        "/sys",
        "/run/systemd/resolve",
        "/nix",
        "/home/linuxbrew/.linuxbrew",
    ),
    "darwin": (
        "/usr",
        "/bin",
        "/sbin",
        "/opt",
        "/System/Library",
        "/System/Cryptexes",
        "/System/Volumes/Preboot/Cryptexes",
        "/Library/Apple",
        "/Library/Developer",
        "/Library/Frameworks",
        "/Library/Java",
        "/Applications/Xcode.app",
        "/private/etc",
        "/private/var/db/timezone",
        "/private/var/select",
    ),
}
"""The system trees a guest's programs may read, by ``sys.platform``.

``/etc`` holds the resolver configuration, the certificate authorities
(``/etc/ssl``, links into ``/usr/share``), ``passwd`` and ``group``;
``/usr`` the locale, time zone and terminal data; ``/run/systemd/resolve``
is where ``/etc/resolv.conf`` points on a systemd machine (the real path
of that file is added as well).  ``/var``, ``/tmp``, ``/home``, ``/root``,
``/run`` and ``/dev`` as such are not readable: ``/dev`` would let the
programs list the shared memory and open the terminals of other users'
programs.
"""

_TOOL_TREES = (
    ".local/bin",
    ".local/lib",
    ".local/share/uv",
    ".cargo/bin",
    ".rustup",
    ".nvm",
    ".pyenv",
    "go/bin",
    "go/pkg",
    ".cache/uv",
    ".cache/pip",
    ".cache/ms-playwright",
    "Library/Caches/ms-playwright",
)
"""The trees of the owner's home that hold tools and no credentials."""

_SECRET_DIRS = (
    ".ssh",
    ".gnupg",
    ".aws",
    ".config",
    ".docker",
    ".kube",
    ".azure",
    "Library/Keychains",
)
"""The directories of the owner's home no policy may reach (:func:`_exposed`)."""

_DEVICES = (
    "/dev/null",
    "/dev/zero",
    "/dev/full",
    "/dev/random",
    "/dev/urandom",
    "/dev/tty",
)
"""The device files the programs may read, write and control (Linux).

``/dev/tty`` is the program's own controlling terminal.  ``/dev/pts``
and ``/dev/ptmx`` are left out on purpose: the pseudo-terminals of all
users lie in ``/dev/pts`` and belong to the one OS account, so a
program that may open them reads what another user types and writes
to that user's screen.  The launcher adds the terminals a program is
started on; a program cannot make pseudo-terminals of its own.
"""

_SHARED_MEMORY = "/dev/shm"
"""Where POSIX semaphores and shared memory live (Linux).

Every program of the OS account shares it, so the programs may make,
open and remove files in it by name but not list it.
"""

_KERNEL_TREES = ("/proc", "/sys", "/dev")
"""Trees :func:`may_read` refuses whatever the policy says.

Inside the daemon ``/proc/self`` is the daemon itself: its environment,
its memory, its open files.
"""

_MACH_SERVICES = (
    "com.apple.system.opendirectoryd.libinfo",
    "com.apple.system.opendirectoryd.membership",
    "com.apple.system.notification_center",
    "com.apple.system.logger",
    "com.apple.logd",
    "com.apple.bsd.dirhelper",
    "com.apple.SystemConfiguration.DNSConfiguration",
    "com.apple.SystemConfiguration.configd",
    "com.apple.networkd",
    "com.apple.trustd.agent",
    "com.apple.ocspd",
    "com.apple.PowerManagement.control",
)
"""The Mach services command-line tools need (user lookup, logging, DNS, TLS trust)."""

_KEYCHAIN_SERVICES = ("com.apple.SecurityServer", "com.apple.securityd.xpc", "com.apple.secd")

_PROBE = """
import os, socket, sys
canary, port, unix_path, target = sys.argv[1:]
def can(action):
    try:
        action()
    except OSError:
        return False
    return True
def read():
    open(canary).close()
def tcp():
    socket.create_connection(("127.0.0.1", int(port)), 5).close()
def unix():
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(unix_path)
def metadata():
    os.chmod(canary, 0o777)
def datagram():
    # Seatbelt cannot refuse the socket itself, only what is sent through it.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.sendto(b"x", ("127.0.0.1", int(port)))
def write():
    open(target, "w").close()
    os.chmod(target, 0o600)
    os.utime(target, ns=(123, 456))
def setid():
    try:
        os.chmod(target, 0o4755)
    except OSError:
        return False  # Linux refuses the call
    # Seatbelt lets it through and drops the bit.  A mode that cannot be read
    # ends the probe here, which is no pass.
    return bool(os.stat(target).st_mode & 0o4000)
print(f"read={can(read)} tcp={can(tcp)} unix={can(unix)} "
      f"metadata={can(metadata)} udp={can(datagram)} write={can(write)} setid={setid()}")
"""
"""What the self-test runs inside the sandbox (:func:`_self_test`)."""

_PROBE_PASSED = "read=False tcp=False unix=False metadata=False udp=False write=True setid=False"

_available: str | None = None
_available_lock = threading.Lock()


@dataclass(frozen=True)
class Policy:
    """What the programs of one guest may touch.

    Attributes:
        home: ``HOME`` of the programs (``users/<slug>/home``).
        write: The trees they may read, write and execute in: the work
            folder (and the git common directory of a worktree), the
            task's scratch folder, ``home``.
        read: The trees they may read and execute in.
        tcp_ports: The TCP ports they may connect to.
        env: Their complete environment.
    """

    home: Path
    write: tuple[Path, ...]
    read: tuple[Path, ...]
    tcp_ports: tuple[int, ...]
    env: dict[str, str]


def _inside(path: str, tree: str) -> bool:
    """Whether *path* is *tree* or lies beneath it (both absolute, no symlinks)."""
    return path == tree or path.startswith(tree.rstrip(os.sep) + os.sep)


def _secret_places() -> tuple[str, ...]:
    """Return the real paths no policy may reach: the machine home first, then the others."""
    home = Path.home()
    return (
        os.path.realpath(config.machine_home()),
        *(os.path.realpath(home / name) for name in _SECRET_DIRS),
    )


def _exposed(tree: str, places: tuple[str, ...]) -> str:
    """Return the secret place that granting *tree* would expose, or ``''``.

    A tree exposes a place when it is the place, contains it (the home
    of the OS account, ``/home``, ``/``) or lies inside it.  The one
    exception is a guest's ``users/<slug>/home`` inside the machine home
    and what lies beneath it.

    Args:
        tree: A real path.
        places: :func:`_secret_places`.
    """
    machine = places[0]
    for place in places:
        if _inside(place, tree):
            return place
        if _inside(tree, place):
            parts = Path(tree).relative_to(place).parts
            if place != machine or len(parts) < 3 or parts[0] != "users" or parts[2] != "home":
                return place
    return ""


def _granted(path: str, places: tuple[str, ...]) -> str:
    """Return the real path of a tree the caller names.

    Raises:
        ValueError: When the tree would expose a secret place.
    """
    real = os.path.realpath(path)
    place = _exposed(real, places)
    if place:
        raise ValueError(f"{path} cannot be given to a guest: it would expose {place}")
    return real


def _first_line(path: str) -> str:
    """Return the first line of the regular file at *path*; ``''`` for anything else.

    The file may be one a guest wrote: a symbolic link is not followed
    and a FIFO is not waited for.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except OSError:
        return ""
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return ""
        return os.fsdecode(os.read(fd, 4096)).partition("\n")[0]
    finally:
        os.close(fd)


def _git_worktree(work: str) -> tuple[str, str]:
    """Return what git needs outside *work* when it lies in a linked worktree.

    A linked worktree keeps its objects and refs in the repository it
    was added to, and finds them through the ``.git`` file of its top
    folder.  That file is the guest's to write, so its word is not
    taken: the directory it names must be
    ``<repository>/.git/worktrees/<name>`` and must name this worktree
    back, which only someone who can already write the repository's
    ``.git`` can arrange.

    Returns:
        The worktree's ``.git`` file and the repository's ``.git``
        directory, or two empty strings when *work* is in no linked
        worktree.
    """
    folder = work
    while not os.path.lexists(os.path.join(folder, ".git")):
        parent = os.path.dirname(folder)
        if parent == folder:
            return "", ""
        folder = parent
    marker = os.path.join(folder, ".git")
    pointer = _first_line(marker)
    if not pointer.startswith("gitdir: "):
        return "", ""
    git_dir = os.path.realpath(os.path.join(folder, pointer[len("gitdir: ") :]))
    common = os.path.dirname(os.path.dirname(git_dir))
    back = _first_line(os.path.join(git_dir, "gitdir"))
    # ``marker`` is compared as it is and never resolved: a symbolic link
    # the guest puts there after the pointer was read must not pass for
    # the worktree of someone else that it points to.
    if (
        os.path.basename(common) != ".git"
        or os.path.basename(os.path.dirname(git_dir)) != "worktrees"
        or not back
        or os.path.realpath(os.path.join(git_dir, back)) != marker
    ):
        return "", ""
    return marker, common


def _runtime_trees() -> tuple[str, ...]:
    """Name the running interpreter environments and application import tree exactly."""
    package = Path(__file__).resolve().parent.parent
    source = package.parent if package.parent.name == "src" else package
    return tuple(
        dict.fromkeys(
            os.path.realpath(tree)
            for tree in (
                sys.prefix,
                sys.exec_prefix,
                sys.base_prefix,
                sys.base_exec_prefix,
                str(source),
            )
        )
    )


def _writable_tree(path: str, places: tuple[str, ...]) -> str:
    """Validate a write grant, rejecting even partial overlap with daemon code."""
    real = _granted(path, places)
    if any(_inside(real, tree) or _inside(tree, real) for tree in _runtime_trees()):
        raise ValueError(f"{path} cannot be given to a guest: it overlaps runtime code")
    return real


def _readable_trees(platform: str) -> list[str]:
    """Return the candidates for the default readable trees, most general first.

    Args:
        platform: ``sys.platform``.
    """
    home = Path.home()
    return [
        *_SYSTEM_TREES.get(platform, ()),
        "/etc/resolv.conf",
        *_runtime_trees(),
        *(entry for entry in os.get_exec_path() if os.path.isabs(entry)),
        *(str(home / name) for name in _TOOL_TREES),
    ]


def _environment(user: str, home: str, work: str, scratch: str) -> dict[str, str]:
    """Return the environment of a guest's programs, built from nothing."""
    account = getpass.getuser()
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": home,
        "USER": account,
        "LOGNAME": account,
        "SHELL": os.environ.get("SHELL", "/bin/sh"),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "TERM": os.environ.get("TERM", "dumb"),
        "TMPDIR": scratch,
        "TMP": scratch,
        "TEMP": scratch,
        "KISS_HOME": os.path.join(home, ".kiss"),
    }
    for name, value in os.environ.items():
        if name.startswith("LC_") or name == "TZ":
            env[name] = value
    if work:
        env["KISS_WORKDIR"] = work
    if user:
        name = user.partition("@")[0]
        env.update(
            GIT_AUTHOR_NAME=name,
            GIT_AUTHOR_EMAIL=user,
            GIT_COMMITTER_NAME=name,
            GIT_COMMITTER_EMAIL=user,
        )
    return env


def policy_for(
    user: str,
    home: Path,
    work_dir: str,
    scratch_dir: str = "",
    extra_env: Mapping[str, str] | None = None,
    extra_ports: Iterable[int] = (),
    blocked_ports: Iterable[int] = (),
    extra_read: Iterable[Path] = (),
) -> Policy:
    """Return the policy for the programs of one guest in one work folder.

    Every tree is stored as its real path, the path the kernel and
    :func:`may_read` decide on.  ``home`` and the temporary folder are
    created (mode 0700) when missing.

    Args:
        user: The guest's e-mail address; it becomes the git identity.
        home: ``HOME`` of the programs (``users/<slug>/home``).
        work_dir: The work folder, writable; ``''`` for none.  When it
            lies in a linked git worktree, the repository's ``.git``
            directory is writable too (:func:`_git_worktree`).
        scratch_dir: The task's scratch folder, writable, the programs'
            ``TMPDIR``; ``''`` uses ``<home>/tmp``.
        extra_env: Variables added to the environment (the guest's own
            API keys, the caller's variables); they win over the
            defaults.
        extra_ports: TCP ports allowed (normally just the guard proxy's).
            None are allowed by default. These ports are open on every address;
            the caller must not add a direct-service port such as 80 or 443.
        blocked_ports: TCP ports never allowed: every port the daemon
            listens on.
        extra_read: More trees the programs may read.

    Returns:
        The policy.

    Raises:
        ValueError: When ``home``, ``work_dir``, ``scratch_dir`` or a
            tree of ``extra_read`` would expose the machine home or a
            credential directory of the owner (:func:`_exposed`).
        OSError: When ``home`` or the temporary folder cannot be created.
    """
    places = _secret_places()
    home_dir = _writable_tree(str(home), places)
    scratch = _writable_tree(scratch_dir, places) if scratch_dir else os.path.join(home_dir, "tmp")
    for folder in (home_dir, scratch):
        os.makedirs(folder, mode=0o700, exist_ok=True)
    work = _writable_tree(work_dir, places) if work_dir else ""
    git_file, common = _git_worktree(work) if work else ("", "")
    if common:
        common = _writable_tree(common, places)
    # The home comes first: the default temporary folder inside it, which the
    # guest could replace by a symbolic link, is then covered and not a tree.
    write: list[str] = []
    for tree in (home_dir, work, common, scratch):
        if tree and not _exposed(tree, places) and not any(_inside(tree, w) for w in write):
            write.append(tree)
    # The worktree's ``.git`` file, for git run in a subfolder of the worktree.
    # It is named as it is, a real path unless the guest has just put a link
    # there, and a path that is not its own real path gets no rule.
    read = [git_file] if git_file and not any(_inside(git_file, w) for w in write) else []
    runtime = _runtime_trees()
    for candidate in _readable_trees(sys.platform):
        tree = os.path.realpath(candidate)
        covered = any(_inside(tree, other) for other in (*write, *read))
        # An installed environment/source may be inside the machine home;
        # grant that exact code tree, never its parent or other PATH entries.
        code = tree in runtime and _inside(tree, places[0]) and tree != places[0]
        if os.path.exists(tree) and not covered and (code or not _exposed(tree, places)):
            read.append(tree)
    for tree in (_granted(str(extra), places) for extra in extra_read):
        if not any(_inside(tree, other) for other in (*write, *read)):
            read.append(tree)
    allowed = set(extra_ports) - set(blocked_ports)
    env = _environment(user, home_dir, work, scratch)
    env.update(extra_env or {})
    return Policy(
        home=Path(home_dir),
        write=tuple(Path(tree) for tree in write),
        read=tuple(Path(tree) for tree in read),
        tcp_ports=tuple(sorted(port for port in allowed if 0 < port < 65536)),
        env=env,
    )


def _allowed(path: str, trees: Iterable[Path]) -> bool:
    """Whether the real path of *path* lies in one of *trees* and in no kernel tree."""
    if not os.path.isabs(path):
        return False
    real = os.path.realpath(path)
    if any(_inside(real, tree) for tree in _KERNEL_TREES):
        return False
    return any(_inside(real, str(tree)) for tree in trees)


def may_read(policy: Policy, path: str) -> bool:
    """Whether a file tool inside the daemon may read *path* for the policy's guest.

    The answer is the kernel's for a sandboxed program, with one
    difference: ``/proc``, ``/sys`` and ``/dev`` are refused, because the
    process that would read them is the daemon, not a program in the
    sandbox.

    Args:
        policy: The guest's policy.
        path: An absolute path; a relative one is refused.

    Returns:
        True when the real path of *path* lies in a tree of
        ``policy.read`` or ``policy.write``.
    """
    return _allowed(path, (*policy.write, *policy.read))


def may_write(policy: Policy, path: str) -> bool:
    """Whether a file tool inside the daemon may write *path* for the policy's guest.

    Args:
        policy: The guest's policy.
        path: An absolute path (the file need not exist); a relative
            one is refused.

    Returns:
        True when the real path of *path* lies in a tree of
        ``policy.write``.
    """
    return _allowed(path, policy.write)


def _policy_file(policy: Policy) -> tuple[str, str]:
    """Write the launcher's policy file; return its path and its SHA-384.

    The file goes into the policy's temporary folder, which a guest's
    programs can write: it is created by name inside the opened folder,
    without following a symbolic link, and the digest lets the launcher
    refuse a file put in its place.  The random salt keeps the digest,
    which anyone can read on the command line, from confirming a guess
    of the environment.

    Raises:
        ValueError: When a path or variable cannot be written in the
            file's format.
        OSError: When the file cannot be created.
    """
    entries = [
        ("salt", secrets.token_hex(16)),
        *(("read", str(tree)) for tree in policy.read),
        *(("write", str(tree)) for tree in policy.write),
        *(("device", node) for node in _DEVICES),
        ("shared", _SHARED_MEMORY),
        *(("tcp", str(port)) for port in policy.tcp_ports),
        *(("env", f"{name}={value}") for name, value in policy.env.items()),
    ]
    if any("\0" in value for _, value in entries):
        raise ValueError("a path or variable of the policy holds a NUL character")
    if any(not name or "=" in name for name in policy.env):
        raise ValueError("a variable of the policy has no name or an '=' in its name")
    document = b"".join(os.fsencode(text) + b"\0" for entry in entries for text in entry)
    folder = policy.env.get("TMPDIR") or str(policy.home)
    name = f".kiss-sandbox-{secrets.token_hex(8)}"
    directory = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(name, flags, 0o600, dir_fd=directory)
    finally:
        os.close(directory)
    with os.fdopen(fd, "wb") as f:
        f.write(document)
    return os.path.join(folder, name), hashlib.sha384(document).hexdigest()


def _seatbelt_paths(trees: Iterable[object]) -> str:
    """Return the Seatbelt filters that match *trees* and everything beneath them."""
    return " ".join(f"(subpath {json.dumps(str(tree), ensure_ascii=False)})" for tree in trees)


def _seatbelt_profile(policy: Policy) -> str:
    """Return the Seatbelt profile that holds a program to *policy* (macOS).

    Everything is denied unless allowed below. The attributes of any
    file may be read, as on Linux; metadata changes need file-write*
    and therefore are allowed only on write trees and listed devices.
    Networking is TCP to localhost proxy ports only, without DNS. Of the pseudo-terminals a
    program may open those it made itself (the kernel marks them with
    the ``com.apple.sandbox.pty`` extension), not another user's.  The
    launcher starts inside the profile, so its file is readable
    wherever the package lies.
    """
    ports = " ".join(f'(remote tcp "localhost:{port}")' for port in policy.tcp_ports)
    services = " ".join(f'(global-name "{name}")' for name in _MACH_SERVICES)
    keychain = " ".join(f'(global-name "{name}")' for name in _KEYCHAIN_SERVICES)
    return "\n".join(
        [
            "(version 1)",
            "(deny default)",
            "(allow process-exec)",
            "(allow process-fork)",
            "(allow signal (target same-sandbox))",
            "(allow process-info* (target same-sandbox))",
            "(allow sysctl-read)",
            "(allow ipc-posix-sem)",
            "(allow ipc-posix-shm)",
            "(allow pseudo-tty)",
            "(allow file-read-metadata)",
            '(allow file-read* (literal "/"))',
            "(allow file-read* file-write* file-ioctl"
            ' (literal "/dev/null") (literal "/dev/zero") (literal "/dev/random")'
            ' (literal "/dev/urandom") (literal "/dev/tty") (literal "/dev/ptmx")'
            ' (literal "/dev/dtracehelper") (subpath "/dev/fd"))',
            '(allow file-read* file-write* (require-all (regex #"^/dev/ttys[0-9]+$")'
            ' (extension "com.apple.sandbox.pty")))',
            '(allow file-ioctl (regex #"^/dev/ttys[0-9]+$"))',
            f"(allow file-read* (literal {json.dumps(_LAUNCHER, ensure_ascii=False)}))",
            f"(allow file-read* file-map-executable {_seatbelt_paths(policy.read)})",
            f"(allow file-read* file-write* file-map-executable {_seatbelt_paths(policy.write)})",
            f"(allow network-outbound {ports})" if ports else "(deny network*)",
            "(allow system-socket (socket-domain AF_UNIX))",
            f"(allow mach-lookup {services})",
            f"(deny mach-lookup {keychain})",
            "(deny file-write-setugid)",
        ]
    )


def _wrap(argv: list[str], policy: Policy) -> list[str]:
    """Return the command that runs *argv* inside *policy* (no availability check).

    The launcher runs on the interpreter's real path: it needs nothing
    of a virtual environment, which may lie where no policy can read.
    """
    path, digest = _policy_file(policy)
    python = os.path.realpath(sys.executable)
    launcher = [python, "-I", "-S", "-B", _LAUNCHER, path, digest, "--", *argv]
    if sys.platform == "darwin":
        return [_SANDBOX_EXEC, "-p", _seatbelt_profile(policy), *launcher]
    return launcher


def wrap(argv: list[str], policy: Policy) -> list[str]:
    """Return the command that runs *argv* inside *policy*.

    Start the result with ``env={}``, never a guest-controlled environment:
    the launcher must not load a guest's ``LD_PRELOAD`` before confinement.
    The program's environment is read from the private policy file.  The result is good for
    one start: the launcher deletes the policy file it names.  The
    launcher closes every inherited descriptor above standard error,
    gives up the starter's controlling terminal unless the program is
    started on it, and ends with status 125 when it cannot set the
    sandbox up, 127 when the program is not found and 126 when it
    cannot be executed.

    Args:
        argv: The program and its arguments; the program is looked up in
            the ``PATH`` of the policy.
        policy: The guest's policy.

    Returns:
        The argument vector to start instead of *argv*.

    Raises:
        RuntimeError: When this machine cannot enforce a policy; the
            message is :func:`available`'s.
        ValueError: When *argv* is empty or the policy cannot be written.
        OSError: When the policy file cannot be created.
    """
    reason = available()
    if reason:
        raise RuntimeError(reason)
    if not argv:
        raise ValueError("no program to run")
    return _wrap(argv, policy)


def _self_test(root: Path) -> str:
    """Run the probe in a sandbox built in *root*; return ``''`` or what went wrong."""
    denied = root / "denied"
    work = root / "work"
    denied.mkdir()
    work.mkdir()
    canary = denied / "canary"
    canary.write_text("secret")
    with socket.create_server(("127.0.0.1", 0)) as tcp, socket.socket(socket.AF_UNIX) as unix:
        unix.bind(str(denied / "s"))
        unix.listen()
        policy = policy_for("self-test@localhost", root / "home", str(work), str(root / "tmp"))
        port = str(tcp.getsockname()[1])
        python = os.path.realpath(sys.executable)
        probe = [python, "-I", "-S", "-c", _PROBE, str(canary), port, str(denied / "s")]
        done = subprocess.run(
            _wrap([*probe, str(work / "written")], policy),
            env=policy.env,
            cwd=work,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
        )
    if done.returncode == 0 and done.stdout.strip() == _PROBE_PASSED:
        return ""
    output = (done.stdout + done.stderr).strip() or f"exit status {done.returncode}"
    return f"the sandbox self-test failed: {output}"


def _unavailable() -> str:
    """Return why this machine cannot enforce a policy, or ``''`` when it can."""
    if sys.platform == "darwin":
        if not os.path.exists(_SANDBOX_EXEC):
            return f"{_SANDBOX_EXEC} is missing"
    elif sys.platform != "linux":
        return f"there is no sandbox for a guest's programs on {sys.platform}"
    # In /tmp whatever TMPDIR says: no policy names it, and the path of the
    # canary Unix socket stays under the 104 bytes an address can hold.
    root = tempfile.mkdtemp(prefix="kiss-sandbox-test-", dir="/tmp")
    try:
        return _self_test(Path(root))
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        return f"the sandbox self-test could not run: {e}"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def limits() -> list[str]:
    """Return the protections this machine cannot promise, in plain sentences.

    Linux ABI 4 is the minimum: it has file-content and TCP confinement;
    seccomp supplies the missing metadata and socket controls. ABI 4/5
    lack signal scoping, an availability risk the owner must accept.
    This is not a container or a separate operating-system account.
    """
    result = [
        "Programs can use up CPU, memory, disk space and process slots; "
        "no resource quota is imposed.",
        "Programs can see file existence, size, owner, mode, timestamps and "
        "symbolic-link targets at paths they guess.",
        "Programs can read the system and tool trees granted by the policy; "
        "do not store credentials in those trees.",
        "Programs can read and change named POSIX shared-memory objects whose names they know.",
        "Programs cannot listen on TCP ports or create named Unix sockets; "
        "local development servers do not work.",
    ]
    if sys.platform == "linux":
        from kiss.core import sandbox_exec

        result.extend(
            [
                "Programs can see other processes' identifiers, command lines and public "
                "status in /proc; never put secrets in command arguments.",
                "Programs can lower the priority or change the CPU affinity of other "
                "processes of the same OS account.",
                "Programs can take advisory locks on readable files and affect filesystem "
                "caches and access times by reading them.",
                "Programs can plant scripts, git hooks or configuration in a shared writable "
                "workspace; the owner must not execute them as trusted code.",
                "GPU devices and extra inherited descriptors are unavailable; "
                "programs must use their own TMPDIR, not /tmp.",
                "Each command has its own process boundary; on kernels with signal scoping, "
                "later commands of the same guest cannot signal earlier commands.",
                "Each allowed TCP port is reachable on every address, not just loopback; "
                "allow only the guard proxy port.",
                "Programs cannot create pseudo-terminals, use file watchers, extended attributes, "
                "System V IPC, new namespaces, set-id files, inode-flag setters or io_uring; "
                "openat2, clone3 and unreviewed new syscalls report ENOSYS.",
                "Only standard terminal/fd ioctls, file-attribute queries and reflink copies "
                "are allowed; other device or filesystem control requests are refused.",
                "Metadata calls in detached descendants fail after their initial command exits; "
                "keep a parent waiting for background work.",
            ]
        )
        try:
            abi = sandbox_exec._landlock_abi(sandbox_exec.ctypes.CDLL(None, use_errno=True))
        except sandbox_exec.SandboxError as e:
            result.append(f"Guest programs cannot run: {e}.")
        else:
            if abi < sandbox_exec._ABI_SCOPES:
                result.append(
                    "This kernel cannot stop a guest program sending signals to the daemon "
                    "or other users' programs (Landlock ABI 4 or 5)."
                )
            if abi < sandbox_exec._ABI_IOCTL_DEV:
                result.append(
                    "This kernel cannot restrict device control calls with Landlock; "
                    "the seccomp ioctl allow-list still applies, but is not scoped by device."
                )
    elif sys.platform == "darwin":
        result.append(
            "The macOS profile has not been verified on this machine; "
            "its self-test must pass before guests run."
        )
    else:
        result.append(f"Guest programs cannot run on {sys.platform}.")
    return result


def available() -> str:
    """Return ``''`` when this machine can enforce a :class:`Policy`, else why not.

    Linux needs Landlock ABI 4 (kernel 6.7) and an x86_64 or aarch64
    kernel with seccomp notification and readable child process memory;
    macOS needs ``sandbox-exec``; other platforms have no
    sandbox.  On both the answer is that of a self-test (module
    docstring), run once per process, whose failure is the reason.
    The self-test is the machine's, whoever asks first: it runs outside
    the guest context of its caller, where a daemon refuses every program
    that is not started in that guest's own sandbox.

    Returns:
        ``''`` or the reason, a sentence fit to show the guest.
    """
    global _available
    with _available_lock:
        if _available is None:
            with user_context.use(None):
                _available = _unavailable()
        return _available
