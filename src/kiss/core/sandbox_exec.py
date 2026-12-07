# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The launcher that confines a guest's program before it starts.

:func:`kiss.core.sandbox.wrap` runs it as::

    python -I -S -B <this file> <policy file> <digest> -- <program> [argument ...]

It reads the policy file ``wrap`` wrote, deletes it, checks its content
against the SHA-384 *digest* of the command line (the file lies in a
folder the guest's earlier programs can write; the command line comes
from the daemon), closes every inherited descriptor above standard
error, gives up a controlling terminal it was not started on (the
daemon's, when the daemon runs on one and starts the program with
pipes), and starts the program with exactly the policy's environment.
On Linux a nondumpable parent supervises metadata calls while its confined
child becomes the program; on macOS the launcher itself becomes it.

The policy file is a sequence of NUL-terminated strings, alternately a
kind and a value.  ``read`` names a tree to read and execute in,
``write`` one to write in as well, ``device`` a device file (read,
write, ioctl), ``shared`` the folder of POSIX shared memory (files may
be made, opened and removed by name; the folder cannot be listed),
``tcp`` a port, ``env`` a ``NAME=value`` pair, ``salt`` random text.

On Linux the confinement is, in this order:

1. ``prctl(PR_SET_NO_NEW_PRIVS)``: ``sudo`` and set-uid programs do not
   elevate.
2. A Landlock ruleset that handles every file-system right, TCP bind
   and connect and, where the kernel has them (ABI 6), the scopes for
   abstract Unix sockets and signals.  Only the paths and TCP ports of
   the policy get a rule: no rule, no access.  A path that does not
   exist, or is not its own real path, is skipped.  No port may be
   bound.  Of the machine's terminals only those on the launcher's
   standard descriptors get a rule: every user's pseudo-terminal lies
   in ``/dev/pts`` and belongs to the one OS account, so a rule on that
   folder would let the program read what another user types.  The
   price: the program cannot make pseudo-terminals of its own.
3. A seccomp filter (classic BPF) permits only IPv4/IPv6 TCP sockets
   and anonymous UNIX stream/seqpacket pairs. UDP, raw, packet and netlink
   sockets cannot be created. It refuses the calls in ``_ARCHITECTURES``,
   new namespaces, subsequent filters (which could replace our listener),
   set-id modes, terminal injection, TCP_ULP and prlimit64 on another
   process. ioctls default to denial, with only standard terminal/fd controls,
   file-attribute queries and reflink copies (requiring writable fds) allowed.
   New syscall numbers beyond the reviewed native table also fail closed.
   clone3/openat2 answer ENOSYS so libraries fall back to the inspectable
   calls; extended attributes answer ENOTSUP.
   A foreign architecture or x32 call kills the process.
4. Every mode, owner and time syscall, including descriptor forms, sends
   a seccomp notification to the parent. It copies arguments, validates the
   notification, opens an O_PATH descriptor, checks that descriptor's real
   target against the write trees, and operates on the same inode via
   AT_EMPTY_PATH. It never CONTINUEs a syscall: doing so would let a guest
   change a path after authorization. Landlock forbids bringing an outside
   inode into a write tree by rename or hard link. A trusted outside process
   must not place a secret inode there. The supervisor closes when its
   initial child exits; surviving detached descendants then get ENOSYS for
   metadata. Supervisor failure likewise fails closed, never unrestricted.

Why the filter refuses more than Unix sockets.  Proven on Linux 7.0
with Landlock alone: an MPTCP or SMC socket connects to a TCP port
Landlock refuses; a datagram ``socketpair`` can be aimed at a
path-named socket with ``sendto`` or ``connect``; inotify and fanotify
report the file names of a directory Landlock does not let the program
list; System V shared memory, semaphores and message queues are found
by number (``/proc/sysvipc`` lists them) and open to the whole OS
account; the extended attributes of any file can be read and set
(``EPERM`` would make ``ls -l`` report an error for every file;
``ENOTSUP`` is what tools expect where there are no attributes); a
CPU-time limit set with ``prlimit64`` on another process of the
account kills it, signal scope or not (a program is refused even its
own number, because numbers are reused; the C library's ``getrlimit``
and ``setrlimit`` name the caller as 0).  Not proven there: up to
Linux 6.18 ``setsockopt(TCP_ULP, "smc")`` makes an SMC socket of a TCP
one (the price of refusing it: no kernel TLS, which OpenSSL does
without); ``TIOCSTI`` and ``TIOCLINUX`` type into a terminal the
program was handed, and a shell outside the sandbox may be reading it.

On macOS the launcher is itself started by ``sandbox-exec`` under the
profile ``wrap`` generated, so only the descriptors and the environment
are its work there.

Anything that goes wrong before the program starts ends the launcher
with status 125 and one line on standard error: the program never runs
unconfined.  A program that cannot be started ends it with 127 (not
found) or 126, as a shell would.

The file is run by path with ``-I -S -B``: it imports the standard
library only (and of it only what starts fast: no ``json``, no
``typing``), never ``site``, the ``kiss`` package or anything of the
current directory, and writes no byte code.
"""

import ctypes
import errno
import fcntl
import hashlib
import os
import select
import signal
import socket
import stat
import struct
import sys
import termios

EXIT_SANDBOX = 125
EXIT_CANNOT_RUN = 126
EXIT_NOT_FOUND = 127

# The kinds of the policy file.
_KINDS = ("salt", "read", "write", "device", "shared", "tcp", "env")

# Landlock (include/uapi/linux/landlock.h).  The system call numbers are
# the same on every architecture.
_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_CREATE_RULESET_VERSION = 1
_RULE_PATH_BENEATH = 1
_RULE_NET_PORT = 2
_MIN_ABI = 4  # TCP bind and connect (Linux 6.7)
_ABI_IOCTL_DEV = 5
_ABI_SCOPES = 6

_FS_EXECUTE = 1 << 0
_FS_WRITE_FILE = 1 << 1
_FS_READ_FILE = 1 << 2
_FS_READ_DIR = 1 << 3
_FS_REMOVE_DIR = 1 << 4
_FS_REMOVE_FILE = 1 << 5
_FS_MAKE_DIR = 1 << 7
_FS_MAKE_REG = 1 << 8
_FS_MAKE_SOCK = 1 << 9
_FS_MAKE_FIFO = 1 << 10
_FS_MAKE_SYM = 1 << 12
_FS_REFER = 1 << 13
_FS_TRUNCATE = 1 << 14
_FS_IOCTL_DEV = 1 << 15
_FS_ALL_ABI_4 = (1 << 15) - 1  # every right up to TRUNCATE
_NET_BIND_TCP = 1 << 0
_NET_CONNECT_TCP = 1 << 1
_SCOPE_ABSTRACT_UNIX_SOCKET = 1 << 0
_SCOPE_SIGNAL = 1 << 1

_READ = _FS_EXECUTE | _FS_READ_FILE | _FS_READ_DIR
_WRITE = (
    _READ
    | _FS_WRITE_FILE
    | _FS_REMOVE_DIR
    | _FS_REMOVE_FILE
    | _FS_MAKE_DIR
    | _FS_MAKE_REG
    | _FS_MAKE_SOCK
    | _FS_MAKE_FIFO
    | _FS_MAKE_SYM
    | _FS_REFER
    | _FS_TRUNCATE
)
_DEVICE = _FS_READ_FILE | _FS_WRITE_FILE | _FS_READ_DIR | _FS_TRUNCATE | _FS_IOCTL_DEV
_SHARED = _FS_READ_FILE | _FS_WRITE_FILE | _FS_MAKE_REG | _FS_REMOVE_FILE | _FS_TRUNCATE
# The rights a rule on a file (not a directory) may carry.
_FILE_RIGHTS = _FS_EXECUTE | _FS_READ_FILE | _FS_WRITE_FILE | _FS_TRUNCATE | _FS_IOCTL_DEV
# The path kinds of the policy file and the rights each grants.
_PATH_RIGHTS = (("read", _READ), ("write", _WRITE), ("device", _DEVICE), ("shared", _SHARED))

# prctl (include/uapi/linux/prctl.h) and seccomp (include/uapi/linux/seccomp.h).
_PR_SET_SECCOMP = 22
_PR_SET_NO_NEW_PRIVS = 38
_RET_KILL_PROCESS = 0x80000000
_RET_ALLOW = 0x7FFF0000
_RET_EPERM = 0x00050000 | 1  # SECCOMP_RET_ERRNO with EPERM
_RET_ENOTSUP = 0x00050000 | 95  # SECCOMP_RET_ERRNO with ENOTSUP
_RET_ENOSYS = 0x00050000 | 38
_RET_NOTIFY = 0x7FC00000
_NOTIF_RECV = 0xC0502100
_NOTIF_SEND = 0xC0182101
_NOTIF_ID_VALID = 0x40082102
_AT_EMPTY_PATH = 0x1000
_AT_SYMLINK_NOFOLLOW = 0x100
_AT_FDCWD = -100

# Native 64-bit ABIs only; x32 and foreign architectures are killed below.
_METADATA = {
    "x86_64": {
        "chmod": 90,
        "fchmod": 91,
        "chown": 92,
        "fchown": 93,
        "lchown": 94,
        "utime": 132,
        "utimes": 235,
        "fchownat": 260,
        "futimesat": 261,
        "fchmodat": 268,
        "utimensat": 280,
        "fchmodat2": 452,
    },
    "aarch64": {
        "fchmod": 52,
        "fchmodat": 53,
        "fchownat": 54,
        "fchown": 55,
        "utimensat": 88,
        "fchmodat2": 452,
    },
}

# Classic BPF (include/uapi/linux/bpf_common.h) and the offsets of
# struct seccomp_data on a little-endian machine.
_LOAD = 0x20  # BPF_LD | BPF_W | BPF_ABS
_AND = 0x54  # BPF_ALU | BPF_AND | BPF_K
_JUMP_EQUAL = 0x15  # BPF_JMP | BPF_JEQ | BPF_K
_JUMP_AT_LEAST = 0x35  # BPF_JMP | BPF_JGE | BPF_K
_RETURN = 0x06  # BPF_RET | BPF_K
_NUMBER = 0
_ARCHITECTURE = 4
_ARGUMENT_0 = 16
_ARGUMENT_1 = 24
_ARGUMENT_2 = 32
_X32_BIT = 0x40000000  # x86_64: the x32 calls carry the same architecture value

_AF_UNIX = 1
_AF_INET = 2
_AF_INET6 = 10
_SOCK_TYPE_MASK = 0xF  # without SOCK_NONBLOCK and SOCK_CLOEXEC
_SOCK_STREAM = 1
_SOCK_SEQPACKET = 5
_IPPROTO_TCP = 6
_TCP_ULP = 31  # setsockopt(IPPROTO_TCP): put another protocol on top of the socket
# Deny unknown ioctls: regular-file/directory setters bypass Landlock's
# IOCTL_DEV right. Even FS_IOC_ENABLE_VERITY works on a read-only descriptor.
_SAFE_IOCTLS = (
    0x5401,
    0x5402,
    0x5403,
    0x5404,  # TCGETS, TCSETS/W/F
    0x5405,
    0x5406,
    0x5407,
    0x5408,  # TCGETA, TCSETA/W/F
    0x5409,
    0x540A,
    0x540B,  # TCSBRK, TCXONC, TCFLSH
    0x540C,
    0x540D,
    0x540E,  # TIOCEXCL, TIOCNXCL, TIOCSCTTY
    0x540F,
    0x5410,
    0x5411,  # TIOCGPGRP, TIOCSPGRP, TIOCOUTQ
    0x5413,
    0x5414,
    0x541B,  # window size get/set, FIONREAD
    0x5421,
    0x5422,
    0x5429,  # FIONBIO, TIOCNOTTY, TIOCGSID
    0x5450,
    0x5451,  # FIONCLEX, FIOCLEX
    0x80086601,
    0x80046601,  # FS_IOC[32]_GETFLAGS
    0x80087601,
    0x80047601,
    0x801C581F,  # GETVERSION, FSGETXATTR
    0x40049409,
    0x4020940D,  # FICLONE/RANGE require a writable destination fd
)

# ``uname`` machine -> (AUDIT_ARCH value, the system calls whose arguments
# the filter looks at, the system calls that answer EPERM whatever their
# arguments, the extended-attribute calls, which answer ENOTSUP).
_ARCHITECTURES: dict[str, tuple[int, dict[str, int], dict[str, int], dict[str, int]]] = {
    "x86_64": (
        0xC000003E,
        {
            "ioctl": 16,
            "socket": 41,
            "socketpair": 53,
            "setsockopt": 54,
            "prlimit64": 302,
            "prctl": 157,
            "clone": 56,
            "seccomp": 317,
            "open": 2,
            "openat": 257,
            "creat": 85,
            "mkdir": 83,
            "mkdirat": 258,
            "mknod": 133,
            "mknodat": 259,
        },
        {
            "shmget": 29,
            "shmat": 30,
            "shmctl": 31,
            "listen": 50,  # an unbound socket would get a port from the kernel
            "semget": 64,
            "semop": 65,
            "semctl": 66,
            "msgget": 68,
            "msgsnd": 69,
            "msgrcv": 70,
            "msgctl": 71,
            "ptrace": 101,
            "mount": 165,
            "semtimedop": 220,
            "add_key": 248,
            "request_key": 249,
            "keyctl": 250,
            "inotify_init": 253,
            "unshare": 272,
            "inotify_init1": 294,
            "perf_event_open": 298,
            "fanotify_init": 300,
            "setns": 308,
            "process_vm_readv": 310,
            "process_vm_writev": 311,
            "bpf": 321,
            "userfaultfd": 323,
            "io_uring_setup": 425,
            "file_setattr": 469,
        },
        {
            "setxattr": 188,
            "lsetxattr": 189,
            "fsetxattr": 190,
            "getxattr": 191,
            "lgetxattr": 192,
            "fgetxattr": 193,
            "listxattr": 194,
            "llistxattr": 195,
            "flistxattr": 196,
            "removexattr": 197,
            "lremovexattr": 198,
            "fremovexattr": 199,
            "setxattrat": 463,
            "getxattrat": 464,
            "listxattrat": 465,
            "removexattrat": 466,
        },
    ),
    "aarch64": (
        0xC00000B7,
        {
            "ioctl": 29,
            "socket": 198,
            "socketpair": 199,
            "setsockopt": 208,
            "prlimit64": 261,
            "prctl": 167,
            "clone": 220,
            "seccomp": 277,
            "openat": 56,
            "mkdirat": 34,
            "mknodat": 33,
        },
        {
            "inotify_init1": 26,
            "mount": 40,
            "unshare": 97,
            "ptrace": 117,
            "msgget": 186,
            "msgctl": 187,
            "msgrcv": 188,
            "msgsnd": 189,
            "semget": 190,
            "semctl": 191,
            "semtimedop": 192,
            "semop": 193,
            "shmget": 194,
            "shmctl": 195,
            "shmat": 196,
            "listen": 201,  # an unbound socket would get a port from the kernel
            "add_key": 217,
            "request_key": 218,
            "keyctl": 219,
            "perf_event_open": 241,
            "fanotify_init": 262,
            "setns": 268,
            "process_vm_readv": 270,
            "process_vm_writev": 271,
            "bpf": 280,
            "userfaultfd": 282,
            "io_uring_setup": 425,
            "file_setattr": 469,
        },
        {
            "setxattr": 5,
            "lsetxattr": 6,
            "fsetxattr": 7,
            "getxattr": 8,
            "lgetxattr": 9,
            "fgetxattr": 10,
            "listxattr": 11,
            "llistxattr": 12,
            "flistxattr": 13,
            "removexattr": 14,
            "lremovexattr": 15,
            "fremovexattr": 16,
            "setxattrat": 463,
            "getxattrat": 464,
            "listxattrat": 465,
            "removexattrat": 466,
        },
    ),
}


class SandboxError(Exception):
    """The sandbox cannot be set up: the program must not start."""


def _read_policy(path: str, digest: str) -> dict[str, list[str]]:
    """Read and delete the policy file at *path*; return its values by kind.

    Raises:
        SandboxError: The file cannot be read, or is not the one whose
            SHA-384 the command line carries.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as e:
        raise SandboxError(f"cannot read the policy: {e.strerror}") from None
    with os.fdopen(fd, "rb") as f:
        document = f.read()
    try:
        os.unlink(path)
    except OSError:
        pass
    if hashlib.sha384(document).hexdigest() != digest:
        raise SandboxError("the policy file is not the one the command line names")
    fields = os.fsdecode(document).split("\0")
    policy: dict[str, list[str]] = {kind: [] for kind in _KINDS}
    for kind, value in zip(fields[0::2], fields[1::2]):
        policy[kind].append(value)
    return policy


def _close_inherited() -> None:
    """Close every descriptor above standard error."""
    for name in os.listdir("/dev/fd"):
        if int(name) > 2:
            try:
                os.close(int(name))
            except OSError:
                pass  # the descriptor of the listing itself


def _restore_signals() -> None:
    """Undo what Python's start-up ignores: an ignored signal survives ``execve``."""
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    signal.signal(signal.SIGXFSZ, signal.SIG_DFL)


def _is_controlling(fd: int) -> bool:
    """Whether descriptor *fd* is the controlling terminal of this process."""
    try:
        os.tcgetpgrp(fd)
    except OSError:
        return False
    return True


def _leave_foreign_terminal() -> None:
    """Give up a controlling terminal the program was not started on.

    A program that a daemon on a terminal starts with pipes inherits
    that terminal as its controlling one and could open it as
    ``/dev/tty``.  The terminal stays when a standard descriptor is it
    (the terminal tab) or when this process leads its session (then its
    starter gave it the terminal).
    """
    try:
        terminal = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY | os.O_CLOEXEC)
    except OSError:
        return  # no controlling terminal
    try:
        if os.getsid(0) != os.getpid() and not any(map(_is_controlling, (0, 1, 2))):
            fcntl.ioctl(terminal, termios.TIOCNOTTY)
    finally:
        os.close(terminal)


def _terminals() -> set[str]:
    """Return the names of the terminals on the standard descriptors."""
    names = set()
    for fd in (0, 1, 2):
        try:
            names.add(os.ttyname(fd))
        except OSError:
            pass  # not a terminal, or one that has no name in /dev
    return names


def _check(what: str, result: int) -> int:
    """Return *result* of a libc call; raise :class:`SandboxError` for a failed one."""
    if result < 0:
        raise SandboxError(f"{what}: {os.strerror(ctypes.get_errno())}")
    return result


def _landlock_abi(libc: ctypes.CDLL) -> int:
    """Return the Landlock ABI of the running kernel.

    Raises:
        SandboxError: The kernel has no Landlock, or one older than ABI 4.
    """
    abi: int = libc.syscall(
        ctypes.c_long(_SYS_LANDLOCK_CREATE_RULESET),
        None,
        ctypes.c_size_t(0),
        ctypes.c_uint(_CREATE_RULESET_VERSION),
    )
    if abi < 0:
        raise SandboxError(f"this kernel has no Landlock ({os.strerror(ctypes.get_errno())})")
    if abi < _MIN_ABI:
        raise SandboxError(f"this kernel has Landlock ABI {abi}; {_MIN_ABI} (Linux 6.7) is needed")
    return abi


def _allow_path(libc: ctypes.CDLL, ruleset: int, path: str, rights: int) -> None:
    """Add the rule that grants *rights* on *path* and beneath.

    A path that does not exist is skipped, and so is one that is not its
    own real path any more: the policy names real paths, and a symbolic
    link put on the way since then must not move the rule elsewhere.
    """
    if sys.platform != "linux":  # Landlock: Linux only, as the type checkers learn here
        raise OSError(errno.ENOSYS, "Landlock is Linux only")
    try:
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
    except OSError:
        return
    try:
        if os.readlink(f"/proc/self/fd/{fd}") != path:
            return
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            rights &= _FILE_RIGHTS
        _check(
            f"Landlock rule for {path}",
            libc.syscall(
                ctypes.c_long(_SYS_LANDLOCK_ADD_RULE),
                ctypes.c_int(ruleset),
                ctypes.c_int(_RULE_PATH_BENEATH),
                struct.pack("=Qi", rights, fd),  # struct landlock_path_beneath_attr
                ctypes.c_uint(0),
            ),
        )
    finally:
        os.close(fd)


def _landlock(libc: ctypes.CDLL, policy: dict[str, list[str]]) -> None:
    """Restrict this process to the paths and TCP ports of *policy* and its own terminals."""
    abi = _landlock_abi(libc)
    handled_fs = _FS_ALL_ABI_4 | (_FS_IOCTL_DEV if abi >= _ABI_IOCTL_DEV else 0)
    scoped = _SCOPE_ABSTRACT_UNIX_SOCKET | _SCOPE_SIGNAL if abi >= _ABI_SCOPES else 0
    # struct landlock_ruleset_attr up to its ``scoped`` field (ABI 6); an
    # older kernel takes the longer structure when the field is zero.
    attr = struct.pack("=QQQ", handled_fs, _NET_BIND_TCP | _NET_CONNECT_TCP, scoped)
    ruleset = _check(
        "Landlock ruleset",
        libc.syscall(
            ctypes.c_long(_SYS_LANDLOCK_CREATE_RULESET),
            attr,
            ctypes.c_size_t(len(attr)),
            ctypes.c_uint(0),
        ),
    )
    for kind, rights in _PATH_RIGHTS:
        for path in policy[kind]:
            _allow_path(libc, ruleset, path, rights & handled_fs)
    for path in _terminals():
        _allow_path(libc, ruleset, path, _DEVICE & handled_fs)
    for port in policy["tcp"]:
        _check(
            f"Landlock rule for TCP port {port}",
            libc.syscall(
                ctypes.c_long(_SYS_LANDLOCK_ADD_RULE),
                ctypes.c_int(ruleset),
                ctypes.c_int(_RULE_NET_PORT),
                struct.pack("=QQ", _NET_CONNECT_TCP, int(port)),  # struct landlock_net_port_attr
                ctypes.c_uint(0),
            ),
        )
    _check(
        "Landlock restriction",
        libc.syscall(
            ctypes.c_long(_SYS_LANDLOCK_RESTRICT_SELF), ctypes.c_int(ruleset), ctypes.c_uint(0)
        ),
    )
    os.close(ruleset)


def _assemble(lines: list[tuple[str, int, str, str, int]]) -> bytes:
    """Assemble classic BPF from ``(label, code, if true, if false, k)`` lines.

    A jump names the label of its target (``""``: the next line); every
    target lies further down, as the kernel requires.
    """
    index = {line[0]: i for i, line in enumerate(lines) if line[0]}
    program = b""
    for i, (_, code, if_true, if_false, k) in enumerate(lines):
        jump_true = index[if_true] - i - 1 if if_true else 0
        jump_false = index[if_false] - i - 1 if if_false else 0
        program += struct.pack("HBBI", code, jump_true, jump_false, k)
    return program


def _seccomp_program(
    architecture: int,
    inspected: dict[str, int],
    refused: dict[str, int],
    unsupported: dict[str, int],
) -> bytes:
    """Return the seccomp filter of the sandbox for one architecture.

    Args:
        architecture: The ``AUDIT_ARCH_*`` value system calls must carry.
        inspected: The numbers of ``ioctl``, ``socket``, ``socketpair``,
            ``setsockopt`` and ``prlimit64``, whose arguments decide.
        refused: The numbers, by name, of the calls that answer ``EPERM``.
        unsupported: Those of the calls that answer ``ENOTSUP``.

    Returns:
        The program as an array of ``struct sock_filter``.
    """
    if sys.platform != "linux":  # seccomp: Linux only, as the type checkers learn here
        raise OSError(errno.ENOSYS, "seccomp is Linux only")
    lines = [
        ("", _LOAD, "", "", _ARCHITECTURE),
        ("", _JUMP_EQUAL, "", "kill", architecture),
        ("", _LOAD, "", "", _NUMBER),
        ("", _JUMP_AT_LEAST, "kill", "", _X32_BIT),
        # New syscall APIs must be reviewed before they can bypass mediation.
        ("", _JUMP_AT_LEAST, "nosys", "", 472),
        *[("", _JUMP_EQUAL, "refuse", "", number) for number in refused.values()],
        *[("", _JUMP_EQUAL, "unsupported", "", number) for number in unsupported.values()],
        *[
            ("", _JUMP_EQUAL, "notify", "", number)
            for number in _METADATA[os.uname().machine].values()
        ],
        ("", _JUMP_EQUAL, "refuse", "", inspected["seccomp"]),
        ("", _JUMP_EQUAL, "prctl", "", inspected["prctl"]),
        ("", _JUMP_EQUAL, "clone", "", inspected["clone"]),
        ("", _JUMP_EQUAL, "nosys", "", 435),  # clone3: libc falls back to clone
        ("", _JUMP_EQUAL, "nosys", "", 437),  # openat2: opaque mode pointer
        *[
            ("", _JUMP_EQUAL, name, "", inspected[name])
            for name in ("open", "openat")
            if name in inspected
        ],
        *[
            ("", _JUMP_EQUAL, "mode1", "", inspected[name])
            for name in ("creat", "mkdir", "mknod")
            if name in inspected
        ],
        *[("", _JUMP_EQUAL, "mode2", "", inspected[name]) for name in ("mkdirat", "mknodat")],
        ("", _JUMP_EQUAL, "socket", "", inspected["socket"]),
        ("", _JUMP_EQUAL, "socketpair", "", inspected["socketpair"]),
        ("", _JUMP_EQUAL, "setsockopt", "", inspected["setsockopt"]),
        ("", _JUMP_EQUAL, "prlimit", "", inspected["prlimit64"]),
        ("", _JUMP_EQUAL, "", "allow", inspected["ioctl"]),
        # ioctl(): the request is an int, so its low half is all the kernel reads.
        ("", _LOAD, "", "", _ARGUMENT_1),
        *[("", _JUMP_EQUAL, "allow", "", request) for request in _SAFE_IOCTLS],
        ("", _RETURN, "", "", _RET_EPERM),
        # prlimit64(): the calling process only (pid 0); a CPU limit set on
        # another process of the OS account kills it as a signal would.
        ("prlimit", _LOAD, "", "", _ARGUMENT_0),
        ("", _JUMP_EQUAL, "allow", "refuse", 0),
        # setsockopt(): no other protocol on top of a TCP socket.
        ("setsockopt", _LOAD, "", "", _ARGUMENT_1),
        ("", _JUMP_EQUAL, "", "allow", _IPPROTO_TCP),
        ("", _LOAD, "", "", _ARGUMENT_2),
        ("", _JUMP_EQUAL, "refuse", "allow", _TCP_ULP),
        # NNP applies only inside the sandbox. Never plant a set-id file an
        # outside OS account could execute to acquire the daemon's identity.
        ("open", _LOAD, "", "", _ARGUMENT_1),
        ("", _AND, "", "", os.O_CREAT | (os.O_TMPFILE & ~os.O_DIRECTORY)),
        ("", _JUMP_EQUAL, "allow", "mode2", 0),
        ("openat", _LOAD, "", "", _ARGUMENT_2),
        ("", _AND, "", "", os.O_CREAT | (os.O_TMPFILE & ~os.O_DIRECTORY)),
        ("", _JUMP_EQUAL, "allow", "mode3", 0),
        ("mode1", _LOAD, "", "", _ARGUMENT_1),
        ("", _AND, "", "", 0o6000),
        ("", _JUMP_EQUAL, "allow", "refuse", 0),
        ("mode2", _LOAD, "", "", _ARGUMENT_2),
        ("", _AND, "", "", 0o6000),
        ("", _JUMP_EQUAL, "allow", "refuse", 0),
        ("mode3", _LOAD, "", "", _ARGUMENT_2 + 8),
        ("", _AND, "", "", 0o6000),
        ("", _JUMP_EQUAL, "allow", "refuse", 0),
        # A later notification filter can override this listener and CONTINUE.
        ("prctl", _LOAD, "", "", _ARGUMENT_0),
        ("", _JUMP_EQUAL, "refuse", "allow", _PR_SET_SECCOMP),
        # No new namespaces, nor a sibling outside the supervisor's ancestry.
        ("clone", _LOAD, "", "", _ARGUMENT_0),
        ("", _AND, "", "", 0x7E028080),
        ("", _JUMP_EQUAL, "allow", "refuse", 0),
        # Only anonymous Unix stream/seqpacket pairs; no addressable datagrams.
        ("socketpair", _LOAD, "", "", _ARGUMENT_0),
        ("", _JUMP_EQUAL, "", "refuse", _AF_UNIX),
        ("", _LOAD, "", "", _ARGUMENT_1),
        ("", _AND, "", "", _SOCK_TYPE_MASK),
        ("", _JUMP_EQUAL, "allow", "", _SOCK_STREAM),
        ("", _JUMP_EQUAL, "allow", "refuse", _SOCK_SEQPACKET),
        # socket(): TCP only. DNS resolution belongs to the guard proxy.
        ("socket", _LOAD, "", "", _ARGUMENT_0),
        ("", _JUMP_EQUAL, "internet", "", _AF_INET),
        ("", _JUMP_EQUAL, "", "refuse", _AF_INET6),
        ("internet", _LOAD, "", "", _ARGUMENT_1),
        ("", _AND, "", "", _SOCK_TYPE_MASK),
        ("", _JUMP_EQUAL, "protocol", "refuse", _SOCK_STREAM),
        ("protocol", _LOAD, "", "", _ARGUMENT_2),
        ("", _JUMP_EQUAL, "allow", "", 0),
        ("", _JUMP_EQUAL, "allow", "refuse", _IPPROTO_TCP),
        ("allow", _RETURN, "", "", _RET_ALLOW),
        ("refuse", _RETURN, "", "", _RET_EPERM),
        ("unsupported", _RETURN, "", "", _RET_ENOTSUP),
        ("nosys", _RETURN, "", "", _RET_ENOSYS),
        ("notify", _RETURN, "", "", _RET_NOTIFY),
        ("kill", _RETURN, "", "", _RET_KILL_PROCESS),
    ]
    return _assemble(lines)


def _seccomp(libc: ctypes.CDLL) -> int:
    """Install the native seccomp filter and return its metadata notification listener.

    Raises:
        SandboxError: The architecture has no filter, or the kernel refused it.
    """
    machine = os.uname().machine
    if machine not in _ARCHITECTURES or sys.byteorder != "little":
        raise SandboxError(f"no system call filter for the {machine} architecture")
    program = _seccomp_program(*_ARCHITECTURES[machine])
    buffer = ctypes.create_string_buffer(program, len(program))
    # struct sock_fprog: the number of instructions and where they are.
    filter_ = struct.pack("HP", len(program) // 8, ctypes.addressof(buffer))
    return _check(
        "seccomp notification filter",
        libc.syscall(
            ctypes.c_long(_ARCHITECTURES[machine][1]["seccomp"]),
            ctypes.c_uint(1),  # SECCOMP_SET_MODE_FILTER
            ctypes.c_uint(8),  # SECCOMP_FILTER_FLAG_NEW_LISTENER
            filter_,
        ),
    )


def _confine(policy: dict[str, list[str]]) -> int:
    """Apply the Linux confinement: no new privileges, Landlock, seccomp."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    _check(
        "no new privileges",
        libc.prctl(
            ctypes.c_int(_PR_SET_NO_NEW_PRIVS),
            ctypes.c_ulong(1),
            ctypes.c_ulong(0),
            ctypes.c_ulong(0),
            ctypes.c_ulong(0),
        ),
    )
    _landlock(libc, policy)
    return _seccomp(libc)


def _memory(fd: int, address: int, length: int, string: bool = False) -> bytes:
    """Copy a caller buffer once; never use its memory again after the decision."""
    if not 0 < address < 1 << 63:
        raise OSError(errno.EFAULT, "invalid address")
    try:
        data = os.pread(fd, length, address)
    except OSError as e:
        raise OSError(errno.EFAULT, "unreadable argument") from e
    if string:
        end = data.find(b"\0")
        if end < 0:
            error = errno.ENAMETOOLONG if len(data) == length else errno.EFAULT
            raise OSError(error, "unterminated path")
        return data[:end]
    if len(data) != length:
        raise OSError(errno.EFAULT, "short memory read")
    return data


def _caller_fd(pid: int, fd: int, directory: bool = False) -> int:
    """Pin a caller descriptor (or cwd), preserving EBADF for closed descriptors."""
    if sys.platform != "linux":  # /proc and O_PATH: Linux only
        raise OSError(errno.ENOSYS, "O_PATH is Linux only")
    path = f"/proc/{pid}/cwd" if fd == _AT_FDCWD else f"/proc/{pid}/fd/{fd}"
    try:
        return os.open(path, os.O_PATH | os.O_CLOEXEC | (os.O_DIRECTORY if directory else 0))
    except FileNotFoundError as e:
        raise OSError(errno.EBADF if fd != _AT_FDCWD else errno.ENOENT, "missing descriptor") from e


def _metadata_target(pid: int, memory: int, name: str, args: tuple[int, ...]) -> int:
    """Open the requested inode, resolving relative paths against the caller, not us."""
    if sys.platform != "linux":  # seccomp's user notifications: Linux only
        raise OSError(errno.ENOSYS, "seccomp is Linux only")
    at = name in ("fchmodat", "fchmodat2", "fchownat", "futimesat", "utimensat")
    descriptor = name in ("fchmod", "fchown")
    flags = args[4] if name == "fchownat" else args[3] if name in ("fchmodat2", "utimensat") else 0
    if flags & ~(_AT_EMPTY_PATH | _AT_SYMLINK_NOFOLLOW):
        raise OSError(errno.EINVAL, "unknown metadata flags")
    address = args[1] if at else args[0]
    path = (
        b""
        if descriptor or (not address and name in ("utimensat", "futimesat"))
        else (_memory(memory, address, 4096, string=True))
    )
    fd = ctypes.c_int(args[0]).value if at or descriptor else _AT_FDCWD
    if not path:
        if not descriptor and address and not flags & _AT_EMPTY_PATH:
            raise OSError(errno.ENOENT, "empty path")
        return _caller_fd(pid, fd)
    # proc's self/thread-self magic links would otherwise refer to the broker.
    for prefix in (b"/proc/self", b"/proc/thread-self"):
        if path == prefix or path.startswith(prefix + b"/"):
            path = os.fsencode(f"/proc/{pid}") + path[len(prefix) :]
            break
    nofollow = name == "lchown" or flags & _AT_SYMLINK_NOFOLLOW
    open_flags = os.O_PATH | os.O_CLOEXEC | (os.O_NOFOLLOW if nofollow else 0)
    if path.startswith(b"/"):
        return os.open(path, open_flags)
    directory = _caller_fd(pid, fd, directory=True)
    try:
        return os.open(path, open_flags, dir_fd=directory)
    finally:
        os.close(directory)


def _metadata_times(memory: int, name: str, args: tuple[int, ...]) -> bytes | None:
    """Copy timespec/timeval/utimbuf to native timespecs, preserving NOW and OMIT."""
    address = args[2] if name in ("utimensat", "futimesat") else args[1]
    if not address:
        return None
    if name == "utime":
        access, modified = struct.unpack("=qq", _memory(memory, address, 16))
        return struct.pack("=qqqq", access, 0, modified, 0)
    values = _memory(memory, address, 32)
    if name == "utimensat":
        return values
    access, ausec, modified, musec = struct.unpack("=qqqq", values)
    if not (0 <= ausec < 1000000 and 0 <= musec < 1000000):
        raise OSError(errno.EINVAL, "invalid microseconds")
    return struct.pack("=qqqq", access, ausec * 1000, modified, musec * 1000)


def _metadata_call(libc: ctypes.CDLL, listener: int, request: bytes, write: list[str]) -> int:
    """Emulate metadata on one pinned inode; return zero or a negative errno.

    Never CONTINUE: both paths and times live in mutable guest memory. The
    fd is opened before its real target is checked, and the operation uses
    that same fd with AT_EMPTY_PATH, so a symlink swap cannot redirect it.
    Landlock prevents the guest from linking/renaming an outside inode into
    a write tree. A trusted process must not put secrets in a write tree.
    """
    identity, pid, _, number = struct.unpack_from("=QIIi", request)
    args = struct.unpack_from("=6Q", request, 32)
    calls = _METADATA[os.uname().machine]
    name = next(key for key, value in calls.items() if value == number)
    token = struct.pack("=Q", identity)
    memory = os.open(f"/proc/{pid}/mem", os.O_RDONLY | os.O_CLOEXEC)
    try:
        # Opening before ID_VALID prevents a reused pid from supplying memory.
        fcntl.ioctl(listener, _NOTIF_ID_VALID, token)
        times = _metadata_times(memory, name, args) if "time" in name else None
        target = _metadata_target(pid, memory, name, args)
        try:
            fcntl.ioctl(listener, _NOTIF_ID_VALID, token)
            real = os.readlink(f"/proc/self/fd/{target}")
            if not any(real == tree or real.startswith(tree.rstrip("/") + "/") for tree in write):
                return -errno.EPERM
            flags = _AT_EMPTY_PATH | _AT_SYMLINK_NOFOLLOW
            if "chmod" in name:
                mode = args[2] if name.startswith("fchmodat") else args[1]
                if mode & 0o6000:
                    return -errno.EPERM
                result = libc.syscall(
                    ctypes.c_long(calls["fchmodat2"]), target, b"", ctypes.c_uint(mode), flags
                )
            elif "chown" in name:
                offset = 2 if name == "fchownat" else 1
                result = libc.fchownat(
                    target, b"", ctypes.c_uint(args[offset]), ctypes.c_uint(args[offset + 1]), flags
                )
            else:
                result = libc.utimensat(target, b"", times, flags)
            return -ctypes.get_errno() if result < 0 else 0
        finally:
            os.close(target)
    finally:
        os.close(memory)


_child_pid = 0


def _forward_signal(signum: int, _frame: object) -> None:
    """Forward direct termination requests; process-group signals already reach both."""
    if signum != signal.SIGCHLD:
        try:
            os.kill(_child_pid, signum)
        except ProcessLookupError:
            pass


def _supervise(policy: dict[str, list[str]]) -> int | None:
    """Return None in the confined child, or its exit status in the supervising parent.

    The parent is an ancestor (Yama permits reading child memory), and is
    nondumpable (the child cannot read its memory or descriptors). Only the
    child runs guest code. If the listener closes, metadata fails ENOSYS;
    neither setup failure nor supervisor death can remove the filter.
    """
    global _child_pid
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    _check("protect supervisor", libc.prctl(4, 0, 0, 0, 0))  # PR_SET_DUMPABLE
    parent, child = socket.socketpair()
    _child_pid = os.fork()
    if _child_pid == 0:
        parent.close()
        _check("child memory access", libc.prctl(4, 1, 0, 0, 0))
        listener = _confine(policy)
        child.sendmsg([b"L"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack("i", listener))])
        os.close(listener)
        if child.recv(1) != b"R":
            raise SandboxError("metadata supervisor did not start")
        child.close()
        return None
    child.close()
    for signum in (signal.SIGCHLD, signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(signum, _forward_signal)
    listener = -1
    pidfd = -1
    try:
        message, ancillary, _, _ = parent.recvmsg(1, socket.CMSG_SPACE(4))
        if (
            message != b"L"
            or len(ancillary) != 1
            or ancillary[0][:2] != (socket.SOL_SOCKET, socket.SCM_RIGHTS)
        ):
            raise SandboxError("metadata supervisor received no listener")
        listener = struct.unpack("i", ancillary[0][2])[0]
        pidfd = _check("supervisor pidfd", libc.syscall(ctypes.c_long(434), _child_pid, 0))
        poller = select.poll()
        poller.register(listener, select.POLLIN)
        poller.register(pidfd, select.POLLIN)
        parent.sendall(b"R")
        parent.close()
        while True:
            events = dict(poller.poll())
            if pidfd in events:
                break
            request = ctypes.create_string_buffer(80)
            if libc.ioctl(listener, ctypes.c_ulong(_NOTIF_RECV), request) < 0:
                if ctypes.get_errno() in (errno.EINTR, errno.ENOENT):
                    continue
                raise SandboxError("metadata notification receive failed")
            try:
                error = _metadata_call(libc, listener, request.raw, policy["write"])
            except OSError as e:
                error = -(e.errno or errno.EPERM)
            reply = struct.pack("=QqiI", struct.unpack_from("=Q", request.raw)[0], 0, error, 0)
            if libc.ioctl(listener, ctypes.c_ulong(_NOTIF_SEND), reply) < 0:
                if ctypes.get_errno() not in (errno.ENOENT, errno.EINTR):
                    raise SandboxError("metadata notification response failed")
        _, status = os.waitpid(_child_pid, 0)
        if os.WIFSIGNALED(status):
            child_signal = os.WTERMSIG(status)
            if child_signal != signal.SIGKILL:
                signal.signal(child_signal, signal.SIG_DFL)
            os.kill(os.getpid(), child_signal)
        return os.waitstatus_to_exitcode(status)
    except BaseException:
        try:
            os.kill(_child_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(_child_pid, 0)
        raise
    finally:
        parent.close()
        if listener >= 0:
            os.close(listener)
        if pidfd >= 0:
            os.close(pidfd)


def main(arguments: list[str]) -> int:
    """Run the program under the policy, supervising metadata on Linux.

    Args:
        arguments: ``[policy file, digest, "--", program, argument ...]``.

    Returns:
        The exit status when the program could not be started (127 when
        it was not found, else 126); it does not return otherwise.

    Raises:
        SandboxError: The sandbox could not be set up.
    """
    if len(arguments) < 4 or arguments[2] != "--":
        raise SandboxError(
            "usage: sandbox_exec.py <policy file> <digest> -- <program> [argument ...]"
        )
    policy = _read_policy(arguments[0], arguments[1])
    program = arguments[3:]
    environment = dict(pair.split("=", 1) for pair in policy["env"])
    _close_inherited()
    _restore_signals()
    _leave_foreign_terminal()
    if sys.platform == "linux":
        status = _supervise(policy)
        if status is not None:
            return status
    elif sys.platform != "darwin":
        raise SandboxError(f"no sandbox on {sys.platform}")
    try:
        os.execvpe(program[0], program, environment)
    except FileNotFoundError:
        sys.stderr.write(f"kiss sandbox: {program[0]}: command not found\n")
        return EXIT_NOT_FOUND
    except OSError as e:
        sys.stderr.write(f"kiss sandbox: {program[0]}: {e.strerror}\n")
    return EXIT_CANNOT_RUN


if __name__ == "__main__":
    try:
        status = main(sys.argv[1:])
    except Exception as e:  # whatever went wrong, the program does not start
        sys.stderr.write(f"kiss sandbox: {e}\n")
        status = EXIT_SANDBOX
    sys.exit(status)
