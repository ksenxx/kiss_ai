# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: what the guest modules of ``kiss.core`` do in an installation with one user.

:mod:`kiss.core.guest`, :mod:`kiss.core.guard_proxy` and
:mod:`kiss.core.sandbox` are what the released code calls before it
starts a program, opens a file or connects somewhere.  An installation
with one user has no guest.  A function that asks who is current does
there what it does for the owner: nobody is confined, a command is
started as it is, a file is opened as ``os`` opens it.  A function
that, where guests work, does the same for whoever calls (the rule on
connections and its proxy, the backstops of the daemon, the self-test
of the sandbox) has none of that to work with: no target is refused, a
guarded block runs as it is, nothing is installed, and there is neither
a proxy nor a sandbox.  The released code calls those for a guest only
or, where the daemon starts, for the guests to come.

None of that is an answer to a guest.  Such an installation makes no
guest context, and code that runs in one all the same (what is left of
an installation that lost its private modules) is refused by every one
of these functions; a helper process told to work for a guest ends
without an answer.

The tests run every function in a process started with
``KISS_SINGULARITY=0``, which runs as a release does
(:mod:`kiss.core.singularity`), on real files, a real connection to
this machine and a real process start.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ONE_USER = r"""
import json, os, socket, stat, subprocess, sys, threading
from pathlib import Path

from kiss.core import guard_proxy, guest, sandbox


def connect():
    with socket.create_server(("127.0.0.1", 0)) as server:
        socket.create_connection(server.getsockname()[:2], 30).close()
    return "connected"


def mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


root = Path(sys.argv[1])
work, folder = str(root), root / "made" / "inside"
argv = [sys.executable, "-c", "pass"]
out = {
    "active": guest.active(),
    "confined": guest.confined(),
    "sandboxed": guest.sandboxed(argv),
    "policy": guest.policy(work),
    "command": guest.command(argv, work),
    "same_argv": guest.command(argv, work, str(root / "scratch"), {"A": "b"})[0] is argv,
    "readable": guest.readable("/etc/passwd", work),
    "writable": guest.writable("/etc/passwd", work),
    "browsable": [guest.browsable("/etc/passwd"), guest.browsable("users/another", work)],
    "own": guest.own("/etc/passwd"),
    "others_below": guest.others_below("/"),
    "another_users": [guest.another_users("/etc/passwd"), guest.another_users(work, whole=True)],
    "work_dir": [guest.work_dir(""), guest.work_dir("/not/there", ["/shared"])],
    "refused": guard_proxy.refused("127.0.0.1", 80),
    "available": sandbox.available(),
}
guest.make_dirs(folder, work, 0o700)
guest.make_dirs(folder, work)
fd = guest.open_file(folder / "file", os.O_WRONLY | os.O_CREAT, work, 0o600)
os.write(fd, b"the owner's")
os.close(fd)
fd = guest.open_file(folder / "file", os.O_RDONLY, work)
out["file"] = os.read(fd, 100).decode()
os.close(fd)
# A file that a door reads by itself, behind a link that leads out of its folder.
shown = root / "link"
try:
    os.symlink(folder / "file", shown)
except OSError as error:
    if getattr(error, "winerror", None) != 1314:  # Windows: no right to make links
        raise
    shown = folder / "file"
fd = guest.open_shown(shown, os.O_RDONLY)
out["shown"] = os.read(fd, 100).decode()
os.close(fd)
out["listed"] = guest.open_listed(folder)
# A file put in place in one step: one that is there is replaced and keeps its permission bits.
guest.write_bytes(folder / "file", b"the owner's bytes", work)
out["bytes"] = [(folder / "file").read_bytes().decode(), sorted(os.listdir(folder))]
guest.write_text(folder / "text", "the owner's text", work)
out["text"] = (folder / "text").read_text()
# The same file and folder as ``os`` makes them: the permission bits are the ones asked for.
os.close(os.open(root / "plain", os.O_WRONLY | os.O_CREAT, 0o600))
os.makedirs(root / "plain-folder", 0o700)
out["modes"] = [mode(folder / "file") == mode(root / "plain"),
                mode(folder) == mode(root / "plain-folder")]
guest.make_dir(root / "new-folder", work, 0o700)
try:
    guest.make_dir(root / "new-folder", work)
except FileExistsError:
    out["new_folder"] = mode(root / "new-folder") == mode(root / "plain-folder")
with guest.one_look():
    out["one_look"] = guest.browsable(str(root / "anybody's"))
with guest.store_open(None), guest.store_open(root / "a-store"):
    out["store_open"] = os.path.exists(root / "a-store")
with guest.store_held(), guest.store_held(can_end=True) as ended:
    out["store_held"] = ended() is None
os.environ.pop("ADDED_BY_THE_CALLER", None)
with guest.helper():
    env = guest.helper_env()
out["helper_env"] = env == dict(os.environ)
env["ADDED_BY_THE_CALLER"] = "1"
out["helper_env_is_a_copy"] = "ADDED_BY_THE_CALLER" not in os.environ
# No process has this number: it is beyond every OS's process id type.
no_such_pid = 2**40
out["browser"] = [
    guest.browser_command(argv, {"A": "b"}, [work]), guest.browser_env(work),
    guest.browser_pid(os.getpid(), 7), guest.profile_in_use(work, os.getpid(), None),
    guest.profile_in_use(work, no_such_pid, work),
]
start = threading.Thread.start
ports = iter([80, 443])
guest.set_blocked_ports(ports)
out["ports_left_unread"] = list(ports)
guest.install()
guest.install(lambda user: ["/shared"])
started = subprocess.run(
    argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    timeout=60,
)
out["install"] = [threading.Thread.start is start, started.returncode]
with guard_proxy.guarded(), guard_proxy.guarded_for_guest():
    out["guarded"] = connect()
guard_proxy.guard_process()
out["guard_process"] = connect()
try:
    guard_proxy.start()
except RuntimeError as error:
    out["start"] = str(error)
out["exceptions"] = [
    issubclass(guest.Refused, RuntimeError),
    issubclass(guest.SpawnRefused, guest.Refused),
    issubclass(guest.SpawnRefused, PermissionError),
]
out["private"] = sorted(name for name in sys.modules if name.split(".")[0] == "singularity")
print(json.dumps(out))
"""
"""A process of an installation with one user that calls every function of the three modules."""

IN_A_GUEST_CONTEXT = r"""
import json, os, sys
from functools import partial
from pathlib import Path

from kiss.core import guard_proxy, guest, sandbox, user_context

root = Path(sys.argv[1])
work, owners = str(root), root / "the-owners"
owners.write_text("the owner's")
argv = [sys.executable, "-c", "pass"]
calls = [
    guest.active, guest.confined, guest.helper, guest.helper_env, guest.install,
    partial(guest.set_blocked_ports, [80]), partial(guest.policy, work),
    partial(guest.command, argv, work), partial(guest.sandboxed, argv),
    partial(guest.readable, str(owners), work), partial(guest.writable, str(owners), work),
    partial(guest.browsable, str(owners), work), partial(guest.own, work), guest.one_look,
    partial(guest.others_below, work), partial(guest.another_users, str(owners)),
    partial(guest.open_file, owners, os.O_RDONLY, work),
    partial(guest.open_shown, owners, os.O_RDONLY), partial(guest.open_listed, root),
    partial(guest.make_dirs, root / "made", work), partial(guest.make_dir, root / "made", work),
    partial(guest.write_bytes, owners, b"a guest's", work),
    partial(guest.write_text, owners, "a guest's", work), partial(guest.work_dir, work),
    partial(guest.store_open, root / "store"), guest.store_held,
    partial(guest.browser_command, argv, {}, [work]), partial(guest.browser_env, work),
    partial(guest.browser_pid, 1, 1), partial(guest.profile_in_use, work, 1, work),
    partial(guard_proxy.refused, "127.0.0.1", 80), guard_proxy.start, guard_proxy.guarded,
    guard_proxy.guarded_for_guest, guard_proxy.guard_process, sandbox.available,
]
answered, refusals = [], set()
with user_context.use(user_context.UserContext("ann@example.com", root / "store", root / "home")):
    for call in calls:
        try:
            call()
        except guest.Refused as refusal:
            refusals.add(str(refusal))
        else:
            answered.append(getattr(call, "func", call).__name__)
print(json.dumps({
    "answered": answered, "refusals": sorted(refusals),
    "made": (root / "made").exists() or owners.read_text() != "the owner's",
    "owner_again": guest.command(argv, work),
}))
"""
"""The same process with a guest context set by hand: every function is called in it."""


def _one_user(
    arguments: list[str], root: Path, **variables: str
) -> subprocess.CompletedProcess[str]:
    """Run Python with *arguments* as an installation with one user does.

    Args:
        arguments: What follows the interpreter on the command line.
        root: A folder of the test's own; the KISS home of the process is made in it.
        **variables: More environment variables of the process.
    """
    home = root / "kiss-home"
    home.mkdir()
    env = {
        **os.environ,
        "KISS_SINGULARITY": "0",
        "KISS_HOME": str(home),
        "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry),
        **variables,
    }
    return subprocess.run(
        [sys.executable, *arguments], env=env, capture_output=True, text=True, timeout=120,
    )


def _answer(script: str, root: Path) -> Any:
    """Run *script* with :func:`_one_user` and return what its last line tells.

    Args:
        script: The program; it gets *root* as its argument and prints one JSON document.
        root: As for :func:`_one_user`.
    """
    done = _one_user(["-c", script, str(root)], root)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.splitlines()[-1])


def test_what_every_function_does_where_one_user_works(tmp_path: Path) -> None:
    assert _answer(ONE_USER, tmp_path) == {
        # Nobody is a guest, so nothing is confined and no command is the sandbox's.
        "active": False,
        "confined": False,
        "sandboxed": False,
        "policy": None,
        # A command is started as it is, with the environment its caller builds.
        "command": [[sys.executable, "-c", "pass"], None],
        "same_argv": True,
        # Every file may be read and written, and is opened and made as ``os`` does it.
        "readable": "",
        "writable": "",
        # Every path may be shown: no folder is another user's, none holds one, and no
        # tool or file action of the owner's is told to leave a path alone.
        "browsable": [True, True],
        "own": True,
        "one_look": True,
        # Nobody's files are in a store that is sealed: what would hold one open runs as it
        # is, and makes no folder.
        "store_open": False,
        "store_held": True,
        "others_below": [],
        "another_users": ["", ""],
        "file": "the owner's",
        # A link is followed wherever it leads: no file is another user's.
        "shown": "the owner's",
        # A folder is listed by its name: there is no descriptor to list it through.
        "listed": None,
        "bytes": ["the owner's bytes", ["file"]],
        "text": "the owner's text",
        "modes": [True, True],
        # A folder that must be new is made once: the name is taken after that.
        "new_folder": True,
        "work_dir": ["", "/not/there"],
        # A helper program gets a copy of the process's environment.
        "helper_env": True,
        "helper_env_is_a_copy": True,
        # A browser's driver is started as it is and its Chromium with what the caller
        # builds; a process has the number its browser tells, and a profile is in use
        # while the process that left its number there lives.
        "browser": [[[sys.executable, "-c", "pass"], {"A": "b"}, None], {}, 7, True, False],
        # The daemon's ports are read, as where guests work, and kept from nobody.
        "ports_left_unread": [],
        # No backstop is installed: threads and processes start as before.
        "install": [True, 0],
        # What follows differs from an installation with guests, whoever calls there:
        # no connection is held to a rule, and there is neither a proxy nor a sandbox.
        "refused": "",
        "guarded": "connected",
        "guard_process": "connected",
        "start": "this installation has no guard proxy for a guest's connections",
        "available": "this installation has no sandbox for a guest's programs",
        "exceptions": [True, True, True],
        # The private package was not loaded: the process ran as a release does.
        "private": [],
    }


def test_no_function_answers_a_guest_as_it_answers_the_owner(tmp_path: Path) -> None:
    missing = "This installation is missing singularity.multiuser.{}: {}"
    assert _answer(IN_A_GUEST_CONTEXT, tmp_path) == {
        # No function ran its body for one user: no command, no environment, no open file.
        "answered": [],
        "refusals": [
            missing.format(name, "without it nothing is done for a guest.")
            for name in ("guard_proxy", "guest", "sandbox")
        ],
        "made": False,
        # Outside the guest context the owner is answered as before.
        "owner_again": [[sys.executable, "-c", "pass"], None],
    }


def test_a_helper_process_does_not_work_for_a_guest(tmp_path: Path) -> None:
    """The Connectors helper of a guest, started where the private package is not seen.

    Its ``KISS_HOME`` is the guest's store: it ends without an answer about the sign-ins there.
    """
    done = _one_user(
        ["-m", "kiss.agents.third_party_agents.auth_status", "--guest"], tmp_path,
        KISS_GUEST_USER="ann@example.com", KISS_GUEST_HOME=str(tmp_path / "home"),
    )
    assert done.returncode != 0 and done.stdout == "", done.stdout
    assert "Refused: This installation is missing singularity.multiuser.guest" in done.stderr
