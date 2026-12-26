# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the 2026-11-01 audit of :mod:`kiss.server.standalone_app` (V7).

1. A ``ps`` that exits with an error is "cannot tell", like one that
   does not answer: it must not pass for "nothing runs from the
   bundle", which authorizes deleting the executables a window may
   still run from.
2. The commands that build the launcher (``sips``, ``iconutil``,
   ``cp``, ``codesign``, ``update-desktop-database``) are bounded: a
   stuck one is given up on after :data:`SETUP_TIMEOUT_SECS` instead of
   parking the launch for good.
3. Two icon conversions at once (two ``--install-launcher`` runs, a
   first build next to one) each get a scratch directory of their own:
   with the shared ``AppIcon.iconset`` one's cleanup deleted the
   other's inputs.
4. Two launcher writers at once (V9) are serialized: one that listed
   the processes before the other built the clone and a window started
   from it deleted that clone, executables and all, under the window.
5. A clone is launched under the writers' lock, held shared: a writer
   that listed the processes just before the launch deleted it too.
   A launch waits for no launch, and starts nothing in a clone's place:
   not the browser itself, nor another browser's clone left at its path.
6. ``uninstall_launcher`` removes the macOS bundle as a writer replaces
   it: under that lock, and never while a window runs from it.
7. The watchdog's sweep counts its strikes anew once the popup has
   connected again: the strikes from before quit a minimized popup's
   browser at the first sweep after its connection dropped.

From the 2026-12-13 audit (V7-9, V7-10, V7-14):

8. A lock file that is there and cannot be opened is not "no lock":
   a launch started the clone under the writer that held it.
9. A named pipe at a file read or written at startup (``remote-url.json``,
   ``tabs.json``, ``Local State``, ``Info.plist``, ``kiss-app.log``, the
   bundle's lock) is refused, not waited on; and a wait for the URL file
   ends at its deadline, not at the next half second.
10. ``Local State`` is not replaced with a copy read before a browser
    wrote it.
11. An uninstall that another one beat returns None, and no folder at
    a ``.desktop`` or ``.lnk`` path is emptied (V7-12).
12. A writer reads the browser's plist under its lock: read before, it
    stamped the clone another writer built from the updated browser
    with the old version (V7-11).
13. A sweep quits the browser that holds this home's profile only (two
    homes share the bundle), lists the processes again before it
    signals (the pid may have changed hands during the look at the
    windows), and its probes share one deadline (V7-6, V7-7, V7-8).
14. Review round 2: no browser is started between a launch's last look
    at ``Local State`` and its write (V7-R5), a browser updated while
    it is copied leaves no mixed clone (V7-R6), and a browser that
    names another home's profile is not this home's (V7-R7).

From the 2026-12-21 audit (P196-1, P196-2):

15. The process listing is read whatever bytes a command line in it
    holds: one that is no UTF-8 ended ``kiss-app`` in a traceback.
16. A profile lock the system refuses to take (a file system without
    locks) is no error: nothing is prepared and the browser starts.
    The refusal is the kernel's, by a seccomp filter of the launching
    process (no mount that refuses locks is to be had without root);
    the test is skipped where none can be installed.

The tools are stubs on ``PATH`` (none in 5. and 6.: the real ``ps``, a writer
held with ``sys.setprofile``; none in 14. and 16.); the files, threads and
processes are real.  The macOS paths run on Linux too: nothing in them
is platform specific but the tools' names.  The clones are macOS code
exercised on Linux with copies of ``sleep`` for the browser: which
executable a launch starts shows here, the Dock icon macOS gives its
window does not.

The sweeps of 13. are not end to end: what they decide by is the
window server's answer (``osascript`` and CoreGraphics), which exists
on macOS alone, so on the hosts these tests run on that branch is only
reachable with a script in its place, and the process listing is
scripted next to it to name the pid the script answers for.  They pin
the order of the checks, not macOS; the process selection itself is
checked against the real ``ps`` in 14.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import json
import os
import plistlib
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from kiss.core import utils
from kiss.core.brand import BRAND
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.processes import pid_alive
from kiss.server import standalone_app
from kiss.server.tab_registry import TabRegistry
from kiss.tests.conftest import posix_only, source_pinned_env, wait_for, write_sh_stub
from kiss.tests.server.test_app_window_connection import _app_browser_command, _hold_profile

pytestmark = posix_only("stub commands are sh scripts")

TIMEOUT = 0.5
"""How long each setup command gets before the launcher gives up on it."""


def _stub(bin_dir: Path, name: str, body: str) -> Path:
    """Put an executable ``sh`` script *name* with *body* into *bin_dir*."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    return write_sh_stub(bin_dir / name, body)


def _hanging_stub(bin_dir: Path, name: str) -> Path:
    """A stub that records its pid in ``<stub>.started`` and then sleeps in place.

    The sleep outlasts the call's bounded wait many times over and still
    ends by itself, so a launcher that never kills it leaves no process
    behind for long, and the test never signals a pid it does not own.
    """
    stub = bin_dir / name
    return _stub(bin_dir, name, f'echo $$ > "{stub}.started"\nexec sleep 20\n')


def _call_bounded(stub: Path, fn: Callable[..., Any], *args: Any) -> Any:
    """Call ``fn(*args)`` on a thread against the stuck *stub*; return its result.

    Asserts that the stub ran and that the call came back within a few
    seconds of :data:`TIMEOUT`.  The stub's sleep ends by itself (see
    :func:`_hanging_stub`), so a call that never kills it (the behaviour
    under test) leaves no sleeper for long, and no pid is signalled here.
    """
    results: list[Any] = []
    thread = threading.Thread(target=lambda: results.append(fn(*args)), daemon=True)
    started = time.monotonic()
    thread.start()
    thread.join(TIMEOUT + 5.0)
    elapsed = time.monotonic() - started
    marker = Path(f"{stub}.started")
    assert wait_for(lambda: marker.exists() and marker.read_text().strip() != "", 1.0), (
        f"the {stub.name} stub never ran"
    )
    assert not thread.is_alive(), f"{stub.name}: still waiting after {elapsed:.1f}s"
    assert elapsed >= TIMEOUT, f"{stub.name}: came back after {elapsed:.2f}s"
    pid = int(marker.read_text().split()[0])
    assert wait_for(lambda: not pid_alive(pid), 5.0), f"the {stub.name} stub outlived the call"
    return results[0]


def _end_windows_under(root: Path) -> None:
    """Kill every process whose command line starts with a path under *root*, and wait for it.

    The windows the launches start detached are no children of the test,
    so there is no handle to them: they are found by the path of the
    clone they run from, which is under the test's own *root*.  *root*
    is quoted for the extended regular expression ``pkill`` takes.
    """
    pattern = "^" + re.sub(r"([.\[\\*^$+?(){|])", r"\\\1", f"{root}/")
    subprocess.run(["pkill", "-KILL", "-f", pattern], check=False, timeout=30)
    assert wait_for(
        lambda: subprocess.run(["pgrep", "-f", pattern], capture_output=True, timeout=30)
        .returncode == 1,
        30,
    ), f"a window under {root} outlived the test"


def _join_all(threads: list[threading.Thread], seconds: float = 10.0) -> None:
    """Join each of *threads* that was started, for *seconds* each; fail on one still running."""
    started = [thread for thread in threads if thread.ident is not None]
    for thread in started:
        thread.join(seconds)
    assert not any(thread.is_alive() for thread in started), "a worker outlived the test"


def _wait_stopped(child: subprocess.Popen[bytes], seconds: float = 60.0) -> None:
    """Wait until *child* stops itself with ``SIGSTOP``; fail when it exits or the time is up."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        pid, status = os.waitpid(child.pid, os.WNOHANG | os.WUNTRACED)
        if pid:
            assert os.WIFSTOPPED(status), f"the launch ended (status {status}) before it stopped"
            return
        time.sleep(0.01)
    raise AssertionError("the launch never stopped at start_detached")


@pytest.fixture
def bin_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty directory first on ``PATH`` for the stubs."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return bin_dir


@pytest.fixture
def short_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each setup command gets :data:`TIMEOUT` instead of the real deadline.

    For the stuck-command tests only: the conversion race below holds
    a ``sips`` run until its coordinator has scheduled the other
    conversion, and on the real deadline a slow scheduler cannot time
    the held run out.
    """
    monkeypatch.setattr(standalone_app, "SETUP_TIMEOUT_SECS", TIMEOUT, raising=False)


def test_failed_ps_is_not_nothing_running(bin_dir: Path, tmp_path: Path) -> None:
    """A ``ps`` that exits with an error leaves a stale bundle alone, like one that hangs."""
    _stub(bin_dir, "ps", 'echo "ps: cannot enumerate processes" >&2\nexit 1\n')
    apps = tmp_path / "Applications"
    bundle = apps / f"{BRAND['product_name']}.app"
    exe_copy = bundle / "Contents" / "MacOS" / "Chromium"
    exe_copy.parent.mkdir(parents=True)
    exe_copy.write_text("#!/bin/sh\n")
    frameworks = bundle / "Contents" / "Frameworks"
    frameworks.mkdir()
    (frameworks / "helper").write_text("live app helper")
    icon, exe, state = tmp_path / "icon.png", tmp_path / "kiss-app", tmp_path / "state"

    assert standalone_app.macos_bundle_processes(bundle) is None
    assert standalone_app.macos_bundle_in_use(bundle) is None
    assert standalone_app.macos_bundle_pid(bundle) is None
    assert standalone_app.write_macos_launcher(apps, BRAND, icon, exe, state, None) is None
    assert exe_copy.exists() and (frameworks / "helper").exists()
    assert not (bundle / "Contents" / "MacOS" / "launcher").exists()

    (bin_dir / "ps").unlink()  # the real ``ps`` answers again: nothing runs from the bundle
    assert standalone_app.macos_bundle_in_use(bundle) is False
    assert standalone_app.write_macos_launcher(apps, BRAND, icon, exe, state, None) is None
    assert not exe_copy.exists() and not frameworks.exists()
    assert (bundle / "Contents" / "MacOS" / "launcher").exists()


def test_a_command_line_that_is_no_utf8_leaves_the_listing_readable(
    bin_dir: Path, tmp_path: Path
) -> None:
    """The listing names every process of the machine, in whatever bytes its command line holds.

    One named in bytes that are no UTF-8 (a Latin-1 file name) made each
    look at the bundle's processes raise ``UnicodeDecodeError``, which
    ended ``kiss-app`` before it opened a window (P196-1).

    The listing is a file because only BSD/macOS ``ps`` prints such
    bytes raw: procps ``ps`` on Linux prints ``?`` for each one (checked
    with a real process named ``/tmp/caf\\xe9/Chromium --lang=\\xff``
    under ``LC_ALL=C``, ``C.UTF-8`` and the default locale), so no real
    process reaches this branch on a Linux host.
    """
    bundle = tmp_path / "Brand.app"
    browser = f"{bundle}/Contents/MacOS/Chromium --lang="
    listing = tmp_path / "listing"
    listing.write_bytes(b"7 /bin/caf\xe9\n" + f"42 {browser}".encode() + b"\xff\n")
    _stub(bin_dir, "ps", f'cat "{listing}"\n')
    assert standalone_app.macos_bundle_processes(bundle) == [(42, f"{browser}\ufffd")]
    assert standalone_app.macos_bundle_in_use(bundle) is True


@pytest.mark.usefixtures("short_deadline")
def test_stuck_icon_converter_times_out(bin_dir: Path, tmp_path: Path) -> None:
    """A ``sips`` that never returns makes the icon conversion fail instead of hang."""
    sips = _hanging_stub(bin_dir, "sips")
    _stub(bin_dir, "iconutil", "exit 0\n")
    icns = tmp_path / "Resources" / "AppIcon.icns"
    icns.parent.mkdir()
    assert _call_bounded(sips, standalone_app.write_icns, tmp_path / "icon.png", icns) is False
    assert not icns.exists()
    assert list(icns.parent.iterdir()) == [], "the conversion left its scratch directory behind"


@pytest.mark.usefixtures("short_deadline")
def test_stuck_browser_clone_times_out(bin_dir: Path, tmp_path: Path) -> None:
    """A ``cp`` that never returns makes the clone fail, with nothing left under the bundle."""
    cp = _hanging_stub(bin_dir, "cp")
    browser = tmp_path / "Chromium.app" / "Contents" / "MacOS" / "Chromium"
    browser.parent.mkdir(parents=True)
    browser.write_text("browser")
    (browser.parent.parent / "Frameworks").mkdir()
    contents = tmp_path / "Applications" / "Brand.app" / "Contents"
    clone = _call_bounded(
        cp, standalone_app.clone_macos_browser, contents, browser, "org.example.brand"
    )
    assert clone is None
    assert not (contents / "Frameworks").exists()
    assert not (contents / "MacOS" / "Chromium").exists()


@pytest.mark.usefixtures("short_deadline")
def test_stuck_desktop_database_refresh_times_out(bin_dir: Path, tmp_path: Path) -> None:
    """An ``update-desktop-database`` that never returns does not hold the Linux install."""
    refresh = _hanging_stub(bin_dir, "update-desktop-database")
    home = tmp_path / "home"
    entry = _call_bounded(
        refresh,
        lambda: standalone_app.install_launcher(
            home=home,
            exe=tmp_path / "kiss-app",
            state_dir=tmp_path / "state",
            browser=tmp_path / "chromium",
            icon=tmp_path / "icon.png",
            system="Linux",
        ),
    )
    assert entry == standalone_app.linux_launcher_path(home)
    assert entry.is_file()


def test_desktop_database_refresh_that_cannot_start_keeps_the_install(
    bin_dir: Path, tmp_path: Path
) -> None:
    """An ``update-desktop-database`` that is no program is skipped: the entry is written."""
    refresh = bin_dir / "update-desktop-database"
    refresh.write_bytes(b"\x00\x01 neither a binary nor a script")
    refresh.chmod(0o755)
    home = tmp_path / "home"
    entry = standalone_app.install_launcher(
        home=home,
        exe=tmp_path / "kiss-app",
        state_dir=tmp_path / "state",
        browser=tmp_path / "chromium",
        icon=tmp_path / "icon.png",
        system="Linux",
    )
    launcher = standalone_app.linux_launcher_path(home)
    assert entry == launcher
    assert launcher.is_file()


# ``sips -z H W <png> --out <out>``: waits for ``<png>.gate`` (so the
# test schedules each conversion's steps), then writes the output;
# ``iconutil -c icns <iconset> -o <icns>``: needs all 12 sizes present.
_GATED_SIPS = (
    'for last; do :; done\n: > "$4.started"\n'
    'while [ ! -e "$4.gate" ]; do sleep 0.01; done\n'
    'printf icon > "$last" || exit 1\n'
)
_ICONUTIL = '[ "$(ls "$3" 2>/dev/null | wc -l)" -eq 12 ] || exit 1\nprintf icns > "$5"\n'


def test_concurrent_icon_conversions_keep_their_scratch_directories(
    bin_dir: Path, tmp_path: Path
) -> None:
    """Two conversions to the same ``.icns`` at once both succeed.

    The first is held at its first ``sips`` while the second runs to
    completion; the first then finishes.  With one shared
    ``AppIcon.iconset`` the second's cleanup deleted the directory the
    first was still converting into.
    """
    _stub(bin_dir, "sips", _GATED_SIPS)
    _stub(bin_dir, "iconutil", _ICONUTIL)
    icns = tmp_path / "Resources" / "AppIcon.icns"
    icns.parent.mkdir()
    first, second = tmp_path / "first.png", tmp_path / "second.png"
    results: dict[str, bool] = {}
    errors: list[BaseException] = []

    def convert(png: Path) -> None:
        try:
            results[png.name] = standalone_app.write_icns(png, icns)
        except BaseException as exc:  # noqa: BLE001 - reported by the assertions below
            errors.append(exc)

    threads = [threading.Thread(target=convert, args=(png,)) for png in (first, second)]
    try:
        threads[0].start()
        assert wait_for(Path(f"{first}.started").exists), "the first conversion never ran sips"
        threads[1].start()
        assert wait_for(Path(f"{second}.started").exists), "the second conversion never ran"
        Path(f"{second}.gate").touch()
        threads[1].join(10)
        assert not threads[1].is_alive()
        Path(f"{first}.gate").touch()
        threads[0].join(10)
        assert not threads[0].is_alive()
    finally:
        # A failed step leaves no stub waiting at its gate, nor a conversion running on.
        for png in (first, second):
            Path(f"{png}.gate").touch()
        _join_all(threads)

    assert errors == []
    assert results == {"first.png": True, "second.png": True}
    assert icns.read_text() == "icns"
    assert list(icns.parent.iterdir()) == [icns], "a scratch directory was left behind"


# ``ps``: a slow one.  Lists the processes at once (the real ``ps``),
# then delivers the listing only once ``<stub>.gate`` exists.
_SLOW_PS = (
    'listing=$(PATH=/usr/bin:/bin ps "$@")\n: > "$0.started"\n'
    'while [ ! -e "$0.gate" ]; do sleep 0.01; done\n'
    'printf "%s\\n" "$listing"\n'
)


def _start_window(exe_copy: Path) -> tuple[subprocess.Popen[bytes], int]:
    """Run the clone's executable (a copy of ``sleep``) as the app's browser; it and its inode."""
    window = subprocess.Popen(
        [_app_browser_command(exe_copy), "60"],
        executable=exe_copy,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        return window, exe_copy.stat().st_ino
    except BaseException:
        window.kill()
        window.wait(10)
        raise


def _copy_sleep(executable: Path) -> None:
    """Write a runnable copy of ``sleep`` to *executable*."""
    shutil.copy(shutil.which("sleep") or "/bin/sleep", executable)
    if sys.platform == "darwin":
        # macOS kills a relocated Apple-signed executable unless it is signed for its new path.
        subprocess.run(
            ["codesign", "--force", "--sign", "-", executable], check=True, timeout=60
        )


def _browser_bundle(root: Path, version: str, name: str = "Chromium") -> Path:
    """A browser bundle of *version* with a sleeping executable and versioned helper."""
    browser = root / f"{name}-{version}.app" / "Contents" / "MacOS" / name
    browser.parent.mkdir(parents=True)
    _copy_sleep(browser)
    (browser.parents[1] / "Frameworks").mkdir()
    (browser.parents[1] / "Frameworks" / f"helper-v{version}").write_text(f"helper {version}")
    with (browser.parents[1] / "Info.plist").open("wb") as f:
        plistlib.dump({"CFBundleVersion": version, "CFBundleShortVersionString": version}, f)
    return browser


def test_concurrent_launcher_writers_keep_the_clone_a_window_runs_from(
    bin_dir: Path, tmp_path: Path
) -> None:
    """Two writers at once: a stale process listing cannot delete the other's live clone.

    Writer B lists the processes (nothing runs from the bundle) and is
    held in that ``ps``; writer A, told nothing ran, starts meanwhile.
    Serialized, A waits for B, which builds the clone, and keeps it.
    Unserialized, A built the clone while B's listing was in flight, a
    window started from it, and B then deleted it under the window.
    """
    ps = _stub(bin_dir, "ps", _SLOW_PS)
    browser = _browser_bundle(tmp_path, "1")
    apps = tmp_path / "Applications"
    bundle = apps / f"{BRAND['product_name']}.app"
    exe_copy = bundle / "Contents" / "MacOS" / "Chromium"
    icon, exe, state = tmp_path / "icon.png", tmp_path / "kiss-app", tmp_path / "state"
    results: dict[str, Path | None] = {}
    errors: list[BaseException] = []

    def write(name: str, in_use: bool | None) -> None:
        sys.setprofile(a_at_lock if name == "A" else None)
        try:
            results[name] = standalone_app.write_macos_launcher(
                apps, BRAND, icon, exe, state, browser, in_use
            )
        except BaseException as exc:  # noqa: BLE001 - reported by the assertions below
            errors.append(exc)
        finally:
            sys.setprofile(None)

    a_locks = threading.Event()

    def a_at_lock(frame: FrameType, event: str, arg: object) -> None:
        if event == "c_call" and getattr(arg, "__name__", "") == "flock":
            a_locks.set()

    writer_b = threading.Thread(target=write, args=("B", None))
    writer_a = threading.Thread(target=write, args=("A", False))
    window, inode = None, 0
    try:
        writer_b.start()
        assert wait_for(Path(f"{ps}.started").exists), "writer B never listed the processes"
        writer_a.start()
        # A either asks for the writers' lock B holds, or (not serialized) is through.
        assert wait_for(lambda: a_locks.is_set() or not writer_a.is_alive(), 60), (
            "writer A neither asked for the lock nor finished"
        )
        if not a_locks.is_set():  # not serialized: the window starts from A's clone
            window, inode = _start_window(exe_copy)
        Path(f"{ps}.gate").touch()
        for writer in (writer_b, writer_a):
            writer.join(10)
            assert not writer.is_alive()
        if window is None:
            window, inode = _start_window(exe_copy)
        assert errors == []
        assert results == {"A": exe_copy, "B": exe_copy}
        assert window.poll() is None
        assert exe_copy.stat().st_ino == inode, "the executable the window runs from was replaced"
        assert (bundle / "Contents" / "Frameworks" / "helper-v1").is_file()
    finally:
        Path(f"{ps}.gate").touch()
        _join_all([writer_b, writer_a])
        if window is not None:
            window.kill()
            window.wait(10)


def test_a_stale_not_in_use_hint_cannot_delete_a_live_clone_of_another_browser(
    tmp_path: Path,
) -> None:
    """A "nothing runs" listing taken before the clone was built does not authorize deleting it.

    ``main()`` lists the processes once, before the writer's lock.  Writer
    A then builds the clone and a window starts from it; writer B, given
    that stale listing, targets an updated browser, so A's clone is not
    current for it.  The clone is nonetheless the one the window runs
    from: B must find that out again under the lock and leave it alone.
    """
    apps = tmp_path / "Applications"
    bundle = apps / f"{BRAND['product_name']}.app"
    icon, exe, state = tmp_path / "icon.png", tmp_path / "kiss-app", tmp_path / "state"
    stale_hint = standalone_app.macos_bundle_in_use(bundle)
    assert stale_hint is False
    clone = standalone_app.write_macos_launcher(
        apps, BRAND, icon, exe, state, _browser_bundle(tmp_path, "1")
    )
    assert clone is not None
    window, inode = _start_window(clone)
    try:
        assert wait_for(lambda: standalone_app.macos_bundle_in_use(bundle) is True)
        updated = _browser_bundle(tmp_path, "2")
        assert standalone_app.write_macos_launcher(
            apps, BRAND, icon, exe, state, updated, in_use=stale_hint
        ) is None
        assert window.poll() is None
        assert clone.stat().st_ino == inode, "the executable the window runs from was replaced"
        assert (bundle / "Contents" / "Frameworks" / "helper-v1").is_file()
        assert standalone_app.macos_bundle_browser(bundle, updated) is None
    finally:
        window.kill()
        window.wait(10)


# A child that launches a clone: in the foreground (``exec`` replaces it with the clone), or,
# given a third argument, detached and stopped where it calls ``start_detached``, its lock
# held.  Its command line names no bundle: the process listing takes it for no window.
_LAUNCH = (
    "import os, signal, sys; from kiss.server import standalone_app as a\n"
    "home = a.Path(sys.argv[1]); browser, log = home / sys.argv[2], home / 'log'\n"
    "clone = a.macos_bundle_path(home) / 'Contents' / 'MacOS' / browser.name\n"
    "def stop(frame, event, arg):\n"
    "    if event == 'call' and frame.f_code is a.start_detached.__code__:\n"
    "        os.kill(os.getpid(), signal.SIGSTOP)\n"
    "sys.setprofile(stop if sys.argv[3:] else None)\n"
    "a.launch_app([str(clone), '300'], log, browser, foreground=not sys.argv[3:], home=home)\n"
)

# After :data:`_REFUSED_LOCK` (the kernel refuses this child flock(2)): what launching the
# clone returned, and the descriptors it kept on the lock file.
_LAUNCH_WITHOUT_FLOCK = (
    "import os; from kiss.server import standalone_app as a\n"
    "home = a.Path(sys.argv[1]); browser, bundle = home / sys.argv[2], a.macos_bundle_path(home)\n"
    "clone = bundle / 'Contents' / 'MacOS' / browser.name\n"
    "started = a.launch_app(\n"
    "    [str(clone), '0'], home / 'log', browser, foreground=False, home=home)\n"
    "lock = str(bundle.parent / f'.{bundle.name}.lock')\n"
    "fds = [f'/proc/self/fd/{fd}' for fd in os.listdir('/proc/self/fd')]\n"
    "print(started, [fd for fd in fds if os.path.realpath(fd) == lock])\n"
)

# A child interrupted while it waits for a writer's lock: whether it kept no descriptor open.
_INTERRUPTED_WAIT = (
    "import os, signal, sys; from kiss.server import standalone_app as a\n"
    "signal.signal(signal.SIGALRM, signal.default_int_handler)\n"
    "kept = os.listdir('/dev/fd')\n"
    "try:\n"
    "    signal.setitimer(signal.ITIMER_REAL, 0.5)\n"
    "    a._lock_shared(a.Path(sys.argv[1]))\n"
    "except KeyboardInterrupt:\n"
    "    print(os.listdir('/dev/fd') == kept)\n"
)


def _clone_state(executable: Path) -> tuple[int, list[str]]:
    """The inode of a bundle's *executable* and the names of the helpers next to it."""
    return executable.stat().st_ino, os.listdir(executable.parents[1] / "Frameworks")


class _Steps:
    """``sys.setprofile`` hooks: the real functions run, the hooks wait and take notes.

    ``writer`` holds its thread where the process listing returns, under
    the writer's lock, until ``resume``.  ``launcher`` sets ``reached``
    once its thread asks for a file lock or has started its window, and
    keeps in ``started`` the :func:`_clone_state` it started that from.
    """

    def __init__(self) -> None:
        self.listed, self.resume, self.reached = (threading.Event() for _ in range(3))
        self.started: tuple[int, list[str]] | None = None

    def writer(self, frame: FrameType, event: str, arg: object) -> None:
        if event == "return" and frame.f_code is standalone_app.macos_bundle_in_use.__code__:
            self.listed.set()
            self.resume.wait(60)

    def launcher(self, frame: FrameType, event: str, arg: object) -> None:
        if event == "c_call" and getattr(arg, "__name__", "") == "flock":
            self.reached.set()
        elif event == "call" and frame.f_code is standalone_app.start_detached.__code__:
            self.started = _clone_state(Path(frame.f_locals["command"][0]))
        elif event == "return" and frame.f_code is standalone_app.start_detached.__code__:
            self.reached.set()


@pytest.mark.parametrize(
    "case", ["updated browser", "KISS_APP_BROWSER", "other browser", "read-only lock"]
)
def test_a_writers_process_listing_cannot_delete_the_clone_a_launch_starts(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer's list-then-delete and the launch of a clone exclude each other.

    Writer B (another browser) has listed the processes, none, under
    its lock when launch A starts the clone it chose earlier: B then
    deleted the executables under A's new window.  Now A waits for B
    and starts the clone of its own browser, which it rebuilds: what B
    left is another browser's, also under the clone's name ("updated
    browser": A started it there).  Where ``$KISS_APP_BROWSER`` names
    the clone itself (also behind a lock file that became read-only
    after B opened it), what B left in its place is A's to start.
    """
    apps = tmp_path / "Applications"
    bundle = apps / f"{BRAND['product_name']}.app"
    icon, exe, state = tmp_path / "icon.png", tmp_path / "kiss-app", tmp_path / "state"
    first = _browser_bundle(tmp_path, "1")
    other = _browser_bundle(tmp_path, "2", "Brave" if case == "other browser" else "Chromium")
    clone = standalone_app.write_macos_launcher(apps, BRAND, icon, exe, state, first)
    assert clone is not None
    named = case in ("KISS_APP_BROWSER", "read-only lock")  # the clone is the browser to start
    if named:
        monkeypatch.setenv("KISS_APP_BROWSER", str(clone))
    engine = standalone_app.find_browser() if named else first
    assert engine is not None
    assert standalone_app.macos_launch_browser(engine, home=tmp_path) == clone
    steps = _Steps()
    results: dict[str, object] = {}

    def write() -> None:
        sys.setprofile(steps.writer)
        results["B"] = standalone_app.write_macos_launcher(apps, BRAND, icon, exe, state, other)

    def launch() -> None:
        sys.setprofile(steps.launcher)
        results["A"] = standalone_app.launch_app(
            [str(clone), "60"], tmp_path / "kiss-app.log", engine, foreground=False, home=tmp_path
        )

    writer, launcher = threading.Thread(target=write), threading.Thread(target=launch)
    try:
        writer.start()
        assert steps.listed.wait(60), "writer B never listed the processes"
        if case == "read-only lock":
            (apps / f".{bundle.name}.lock").chmod(0o400)
        launcher.start()
        assert steps.reached.wait(60), "launch A neither waited for the lock nor started"
        steps.resume.set()
        _join_all([writer, launcher], 180)
        assert results == {"A": True, "B": clone.with_name(other.name)}
        assert standalone_app.macos_bundle_in_use(bundle), "the window is not the brand bundle's"
        assert _clone_state(clone) == steps.started, "B replaced the clone under A's window"
        helper = "helper-v2" if named else "helper-v1"
        assert _clone_state(clone)[1] == [helper], "A started a browser it had not chosen"
    finally:
        steps.resume.set()
        _join_all([writer, launcher], 180)
        _end_windows_under(tmp_path)


# ``main()`` calls :func:`launch_app` on macOS only: its exit status for "nothing was
# started" cannot be reached on another platform without a test double for the platform.
def test_a_launch_that_chose_the_clone_starts_it_or_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A launch that chose the clone never starts the browser itself in its place.

    A writer's lock still held at the deadline ends the launch with a
    message (the browser itself, no file of the bundle, starts without
    the lock).  The clone starts as chosen, refreshed first when the
    browser was updated in place, and in the foreground ``exec`` releases
    the lock.  A clone that is another browser's by now, gone or still at
    its path, cannot be rebuilt while that is in use, or a stopped launch
    holds the lock: the launch ends too, as does an uninstall then.
    No launch waits for that lock, or for a read-only file (behind an
    unreadable one nothing is started: a writer may hold it), and one the
    system refuses the lock starts the clone as before, unlocked.
    A wait for the lock that is interrupted keeps no descriptor of it.
    """
    apps = tmp_path / "Applications"
    bundle = apps / f"{BRAND['product_name']}.app"
    icon, exe, state = tmp_path / "icon.png", tmp_path / "kiss-app", tmp_path / "state"
    first, other = _browser_bundle(tmp_path, "1"), _browser_bundle(tmp_path, "2", "Brave")
    replaced = standalone_app.write_macos_launcher(apps, BRAND, icon, exe, state, other)
    clone = standalone_app.write_macos_launcher(apps, BRAND, icon, exe, state, first)
    assert replaced is not None and clone is not None
    log, lock = tmp_path / "kiss-app.log", apps / f".{bundle.name}.lock"
    launch = functools.partial(standalone_app.launch_app, foreground=False, home=tmp_path)
    child = [sys.executable, "-c", _LAUNCH, str(tmp_path), str(first.relative_to(tmp_path))]
    children: list[subprocess.Popen[bytes]] = []
    monkeypatch.setattr(standalone_app, "SETUP_TIMEOUT_SECS", TIMEOUT)  # first and last step wait
    try:
        with exclusive_file_lock(lock):
            assert launch([str(clone), "60"], log, first) is None
            assert "still locked" in capsys.readouterr().err
            assert launch([str(first), "0"], log, first) is True
            interrupted = subprocess.run(
                [sys.executable, "-c", _INTERRUPTED_WAIT, str(lock)],
                capture_output=True,
                text=True,
                timeout=60,
                env=source_pinned_env(),
            )
            assert interrupted.stdout == "True\n", interrupted.stderr
        with (first.parents[1] / "Info.plist").open("wb") as plist:
            plistlib.dump({"CFBundleVersion": "1.1", "CFBundleShortVersionString": "1.1"}, plist)
        children.append(subprocess.Popen(child, env=source_pinned_env()))
        assert wait_for(lambda: _bundle_pids(bundle) == [children[0].pid], 60)
        assert standalone_app.macos_bundle_browser(bundle, first) == clone, "a stale clone started"
        running = _clone_state(clone)
        with exclusive_file_lock(lock, blocking=False) as free:
            assert free, "the browser inherited the lock of its launch"
        for chosen, browser in ((replaced, other), (clone, _browser_bundle(tmp_path, "2"))):
            assert launch([str(chosen), "60"], log, browser) is None
            assert "no longer" in capsys.readouterr().err
        children.append(subprocess.Popen([*child, "stopped"], env=source_pinned_env()))
        _wait_stopped(children[1])
        with exclusive_file_lock(lock, blocking=False) as free:
            assert not free, "a launch does not keep the writers out"
        with pytest.raises(TimeoutError, match="still locked"):
            standalone_app.uninstall_launcher(home=tmp_path, system="Darwin")
        if os.geteuid():  # unreadable (not to root): a writer may hold it, nothing is started
            lock.chmod(0)
            assert launch([str(clone), "300"], log, first) is None
            assert "Permission denied" in capsys.readouterr().err
        for mode in (0o400, 0o600):  # read-only: locked like any other
            lock.chmod(mode)
            assert launch([str(clone), "300"], log, first) is True, "waited for another launch"
        (tmp_path / "link").symlink_to(clone)  # a browser path that only resolves into the bundle
        assert launch([str(tmp_path / "link"), "0"], log, tmp_path / "link") is True
        assert capsys.readouterr().err == "" and _clone_state(clone) == running
        refused = subprocess.run(
            [sys.executable, "-c", _REFUSED_LOCK + _LAUNCH_WITHOUT_FLOCK, *child[3:]],
            capture_output=True,
            text=True,
            timeout=60,
            env=source_pinned_env(),
        )
        if refused.returncode != 77:  # 77: no seccomp filter to be had on this host
            assert refused.stdout == "True []\n", refused.stderr
        assert launch([str(replaced), "60"], log, replaced) is None  # $KISS_APP_BROWSER named it
        assert "no longer" in capsys.readouterr().err
        ran = [standalone_app.macos_bundle_processes(b.parents[2]) for b in (clone, first, other)]
        assert len(ran[0] or []) == 3 and ran[1:] == [[], []], "not three windows, all the clone's"
    finally:
        try:
            _end_windows_under(tmp_path)
        finally:
            for started in children:
                started.kill()
                started.wait(10)


def test_uninstall_removes_the_bundle_as_a_writer_replaces_it(tmp_path: Path) -> None:
    """``uninstall_launcher`` leaves a bundle a window runs from and takes the writers' lock.

    It deleted the clone under the window, and next to a launch (the
    stopped one above) or another uninstall.  Of two at once, the second
    waits while the first lists the processes, and finds nothing left.
    """
    apps = tmp_path / "Applications"
    bundle = apps / f"{BRAND['product_name']}.app"
    icon, exe, state = tmp_path / "icon.png", tmp_path / "kiss-app", tmp_path / "state"
    clone = standalone_app.write_macos_launcher(
        apps, BRAND, icon, exe, state, _browser_bundle(tmp_path, "1")
    )
    assert clone is not None
    steps = _Steps()
    results: dict[str, Path | None] = {}

    def uninstall(name: str, hook: Callable[[FrameType, str, object], None]) -> None:
        sys.setprofile(hook)
        results[name] = standalone_app.uninstall_launcher(home=tmp_path, system="Darwin")

    window, inode = _start_window(clone)
    try:
        assert wait_for(lambda: standalone_app.macos_bundle_in_use(bundle) is True)
        with pytest.raises(OSError, match="in use"):
            standalone_app.uninstall_launcher(home=tmp_path, system="Darwin")
        assert window.poll() is None and clone.stat().st_ino == inode
    finally:
        window.kill()
        window.wait(10)
    assert wait_for(lambda: standalone_app.macos_bundle_in_use(bundle) is False)
    first = threading.Thread(target=uninstall, args=("first", steps.writer))
    second = threading.Thread(target=uninstall, args=("second", steps.launcher))
    try:
        first.start()
        assert steps.listed.wait(60), "the first uninstall never listed the processes"
        second.start()
        assert steps.reached.wait(60), "the second uninstall did not wait for the lock"
    finally:
        steps.resume.set()
        _join_all([first, second], 60)
    assert results == {"first": bundle, "second": None} and not bundle.exists()


def test_a_popup_that_connected_again_gets_the_sweeps_whole_count(
    bin_dir: Path, tmp_path: Path
) -> None:
    """Sweeps from before the popup last connected do not count against its browser.

    The browser (a copy of ``sleep`` in a bundle; the ``osascript`` stub
    counts no window on screen, as for a minimized popup) is quit by the
    third sweep in a row.  Two strikes, then the popup connects and its
    connection drops: the next sweep quit the browser.  Nor may a sweep
    quit it whose look at the processes spanned such a connection (it
    is held, by a profile hook, where ``windowless_app_pid`` returns).
    """
    _stub(bin_dir, "osascript", "echo 0\n")
    exe = tmp_path / "Brand.app" / "Contents" / "MacOS" / "Chromium"
    exe.parent.mkdir(parents=True)
    _copy_sleep(exe)
    sweep = functools.partial(standalone_app.sweep_windowless_app, exe.parents[2])
    looked, reconnected = threading.Event(), threading.Event()
    swept: list[bool] = []

    def reconnect() -> None:
        assert standalone_app.app_window_event("open")
        assert standalone_app.app_window_event("dropped")

    def held_sweep() -> None:
        sys.setprofile(hold_after_the_look)
        swept.append(sweep())

    def hold_after_the_look(frame: FrameType, event: str, arg: object) -> None:
        if event == "return" and frame.f_code is standalone_app.windowless_app_pid.__code__:
            looked.set()
            reconnected.wait(60)

    with contextlib.ExitStack() as cleanup:
        window, _ = _start_window(exe)
        cleanup.callback(window.wait, 10)
        cleanup.callback(window.kill)
        held = _hold_profile(window.pid)
        cleanup.callback(held.unlink, missing_ok=True)
        assert wait_for(lambda: standalone_app.macos_bundle_pid(exe.parents[2]) == window.pid)
        swept += [sweep(), sweep()]
        reconnect()
        swept += [sweep(), sweep()]
        assert swept == [False] * 4 and window.poll() is None, "strikes from before counted"
        sweeper = threading.Thread(target=held_sweep)
        sweeper.start()
        try:
            assert looked.wait(60), "the third sweep never looked at the processes"
            reconnect()
        finally:
            reconnected.set()
            sweeper.join(60)
        assert not sweeper.is_alive(), "the held sweep never ended"
        assert swept == [False] * 5 and window.poll() is None, "a sweep spanning a connection quit"
        assert [sweep(), sweep(), sweep()] == [False, False, True]
        assert window.wait(10) == -signal.SIGTERM and not sweep()


def _bundle_pids(bundle: Path) -> list[int]:
    """The pids of the browsers running from *bundle*, whatever profile each holds."""
    prefix = f"{bundle / 'Contents' / 'MacOS'}/"
    processes = standalone_app.macos_bundle_processes(bundle) or []
    return [pid for pid, command in processes if command.startswith(prefix)]


# The stand-in browser of the sweep test below: ``sh`` that ``ps`` lists as
# the bundle's browser on the app's profile.  It marks the file $READY once
# its trap is set; SIGUSR1 makes it exec ``sleep``, so the same pid then
# lists another command line.  It ends by itself within about a minute.
_EXEC_ON_USR1 = (
    "trap 'exec sleep 60' USR1; : > \"$READY\"; i=0\n"
    "while [ $i -lt 600 ]; do sleep 0.1; i=$((i+1)); done\n"
)


def _start_bundle_browser(
    bundle: Path, ready: Path, cleanup: contextlib.ExitStack
) -> subprocess.Popen[bytes]:
    """Start the stand-in browser of *bundle*; it is killed and reaped by *cleanup*."""
    argv0, *options = _app_browser_command(bundle / "Contents" / "MacOS" / "Chromium").split(" ")
    process = subprocess.Popen(
        [argv0, "-c", _EXEC_ON_USR1, *options],
        executable="/bin/sh",
        env={**os.environ, "READY": str(ready)},
    )
    cleanup.callback(process.wait, 10)
    cleanup.callback(process.kill)
    assert wait_for(ready.exists), "the stand-in browser never set its trap"
    return process


def test_a_sweep_quits_this_homes_browser_only_and_only_while_it_is_the_one_listed(
    bin_dir: Path, tmp_path: Path
) -> None:
    """The browser of another home's app is not a sweep's to quit, nor a pid that changed hands.

    Two daemons (two homes, a benchmark's next to the user's) share the
    brand bundle.  The browser of the other one's app, minimized, has no
    window on screen and no popup connected here: the third sweep quit
    it.  Then this home's browser becomes another program as its
    windows are looked up (the ``osascript`` stub makes the real
    process exec ``sleep``, and the real ``ps`` lists it so): the
    process at that pid is no browser and must get no SIGTERM.
    """
    bundle = tmp_path / "Brand.app"
    _stub(bin_dir, "osascript", "echo 0\n")
    sweep = functools.partial(standalone_app.sweep_windowless_app, bundle)
    with contextlib.ExitStack() as cleanup:
        process = _start_bundle_browser(bundle, tmp_path / "ready-1", cleanup)
        held = _hold_profile(os.getpid())  # the app's profile: another browser's, or nobody's
        cleanup.callback(held.unlink, missing_ok=True)  # the later holds are this same link
        assert [sweep() for _ in range(4)] == [False] * 4, "the other home's browser was quit"
        _hold_profile(process.pid)
        assert [sweep(), sweep()] == [False, False]
        listed = f"ps -ww -o command= -p {process.pid} | grep -q /Contents/MacOS/"
        _stub(
            bin_dir, "osascript",
            f"if {listed}; then kill -USR1 {process.pid}; fi\n"
            f"i=0; while {listed} && [ $i -lt 200 ]; do sleep 0.05; i=$((i+1)); done\n"
            "echo 0\n",
        )
        assert not sweep() and process.poll() is None, "a pid that changed hands was signalled"
        assert standalone_app.macos_bundle_processes(bundle) == [], "the exec was not observed"
        _stub(bin_dir, "osascript", "echo 0\n")
        browser = _start_bundle_browser(bundle, tmp_path / "ready-2", cleanup)
        _hold_profile(browser.pid)
        assert [sweep(), sweep(), sweep()] == [False, False, True]
        assert browser.wait(10) == -signal.SIGTERM
        assert process.poll() is None, "the program that took the pid over was signalled"


def test_a_sweep_whose_probes_are_slow_runs_out_of_time_and_counts_no_strike(
    bin_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The probes of one sweep share one deadline: a sweep out of time could not tell.

    The watchdog waits for the sweep before the tick whose ping every
    idle page needs.  Each probe had the whole timeout to itself, five
    of them in a row: here two that take most of it each, so that the
    second runs out of the sweep's time.  Such a sweep counts no strike
    (the browser was quit by the third); with probes that answer at
    once the third sweep quits it as before.
    """
    monkeypatch.setattr(standalone_app, "PROBE_TIMEOUT_SECS", 1.0)
    bundle = tmp_path / "Brand.app"
    sweep = functools.partial(standalone_app.sweep_windowless_app, bundle)
    with contextlib.ExitStack() as cleanup:
        process = subprocess.Popen(["sleep", "60"])
        cleanup.callback(process.wait, 10)
        cleanup.callback(process.kill)
        command = _app_browser_command(bundle / "Contents" / "MacOS" / "Chromium")
        listed = f'echo "{process.pid} {command}"\n'
        # The sleeps hold neither pipe of their stub: one killed at the deadline is over at once.
        _stub(bin_dir, "ps", "sleep 0.7 >/dev/null 2>&1\n" + listed)
        _stub(bin_dir, "osascript", "sleep 0.7 >/dev/null 2>&1\necho 0\n")
        held = _hold_profile(process.pid)
        cleanup.callback(held.unlink, missing_ok=True)
        assert [sweep() for _ in range(4)] == [False] * 4 and process.poll() is None
        _stub(bin_dir, "ps", listed)
        _stub(bin_dir, "osascript", "echo 0\n")
        assert [sweep(), sweep(), sweep()] == [False, False, True]
        assert process.wait(10) == -signal.SIGTERM


def test_a_launch_starts_nothing_behind_a_lock_it_cannot_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A lock file that is there and cannot be opened may be a writer's: nothing is started.

    Writer B has listed the processes under its lock when the lock file
    becomes unreadable.  Launch A took the failed open for "no lock to
    be had" and started the clone B was about to delete.
    """
    if os.geteuid() == 0:  # root opens a file of mode 000: no open fails without a test double
        pytest.skip("root can open any file")
    apps = tmp_path / "Applications"
    lock = apps / f".{BRAND['product_name']}.app.lock"
    icon, exe, state = tmp_path / "icon.png", tmp_path / "kiss-app", tmp_path / "state"
    first, other = _browser_bundle(tmp_path, "1"), _browser_bundle(tmp_path, "2")
    clone = standalone_app.write_macos_launcher(apps, BRAND, icon, exe, state, first)
    assert clone is not None
    monkeypatch.setenv("KISS_APP_BROWSER", str(clone))
    steps = _Steps()
    writer = threading.Thread(
        target=_profiled,
        args=(
            steps.writer,
            standalone_app.write_macos_launcher,
            apps,
            BRAND,
            icon,
            exe,
            state,
            other,
        ),
    )
    try:
        writer.start()
        assert steps.listed.wait(60), "writer B never listed the processes"
        lock.chmod(0)
        started = _profiled(
            steps.launcher, standalone_app.launch_app,
            [str(clone), "60"], tmp_path / "kiss-app.log", clone, foreground=False, home=tmp_path,
        )
        assert started is None and steps.started is None, "a clone was started under a writer"
        assert "Permission denied" in capsys.readouterr().err
    finally:
        lock.chmod(0o600)
        steps.resume.set()
        _join_all([writer], 180)
        _end_windows_under(tmp_path)
    # A lock file nobody can make is no writer's either: that launch goes ahead unlocked.
    apps.chmod(0o500)
    try:
        assert standalone_app._lock_shared(apps / ".never-made.lock") is None
    finally:
        apps.chmod(0o700)


def _profiled(hook: Callable[[FrameType, str, object], None], fn: Callable[..., Any], *args: Any,
              **kwargs: Any) -> Any:
    """Call *fn* with the ``sys.setprofile`` *hook* of this thread set for the call."""
    previous = sys.getprofile()
    sys.setprofile(hook)
    try:
        return fn(*args, **kwargs)
    finally:
        sys.setprofile(previous)


def _tabs_of(path: Path) -> object:
    return TabRegistry(path).snapshot()


def _picker_of(local_state: Path) -> object:
    return standalone_app.disable_profile_picker(local_state.parent)


def _window_grant_of(preferences: Path) -> object:
    profile = preferences.parent
    return standalone_app.allow_window_management(profile.parent, profile.name, "http://127.0.0.1:1")


def _launch_logging_to(log: Path) -> object:
    return standalone_app.launch(["/bin/true"], log, foreground=False)


@pytest.mark.parametrize(
    ("name", "probe", "expected"),
    [
        ("remote-url.json", standalone_app.read_loopback_url, None),
        (
            "url-wait.json",
            functools.partial(standalone_app.wait_for_url, url=None, timeout=0),
            None,
        ),
        ("tabs.json", _tabs_of, []),
        ("Local State", _picker_of, False),
        ("Preferences", _window_grant_of, False),
        ("Info.plist", standalone_app.read_plist, None),
        ("kiss-app.log", _launch_logging_to, OSError),
        (".app.lock", standalone_app._lock_shared, OSError),
    ],
)
def test_a_named_pipe_at_a_startup_file_is_not_waited_on(
    name: str, probe: Callable[[Path], object], expected: object, tmp_path: Path
) -> None:
    """A pipe with no other end, where the app or the daemon opens a file as it starts, is refused.

    A plain open of it never returned: ``kiss-app`` and the daemon's
    start waited for good, before any of their deadlines began.
    """
    fifo = tmp_path / name
    os.mkfifo(fifo)
    outcome: list[object] = []

    def run() -> None:
        try:
            outcome.append(probe(fifo))
        except OSError:
            outcome.append(OSError)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(10)
    try:
        assert outcome == [expected], "the open waited for the pipe's other end"
    finally:
        for flags in (os.O_WRONLY, os.O_RDONLY):  # the other end: an open that waited returns
            with contextlib.suppress(OSError):
                os.close(os.open(fifo, flags | os.O_NONBLOCK))
        thread.join(10)


def test_the_wait_for_the_url_file_ends_at_its_deadline(tmp_path: Path) -> None:
    """A short wait for a missing ``remote-url.json`` is not rounded up to the half-second poll."""
    began = time.monotonic()
    assert standalone_app.wait_for_url(tmp_path / "remote-url.json", None, 0.01) is None
    assert time.monotonic() - began < 0.4


@pytest.mark.parametrize("running", [True, False])
def test_the_picker_switch_is_not_written_over_a_browsers_newer_state(
    running: bool, tmp_path: Path
) -> None:
    """A ``Local State`` a browser wrote after it was read here is not replaced with the old one.

    The browser of another launcher starts (and, not *running*, has
    exited again) between the read and the write: the state it wrote
    was lost to the copy read before it, the picker switched off in it.
    """
    local_state = tmp_path / "Local State"
    local_state.write_text(json.dumps({"profile": {"generation": 0}}), encoding="utf-8")
    newer = json.dumps({"profile": {"generation": 1}})

    def browser_starts(frame: FrameType, event: str, arg: object) -> None:
        if event == "return" and frame.f_code is json.loads.__code__:
            sys.setprofile(None)
            local_state.write_text(newer, encoding="utf-8")
            if running:
                os.symlink(f"host-{os.getpid()}", tmp_path / "SingletonLock")

    assert not _profiled(browser_starts, standalone_app.disable_profile_picker, tmp_path)
    assert local_state.read_text(encoding="utf-8") == newer
    (tmp_path / "SingletonLock").unlink(missing_ok=True)
    assert standalone_app.disable_profile_picker(tmp_path), "an idle profile keeps its picker"
    assert json.loads(local_state.read_text(encoding="utf-8"))["profile"] == {
        "generation": 1, "show_picker_on_startup": False,
    }


@pytest.mark.parametrize("system", ["Darwin", "Linux", "Windows"])
def test_an_uninstall_that_another_one_beat_finds_no_launcher(system: str, tmp_path: Path) -> None:
    """The launcher another uninstall removes as this one looks at it did not exist.

    The other uninstall ends right after this one saw the launcher: it
    then took the vanished bundle for a file and failed on its unlink.
    """
    path = standalone_app.launcher_path(BRAND, tmp_path, system)
    assert path is not None
    path.parent.mkdir(parents=True)
    if system == "Darwin":
        path.mkdir()
    else:
        path.write_text("launcher", encoding="utf-8")

    def other_uninstall(frame: FrameType, event: str, arg: object) -> None:
        if event == "return" and frame.f_code is Path.exists.__code__ and arg is True:
            sys.setprofile(None)
            assert standalone_app.uninstall_launcher(BRAND, tmp_path, system) == path

    removed = _profiled(other_uninstall, standalone_app.uninstall_launcher, BRAND, tmp_path, system)
    # The bundle is looked at before its lock is taken; a file is just unlinked.
    assert removed == (None if system == "Darwin" else path)
    assert not path.exists()
    assert standalone_app.uninstall_launcher(BRAND, tmp_path, system) is None


def test_a_writer_stamps_the_clone_with_the_browser_it_finds_under_its_lock(tmp_path: Path) -> None:
    """The clone's plist carries the version of the browser as it is under the writer's lock.

    The browser is updated and writer B clones the update while writer
    A waits for the lock, the browser's plist read before: A found B's
    clone current and stamped it with the old version, and the next
    launch took the clone for stale.
    """
    apps = tmp_path / "Applications"
    icon, exe, state = tmp_path / "icon.png", tmp_path / "kiss-app", tmp_path / "state"
    browser = _browser_bundle(tmp_path, "1")
    write = functools.partial(
        standalone_app.write_macos_launcher, apps, BRAND, icon, exe, state, browser
    )
    assert write() is not None

    def update_and_clone(frame: FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is inspect.unwrap(exclusive_file_lock).__code__:
            sys.setprofile(None)
            _update_browser(browser)
            assert write() is not None

    clone = _profiled(update_and_clone, write)
    assert clone is not None and _clone_state(clone)[1] == ["helper-v2"]
    bundle = apps / f"{BRAND['product_name']}.app"
    assert standalone_app.macos_bundle_browser(bundle, browser) == clone, "stamped as the old one"


def _update_browser(browser: Path) -> None:
    """Update the bundle of *browser* from version 1 to 2: its helper and its plist."""
    contents = browser.parents[1]
    (contents / "Frameworks" / "helper-v1").rename(contents / "Frameworks" / "helper-v2")
    with (contents / "Info.plist").open("wb") as f:
        plistlib.dump({"CFBundleVersion": "2", "CFBundleShortVersionString": "2"}, f)


def test_a_browser_updated_while_it_is_copied_leaves_no_mixed_clone(tmp_path: Path) -> None:
    """The browser is updated between the two copies of a clone: that clone is not published.

    The helpers were the old version's and the plist stamped the old
    version on them, next to whatever executable the second copy found
    (V7-R6): the launch started that mix.  The bundle is the launcher
    alone instead, and the next writer clones the update.
    """
    apps = tmp_path / "Applications"
    icon, exe, state = tmp_path / "icon.png", tmp_path / "kiss-app", tmp_path / "state"
    browser = _browser_bundle(tmp_path, "1")
    write = functools.partial(
        standalone_app.write_macos_launcher, apps, BRAND, icon, exe, state, browser
    )

    def update_after_the_first_copy(frame: FrameType, event: str, arg: object) -> None:
        if event == "return" and frame.f_code is standalone_app.run_process_group.__code__:
            sys.setprofile(None)
            _update_browser(browser)

    assert _profiled(update_after_the_first_copy, write) is None
    bundle = apps / f"{BRAND['product_name']}.app"
    assert (bundle / "Contents" / "MacOS" / "launcher").is_file()
    assert not (bundle / "Contents" / "Frameworks").exists()
    assert not (bundle / "Contents" / "MacOS" / browser.name).exists()
    clone = write()
    assert clone is not None and _clone_state(clone)[1] == ["helper-v2"]
    assert standalone_app.macos_bundle_browser(bundle, browser) == clone


def test_a_helper_rewritten_deep_in_frameworks_during_the_copy_leaves_no_mixed_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An updater has rewritten one of two helpers when the browser is copied: no clone is kept.

    Nothing at the top of ``Frameworks`` changes then, nor the plist
    and the executable, which the updater comes to last (V7-RR6): the
    clone was published with one helper of each version, stamped as the
    old one.  A tree that cannot be compared whole (a folder that
    cannot be listed, more entries than are compared) tells nothing,
    so its copy is not kept either.
    """
    apps = tmp_path / "Applications"
    icon, exe, state = tmp_path / "icon.png", tmp_path / "kiss-app", tmp_path / "state"
    browser = _browser_bundle(tmp_path, "1")
    versions = browser.parents[1] / "Frameworks" / "Chromium Framework.framework" / "Versions"
    (versions / "1").mkdir(parents=True)
    (versions / "Current").symlink_to("1")
    for helper in ("first", "second"):
        (versions / "1" / helper).write_text("version 1")
    write = functools.partial(
        standalone_app.write_macos_launcher, apps, BRAND, icon, exe, state, browser
    )

    def rewrite_the_second_helper(frame: FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is standalone_app.clone_macos_browser.__code__:
            sys.setprofile(None)
            (versions / "1" / "second").write_text("version 2, the updater's")

    assert _profiled(rewrite_the_second_helper, write) is None
    bundle = apps / f"{BRAND['product_name']}.app"
    assert (bundle / "Contents" / "MacOS" / "launcher").is_file()
    assert not (bundle / "Contents" / "Frameworks").exists()
    clone = write()  # the update is over: the next writer clones it
    assert clone is not None
    cloned = clone.parents[1] / "Frameworks" / "Chromium Framework.framework" / "Versions"
    assert (cloned / "Current" / "second").read_text() == "version 2, the updater's"
    assert os.readlink(cloned / "Current") == "1"

    source = browser.parents[2]
    assert standalone_app.macos_browser_state(browser, source) is not None
    if os.geteuid():  # root lists any folder
        (versions / "closed").mkdir(mode=0)
        assert standalone_app.macos_browser_state(browser, source) is None
        (versions / "closed").rmdir()
    monkeypatch.setattr(standalone_app, "CLONE_TREE_ENTRIES", 3)
    assert standalone_app.macos_browser_state(browser, source) is None


_SECOND_LAUNCH = """
import sys
from pathlib import Path
from kiss.server import standalone_app
profile = Path(sys.argv[1])
def contended(frame, event, arg):  # its first try at the launch lock failed: it waits now
    if event == "return" and frame.f_code.co_name == "lock_exclusive" and not arg:
        sys.setprofile(None)
        profile.with_name("contended").touch()
sys.setprofile(contended)
prepared = standalone_app.prepare_profile(profile, False, *map(float, sys.argv[2:])) is not None
# Its browser starts: it writes the state it goes on from.
(profile / "Local State").write_text('{"profile": {"generation": 1}}', encoding="utf-8")
print("started", prepared, flush=True)
"""


@pytest.mark.timeout(120)
def test_no_browser_starts_between_the_last_look_at_the_picker_switch_and_its_write(
    tmp_path: Path,
) -> None:
    """A second launch waits for the first one's write, so its browser's state is not replaced.

    The first launch has looked at ``Local State`` a last time and is
    about to write it when a second one comes (V7-R5).  Nothing kept
    that one from starting its browser there and then, whose state the
    first launch then replaced with the copy it had read.
    """
    profile = tmp_path / "profile"
    profile.mkdir()
    local_state = profile / "Local State"
    local_state.write_text(json.dumps({"profile": {"generation": 0}}), encoding="utf-8")
    launches: list[subprocess.Popen[str]] = []
    outputs: list[str] = []

    def second_launch(frame: FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is standalone_app.atomic_write_text.__code__:
            sys.setprofile(None)
            launches.append(subprocess.Popen(
                [sys.executable, "-c", _SECOND_LAUNCH, str(profile)],
                stdout=subprocess.PIPE,
                text=True,
                env=source_pinned_env(),
            ))
            # It has tried this launch's lock, and waits for it (ten seconds) instead of starting.
            assert wait_for(contended.exists, 60), "the second launch never tried the lock"
            assert launches[0].poll() is None, "the second launch did not wait for the lock"

    contended = tmp_path / "contended"
    lock = None
    try:
        lock = _profiled(second_launch, standalone_app.prepare_profile, profile, False)
        assert lock is not None and not os.get_inheritable(lock)
        assert json.loads(local_state.read_text(encoding="utf-8"))["profile"] == {
            "generation": 0, "show_picker_on_startup": False,
        }
    finally:
        if lock is not None:
            os.close(lock)  # this launch's browser has started
        for launched in launches:
            try:
                outputs.append(launched.communicate(timeout=60)[0])
            finally:
                if launched.poll() is None:
                    launched.kill()
                    launched.communicate(timeout=10)
    assert outputs == ["started True\n"]
    assert json.loads(local_state.read_text(encoding="utf-8"))["profile"] == {"generation": 1}
    # A browser on the profile: nothing is prepared, and nothing waited for.
    held = profile / "SingletonLock"
    held.symlink_to(f"host-{os.getpid()}")
    began = time.monotonic()
    assert standalone_app.prepare_profile(profile, True) is None
    assert time.monotonic() - began < 5
    held.unlink()
    # The browser a launch in the foreground becomes keeps the lock: it is inherited.
    lock = standalone_app.prepare_profile(profile, True)
    try:
        assert lock is not None and os.get_inheritable(lock)
        assert standalone_app.prepare_profile(profile, False, timeout=0.2) is None, "held here"
    finally:
        if lock is not None:
            os.close(lock)


def test_a_write_that_stalls_leaves_the_state_of_a_browser_started_meanwhile(
    tmp_path: Path,
) -> None:
    """A second launch that gave up on the lock started its browser: its state is not replaced.

    The first launch looked at the file and the directory a last time
    before it wrote the new file out (V7-RR5): a write that took longer
    than the second launch waits for the lock ended in a rename over
    what that one's browser had written meanwhile.
    """
    profile = tmp_path / "profile"
    profile.mkdir()
    local_state = profile / "Local State"
    local_state.write_text(json.dumps({"profile": {"generation": 0}}), encoding="utf-8")
    started: list[str] = []

    def second_launch(frame: FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is utils._write_staged.__code__:
            sys.setprofile(None)
            started.append(subprocess.run(
                [sys.executable, "-c", _SECOND_LAUNCH, str(profile), "0.2"],
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
                env=source_pinned_env(),
            ).stdout)

    lock = _profiled(second_launch, standalone_app.prepare_profile, profile, False)
    assert lock is not None, "the first launch starts its browser all the same"
    os.close(lock)
    assert started == ["started False\n"]
    assert json.loads(local_state.read_text(encoding="utf-8"))["profile"] == {"generation": 1}
    assert os.listdir(profile) == ["Local State"], "the file written out is removed"
    assert (tmp_path / "contended").exists(), "the second launch never tried the lock"


_REFUSED_LOCK = """
import ctypes, errno, platform, struct, sys
# A seccomp filter of this process: flock(2) fails with ENOLCK, as on a mount without locks.
flock = {"x86_64": 73, "aarch64": 32}.get(platform.machine())  # the system call's number
if sys.platform != "linux" or flock is None:
    sys.exit(77)
code = [
    (0x20, 0, 0, 0),  # load the number of the system call
    (0x15, 0, 1, flock),  # flock: the next step; any other: the one after it
    (0x06, 0, 0, 0x50000 | errno.ENOLCK),  # fail with ENOLCK
    (0x06, 0, 0, 0x7FFF0000),  # allow
]
steps = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *step) for step in code))
program = struct.pack("HP", len(code), ctypes.addressof(steps))
libc = ctypes.CDLL(None)
# PR_SET_NO_NEW_PRIVS, which lets an unprivileged process PR_SET_SECCOMP its filter.
if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, program, 0, 0):
    sys.exit(77)
"""


def test_a_launch_whose_lock_the_system_refuses_starts_its_browser_unprepared(
    tmp_path: Path,
) -> None:
    """A profile on a file system without locks: nothing is prepared, the browser starts.

    The refusal (``ENOLCK``: no lock to be had, not one another launch
    holds) went up through ``main()``, so ``kiss-app`` ended in a
    traceback and started nothing (P196-2).
    """
    profile = tmp_path / "profile"
    profile.mkdir()
    launch = subprocess.run(
        [sys.executable, "-c", _REFUSED_LOCK + _SECOND_LAUNCH, str(profile)],
        capture_output=True,
        text=True,
        timeout=60,
        env=source_pinned_env(),
    )
    if launch.returncode == 77:
        pytest.skip("no seccomp filter to be had here")
    assert (launch.returncode, launch.stdout) == (0, "started False\n"), launch.stderr


def test_a_browser_on_another_homes_profile_is_not_this_homes(tmp_path: Path) -> None:
    """A browser that does not name the app's profile is not the app's, whatever the link says.

    A browser that crashed leaves its pid in the profile's link, and
    the pid went to the browser another home started from the shared
    bundle (V7-R7): alive, from the bundle, it was taken for this
    home's and quit once it had no window here.  So was one that names
    no profile, and one whose profile is in a folder named like this
    home's profile and more, which ``ps`` runs together with the next
    argument (V7-RR7).  The processes are real ones, listed by the
    real ``ps``.
    """
    bundle = tmp_path / "Brand.app"
    browser = bundle / "Contents" / "MacOS" / "Chromium"
    browser.parent.mkdir(parents=True)
    browser.symlink_to(os.path.realpath(sys.executable))
    this = standalone_app.machine_home() / standalone_app.PROFILE_DIR_NAME
    named = {
        "other": [f"--user-data-dir={tmp_path / 'other-home' / standalone_app.PROFILE_DIR_NAME}"],
        "under": [f"--user-data-dir={this} backup/{standalone_app.PROFILE_DIR_NAME}", "--class=x"],
        "none": [],
        "this": [f"--user-data-dir={this}"],
    }
    with contextlib.ExitStack() as cleanup:
        browsers: dict[str, subprocess.Popen[bytes]] = {}
        for home, profile in named.items():
            process = subprocess.Popen(
                [str(browser), "-c", "import time; time.sleep(120)", *profile]
            )
            cleanup.callback(process.wait, 10)
            cleanup.callback(process.kill)
            browsers[home] = process
        held = _hold_profile(browsers["other"].pid)
        cleanup.callback(held.unlink, missing_ok=True)  # every later hold is this same link
        deadline = time.monotonic() + 30
        while len(standalone_app.macos_bundle_processes(bundle) or []) < len(browsers):
            assert time.monotonic() < deadline, "the browsers never showed in the listing"
            time.sleep(0.05)
        for home in ("other", "under", "none"):
            held = _hold_profile(browsers[home].pid)
            assert standalone_app.macos_bundle_pid(bundle) is None, home
        held = _hold_profile(browsers["this"].pid)
        assert standalone_app.macos_bundle_pid(bundle) == browsers["this"].pid


def test_uninstall_empties_no_folder_at_a_file_launchers_path(tmp_path: Path) -> None:
    """A folder where the ``.desktop`` file goes is not the installer's: it is refused, whole."""
    path = standalone_app.linux_launcher_path(tmp_path)
    path.mkdir(parents=True)
    (path / "kept").write_text("x", encoding="utf-8")
    with pytest.raises(OSError):
        standalone_app.uninstall_launcher(BRAND, tmp_path, "Linux")
    assert (path / "kept").exists()
