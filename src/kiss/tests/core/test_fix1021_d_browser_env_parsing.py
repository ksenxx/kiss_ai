# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``$BROWSER`` means the same thing to the hand-off and the browser tab (audit 2026-10-21, D-F3).

``BROWSER=firefox:chromium`` (the :mod:`webbrowser` list form) used to be
launched entry by entry by ``open_in_default_browser`` while
``default_browser_executable`` looked up a single executable called
``firefox:chromium``, found nothing and reported that no default browser
was configured.  Both now go through :func:`browser_commands_from_env`.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import uuid
from pathlib import Path

import pytest

from kiss.core import browser_handoff, default_browser
from kiss.tests.conftest import install_cli_script, wait_for

URL = "https://example.test/signin?a=1&b=2"

# A stand-in browser: records its arguments in $FIX1021_LAUNCH_LOG and
# exits 0.  It names this interpreter outright: the stand-ins sit alone
# on $PATH, where ``env`` would find no python3; install_cli_script turns
# this exact shebang into a /bin/sh launcher when the path holds a blank.
_RECORDING_BROWSER = f"""#!{sys.executable}
import json, os, sys
with open(os.environ.get("FIX1021_LAUNCH_LOG", os.devnull), "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
"""


@pytest.fixture()
def stand_ins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Put stand-in ``firefox`` and ``chromium`` executables alone on ``$PATH``."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("firefox", "chromium"):
        install_cli_script(bin_dir / name, _RECORDING_BROWSER)
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.delenv("KISS_BROWSER", raising=False)
    found = {name: shutil.which(name) for name in ("firefox", "chromium")}
    assert all(found.values()), found
    return {name: _resolved(exe) for name, exe in found.items()}


def _resolved(executable: str | None) -> str:
    """Canonical form of an executable path for comparison.

    ``shutil.which`` on Windows spells the extension as ``PATHEXT`` does
    (``firefox.CMD``); resolving restores the on-disk ``firefox.cmd``.
    """
    return str(Path(executable or "").resolve())


def _set_browser(monkeypatch: pytest.MonkeyPatch, *entries: str) -> None:
    monkeypatch.setenv("BROWSER", os.pathsep.join(entries))


def _recorded(log: Path) -> list[list[str]]:
    """The launches *log* holds so far (whole lines only; none without the file)."""
    text = log.read_text() if log.exists() else ""
    return [json.loads(line) for line in text.split("\n")[:-1]]


def _launches(log: Path) -> list[list[str]]:
    """Return the recorded launches once there is one (bounded wait; the log as is after it).

    The launcher returns when its grace period runs out, while a stand-in that a
    busy machine started slowly has yet to write its line.
    """
    wait_for(lambda: bool(_recorded(log)), timeout=10.0)
    return _recorded(log)


def test_list_form_is_one_command_per_entry(
    stand_ins: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_browser(monkeypatch, "firefox", "chromium --new-window %s")
    assert default_browser.browser_commands_from_env() == [
        ["firefox"],
        ["chromium", "--new-window", "%s"],
    ]
    assert browser_handoff._launch_commands(URL) == [
        ["firefox", URL],
        ["chromium", "--new-window", URL],
    ]
    # The browser tab resolves to the first entry, the one a hand-off launches first.
    assert _resolved(default_browser.default_browser_executable()) == stand_ins["firefox"]


def test_first_installed_entry_wins(
    stand_ins: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_browser(monkeypatch, "no-such-browser-fix1021", "chromium")
    assert browser_handoff._launch_commands(URL) == [
        ["no-such-browser-fix1021", URL],
        ["chromium", URL],
    ]
    assert _resolved(default_browser.default_browser_executable()) == stand_ins["chromium"]
    resolved = default_browser.resolve_browser()
    assert (_resolved(resolved.executable), resolved.is_default) == (stand_ins["chromium"], True)


def test_nothing_installed_is_no_default_not_a_platform_probe(
    stand_ins: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_browser(monkeypatch, "no-such-browser-fix1021")
    assert browser_handoff._launch_commands(URL) == [["no-such-browser-fix1021", URL]]
    assert default_browser.default_browser_executable() is None


def test_malformed_and_blank_entries_are_dropped(
    stand_ins: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_browser(monkeypatch, '"unbalanced', "", "  ", "chromium")
    assert default_browser.browser_commands_from_env() == [["chromium"]]
    assert browser_handoff._launch_commands(URL) == [["chromium", URL]]
    assert _resolved(default_browser.default_browser_executable()) == stand_ins["chromium"]
    _set_browser(monkeypatch, '"unbalanced')
    assert default_browser.browser_commands_from_env() == []
    assert browser_handoff._launch_commands(URL) == []


def test_public_open_path_launches_the_first_entry_that_starts(
    stand_ins: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``open_in_default_browser`` skips the missing entry and runs the next with the URL."""
    log = tmp_path / "launch-log"
    monkeypatch.setenv("FIX1021_LAUNCH_LOG", str(log))
    monkeypatch.setenv("KISS_HEADLESS", "0")
    # The full path (quoted: it may contain spaces) stands for the
    # executable itself, as Popen cannot run a Windows ``.cmd`` by name.
    _set_browser(monkeypatch, "no-such-browser-fix1021", f'"{shutil.which("chromium")}" %s')
    url = f"{URL}&attempt={uuid.uuid4()}"
    assert browser_handoff.open_in_default_browser(url) is True
    assert _launches(log) == [[url]]
    # The same page is not opened again while it counts as recent.
    assert browser_handoff.open_in_default_browser(url) is True
    assert len(log.read_text().splitlines()) == 1


def test_env_wrapper_is_skipped_for_the_executable(
    stand_ins: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_browser(monkeypatch, "env MOZ_X=1 firefox %s")
    assert browser_handoff._launch_commands(URL) == [["env", "MOZ_X=1", "firefox", URL]]
    assert _resolved(default_browser.default_browser_executable()) == stand_ins["firefox"]
    # ``env`` by any path is the wrapper, and its options are not the browser either.
    for wrapper in ("/usr/bin/env MOZ_X=1", "env -i -u DISPLAY", "env --unset DISPLAY -C /"):
        _set_browser(monkeypatch, f"{wrapper} firefox %s")
        found = default_browser.default_browser_executable()
        assert _resolved(found) == stand_ins["firefox"], wrapper


def test_a_bare_browser_name_is_the_one_popen_runs_not_a_file_of_the_cwd(
    stand_ins: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``BROWSER=firefox`` names the ``firefox`` that ``Popen`` runs; a path is taken as given.

    An executable file of that name in the daemon's working directory
    passed the file check and was returned as the bare name, which
    ``Popen`` then resolved through ``$PATH`` anyway: the file checked
    and the file run were different ones.
    """
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    install_cli_script(cwd / "firefox", _RECORDING_BROWSER)
    monkeypatch.chdir(cwd)
    _set_browser(monkeypatch, "firefox")
    found = default_browser._which("firefox")
    assert found == shutil.which("firefox"), "the file checked is not the file Popen runs"
    if sys.platform != "win32":  # Windows searches the working directory first
        assert _resolved(found) == stand_ins["firefox"]
    assert _resolved(default_browser.default_browser_executable()) == _resolved(found)
    # A path is checked as a path, ``~`` expanded; a missing one is nothing.  The file
    # found is the one Popen runs: on Windows the ``ff.cmd`` shim beside the script.
    home = tmp_path / "home"
    home.mkdir()
    ff = install_cli_script(home / "ff", _RECORDING_BROWSER)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    assert _resolved(default_browser._which("~/ff")) == _resolved(str(ff))
    assert default_browser._which(str(home / "missing")) is None
    # The file found is also the file launched: ``Popen`` expands no ``~`` and adds no
    # ``.cmd``, so the commands of ``$BROWSER`` name a path as the probe found it (on
    # Windows the shim, which the hand-off then runs as a batch file with the URL as one
    # argument), behind an ``env`` wrapper as well; a missing one keeps its expanded name.
    # No other word is a path of this parser's to expand.
    launched = default_browser._which("~/ff")
    if sys.platform != "win32":
        assert launched == os.path.expanduser("~/ff")
    _set_browser(monkeypatch, "~/ff %s", "env MOZ_X=1 ~/ff ~/kept", "~/missing")
    assert browser_handoff._launch_commands(URL) == [
        [launched, URL],
        ["env", "MOZ_X=1", launched, "~/kept", URL],
        [os.path.expanduser("~/missing"), URL],
    ]
    log = tmp_path / "launch-log"
    monkeypatch.setenv("FIX1021_LAUNCH_LOG", str(log))
    monkeypatch.setenv("KISS_HEADLESS", "0")
    url = f"{URL}&attempt={uuid.uuid4()}"
    assert _resolved(default_browser.default_browser_executable()) == _resolved(str(ff))
    assert browser_handoff.open_in_default_browser(url) is True
    assert _launches(log) == [[url]]


@pytest.mark.skipif(sys.platform == "win32", reason="an executable reached through symlinks")
def test_an_alias_of_a_chromium_browser_is_the_streamable_default(
    stand_ins: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A link named for no browser is the browser it leads to, launched by the link's path.

    Debian's ``x-www-browser`` links through ``/etc/alternatives`` to the
    browser the administrator chose.  Judged by its own name, a link to
    Chrome was reported as a browser without a DevTools protocol, and the
    browser tab opened another browser.
    """
    bin_dir = tmp_path / "bin"
    alternatives = tmp_path / "alternatives"
    alternatives.mkdir()
    (alternatives / "x-www-browser").symlink_to(bin_dir / "chromium")
    (bin_dir / "x-www-browser").symlink_to(alternatives / "x-www-browser")
    (bin_dir / "www-browser").symlink_to(bin_dir / "firefox")
    _set_browser(monkeypatch, "x-www-browser")
    assert default_browser.resolve_browser() == default_browser.ResolvedBrowser(
        "Chromium", str(bin_dir / "x-www-browser"), True
    )
    # A link to a browser without the protocol is still not streamed.
    _set_browser(monkeypatch, "www-browser")
    resolved = default_browser.resolve_browser()
    assert resolved.is_default is False
    assert resolved.note == (
        "The default browser (www-browser) has no DevTools protocol and cannot be streamed."
    )
