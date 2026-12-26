# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the SEA slash-command registry.

Covers the module in :mod:`kiss.agents.sorcar.sea_commands`:

* the registry precedence rule (bundled ``third_party_agents`` beats
  every user folder, SEAS.md folders lower in the file override
  higher ones, and every user folder beats the bundled ``seas``
  package);
* live-reload behaviour when ``~/.kiss/SEAS.md`` or a watched folder
  changes;
* the slash-command splitter that turns ``/xxx text`` into the SEA to
  run and its task text, and the ``settings()`` resolver the daemon
  and dispatcher read.

Every test isolates :mod:`kiss.agents.sorcar.sea_commands` via the
shared ``sea_registry`` fixture so a subscriber leaked from one test
cannot fire during another.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import local_endpoint, sea_commands, sea_settings
from kiss.core import config as config_module
from kiss.core.config import kiss_home
from kiss.core.locked import locked_call
from kiss.core.tool_interrupt import inject_async_exception
from kiss.core.utils import atomic_write_bytes
from kiss.tests.agents.sorcar.conftest import reset_sea_registry, write_sea
from kiss.tests.conftest import IS_WINDOWS, is_root, posix_only, wait_for
from kiss.tests.lock_injection import stop_as_it_takes_its_lock, stranded_threads
from kiss.tests.remote_daemon import RemoteDaemon, start_remote_daemon
from kiss.tests.server.pause import Pause, Pauses, on_thread

pytestmark = pytest.mark.usefixtures("sea_registry")


def _touch_sea(folder: Path, name: str) -> Path:
    """Create a stub SEA ``<name>/<name>_sea.py`` under *folder* and return it."""
    return write_sea(folder, name, "# stub SEA for tests\n")


def _write_seas_md(lines: list[str]) -> None:
    """Overwrite ``~/.kiss/SEAS.md`` with *lines* (one per row)."""
    home = kiss_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "SEAS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_bundled_third_party_commands_are_registered() -> None:
    """Every ``third_party_agents/<x>/<x>_sea.py`` is exposed as ``/<x>``.

    The registry MUST include at least the ``slack`` and ``gmail``
    commands — both bundled with the repo — and their resolved paths
    MUST point at the real files under
    ``src/kiss/agents/third_party_agents``.
    """
    commands = sea_commands.refresh_registry()
    assert "slack" in commands
    assert "gmail" in commands
    slack_path = sea_commands.get_command("slack")
    assert slack_path is not None
    assert slack_path.name == "slack_sea.py"
    assert slack_path.parent.name == "slack"
    assert slack_path.parents[1].name == "third_party_agents"


def test_seas_md_precedence_bottom_beats_top(tmp_path: Path) -> None:
    """The folder at the BOTTOM of ``SEAS.md`` overrides higher rows.

    Also verifies the *top-most* folder still contributes a command
    that neither the bottom folder nor the bundled third-party dir
    defines.
    """
    top = tmp_path / "top"
    bottom = tmp_path / "bottom"
    top_only = _touch_sea(top, "topcmd")
    _touch_sea(top, "shared")  # will lose to bottom
    bottom_only = _touch_sea(bottom, "botcmd")
    bottom_shared = _touch_sea(bottom, "shared")
    _write_seas_md([str(top), str(bottom)])
    commands = sea_commands.refresh_registry()
    assert "topcmd" in commands and "botcmd" in commands
    assert sea_commands.get_command("topcmd") == top_only.resolve()
    assert sea_commands.get_command("botcmd") == bottom_only.resolve()
    # Precedence check: shared name resolves to the BOTTOM folder.
    assert sea_commands.get_command("shared") == bottom_shared.resolve()


def test_third_party_dir_beats_seas_md(tmp_path: Path) -> None:
    """A bundled SEA name overrides any user folder that redefines it.

    Uses ``slack``, which the third-party dir ships.  A user-folder
    ``slack/slack_sea.py`` MUST be ignored so the daemon-installed agent
    always wins.
    """
    user = tmp_path / "override"
    _touch_sea(user, "slack")
    _write_seas_md([str(user)])
    sea_commands.refresh_registry()
    slack_path = sea_commands.get_command("slack")
    assert slack_path is not None
    assert slack_path.parents[1].name == "third_party_agents"


def test_seas_md_beats_bundled_seas_dir(tmp_path: Path) -> None:
    """The bundled ``seas/`` package has the LOWEST precedence.

    Without any ``SEAS.md`` entry ``/merge`` resolves to the bundled
    ``kiss/agents/seas/merge/merge_sea.py``.  Once a user folder listed in
    ``SEAS.md`` ships its own ``merge/merge_sea.py``, that copy MUST win.
    """
    _write_seas_md([])
    sea_commands.refresh_registry()
    bundled = sea_commands.get_command("merge")
    assert bundled is not None
    assert bundled.parent.name == "merge"
    assert bundled.parents[1].name == "seas"

    user = tmp_path / "override"
    user_merge = _touch_sea(user, "merge")
    _write_seas_md([str(user)])
    sea_commands.refresh_registry()
    assert sea_commands.get_command("merge") == user_merge.resolve()


def test_seas_md_ignores_blanks_comments_and_expands_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blank / ``#`` lines and env-var / ``~`` expansions must all work.

    Whitespace inside a path is preserved verbatim (no shell quoting
    required) — only a whitespace-preceded inline ``#`` starts a
    comment tail.
    """
    folder = tmp_path / "my seas"
    _touch_sea(folder, "envcmd")
    monkeypatch.setenv("SEA_TEST_ROOT", str(tmp_path))
    _write_seas_md([
        "# top comment",
        "",
        "$SEA_TEST_ROOT/my seas  # inline comment",
        "   ",
    ])
    sea_commands.refresh_registry()
    resolved = sea_commands.get_command("envcmd")
    assert resolved is not None
    assert resolved.resolve() == (folder / "envcmd" / "envcmd_sea.py").resolve()


def test_missing_folder_in_seas_md_is_silently_skipped(
    tmp_path: Path,
) -> None:
    """A stale SEAS.md entry must never crash the registry rebuild.

    Nor a line no path can be: one with a NUL byte (what a file cut
    short by a crash is filled with), in a folder or a ``~user`` name.
    """
    good = tmp_path / "good"
    _touch_sea(good, "livecmd")
    ghost = tmp_path / "does-not-exist"
    _write_seas_md([str(ghost), "\0\0\0", f"{tmp_path}/bad\0folder", "~bad\0user/seas", str(good)])
    commands = sea_commands.refresh_registry()
    assert "livecmd" in commands and "slack" in commands


def test_non_sea_files_are_ignored(tmp_path: Path) -> None:
    """Only ``<x>/<x>_sea.py`` folders surface; anything else never does.

    A loose ``xxx_sea.py`` at the top of the folder (the old flat
    layout), a folder whose script is not named after it, a plain file
    and a plain sub-folder are all skipped.  Also confirms that folder
    names producing an invalid command name — a name that contains
    characters outside ``[A-Za-z0-9_-]`` — are silently skipped,
    because the parser and the autocomplete both refuse them and
    surfacing them as commands would mean advertising a slash command
    the user cannot type.
    """
    folder = tmp_path / "seas"
    _touch_sea(folder, "public")
    (folder / "loose_sea.py").write_text("", encoding="utf-8")
    (folder / "notasea.py").write_text("", encoding="utf-8")
    (folder / "plaindir").mkdir()
    (folder / "wrongname").mkdir()
    (folder / "wrongname" / "other_sea.py").write_text("", encoding="utf-8")
    _touch_sea(folder, "foo.bar")
    _touch_sea(folder, "with space")
    if os.name == "posix":  # a name ending in a newline, which ``$`` would let through
        _touch_sea(folder, "newline\n")
    _write_seas_md([str(folder)])
    commands = sea_commands.refresh_registry()
    assert "newline\n" not in commands
    assert "public" in commands
    assert "loose" not in commands
    assert "notasea" not in commands
    assert "plaindir" not in commands
    assert "wrongname" not in commands
    assert "other" not in commands
    assert "foo.bar" not in commands
    assert "with space" not in commands


def test_private_underscore_prefixed_seas_are_included(tmp_path: Path) -> None:
    """Every ``<x>/<x>_sea.py`` in a watched folder becomes a command.

    ``_helper/_helper_sea.py`` IS a command ``/_helper`` — the
    underscore is a valid character for a command name.
    """
    folder = tmp_path / "seas"
    _touch_sea(folder, "_helper")
    _write_seas_md([str(folder)])
    commands = sea_commands.refresh_registry()
    assert "_helper" in commands


def test_slash_command_task_for_registered_command(tmp_path: Path) -> None:
    """``/<name> <text>`` is split into the trailing text and the SEA to run.

    The daemon runs the SEA directly on the trailing text (no
    ``run_agent`` directive is composed), so the task text comes back
    verbatim and the path is the registered file.
    """
    folder = tmp_path / "seas"
    sea_path = _touch_sea(folder, "myslack")
    _write_seas_md([str(folder)])
    sea_commands.refresh_registry()
    result = sea_commands.slash_command_task(
        '/myslack post "hi there" to #general',
    )
    assert result is not None
    task_text, resolved = result
    assert resolved == sea_path.resolve()
    assert task_text == 'post "hi there" to #general'
    assert "run_agent" not in task_text


def test_slash_command_task_is_none_for_unknown_command() -> None:
    """A slash prefix that does not match any SEA runs as an ordinary prompt."""
    sea_commands.refresh_registry()
    assert sea_commands.slash_command_task("/definitelynot hi") is None


def test_slash_command_task_is_none_without_trailing_text(tmp_path: Path) -> None:
    """``/xxx`` alone (no task text) and ``/xxx help`` are not SEA runs.

    A stock SEA passes the empty task through, so the bare command has
    no task to run; ``help`` is answered by
    :func:`sea_commands.help_text_if_command` instead.
    """
    folder = tmp_path / "seas"
    sea_path = _touch_sea(folder, "solo")
    sea_path.write_text(
        "from kiss.agents.seas.base.base_sea import BaseSea\n\nclass SoloSea(BaseSea):\n    pass\n",
        encoding="utf-8",
    )
    _write_seas_md([str(folder)])
    sea_commands.refresh_registry()
    assert sea_commands.slash_command_task("/solo") is None
    assert sea_commands.slash_command_task("/solo   ") is None
    assert sea_commands.slash_command_task("/solo help") is None
    assert sea_commands.slash_command_task("/solo HELP") is None
    assert sea_commands.slash_command_task("/solo help me") is not None


def test_slash_command_task_runs_bare_command_with_default_task(tmp_path: Path) -> None:
    """``/xxx`` alone runs a SEA whose ``prompt()`` gives the empty task text.

    The task text comes back empty (the daemon's ``apply_sea`` lets the
    SEA's ``prompt()`` supply the text); a broken SEA raises instead of
    silently running the bare command as an ordinary prompt.
    """
    folder = tmp_path / "seas"
    sea_path = _touch_sea(folder, "daily")
    sea_path.write_text(
        "from kiss.agents.seas.base.base_sea import BaseSea\n\nclass DailySea(BaseSea):\n"
        "    def prompt(self, task):\n        return task or 'do the daily chores'\n",
        encoding="utf-8",
    )
    broken = _touch_sea(folder, "broken")
    _write_seas_md([str(folder)])
    sea_commands.refresh_registry()
    assert sea_commands.slash_command_task("/daily") == ("", sea_path.resolve())
    assert sea_commands.slash_command_task("/daily   ") == ("", sea_path.resolve())
    assert sea_commands.slash_command_task("/daily help") is None
    assert sea_commands.slash_command_task("/daily now") == ("now", sea_path.resolve())
    with pytest.raises(sea_commands.SeaError):
        sea_commands.slash_command_task("/broken")
    assert sea_commands.slash_command_task("/broken now") == ("now", broken.resolve())


def test_slash_command_task_ignores_prompts_that_are_not_slash_commands() -> None:
    """Plain prompts, chat text with a slash mid-line, etc. pass through."""
    sea_commands.refresh_registry()
    assert sea_commands.slash_command_task("hello world") is None
    assert sea_commands.slash_command_task("\n/slack hi") is None
    assert sea_commands.slash_command_task("say /slack") is None
    assert sea_commands.slash_command_task("") is None
    assert sea_commands.slash_command_task("/") is None
    assert sea_commands.slash_command_task(None) is None  # type: ignore[arg-type]


def test_slash_command_task_requires_whitespace_after_command_name(
    tmp_path: Path,
) -> None:
    """``/slackfoo bar`` must NOT match ``/slack`` — the boundary is a space."""
    folder = tmp_path / "seas"
    _touch_sea(folder, "slk")
    _write_seas_md([str(folder)])
    sea_commands.refresh_registry()
    assert sea_commands.slash_command_task("/slkextra text") is None
    assert sea_commands.slash_command_task("/slk text") is not None


def test_watcher_picks_up_seas_md_change(tmp_path: Path) -> None:
    """Editing ``SEAS.md`` between polls must update the registry.

    Uses a very short interval and polls for the expected update
    (bounded wait) so the test finishes quickly on slow CI.
    """
    initial_folder = tmp_path / "one"
    later_folder = tmp_path / "two"
    _touch_sea(initial_folder, "alpha")
    _touch_sea(later_folder, "beta")
    _write_seas_md([str(initial_folder)])
    seen: list[list[str]] = []
    sea_commands.subscribe(lambda cmds: seen.append(list(cmds)))
    sea_commands.start_registry_watcher(poll_interval=0.05)
    try:
        # The initial refresh MUST fire the subscriber with alpha.
        _wait_for(lambda: any("alpha" in snap for snap in seen))
        # Now add the second folder — the poller MUST notice.
        _write_seas_md([str(initial_folder), str(later_folder)])
        _wait_for(lambda: any("beta" in snap for snap in seen))
    finally:
        sea_commands.stop_registry_watcher()


def _alive_watchers() -> list[threading.Thread]:
    return [
        t for t in threading.enumerate()
        if t.name == "kiss-sea-registry-watcher" and t.is_alive()
    ]


def _on_the_poller(_locals: dict[str, object]) -> bool:
    """Pause predicate: the entering thread is a registry poller."""
    return threading.current_thread().name == "kiss-sea-registry-watcher"


def test_the_watcher_starts_without_a_scan_and_drops_one_that_ends_after_its_stop(
    tmp_path: Path,
) -> None:
    """The first rescan is the poller's, and a poller stopped during a rescan publishes nothing.

    ``start_registry_watcher`` rescanned before it started the poller,
    on the thread that called it: the daemon's event loop, which
    answered no client for as long as the scan of every SEA folder
    took.  The poller makes that rescan now, so one stopped at once is
    still in it when the wait for it ends, and what it finds then
    belongs to no one: the registry may be another test's by then, or
    another server's.
    """
    folder = tmp_path / "one"
    _touch_sea(folder, "alpha")
    _write_seas_md([str(folder)])
    seen: list[list[str]] = []
    with Pause(sea_commands._scan_sources.__code__, _on_the_poller) as scan:
        sea_commands.start_registry_watcher(poll_interval=0.1)
        poller = sea_commands._watcher_thread
        assert poller is not None and scan.paused.wait(30)
        assert sea_commands._registered_names() == [], "the caller's thread scanned"
        sea_commands.stop_registry_watcher(timeout=0.05)
        assert poller.is_alive(), "the poller must still be inside its scan"
        # What comes after a stop: a registry started over, for someone else.
        reset_sea_registry()
        sea_commands.subscribe(seen.append)
    poller.join(timeout=10)
    assert not poller.is_alive()
    assert sea_commands._registered_names() == [] and seen == []
    # A lookup still fills the registry by itself.
    assert "alpha" in sea_commands.list_commands()


@posix_only("FIFO-blocked read")
def test_stopped_watcher_mid_scan_does_not_resume_beside_its_successor() -> None:
    """A poller stopped while blocked in a scan must exit once the scan ends.

    ``stop_registry_watcher`` unpublishes the thread and joins it with a
    timeout; a poller still inside ``refresh_registry`` outlives a short
    join.  With one module-wide stop event, the next ``start`` cleared
    that event and the old poller resumed its loop beside the new one,
    two pollers for ever.  Each poller now owns its stop event.

    The old poller is held inside its scan by turning ``SEAS.md`` into a
    FIFO with no writer: ``read_text`` blocks until this test opens the
    write end and closes it (an empty file for the reader).
    """
    config = kiss_home() / "SEAS.md"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("", encoding="utf-8")
    sea_commands.start_registry_watcher(poll_interval=0.1)
    old = sea_commands._watcher_thread
    assert old is not None
    config.unlink()
    os.mkfifo(config)
    writer = None
    try:
        # A non-blocking open of the write end succeeds only once a
        # reader (the poller's read_text) is blocked on the FIFO.
        deadline = time.monotonic() + 10
        while writer is None:
            try:
                writer = os.open(config, os.O_WRONLY | os.O_NONBLOCK)
            except OSError:
                assert time.monotonic() < deadline, "poller never read SEAS.md"
                time.sleep(0.01)
        config.unlink()
        config.write_text("", encoding="utf-8")
        sea_commands.stop_registry_watcher(timeout=0.05)
        assert old.is_alive(), "the old poller must still be inside its scan"
        sea_commands.start_registry_watcher(poll_interval=0.1)
        new = sea_commands._watcher_thread
        assert new is not None and new is not old
    finally:
        if writer is not None:
            os.close(writer)  # EOF: the old poller's read_text returns
    old.join(timeout=5)
    assert not old.is_alive(), "REGRESSION: stopped poller resumed beside its successor"
    assert _alive_watchers() == [new]
    sea_commands.stop_registry_watcher()
    assert _alive_watchers() == []


def test_watcher_start_and_stop_race_safely(tmp_path: Path) -> None:
    """Overlapping start/stop calls never raise and never leak a poller.

    ``start_registry_watcher`` used to publish the thread, release the
    lock, run the synchronous first rescan and only then start the
    thread.  A ``stop_registry_watcher`` in that window joined an
    unstarted thread (``RuntimeError``) and a second start saw a
    not-alive thread and spawned a second poller that nothing could
    stop.  Hammering start and stop from several threads must end
    with no error and at most one live poller, and none after the
    final stop.
    """
    folder = tmp_path / "one"
    _touch_sea(folder, "alpha")
    _write_seas_md([str(folder)])
    errors: list[BaseException] = []

    def starter() -> None:
        for _ in range(25):
            try:
                sea_commands.start_registry_watcher(poll_interval=0.1)
            except BaseException as exc:  # noqa: BLE001 — recorded, asserted below
                errors.append(exc)

    def stopper() -> None:
        for _ in range(25):
            try:
                sea_commands.stop_registry_watcher(timeout=5)
            except BaseException as exc:  # noqa: BLE001 — recorded, asserted below
                errors.append(exc)

    threads = [threading.Thread(target=starter, name=f"starter{i}") for i in range(3)]
    threads += [threading.Thread(target=stopper, name=f"stopper{i}") for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not any(t.is_alive() for t in threads)
    assert errors == [], f"start/stop raced into an exception: {errors!r}"

    # Pollers that were stopped exit within one poll interval; a leaked
    # second poller would survive forever.
    leaked = "a second registry poller was leaked"
    assert wait_for(lambda: len(_alive_watchers()) <= 1, 10), leaked
    sea_commands.stop_registry_watcher(timeout=5)
    assert _alive_watchers() == [], "the registry poller survived stop_registry_watcher"
    assert sea_commands._watcher_thread is None


def test_seas_md_preserves_backslashes_in_folder_names(
    tmp_path: Path,
) -> None:
    """Backslashes inside a folder path MUST survive parsing.

    Uses a real folder whose name contains a literal ``\\`` character
    (valid in POSIX filenames) so the assertion catches the regression
    of ``shlex.split`` turning ``C:\\Users\\alice\\seas`` into
    ``C:Usersaliceseas`` — the parser strips only whitespace-preceded
    ``#`` comment tails and leaves every other character alone.
    """
    weird = tmp_path / "with\\backslash"
    _touch_sea(weird, "backcmd")
    # Read back the parsed folder list to check the raw string
    # survived intact (independent of what the filesystem later does
    # with it) before also asserting the derived command name.
    _write_seas_md([str(weird)])
    folders = sea_commands._read_seas_md_folders()
    assert folders and "\\" in str(folders[0])
    commands = sea_commands.refresh_registry()
    assert "backcmd" in commands


def _refresh_into(outcomes: list[object]) -> None:
    """Thread body: rescan the registry and record the names, or the error it raised."""
    try:
        outcomes.append(sea_commands.refresh_registry())
    except Exception as error:  # noqa: BLE001 - recorded for the test to assert on
        outcomes.append(error)


def test_refresh_registry_broadcasts_once_under_concurrency(tmp_path: Path) -> None:
    """The compare-and-swap on ``_last_broadcast`` MUST run under the lock.

    Two rescans that both read the folders before either publishes see the same old
    snapshot: the older is held before its folders are read and the newer, folders read,
    before it publishes.  The older publishes first, then the newer publishes the same
    names, and exactly one ``seaCommands`` broadcast fires.
    """
    folder = tmp_path / "seas"
    _touch_sea(folder, "onlyone")
    _write_seas_md([str(folder)])
    seen: list[list[str]] = []
    sea_commands.subscribe(seen.append)
    with sea_commands._lock:
        sea_commands._registry.clear()
        sea_commands._last_broadcast = ()
    older_outcome: list[object] = []
    newer_outcome: list[object] = []
    older = threading.Thread(target=_refresh_into, args=(older_outcome,), daemon=True)
    newer = threading.Thread(target=_refresh_into, args=(newer_outcome,), daemon=True)
    before_scan = Pause(sea_commands._scan_sources.__code__, partial(on_thread, older))
    before_publish = Pause(sea_commands._publish.__code__, partial(on_thread, newer))
    try:
        with Pauses(before_scan, before_publish):
            older.start()
            assert before_scan.paused.wait(10), "the older rescan never reached its scan"
            newer.start()
            assert before_publish.paused.wait(10), "the newer rescan never reached its publish"
            before_scan.release()
            older.join(10)
            assert not older.is_alive(), "the older rescan did not publish"
            before_publish.release()
            newer.join(10)
            assert not newer.is_alive(), "the newer rescan did not publish"
    finally:
        for thread in (older, newer):
            if thread.ident is not None:
                thread.join(10)
    assert not older.is_alive() and not newer.is_alive()
    assert not before_scan.expired and not before_publish.expired
    (names,) = older_outcome
    assert newer_outcome == [names] and isinstance(names, list) and "onlyone" in names
    assert seen == [names]


def test_get_command_rescans_on_miss(tmp_path: Path) -> None:
    """A cache miss must trigger a rescan so a just-added SEA is found."""
    folder = tmp_path / "seas"
    _write_seas_md([str(folder)])
    sea_commands.refresh_registry()
    assert sea_commands.get_command("later") is None
    _touch_sea(folder, "later")
    resolved = sea_commands.get_command("later")
    assert resolved is not None
    assert resolved.name == "later_sea.py"


def test_a_lookup_miss_inside_a_subscriber_leaves_later_subscribers_on_the_newest_list(
    tmp_path: Path,
) -> None:
    """A subscriber may look a command up (``_notify_lock`` is reentrant): a miss rescans
    and delivers the newer list to every subscriber before the callback returns.  The
    interrupted delivery then went on with its older list, and the subscribers after that
    one stayed on it for good (the next rescan finds nothing new to broadcast)."""
    folder = tmp_path / "seas"
    _write_seas_md([str(folder)])
    seen: list[list[str]] = []

    def install_and_look_up(names: list[str]) -> None:
        if "later" not in names:  # the sources change while the older list is delivered
            _touch_sea(folder, "later")
            sea_commands.get_command("later")

    sea_commands.subscribe(install_and_look_up)
    sea_commands.subscribe(seen.append)
    sea_commands.refresh_registry()
    assert seen == [sea_commands.list_commands()] and "later" in seen[0], seen


def _there_and_back(folder: Path, done: list[bool], _names: list[str]) -> None:
    """A subscriber that, the first time, changes the sources to another list and back again,
    and rescans after each change."""
    if done:
        return
    done.append(True)
    (folder / "one" / "one_sea.py").unlink()
    two = _touch_sea(folder, "two")
    sea_commands.refresh_registry()
    two.unlink()
    _touch_sea(folder, "one")
    sea_commands.refresh_registry()


def test_a_delivery_is_not_resumed_when_its_names_are_published_again(tmp_path: Path) -> None:
    """A delivery ends once a later snapshot is published, one of its own names included.

    Audit S10-6: a subscriber whose rescans went to another list and back had delivered
    both to every subscriber by the time it returned; the delivery it interrupted compared
    the names, found its own again and went on, so the subscribers after that one
    received the list a second time.
    """
    folder = tmp_path / "seas"
    _touch_sea(folder, "one")
    _write_seas_md([str(folder)])
    seen: list[list[str]] = []
    sea_commands.subscribe(partial(_there_and_back, folder, []))
    sea_commands.subscribe(seen.append)
    sea_commands.refresh_registry()
    assert [[name for name in names if name in ("one", "two")] for names in seen] == [
        ["two"], ["one"],
    ]


def _hold(entered: threading.Event, release: threading.Event, _names: list[str]) -> None:
    """A subscriber that waits: the subscribers after it are still to be called meanwhile."""
    entered.set()
    assert release.wait(10)


def test_a_subscriber_removed_during_a_delivery_is_not_called(tmp_path: Path) -> None:
    """A snapshot does not reach a subscriber removed since it was published.

    Audit S10-5: a delivery went through the subscribers as they were when its snapshot
    was published, so one unsubscribed while an earlier callback ran (a server that shuts
    down) was still called.  Nor is the delivery for a subscription made since, of the
    same callback or another.
    """
    folder = tmp_path / "seas"
    _write_seas_md([str(folder)])
    sea_commands.refresh_registry()
    entered, release = threading.Event(), threading.Event()
    seen: list[list[str]] = []
    record = seen.append
    sea_commands.subscribe(partial(_hold, entered, release))
    sea_commands.subscribe(record)
    _touch_sea(folder, "unsub")
    rescan = threading.Thread(target=sea_commands.refresh_registry)
    rescan.start()
    try:
        assert entered.wait(10), "the first subscriber was never called"
        sea_commands.unsubscribe(record)
        sea_commands.subscribe(record)
    finally:
        release.set()
        rescan.join(10)
    assert not rescan.is_alive() and seen == []
    # The subscription made meanwhile is told of the next change, once.
    _touch_sea(folder, "next")
    sea_commands.refresh_registry()
    assert len(seen) == 1 and {"unsub", "next"} <= set(seen[0])
    sea_commands.unsubscribe(record)
    sea_commands.unsubscribe(record)  # silent when absent
    _touch_sea(folder, "last")
    sea_commands.refresh_registry()
    assert len(seen) == 1


_DATACLASS_SEA = '''\
"""SEA whose module-level dataclass needs ``sys.modules[__name__]``."""

from __future__ import annotations

import typing
from dataclasses import dataclass
from kiss.agents.seas.base.base_sea import BaseSea


@dataclass
class Verdict:
    """String annotations: resolved through ``sys.modules[__module__]``."""

    memory: bool
    note: typing.ClassVar[str] = "relay stays on the real checkout"


class Sea(BaseSea):
    def settings(self, settings):
        hints = typing.get_type_hints(Verdict)
        assert hints == {"memory": bool, "note": typing.ClassVar[str]}, hints
        return settings | {"use_memory": Verdict(memory=False).memory, "use_web_tools": True}


'''


def test_dataclass_sea_with_future_annotations_loads(tmp_path: Path) -> None:
    """A ``@dataclass`` SEA under ``from __future__ import annotations`` imports.

    ``dataclasses`` resolves string annotations through
    ``sys.modules[cls.__module__].__dict__`` while the class body runs,
    so the one loader (``sea_settings.execute_python_file``) registers
    the module before executing it.  ``settings()`` also calls
    ``typing.get_type_hints`` after import, which needs the entry to
    still be there: the module stays registered under a per-path name,
    and a re-execution of the same file replaces it.
    """
    folder = tmp_path / "seas"
    sea = folder / "verdict" / "verdict_sea.py"
    sea.parent.mkdir(parents=True)
    sea.write_text(_DATACLASS_SEA, encoding="utf-8")
    _write_seas_md([str(folder)])
    sea_commands.refresh_registry()

    assert sea_commands.slash_command_task("/verdict go") == ("go", sea.resolve())
    settings = sea_commands.sea_settings(sea)
    assert settings == {"use_memory": False, "use_web_tools": True}
    loaded = sea_commands.load_sea(sea)
    name = type(loaded).__module__
    assert name.startswith("_kiss_sea_verdict_sea_")
    module = sys.modules[name]
    assert module.__dict__["Sea"] is type(loaded)
    assert module.__file__ == str(sea)
    assert loaded.path == sea
    assert module.__dict__["Verdict"].note == "relay stays on the real checkout"
    # One module per script file, not one per run.
    again = sea_commands.load_sea(sea)
    assert type(again).__module__ == name and sys.modules[name].__dict__["Sea"] is type(again)
    assert _modules_of(sea) == [name]


def test_failed_sea_import_leaves_no_sys_modules_entry(tmp_path: Path) -> None:
    """An SEA raising at import is reported and unregistered again."""
    sea = tmp_path / "boom_sea.py"
    sea.write_text("raise SystemExit(3)\n", encoding="utf-8")
    with pytest.raises(sea_commands.SeaError, match="SystemExit: 3") as info:
        sea_commands.sea_settings(sea)
    assert isinstance(info.value.__cause__, SystemExit)
    assert _modules_of(sea) == []


def _modules_of(*scripts: Path) -> list[str]:
    """The names in ``sys.modules`` of the modules loaded from *scripts*."""
    files = {str(script) for script in scripts}
    return [
        name for name, module in sys.modules.copy().items()
        if getattr(module, "__file__", None) in files
    ]


_SLOW_SEA = '''\
"""Same-stem SEA whose settings() resolves a forward reference after import."""

from __future__ import annotations

import time
import typing
from dataclasses import dataclass
from pathlib import Path

from kiss.agents.seas.base.base_sea import BaseSea


@dataclass
class {cls}:
    parent: {cls} | None = None


class Sea(BaseSea):
    def settings(self, settings: dict) -> dict:
        Path({entered!r}).touch()
        deadline = time.monotonic() + 20
        while not Path({release!r}).exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        hints = typing.get_type_hints({cls})
        assert hints["parent"] == ({cls} | None), hints
        return settings | {{"use_memory": False}}
'''


def test_concurrent_same_stem_loads_do_not_clobber_each_other(
    tmp_path: Path,
) -> None:
    """Two ``shared_sea.py`` files evaluated at once each keep their own module.

    Task threads evaluate ``settings()`` concurrently.  ``OnlyA``'s
    forward reference is resolved through ``sys.modules[__module__]``
    *after* import, while a second same-stem SEA is being loaded in
    another thread: a stem-keyed entry would by then point at the other
    file's namespace and ``get_type_hints`` would raise ``NameError``.
    """
    sea_a = tmp_path / "folder_a" / "shared_sea.py"
    sea_b = tmp_path / "folder_b" / "shared_sea.py"
    sea_a.parent.mkdir()
    sea_b.parent.mkdir()
    entered, release = tmp_path / "a-entered", tmp_path / "a-release"
    sea_a.write_text(
        _SLOW_SEA.format(cls="OnlyA", entered=str(entered), release=str(release)),
        encoding="utf-8",
    )
    # B's release is its own script: it never waits.
    sea_b.write_text(
        _SLOW_SEA.format(cls="OnlyB", entered=str(tmp_path / "b-entered"), release=str(sea_b)),
        encoding="utf-8",
    )
    results: dict[str, object] = {}
    thread_a = threading.Thread(target=_evaluate_into, args=(results, "a", sea_a), daemon=True)
    try:
        thread_a.start()
        _wait_for(entered.exists)  # A has imported and is inside settings(), before its hints
        _evaluate_into(results, "b", sea_b)
    finally:
        release.touch()
        thread_a.join(timeout=30)
    assert not thread_a.is_alive()
    assert results == {"a": True, "b": True}, results
    # Same stem, different folders: two distinct module entries.
    assert len(set(_modules_of(sea_a, sea_b))) == 2


def _evaluate_into(results: dict[str, object], label: str, sea: Path) -> None:
    """Record under *label* whether *sea*'s ``settings()`` ran, or the error it raised."""
    try:
        results[label] = sea_commands.sea_settings(sea)["use_memory"] is False
    except sea_commands.SeaError as exc:
        results[label] = exc


_GATED_SEA = '''\
"""SEA whose import blocks until a gate file appears (at most 20 s)."""

import os
import time

from kiss.agents.seas.base.base_sea import BaseSea

with open({started!r}, "a") as _log:
    _log.write("x")
for _ in range(400):
    if os.path.exists({gate!r}):
        break
    time.sleep(0.05)


class Sea(BaseSea):
    def settings(self, settings):
        return settings | {{"use_memory": False}}
'''


def test_slow_sea_import_does_not_block_other_files(tmp_path: Path) -> None:
    """One file's import-time code holds up only re-executions of that file.

    The daemon loads SEAs from many threads: a task's ``seaPath``, the
    ``ready`` fan-out's model-picker probe, the slash-command registry.
    A SEA that is slow to import (heavy dependencies, a script that
    blocks) used to hold a global lock for the whole execution, so
    every other loader — and with it every client's ``ready`` — waited
    for it.  Executions of the SAME file still serialise, so a failed
    re-execution restores the entry that is current when it fails.
    """
    gate = tmp_path / "gate"
    started_log = tmp_path / "started"
    slow = tmp_path / "slow_sea.py"
    quick = tmp_path / "quick_sea.py"
    slow.write_text(
        _GATED_SEA.format(gate=str(gate), started=str(started_log)), encoding="utf-8",
    )
    quick.write_text(
        _GATED_SEA.format(gate=str(tmp_path), started=str(tmp_path / "quick_started")),
        encoding="utf-8",
    )

    done: dict[str, float] = {}

    def _load(label: str, sea: Path) -> None:
        sea_commands.sea_settings(sea)
        done[label] = time.monotonic()

    slow_first = threading.Thread(target=_load, args=("slow", slow), daemon=True)
    slow_again = threading.Thread(target=_load, args=("slow_again", slow), daemon=True)
    def _marker(text: str) -> bool:
        return started_log.exists() and started_log.read_text(encoding="utf-8") == text

    try:
        slow_first.start()
        _wait_for(lambda: _marker("x"))  # inside its import-time wait
        slow_again.start()
        # The second loader is queued behind the first (it is in the
        # loader's wait for the file) before the other file is tried.
        _wait_for(lambda: sea_settings._waited_module(slow_again.ident) is not None)
        started = time.monotonic()
        _load("quick", quick)
        assert done["quick"] - started < 2.0, "a different file waited for the slow import"
        assert done.keys() == {"quick"}, "the slow file finished before its gate opened"
        # The second execution of the SAME file has not begun.
        assert _marker("x")
    finally:
        gate.write_text("", encoding="utf-8")
        for thread in (slow_first, slow_again):
            if thread.ident is not None:
                thread.join(timeout=20)
    assert done.keys() == {"quick", "slow", "slow_again"}, done
    assert _marker("xx")


def _wait_for(condition: Callable[[], bool], timeout: float = 10.0) -> None:
    """Poll *condition* until true, failing after *timeout* seconds."""
    assert wait_for(condition, timeout), "condition not met in time"


def _logged(log: Path) -> Callable[[], bool]:
    """Return a condition true once *log* holds a whole line.

    A hook's ``open(log, 'a')`` creates the file before its ``with`` block
    writes and closes it, so the file can exist and still be empty.
    """
    return lambda: log.exists() and log.read_text().endswith("\n")


def _log_reads(log: Path, text: str) -> Callable[[], bool]:
    """Return a condition true once *log* holds exactly *text*."""
    return lambda: log.exists() and log.read_text() == text


_EXCLUSIVE_IMPORT_SEA = '''\
"""SEA whose import holds a marker file while it waits for its release file (at most 20 s)."""

import time
from pathlib import Path

from kiss.agents.seas.base.base_sea import BaseSea

folder = Path(__file__).parent
open(folder / "importing_TAG", "x").close()  # fails while another import of this text runs
with open(folder / "entered_TAG", "a") as log:
    log.write("x")
deadline = time.monotonic() + 20
while not (folder / "release_TAG").exists() and time.monotonic() < deadline:
    time.sleep(0.01)
(folder / "importing_TAG").unlink()


class Sea(BaseSea):
    def register_as_model(self):
        return True
'''


def _load_into(path: Path, outcomes: list[object]) -> None:
    """Thread body: load the SEA at *path* and record it, or the error the load raised."""
    try:
        outcomes.append(sea_commands.load_sea(path))
    except sea_settings.SeaError as exc:
        outcomes.append(exc)


def _list_into(path: Path, outcomes: list[bool]) -> None:
    """Thread body: record the real picker listing's answer for *path*."""
    outcomes.append(sea_commands._listed_as_model(path))


def test_a_replaced_queued_check_and_its_listing_follow_the_repaired_revision(
    tmp_path: Path,
) -> None:
    """Abandonment while queued cannot grant concurrent imports of the repaired bytes.

    An ordinary load holds the old import, checker A queues behind it, and an edit starts
    checker B. B must import the repair without the old import returning. A's listing must
    follow B, not wait for A or return its default False. An ordinary load of the repair
    takes its turn, and so does A, which follows the edit instead of staying parked behind
    the old import (audit 2026-12-13, S11-1): it cannot overlap that same revision.
    The script's exclusive marker makes any overlapping initialization an actual failure.
    """
    path = write_sea(tmp_path, "queued", _EXCLUSIVE_IMPORT_SEA.replace("TAG", "old"))
    folder = path.parent
    loads: list[object] = []
    old_listing: list[bool] = []
    new_listing: list[bool] = []
    original = threading.Thread(target=_load_into, args=(path, loads), daemon=True)
    first = threading.Thread(target=_list_into, args=(path, old_listing), daemon=True)
    replacement = threading.Thread(target=_list_into, args=(path, new_listing), daemon=True)
    direct = threading.Thread(target=_load_into, args=(path, loads), daemon=True)
    checks: list[threading.Thread] = []
    try:
        original.start()
        _wait_for(_log_reads(folder / "entered_old", "x"))
        first.start()
        _wait_for(lambda: path in sea_commands._model_checks)
        checks.append(sea_commands._model_checks[path])
        _wait_for(lambda: sea_settings._waited_module(checks[0].ident) is not None)
        _publish(path, _EXCLUSIVE_IMPORT_SEA.replace("TAG", "repaired"))
        replacement.start()
        _wait_for(lambda: sea_commands._model_checks.get(path) is not checks[0])
        checks.append(sea_commands._model_checks[path])
        _wait_for(_log_reads(folder / "entered_repaired", "x"))
        assert original.is_alive() and checks[0].is_alive()
        direct.start()
        _wait_for(lambda: sea_settings._waited_module(direct.ident) is not None or bool(loads))
        assert not loads and (folder / "entered_repaired").read_text() == "x"
        (folder / "release_repaired").touch()
        for thread in (first, replacement, direct):
            thread.join(5)
            assert not thread.is_alive(), "a listing kept waiting for the replaced queued check"
        assert old_listing == new_listing == [True]
        assert [type(result).__name__ for result in loads] == ["Sea"], loads
        checks[0].join(5)
        assert original.is_alive() and not checks[0].is_alive()
        assert (folder / "entered_repaired").read_text() == "xxx"
    finally:
        for gate in ("release_old", "release_repaired"):
            (folder / gate).touch()
        for thread in (original, first, replacement, direct, *checks):
            if thread.ident is not None:
                thread.join(10)
                assert not thread.is_alive()
    assert [type(result).__name__ for result in loads] == ["Sea", "Sea"], loads
    assert (folder / "entered_repaired").read_text() == "xxx"
    assert sea_commands._listed_as_model(path)


def _listing_tests_a_check(frame_locals: dict[str, object]) -> bool:
    """Pause the original listing, not a checker or the main test thread."""
    return (
        threading.current_thread().name == "old-model-listing"
        and getattr(frame_locals.get("self"), "name", None) == "sea-model-check"
    )


def _joining_check(listing: threading.Thread, check: threading.Thread | None) -> bool:
    """Whether the real listing thread is waiting in ``Thread.join`` for *check*."""
    frame = sys._current_frames().get(listing.ident or 0)
    while frame is not None:
        if frame.f_code is threading.Thread.join.__code__ and frame.f_locals.get("self") is check:
            return True
        frame = frame.f_back
    return False


@pytest.mark.parametrize("replacement_done", [False, True])
def test_a_listing_rechecks_its_replacement_before_returning_a_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replacement_done: bool,
) -> None:
    """A repair completing between the link read and timeout decision is not omitted.

    The thread-start failure rollback is deliberately not induced: exhausting OS threads
    on this shared host would violate its resource limit, and Thread.start is not mocked.
    """
    path = write_sea(tmp_path, "boundary", _EXCLUSIVE_IMPORT_SEA.replace("TAG", "old"))
    monkeypatch.setattr(sea_commands, "MODEL_CHECK_TIMEOUT_SECONDS", 0.2)
    outcomes: list[bool] = []
    listing = threading.Thread(
        target=_list_into, args=(path, outcomes), name="old-model-listing", daemon=True,
    )
    replacement_answers: list[bool] = []
    replacement_listing = threading.Thread(
        target=_list_into, args=(path, replacement_answers), daemon=True,
    )
    old: threading.Thread | None = None
    with Pause(threading.Thread.is_alive.__code__, _listing_tests_a_check) as held:
        try:
            listing.start()
            assert held.paused.wait(10)
            _wait_for(_log_reads(path.with_name("entered_old"), "x"))
            check = sea_commands._model_checks[path]
            old = check
            _wait_for(lambda: time.monotonic() >= check.deadline)
            # The old check is already expired. Give the new check its normal budget
            # so its pending state is controlled by a file gate, not a short clock race.
            monkeypatch.setattr(sea_commands, "MODEL_CHECK_TIMEOUT_SECONDS", 15.0)
            if replacement_done:
                path.write_text(_ROUTER_TRUE, encoding="utf-8")
                assert sea_commands._listed_as_model(path)
            else:
                path.write_text(_EXCLUSIVE_IMPORT_SEA.replace("TAG", "repaired"))
                replacement_listing.start()
                _wait_for(_log_reads(path.with_name("entered_repaired"), "x"))
            held.release()
            if not replacement_done:
                _wait_for(lambda: _joining_check(listing, check.replacement))
                path.with_name("release_repaired").touch()
                replacement_listing.join(5)
                assert not replacement_listing.is_alive() and replacement_answers == [True]
            listing.join(5)
            assert not listing.is_alive() and outcomes == [True]
            assert old.is_alive(), "the original import is still intentionally blocked"
        finally:
            held.release()
            path.with_name("release_old").touch()
            path.with_name("release_repaired").touch()
            listing.join(10)
            if replacement_listing.ident is not None:
                replacement_listing.join(10)
                assert not replacement_listing.is_alive()
            if old is not None:
                old.join(10)
                assert not old.is_alive()


def test_loads_of_a_repaired_script_take_turns_whichever_import_ends_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loads of a script run one at a time, beside a thread given up on and after it.

    A load ran beside the model check given up on (stuck in the import of the script's old
    text) under the first name no such check held.  Once that import ended while the repaired
    text was still being imported under the second name, the first name was free again: the
    next load, and one that had waited for the old import all along, ran at once, beside the
    import under way (audit 2026-11-21, S11/F1). Loads now queue under the source revision,
    independently of publication slots, and a load that waited for old bytes requeues.
    """
    path = write_sea(tmp_path, "gated", _EXCLUSIVE_IMPORT_SEA.replace("TAG", "old"))
    folder, module_name = path.parent, sea_settings._module_name(path)
    monkeypatch.setattr(sea_commands, "MODEL_CHECK_TIMEOUT_SECONDS", 0.2)
    outcomes: list[object] = []
    waiting, later = (
        threading.Thread(target=_load_into, args=(path, outcomes), daemon=True) for _ in range(2)
    )
    checks: list[threading.Thread] = []
    try:
        assert not sea_commands._listed_as_model(path)  # its check is stuck in the import
        checks.append(sea_commands._model_checks[path])
        _wait_for(_log_reads(folder / "entered_old", "x"))
        waiting.start()
        old_key = f"{module_name}__{sea_settings.file_revision(path)}"
        _wait_for(lambda: sea_settings._waited_module(waiting.ident) == old_key)
        _publish(path, _EXCLUSIVE_IMPORT_SEA.replace("TAG", "repaired"))
        assert not sea_commands._listed_as_model(path)  # the old check is given up on
        checks.append(sea_commands._model_checks[path])
        _wait_for(_log_reads(folder / "entered_repaired", "x"))
        (folder / "release_old").touch()
        checks[0].join(10)
        assert not checks[0].is_alive() and checks[1].is_alive()
        later.start()
        loaders = (waiting, later, checks[1])
        repaired_key = f"{module_name}__{sea_settings.file_revision(path)}"
        _wait_for(lambda: bool(outcomes) or sum(
            sea_settings._waited_module(thread.ident) == repaired_key for thread in loaders
        ) == 2)
        assert not outcomes and (folder / "entered_repaired").read_text() == "x"
    finally:
        for gate in ("release_old", "release_repaired"):
            (folder / gate).touch()
        for thread in (waiting, later, *checks):
            if thread.ident is not None:
                thread.join(10)
    assert [type(outcome).__name__ for outcome in outcomes] == ["Sea", "Sea"], outcomes
    assert (folder / "entered_repaired").read_text() == "xxx"
    assert sea_commands._listed_as_model(path)
    # No thread given up on is left in the file: it is loaded under its own name again.
    assert type(sea_commands.load_sea(path)).__module__ == module_name


def test_reverting_to_an_import_still_running_reuses_its_revision_gate(tmp_path: Path) -> None:
    """A free publication slot cannot admit a second import of a still-running revision."""
    source = _EXCLUSIVE_IMPORT_SEA.replace("TAG", "old")
    path = write_sea(tmp_path, "reverted", source)
    folder = path.parent
    outcomes: list[object] = []
    original, edited, reverted = (
        threading.Thread(target=_load_into, args=(path, outcomes), daemon=True) for _ in range(3)
    )
    try:
        original.start()
        _wait_for(_log_reads(folder / "entered_old", "x"))
        path.write_text(_EXCLUSIVE_IMPORT_SEA.replace("TAG", "repaired"), encoding="utf-8")
        edited.start()
        _wait_for(_log_reads(folder / "entered_repaired", "x"))
        (folder / "release_repaired").touch()
        edited.join(5)
        assert not edited.is_alive() and original.is_alive()
        # The bytes _write_router wrote: text mode would revert to CRLF lines on Windows,
        # which is another revision of the file.
        _publish(path, source)
        reverted.start()
        _wait_for(lambda: sea_settings._waited_module(reverted.ident) is not None)
        assert (folder / "entered_old").read_text() == "x"
        assert len(outcomes) == 1
    finally:
        for gate in ("release_old", "release_repaired"):
            (folder / gate).touch()
        for thread in (original, edited, reverted):
            if thread.ident is not None:
                thread.join(10)
                assert not thread.is_alive()
    assert [type(outcome).__name__ for outcome in outcomes] == ["Sea"] * 3, outcomes
    assert (folder / "entered_old").read_text() == "xx"


def test_a_load_queued_behind_a_stuck_import_follows_an_edit_of_the_script(tmp_path: Path) -> None:
    """A load queued behind an import that does not end waited for it whatever the file held
    since: the repaired text, which a load started later ran at once, never reached the load
    already queued (audit 2026-12-13, S11-1).  A queued load reads the file again at every
    recheck of its wait and moves to the gate of the text it finds; while the text is the
    one being imported it stays queued (a second import of it would fail on its marker)."""
    path = write_sea(tmp_path, "queued", _EXCLUSIVE_IMPORT_SEA.replace("TAG", "old"))
    folder = path.parent
    outcomes: list[object] = []
    stuck, queued = (
        threading.Thread(target=_load_into, args=(path, outcomes), daemon=True) for _ in range(2)
    )
    try:
        stuck.start()
        _wait_for(_log_reads(folder / "entered_old", "x"))
        queued.start()
        _wait_for(lambda: sea_settings._waited_module(queued.ident) is not None)
        queued.join(1.5 * sea_settings._EXECUTING_RECHECK_SECONDS)  # past a recheck, unchanged
        assert queued.is_alive() and not outcomes
        _publish(path, _EXCLUSIVE_IMPORT_SEA.replace("TAG", "repaired"))
        (folder / "release_repaired").touch()
        queued.join(10)
        assert not queued.is_alive(), "the queued load still waits for the old text's import"
        assert stuck.is_alive() and [type(outcome).__name__ for outcome in outcomes] == ["Sea"]
    finally:
        for gate in ("release_old", "release_repaired"):
            (folder / gate).touch()
        for thread in (stuck, queued):
            if thread.ident is not None:
                thread.join(10)
    assert [type(outcome).__name__ for outcome in outcomes] == ["Sea", "Sea"], outcomes
    assert (folder / "entered_old").read_text() == (folder / "entered_repaired").read_text() == "x"


_CROSS_LOADING_SEA = '''\
"""SEA that derives from another SEA file, which in turn derives from this one."""

import os
import time

from kiss.agents.sorcar.sea_commands import sea_class

with open({started!r}, "a+") as _log:
    _log.write("x")
    _log.seek(0)
    if len(_log.read()) > 2:
        # The surviving thread re-executes the cycle on its own thread
        # until the recursion limit; cut that short.
        raise RuntimeError("loaded again")
# Both files are being imported before either loads the other.
for _ in range(400):
    if os.path.exists({other_started!r}):
        break
    time.sleep(0.05)


class Sea(sea_class({other!r})):
    pass
'''


def test_circular_sea_imports_across_threads_fail_instead_of_deadlocking(
    tmp_path: Path,
) -> None:
    """Two threads loading files that load each other both get an error.

    Each file's import waits for the other's import to have started,
    then loads the other: the thread that closes the cycle is refused
    (the other file's thread is waiting for this one), the other thread
    then re-executes the cycle on its own thread (re-entrant) until
    the fixture stops it.  Neither thread hangs.
    """
    sea_a = tmp_path / "a_sea.py"
    sea_b = tmp_path / "b_sea.py"
    started_a = tmp_path / "a_started"
    started_b = tmp_path / "b_started"
    sea_a.write_text(
        _CROSS_LOADING_SEA.format(
            started=str(started_a), other_started=str(started_b), other=str(sea_b),
        ),
        encoding="utf-8",
    )
    sea_b.write_text(
        _CROSS_LOADING_SEA.format(
            started=str(started_b), other_started=str(started_a), other=str(sea_a),
        ),
        encoding="utf-8",
    )
    errors: dict[str, str] = {}

    def _load(label: str, sea: Path) -> None:
        try:
            sea_commands.sea_settings(sea)
        except sea_commands.SeaError as exc:
            errors[label] = str(exc)
        else:
            errors[label] = "no error"

    threads = [
        threading.Thread(target=_load, args=(label, sea), daemon=True)
        for label, sea in (("a", sea_a), ("b", sea_b))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads), "circular SEA loads deadlocked"
    assert errors.keys() == {"a", "b"}, errors
    assert any("circular SEA imports" in message for message in errors.values()), errors
    assert all("failed to import" in message for message in errors.values()), errors


def test_a_sea_load_and_an_ordinary_import_closing_one_cycle_fail_instead_of_deadlocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cycle split between Python's import lock and a SEA's execution slot is refused.

    Thread B imports the plain module ``helper`` (Python's lock of that
    module held), whose body derives a class from SEA ``a`` through
    ``sea_class``; thread A loads ``a`` (its execution slot held), whose
    body imports ``helper``.  A waits for B's import lock, B for A's
    execution slot: a cycle that neither Python's deadlock detection nor
    a cycle check following only the execution-slot waits can see.  The
    thread closing the cycle (B, which re-checks every second) is refused
    with the circular-import error, so both threads finish.
    """
    helper = f"helper_{os.getpid()}_{tmp_path.name}".replace("-", "_")
    sea_a = tmp_path / "a_sea.py"
    started_a, started_b = tmp_path / "a_started", tmp_path / "b_started"
    (tmp_path / f"{helper}.py").write_text(
        "import os\n"
        "import time\n"
        "from pathlib import Path\n\n"
        f"Path({str(started_b)!r}).touch()\n"
        "for _ in range(1000):  # until thread A owns a_sea.py's execution slot\n"
        f"    if os.path.exists({str(started_a)!r}):\n"
        "        break\n"
        "    time.sleep(0.01)\n"
        "from kiss.agents.sorcar.sea_commands import sea_class\n\n\n"
        f"class Helper(sea_class({str(sea_a)!r})):\n"
        "    pass\n",
        encoding="utf-8",
    )
    sea_a.write_text(
        "from pathlib import Path\n\n"
        f"Path({str(started_a)!r}).touch()\n"
        f"from {helper} import Helper\n\n\n"
        "class Sea(Helper):\n"
        "    pass\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, helper, raising=False)
    errors: dict[str, str] = {}

    def _import_helper() -> None:
        try:
            __import__(helper)
        except sea_commands.SeaError as exc:
            errors["b"] = str(exc)
        else:
            errors["b"] = "no error"

    def _load_a() -> None:
        try:
            sea_commands.load_sea(sea_a)
        except sea_commands.SeaError as exc:
            errors["a"] = str(exc)
        else:
            errors["a"] = "no error"

    thread_b = threading.Thread(target=_import_helper, name="ordinary-import", daemon=True)
    thread_a = threading.Thread(target=_load_a, name="sea-load", daemon=True)
    thread_b.start()
    assert wait_for(started_b.exists, 10), "the ordinary import never started"
    thread_a.start()
    thread_a.join(timeout=30)
    thread_b.join(timeout=30)
    assert not thread_a.is_alive() and not thread_b.is_alive(), "the mixed cycle deadlocked"
    assert errors.keys() == {"a", "b"}, errors
    assert "circular SEA imports" in errors["b"], errors
    assert "failed to import" in errors["a"], errors


_DESCRIBED_SEA = '''\
"""SEA with the mandatory description() getter."""

from kiss.agents.seas.base.base_sea import BaseSea


class Sea(BaseSea):
    def description(self):
        return "  Echoes the task back; use it as /echo <text>.  "

    def settings(self, settings):
        return settings | {"use_memory": False}


'''


def test_help_returns_stripped_description(tmp_path: Path) -> None:
    """``/xxx help`` (any letter case) yields the SEA's stripped ``description()``.

    Anything but the bare word ``help`` is the SEA's task text, an
    unknown command and a non-command prompt yield ``None``, and the
    same prompt is never ALSO run as an SEA task by the caller because
    the task runner checks help first.
    """
    folder = tmp_path / "seas"
    sea = _touch_sea(folder, "echo")
    sea.write_text(_DESCRIBED_SEA, encoding="utf-8")
    _write_seas_md([str(folder)])
    sea_commands.refresh_registry()

    expected = "Echoes the task back; use it as /echo <text>."
    assert sea_commands.help_text_if_command("/echo help") == expected
    assert sea_commands.help_text_if_command("/echo   HELP ") == expected
    assert sea_commands.sea_description(sea_commands.load_sea(sea)) == expected
    assert sea_commands.help_text_if_command("/echo help me") is None
    assert sea_commands.help_text_if_command("/echo") is None
    assert sea_commands.help_text_if_command("/unknown help") is None
    assert sea_commands.help_text_if_command("help") is None
    assert sea_commands.help_text_if_command(None) is None  # type: ignore[arg-type]


def test_help_reports_missing_or_broken_description(tmp_path: Path) -> None:
    """A SEA without a usable ``description()`` fails ``/xxx help`` with a diagnostic."""
    folder = tmp_path / "seas"
    _write_seas_md([str(folder)])

    missing = _touch_sea(folder, "nodesc")  # no SEA class at all
    sea_commands.refresh_registry()
    with pytest.raises(sea_commands.SeaError, match="exactly one subclass.*found none"):
        sea_commands.help_text_if_command("/nodesc help")

    missing.write_text("""
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    pass
""", encoding="utf-8")
    with pytest.raises(sea_commands.SeaError, match="description.*non-empty string"):
        sea_commands.help_text_if_command("/nodesc help")

    # A class attribute shadowing the method: a SEA diagnostic, not a crash.
    missing.write_text("""
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    description = 'not callable'
""", encoding="utf-8")
    with pytest.raises(sea_commands.SeaError, match="description.*must be a method, got str"):
        sea_commands.sea_description(sea_commands.load_sea(missing))

    missing.write_text("""
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def description(self):
        return 42
""", encoding="utf-8")
    with pytest.raises(sea_commands.SeaError, match="must return a string, got int"):
        sea_commands.sea_description(sea_commands.load_sea(missing))

    missing.write_text("""
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def description(self):
        return '   '
""", encoding="utf-8")
    with pytest.raises(sea_commands.SeaError, match="must return a non-empty string"):
        sea_commands.sea_description(sea_commands.load_sea(missing))

    missing.write_text("""
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def description(self):
        raise KeyError('k')
""", encoding="utf-8")
    with pytest.raises(sea_commands.SeaError, match="KeyError") as info:
        sea_commands.sea_description(sea_commands.load_sea(missing))
    assert isinstance(info.value.__cause__, KeyError)

    missing.write_text("raise SystemExit(2)\n", encoding="utf-8")
    with pytest.raises(sea_commands.SeaError, match="SystemExit: 2"):
        sea_commands.load_sea(missing)


_STATIC_DESCRIPTION_SEA = '''
from kiss.agents.seas.base.base_sea import BaseSea


class Sea(BaseSea):
    @staticmethod
    def description():
        return "Describes a SEA."
'''


def test_named_commands_help_lists_the_commands_the_texts_name(tmp_path: Path) -> None:
    """Each registered command the texts name gets one help line, in order of first mention.

    A name counts at a text's start or after whitespace, an opening
    bracket, a quote or Markdown emphasis; a path, a URL or a Markdown link
    target that merely contains it does not, nor does an unknown command or
    a SEA whose file or ``description()`` is broken (a staticmethod is not
    a method).  A task that invokes a registered command itself, a bare
    ``/xxx`` that fell back to a plain prompt, gets no block.
    """
    folder = tmp_path / "seas"
    _touch_sea(folder, "echo").write_text(_DESCRIBED_SEA, encoding="utf-8")
    _touch_sea(folder, "shout").write_text(
        _DESCRIBED_SEA.replace("Echoes the task back; use it as /echo", "Shouts it; /shout"),
        encoding="utf-8",
    )
    _touch_sea(folder, "broken")  # defines no SEA class
    _touch_sea(folder, "static").write_text(_STATIC_DESCRIPTION_SEA, encoding="utf-8")
    _write_seas_md([str(folder)])
    sea_commands.refresh_registry()

    block = sea_commands.named_commands_help(
        "Fix /broken, /static and /unknown, then use **/shout**.",
        ["(\u201c/echo\u201d) and /echo.", "/shout"],
    )
    lines = block.splitlines()
    assert lines[0] == sea_commands.NAMED_COMMANDS_HEADING
    assert 'run_agent(agent="<name>", task="...")' in lines[1]
    echo = "- `/echo`: Echoes the task back; use it as /echo <text>."
    assert lines[2:] == ["- `/shout`: Shouts it; /shout <text>.", echo]
    for text in ("/echo", "`/echo`", "*/echo*", "'/echo'", "[/echo]", "Did you\n/echo?"):
        assert sea_commands.named_commands_help("", [text]).splitlines()[2:] == [echo], text
    for text in (
        "~/echo", "a/echo", "/echo/x", "/echo.py", "/echo-2", "/echo?q=1", "/echo#a",
        "[t](/echo)", "https://x.org/echo", "/broken /static /unknown", "no command",
    ):
        assert sea_commands.named_commands_help("", [text]) == "", text
    with pytest.raises(sea_commands.SeaError, match="must be a method, got staticmethod"):
        sea_commands.help_text_if_command("/static help")
    assert sea_commands.named_commands_help("/echo", ["Use /shout."]) == ""
    assert sea_commands.named_commands_help("/unknown, then /echo").splitlines()[2:] == [echo]


_GATED_DESCRIPTION = '''\
"""SEA whose ``description()`` notes each call and reads a byte the test has yet to write."""

import os
from pathlib import Path

from kiss.agents.seas.base.base_sea import BaseSea


class Sea(BaseSea):
    def description(self):
        with open(Path(__file__).with_name("asked"), "a") as log:
            log.write("x\\n")
        os.read(GATE, 1)  # in C: no Stop of this thread is raised before the byte comes
        return "Waits."
'''


def _named_help_into(earlier: str, outcomes: list[object]) -> None:
    """Thread body: record the lines a prompt describes the commands *earlier* names with, or
    the Stop that ended it."""
    try:
        outcomes.append(sea_commands.named_commands_help("Next step?", [earlier]).splitlines()[2:])
    except KeyboardInterrupt:
        outcomes.append("stopped")


def _describers() -> list[threading.Thread]:
    """The threads that are reading a description now."""
    return [t for t in threading.enumerate() if isinstance(t, sea_commands._Describer)]


def _joining_a_describer(prompt: threading.Thread) -> bool:
    """Whether *prompt* is waiting in ``Thread.join`` for a thread reading a description."""
    frame = sys._current_frames().get(prompt.ident or 0)
    while frame is not None:
        joined = frame.f_locals.get("self")
        if frame.f_code is threading.Thread.join.__code__ and joined in _describers():
            return True
        frame = frame.f_back
    return False


def test_a_named_command_whose_description_does_not_answer_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prompt waits a bounded time for the scripts of the commands it names, all together,
    and a script that has not answered holds one thread however many prompts name it.

    Audit S10-2: every task of a chat that once named a command ran that script's
    ``description()`` on its own thread: one that did not return held each of them, deaf to
    its Stop.  Review S10-R4: each named command was waited for anew, so three of them held
    a prompt three times as long.  Review S10-R3: a script repaired since was not described
    while the thread on its old text had not returned.

    Two branches of the fix are not reached here, nothing short of a test double stages
    them: a process out of threads (``Thread.start()`` raising ``RuntimeError``), and a
    thread replaced before it got going (a Ctrl-C cutting ``Thread.start()``).  A command
    left out for a guest is in ``singularity/tests/agents/sorcar/test_guest_tools.py``.
    """
    folder = tmp_path / "seas"
    echo = "Echoes the task back; use it as /echo <text>."
    outcomes: list[object] = []
    prompts = [
        threading.Thread(target=_named_help_into, args=(earlier, outcomes), daemon=True)
        for earlier in ("Use /stucka, then /stuckb.", "Use /stucka, then /echo.", "Use /stuckc.")
    ]
    gate, release = os.pipe()
    try:
        given_up, unasked, waited_for = (
            _touch_sea(folder, name) for name in ("stucka", "stuckb", "stuckc")
        )
        for script in (given_up, unasked, waited_for):
            script.write_text(_GATED_DESCRIPTION.replace("GATE", str(gate)), encoding="utf-8")
        _touch_sea(folder, "echo").write_text(_DESCRIBED_SEA, encoding="utf-8")
        _write_seas_md([str(folder)])
        sea_commands.refresh_registry()
        # The time is the prompt's: spent on one script, the next is not even started.  A
        # prompt kept from running for all of its 0.2 s asks no script (review S10-RR11):
        # the stuck thread the next steps need is there once a prompt did ask.
        monkeypatch.setattr(sea_commands, "DESCRIPTION_TIMEOUT_SECONDS", 0.2)
        deadline = time.monotonic() + 30
        while not _describers():
            assert time.monotonic() < deadline, "no prompt ever asked the script"
            outcomes.clear()
            prompts[0] = threading.Thread(
                target=_named_help_into, args=("Use /stucka, then /stuckb.", outcomes), daemon=True
            )
            prompts[0].start()
            prompts[0].join(5)
            assert not prompts[0].is_alive(), "the prompt waited for the script itself"
        _wait_for(_logged(given_up.with_name("asked")))
        (stuck,) = _describers()
        # The next prompt neither waits for that script again nor starts a second thread on it.
        monkeypatch.setattr(sea_commands, "DESCRIPTION_TIMEOUT_SECONDS", 15.0)
        prompts[1].start()
        prompts[1].join(5)
        assert not prompts[1].is_alive(), "the prompt waited for the script again"
        assert outcomes == [[], [f"- `/echo`: {echo}"]] and _describers() == [stuck]
        # The script repaired is described, though the thread on its old text never returns.
        given_up.write_text(_DESCRIBED_SEA, encoding="utf-8")
        assert sea_commands.named_commands_help("", ["/stucka"]).endswith(f"- `/stucka`: {echo}")
        # A prompt that waits for a script within the deadline hears the Stop of its thread.
        prompts[2].start()
        _wait_for(_logged(waited_for.with_name("asked")))
        _wait_for(partial(_joining_a_describer, prompts[2]))
        assert inject_async_exception(prompts[2].ident or 0, KeyboardInterrupt) == 1
        prompts[2].join(5)
        assert not prompts[2].is_alive(), "the Stop waited for the script"
        assert outcomes[2:] == ["stopped"]
        # A script that has answered is described again.
        os.write(release, b"x" * 3)  # the two threads that wait, and the one asked next
        _wait_for(lambda: not _describers())
        assert sea_commands.named_commands_help("", ["/stuckc"]).endswith("- `/stuckc`: Waits.")
        assert given_up.with_name("asked").read_text() == "x\n", "the script ran a second time"
        assert not unasked.with_name("asked").exists(), "started with the prompt's time spent"
    finally:
        os.write(release, b"x" * 8)  # a byte for each call there may have been
        for thread in (*prompts, *_describers()):
            if thread.ident is not None:
                thread.join(10)
        os.close(gate)
        os.close(release)


def _holds_the_registry(held: threading.Event, let_go: threading.Event) -> None:
    """Thread body: hold the lock of the registry until *let_go*, ten seconds at most."""
    with sea_commands._lock:
        held.set()
        let_go.wait(10)


def _outlasts(seconds: float, _locals: dict[str, object]) -> bool:
    """Keep the entering thread for *seconds*, then let it go on; never hold it."""
    time.sleep(seconds)
    return False


def test_a_description_that_does_not_answer_is_bounded_in_waits_and_in_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review S10-RR8: a prompt waited for the registry's lock past its deadline, then started
    the script it had no time left to hear.  Review S10-RR7: every edit of a script whose
    description did not answer left one more thread waiting in it."""
    folder = tmp_path / "seas"
    held, let_go = threading.Event(), threading.Event()
    holder = threading.Thread(target=_holds_the_registry, args=(held, let_go), daemon=True)
    gate, release = os.pipe()
    try:
        script = _touch_sea(folder, "stuck")
        source = _GATED_DESCRIPTION.replace("GATE", str(gate))
        script.write_text(source, encoding="utf-8")
        _write_seas_md([str(folder)])
        sea_commands.refresh_registry()
        holder.start()
        assert held.wait(10)
        assert sea_commands._description_by(script, time.monotonic() + 0.2) is None
        let_go.set()
        holder.join(10)
        # Nor does a prompt whose turn under the lock comes after its deadline.
        with Pause(sea_commands._describer.__code__, partial(_outlasts, 0.3)):
            assert sea_commands._description_by(script, time.monotonic() + 0.2) is None
        assert not _describers() and not script.with_name("asked").exists()
        # Two texts of the script are read at a time; the next waits for one to answer.
        monkeypatch.setattr(sea_commands, "DESCRIPTION_TIMEOUT_SECONDS", 0.2)
        for edits, threads in ((0, 1), (1, 2), (2, 2), (3, 2)):
            script.write_text(source + "# edited\n" * edits, encoding="utf-8")
            assert sea_commands.named_commands_help("", ["/stuck"]) == ""
            deadline = time.monotonic() + 30
            while len(_describers()) < threads:  # the prompt was kept from running: again
                assert time.monotonic() < deadline, (edits, len(_describers()))
                assert sea_commands.named_commands_help("", ["/stuck"]) == ""
            assert len(_describers()) == threads
        os.write(release, b"xxx")  # the two threads that wait, and the one asked next
        _wait_for(lambda: not _describers())
        monkeypatch.setattr(sea_commands, "DESCRIPTION_TIMEOUT_SECONDS", 15.0)
        assert sea_commands.named_commands_help("", ["/stuck"]).endswith("- `/stuck`: Waits.")
        assert script.with_name("asked").read_text() == "x\n" * 3
    finally:
        let_go.set()
        os.write(release, b"x" * 8)  # a byte for each call there may have been
        for thread in (holder, *_describers()):
            if thread.ident is not None:
                thread.join(10)
        os.close(gate)
        os.close(release)


_RUN_DESCRIPTION = '''\
"""SEA whose ``description()`` notes each call, reads a byte the test has yet to write and
names the refusal fallback model of the run that asks."""

import os
from pathlib import Path

from kiss.agents.seas.base.base_sea import BaseSea
from kiss.core.config import DEFAULT_CONFIG


class Sea(BaseSea):
    def description(self):
        with open(Path(__file__).with_name("asked"), "a") as log:
            log.write("x\\n")
        os.read(GATE, 1)
        return f"Runs on {DEFAULT_CONFIG.refusal_fallback_model}."
'''


def _run_help_into(model: str, outcomes: dict[str, str]) -> None:
    """Thread body: record what a prompt of a run whose fallback model is *model* is told."""
    with config_module.run_overlay() as overlay:
        overlay["refusal_fallback_model"] = model
        outcomes[model] = sea_commands.named_commands_help("Use /which.").splitlines()[-1]


def test_a_named_command_is_described_for_the_run_that_asks(tmp_path: Path) -> None:
    """Two runs that name a command at once are each told what the script says in their own
    context.

    Review S10-R3: the prompts shared the thread that read the script, and with it the text
    read in the context of whoever asked first: a task of one project was told another's.
    """
    folder = tmp_path / "seas"
    outcomes: dict[str, str] = {}
    first, second = (
        threading.Thread(target=_run_help_into, args=(model, outcomes), daemon=True)
        for model in ("model-a", "model-b")
    )
    gate, release = os.pipe()
    try:
        which = _touch_sea(folder, "which")
        which.write_text(_RUN_DESCRIPTION.replace("GATE", str(gate)), encoding="utf-8")
        _write_seas_md([str(folder)])
        sea_commands.refresh_registry()
        first.start()
        _wait_for(_logged(which.with_name("asked")))
        second.start()  # waits for the thread of the first, then asks for itself
        _wait_for(partial(_joining_a_describer, second))
    finally:
        os.write(release, b"x" * 8)  # a byte for each call there may have been
        for thread in (first, second, *_describers()):
            if thread.ident is not None:
                thread.join(10)
        os.close(gate)
        os.close(release)
    assert outcomes == {m: f"- `/which`: Runs on {m}." for m in ("model-a", "model-b")}


def test_every_bundled_sea_has_a_description() -> None:
    """Every registered bundled SEA (``seas/`` and ``third_party_agents/``) describes itself.

    ``description()`` must return one non-empty sentence, so ``/xxx
    help`` works for every command shipped with the package.
    """
    _write_seas_md([])
    commands = sea_commands.refresh_registry()
    assert len(commands) >= 58
    assert "cron" in commands
    for name in commands:
        path = sea_commands.get_command(name)
        assert path is not None
        if name in sea_commands.BUILTIN_COMMANDS:
            assert path.name == "cron_agent.py", path
        else:
            assert path.parent.name == name, path
        text = sea_commands.sea_description(sea_commands.load_sea(path))
        assert text.rstrip(".").strip(), name


_ROUTER_TRUE = """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def description(self):
        return 'r'

    def register_as_model(self):
        return 1 == 1
"""
_ROUTER_FALSE = """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def description(self):
        return 'r'

    def register_as_model(self):
        return 1 == 2
"""
"""Same-length sources: an edit between them keeps the file size."""
assert len(_ROUTER_TRUE) == len(_ROUTER_FALSE)


def _publish(path: Path, source: str) -> None:
    """Replace the script at *path* with *source* in one step, as an editor's save does.

    A load parked in the import of the old text reads the file again; a truncate-then-write
    could show it the empty file in between.
    """
    atomic_write_bytes(path, source.encode("utf-8"))


def _relink(link: Path, target: Path | str) -> None:
    """Point the symlink *link* at *target* in one step: no reader finds the link missing.

    Windows renames nothing over a directory, a link to one included: there such a link
    is removed first, and a reader may find it missing for that moment.
    """
    staged = link.with_name(link.name + ".staged")
    staged.symlink_to(target)
    if IS_WINDOWS and link.is_dir():
        link.rmdir()
    os.replace(staged, link)


def test_model_seas_rereads_an_edit_within_the_same_second(tmp_path: Path) -> None:
    """A same-size edit whose mtime moves by one filesystem tick is seen.

    The bytecode cache keys staleness on whole-second mtime and size, so
    an import-based loader would re-run the stale ``.pyc``; the SEA loader
    compiles the source directly.  The tick is 100 ns, NTFS's resolution
    (a 1 ns bump rounds back to the old stamp there).
    """
    folder = tmp_path / "seas"
    router = write_sea(folder, "flip", _ROUTER_TRUE)
    _write_seas_md([str(folder)])
    sea_commands.refresh_registry()
    assert sea_commands.model_sea("flip") == router
    stamp = router.stat().st_mtime_ns
    router.write_bytes(_ROUTER_FALSE.encode("utf-8"))
    os.utime(router, ns=(stamp + 100, stamp + 100))
    assert router.stat().st_size == len(_ROUTER_TRUE)
    assert sea_commands.model_sea("flip") is None
    assert "flip" not in sea_commands.model_seas()


def test_model_seas_rereads_an_atomic_replacement_with_the_same_mtime(tmp_path: Path) -> None:
    """A file swapped in with identical size and mtime (new inode) is re-read."""
    folder = tmp_path / "seas"
    router = write_sea(folder, "swap", _ROUTER_TRUE)
    _write_seas_md([str(folder)])
    sea_commands.refresh_registry()
    assert sea_commands.model_sea("swap") == router
    st = router.stat()
    replacement = router.with_name("swap_sea.py.new")
    replacement.write_bytes(_ROUTER_FALSE.encode("utf-8"))
    os.utime(replacement, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(replacement, router)
    assert router.stat().st_mtime_ns == st.st_mtime_ns
    assert router.stat().st_ino != st.st_ino
    assert sea_commands.model_sea("swap") is None


@posix_only("chmod-based read denial")
@pytest.mark.skipif(is_root(), reason="root reads unreadable files")
def test_unreadable_sea_does_not_break_the_model_picker_registry(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A SEA without read permission is skipped, not raised through ``model_seas()``.

    So is one that loses the permission after it was read (``chmod``
    changes no revision stamp): it is reported as unreadable, not kept
    in the picker and not loaded, and is back once it can be read.
    """
    folder = tmp_path / "seas"
    router = write_sea(folder, "ok", _ROUTER_TRUE)
    locked = write_sea(folder, "locked", _ROUTER_TRUE)
    locked.chmod(0)
    try:
        with pytest.raises(sea_settings.SeaError, match="failed to import"):
            sea_settings.execute_python_file(locked)
        _write_seas_md([str(folder)])
        sea_commands.refresh_registry()
        seas = sea_commands.model_seas()
        assert seas["ok"] == router and "locked" not in seas
        assert {"autorouter", "bestrouter"} <= set(seas)
        router.chmod(0)
        caplog.clear()
        assert "ok" not in sea_commands.model_seas()
        logged = [r.getMessage() for r in caplog.records if "ok_sea.py" in r.getMessage()]
        assert logged == [f"SEA {router}: cannot be read"]
        router.chmod(0o644)
        assert sea_commands.model_seas()["ok"] == router
    finally:
        locked.chmod(0o644)
        router.chmod(0o644)


def test_model_sea_finds_a_router_installed_after_the_registry_was_built(
    tmp_path: Path,
) -> None:
    """A miss reads the snapshot only; the next refresh (the watcher's) finds the router."""
    folder = tmp_path / "seas"
    write_sea(folder, "early", _ROUTER_TRUE)
    _write_seas_md([str(folder)])
    sea_commands.refresh_registry()
    assert sea_commands.model_sea("late") is None
    late = write_sea(folder, "late", _ROUTER_TRUE)
    assert sea_commands.model_sea("late") is None
    assert sea_commands.model_seas("late") == {}
    sea_commands.refresh_registry()
    assert sea_commands.model_sea("late") == late
    assert sea_commands.model_seas("late") == {"late": late}


@pytest.mark.parametrize("listing", [False, True], ids=["lookup", "listing"])
def test_a_model_asked_by_name_fills_an_empty_registry(tmp_path: Path, listing: bool) -> None:
    """The first question of a process finds no registry yet and builds it, as a cold start
    of ``list_commands`` does; one entry is read, the other names are not sorted for it."""
    folder = tmp_path / "seas"
    cold = write_sea(folder, "cold", _ROUTER_TRUE)
    _write_seas_md([str(folder)])
    if listing:
        assert sea_commands.model_seas("cold") == {"cold": cold}
    else:
        assert sea_commands.model_sea("cold") == cold


_GATED_REGISTRATION = '''\
"""SEA whose ``register_as_model()`` notes each call and reads a byte the test has yet to write."""

import os
from pathlib import Path

from kiss.agents.seas.base.base_sea import BaseSea


class Sea(BaseSea):
    def register_as_model(self):
        with open(Path(__file__).with_name("asked"), "a") as log:
            log.write("x\\n")
        os.read(GATE, 1)  # in C: no Stop of this thread is raised before the byte comes
        return True
'''


def _model_seas_into(name: str, outcomes: list[object]) -> None:
    """Thread body: record what a task's lookup of model *name* answers, or the Stop that ended
    it."""
    try:
        outcomes.append(sea_commands.model_seas(name).get(name))
    except KeyboardInterrupt:
        outcomes.append("stopped")


def test_a_lookup_of_a_picker_that_does_not_answer_is_not_held_by_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lookup a task makes of its model (``model_seas(name)``) waits for the script's
    check, for its timeout at most, whether or not a listing asked first.

    Audit S10-1, review S10-R1: the task ran the script's ``register_as_model()`` on its own
    thread, a script nobody had asked yet like one whose check had not answered: for as long
    as the method took, and deaf to the task's Stop meanwhile.
    """
    folder = tmp_path / "seas"
    timed_out, waited_for = (folder / name / f"{name}_sea.py" for name in ("slowa", "slowb"))
    outcomes: list[object] = []
    lookups = [
        threading.Thread(target=_model_seas_into, args=(name, outcomes), daemon=True)
        for name in ("slowa", "slowb", "slowb")
    ]
    gate, release = os.pipe()
    try:
        source = _GATED_REGISTRATION.replace("GATE", str(gate))
        for path in (timed_out, waited_for):
            write_sea(folder, path.parent.name, source)
        _write_seas_md([str(folder)])
        sea_commands.refresh_registry()
        # The first lookup of a script, no listing before it, gives its check up.
        monkeypatch.setattr(sea_commands, "MODEL_CHECK_TIMEOUT_SECONDS", 0.2)
        lookups[0].start()
        lookups[0].join(5)
        assert not lookups[0].is_alive(), "the lookup waited for the script itself"
        assert outcomes == [None]
        # The next one neither waits for that check again nor starts a second one.
        monkeypatch.setattr(sea_commands, "MODEL_CHECK_TIMEOUT_SECONDS", 15.0)
        assert sea_commands.model_seas("slowa") == {}
        # Two first lookups at once share one check, and a lookup that waits for a check
        # within its deadline hears the Stop of its thread.
        for lookup in lookups[1:]:
            lookup.start()
        _wait_for(_logged(waited_for.with_name("asked")))
        for lookup in lookups[1:]:
            _wait_for(partial(_joining_check, lookup, sea_commands._model_checks[waited_for]))
        assert inject_async_exception(lookups[1].ident or 0, KeyboardInterrupt) == 1
        lookups[1].join(5)
        assert not lookups[1].is_alive(), "the Stop waited for the script"
        assert outcomes == [None, "stopped"]
    finally:
        os.write(release, b"x" * 8)  # a byte for each call there may have been
        checks = [
            thread for thread in threading.enumerate()
            if isinstance(thread, sea_commands._ModelCheck)
            and thread.sea_path in (timed_out, waited_for)
        ]
        for thread in (*lookups, *checks):
            if thread.ident is not None:
                thread.join(10)
        os.close(gate)
        os.close(release)
    # Each script is a model once its check has answered, and was asked once.
    assert outcomes == [None, "stopped", waited_for]
    for name, script in (("slowa", timed_out), ("slowb", waited_for)):
        assert sea_commands.model_seas(name) == {name: script}
        assert script.with_name("asked").read_text() == "x\n", "the method ran a second time"


def _deciding_on(thread: threading.Thread, frame_locals: dict[str, Any]) -> bool:
    """Whether *thread* enters the ``locked_call`` in which a lookup, its wait over, resolves
    the check it waited for (:func:`sea_commands._model_check_result`)."""
    return (threading.current_thread() is thread
            and frame_locals.get("fn") is sea_commands._model_check_result)


def test_a_lookup_is_held_neither_by_edits_of_its_picker_nor_by_a_stop_in_its_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review S10-RR1: a Stop raised where ``Thread.start()`` had taken the lock of the
    check's ``_started`` event left that lock held (gh-74174), and the check waiting for it
    for good.  Review S10-RR2: a task's lookup followed every check that replaced the one
    it waited for, each for a timeout of its own: a script edited again and again held it
    without end."""
    folder = tmp_path / "seas"
    outcomes: list[object] = []
    lookups = [
        threading.Thread(target=_model_seas_into, args=("slow", outcomes), daemon=True)
        for _ in range(2)
    ]
    gate, release = os.pipe()
    try:
        source = _GATED_REGISTRATION.replace("GATE", str(gate))
        quick = write_sea(folder, "quick", _ROUTER_TRUE)
        slow = write_sea(folder, "slow", source)
        _write_seas_md([str(folder)])
        sea_commands.refresh_registry()
        before = set(threading.enumerate())
        profile = sys.getprofile()
        sys.setprofile(stop_as_it_takes_its_lock(
            threading.Event.wait, threading.Thread.start, sea_commands._model_check))
        try:
            with pytest.raises(KeyboardInterrupt):
                sea_commands.model_seas("quick")
        finally:
            sys.setprofile(profile)
        assert stranded_threads(before) == []
        assert sea_commands.model_seas("quick") == {"quick": quick}
        # The first lookup has 1 s and is held where it decides, its wait over, until the
        # replacement (60 s) runs: one that followed the replacement past its own deadline
        # would still be waiting when it is joined.
        monkeypatch.setattr(sea_commands, "MODEL_CHECK_TIMEOUT_SECONDS", 1.0)
        deciding = Pause(locked_call.__code__, partial(_deciding_on, lookups[0]))
        with Pauses(deciding):
            lookups[0].start()
            assert deciding.paused.wait(30), "the first lookup never ended its wait"
            # The original check read the script before it is edited, so the edit outdates it.
            _wait_for(_log_reads(slow.with_name("asked"), "x\n"))
            monkeypatch.setattr(sea_commands, "MODEL_CHECK_TIMEOUT_SECONDS", 60.0)
            slow.write_text(source + "# edited\n", encoding="utf-8")
            lookups[1].start()  # finds the check outdated and starts one on the new text
            _wait_for(_log_reads(slow.with_name("asked"), "x\nx\n"))
            deciding.release()
            lookups[0].join(15)
        assert not deciding.expired
        assert not lookups[0].is_alive(), "waited for the new check"
        assert outcomes[0] is None
    finally:
        os.write(release, b"x" * 8)  # a byte for each call there may have been
        checks = [
            thread for thread in threading.enumerate()
            if isinstance(thread, sea_commands._ModelCheck)
            and thread.sea_path == folder / "slow" / "slow_sea.py"
        ]
        for thread in (*lookups, *checks):
            if thread.ident is not None:
                thread.join(10)
        os.close(gate)
        os.close(release)


def test_a_second_name_for_the_sea_class_is_not_a_second_class(tmp_path: Path) -> None:
    """``Main = Sea`` binds the one class twice; two classes are still refused."""
    sea = tmp_path / "alias_sea.py"
    sea.write_text(_ROUTER_TRUE + "\nMain = Sea\n", encoding="utf-8")
    assert type(sea_commands.load_sea(sea)).__name__ == "Sea"
    sea.write_text(_ROUTER_TRUE + "\nclass Other(Sea):\n    pass\n", encoding="utf-8")
    with pytest.raises(sea_commands.SeaError, match="found Sea, Other"):
        sea_commands.load_sea(sea)


@posix_only("a file name that is not UTF-8")
def test_a_sea_under_a_folder_whose_name_is_not_utf8_loads(tmp_path: Path) -> None:
    """The loader names the module after the path's bytes, whatever their encoding."""
    folder = Path(os.fsdecode(os.fsencode(tmp_path) + b"/caf\xe9"))
    try:
        folder.mkdir()
    except OSError:
        pytest.skip("this file system refuses a name that is not UTF-8")
    sea = folder / "odd_sea.py"
    sea.write_bytes(_ROUTER_TRUE.encode("utf-8"))
    assert type(sea_commands.load_sea(sea)).__name__ == "Sea"


@posix_only("a doubled separator in a sys.path entry")
def test_model_seas_rereads_a_parent_imported_through_a_doubled_separator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edited parent module is re-read though its ``__file__`` spells the path ``a//b``."""
    lib = tmp_path / "lib"
    lib.mkdir()
    parent = lib / "s12_doubled_parent.py"
    parent.write_bytes(_ROUTER_TRUE.encode("utf-8"))
    monkeypatch.syspath_prepend(f"{tmp_path}//lib")
    folder = tmp_path / "seas"
    source = "from s12_doubled_parent import Sea as Parent\n\n\nclass Kid(Parent):\n    pass\n"
    kid = write_sea(folder, "kid", source)
    _write_seas_md([str(folder)])
    sea_commands.refresh_registry()
    try:
        assert sea_commands.model_sea("kid") == kid
        assert "//" in str(sys.modules["s12_doubled_parent"].__file__)
        stamp = parent.stat().st_mtime_ns
        parent.write_bytes(_ROUTER_FALSE.encode("utf-8"))
        os.utime(parent, ns=(stamp + 100, stamp + 100))
        assert sea_commands.model_sea("kid") is None
    finally:
        sys.modules.pop("s12_doubled_parent", None)


@posix_only("chmod-based read denial")
@pytest.mark.skipif(is_root(), reason="root reads unreadable files")
def test_model_seas_rereads_a_base_once_it_can_be_read(tmp_path: Path) -> None:
    """A base that could not be read when its SEA was loaded is read once it can be.

    ``chmod`` changes no revision stamp, so the verdict cache watches a
    file it cannot read as unreadable, not by its stamp.
    """
    folder = tmp_path / "seas"
    parent = write_sea(folder, "parent", _ROUTER_TRUE)
    source = (
        "from kiss.agents.sorcar.sea_commands import sea_class\n\n\n"
        "class Kid(sea_class('parent')):\n    pass\n"
    )
    kid = write_sea(folder, "kid", source)
    _write_seas_md([str(folder)])
    sea_commands.refresh_registry()
    parent.chmod(0)
    try:
        assert sea_commands.model_sea("kid") is None
    finally:
        parent.chmod(0o644)
    assert sea_commands.model_sea("kid") == kid


_SELF_STR_SEA = '''
from kiss.agents.seas.base.base_sea import BaseSea


class Text(str):
    """A ``str`` whose ``__str__`` returns itself and whose other methods raise."""

    __slots__ = ()

    def __str__(self):
        return self

    def replace(self, *args):
        raise RuntimeError("replace exploded")

    def strip(self, *args):
        raise RuntimeError("strip exploded")


class Sea(BaseSea):
    def description(self):
        return Text("described")

    def prompt(self, task):
        return Text("shaped " + task)

    def system_prompt(self, system_prompt):
        return Text(system_prompt + " more")
'''


def test_text_of_an_untrusted_str_subclass_is_copied_not_called(tmp_path: Path) -> None:
    """What a method returns is an exact ``str`` from then on: no method of the script's
    own subclass runs, not even one whose ``__str__`` returns the instance itself."""
    sea = tmp_path / "text_sea.py"
    sea.write_text(_SELF_STR_SEA, encoding="utf-8")
    loaded = sea_commands.load_sea(sea)
    run = sea_commands.evaluate_sea([loaded], "task {task_id}", "t1")
    shaped = run.system_prompt_hook("base")
    assert (run.prompt, shaped) == ("shaped task t1", "base more")
    assert type(run.prompt) is str and type(shaped) is str
    assert sea_commands.sea_description(loaded) == "described"


_GATED_PICKER = """
import time
from pathlib import Path

from kiss.agents.seas.base.base_sea import BaseSea


class Sea(BaseSea):
    def description(self):
        return 'a picker whose hook waits for the release file'

    def register_as_model(self):
        return True

    def on_picked_as_model(self, work_dir):
        with open(Path(work_dir, 'picked.log'), 'a') as log:
            log.write('LABEL\\n')
        deadline = time.monotonic() + 30
        while not Path(work_dir, 'release').exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        return ''
"""


_PICK_CALLER = "test-pick-caller"
"""The name of a test's own thread that calls :func:`sea_commands.run_picked_hook`."""


def _picked_hook_threads(before: set[threading.Thread]) -> list[threading.Thread]:
    """Return the live ``on_picked_as_model`` threads started since *before* was taken."""
    return [t for t in threading.enumerate() if t not in before and t.name == "sea-picked-hook"]


@pytest.fixture
def hooks(tmp_path: Path) -> Iterator[set[threading.Thread]]:
    """The threads alive before the test; at its end every gated hook and import is let go.

    A test that fails midway leaves hooks waiting for their ``release`` file and imports
    waiting for their ``loaded`` file.  Until every hook thread has ended, the gate of
    each hook or import that has entered is opened, including one that enters only after
    teardown began; the threads must end before the registry is reset.
    """
    before = set(threading.enumerate())
    yield before
    assert wait_for(partial(_hooks_let_go, tmp_path, before), 60), "a picked hook outlived its test"


def _hooks_let_go(root: Path, before: set[threading.Thread]) -> bool:
    """Open the gate of every hook and import under *root* that waits; whether all hook
    threads started since *before*, and the test's own pick callers (which can still start
    one), have ended."""
    for log in root.rglob("picked.log"):
        log.with_name("release").touch()
    for loading in root.rglob("loading"):
        loading.with_name("loaded").touch()
    callers = [t for t in threading.enumerate() if t not in before and t.name == _PICK_CALLER]
    return not callers and not _picked_hook_threads(before)


def test_a_pick_shares_the_hook_run_under_way_instead_of_starting_another(
    tmp_path: Path, hooks: set[threading.Thread],
) -> None:
    """Picks of one SEA and directory share the hook run that is under way.

    Every pick started a daemon thread of its own, so a hook that never
    returned left one blocked thread per pick for the life of the
    daemon.  A waiting pick waits for the run under way; a hook that has
    returned runs again; an edited script is another hook, which the
    blocked run of the old text does not hold back.
    """
    folder = tmp_path / "seas"
    router = write_sea(folder, "gated", _GATED_PICKER.replace("LABEL", "first"))
    _write_seas_md([str(folder)])
    sea_commands.refresh_registry()
    work = tmp_path / "work"
    work.mkdir()
    log, release = work / "picked.log", work / "release"
    before = hooks
    loaded = sea_commands.load_sea(router)
    # The picker handler names the model; a run hands over the SEA it loaded.
    sea_commands.run_picked_hook("gated", str(work), wait=False)
    sea_commands.run_picked_hook("gated", str(work), wait=False, sea=loaded)
    sea_commands.run_picked_hook("gated", str(work), wait=False)
    assert len(_picked_hook_threads(before)) == 1
    _wait_for(_logged(log))
    (running,) = _picked_hook_threads(before)
    waiter = threading.Thread(
        target=sea_commands.run_picked_hook, args=("gated", str(work)), kwargs={"sea": loaded},
        daemon=True, name=_PICK_CALLER,
    )
    waiter.start()
    _wait_for(partial(_joining_check, waiter, running))  # waits for the run under way
    release.touch()
    waiter.join(10)
    assert not waiter.is_alive()
    _wait_for(lambda: not _picked_hook_threads(before))
    assert log.read_text() == "first\n"
    sea_commands.run_picked_hook("gated", str(work))
    assert log.read_text() == "first\nfirst\n"
    release.unlink()
    sea_commands.run_picked_hook("gated", str(work), wait=False)
    _wait_for(lambda: log.read_text() == "first\n" * 3)
    router.write_bytes(_GATED_PICKER.replace("LABEL", "second").encode("utf-8"))
    sea_commands.run_picked_hook("gated", str(work), wait=False)
    _wait_for(lambda: log.read_text() == "first\n" * 3 + "second\n")
    assert len(_picked_hook_threads(before)) == 2
    release.touch()
    _wait_for(lambda: not _picked_hook_threads(before))


def _stop_once_the_thread_is_launched(frame: object, event: str, arg: object) -> None:
    """Profile function of a picking thread: the clock of a Stop that lands in ``Thread.start()``.

    Injects the daemon's Stop into its own thread the moment the hook's thread exists, before
    ``start()`` has seen it run.  Nothing of the product is replaced: the injection is the real
    one, which the pick holds back until the start is over.
    """
    if event == "c_return" and getattr(arg, "__name__", "") == "start_joinable_thread":
        inject_async_exception(threading.get_ident(), KeyboardInterrupt)


@pytest.mark.parametrize(
    "stop",
    [
        _stop_once_the_thread_is_launched,
        stop_as_it_takes_its_lock(
            threading.Event.wait, threading.Thread.start, sea_commands._picked_hook_thread),
    ],
    ids=["launched", "at-its-started-lock"],
)
def test_a_stop_landing_in_the_start_of_the_hook_thread_leaves_one_run(
    tmp_path: Path, stop: Callable[..., None], hooks: set[threading.Thread],
) -> None:
    """A Stop that lands while a pick starts the hook's thread does not let another run start.

    The thread was entered in the table of running hooks only once ``Thread.start()`` had
    returned, so a Stop landing inside it left a running hook no later pick could find, and
    every pick started another.  The interrupted pick's thread either runs the hook as the
    one the later picks share, or finds that a later pick took its place and runs nothing.
    A Stop raised where ``start()`` had taken the lock of the thread's ``_started`` event left
    that lock held (gh-74174): the thread blocked on it for good before it ran anything, one
    more for each pick stopped there.  The start is one step, which a Stop waits for.
    """
    router = write_sea(tmp_path / "seas", "gated", _GATED_PICKER.replace("LABEL", "first"))
    loaded = sea_commands.load_sea(router)
    work = tmp_path / "work"
    work.mkdir()
    before = hooks
    profile = sys.getprofile()
    sys.setprofile(stop)
    try:
        with pytest.raises(KeyboardInterrupt):
            sea_commands.run_picked_hook("gated", str(work), wait=False, sea=loaded)
    finally:
        sys.setprofile(profile)
    sea_commands.run_picked_hook("gated", str(work), wait=False, sea=loaded)
    sea_commands.run_picked_hook("gated", str(work), wait=False, sea=loaded)
    _wait_for(_logged(work / "picked.log"))
    _wait_for(lambda: len(_picked_hook_threads(before)) == 1)
    assert (work / "picked.log").read_text() == "first\n"
    (work / "release").touch()
    _wait_for(lambda: not _picked_hook_threads(before))


def test_a_loaded_sea_is_picked_under_the_revision_it_was_loaded_from(
    tmp_path: Path, hooks: set[threading.Thread],
) -> None:
    """The hook of a script fixed since an older load of it is not held back by that load's run.

    A run loads its SEA and picks it later.  The pick was keyed by the revision the file had
    when it was picked, so the stuck hook of a SEA loaded before an edit held the key of the
    edited script, and the pick of the fixed SEA shared that run instead of running its own.
    """
    router = write_sea(tmp_path / "seas", "gated", _GATED_PICKER.replace("LABEL", "first"))
    work = tmp_path / "work"
    work.mkdir()
    log = work / "picked.log"
    before = hooks
    old = sea_commands.load_sea(router)
    router.write_bytes(_GATED_PICKER.replace("LABEL", "second").encode("utf-8"))
    new = sea_commands.load_sea(router)
    sea_commands.run_picked_hook("gated", str(work), wait=False, sea=old)
    _wait_for(_logged(log))
    sea_commands.run_picked_hook("gated", str(work), wait=False, sea=new)
    _wait_for(lambda: log.read_text() == "first\nsecond\n")
    sea_commands.run_picked_hook("gated", str(work), wait=False, sea=old)
    sea_commands.run_picked_hook("gated", str(work), wait=False, sea=new)
    assert len(_picked_hook_threads(before)) == 2
    (work / "release").touch()
    _wait_for(lambda: not _picked_hook_threads(before))
    assert log.read_text() == "first\nsecond\n"


def test_a_script_with_the_text_of_another_runs_its_own_hook(
    tmp_path: Path, hooks: set[threading.Thread],
) -> None:
    """A hook run is shared by the picks of one script, not by two scripts of one text.

    Picks were keyed by the model, the directory and the revision of the text alone.  A
    command registered anew from another folder with the same bytes, or one text loaded from
    two paths, shared the stuck hook of the first file: the hook of the second, which may
    read its own ``self.path`` and the files beside it, never ran (audit 2026-11-21, S11/F4).
    The picks of one file still share its run, by name or loaded, however its path is spelt.
    """
    source = _GATED_PICKER.replace("LABEL", "same")
    old, new = (write_sea(tmp_path / folder, "gated", source) for folder in ("old", "new"))
    by_name, loaded = tmp_path / "by_name", tmp_path / "loaded"
    by_name.mkdir()
    loaded.mkdir()
    before = hooks
    for router, logged in ((old, "same\n"), (new, "same\nsame\n")):
        _write_seas_md([str(router.parent.parent)])
        sea_commands.refresh_registry()
        sea_commands.run_picked_hook("gated", str(by_name), wait=False)
        sea_commands.run_picked_hook(
            "gated", str(loaded), wait=False, sea=sea_commands.load_sea(router)
        )
        _wait_for(_log_reads(by_name / "picked.log", logged))
        _wait_for(_log_reads(loaded / "picked.log", logged))
    assert len(_picked_hook_threads(before)) == 4
    link = tmp_path / "link"
    link.symlink_to(old.parent, target_is_directory=True)
    sea_commands.run_picked_hook("gated", str(loaded), wait=False)
    sea_commands.run_picked_hook(
        "gated", str(by_name), wait=False, sea=sea_commands.load_sea(link / old.name)
    )
    assert len(_picked_hook_threads(before)) == 4
    for work in (by_name, loaded):
        assert (work / "picked.log").read_text() == "same\nsame\n"
        (work / "release").touch()
    _wait_for(lambda: not _picked_hook_threads(before))


_GATED_PICKER_WITH_A_GATED_IMPORT = _GATED_PICKER + """
Path(__file__).with_name('loading').touch()
deadline = time.monotonic() + 30
while not Path(__file__).with_name('loaded').exists() and time.monotonic() < deadline:
    time.sleep(0.01)
"""


@pytest.mark.parametrize("retarget", [False, True])
def test_a_load_that_waited_for_another_is_picked_under_the_text_it_ran(
    tmp_path: Path, retarget: bool, hooks: set[threading.Thread],
) -> None:
    """A SEA is picked under the revision of the text that ran, however long its load waited.

    The revision was the file's stamp, read before the load waited for another load of the
    same script to end.  A script edited during that wait ran its new text under the old
    revision, so its pick shared the stuck hook of the old text and its own hook never ran.
    The load the edit overtook ran the old text, though it ended after the edit: it shares
    the old run.
    """
    source = _GATED_PICKER_WITH_A_GATED_IMPORT
    router = write_sea(tmp_path / "seas", "gated", source.replace("LABEL", "first"))
    if retarget:
        link = router.with_name("linked_sea.py")
        link.symlink_to(router.name)
        router = link
    loading, loaded = router.with_name("loading"), router.with_name("loaded")
    work = tmp_path / "work"
    work.mkdir()
    log = work / "picked.log"
    before = hooks
    loaded.touch()
    sea_commands.run_picked_hook("gated", str(work), wait=False, sea=sea_commands.load_sea(router))
    _wait_for(_logged(log))
    loaded.unlink()
    loading.unlink()
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="gated-load") as pool:
        try:
            overtaken = pool.submit(sea_commands.load_sea, router)
            _wait_for(loading.exists)
            waiting = pool.submit(sea_commands.load_sea, router)
            # The overtaken load executes the import; the only loader waiting is the second.
            _wait_for(lambda: any(
                sea_settings._waited_module(thread.ident) for thread in threading.enumerate()
                if thread.name.startswith("gated-load")
            ))
            revised = router.with_name("revised_sea.py") if retarget else router
            _publish(revised, source.replace("LABEL", "second"))
            if retarget:
                _relink(router, revised.name)
        finally:
            loaded.touch()
        for sea in (overtaken.result(10), waiting.result(10)):
            sea_commands.run_picked_hook("gated", str(work), wait=False, sea=sea)
    _wait_for(lambda: log.read_text() == "first\nsecond\n")
    assert len(_picked_hook_threads(before)) == 2
    (work / "release").touch()
    _wait_for(lambda: not _picked_hook_threads(before))
    assert log.read_text() == "first\nsecond\n"


def test_a_script_loaded_through_a_link_is_the_file_its_text_was_read_from(
    tmp_path: Path, hooks: set[threading.Thread],
) -> None:
    """A loaded SEA is picked as the file its text was read from, whatever its link names since.

    The file was resolved once the SEA had been constructed.  A link switched to another
    script of the same text while the first was still being imported made the loaded SEA that
    other script: its stuck hook held back the hook of the script the link named by then,
    which never ran (audit 2026-11-21, S11/F4).  A pick of the first file still shares its run.
    """
    source = _GATED_PICKER_WITH_A_GATED_IMPORT.replace("LABEL", "same")
    old, new = (write_sea(tmp_path / folder, "gated", source) for folder in ("old", "new"))
    link = tmp_path / "link"
    link.symlink_to(old.parent, target_is_directory=True)
    work = tmp_path / "work"
    work.mkdir()
    log = work / "picked.log"
    before = hooks
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            through_link = pool.submit(sea_commands.load_sea, link / old.name)
            _wait_for(old.with_name("loading").exists)
            _relink(link, new.parent)
        finally:
            for router in (old, new):
                router.with_name("loaded").touch()
        loaded_old = through_link.result(10)
    sea_commands.run_picked_hook("gated", str(work), wait=False, sea=loaded_old)
    _wait_for(_log_reads(log, "same\n"))
    sea_commands.run_picked_hook("gated", str(work), wait=False, sea=sea_commands.load_sea(new))
    _wait_for(_log_reads(log, "same\nsame\n"))
    sea_commands.run_picked_hook("gated", str(work), wait=False, sea=sea_commands.load_sea(old))
    assert len(_picked_hook_threads(before)) == 2
    (work / "release").touch()
    _wait_for(lambda: not _picked_hook_threads(before))
    assert log.read_text() == "same\nsame\n"


def test_an_edit_that_keeps_the_stamp_of_the_file_runs_its_own_hook(
    tmp_path: Path, hooks: set[threading.Thread],
) -> None:
    """The revision a pick is keyed by is the script's text, not what a ``stat`` of it shows.

    Two writes of one size within one tick of the file system's clock, or an edit by a tool
    that puts the old time back, leave the size, the time and the inode as they were.  Picks
    were keyed by those, so the fixed script shared the stuck hook of its old text.
    """
    folder = tmp_path / "seas"
    router = write_sea(folder, "gated", _GATED_PICKER.replace("LABEL", "one"))
    _write_seas_md([str(folder)])
    work = tmp_path / "work"
    work.mkdir()
    log = work / "picked.log"
    before = hooks
    stat = router.stat()
    sea_commands.run_picked_hook("gated", str(work), wait=False)
    _wait_for(_logged(log))
    router.write_bytes(_GATED_PICKER.replace("LABEL", "two").encode("utf-8"))
    os.utime(router, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert sea_settings.file_stamp(router) == (stat.st_mtime_ns, stat.st_size, stat.st_ino)
    sea_commands.run_picked_hook("gated", str(work), wait=False)
    _wait_for(lambda: log.read_text() == "one\ntwo\n")
    (work / "release").touch()
    _wait_for(lambda: not _picked_hook_threads(before))


_PICKER_WITH_A_GATED_IMPORT = """
import time
from pathlib import Path

from kiss.agents.seas.base.base_sea import BaseSea

Path(__file__).with_name('loading').touch()
deadline = time.monotonic() + 30
while not Path(__file__).with_name('loaded').exists() and time.monotonic() < deadline:
    time.sleep(0.01)


class Sea(BaseSea):
    def description(self):
        return 'a picker whose import waits for the loaded file'

    def register_as_model(self):
        return True
"""


def test_a_pick_by_name_runs_under_the_revision_its_thread_loads(
    tmp_path: Path, hooks: set[threading.Thread],
) -> None:
    """Picks by name of one script revision share one run, whatever the registry held before.

    On a registry not yet filled the first pick was keyed without a revision and the second
    with one, so both ran the hook.  And a script edited between a pick and the load on its
    thread ran its new text under the old revision's key, where the next pick did not find it.
    """
    folder = tmp_path / "seas"
    router = write_sea(folder, "gated", _GATED_PICKER.replace("LABEL", "first"))
    _write_seas_md([str(folder)])
    work = tmp_path / "work"
    work.mkdir()
    log, release = work / "picked.log", work / "release"
    before = hooks
    sea_commands.run_picked_hook("gated", str(work), wait=False)
    _wait_for(_logged(log))
    sea_commands.run_picked_hook("gated", str(work), wait=False)
    assert len(_picked_hook_threads(before)) == 1
    release.touch()
    _wait_for(lambda: not _picked_hook_threads(before))
    assert log.read_text() == "first\n"
    # A pick whose thread is still importing the script when the script is edited.
    release.unlink()
    router.write_bytes(_PICKER_WITH_A_GATED_IMPORT.encode("utf-8"))
    sea_commands.run_picked_hook("gated", str(work), wait=False)
    _wait_for(router.with_name("loading").exists)
    router.write_bytes(_GATED_PICKER.replace("LABEL", "second").encode("utf-8"))
    router.with_name("loaded").touch()
    _wait_for(lambda: log.read_text() == "first\nsecond\n")
    sea_commands.run_picked_hook("gated", str(work), wait=False)
    release.touch()
    _wait_for(lambda: not _picked_hook_threads(before))
    assert log.read_text() == "first\nsecond\n"
    # A name that is no command has no hook: no thread is started for it.
    sea_commands.run_picked_hook("no-such-model", str(work), wait=False)
    assert not _picked_hook_threads(before)
    # Nor has a command whose SEA does not register as a model: its thread runs nothing.
    router.write_bytes(_GATED_PICKER.replace("return True", "return False").encode("utf-8"))
    sea_commands.run_picked_hook("gated", str(work))
    assert log.read_text() == "first\nsecond\n"
    # Nor has a script that is gone by the time it is picked: nothing is left to read or run.
    router.unlink()
    sea_commands.run_picked_hook("gated", str(work))
    assert log.read_text() == "first\nsecond\n" and not _picked_hook_threads(before)


def _first_frame(ws: Any, event: str, seconds: float = 30.0) -> dict[str, Any]:
    """Return the first *event* frame *ws* receives within *seconds* in all.

    Raises:
        TimeoutError: No such frame came in time, however many others did.
    """
    deadline = time.monotonic() + seconds
    while (left := deadline - time.monotonic()) > 0:
        frame: dict[str, Any] = json.loads(ws.recv(timeout=left))
        if frame.get("type") == event:
            return frame
    raise TimeoutError(f"no {event!r} frame in {seconds} s")


def daemon_answer(daemon: RemoteDaemon, command: dict[str, Any], event: str) -> dict[str, Any]:
    """Send *command* to *daemon* over its local endpoint and return its first *event* frame."""
    ws = local_endpoint.connect(daemon.home / local_endpoint.LOCAL_ENDPOINT_FILE)
    try:
        ws.send(json.dumps(command))
        return _first_frame(ws, event)
    finally:
        ws.close()


_RELEASE_PICK = """
import json, sys
from kiss.agents.sorcar import sea_commands
from kiss.server import sidebar_panels
before = sorted(job["name"] for job in sidebar_panels.cron_jobs_report())
sea_commands.run_picked_hook("autorouter", sys.argv[1])
print(json.dumps({
    "hooks_left": len(sea_commands._picked_hooks),
    "before": before,
    "after": sorted(job["name"] for job in sidebar_panels.cron_jobs_report()),
}))
"""


def test_a_daemon_run_as_a_release_offers_the_released_commands_only(tmp_path: Path) -> None:
    """A daemon started with ``KISS_SINGULARITY=0`` lists the commands of a release, no others.

    Asked over its API as the composer's ``/`` popup asks, whatever
    private package the checkout it runs from holds; and a pick of
    ``autorouter`` as a tab's model schedules no job there.
    """
    daemon = start_remote_daemon(
        tmp_path / "home", env={"KISS_SINGULARITY": "0", "HOME": str(tmp_path)},
    )
    try:
        listed = daemon_answer(daemon, {"type": "getSeaCommands"}, "seaCommands")["commands"]
        pick_autorouter(daemon, str(tmp_path))
    finally:
        daemon.stop()
    assert listed == sorted(sea_commands.bundled_commands(private=False))
    # The daemon runs the hook of a pick on a thread and tells nobody when it is done, so
    # the hook is run where it can be waited for: a release process of its own.
    env = {**os.environ, "KISS_SINGULARITY": "0", "HOME": str(tmp_path),
           "KISS_HOME": str(tmp_path / "hook-home")}
    ran = subprocess.run(
        [sys.executable, "-c", _RELEASE_PICK, str(tmp_path)], env=env, cwd=tmp_path,
        capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, check=True,
    )
    outcome = json.loads(ran.stdout.splitlines()[-1])
    assert outcome["hooks_left"] == 0, ran.stderr
    assert outcome["after"] == outcome["before"]


def cron_job_names(daemon: RemoteDaemon) -> list[str]:
    """Return the names of the cron jobs *daemon* lists, its own start-up jobs included."""
    jobs = daemon_answer(daemon, {"type": "getCronJobs"}, "cronJobs")["jobs"]
    return sorted(job["name"] for job in jobs)


def pick_autorouter(daemon: RemoteDaemon, work_dir: str) -> None:
    """Open a tab on *daemon* in *work_dir* and pick ``autorouter`` as its model.

    The two commands go over one connection, followed by a third whose
    answer is awaited: the daemon has read both by then.
    """
    ws = local_endpoint.connect(daemon.home / local_endpoint.LOCAL_ENDPOINT_FILE)
    try:
        for command in (
            {"type": "openTab", "tabId": "pick", "title": "t", "workDir": work_dir},
            {"type": "selectModel", "tabId": "pick", "model": "autorouter"},
            {"type": "getSeaCommands"},
        ):
            ws.send(json.dumps(command))
        _first_frame(ws, "seaCommands")
    finally:
        ws.close()
