# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``read_bytes_waiting_for_writer`` rides out Windows's non-atomic replace.

``os.replace`` on Windows unlinks the old name before the staged file
takes it, so a reader racing :func:`atomic_write_text` can get
``FileNotFoundError`` for a file that is never meant to be missing (seen
on a loaded Windows VM: a hot reader of ``cron/jobs.json`` found "no such
file" on most of its reads and the cron store looked empty).  The reader
now waits while the writer's staged ``.<name>-<32 hex digits>`` sibling
exists; a file that is genuinely absent still raises at once, on every
platform.

A write through a link looks for the same sibling, beside the file the
link names, before it takes the link for a dangling one, and the deploy
writer (``scripts/remote_config.py``) stages under the same name.
"""

from __future__ import annotations

import functools
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from kiss.core.utils import (
    _publish_in_flight,
    _staged_beside,
    _staging_path,
    atomic_write_text,
    read_bytes_waiting_for_writer,
)
from kiss.scripts import remote_config
from kiss.tests.conftest import posix_only
from kiss.tests.server.pause import Pause


def test_missing_target_with_staged_sibling_waits_for_the_publish(tmp_path: Path) -> None:
    """The gap inside a replace: target gone, its staged sibling present."""
    # Brackets in the name: the sibling check must not treat it as a glob.
    target = tmp_path / "jobs[1].json"
    stage = Path(_staging_path(target))
    stage.write_bytes(b"[1]")
    assert _publish_in_flight(target)
    if os.name != "nt":
        # POSIX replaces atomically, so the gap never exists and nothing
        # is retried: nobody is publishing yet, so this must raise.
        with pytest.raises(FileNotFoundError):
            read_bytes_waiting_for_writer(target)
        os.replace(stage, target)
    else:
        # Held at its second look for the staged file, the read has met the
        # missing target, found the staged file and read again (missing
        # again); the publish ends the gap while it is held.  The pool's exit
        # is bounded: the release at the latest, then the read's own budget.
        looks: list[None] = []
        looking = Pause(
            _publish_in_flight.__code__, functools.partial(_second_look_for, target, looks)
        )
        with ThreadPoolExecutor(max_workers=1) as pool, looking:
            read = pool.submit(read_bytes_waiting_for_writer, target)
            assert looking.paused.wait(30), "the read never looked again for a staged file"
            os.replace(stage, target)
            looking.release()
            assert read.result(timeout=30) == b"[1]"
        assert not looking.expired and len(looks) == 2
    assert target.read_bytes() == b"[1]"


def _looks_for(path: Path, frame_locals: dict[str, Any]) -> bool:
    """Whether the function just entered looks for a staged file of *path*."""
    return bool(frame_locals["path"] == path)


def _second_look_for(path: Path, looks: list[None], frame_locals: dict[str, Any]) -> bool:
    """Whether the function just entered is the second look for a staged file of *path*."""
    if frame_locals["path"] != path:
        return False
    looks.append(None)
    return len(looks) == 2


@pytest.mark.skipif(os.name != "nt", reason="a missing file is read again on Windows only")
def test_a_publish_that_ends_as_the_read_looks_for_it_is_read(tmp_path: Path) -> None:
    """The replace ends between the failed open and the look for its staged file.

    The read is held as that look starts and the staged file published:
    the look finds no staged file any more, and only a look at the target
    made after it tells that the file is there.
    """
    target = tmp_path / "jobs.json"
    stage = Path(_staging_path(target))
    stage.write_bytes(b"[1]")
    looking = Pause(_publish_in_flight.__code__, functools.partial(_looks_for, target))
    with ThreadPoolExecutor(max_workers=1) as pool, looking:
        read = pool.submit(read_bytes_waiting_for_writer, target)
        assert looking.paused.wait(30), "the read never looked for a staged file"
        os.replace(stage, target)
        looking.release()
        assert read.result(timeout=30) == b"[1]"


def test_missing_target_without_staged_sibling_raises_at_once(tmp_path: Path) -> None:
    """A genuinely absent file costs no retry budget (10 s on Windows otherwise)."""
    # Neither the staged file of another target (one whose name begins with
    # this one's included) nor a file that only begins like a staged one counts.
    target = tmp_path / "jobs[1].json"
    for other in ("jobs1.json", "jobs[1].json-old"):
        Path(_staging_path(tmp_path / other)).write_bytes(b"[]")
    (tmp_path / ".jobs[1].json-backup").write_bytes(b"[]")
    assert not _publish_in_flight(target)
    start = time.monotonic()
    with pytest.raises(FileNotFoundError):
        read_bytes_waiting_for_writer(target)
    assert time.monotonic() - start < 1.0


@posix_only("creating a symlink needs no privilege")
def test_a_link_is_published_where_its_file_lives(tmp_path: Path) -> None:
    """A writer that follows a link stages beside the file the link names, under its name.

    Only the directory of the link was looked at: a read through the link
    inside the replace took the file for absent.  (The read itself is made
    again on Windows only, where a test cannot count on making a link.)
    """
    real = tmp_path / "kept" / "settings.json"
    real.parent.mkdir()
    link = tmp_path / "config.json"
    link.symlink_to(real)
    assert not _publish_in_flight(link)
    stage = Path(_staging_path(real))
    stage.write_bytes(b"{}")
    assert _publish_in_flight(link)
    os.replace(stage, real)
    assert not _publish_in_flight(link) and read_bytes_waiting_for_writer(link) == b"{}"


@posix_only("creating a symlink needs no privilege")
def test_a_publish_that_ends_as_a_write_through_a_link_looks_for_it_keeps_the_link(
    tmp_path: Path,
) -> None:
    """The file a link names is published between the two looks of a write through the link.

    The write is held as it starts to look for the staged file, after it
    found no file, and the staged file published: the look finds no
    staged file any more.  The link was then taken for a dangling one and
    replaced, and the file it named kept the other writer's content.
    """
    real = tmp_path.resolve() / "kept" / "settings.json"
    real.parent.mkdir()
    link = tmp_path / "config.json"
    link.symlink_to(real)
    stage = Path(_staging_path(real))
    stage.write_bytes(b"theirs")
    looking = Pause(_staged_beside.__code__, functools.partial(_looks_for, real))
    with ThreadPoolExecutor(max_workers=1) as pool, looking:
        write = pool.submit(atomic_write_text, link, "mine")
        assert looking.paused.wait(30), "the write never looked for a staged file"
        os.replace(stage, real)
        looking.release()
        write.result(timeout=30)
    assert link.is_symlink() and real.read_bytes() == b"mine"


@posix_only("creating a symlink needs no privilege, and a name of 222 bytes fits a path")
def test_a_staged_file_of_a_long_neighbour_is_not_taken_for_this_files(tmp_path: Path) -> None:
    """Names too long for a staging name are cut in it, and neighbours share what is left.

    The staged file of one was taken for a staged file of the others (of
    the file named by the cut itself, too): a link to a missing neighbour
    was kept and the file it names created, where a dangling link is
    replaced, and on Windows a read of the missing neighbour was made
    again for as long as the staged file stood.
    """
    staged, *neighbours = (tmp_path / name for name in ("q" * 222, "q" * 221 + "B", "q" * 221))
    Path(_staging_path(staged)).write_bytes(b"theirs")
    assert _publish_in_flight(staged)
    link = tmp_path / "alias"
    for neighbour in neighbours:
        assert not _publish_in_flight(neighbour)
        link.symlink_to(neighbour)
        atomic_write_text(link, "mine")
        assert not link.is_symlink() and not neighbour.exists()
        link.unlink()


def _publishes(target: Path, frame_locals: dict[str, Any]) -> bool:
    """Whether the replace just entered publishes *target*."""
    return bool(frame_locals["target"] == str(target))


def _assert_a_deploy_is_seen_publishing(config: Path, real: Path) -> None:
    """A deploy to *config*, whose file is *real*, is seen in flight inside its replace."""
    real.write_text('{"max_budget": 7}')
    publishing = Pause(
        remote_config._replace_waiting_for_readers.__code__, functools.partial(_publishes, real)
    )
    with ThreadPoolExecutor(max_workers=1) as pool, publishing:
        deploy = pool.submit(remote_config.configure, str(config), str(real.parent), "secret")
        assert publishing.paused.wait(30), "the deploy never reached its replace"
        assert _publish_in_flight(config)
        publishing.release()
        assert deploy.result(timeout=30) == "secret"
    assert not _publish_in_flight(config)
    assert json.loads(read_bytes_waiting_for_writer(config)) == {
        "max_budget": 7,
        "remote_password": "secret",
        "work_dir": str(real.parent),
    }


def test_a_deploy_publishing_the_config_is_seen_in_flight(tmp_path: Path) -> None:
    """The deploy writer stages ``config.json`` under the name every reader looks for.

    It staged under a name of its own, so a ``config.json`` that was gone for
    an instant inside its replace on Windows read as absent: the web app
    loaded its defaults.
    """
    config = tmp_path / "config.json"
    _assert_a_deploy_is_seen_publishing(config, config)


@posix_only("creating a symlink needs no privilege, and a name of 255 bytes fits a path")
@pytest.mark.parametrize("name", ["c" * 255, "é" * 127], ids=["one-byte", "two-bytes"])
def test_a_deploy_publishing_a_linked_config_of_a_long_name_is_seen_in_flight(
    tmp_path: Path, name: str
) -> None:
    """The deploy writer cuts the name of the file a link names as every reader cuts it.

    It staged under the whole name plus 34 characters, which answered
    ``File name too long`` for a file whose own name is legal but longer
    than 221 bytes.  The second name is cut inside a two-byte character.
    """
    real = tmp_path.resolve() / "dotfiles" / name
    real.parent.mkdir()
    config = tmp_path / "config.json"
    config.symlink_to(real)
    _assert_a_deploy_is_seen_publishing(config, real)
    assert config.is_symlink()
    assert {entry.name for entry in real.parent.iterdir()} == {name, ".config.lock"}


@pytest.mark.skipif(os.name != "nt", reason="the 259-character limit of a path is Windows'")
def test_a_deploy_in_a_folder_too_deep_for_a_staged_name_is_seen_in_flight(tmp_path: Path) -> None:
    """The deploy writer cuts its staged name to what a Windows path leaves it, as every reader.

    A folder of 240 units has room for ``config.json`` and its lock, and
    none for the 35 units of the shortest staged name: the name is cut
    to its digits, and the path given in the extended-length form.
    """
    folder = tmp_path / ("d" * (239 - len(str(tmp_path))))
    folder.mkdir()
    assert len(str(folder)) == 240
    config = folder / "config.json"
    _assert_a_deploy_is_seen_publishing(config, config)
