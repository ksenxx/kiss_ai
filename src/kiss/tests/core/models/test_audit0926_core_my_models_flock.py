# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-09-26 (core): ``MY_MODELS.json`` edits use ``exclusive_file_lock``.

``model_info._my_models_flock`` inlined its own open / ``lock_exclusive``
/ ``try: ... finally: unlock`` sequence, a copy of
``file_lock.exclusive_file_lock`` that the 2026-09-24 audit had already
folded out of ``user_config``.  It now delegates to the helper.  The
contract the custom-model CRUD relies on is pinned end to end with real
processes sharing one home directory:

* two processes adding models concurrently never drop each other's entry;
* the sidecar lock is released after each edit, so a later edit in the
  same process (and a delete) still goes through;
* the sidecar lives next to the registry, never on the registry itself;
* two homes whose registries are links to one file edit it under one lock;
* an edit publishes only over the file it read, as it read it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from kiss.tests.conftest import posix_only

_WORKER = r"""
import os, sys, time
from kiss.core.models.model_info import save_custom_model
tag, ready_file, start_file, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
open(ready_file, "w").close()
deadline = time.monotonic() + 60
while not os.path.exists(start_file):
    if time.monotonic() > deadline:
        sys.exit(2)
    time.sleep(0.001)
for i in range(n):
    err = save_custom_model(f"audit-{tag}-{i}", endpoint="http://127.0.0.1:1/v1")
    if err is not None:
        print(err, file=sys.stderr)
        sys.exit(3)
"""


def _home_env(home: Path) -> dict[str, str]:
    """Return the environment of a child whose registry is ``home/.kiss/MY_MODELS.json``.

    The registry lives in ``$KISS_HOME`` (``~/.kiss`` by default), so the
    test runner's own ``KISS_HOME`` is dropped: ``HOME`` alone decides.
    """
    env = dict(os.environ, HOME=str(home), USERPROFILE=str(home))
    env.pop("KISS_HOME", None)
    return env


def _run_workers(homes: dict[str, Path], n: int) -> None:
    """Start one ``save_custom_model`` worker per tag, release them together, and wait.

    Each worker writes its ready marker once it has imported ``model_info``;
    the start marker is written only after every worker is ready, so the
    saves of both run at the same time.  Every child is killed and reaped
    before this returns, whatever fails.
    """
    signals = next(iter(homes.values()))
    start_file = signals / "start"
    ready = {tag: signals / f"ready-{tag}" for tag in homes}
    procs: list[subprocess.Popen[bytes]] = []
    try:
        for tag, home in homes.items():
            argv = [_WORKER, tag, str(ready[tag]), str(start_file), str(n)]
            procs.append(
                subprocess.Popen(
                    [sys.executable, "-c", *argv],
                    env=_home_env(home),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            )
        deadline = time.monotonic() + 60
        while not all(path.exists() for path in ready.values()):
            assert all(proc.poll() is None for proc in procs), "a worker exited early"
            assert time.monotonic() < deadline, "workers never became ready"
            time.sleep(0.01)
        start_file.write_text("go")
        errors = [proc.communicate(timeout=180)[1] for proc in procs]
    finally:
        for proc in procs:
            proc.kill()
            proc.communicate()
    for proc, err in zip(procs, errors, strict=True):
        assert proc.returncode == 0, err.decode(errors="replace")


def test_concurrent_processes_never_drop_a_custom_model() -> None:
    """Every model added by either process survives in ``MY_MODELS.json``."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        home = Path(tmp_dir)
        _run_workers({"a": home, "b": home}, n=25)
        registry = home / ".kiss" / "MY_MODELS.json"
        names = set(json.loads(registry.read_text(encoding="utf-8")))
        expected = {f"audit-{tag}-{i}" for tag in ("a", "b") for i in range(25)}
        assert expected <= names
        assert (home / ".kiss" / ".MY_MODELS.json.kiss.lock").is_file()


@posix_only("symlinks need no privilege")
def test_two_homes_linking_one_registry_never_drop_a_custom_model() -> None:
    """Two homes whose ``MY_MODELS.json`` link one file edit that file under one lock.

    An edit is written through the link, and each home's writer locked the
    sidecar of its own link: both read the same snapshot of the linked file
    and the later write dropped the other's model.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        shared = Path(tmp_dir) / "shared.json"
        shared.write_text("{}\n", encoding="utf-8")
        homes = {tag: Path(tmp_dir) / tag for tag in ("a", "b")}
        links = [home / ".kiss" / "MY_MODELS.json" for home in homes.values()]
        for link in links:
            link.parent.mkdir(parents=True)
            link.symlink_to(shared)
        _run_workers(homes, n=25)
        names = set(json.loads(shared.read_text(encoding="utf-8")))
        assert {f"audit-{tag}-{i}" for tag in homes for i in range(25)} <= names
        assert all(link.is_symlink() for link in links)


_EDIT_THROUGH_A_CHANGE = r"""
import json, os, sys
from kiss.core.models import model_info as mi

edit, change = sys.argv[1:]
registry = mi.USER_MY_MODELS_PATH
other = registry.with_name("other-home.json")
registry.write_text(json.dumps({"local": {}}), encoding="utf-8")
other.write_text(json.dumps({"other": {}}), encoding="utf-8")


def change_as_the_edit_publishes(frame, event, arg):
    # Schedules only: the edit has read the registry and is about to write it.
    if frame.f_code is mi._write_my_models_file.__code__:
        sys.settrace(None)
        if change == "deleted":
            registry.unlink()
            return
        staged = registry.with_name("staged")
        if change == "linked":
            staged.symlink_to(other)
        else:
            staged.write_text(json.dumps({"local": {}, "by-hand": {}}), encoding="utf-8")
        os.replace(staged, registry)


def run_edit():
    if edit == "save":
        return mi.save_custom_model("panel", "http://127.0.0.1:1/v1")
    return mi.delete_custom_model("local")


def names(path):
    return sorted(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else None


sys.settrace(change_as_the_edit_publishes)
try:
    refused = run_edit()
finally:
    sys.settrace(None)
state = [refused, registry.is_symlink(), names(registry), names(other)]
print(json.dumps([*state, run_edit(), registry.is_symlink(), names(registry)]))
"""


@posix_only("symlinks need no privilege")
@pytest.mark.parametrize("edit", ["save", "delete"])
@pytest.mark.parametrize("change", ["linked", "saved-by-hand", "deleted"])
def test_an_edit_never_publishes_over_a_registry_changed_since_it_was_read(
    tmp_path: Path, edit: str, change: str
) -> None:
    """A registry replaced between an edit's read and its write is left as it is.

    The edit read the regular ``MY_MODELS.json`` under its sidecar lock.
    Before it wrote, a dotfile manager replaced the file with a link to
    another home's registry, or the user saved it by hand.  The write
    followed the new link and put the old snapshot over that other
    registry, whose lock was never taken (the hand save was replaced the
    same way), and the edit reported success.  It is refused now, with
    both files as they were, and goes through when it is made again.
    A registry deleted meanwhile stays deleted: the check before the
    write seeded a default file there and took it for the one read.
    """
    result = subprocess.run(
        [sys.executable, "-c", _EDIT_THROUGH_A_CHANGE, edit, change],
        env=dict(os.environ, KISS_HOME=str(tmp_path)),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    refused, linked, registry, other, retried, still_linked, final = json.loads(result.stdout)
    assert "changed" in refused
    assert other == ["other"]
    if change == "deleted":
        assert registry is None
        return
    assert linked == (change == "linked")
    assert registry == (other if linked else ["by-hand", "local"])
    assert (retried, still_linked) == (None, linked)
    assert final == sorted({*registry, "panel"} if edit == "save" else {*registry} - {"local"})


_SEQUENTIAL = r"""
import json
from pathlib import Path
from kiss.core.models.model_info import (
    USER_MY_MODELS_PATH, delete_custom_model, save_custom_model,
)
assert save_custom_model("audit-one", endpoint="http://127.0.0.1:1/v1") is None
assert save_custom_model("audit-two", endpoint="http://127.0.0.1:1/v1") is None
assert save_custom_model("audit-three", original_name="audit-one") is None
assert delete_custom_model("audit-two") is None
names = set(json.loads(USER_MY_MODELS_PATH.read_text(encoding="utf-8")))
assert "audit-three" in names and not names & {"audit-one", "audit-two"}, names
print("ok")
"""


def test_lock_released_between_edits_in_one_process() -> None:
    """Back-to-back add / rename / delete in one process never self-deadlock."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        result = subprocess.run(
            [sys.executable, "-c", _SEQUENTIAL],
            env=_home_env(Path(tmp_dir)),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "ok"
        assert (Path(tmp_dir) / ".kiss" / "MY_MODELS.json").is_file()
