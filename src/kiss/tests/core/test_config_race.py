# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Race-condition regression test for ``user_config.save_config``.

``save_config`` performs a read-modify-write on ``~/.kiss/config.json``:
it loads the existing file, overlays the caller's keys, and atomically
replaces the file.  When several threads call it concurrently (e.g. an
agent's ``update_settings`` tool persisting ``last_model`` while the VS
Code command handler persists a settings toggle), each thread reads the
SAME old file, applies ONLY its own key, and the last ``os.replace``
wins — silently dropping every other thread's update (a lost-update
race).

The test holds one writer at the entry of ``atomic_write_text`` (it has
read the old file and merged its key, but not published), lets every
other writer run meanwhile, then releases it and asserts that every
writer's value survives.  The cross-process form of the same property
is in ``test_bughunt4_config_cross_process.py``.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
import unittest
from functools import partial
from pathlib import Path
from typing import Any

import kiss.core.user_config as vc
from kiss.core.utils import atomic_write_text
from kiss.tests.server.pause import Pause, on_thread

_DISTINCT_WRITES: dict[str, Any] = {
    "max_budget": 222,
    "custom_endpoint": "http://endpoint.example",
    "custom_headers": "X-Race:1",
    "custom_api_key": "race-api-key",
    "remote_password": "racepassword",
    "work_dir": "/race/work/dir",
    "last_model": "race-model",
    "auto_commit_mode": False,
    # ``is_parallel`` used to be here; it is now a retired key that
    # save_config purges on sight, so a live extension-owned key that
    # is genuinely read at runtime takes its place.
    "tunnel_token": "race-tunnel-token",
    "is_worktree": False,
    "use_web_browser": False,
}


def _write(key: str, value: Any, errors: list[BaseException]) -> None:
    """Persist one key, recording what it raised."""
    try:
        vc.save_config({key: value})
    except BaseException as exc:  # pragma: no cover - reported by the assertion
        errors.append(exc)


class TestSaveConfigConcurrencyNoLostUpdate(unittest.TestCase):
    """Concurrent ``save_config`` calls must not lose updates."""

    def setUp(self) -> None:
        self._orig_dir = vc.CONFIG_DIR
        self._orig_path = vc.CONFIG_PATH
        self._tmpdir = tempfile.mkdtemp()
        vc.CONFIG_DIR = Path(self._tmpdir)
        vc.CONFIG_PATH = Path(self._tmpdir) / "config.json"

    def tearDown(self) -> None:
        vc.CONFIG_DIR = self._orig_dir
        vc.CONFIG_PATH = self._orig_path
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_concurrent_writes_all_survive(self) -> None:
        vc.save_config({"max_budget": 100})
        errors: list[BaseException] = []
        (first_key, first_value), *rest = _DISTINCT_WRITES.items()
        # Daemon threads: a writer stuck in save_config fails the test
        # below and must not then hold up the interpreter's exit.
        first = threading.Thread(
            target=_write, args=(first_key, first_value, errors), daemon=True
        )
        others = [
            threading.Thread(target=_write, args=(k, v, errors), daemon=True)
            for k, v in rest
        ]

        with Pause(atomic_write_text.__code__, partial(on_thread, first)) as held:
            first.start()
            assert held.paused.wait(30), "the first writer never reached its publish"
            for t in others:
                t.start()
            # Without the lock every other writer publishes now, and the
            # held writer's stale merge then overwrites them all.  With
            # it they wait for the held writer: give them half a second.
            deadline = time.monotonic() + 0.5
            for t in others:
                t.join(max(0.0, deadline - time.monotonic()))
            held.release()
            for t in [first, *others]:
                t.join(30)
                assert not t.is_alive(), "a save_config call never returned"
        assert not held.expired

        assert not errors, f"writer threads raised: {errors}"
        cfg = vc.load_config()
        missing = {k: v for k, v in _DISTINCT_WRITES.items() if cfg.get(k) != v}
        assert not missing, (
            f"lost updates from concurrent save_config: {missing} "
            f"(config on disk: { {k: cfg.get(k) for k in _DISTINCT_WRITES} })"
        )


if __name__ == "__main__":
    unittest.main()
