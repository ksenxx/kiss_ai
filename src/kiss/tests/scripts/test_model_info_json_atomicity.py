# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the ``MODEL_INFO.json`` write/read contract.

Two findings from ``tmp/audit/01-core-models-a.md``:

* **F3** — ``update_models._write_model_info_json`` rewrote the ~200 KB
  catalog with a plain truncating ``Path.write_text`` while
  ``model_info._load_model_info`` did an unguarded ``json.loads`` **at
  import time**.  A kiss process starting while the script was writing
  read ``""`` (or a half-written prefix) and died with a raw
  ``JSONDecodeError`` traceback out of ``import kiss.core.models.model_info``
  instead of running.  The window is milliseconds, but ``run_parallel``
  can start dozens of processes per second against a live checkout.
* **F4** — ``_write_model_info_json`` writes ONLY the catalog path it is
  handed, never a second, implicit location.  The user-local
  ``~/.kiss/MODEL_INFO.json`` copy is owned by the installer (seeded on
  install) and by explicit ``update_models --model-info`` runs (the
  settings panel's "Update Models" button); a repo-catalog write that
  also silently rewrote the user copy would clobber the user's own
  catalog updates.  The regression below pins the single-target
  behaviour.

No mocks, patches or test doubles: real threads, real temp files, and the
real production functions on both sides of the file.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kiss.core.models.model_info import _read_model_info_json
from kiss.scripts.update_models import _write_model_info_json
from kiss.tests.conftest import HOT_READER_PAUSE, TRANSIENT_REPLACE_READ_ERRORS

_ROUNDS = 200


def _catalog(size: int = 600) -> dict[str, dict[str, Any]]:
    """Build a catalog payload the size of the real shipped one."""
    return {
        f"vendor/model-{i:04d}": {
            "context_length": 200000,
            "input_price_per_1M": 1.25,
            "output_price_per_1M": 10.0,
            "fc": True,
            "emb": False,
            "gen": True,
            "comment": "padding so the payload matches the real catalog's size",
        }
        for i in range(size)
    }


class TestWriterNeverPublishesATornFile:
    """F3, writer half: a concurrent reader must always see valid JSON."""

    def test_concurrent_reader_never_sees_partial_json(
        self, tmp_path: Path,
    ) -> None:
        """Rewrite the catalog repeatedly while a real thread reads it."""
        path = tmp_path / "MODEL_INFO.json"
        data = _catalog()
        _write_model_info_json(path, dict(data))
        expected = path.read_text(encoding="utf-8")
        assert len(expected) > 100_000

        done = threading.Event()
        failures: list[str] = []
        reads = [0]

        def reader() -> None:
            try:
                while not done.is_set():
                    time.sleep(HOT_READER_PAUSE)
                    try:
                        text = path.read_text(encoding="utf-8")
                    except TRANSIENT_REPLACE_READ_ERRORS:
                        # Windows only (an empty tuple on POSIX, where every
                        # read error is reported): the instant os.replace
                        # swaps the file in, see the constant's comment.
                        continue
                    reads[0] += 1
                    if text != expected:
                        failures.append(f"read {len(text)} of {len(expected)} characters")
            except BaseException as exc:  # noqa: BLE001 - reported by the test
                failures.append(repr(exc))

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        # At least _ROUNDS rewrites, and more until the reader has sampled
        # the file often enough: on a loaded machine 200 rewrites can be
        # over before a 100 KB read completes a dozen times.
        deadline = time.monotonic() + 60
        rounds = 0
        try:
            while rounds < _ROUNDS or (reads[0] <= 10 and time.monotonic() < deadline):
                _write_model_info_json(path, dict(data))
                rounds += 1
        finally:
            done.set()
            thread.join(timeout=10)

        assert not thread.is_alive(), "the reader thread did not stop"
        assert reads[0] > 10, "the reader thread never got to run"
        assert not failures, (
            f"{len(failures)} torn reads of MODEL_INFO.json during "
            f"{rounds} rewrites, e.g. {failures[0]}"
        )

    def test_write_leaves_no_temp_files_behind(self, tmp_path: Path) -> None:
        """An atomic write must not litter the package directory."""
        path = tmp_path / "MODEL_INFO.json"
        _write_model_info_json(path, _catalog(3))
        _write_model_info_json(path, _catalog(4))

        assert [p.name for p in tmp_path.iterdir()] == ["MODEL_INFO.json"]

    def test_failed_publish_cleans_up_and_propagates(
        self, tmp_path: Path,
    ) -> None:
        """A publish that cannot land must not leave a stage file behind."""
        path = tmp_path / "MODEL_INFO.json"
        # A non-empty directory in the target's place: the staged file is
        # written fine, but os.replace cannot put it there.
        path.mkdir()
        (path / "occupied").write_text("x", encoding="utf-8")

        with pytest.raises(OSError):
            _write_model_info_json(path, _catalog(3))

        assert sorted(p.name for p in tmp_path.iterdir()) == ["MODEL_INFO.json"]

    def test_written_catalog_round_trips_sorted_and_capped(
        self, tmp_path: Path,
    ) -> None:
        """The atomic write must preserve the documented output shape."""
        path = tmp_path / "MODEL_INFO.json"
        data = _catalog(3)
        data["vendor/huge"] = {
            "context_length": 1000000,
            "input_price_per_1M": 1.0,
            "output_price_per_1M": 2.0,
        }
        _write_model_info_json(path, data)

        text = path.read_text(encoding="utf-8")
        raw = json.loads(text)
        assert text.endswith("}\n")
        assert list(raw) == sorted(raw)
        assert raw["vendor/huge"]["context_length"] == 500000


class _RestoreOnFirstFailedRead(logging.Handler):
    """Write *text* back to *path* when the reader logs its first failed attempt.

    Only the catalog reads of the thread that armed it count: a failed read
    elsewhere in the process (another test's thread) must not restore the
    file before this thread has seen it truncated.
    """

    def __init__(self, path: Path, text: str) -> None:
        super().__init__(logging.DEBUG)
        self.path = path
        self.text = text
        self.thread = threading.get_ident()
        self.failed_attempts = 0

    def emit(self, record: logging.LogRecord) -> None:
        """Count a failed read; restore the catalog on the first one."""
        if (
            record.exc_info is None
            or record.thread != self.thread
            or record.funcName != _read_model_info_json.__name__
        ):
            return
        self.failed_attempts += 1
        if self.failed_attempts == 1:
            self.path.write_text(self.text, encoding="utf-8")


class TestReaderToleratesAConcurrentRewrite:
    """F3, reader half: import must not die on a transient torn file.

    The reader-only failure-mode tests (broken/missing/wrong-shape
    catalog) moved to ``tests/core/test_model_info_json_atomicity.py``:
    they depend only on ``kiss.core``.  This one stays because it needs
    the real ``kiss.scripts`` writer on the other side of the file.
    """

    def test_read_retries_through_a_truncation_window(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A file truncated by another writer must be read once restored."""
        path = tmp_path / "MODEL_INFO.json"
        data = _catalog(5)
        _write_model_info_json(path, dict(data))
        good = path.read_text(encoding="utf-8")

        # Exactly the window F3 describes: another tool has truncated the
        # catalog and has not written its payload yet.
        path.write_text("", encoding="utf-8")

        # The reader logs every failed attempt at DEBUG; the handler restores
        # the file inside that call, so the truncation is observed first and
        # the restore lands before the next attempt however loaded the machine
        # is (a restoring thread could be scheduled after the retries ran out).
        caplog.set_level(logging.DEBUG, logger="kiss.core.models.model_info")
        restorer = _RestoreOnFirstFailedRead(path, good)
        logger = logging.getLogger("kiss.core.models.model_info")
        logger.addHandler(restorer)
        try:
            raw = _read_model_info_json(path)
        finally:
            logger.removeHandler(restorer)

        assert set(raw) == set(data)
        assert restorer.failed_attempts == 1, "the reader never saw the truncated file"


class TestNoImplicitUserLocalCatalogWrite:
    """F4: writing one catalog never implicitly rewrites the user copy.

    ``~/.kiss/MODEL_INFO.json`` is written only by its owners — the
    installer's seed copy and explicit ``update_models --model-info``
    runs.  A repo-catalog write that also touched the user copy would
    silently clobber the user's own "Update Models" results.
    """

    def test_writing_the_catalog_does_not_touch_the_user_copy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A real write to the repo catalog leaves ``~/.kiss`` alone."""
        home = tmp_path / "home"
        (home / ".kiss").mkdir(parents=True)
        user_copy = home / ".kiss" / "MODEL_INFO.json"
        user_copy.write_text('{"sentinel/model": {}}', encoding="utf-8")
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("KISS_HOME", str(home / ".kiss"))

        _write_model_info_json(tmp_path / "MODEL_INFO.json", _catalog(3))

        assert user_copy.read_text(encoding="utf-8") == '{"sentinel/model": {}}'


if __name__ == "__main__":  # pragma: no cover - manual run
    raise SystemExit(pytest.main([__file__]))
