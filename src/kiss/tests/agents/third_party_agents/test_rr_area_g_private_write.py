# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for atomic private-file persistence (G-RC5).

``save_json_config`` used to truncate-write the destination and chmod
afterwards, exposing torn reads to concurrent processes and a brief
0644 window on secrets.  It now delegates to ``write_private_file``
(mkstemp 0600 + ``os.replace``), the same pattern
``save_channel_state`` already used.

No mocks or test doubles: real files, real threads.
"""

from __future__ import annotations

import json
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

from kiss.agents.third_party_agents._channel_agent_utils import (
    ChannelConfig,
    load_json_config,
    save_json_config,
    write_private_file,
)
from kiss.tests.conftest import HOT_READER_PAUSE, TRANSIENT_REPLACE_READ_ERRORS

_IS_POSIX = sys.platform != "win32"


def _mode(path: Path) -> int:
    """Return the permission bits of *path*."""
    return stat.S_IMODE(path.stat().st_mode)


class TestWritePrivateFile:
    """The shared mkstemp+replace helper."""

    def test_writes_content_with_0600(self, tmp_path: Path) -> None:
        """Content lands intact, mode 0600, parent dirs auto-created."""
        target = tmp_path / "deep" / "nested" / "secret.json"
        write_private_file(target, '{"k": "v"}')
        assert target.read_text(encoding="utf-8") == '{"k": "v"}'
        if _IS_POSIX:  # pragma: no branch
            assert _mode(target) == 0o600

    def test_overwrite_leaves_no_temp_files(self, tmp_path: Path) -> None:
        """Rewriting the same path replaces it and cleans up temp siblings."""
        target = tmp_path / "config.json"
        write_private_file(target, "first")
        write_private_file(target, "second")
        assert target.read_text(encoding="utf-8") == "second"
        assert [p.name for p in tmp_path.iterdir()] == ["config.json"]

    def test_failed_replace_cleans_up_temp_file(self, tmp_path: Path) -> None:
        """A destination that cannot be replaced raises and unlinks the temp.

        Making the destination an existing non-empty directory forces a
        real ``os.replace`` failure — no fault injection needed.
        """
        target = tmp_path / "occupied"
        (target / "sub").mkdir(parents=True)
        with pytest.raises(OSError):
            write_private_file(target, "data")
        assert sorted(p.name for p in tmp_path.iterdir()) == ["occupied"]

    def test_concurrent_writers_and_reader_never_torn(self, tmp_path: Path) -> None:
        """Parallel writers + a hot reader: every observed file is valid JSON.

        With the old truncate-write a reader could observe an empty or
        half-written file; with atomic replace every read sees one
        complete payload, and the file is never group/world readable.
        """
        target = tmp_path / "state.json"
        write_private_file(target, json.dumps({"writer": -1, "payload": "x" * 4096}))
        stop = threading.Event()
        seen = threading.Event()  # the reader observed a payload a writer published
        errors: list[str] = []

        def writer(idx: int) -> None:
            # 150 writes, then more (bounded) until the reader has seen a
            # writer's payload: proof that it read while the writers wrote,
            # not only before they started or after they finished.
            deadline = time.monotonic() + 30.0
            i = 0
            while i < 150 or not seen.is_set():
                if time.monotonic() > deadline:  # pragma: no cover
                    errors.append(f"writer {idx}: the reader observed none of the writes")
                    return
                try:
                    write_private_file(
                        target, json.dumps({"writer": idx, "i": i, "payload": "x" * 4096})
                    )
                except OSError as e:  # pragma: no cover
                    # Recorded so a refused replace (a Windows reader
                    # holding the target) fails the test instead of
                    # merely warning about a dead thread.
                    errors.append(f"writer {idx} failed: {e}")
                    return
                i += 1

        def reader() -> None:
            while not stop.is_set():
                time.sleep(HOT_READER_PAUSE)
                try:
                    data = json.loads(target.read_text(encoding="utf-8"))
                except TRANSIENT_REPLACE_READ_ERRORS:
                    continue
                except (json.JSONDecodeError, OSError) as e:  # pragma: no cover
                    errors.append(f"torn read: {e}")
                    return
                if len(data["payload"]) != 4096:  # pragma: no cover
                    errors.append(f"truncated payload: {len(data['payload'])}")
                    return
                if _IS_POSIX and _mode(target) != 0o600:  # pragma: no cover
                    errors.append(f"bad mode {oct(_mode(target))}")
                    return
                if data["writer"] != -1:
                    seen.set()

        threads = [threading.Thread(target=writer, args=(i,), daemon=True) for i in range(4)]
        observer = threading.Thread(target=reader, daemon=True)
        observer.start()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60.0)
        stop.set()
        observer.join(timeout=60.0)
        assert not any(t.is_alive() for t in [*threads, observer]), "writer or reader hung"
        assert errors == []
        assert seen.is_set(), "the reader never observed a writer's payload"
        assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


class TestSaveJsonConfig:
    """save_json_config now goes through the atomic private writer."""

    def test_round_trip_and_permissions(self, tmp_path: Path) -> None:
        """Saved config loads back identically and is owner-only."""
        path = tmp_path / "cfg" / "config.json"
        save_json_config(path, {"token": "s3cret", "host": "example.com"})
        assert load_json_config(path, ("token",)) == {
            "token": "s3cret",
            "host": "example.com",
        }
        if _IS_POSIX:  # pragma: no branch
            assert _mode(path) == 0o600
        # save_json_config now serializes writers with a persistent
        # ``config.json.lock`` sibling (fcntl.flock), like the daemon's
        # ``daemon.lock``; no temp files leak, and the lock is the only
        # extra artifact.
        assert sorted(p.name for p in path.parent.iterdir()) == [
            "config.json",
            "config.json.lock",
        ]

    def test_channel_config_facade(self, tmp_path: Path) -> None:
        """The ChannelConfig facade round-trips through the atomic writer and clears."""
        config = ChannelConfig(tmp_path / "chan", ("api_key",))
        config.save({"api_key": "k1", "extra": "val"})
        assert config.load() == {"api_key": "k1", "extra": "val"}
        if _IS_POSIX:  # pragma: no branch
            assert _mode(config.path) == 0o600
        config.clear()
        assert config.load() is None
        assert not config.path.exists()

    @pytest.mark.parametrize(
        "raw",
        [b"\xff", b'{"api_key": ' + b"9" * 5000 + b"}", b"[" * 200_000],
        ids=["not-utf8", "long-integer", "deep-nesting"],
    )
    def test_file_no_json_can_be_read_from_is_no_config(self, tmp_path: Path, raw: bytes) -> None:
        """Every reader of a config file takes bytes that are no JSON for a missing config."""
        config = ChannelConfig(tmp_path / "chan", ("api_key",))
        config.path.parent.mkdir(parents=True)
        config.path.write_bytes(raw)
        # The default limit, whatever limit this interpreter was started with
        # (``-X int_max_str_digits=0`` would make the long integer JSON).
        limit = sys.get_int_max_str_digits()
        sys.set_int_max_str_digits(4300)
        try:
            assert config.load() is None
            assert config.load_metadata() is None
            assert config.load_secret("api_key") == ""
            config.scrub_secrets(("api_key",))
        finally:
            sys.set_int_max_str_digits(limit)
        assert config.path.read_bytes() == raw  # nothing to scrub: the file is left as it is
