# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: seeding ``~/.kiss/MY_MODELS.json`` must be atomic.

Finding **F2** of ``tmp/audit/01-core-models-a.md``: ``_seed_my_models_file``
did a check-then-act ``Path.write_text``, which opens the target with
``"w"`` — the file becomes visible **at zero length** before the default
content is written.  A concurrent importer that reads it in that window
gets ``""``, ``_read_my_models`` swallows the ``JSONDecodeError`` and
returns ``{}``, and every user-defined model silently disappears for
that process (``model("my-org/my-custom-model")`` then raises
``Unknown model name``, or ``calculate_cost`` kills the task's
accounting).

``kiss.server.tricks._ensure_my_injection`` already solved exactly this for
``MY_INJECTION.md`` by staging the default in
a sibling temp file and hard-linking it into place; ``_seed_my_models_file``
was a second, weaker implementation of the same behaviour.

Test strategy — no mocks, patches or test doubles: ``USER_MY_MODELS_PATH``
is computed from ``Path.home()`` at import time, so the only way to keep
a test off the real ``~/.kiss`` is to run it in **real child processes**
with ``HOME`` pointed at a temp directory.  One child hammers the real
``_seed_my_models_file`` while three others poll the real file, counting
how often they observe a file that exists but does not parse.  Pre-fix
roughly one read in five is torn; post-fix the count must be exactly 0.
"""

from __future__ import annotations

import errno
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from kiss.core.utils import seed_file_atomically
from kiss.tests.conftest import IS_WINDOWS, is_root, source_pinned_env, wait_for

# chmod 0o500 on a directory denies nothing on Windows (only the
# read-only flag exists there), nor to root (DAC override).
_chmod_denial = pytest.mark.skipif(
    IS_WINDOWS or is_root(), reason="chmod 0o500 does not deny writes to this user"
)

_DURATION_S = 3.0
_READERS = 3

# Every stress child signals it has imported (argv[2]) and starts its
# window only on the common start signal (argv[3]).  A reader acknowledges
# its first read of the seeded file (``<its ready flag>.read``); the seeder
# seeds past its window until every reader has acknowledged, completes one
# more round, and then marks its end (argv[4]).  So each reader made a read
# between two completed publications, and it counts only reads made before
# that end mark.
_START = """
import sys, time
from pathlib import Path

def started_window():
    Path(sys.argv[2]).touch()
    limit = time.monotonic() + 60
    while not Path(sys.argv[3]).exists():
        if time.monotonic() > limit:
            sys.exit("no start signal")
        time.sleep(0.01)
    return time.monotonic() + float(sys.argv[1])
"""

_SEEDER = _START + """
from kiss.core.models.model_info import USER_MY_MODELS_PATH, _seed_my_models_file

deadline = started_window()
limit = deadline + 60
me = Path(sys.argv[2])
acks = [
    flag.with_suffix(".read")
    for flag in me.parent.glob("ready-*")
    if not flag.suffix and flag != me
]
rounds = 0
acked_at = None
while acked_at is None or rounds <= acked_at:
    if time.monotonic() > limit:
        sys.exit("a reader never read the seeded file")
    try:
        USER_MY_MODELS_PATH.unlink(missing_ok=True)
    except PermissionError:
        # Windows: a reader still holds the file open; retry at once
        # (a sleep would hand the readers the file for most of the run).
        continue
    _seed_my_models_file()
    rounds += 1
    if acked_at is None and time.monotonic() >= deadline and all(a.exists() for a in acks):
        acked_at = rounds
Path(sys.argv[4]).touch()
print(rounds)
"""

_READER = _START + """
import json
from kiss.core.models.model_info import USER_MY_MODELS_PATH

limit = started_window() + 60
seeder_done = Path(sys.argv[4])
ack = Path(sys.argv[2]).with_suffix(".read")
seen = torn = 0
while not seeder_done.exists():
    if time.monotonic() > limit:
        sys.exit("the seeder never finished")
    try:
        text = USER_MY_MODELS_PATH.read_text(encoding="utf-8")
    except OSError:
        continue
    seen += 1
    if seen == 1:
        ack.touch()
    try:
        json.loads(text)
    except json.JSONDecodeError:
        torn += 1
print(json.dumps({"seen": seen, "torn": torn}))
"""


def _home_env(home: Path) -> dict[str, str]:
    """A child environment rooted at a throwaway ``HOME`` that imports this checkout."""
    # USERPROFILE is what Path.home() reads on Windows.
    return source_pinned_env(HOME=str(home), USERPROFILE=str(home), KISS_HOME=str(home / ".kiss"))


def _run(source: str, home: Path) -> str:
    """Run *source* in a real child rooted at *home* and return its stdout."""
    child = subprocess.run(
        [sys.executable, "-c", source],
        env=_home_env(home),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert child.returncode == 0, child.stderr
    return child.stdout


def _stress(home: Path, sources: list[str]) -> list[str]:
    """Run the *sources* as children whose windows start together; return their stdouts."""
    start = home / "start"
    done = home / "seeder-done"
    ready = [home / f"ready-{index}" for index in range(len(sources))]
    children: list[subprocess.Popen[str]] = []
    try:
        for source, flag in zip(sources, ready, strict=True):
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        source,
                        str(_DURATION_S),
                        str(flag),
                        str(start),
                        str(done),
                    ],
                    env=_home_env(home),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        assert wait_for(
            lambda: all(f.exists() for f in ready) or any(c.poll() is not None for c in children),
            timeout=60,
        )
        start.touch()
        outputs = []
        for child in children:
            out, err = child.communicate(timeout=_DURATION_S + 60)
            assert child.returncode == 0, err
            outputs.append(out)
        return outputs
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.communicate(timeout=30)


class TestMyModelsSeedIsAtomic:
    """A concurrent reader must never observe a half-seeded file."""

    def test_seed_never_publishes_an_empty_file(self, tmp_path: Path) -> None:
        """Hammer the real seeder while real readers poll the real file."""
        home = tmp_path / "home"
        (home / ".kiss").mkdir(parents=True)

        seeder_out, *reader_outs = _stress(home, [_SEEDER] + [_READER] * _READERS)
        results = [json.loads(out) for out in reader_outs]

        # Sanity floor only: a fully parallel suite on Windows (14 pytest
        # processes, each seed an fsync'd write) leaves the seeder a few
        # dozen rounds in the window, which still contends with 3 readers.
        assert int(seeder_out) > 20, "the seeder barely ran; test is not loading"
        assert all(r["seen"] > 0 for r in results), "a reader never raced the seeder"
        assert sum(r["seen"] for r in results) > 20, "readers never raced the seeder"
        torn = sum(r["torn"] for r in results)
        assert torn == 0, (
            f"{torn} reads observed an existing but unparseable "
            f"MY_MODELS.json — the seed is not atomic"
        )

    def test_seed_writes_the_documented_default(self, tmp_path: Path) -> None:
        """The seeded file must be the full inline default, and survive."""
        home = tmp_path / "home"
        (home / ".kiss").mkdir(parents=True)
        source = """
import json
from kiss.core.models.model_info import (
    MY_MODELS_DEFAULT_CONTENT,
    USER_MY_MODELS_PATH,
    _read_my_models,
    _seed_my_models_file,
)

_seed_my_models_file()
first = USER_MY_MODELS_PATH.read_text(encoding="utf-8")
USER_MY_MODELS_PATH.write_text(
    json.dumps({"mine/custom": {"context_length": 8, "input_price_per_1M": 1.0,
                                "output_price_per_1M": 2.0}}),
    encoding="utf-8",
)
_seed_my_models_file()
print(json.dumps({
    "seeded_default": first == MY_MODELS_DEFAULT_CONTENT,
    "user_entry_survived": list(_read_my_models()),
}))
"""
        result = json.loads(_run(source, home))

        assert result["seeded_default"] is True
        assert result["user_entry_survived"] == ["mine/custom"]

    @_chmod_denial
    def test_unwritable_home_is_survivable(self, tmp_path: Path) -> None:
        """A read-only ``~/.kiss`` must not break importing the catalog."""
        home = tmp_path / "home"
        (home / ".kiss").mkdir(parents=True)
        (home / ".kiss").chmod(0o500)
        try:
            source = """
import json
from kiss.core.models.model_info import USER_MY_MODELS_PATH, _read_my_models
print(json.dumps({"models": list(_read_my_models()),
                  "exists": USER_MY_MODELS_PATH.exists()}))
"""
            assert json.loads(_run(source, home)) == {"models": [], "exists": False}
        finally:
            (home / ".kiss").chmod(0o700)


class TestAtomicSeedHelper:
    """The general seeding primitive, driven directly against a temp dir."""

    _PAYLOAD = "x" * 50_000

    def test_racing_seeders_all_publish_complete_content(
        self, tmp_path: Path,
    ) -> None:
        """Real threads racing on one path must never truncate it."""
        errors: list[BaseException] = []
        torn: list[int] = []

        def seed(path: Path, start: threading.Barrier) -> None:
            try:
                start.wait(timeout=10)
                seed_file_atomically(path, self._PAYLOAD)
            except BaseException as exc:  # noqa: BLE001 — reported below
                errors.append(exc)

        for round_index in range(200):
            path = tmp_path / f"asset-{round_index}.txt"
            start = threading.Barrier(3)
            threads = [
                threading.Thread(target=seed, args=(path, start), daemon=True)
                for _ in range(3)
            ]
            for thread in threads:
                thread.start()
            deadline = time.monotonic() + 10
            for thread in threads:
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
            assert not any(t.is_alive() for t in threads), f"round {round_index} hung"
            if path.read_text(encoding="utf-8") != self._PAYLOAD:
                torn.append(round_index)

        assert errors == []
        assert torn == [], f"{len(torn)} rounds published incomplete content"
        assert list(tmp_path.glob(".asset-*")) == [], "temp files left behind"

    def test_a_target_that_appears_after_the_check_wins(
        self, tmp_path: Path,
    ) -> None:
        """The link losing to an existing target must not be an error.

        A dangling symlink is the deterministic form of that race:
        ``Path.exists()`` follows the link and reports ``False``, but
        ``os.link`` still fails with ``EEXIST`` because the symlink
        itself occupies the name.
        """
        path = tmp_path / "asset.txt"
        target = tmp_path / "absent-target.txt"
        try:
            path.symlink_to(target)
        except OSError as exc:
            # WinError 1314: Windows without the symlink privilege; EPERM and
            # EOPNOTSUPP: a filesystem without symlinks.  Anything else is real.
            unsupported = getattr(exc, "winerror", None) == 1314 or exc.errno in (
                errno.EPERM,
                errno.EOPNOTSUPP,
            )
            if not unsupported:
                raise
            pytest.skip(f"this user cannot create symlinks: {exc}")
        assert path.exists() is False

        seed_file_atomically(path, self._PAYLOAD)

        assert path.is_symlink()
        assert not target.exists(), "the seed clobbered a name that was taken"
        assert list(tmp_path.glob(".asset-*")) == [], "temp files left behind"

    def test_existing_file_is_never_overwritten(self, tmp_path: Path) -> None:
        """User edits survive every later seed attempt."""
        path = tmp_path / "asset.txt"
        path.write_text("mine", encoding="utf-8")

        seed_file_atomically(path, self._PAYLOAD)

        assert path.read_text(encoding="utf-8") == "mine"

    @_chmod_denial
    def test_unwritable_parent_raises_oserror(self, tmp_path: Path) -> None:
        """The caller decides what to do — here the parent is read-only."""
        parent = tmp_path / "ro"
        parent.mkdir()
        parent.chmod(0o500)
        try:
            with pytest.raises(OSError):
                seed_file_atomically(parent / "asset.txt", self._PAYLOAD)
        finally:
            parent.chmod(0o700)


if __name__ == "__main__":  # pragma: no cover - manual run
    raise SystemExit(pytest.main([__file__]))
