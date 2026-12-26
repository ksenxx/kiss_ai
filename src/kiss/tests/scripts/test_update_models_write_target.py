# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for update_models.py write-target resolution.

The script must write to the *source repository* ``MODEL_INFO.json``, not
to a bundled copy (e.g. an installed copy of the project).
The root cause of the original bug was that ``PROJECT_ROOT`` was computed
from ``__file__``, which resolves to the bundled copy when Sorcar runs
the script from the installed copy's working directory.

These tests verify that ``_find_project_root()`` correctly resolves to the
source repo via ``KISS_WORKDIR``, ``.git`` detection, or ``__file__`` fallback,
and that ``apply_updates_to_file`` writes through the path the import resolved.

The module is imported here, at collection, before any test moves the working
directory or sets ``KISS_WORKDIR``: its import-time ``PROJECT_ROOT``, catalog
paths and ``sys.path`` entry come from those, so importing it inside such a test
would retarget every later test of the process to a temporary tree.  What the
import itself resolves is checked in a child process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import kiss.scripts.update_models as mod
from kiss.tests.conftest import posix_only, source_pinned_env


def _make_fake_project(root: Path) -> Path:
    """Create a minimal project structure with a dummy MODEL_INFO.json and return its path."""
    model_info = root / "src" / "kiss" / "core" / "models" / "MODEL_INFO.json"
    model_info.parent.mkdir(parents=True, exist_ok=True)
    model_info.write_text("{}\n")
    return model_info


def _run_child(code: str, arg: str, cwd: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """Run ``python -c`` *code* *arg* in a child that imports this checkout's ``kiss``."""
    return subprocess.run(
        [sys.executable, "-c", code, arg],
        cwd=cwd,
        env=source_pinned_env(**env),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_find_project_root_prefers_kiss_workdir_over_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KISS_WORKDIR should take priority over __file__-based resolution."""
    source_repo = tmp_path / "source_repo"
    bundled_copy = tmp_path / "bundled_copy"
    _make_fake_project(source_repo)
    _make_fake_project(bundled_copy)

    monkeypatch.setenv("KISS_WORKDIR", str(source_repo))
    monkeypatch.chdir(bundled_copy)

    result = mod._find_project_root()
    assert result == source_repo, (
        f"Expected {source_repo}, got {result}. "
        "The script would write to the wrong directory."
    )


def test_find_project_root_uses_git_dir_when_no_workdir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When KISS_WORKDIR is unset, a CWD with .git should be preferred."""
    source_repo = tmp_path / "source_repo"
    _make_fake_project(source_repo)
    (source_repo / ".git").mkdir()

    monkeypatch.delenv("KISS_WORKDIR", raising=False)
    monkeypatch.chdir(source_repo)

    assert mod._find_project_root() == source_repo


def test_find_project_root_falls_back_to_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When KISS_WORKDIR is unset and CWD has no .git, fall back to __file__."""
    monkeypatch.delenv("KISS_WORKDIR", raising=False)
    monkeypatch.chdir(tmp_path)

    result = mod._find_project_root()
    assert result == Path(mod.__file__).resolve().parents[3]
    expected_marker = result / "src" / "kiss" / "core" / "models" / "MODEL_INFO.json"
    assert expected_marker.exists(), (
        f"Fallback PROJECT_ROOT {result} does not contain MODEL_INFO.json"
    )


_APPLY_IN_CHILD = """
import json, sys
import kiss.scripts.update_models as mod
initial = json.loads(sys.argv[1])
updates = [{"name": "test-model-a", "changes": {"input_price_per_1M": 1.5},
            "source": "openrouter"}]
mod.apply_updates_to_file(updates, [], [], initial, dry_run=False)
print(mod.MODEL_INFO_PATH)
"""


def test_apply_updates_writes_to_workdir_not_bundled_copy(tmp_path: Path) -> None:
    """End-to-end: an updater started in a bundled copy writes to the KISS_WORKDIR target.

    Simulates the bug scenario: the updater runs with the bundled copy (a checkout
    with ``.git``, so the working-directory rule alone would pick it) as its working
    directory, while ``KISS_WORKDIR`` points to the source repo.  The import-time
    default catalog path, untouched, must be the source repo's, and the write must
    land there, not in the bundled copy.
    """
    initial = {
        "test-model-a": {
            "context_length": 100000,
            "input_price_per_1M": 1.00,
            "output_price_per_1M": 2.00,
            "fc": True,
            "emb": False,
            "gen": True,
        },
    }
    source_model_info = _make_fake_project(source_repo := tmp_path / "source_repo")
    source_model_info.write_text(json.dumps(initial, indent=2) + "\n")
    bundled_model_info = _make_fake_project(bundled_copy := tmp_path / "bundled_copy")
    bundled_model_info.write_text(json.dumps(initial, indent=2) + "\n")
    (bundled_copy / ".git").mkdir()

    done = _run_child(
        _APPLY_IN_CHILD,
        json.dumps(initial),
        bundled_copy,
        KISS_WORKDIR=str(source_repo),
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[-1] == str(source_model_info), done.stdout

    source_content = json.loads(source_model_info.read_text())
    assert source_content["test-model-a"]["input_price_per_1M"] == 1.50, (
        "Source repo MODEL_INFO.json was not updated"
    )
    bundled_content = json.loads(bundled_model_info.read_text())
    assert bundled_content["test-model-a"]["input_price_per_1M"] == 1.00, (
        "Bundled copy was incorrectly modified"
    )


_LOCK_AND_FIFO_IN_CHILD = """
import sys
from pathlib import Path
import kiss.scripts.update_models as mod
tmp = Path(sys.argv[1])
catalog = tmp / "MODEL_INFO.json"
catalog.write_text("{}")
mod.CATALOG_LOCK_TIMEOUT = 0.2
with mod.catalog_lock(catalog):
    try:
        with mod.catalog_lock(catalog):
            sys.exit("the second holder got the lock")
    except TimeoutError as err:
        assert "still locked" in str(err), err
fifo = tmp / "fifo.json"
for read in (lambda: mod._read_model_info_json(fifo), mod.get_current_model_info):
    mod.MODEL_INFO_PATH = fifo
    try:
        read()
        sys.exit("a FIFO catalog was read")
    except OSError as err:
        assert "not a regular file" in str(err), err
print("ok")
"""


@posix_only("a FIFO stands for the catalog path that names no regular file")
def test_catalog_reads_and_lock_never_hang(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A wedged lock holder costs a ``TimeoutError``, and a FIFO catalog is refused, not opened.

    The lock waited forever, so one stuck writer stalled every later updater and
    Responses scan; a FIFO at the catalog path blocked the read with the lock held.
    Those two cases run in a time-bounded child, so a regression fails the test
    instead of wedging the pytest worker.  Both commands turn a FIFO
    ``--model-info``, also one named under ``~``, into a one-line usage error, not
    a traceback.  A missing target still falls back to the bundled catalog, and a
    missing file still reads as the empty catalog a first write starts from.
    """
    fifo = tmp_path / "fifo.json"
    os.mkfifo(fifo)
    done = _run_child(_LOCK_AND_FIFO_IN_CHILD, str(tmp_path), tmp_path)
    assert (done.returncode, done.stdout.strip()) == (0, "ok"), done.stderr

    for command, path in (
        (["kiss.scripts.update_models", "--scrub-only"], str(fifo)),
        (["kiss.scripts.update_models", "--scrub-only"], "~/fifo.json"),
        (["kiss.scripts.update_responses_api_support", "--dry-run"], str(fifo)),
    ):
        done = subprocess.run(
            [sys.executable, "-m", *command, "--model-info", path],
            capture_output=True,
            text=True,
            timeout=120,
            env=source_pinned_env(HOME=str(tmp_path)),
        )
        assert done.returncode != 0
        assert "Traceback" not in done.stderr, done.stderr
        assert str(fifo) in done.stderr

    assert mod._read_model_info_json(tmp_path / "absent.json") == {}
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", tmp_path / "absent.json")
    assert mod.get_current_model_info().keys() == mod._read_model_info_json(
        mod.DEFAULT_MODEL_INFO_PATH
    ).keys()
