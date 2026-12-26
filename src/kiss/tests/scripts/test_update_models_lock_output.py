"""A catalog writer does not wait for its own output while it holds the catalog lock."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import kiss.scripts.update_models as mod
from kiss.tests.conftest import source_pinned_env

_ROW = {
    "context_length": 1000,
    "input_price_per_1M": 1.0,
    "output_price_per_1M": 2.0,
    "fc": True,
    "emb": False,
    "gen": True,
}


def test_a_scrub_whose_output_nobody_reads_publishes_and_frees_the_lock(tmp_path: Path) -> None:
    """Review P187-1: the progress of a locked catalog write is printed once the lock is released.

    The scrub printed one line per removed entry while it held the catalog lock.  Its stdout
    being a pipe that nobody reads, it stopped there as soon as the pipe was full: the trimmed
    catalog unpublished, and every other writer giving up on the lock.  The removed names here
    are more than a pipe holds, so the scrub is still writing them when this test, which has
    read none, finds the catalog published and takes the lock itself.
    """
    catalog = tmp_path / "MODEL_INFO.json"
    removed = [f"minimax-{number:04d}-{'x' * 60}" for number in range(2500)]
    catalog.write_text(json.dumps({"gpt-kept": _ROW, **dict.fromkeys(removed, _ROW)}))
    command = [sys.executable, "-u", "-m", "kiss.scripts.update_models", "--scrub-only"]
    scrub = subprocess.Popen(
        [*command, "--model-info", str(catalog)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=source_pinned_env(),
    )
    try:
        deadline = time.monotonic() + 120
        while list(json.loads(catalog.read_text())) != ["gpt-kept"]:
            assert scrub.poll() is None, "the scrub ended without publishing"
            assert time.monotonic() < deadline, "nothing was published while the output was unread"
            time.sleep(0.05)
        assert scrub.poll() is None  # held by the lines nobody has read yet
        with mod.catalog_lock(catalog):
            pass
        out, err = scrub.communicate(timeout=120)
    finally:
        scrub.kill()
        scrub.wait()
    assert scrub.returncode == 0, err
    assert [line.strip() for line in out.splitlines() if "minimax-" in line] == removed
    assert out.rstrip().endswith("Done!")
