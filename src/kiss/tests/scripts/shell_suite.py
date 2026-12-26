# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Run one bash test suite of ``scripts/`` from a pytest test."""

import os
import sys
from pathlib import Path

import pytest

from kiss.core.processes import run_process_group

REPO_ROOT = Path(__file__).resolve().parents[4]


def run_suite(script_name: str, timeout: float = 600, skippable: bool = False) -> str:
    """Run ``scripts/<script_name>`` with bash in the repository and assert it passed fully.

    The suite gets this interpreter as ``KISS_TEST_PYTHON``.  It runs in a process
    group of its own, which is killed whole when *timeout* passes, so a hung command of
    the suite does not outlive the test.

    Args:
        script_name: The file name of the suite under ``scripts/``.
        timeout: Seconds the suite may run.
        skippable: A suite that starts its output with ``SKIP:`` and exits 0 (one that
            needs docker where there is none) skips the test with that reason.

    Returns:
        The suite's standard output, for the caller's own checks.
    """
    result = run_process_group(
        ["bash", str(REPO_ROOT / "scripts" / script_name)],
        timeout,
        env={**os.environ, "KISS_TEST_PYTHON": sys.executable},
        cwd=str(REPO_ROOT),
    )
    assert result.returncode == 0, f"{script_name} failed:\n{result.stdout}\n{result.stderr}"
    if skippable and result.stdout.startswith("SKIP:"):
        pytest.skip(result.stdout.splitlines()[0].removeprefix("SKIP:").strip())
    assert "ALL TESTS PASSED" in result.stdout, result.stdout
    return result.stdout
