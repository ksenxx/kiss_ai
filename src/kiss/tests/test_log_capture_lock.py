# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""pytest's log capture starts although a thread creates loggers meanwhile.

The test writes a small pytest project into ``tmp_path`` (outside this
repository, so the root ``conftest.py`` is not picked up) and runs pytest
on it in a fresh interpreter with ``-p kiss.tests.log_capture_lock``.  A
thread of the inner module creates loggers while 300 tests start.  Without
the plugin, pytest 9.2.0 ends dozens of them with ``RuntimeError:
dictionary changed size during iteration``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from kiss.tests.conftest import source_pinned_env

_LOGGERS_CREATED_MEANWHILE = '''
import logging
import sys
import threading

import pytest


def _create_loggers(stop: threading.Event) -> None:
    for number in range(4000):
        if stop.wait(0.00005):
            return
        logging.getLogger(f"made.{number}")


@pytest.fixture(scope="module", autouse=True)
def loggers_created_meanwhile():
    stop = threading.Event()
    interval = sys.getswitchinterval()
    # Short enough for the threads to change inside pytest's loop over the loggers.
    sys.setswitchinterval(1e-5)
    thread = threading.Thread(target=_create_loggers, args=(stop,))
    thread.start()
    yield
    stop.set()
    thread.join()
    sys.setswitchinterval(interval)


@pytest.mark.parametrize("number", range(300))
def test_starts(number):
    pass
'''


def test_log_capture_starts_while_a_thread_creates_loggers(tmp_path: Path) -> None:
    """Every inner test passes: no phase of one ends on the table of loggers changing size."""
    (tmp_path / "test_inner.py").write_text(_LOGGERS_CREATED_MEANWHILE, encoding="utf-8")
    env = {
        key: value for key, value in source_pinned_env().items() if not key.startswith("PYTEST_")
    }
    result = subprocess.run(
        [
            sys.executable, "-m", "pytest", "-p", "kiss.tests.log_capture_lock",
            "-p", "no:cacheprovider", "-q", str(tmp_path),
        ],
        capture_output=True, text=True, env=env, cwd=tmp_path, timeout=180, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "300 passed" in result.stdout, result.stdout
