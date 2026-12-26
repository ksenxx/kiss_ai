"""End-to-end tests for the RLIMIT_NOFILE fix for EMFILE (Errno 24).

The kiss-web daemon on macOS inherits a soft open-file limit of 256,
which it exhausts under load, surfacing as ``OSError: [Errno 24] Too
many open files`` when e.g. saving a trajectory YAML.  These tests
lower the soft limit to 256, reproduce the EMFILE failure, and verify
``_raise_open_file_limit()`` raises the limit so the same workload
succeeds.  Real ``resource`` syscalls and real files are used — no
mocks.

The limit is per process: lowering it in the pytest worker would make
every other thread of the worker fail its opens meanwhile, and a
descriptor one of them closes would let the "reproduce" open succeed.
So the scenarios that lower it run in a fresh interpreter of their own.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from kiss.server.web_server import _raise_open_file_limit

# The resource module (RLIMIT_*) only exists on POSIX; Windows skips.
resource = pytest.importorskip("resource")

# The smallest soft limit ``_raise_open_file_limit`` tries.
_SMALLEST_TARGET = 1024

_LOWERED_LIMIT_CHILD = """
import resource, sys
from pathlib import Path
from kiss.server.web_server import _raise_open_file_limit

work = Path(sys.argv[1])
hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))
handles = []
try:
    try:
        for i in range(256 + 8):
            handles.append((work / f"f{i}").open("w"))
        sys.exit("EMFILE was never raised below the soft limit")
    except OSError as exc:
        assert exc.errno == 24, f"expected EMFILE, got {exc}"
    trajectory = work / "trajectory_Sorcar_VS_Code_Session-0.yaml"
    try:
        trajectory.open("w").close()
        sys.exit("one more file opened under the exhausted 256 limit")
    except OSError as exc:
        assert exc.errno == 24, f"expected EMFILE, got {exc}"
    _raise_open_file_limit()
    assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] > 256
    with trajectory.open("w") as f:
        f.write("steps: []\\n")
    assert trajectory.read_text() == "steps: []\\n"
finally:
    for h in handles:
        h.close()
"""


def test_emfile_reproduced_then_fixed(tmp_path: Path) -> None:
    """EMFILE reproduces under a 256 limit and disappears after the fix.

    Reproduces the exact reported failure mode: writing one more file
    (a trajectory YAML) fails with ``[Errno 24] Too many open files``
    when the soft limit is 256, and succeeds after
    ``_raise_open_file_limit()`` lifted the limit above 256.
    """
    hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    if hard != resource.RLIM_INFINITY and hard < _SMALLEST_TARGET:
        pytest.skip(f"hard RLIMIT_NOFILE {hard} is below the smallest raise target")
    child = subprocess.run(
        [sys.executable, "-c", _LOWERED_LIMIT_CHILD, str(tmp_path)],
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert child.returncode == 0, child.stderr


def test_raise_open_file_limit_is_noop_when_already_high() -> None:
    """The helper never lowers an already-sufficient soft limit."""
    original = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        _raise_open_file_limit()
        before = resource.getrlimit(resource.RLIMIT_NOFILE)[0]

        _raise_open_file_limit()

        assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] == before
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, original)
