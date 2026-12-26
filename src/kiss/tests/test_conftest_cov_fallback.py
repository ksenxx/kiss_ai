# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The root ``conftest.py`` adds inert ``--cov`` options only when pytest-cov is not loaded.

pytest-cov registers under its entry-point name ``pytest_cov`` when
plugins autoload, and under its module name ``pytest_cov.plugin`` when it
is named with ``-p`` and autoloading is off.  Either way it owns
``--cov``; a second registration by the conftest would abort pytest.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("plugin", "autoload"),
    [("pytest_cov.plugin", False), ("pytest_cov", False), ("no:cov", True)],
)
def test_pytest_starts_with_coverage_flags_however_the_plugin_is_named(
    plugin: str, autoload: bool, tmp_path: Path,
) -> None:
    """``--cov``/``--cov-branch`` parse with pytest-cov loaded by either name, or disabled.

    The run collects one test, which parses every option (``--help``
    would pass unknown ones too); the coverage data goes to *tmp_path*.
    The options of the parent run (``PYTEST_ADDOPTS``, a ``-k`` that
    would deselect the test) are not passed on.
    """
    dropped = {"PYTEST_DISABLE_PLUGIN_AUTOLOAD", "PYTEST_ADDOPTS"}
    env = {k: v for k, v in os.environ.items() if k not in dropped}
    env["COVERAGE_FILE"] = str(tmp_path / ".coverage")
    if not autoload:
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-p", plugin,
         f"--cov={tmp_path}", "--cov-branch", "--collect-only", "-q",
         "src/kiss/tests/test_addition.py"],
        cwd=_REPO, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
