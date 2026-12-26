# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Stand-in ``claude`` and ``codex`` executables for Claude Code / Codex model tests.

``tests/core/models/conftest.py`` applies the fixture below to every
test in that directory.  Tests relocated OUT of that directory (they
only depend on ``kiss.core`` / other layers, so the packaging invariants
place them elsewhere) still need it: ``_build_cli_args`` runs the real
locator functions, which raise ``KISSError`` on machines without the
real binaries.

Such a test module opts back in with::

    from kiss.tests.cli_locator_stub import stub_cli_locators  # noqa: F401

which registers the autouse fixture for that module only.  Tests marked
``@pytest.mark.live_cli`` opt out: they spawn the real CLI.
"""

from __future__ import annotations

import os
import sys

import pytest

from kiss.tests.conftest import install_cli_script

# What a stand-in does when a test runs it without scripting a reply:
# it says so and fails, as a CLI that cannot answer would.
_UNSCRIPTED_CLI = (
    f"#!{sys.executable}\n"
    "import sys\n"
    "sys.stderr.write('stand-in CLI: no reply scripted for this test\\n')\n"
    "sys.exit(1)\n"
)


@pytest.fixture(autouse=True)
def stub_cli_locators(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Put stand-in ``claude`` and ``codex`` executables first on ``PATH``.

    The adapters find them through their real lookup, so a test that
    builds a command line exercises discovery too; a test that wants the
    CLI missing or scripted sets ``PATH`` (or installs its own stand-in
    in front) itself.
    """
    if request.node.get_closest_marker("live_cli") is not None:
        return
    bin_dir = tmp_path_factory.mktemp("stand-in-cli")
    for name in ("claude", "codex"):
        install_cli_script(bin_dir / name, _UNSCRIPTED_CLI)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
