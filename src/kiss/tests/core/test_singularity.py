# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of ``kiss.core.singularity`` that hold in every installation.

A release has no private package, a development checkout has one; these
tests pass in both.  What the package does where it is installed is
tested with the package (``singularity/tests/core``).
"""

from __future__ import annotations

import os
import subprocess
import sys

from kiss.core import singularity


@singularity.takes_over("no_such_feature.of_any_installation")
def greeting(name: str, *, loud: bool = False) -> str:
    """Return the greeting of a machine of one user."""
    return f"HELLO {name}" if loud else f"hello {name}"


def test_a_module_no_installation_has_is_none() -> None:
    """A feature that is not installed reads as None, however often it is asked for."""
    assert singularity.module("no_such_feature.of_any_installation") is None
    assert singularity.module("no_such_feature") is None
    assert singularity.module("no_such_feature") is None


def test_the_public_body_answers_where_nothing_takes_over() -> None:
    """The decorated function runs its own body, and keeps its name and documentation."""
    assert greeting("ada") == "hello ada"
    assert greeting("ada", loud=True) == "HELLO ada"
    assert greeting.__name__ == "greeting"
    assert greeting.__doc__ == "Return the greeting of a machine of one user."


def test_a_process_can_run_as_a_release_does() -> None:
    """``KISS_SINGULARITY=0`` leaves the private package out, wherever the code runs."""
    script = (
        "from kiss.core import singularity\n"
        "print(singularity.installed(), singularity.module('webapp'))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "KISS_SINGULARITY": "0"},
        capture_output=True, text=True, timeout=120, check=True,
    )
    assert done.stdout.split() == ["False", "None"]


def test_the_runner_names_what_it_cannot_run() -> None:
    """Without a module, or without the private package, the runner explains itself and fails."""
    for arguments in ([], ["no_such_feature.of_any_installation"], ["webapp"]):
        done = subprocess.run(
            [sys.executable, "-m", "kiss.core.singularity", *arguments],
            env={**os.environ, "KISS_SINGULARITY": "0"},
            capture_output=True, text=True, timeout=120,
        )
        assert done.returncode == 2, arguments
        assert done.stdout == ""
        assert done.stderr.startswith("usage: python -m kiss.core.singularity")
