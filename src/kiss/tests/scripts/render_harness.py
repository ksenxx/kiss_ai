# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Run the scripts of ``scripts/`` that render with Playwright's Chromium, for their tests.

``test_sorcar_showcase.py`` and ``test_sorcar_demo.py`` run their script
the same way: in an empty folder, with a temp directory of its own, on
this checkout's ``kiss``, the whole process group (the encoder included)
killed at the timeout, and skipped where Chromium or the editor's CDN is
missing.
"""

from __future__ import annotations

import contextlib
import importlib
import subprocess
import sys
import urllib.request
from pathlib import Path
from types import ModuleType

import pytest

from kiss.core.processes import run_process_group
from kiss.tests.conftest import source_pinned_env

SCRIPTS = Path(__file__).resolve().parents[4] / "scripts"
# The longest a probe of a rendered picture or video may take, in seconds.
PROBE_TIMEOUT = 120


def script_module(name: str) -> ModuleType:
    """Import a module of ``scripts/`` the way the script itself finds it.

    ``scripts/`` is on ``sys.path`` only while the import runs: the
    modules import each other at their top, so none needs it later.
    """
    added = str(SCRIPTS) not in sys.path
    if added:
        sys.path.insert(0, str(SCRIPTS))
    try:
        return importlib.import_module(name)
    finally:
        if added:
            with contextlib.suppress(ValueError):
                sys.path.remove(str(SCRIPTS))


def render(
    tmp_path: Path, script: str, *args: str, timeout: float, path: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Run ``scripts/<script>`` in the empty folder ``cwd`` of *tmp_path*, with its own temp dir.

    *path* replaces the child's ``PATH``.  Where Playwright has no browser
    installed there is nothing to run, and the calling test is skipped.

    Raises:
        subprocess.TimeoutExpired: When the script ran past *timeout*
            seconds; its whole process group was killed.
    """
    temp, cwd = tmp_path / "temp", tmp_path / "cwd"
    temp.mkdir(exist_ok=True)
    cwd.mkdir(exist_ok=True)
    env = source_pinned_env(TMPDIR=str(temp), TEMP=str(temp), TMP=str(temp), COLUMNS="500")
    if path is not None:
        env["PATH"] = path
    done = run_process_group(
        [sys.executable, str(SCRIPTS / script), *args], timeout, env=env, cwd=str(cwd)
    )
    if "Executable doesn't exist" in done.stderr:
        pytest.skip("Playwright's Chromium is not installed")
    return done


def editor_cdn_answers() -> bool:
    """Whether the CDN answers that the chat page loads its editor from (``main.js``)."""
    try:
        with urllib.request.urlopen(
            "https://cdn.jsdelivr.net/npm/monaco-editor/package.json", timeout=15
        ) as answer:
            return bool(answer.status == 200)
    except OSError:
        return False


def rehearse(tmp_path: Path, script: str, timeout: float) -> subprocess.CompletedProcess[str]:
    """Run ``scripts/<script> --rehearse`` as :func:`render` does.

    Both scripts play the editor scene (``storyboard.code``), so the
    calling test is skipped where the editor's CDN does not answer, and
    where it stopped answering during the run (the script then fails
    with ``storyboard.NO_EDITOR``).  Every other failure is returned.
    """
    pytest.importorskip("playwright.sync_api")
    if not editor_cdn_answers():
        pytest.skip("the editor scene needs the editor's CDN")
    done = render(tmp_path, script, "--rehearse", timeout=timeout)
    if done.returncode != 0 and script_module("showcase.storyboard").NO_EDITOR in done.stderr:
        # The CDN answered above and not the chat page since: a busy machine's
        # network changes (containers coming and going) abort the page's requests.
        pytest.skip("the editor's CDN stopped answering during the run")
    return done
