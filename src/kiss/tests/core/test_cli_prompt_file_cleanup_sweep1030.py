# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end tests: a system prompt file that cannot be written is not left behind.

Both CLI adapters write the turn's system prompt to a private temp file
(``kiss-codex-*.md``, ``kiss-claude-*.md``) and delete it when the turn
ends.  Codex wrote it before entering the ``try`` that deletes it, so a
write that failed (a lone surrogate in the prompt, a full disk, a Stop
landing mid-write) left the file, holding the prompt, in the temp dir:
one more per retried attempt.

Each case runs in a child interpreter whose ``TMPDIR`` is a fresh
directory, so the files left there are exactly the turn's.

Codex then still made the file ahead of that ``try``: a Stop raised as
``mkstemp`` returned left the file, and its open descriptor, behind.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_CHILD = """
from kiss.core.models.model_info import model
m = model({model_name!r}, model_config={{"system_instruction": "Be brief \\ud800 here."}})
m.initialize("Say ok.")
try:
    m.generate()
except UnicodeEncodeError:
    print("write failed")
"""


# A Codex turn that ends as its prompt file is made; ``{arrange}`` runs first.
_CODEX_CHILD = """
import os, sys, tempfile, threading
from kiss.core.models.model_info import model
from kiss.core.tool_interrupt import inject_async_exception

def stop_as_the_file_is_created(frame, event, arg):
    if event == "c_return" and arg is os.open and frame.f_code is tempfile._mkstemp_inner.__code__:
        sys.setprofile(None)
        inject_async_exception(threading.get_ident(), KeyboardInterrupt)

m = model("codex/gpt-5.5", model_config={{"system_instruction": "Be brief."}})
m.initialize("Say ok.")
{arrange}
try:
    m.generate()
except (KeyboardInterrupt, FileNotFoundError) as error:
    print(type(error).__name__)
"""


def _run_turn(script: str, tmp_path: Path) -> tuple[str, list[Path]]:
    """Run *script* in a child whose temp dir is fresh; return its output and the files left."""
    temp_dir = tmp_path / "tmp"
    temp_dir.mkdir()
    env = {
        **os.environ,
        "TMPDIR": str(temp_dir),
        "TEMP": str(temp_dir),
        "TMP": str(temp_dir),
        # No saved ``codex login``: the turn's billing check cannot refuse it.
        "CODEX_HOME": str(tmp_path / "codex-home"),
    }
    child = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return child.stdout.strip() or child.stderr[-2000:], list(temp_dir.iterdir())


@pytest.mark.parametrize("model_name", ["codex/gpt-5.5", "cc/sonnet"])
def test_a_failed_system_prompt_write_leaves_no_file(tmp_path: Path, model_name: str) -> None:
    """The prompt cannot be encoded: the turn fails before the CLI starts, and no file stays."""
    assert _run_turn(_CHILD.format(model_name=model_name), tmp_path) == ("write failed", [])


@pytest.mark.parametrize(
    "arrange,error",
    [
        # The daemon's Stop, injected as ``mkstemp``'s ``os.open`` returns: the
        # file exists, its descriptor and its name are bound nowhere yet.
        ("sys.setprofile(stop_as_the_file_is_created)", "KeyboardInterrupt"),
        # No file can be made: the turn fails with that error, nothing to delete.
        ("tempfile.tempdir = os.path.join(tempfile.gettempdir(), 'missing')", "FileNotFoundError"),
    ],
)
def test_a_codex_prompt_file_that_is_not_made_whole_leaves_no_file(
    tmp_path: Path, arrange: str, error: str
) -> None:
    """The turn ends as its prompt file is being made: by a Stop (held back until the file's
    name is recorded for the turn's cleanup), or because no file can be made."""
    assert _run_turn(_CODEX_CHILD.format(arrange=arrange), tmp_path) == (error, [])
