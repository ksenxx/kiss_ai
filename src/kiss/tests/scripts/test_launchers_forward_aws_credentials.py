# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The ``rsorcar`` and ``sorcar-docker`` launchers carry Amazon Bedrock credentials.

``rsorcar`` copies this machine's API keys to a remote only when a shell rc
file holds a key, and skips the copy when the remote already counts one
(``scripts/count-api-keys.sh`` runs the same patterns there).  The Bedrock
credentials follow AWS's naming (``AWS_BEARER_TOKEN_BEDROCK``,
``AWS_ACCESS_KEY_ID`` + ``AWS_SECRET_ACCESS_KEY``) rather than the
``*_API_KEY`` / ``*_TOKEN`` convention, so both patterns list them by name.
``sorcar-docker`` forwards an explicit allowlist of variables into the
container; the five ``AWS_*`` settings are on it.

A remote whose daemon has sealed its key store (``kiss.core.key_store``:
``api_keys.env.kpq``, with ``api_keys.env`` a loader that holds no key) is
counted through its ``bin/kiss-keys export``; a sealed store that cannot be
printed is exit status 3, never a count.  A deployed branch too old to read
the sealed store gets a warning from ``rsorcar``'s remote script.

Each test executes the launcher's own bash block (cut out of the real file)
against temporary homes and environments.

Run with::

    uv run pytest src/kiss/tests/scripts/test_launchers_forward_aws_credentials.py -v
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from kiss.core import key_store
from kiss.core.processes import run_process_group

# Both launchers are POSIX shell scripts run from a Unix shell; Windows has
# no bash on PATH and never runs them.
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX launchers")

REPO = Path(__file__).resolve().parents[4]
RSORCAR = REPO / "rsorcar"
SORCAR_DOCKER = REPO / "sorcar-docker"
COUNT_SCRIPT = REPO / "scripts" / "count-api-keys.sh"

_AWS_ENV = {
    "AWS_BEARER_TOKEN_BEDROCK": "test-bearer",
    "AWS_ACCESS_KEY_ID": "AKIATEST",
    "AWS_SECRET_ACCESS_KEY": "test-secret",
    "AWS_SESSION_TOKEN": "test-session",
    "AWS_REGION": "eu-west-1",
}
_TIMEOUT = 60
"""Seconds a launcher block may run; the whole process group is killed after it."""


def _rsorcar_key_block() -> str:
    """Return the key-pattern and ``find_rc_file`` block of ``rsorcar``."""
    source = RSORCAR.read_text(encoding="utf-8")
    start = source.index("KEY_RE='")
    end = source.index("# Distil this machine", start)
    return source[start:end]


def _rc_probe(tmp_path: Path, rc_text: str) -> tuple[str, int]:
    """Run ``find_rc_file`` and the remote key count on a home whose ``.bashrc`` is *rc_text*."""
    home = tmp_path / "home"
    (home / ".kiss").mkdir(parents=True)
    (home / ".bashrc").write_text(rc_text, encoding="utf-8")
    (home / ".kiss" / "api_keys.env").write_text(rc_text, encoding="utf-8")
    result = _count_keys(home, find_rc_file=True)
    assert result.returncode == 0, result.stderr
    rc_file, count = result.stdout.splitlines()  # an empty first line: no rc file found
    return rc_file, int(count)


def _count_keys(home: Path, find_rc_file: bool = False) -> subprocess.CompletedProcess[str]:
    """Run ``scripts/count-api-keys.sh`` with ``rsorcar``'s two patterns on the home *home*.

    Args:
        home: The home directory the count runs in.
        find_rc_file: Print what ``find_rc_file`` finds (a line) before the count.

    Returns:
        The completed count.
    """
    script = (
        _rsorcar_key_block()
        + ('\nprintf "%s\\n" "$(find_rc_file)"\n' if find_rc_file else "")
        + 'export KEY_RE="$KEY_LINE_RE" FISH_RE="$FISH_KEY_LINE_RE"\n'
        + f'bash "{COUNT_SCRIPT}"\n'
    )
    return run_process_group(
        ["bash", "-c", script], _TIMEOUT, env={**os.environ, "HOME": str(home)}
    )


def _sealed_home(tmp_path: Path) -> Path:
    """Return a home whose ``~/.kiss`` holds two keys, sealed as the kiss-web daemon seals them."""
    home = tmp_path / "home"
    (home / ".kiss").mkdir(mode=0o700, parents=True)
    key_store.write(
        home / ".kiss",
        "export ANTHROPIC_API_KEY=sk-sealed\nexport GH_TOKEN='ghp sealed'\nexport EDITOR=vim\n",
    )
    return home


@pytest.mark.parametrize(
    "rc_text",
    [
        "export AWS_BEARER_TOKEN_BEDROCK=test-bearer\nexport AWS_REGION=us-east-1\n",
        "export AWS_ACCESS_KEY_ID=AKIATEST\nexport AWS_SECRET_ACCESS_KEY='test-secret'\n",
        "export ANTHROPIC_API_KEY=sk-test\n",
    ],
)
def test_rsorcar_recognises_bedrock_credentials(tmp_path: Path, rc_text: str) -> None:
    """An rc file holding only Bedrock credentials is found and counted like one with an API key."""
    rc_file, count = _rc_probe(tmp_path, rc_text)
    assert rc_file == str(tmp_path / "home" / ".bashrc")
    assert count >= 2  # api_keys.env and .bashrc both hold the credential


@pytest.mark.parametrize(
    "rc_text",
    [
        "export AWS_REGION=us-east-1\n",  # a region alone is not a credential
        "export AWS_BEARER_TOKEN_BEDROCK=\nexport AWS_ACCESS_KEY_ID=''\n",  # emptied values
        "# export AWS_SECRET_ACCESS_KEY=commented-out\n",
    ],
)
def test_rsorcar_ignores_non_credentials(tmp_path: Path, rc_text: str) -> None:
    """A region, an emptied assignment or a comment is not a key."""
    rc_file, count = _rc_probe(tmp_path, rc_text)
    assert rc_file == ""
    assert count == 0


def test_rsorcar_fish_pattern_recognises_bedrock_credentials(tmp_path: Path) -> None:
    """fish's ``set -gx AWS_SECRET_ACCESS_KEY value`` counts on the remote too."""
    home = tmp_path / "home"
    (home / ".config" / "fish").mkdir(parents=True)
    (home / ".config" / "fish" / "config.fish").write_text(
        "set -gx AWS_ACCESS_KEY_ID AKIATEST\nset -gx AWS_SECRET_ACCESS_KEY test-secret\n"
        "set -gx AWS_REGION us-east-1\n",
        encoding="utf-8",
    )
    counted = _count_keys(home)
    assert (counted.returncode, counted.stdout) == (0, "2\n")


def test_count_api_keys_counts_a_sealed_store(tmp_path: Path) -> None:
    """The keys of a sealed store count, and so does a line written beside the seal."""
    home = _sealed_home(tmp_path)
    loader = home / ".kiss" / "api_keys.env"
    assert "sk-sealed" not in loader.read_text(encoding="utf-8")  # the file holds no key
    counted = _count_keys(home)
    assert (counted.returncode, counted.stdout, counted.stderr) == (0, "2\n", "")
    with loader.open("a", encoding="utf-8") as file:
        file.write("export OPENAI_API_KEY=sk-plain\n")
    counted = _count_keys(home)
    assert (counted.returncode, counted.stdout) == (0, "3\n")


@pytest.mark.parametrize("missing", ["bin/kiss-keys", "keys/machine.kem"])
def test_count_api_keys_says_that_a_sealed_store_was_not_printed(
    tmp_path: Path, missing: str
) -> None:
    """Without its program, or with one that cannot open the store: status 3, no number
    and no key.  The machine has a key store of its own, which ``rsorcar`` then keeps."""
    home = _sealed_home(tmp_path)
    (home / ".kiss" / missing).unlink()
    counted = _count_keys(home)
    assert (counted.returncode, counted.stdout) == (3, "")
    assert f"the keys sealed in {home}/.kiss/api_keys.env.kpq were not printed" in counted.stderr
    assert "sk-sealed" not in counted.stderr and "ghp sealed" not in counted.stderr


def _old_branch_block() -> str:
    """Return what ``rsorcar``'s remote script runs for a branch without ``load_api_keys``."""
    source = RSORCAR.read_text(encoding="utf-8")
    rinfo = source[source.index("rinfo() {") :].split("\n", 1)[0]
    start = source.index('ENV_FILE_LINE=""')
    return rinfo + "\n" + source[start : source.index('cat > "$HOME/.config/systemd', start)]


def test_rsorcar_warns_when_the_deployed_branch_cannot_read_the_sealed_keys(
    tmp_path: Path,
) -> None:
    """The systemd mirror of an old branch holds the keys of a plain store; a sealed one warns."""
    sealed = _sealed_home(tmp_path)
    plain = tmp_path / "plain"
    (plain / ".kiss").mkdir(parents=True)
    (plain / ".kiss" / "api_keys.env").write_text("export GH_TOKEN=ghp-plain\n", encoding="utf-8")
    for home, is_sealed in ((sealed, True), (plain, False)):
        done = run_process_group(
            ["bash", "-euo", "pipefail", "-c", _old_branch_block()],
            _TIMEOUT,
            env={**os.environ, "HOME": str(home), "REMOTE_DIR": str(tmp_path / "old-checkout")},
        )
        assert done.returncode == 0, done.stdout + done.stderr
        mirror = (home / ".kiss" / "api_keys.systemd.env").read_text(encoding="utf-8")
        assert ("GH_TOKEN=" in mirror) is not is_sealed, mirror
        said = "WARNING: the API keys of this host are sealed in ~/.kiss/api_keys.env.kpq"
        assert (said in done.stdout) is is_sealed, done.stdout
        assert ("'uv run kiss-keys export'" in done.stdout) is is_sealed, done.stdout


def _docker_env_args(env: dict[str, str]) -> list[str]:
    """Run ``sorcar-docker``'s environment-collection block and return its ``docker run`` args."""
    source = SORCAR_DOCKER.read_text(encoding="utf-8")
    block = source[source.index("ENV_ARGS=()") : source.index("# 6. Start container")]
    result = run_process_group(
        ["bash", "-c", block + '\nprintf "%s\\n" "${ENV_ARGS[@]}"'], _TIMEOUT, env=env
    )
    assert result.returncode == 0, result.stderr
    return [line for line in result.stdout.splitlines() if line]


def test_sorcar_docker_forwards_aws_credentials() -> None:
    """Every AWS variable set in the launching shell reaches the container; unset ones do not."""
    # Only synthetic values: an inherited secret would be printed by a failed assertion.
    base = {"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"}
    args = _docker_env_args({**base, **_AWS_ENV})
    assert args == [
        item for key in _AWS_ENV for item in ("-e", f"{key}={_AWS_ENV[key]}")
    ]
    partial = {**base, "AWS_ACCESS_KEY_ID": "AKIATEST", "AWS_SECRET_ACCESS_KEY": "s"}
    assert _docker_env_args(partial) == [
        "-e", "AWS_ACCESS_KEY_ID=AKIATEST", "-e", "AWS_SECRET_ACCESS_KEY=s"
    ]
    assert _docker_env_args(base) == []
