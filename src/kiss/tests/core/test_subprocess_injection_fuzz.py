# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Property-based / fuzzing tests for the shell-RC API-key code paths.

Core-only tests (depending only on ``kiss.core``) moved here from
``kiss.tests.server.test_subprocess_injection_fuzz``; the non-core tests remain there.

Every scenario runs the real code in a fresh interpreter whose ``HOME``,
``KISS_HOME`` and ``SHELL`` point into the test's own temporary
directory: ``save_api_key`` exports the key into ``os.environ`` and the
umask scenario changes the process-wide umask, neither of which may leak
into the pytest process.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import string
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

SHELL_METACHARS = list("\"'`$\\;|&<>(){}*?[]!#%^~ \t")


def _rng_payload(rng: random.Random, *, length_max: int = 40,
                 forbid: str = "\n\r\0") -> str:
    """Return a random string of shell metacharacters and ASCII fillers.

    Excludes characters in ``forbid`` because RC-file export lines
    can't represent newlines without continuation, and NUL is rejected
    by every UNIX exec().
    """
    pool = SHELL_METACHARS + list("abcXYZ012")
    pool = [c for c in pool if c not in forbid]
    return "".join(rng.choice(pool) for _ in range(rng.randint(1, length_max)))


posix_shells = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shells required")

# Saves each value of stdin's JSON list, then sources the RC in a shell
# whose environment is the one this interpreter started with: the key is
# absent there, so only the RC's hook can set it.
_SAVE_EACH_SCRIPT = r"""
import json, os, stat, subprocess, sys
from kiss.core.user_config import save_api_key

shell, rc, store = sys.argv[1:]
shell_env = dict(os.environ)
results = []
for value, umask in json.load(sys.stdin):
    if umask is not None:
        os.umask(umask)
    save_api_key("OPENAI_API_KEY", value)
    done = subprocess.run(
        [shell, "-c", 'source "$1" && printf %s "$OPENAI_API_KEY"', shell, rc],
        env=shell_env, capture_output=True, text=True, timeout=10, check=False,
    )
    modes = [stat.S_IMODE(os.stat(path).st_mode) for path in (rc, store)]
    results.append([done.returncode, done.stdout, done.stderr, modes])
print(json.dumps(results))
"""

_LOAD_KEYS_SCRIPT = """
import os
from kiss.core.user_config import load_api_keys

load_api_keys()
print(os.environ.get("OPENAI_API_KEY", ""))
"""


def _isolated_env(home: Path, shell: str) -> dict[str, str]:
    """Return this process's environment rooted at *home*, without an OpenAI key."""
    env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
    env.update(HOME=str(home), KISS_HOME=str(home / ".kiss"), SHELL=f"/bin/{shell}")
    return env


def _save_each(
    home: Path, shell: str, values: list[str], umasks: list[int] | None = None,
) -> list[Any]:
    """Save each value as ``OPENAI_API_KEY`` in a fresh interpreter rooted at *home*.

    After each save the shell's RC under *home* is sourced in a clean
    shell; one ``[returncode, stdout, stderr, [rc mode, store mode]]``
    is returned per value.  ``umasks`` sets the umask before each save.
    """
    rc = home / (".zshrc" if shell == "zsh" else ".bashrc")
    store = home / ".kiss" / "api_keys.env"
    per_save_umasks: list[int | None] = list(umasks) if umasks else [None] * len(values)
    done = subprocess.run(
        [sys.executable, "-c", _SAVE_EACH_SCRIPT, shell, str(rc), str(store)],
        input=json.dumps(list(zip(values, per_save_umasks, strict=True))),
        env=_isolated_env(home, shell), capture_output=True, text=True, timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    results: list[Any] = json.loads(done.stdout.splitlines()[-1])
    return results


@posix_shells
@pytest.mark.parametrize("shell", ["bash", "zsh"])
def test_payloads_round_trip_without_injection(shell: str, tmp_path: Path) -> None:
    """Random metacharacter payloads and a known injection corpus round-trip, and none fires."""
    if not shutil.which(shell):
        pytest.skip(f"{shell} not installed")
    home = tmp_path / "home"
    home.mkdir()
    m = tmp_path / "pwned"
    rng = random.Random(0xFAFA)
    values = [_rng_payload(rng) for _ in range(200)] + [
        f"$(touch {m})",
        f"`touch {m}`",
        f'"; touch {m}; #',
        f'"$(touch {m})"',
        f"'\";touch {m};echo '",
        f'\\";touch {m};\\"',
        f"$IFS$9touch$IFS{m}",
        f"${{IFS}}touch${{IFS}}{m}",
        f'"; touch {m}; echo "',
        f"'; touch {m}; echo '",
        f'"; touch "{m}"; echo "',
        "$IFS",
        "${IFS}",
        f"&& touch {m}",
        f"; touch {m}",
        f"| touch {m}",
        f">/dev/null && touch {m}",
        f"<(touch {m})",
        f">(touch {m})",
        f"$((touch {m}))",
        f"$'\\x60touch\\x20{m}\\x60'",
    ]
    for value, (code, out, err, _modes) in zip(
        values, _save_each(home, shell, values), strict=True,
    ):
        assert (code, out) == (0, value), err
    assert not m.exists(), "an injected command ran"


@posix_shells
@pytest.mark.skipif(shutil.which("bash") is None, reason="bash required")
def test_store_and_rc_mode_0600_under_each_umask(tmp_path: Path) -> None:
    """Under any umask, the key store and the hooked RC are written with mode 0600."""
    rng = random.Random(0xC0DE)
    umasks = [0o000, 0o022, 0o027, 0o077, 0o002, 0o007]
    values = [
        "secret-" + "".join(rng.choice(string.ascii_letters) for _ in range(20))
        for _ in umasks
    ]
    for umask, (code, out, err, modes) in zip(
        umasks, _save_each(tmp_path, "bash", values, umasks), strict=True,
    ):
        assert (code, modes) == (0, [0o600, 0o600]), f"umask={oct(umask)}: {err}"


@posix_shells
@pytest.mark.skipif(shutil.which("bash") is None, reason="bash required")
def test_migration_sources_rc_under_metacharacter_home(tmp_path: Path) -> None:
    """The key migration shell-quotes the RC path.

    Under a HOME full of shell metacharacters, an RC key whose value only
    a shell can compute is still sourced and imported.
    """
    rng = random.Random(0xCAFE)
    for _ in range(20):
        home = tmp_path / f"d-{_rng_payload(rng, length_max=10, forbid='\n\r\0/')}"
        try:
            home.mkdir()
        except OSError:
            continue
        (home / ".bashrc").write_text('export OPENAI_API_KEY="$(printf present)"\n')
        done = subprocess.run(
            [sys.executable, "-c", _LOAD_KEYS_SCRIPT],
            env=_isolated_env(home, "bash"), capture_output=True, text=True, timeout=120,
            check=False,
        )
        assert (done.returncode, done.stdout.strip()) == (0, "present"), (home, done.stderr)
