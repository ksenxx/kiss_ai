# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``install.sh`` installs KISS Sorcar into ``$KISS_HOME/kiss``: the
library byte-compiled (``.pyc`` only), the files a runtime reads as Python
scripts (the SEAs, the ``/cron`` agent, ``_version.py``) kept as source,
the webapp frontend (``media/``) and the project files uv builds the venv
from, and nothing from the tests or the webapp's JS tooling.

The tests extract the ``kiss-app-files`` block of the script verbatim and
run it for real in a sandbox: against this checkout (git) and against a
small fake checkout without git (the ``find`` fallback), then import the
compiled library and resolve every bundled SEA from the installed copy.
The Python environment is built with the real uv for a project without
dependencies.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path

import pytest

from kiss.core.processes import run_process_group
from kiss.tests.conftest import is_root, posix_only
from kiss.tests.scripts.test_install_script_heartbeat import _extract_signal_helpers
from kiss.tests.scripts.test_install_update_lock import SIGNAL_DEFAULTS

pytestmark = posix_only("install.sh is a bash installer (Darwin/Linux only)")

REPO = Path(__file__).resolve().parents[4]
INSTALL_APP = REPO / "install.sh"
MEDIA = "src/kiss/webapp/media"
TIMEOUT = 600
"""Seconds any command of these tests may take: far more than any needs, it ends a hung one."""


def extract_block(name: str) -> str:
    """Return the block of install.sh between ``# BEGIN: <name>`` and ``# END: <name>``."""
    text = INSTALL_APP.read_text()
    match = re.search(
        rf"^# BEGIN: {name}\b.*?\n(.*?)^# END: {name}$", text, re.MULTILINE | re.DOTALL
    )
    assert match, f"{name} block not found in install.sh"
    return match.group(1)


def extract_app_files_block() -> str:
    """Return the ``kiss-app-files`` block of install.sh after the ``kiss-platform`` one it uses."""
    return extract_block("kiss-platform") + extract_block("kiss-app-files")


def run_block(
    project_dir: Path, home: Path, commands: str, mode: str = "--dev"
) -> subprocess.CompletedProcess[str]:
    """Run *commands* after the extracted block with the installer's variables set.

    ``$APP_DIR/.venv/bin/python`` is this test's interpreter, so
    ``compile_app_library`` writes ``.pyc`` files the test can import.
    *mode* is the kind of install: ``--dev`` (a developer's) or empty (a customer's).
    """
    app_dir = home / "kiss"
    venv_bin = app_dir / ".venv" / "bin"
    venv_bin.mkdir(parents=True, exist_ok=True)
    python = venv_bin / "python"
    if not python.exists():
        python.symlink_to(sys.executable)
    harness = (
        "set -eo pipefail\n"
        f'PROJECT_DIR="{project_dir}"\n'
        f'KISS_HOME_DIR="{home}"\n'
        f'APP_DIR="{app_dir}"\n'
        f'_KISS_MODE="{mode}"\n'
        f"{extract_block('kiss-install-mode')}\n"
        f"{extract_app_files_block()}\n"
        f"{commands}\n"
    )
    return run_process_group(["bash", "-c", harness], TIMEOUT, cwd=str(project_dir))


def installed_python_files(app_dir: Path) -> tuple[set[str], set[str]]:
    """Return the app-relative ``.py`` and ``.pyc`` paths under ``src``."""
    src = app_dir / "src"
    py = {str(p.relative_to(app_dir)) for p in src.rglob("*.py")}
    pyc = {str(p.relative_to(app_dir)) for p in src.rglob("*.pyc")}
    return py, pyc


@pytest.fixture(scope="module")
def installed_app(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The checkout copied and byte-compiled into ``<home>/kiss``, once per module."""
    home = tmp_path_factory.mktemp("kiss-home")
    result = run_block(REPO, home, "copy_app_files\ncopy_brand_overlay\ncompile_app_library")
    assert result.returncode == 0, result.stdout + result.stderr
    assert re.search(r"Copied \d+ files to ", result.stdout), result.stdout
    assert re.search(r"Byte-compiled \d+ modules; \d+ Python scripts kept as source", result.stdout)
    return home / "kiss"


def test_bash_syntax_and_executable() -> None:
    """The script parses and is executable like install.sh."""
    assert os.access(INSTALL_APP, os.X_OK)
    subprocess.run(["bash", "-n", str(INSTALL_APP)], check=True, timeout=TIMEOUT)


def test_project_files_and_frontend_installed(installed_app: Path) -> None:
    """The venv inputs and the webapp frontend are in the app directory."""
    for name in ("pyproject.toml", "uv.lock", "README.md", "LICENSE"):
        assert (installed_app / name).is_file(), name
    for name in ("chat.html", "main.js", "main.css", "theme.js", "brand.json", "kiss-icon.svg"):
        assert (installed_app / MEDIA / name).is_file(), name
    # Data files the runtime reads next to its modules travel too.
    assert (installed_app / "src/kiss/SYSTEM.md").is_file()
    assert (installed_app / "src/kiss/core/models/MODEL_INFO.json").is_file()
    # The checkout's commit hash, shown next to the version in Settings.
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True,
        timeout=TIMEOUT,
    ).stdout.strip()
    assert head
    assert (installed_app / "src/kiss/core/_commit.txt").read_text().strip() == head


def test_tests_and_webapp_tooling_excluded(installed_app: Path) -> None:
    """No test files, and nothing of the webapp but its media/ frontend."""
    assert not (installed_app / "src/kiss/tests").exists()
    webapp = installed_app / "src/kiss/webapp"
    assert sorted(p.name for p in webapp.iterdir()) == ["media"]


def test_library_is_byte_compiled_and_scripts_kept(installed_app: Path) -> None:
    """Modules are ``.pyc`` only; path-loaded scripts stay ``.py`` with no ``.pyc`` twin."""
    py, pyc = installed_python_files(installed_app)
    assert not list((installed_app / "src").rglob("__pycache__"))
    for module in (
        "src/kiss/server/web_server",
        "src/kiss/agents/sorcar/agent_dispatch",
        "src/kiss/agents/sorcar/sea_commands",
        "src/kiss/agents/third_party_agents/slack/__init__",
        "src/kiss/__init__",
    ):
        assert module + ".pyc" in pyc, module
        assert module + ".py" not in py, module
    for script in (
        "src/kiss/agents/seas/sorcar/sorcar_sea.py",
        "src/kiss/agents/seas/__init__.py",
        "src/kiss/agents/third_party_agents/slack/slack_sea.py",
        "src/kiss/agents/sorcar/cron_agent.py",
        "src/kiss/agents/sorcar/cron_prompt_sea.py",
        "src/kiss/agents/sorcar/chat_summary.py",
        "src/kiss/agents/sorcar/history_columns.py",
        "src/kiss/agents/sorcar/db_files.py",
        "src/kiss/scripts/sync_db.py",
        "src/kiss/scripts/carry_over_tables.py",
        "src/kiss/scripts/merge_memory_pages.py",
        "src/kiss/core/_version.py",
    ):
        assert script in py, script
        assert script[:-3] + ".pyc" not in pyc, script
    # Every remaining .py is one of the kept kinds, nothing else slipped through.
    for path in py:
        assert (
            path.startswith("src/kiss/agents/seas/")
            or path.endswith("_sea.py")
            or path
            in {
                "src/kiss/agents/sorcar/cron_agent.py",
                "src/kiss/agents/sorcar/chat_summary.py",
                "src/kiss/agents/sorcar/history_columns.py",
                "src/kiss/agents/sorcar/db_files.py",
                "src/kiss/scripts/sync_db.py",
                "src/kiss/scripts/carry_over_tables.py",
                "src/kiss/scripts/merge_memory_pages.py",
                "src/kiss/core/_version.py",
            }
        ), path


def test_compiled_library_imports_and_resolves_seas(installed_app: Path) -> None:
    """The installed copy imports from ``.pyc`` and every bundled SEA loads from its ``.py``."""
    probe = """
from pathlib import Path
import kiss, kiss.server.web_server as w
from kiss.agents.sorcar.sea_commands import bundled_commands, load_sea, sea_settings
assert w.__file__.endswith("web_server.pyc"), w.__file__
assert kiss.__file__.endswith("__init__.pyc"), kiss.__file__
commands = bundled_commands()
assert len(commands) > 50, commands
for name, path in sorted(commands.items()):
    assert path.suffix == ".py" and path.is_file(), (name, path)
    load_sea(path)
    sea_settings(path)
assert commands["cron"].name == "cron_agent.py"
assert commands["slack"].name == "slack_sea.py"
# The Sorcar SEA itself is hidden from the command list but dispatched by path.
from kiss.agents.sorcar import agent_dispatch
agents = Path(agent_dispatch.__file__).resolve().parents[1]
load_sea(agents / "seas" / "sorcar" / "sorcar_sea.py")
# sync_db ships its own source and the SHIPPED_MODULES to the remote: all must be Python text.
from kiss.scripts import sync_db
shipped = [sync_db._shipped_module_path(name) for name in sync_db.SHIPPED_MODULES]
for source_path in (sync_db._script_path(), *shipped):
    compile(sync_db._read_source(source_path), source_path, "exec")
# /sync_history_and_memory ships memory_delta.py and merge_memory_pages.py the same way.
from kiss.agents.seas.sync_history_and_memory import memory_delta, peer_sync
for source_path in (peer_sync.MEMORY_DELTA_PATH, peer_sync.MERGE_PAGES_PATH):
    assert source_path.suffix == ".py", source_path
    compile(source_path.read_bytes(), str(source_path), "exec")
assert memory_delta.merge_module().TOMBSTONES_DIR == ".tombstones"
# The Settings header shows the version and, in parentheses, the installed commit.
commit = (Path(w.__file__).parent.parent / "core" / "_commit.txt").read_text().strip()
assert w._read_commit() == commit != ""
assert f"Configuration {w._read_version()} ({commit})<" in w._build_html()
# A saved chat page records both in its last line.
saved = f"version {w._read_version()}, commit {commit}</footer>"
assert saved in w._build_share_page("t", "<p>x</p>")
# Without the file (a tarball install, outside any git work tree) only the version shows,
# and a saved page records the commit as unknown.
# (git missing or hanging, the except branch of _read_commit, is not reproducible here.)
commit_file = Path(w.__file__).parent.parent / "core" / "_commit.txt"
commit_file.rename(commit_file.with_suffix(".bak"))
try:
    assert w._read_commit() == ""
    assert f"Configuration {w._read_version()}<" in w._build_html()
    saved = f"version {w._read_version()}, commit unknown</footer>"
    assert saved in w._build_share_page("t", "<p>x</p>")
finally:
    commit_file.with_suffix(".bak").rename(commit_file)
# An install whose _version.py is gone records the version as unknown too.
version = w._read_version()
version_file = Path(w.__file__).parent.parent / "core" / "_version.py"
version_file.rename(version_file.with_suffix(".bak"))
try:
    saved = f"version unknown, commit {commit}</footer>"
    assert saved in w._build_share_page("t", "<p>x</p>")
finally:
    version_file.with_suffix(".bak").rename(version_file)
assert w._read_version() == version != ""
# The program a shell runs for the sealed API keys runs this copy's compiled module,
# which it finds itself: the shell's environment names no source tree.
import os, subprocess, tempfile
from kiss.core import key_store
assert key_store.__file__.endswith("key_store.pyc"), key_store.__file__
with tempfile.TemporaryDirectory() as keys_home:
    key_store.write(Path(keys_home), "export OF_THE_INSTALLED=copy")
    command = ["sh", keys_home + "/bin/kiss-keys", "export"]
    shell = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    printed = subprocess.run(
        command, capture_output=True, text=True, cwd=keys_home, env=shell, timeout=60)
    assert (printed.returncode, printed.stdout) == (0, "export OF_THE_INSTALLED=copy"), printed
print("ok", len(commands), w._read_version())
"""
    # Without the variable the kept sources (_version.py, the SEAs) would leave __pycache__
    # folders in the installed copy that test_library_is_byte_compiled_and_scripts_kept forbids.
    env = dict(os.environ, PYTHONPATH=str(installed_app / "src"), PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(installed_app),
        timeout=TIMEOUT,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("ok "), result.stdout


def fake_checkout(root: Path) -> Path:
    """A minimal checkout without git: the ``find`` fallback of list_app_files."""
    checkout = root / "checkout"
    files = {
        "pyproject.toml": "[project]\nname='x'\n",
        "src/kiss/__init__.py": "",
        "src/kiss/core/mod.py": "VALUE = 1\n",
        "src/kiss/core/_commit.txt": "abc1234\n",
        "src/kiss/core/__pycache__/mod.cpython-313.pyc": "stale",
        "src/kiss/core/stale.pyc": "stale",
        "src/kiss/core/.DS_Store": "junk",
        "src/kiss/agents/seas/demo/demo_sea.py": "SEA = True\n",
        "src/kiss/tests/test_mod.py": "def test(): pass\n",
        f"{MEDIA}/chat.html": "<html></html>",
        f"{MEDIA}/brand.css": "stock",
        "src/kiss/webapp/package.json": "{}",
        "src/kiss/webapp/test/chat.test.js": "export {}",
        "src/kiss/webapp/node_modules/x/index.js": "",
        ".brand/brand.css": "branded",
    }
    for rel, text in files.items():
        path = checkout / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return checkout


@pytest.mark.parametrize("inside_another_repository", [False, True])
def test_find_fallback_without_git(tmp_path: Path, inside_another_repository: bool) -> None:
    """A tree without git history is copied by ``find`` with the same exclusions.

    Also when it lies inside some other repository, as the Mac package's
    payload does in a home directory kept under version control: git
    answers there, and lists none of the tree's files.
    """
    if inside_another_repository:
        subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, timeout=TIMEOUT)
    checkout = fake_checkout(tmp_path)
    home = tmp_path / "home"
    result = run_block(checkout, home, "copy_app_files\ncopy_brand_overlay\ncompile_app_library")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Copied 7 files to " in result.stdout, result.stdout
    assert "Byte-compiled 2 modules; 1 Python scripts kept as source" in result.stdout
    app = home / "kiss"
    installed = sorted(
        str(p.relative_to(app)) for p in app.rglob("*") if p.is_file() and ".venv" not in p.parts
    )
    assert installed == [
        "pyproject.toml",
        "src/kiss/__init__.pyc",
        "src/kiss/agents/seas/demo/demo_sea.py",
        "src/kiss/core/_commit.txt",
        "src/kiss/core/mod.pyc",
        f"{MEDIA}/brand.css",
        f"{MEDIA}/chat.html",
    ]
    assert (app / MEDIA / "brand.css").read_text() == "branded"
    assert "src/kiss/webapp/media/brand.css" in result.stdout
    # The commit such a tree ships (the Mac package's payload has one) is
    # the one the Settings panel shows.
    assert (app / "src/kiss/core/_commit.txt").read_text() == "abc1234\n"


def test_rerun_replaces_stale_files(tmp_path: Path) -> None:
    """A second copy drops files the checkout no longer has and keeps the venv."""
    checkout = fake_checkout(tmp_path)
    home = tmp_path / "home"
    assert run_block(checkout, home, "copy_app_files").returncode == 0
    (checkout / "src/kiss/core/mod.py").unlink()
    (home / "kiss" / ".venv" / "marker").write_text("keep")
    result = run_block(checkout, home, "copy_app_files")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (home / "kiss/src/kiss/core/mod.py").exists()
    assert (home / "kiss/.venv/marker").read_text() == "keep"


WHOLE_BYTES = 64 * 1024 * 1024
"""The size of the file whose copy a reader watches: tar writes it in thousands of pieces."""


def _note_sizes(path: Path, over: threading.Event, sizes: set[int]) -> None:
    """Add to *sizes* every size the file *path* is found to have until *over* is set."""
    while not over.is_set():
        try:
            sizes.add(path.stat().st_size)
        except OSError:
            pass  # its folder is between the two renames that replace it


def test_a_file_of_the_app_is_whole_from_the_moment_it_is_there(tmp_path: Path) -> None:
    """A kiss-web that runs from the app reads its files while an update replaces them.

    macOS and Linux leave it up during an update.  What it finds under a
    name is a whole file, of the app before or of the new one: the first
    part of one is a script that no page can run.
    """
    checkout = fake_checkout(tmp_path)
    (checkout / MEDIA / "main.js").write_bytes(b"x" * WHOLE_BYTES)
    home = tmp_path / "home"
    assert run_block(checkout, home, "copy_app_files").returncode == 0
    sizes: set[int] = set()
    over = threading.Event()
    reader = threading.Thread(
        target=_note_sizes, args=(home / "kiss" / MEDIA / "main.js", over, sizes), daemon=True,
    )
    reader.start()
    try:
        result = run_block(checkout, home, "copy_app_files")
    finally:
        over.set()
        reader.join(TIMEOUT)
    assert result.returncode == 0, result.stdout + result.stderr
    assert sizes == {WHOLE_BYTES}, sorted(sizes)[:4]


@pytest.mark.skipif(is_root(), reason="root reads a file that nobody may read")
def test_a_copy_that_fails_leaves_the_app_as_it_was(tmp_path: Path) -> None:
    """The files are replaced once all of them are copied: a copy that fails replaces none."""
    checkout = fake_checkout(tmp_path)
    home = tmp_path / "home"
    assert run_block(checkout, home, "copy_app_files").returncode == 0
    (checkout / "src/kiss/core/mod.py").write_text("VALUE = 2\n")
    unread = checkout / MEDIA / "chat.html"
    unread.chmod(0)
    result = run_block(checkout, home, "copy_app_files")
    unread.chmod(0o600)
    assert result.returncode != 0, result.stdout + result.stderr
    app = home / "kiss"
    assert (app / "src/kiss/core/mod.py").read_text() == "VALUE = 1\n"
    assert (app / MEDIA / "chat.html").read_text() == "<html></html>"
    assert sorted(entry.name for entry in app.iterdir()) == [".venv", "pyproject.toml", "src"]


PRIVATE_PACKAGE = {
    "singularity/__init__.py": "",
    "singularity/multiuser/__init__.py": "",
    "singularity/multiuser/users.py": "VALUE = 2\n",
    "singularity/seas/__init__.py": "",
    "singularity/seas/tune/tune_sea.py": "SEA = True\n",
    "singularity/seas/tune/helper.py": "HELP = True\n",
    "singularity/simpleapp/__init__.py": "",
    "singularity/simpleapp/demo_sea.py": "SEA = True\n",
    "singularity/simpleapp/static/app.js": "export {}",
    "singularity/webapp/__init__.py": "",
    "singularity/webapp/media/userChat.js": "export {}",
    "singularity/webapp/fragments/main.js": "// a part",
    "singularity/webapp/partials/panel.html": "<p></p>",
    "singularity/webapp/run-tests.js": "export {}",
    "singularity/webapp/test/userChat.test.js": "export {}",
    "singularity/tests/__init__.py": "",
    "singularity/tests/test_users.py": "def test(): pass\n",
    "singularity/showcase/__init__.py": "",
    "singularity/showcase/data_users.py": "VALUE = 4\n",
    "singularity/docs/README.md": "# text",
    "singularity/relay/main.go": "package main",
    "singularity/office/tests/conftest.py": "VALUE = 3\n",
}
"""A private package as a checkout may hold one next to ``src``, with what stays behind.

Its Python packages are ``multiuser``, ``seas``, ``simpleapp``, ``webapp``,
``tests`` and ``showcase``; ``docs``, ``relay`` and ``office`` are projects of
their own.
"""

ASK_THE_LOADER = (
    "from kiss.core import singularity\n"
    "users = singularity.module('multiuser.users')\n"
    "compiled = users and (users.VALUE, users.__file__.endswith('users.pyc'))\n"
    "print(singularity.installed(), compiled)\n"
)
"""Asks an installed copy's loader for a module of the private package."""


def _ask_the_loader(app: Path) -> str:
    """Return what the loader of the installed copy *app* answers :data:`ASK_THE_LOADER`."""
    env = {name: value for name, value in os.environ.items() if name != "KISS_SINGULARITY"}
    env["PYTHONPATH"] = str(app / "src")
    asked = subprocess.run(
        [sys.executable, "-c", ASK_THE_LOADER], capture_output=True, text=True, env=env,
        cwd=str(app.parent), check=False, timeout=TIMEOUT,
    )
    assert asked.returncode == 0, asked.stderr
    return asked.stdout.strip()


def test_a_checkouts_private_package_is_installed_with_it_and_goes_with_it(tmp_path: Path) -> None:
    """The app gets the Python packages of its checkout's private package, compiled.

    They are compiled like the library.  Its SEAs stay scripts, in its
    ``seas`` and elsewhere; its tests, its part of the showcase, the web
    app's JS tooling and the folders that are no Python package
    (documents, the tunnel server, the office suite) stay behind, and
    every other file comes, whatever its folder or name.
    The installed loader finds the compiled package.  Installed again
    from a checkout whose folder is no package any more (it lost its
    ``__init__.py``), the app has none of it.
    """
    checkout = fake_checkout(tmp_path)
    shutil.copy(REPO / "src/kiss/core/singularity.py", checkout / "src/kiss/core/singularity.py")
    for rel, text in PRIVATE_PACKAGE.items():
        path = checkout / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    home = tmp_path / "home"
    app = home / "kiss"
    result = run_block(checkout, home, "copy_app_files\ncompile_app_library")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Byte-compiled 8 modules; 5 Python scripts kept as source" in result.stdout
    assert sorted(
        str(p.relative_to(app)) for p in (app / "singularity").rglob("*") if p.is_file()
    ) == [
        "singularity/__init__.pyc",
        "singularity/multiuser/__init__.pyc",
        "singularity/multiuser/users.pyc",
        "singularity/seas/__init__.py",
        "singularity/seas/tune/helper.py",
        "singularity/seas/tune/tune_sea.py",
        "singularity/simpleapp/__init__.pyc",
        "singularity/simpleapp/demo_sea.py",
        "singularity/simpleapp/static/app.js",
        "singularity/webapp/__init__.pyc",
        "singularity/webapp/fragments/main.js",
        "singularity/webapp/media/userChat.js",
        "singularity/webapp/partials/panel.html",
    ]
    assert _ask_the_loader(app) == "True (2, True)"

    (checkout / "singularity/__init__.py").unlink()
    result = run_block(checkout, home, "copy_app_files\ncompile_app_library")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (app / "singularity").exists()
    assert _ask_the_loader(app) == "False None"


def test_a_git_checkout_installs_a_file_named_outside_ascii(tmp_path: Path) -> None:
    """git would quote such a name in its list of files: the file is installed all the same."""
    checkout = tmp_path / "checkout"
    (checkout / MEDIA).mkdir(parents=True)
    (checkout / MEDIA / "caf\u00e9.js").write_text("export {}")
    subprocess.run(["git", "init", "-q", str(checkout)], check=True, timeout=TIMEOUT)
    subprocess.run(["git", "-C", str(checkout), "add", "-A"], check=True, timeout=TIMEOUT)
    home = tmp_path / "home"
    result = run_block(checkout, home, "copy_app_files")
    assert result.returncode == 0, result.stdout + result.stderr
    names = [unicodedata.normalize("NFC", p.name) for p in (home / "kiss" / MEDIA).iterdir()]
    assert names == ["caf\u00e9.js"]


def test_empty_checkout_is_an_error(tmp_path: Path) -> None:
    """Nothing to install fails the step instead of producing an empty app."""
    checkout = tmp_path / "checkout"
    (checkout / "src/kiss").mkdir(parents=True)
    result = run_block(checkout, tmp_path / "home", "copy_app_files")
    assert result.returncode != 0
    assert "ERROR: no files to install found" in result.stdout


def test_compile_failure_is_reported(tmp_path: Path) -> None:
    """A module that does not compile fails the step (the source is left in place)."""
    checkout = fake_checkout(tmp_path)
    (checkout / "src/kiss/core/broken.py").write_text("def (:\n")
    home = tmp_path / "home"
    result = run_block(checkout, home, "copy_app_files\ncompile_app_library")
    assert result.returncode != 0
    assert (home / "kiss/src/kiss/core/broken.py").exists()


@pytest.mark.skipif(is_root(), reason="root walks a folder that nobody may read")
def test_a_folder_the_compile_step_cannot_walk_fails_it(tmp_path: Path) -> None:
    """The sources of such a folder would stay uncompiled: the step fails instead."""
    checkout = fake_checkout(tmp_path)
    home = tmp_path / "home"
    locked = home / "kiss/src/kiss/core"
    lock = f"chmod 000 {shlex.quote(str(locked))}"
    result = run_block(checkout, home, f"copy_app_files\n{lock}\ncompile_app_library")
    locked.chmod(0o700)
    assert result.returncode != 0, result.stdout + result.stderr
    assert (locked / "mod.py").exists()


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_venv_is_built_on_a_python_line_of_the_range(tmp_path: Path) -> None:
    """A first build asks uv for the Python lines of the range; later builds keep the line it got.

    uv is the real one, started through a script that first appends the
    ``.python-version`` of the app to a file.  The caller's shell names a
    project environment and a Python of its own (:data:`CALLERS_UV`):
    the app's environment is built in the app, on a line of the range.
    """
    app = tmp_path / "home" / "kiss"
    app.mkdir(parents=True)
    (app / "pyproject.toml").write_text(TINY_PROJECT)
    requests = tmp_path / "requests.txt"
    uv = tmp_path / "uv"
    uv.write_text(f'#!/bin/bash\ncat "{app}/.python-version" >> "{requests}"\nexec uv "$@"\n')
    uv.chmod(0o755)
    harness = (
        "set -eo pipefail\n"
        f"{_extract_signal_helpers(INSTALL_APP)}\n"
        f'APP_DIR="{app}"\n'
        f"{extract_app_files_block()}\n"
        f'build_app_venv "{uv}"\n'
    )
    elsewhere = tmp_path / "elsewhere"
    env = {**_uv_env(), **CALLERS_UV, "UV_PROJECT_ENVIRONMENT": str(elsewhere)}
    for _ in ("first install", "update"):
        result = run_process_group(["bash", "-c", harness], TIMEOUT, env=env, cwd=str(tmp_path))
        assert result.returncode == 0, result.stdout + result.stderr
    assert not elsewhere.exists()
    assert sorted(path.name for path in app.iterdir()) == [
        ".python-version", ".venv", "pyproject.toml", "uv.lock",
    ]
    line = _python_line(app / ".venv/bin/python")
    assert (app / ".python-version").read_text() == line + "\n"
    first, update = requests.read_text().splitlines()
    assert update == line
    bounds = re.fullmatch(r">=3\.(\d+),<3\.(\d+)", first)
    assert bounds, first
    assert line in [f"3.{minor}" for minor in range(int(bounds[1]), int(bounds[2]))]


TINY_PROJECT = '[project]\nname = "x"\nversion = "1"\nrequires-python = ">=3.13"\n'
"""A project without dependencies: uv builds its environment without the network."""

CALLERS_UV = {"UV_PYTHON": "3.98"}
"""What a caller's shell may hold for projects of its own: a Python no machine
has, so a ``uv sync`` that took it would fail.  Each test adds a
``UV_PROJECT_ENVIRONMENT`` of its own."""

CALLERS_PROJECT = {
    "UV_PROJECT": "/nowhere", "UV_WORKING_DIR": "/nowhere",
    "UV_LOCKED": "1", "UV_FROZEN": "1", "UV_NO_SOURCES": "1",
}
"""What that shell may say of a project of its own besides: where it is, and
three ways to take its lock file.  uv takes ``UV_PROJECT`` over ``--directory``
and refuses ``UV_LOCKED`` or (uv 0.11) ``UV_NO_SOURCES`` beside ``--frozen``,
so a uv command of the checkout that took any of them would fail."""

IN_TREE_BACKEND = '''\
import os
import zipfile

WHEEL = "x-1-py3-none-any.whl"


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    open(os.environ["BACKEND_RAN"], "a").close()
    with zipfile.ZipFile(os.path.join(wheel_directory, WHEEL), "w") as wheel:
        wheel.writestr("x-1.dist-info/METADATA", "Metadata-Version: 2.1\\nName: x\\nVersion: 1\\n")
        wheel.writestr(
            "x-1.dist-info/WHEEL",
            "Wheel-Version: 1.0\\nGenerator: test\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n",
        )
        wheel.writestr("x-1.dist-info/RECORD", "")
    return WHEEL


build_wheel = build_editable
'''
"""The smallest build backend (PEP 517/660), kept in the project itself so
that building the project needs no download: an empty wheel, and a note in
the file ``$BACKEND_RAN`` that it was asked for one."""


def _uv_env() -> dict[str, str]:
    """The environment the tests' own uv calls run in: no ``UV_*`` variable."""
    return {"HOME": os.environ["HOME"], "PATH": os.environ["PATH"], "KISS_HEARTBEAT_INTERVAL": "60"}


def _python_line(python: Path) -> str:
    """The line (``3.15``) of the interpreter at *python*."""
    return subprocess.run(
        [str(python), "-c", 'import sys; print("%d.%d" % sys.version_info[:2])'],
        capture_output=True,
        text=True,
        check=True,
        timeout=TIMEOUT,
    ).stdout.strip()


def _older_python_line(env: dict[str, str]) -> str:
    """A CPython line older than the range that uv finds here; the test is skipped without one."""
    for line in ("3.14", "3.13"):
        found = subprocess.run(
            ["uv", "python", "find", "--no-project", line], capture_output=True, env=env,
            timeout=TIMEOUT,
        )
        if found.returncode == 0:
            return line
    pytest.skip("uv finds no CPython older than the range here")


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_an_environment_on_a_line_the_range_left_behind_is_built_anew(tmp_path: Path) -> None:
    """An app built before the range moved gets its environment rebuilt on a line of the range.

    Needs a CPython older than the range that uv finds on this machine
    (the environment the app was built on); skipped without one.
    """
    env = _uv_env()
    old = _older_python_line(env)
    app = tmp_path / "home" / "kiss"
    app.mkdir(parents=True)
    (app / "pyproject.toml").write_text(TINY_PROJECT)
    subprocess.run(
        ["uv", "venv", "-q", "--python", old, str(app / ".venv")], check=True, env=env,
        cwd=tmp_path, timeout=TIMEOUT,
    )
    (app / ".python-version").write_text(old + "\n")
    assert _python_line(app / ".venv/bin/python") == old
    harness = (
        "set -eo pipefail\n"
        f"{_extract_signal_helpers(INSTALL_APP)}\n"
        f'APP_DIR="{app}"\n'
        f"{extract_app_files_block()}\n"
        'build_app_venv "$(command -v uv)"\n'
        'if python_line_in_range "$(cat "$APP_DIR/.python-version")"; then echo moved; fi\n'
    )
    result = run_process_group(["bash", "-c", harness], TIMEOUT, env=env, cwd=str(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.endswith("moved\n"), result.stdout + result.stderr
    line = _python_line(app / ".venv/bin/python")
    assert (app / ".python-version").read_text() == line + "\n"
    assert line != old


WORKER = """\
import os
import sys
import time


def say(name, text):
    with open(name + ".tmp", "w") as file:
        file.write(text)
    os.rename(name + ".tmp", name)


say(sys.argv[1] + ".up", sys.prefix)
deadline = time.monotonic() + 600
while not os.path.exists("go") and time.monotonic() < deadline:
    time.sleep(0.05)
try:
    import late
    say(sys.argv[1], late.__file__)
except ImportError as error:
    say(sys.argv[1], repr(error))
"""
"""A program of an environment.  It says where it runs from (in the file
``<name>.up``) and, once there is a file ``go`` beside it, where it found a
module that it had not imported until then (in the file ``<name>``); without
``go`` it gives up after ten minutes, so a test that dies leaves no program behind."""


def _read_when_there(path: Path) -> str:
    """The text of *path*, which a program of the test writes within half a minute."""
    deadline = time.monotonic() + 30
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} was not written"
        time.sleep(0.05)
    return path.read_text()


def _rebuild_checkouts(
    commands: str, home: Path, problems: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run *commands* after the functions of install.sh that ``rebuild_checkout_venv`` uses.

    As the shell of a caller with the variables *env* would, from the
    directory *home* is in: Ctrl-C and ``kill`` reach the run as they
    reach an install (pytest may have been started with SIGINT ignored).
    """
    blocks = ("kiss-install-problems", "kiss-runtime-setup", "kiss-app-files")
    harness = (
        "set -eo pipefail\n"
        f"{_extract_signal_helpers(INSTALL_APP)}\n"
        f'KISS_HOME_DIR="{home}/.kiss"\n'
        f'PROBLEMS_FILE="{problems}"\n'
        f'LOG_FILE="{home}/install.log"\n'
        + "".join(extract_block(name) for name in blocks)
        + commands
    )
    return run_process_group(
        [*SIGNAL_DEFAULTS, "bash", "-c", harness], TIMEOUT, env=env, cwd=str(home.parent)
    )


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_only_a_checkouts_own_environment_off_the_range_is_built_anew(tmp_path: Path) -> None:
    """A development checkout's environment on an older line follows the app onto the range.

    uv is the real one, and the caller's shell names a project, an
    environment, a Python and how lock files are taken, which the rest of
    the install still finds as they were.  Built anew on a line of the
    range, from the lock file as it is: ``dev``, a linked git worktree
    (of ``bare``) with an environment of its own, a checkout like any
    other, where a run died right before it moved the old environment
    aside (the installer's mark is in it) and whose ``.python-version``
    names a Python that is nowhere, which is reported; ``busy``, with
    three programs at work in it (two Pythons, started by a relative
    path and after ``activate``, that import a module of it afterwards,
    from where it was; a ``tail`` of one of its files), a ``lib`` that
    nothing can be taken out of (but by root), a link to the uv of the
    install in it and a ``.python-version`` of the old line, which is
    reported; ``killed``, where a run died at ``uv sync`` (its uv ends
    the shell with SIGKILL) and left the old environment aside, whole,
    where git does not list it, its packages linked into the one that
    was begun; ``failing`` at the second try; and ``stuck`` at the
    second, after a run that could not put the old one back (its uv
    seals the checkout and fails: not for root) and said so.  Each
    keeps the old one inside the new one, whole: also what the old one
    held under that name (``.replaced``) itself.  Built before:
    ``cut``, where a run died right after the rename that made the new
    environment the checkout's (its ``mv`` ends the shell), with
    nothing left to do.  Not built, with a warning for the daemon to
    report, and exactly as they were: ``nolock`` (uv fails without a
    lock file, and once more where it has no Python of the range),
    ``failing`` at first (its project is not built without
    ``BACKEND_RAN``), ``owned`` (the uv of the install is inside it),
    ``sealed`` (it cannot be moved, then it cannot be marked: not for
    root, who can), ``blocked`` (a ``.venv.replaced`` of the developer's
    own is in the way, and stays, with the developer's file of the name
    of the installer's mark in it), ``claimed`` (a link of the
    developer's own has that name in the old environment), ``halved``
    (the old environment and a part of a copy of it aside, each with
    the installer's mark: what a ``mv`` that copies leaves when it is
    ended, where the file system does not rename a directory) and,
    without a warning, ``aborted``: Ctrl-C twice ends the install,
    right after the old one was moved aside and during ``uv sync``.
    Left as they are, without a word: no environment, a
    Python that does not answer, a line of the range (beside a
    ``.venv.replaced`` of the developer's own, and with the environment
    that an earlier run kept in it), a link to another checkout's
    environment, a checkout that is gone, and the bootstrap's clone in
    a state directory: this build's or the stock ``~/.kiss`` (either
    may be missing), or a brand's, whose clone is a link to another
    disk, also in the pass for the home of another brand.

    Not reached without a test double: links to the old environment
    that cannot be made, a ``mv`` of it that fails after one that
    worked, a ``mv`` that fails after it has copied a part of it aside
    (an overlayfs mount, which takes root, is such a file system), and
    a ``uv sync`` that ends well on another Python line than the one
    it was asked for.
    """
    env = _uv_env()
    old = _older_python_line(env)
    home = tmp_path / "home"
    clone, brand, moved = home / ".kiss" / "kiss_ai", home / ".brand", tmp_path / "disk" / "kiss_ai"
    names = (
        "bare", "silent", "current", "linked", "dev", "nolock", "busy", "owned", "failing",
        "killed", "sealed", "blocked", "claimed", "halved", "cut", "aborted", "stuck",
    )
    (
        bare, silent, current, linked, dev, nolock, busy, owned, failing,
        killed, sealed, blocked, claimed, halved, cut, aborted, stuck,
    ) = (tmp_path / name for name in names)
    checkouts = (
        bare, silent, current, clone, linked, dev, nolock, busy, owned, failing,
        killed, sealed, blocked, claimed, halved, cut,
    )
    bare.mkdir()
    identity = ["-c", "user.name=x", "-c", "user.email=x@x", "-c", "commit.gpgsign=false"]
    worktree = ["worktree", "add", "-q", "--detach", str(dev)]
    for args in (["init", "-q"], ["commit", "-qm", "x", "--allow-empty"], worktree):
        subprocess.run(["git", "-C", str(bare), *identity, *args], check=True, timeout=TIMEOUT)
    for checkout in (*checkouts, moved, aborted, stuck):
        checkout.mkdir(parents=True, exist_ok=True)
        (checkout / "pyproject.toml").write_text(TINY_PROJECT)
    subprocess.run(["git", "-C", str(killed), "init", "-q"], check=True, timeout=TIMEOUT)
    in_tree = '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n'
    (failing / "pyproject.toml").write_text(TINY_PROJECT + in_tree)
    (failing / "backend.py").write_text(IN_TREE_BACKEND)
    on_old_line = (
        clone, moved, dev, nolock, busy, owned, failing, killed, sealed, blocked, claimed, halved,
        cut, aborted, stuck,
    )
    lib = f".venv/lib/python{old}"
    packages = f"{lib}/site-packages"
    for checkout in on_old_line:
        venv = ["uv", "venv", "-q", "--python", old, str(checkout / ".venv")]
        subprocess.run(venv, check=True, env=env, timeout=TIMEOUT)
        (checkout / ".venv" / "kept").touch()
        (checkout / packages / "late.py").touch()
        # What an earlier move to another line kept in it, or the developer put there.
        (checkout / ".venv" / ".replaced").mkdir()
        (checkout / ".venv" / ".replaced" / "earlier").touch()
        if checkout not in (nolock, owned):
            lock_it = ["uv", "lock", "--offline"]
            subprocess.run(
                lock_it, check=True, capture_output=True, env=env, cwd=checkout, timeout=TIMEOUT)
    lock = (dev / "uv.lock").read_text()
    (silent / ".venv" / "bin").mkdir(parents=True)
    (silent / ".venv" / "bin" / "python").symlink_to(tmp_path / "gone")
    (linked / ".venv").symlink_to(clone / ".venv")
    for checkout in (current, blocked):
        (checkout / ".venv.replaced").mkdir()
        (checkout / ".venv.replaced" / "mine").touch()
    # The developer's own under the name of the installer's mark: a file, and a link to one.
    (blocked / ".venv.replaced" / ".moved-by-install").write_text("mine")
    (claimed / ".venv" / "mine").write_text("mine")
    (claimed / ".venv" / ".moved-by-install").symlink_to("mine")
    (dev / ".python-version").write_text("3.98\n")
    (busy / ".python-version").write_text(old + "\n")
    (busy / "worker.py").write_text(WORKER)
    for checkout in (busy, owned):
        (checkout / ".venv" / "bin" / "uv").symlink_to(str(shutil.which("uv")))
    endings = {
        "killed": "kill -KILL $PPID; exit 1",
        "aborted": "kill -INT $PPID; sleep 0.3; kill -INT $PPID; exec sleep 5",
        "stuck": f'chmod 555 "{stuck}"; exit 1',
    }
    for name, ending in endings.items():
        uv = tmp_path / f"uv-{name}"
        uv.write_text(f'#!/bin/bash\n[ "$1" != sync ] || {{ {ending}; }}\nexec uv "$@"\n')
        uv.chmod(0o755)
    hook = brand / "post-install.d" / "hook"
    hook.parent.mkdir(parents=True)
    hook.write_text("#!/bin/sh\n")
    hook.chmod(0o755)
    (brand / "kiss_ai").symlink_to(moved)
    problems = tmp_path / "problems"
    elsewhere = tmp_path / "elsewhere"
    callers = {**env, **CALLERS_UV, **CALLERS_PROJECT, "UV_PROJECT_ENVIRONMENT": str(elsewhere)}
    # A run that is killed at ``uv sync`` leaves the old environment aside, the new one begun
    # (its heartbeat, which nothing ends then, is short: the run's output closes with it).
    died = _rebuild_checkouts(
        f'PROJECT_DIR="{killed}"\nrebuild_checkout_venv "{tmp_path}/uv-killed"\n',
        home, problems, {**callers, "KISS_HEARTBEAT_INTERVAL": "1"},
    )
    assert died.returncode == -9, died.stdout + died.stderr
    aside = Path(str(killed / packages).replace("/.venv/", "/.venv.replaced/"))
    assert (killed / ".venv.replaced" / "kept").exists() and (killed / lib).is_symlink()
    assert (killed / ".venv.replaced" / ".moved-by-install").exists()
    assert (killed / packages / "late.py").samefile(aside / "late.py")
    listed = ["-c", "core.excludesFile=", "status", "--porcelain", "--untracked-files=all"]
    status = subprocess.run(
        ["git", "-C", str(killed), *listed], check=True, capture_output=True, text=True,
        timeout=TIMEOUT,
    ).stdout
    assert "pyproject.toml" in status and ".venv" not in status, status
    # One that is killed right before it moves the old one aside leaves its mark in it, which
    # the next run takes for the installer's; one that is killed right after the new one
    # became the checkout's leaves nothing to do.
    kills = {
        dev: 'case "$2" in */.venv.replaced) kill -KILL $$ ;; esac; command mv "$@"',
        cut: 'command mv "$@"; case "$2" in */.venv/.replaced) kill -KILL $$ ;; esac',
    }
    for checkout, moves in kills.items():
        died = _rebuild_checkouts(
            f'mv() {{ {moves}; }}\nPROJECT_DIR="{checkout}"\nrebuild_checkout_venv uv\n',
            home, problems, callers,
        )
        assert died.returncode == -9, died.stdout + died.stderr
        assert (checkout / packages / "late.py").exists(), checkout
        assert not (checkout / ".venv.replaced").exists(), checkout
    assert (dev / ".venv" / ".moved-by-install").is_file()
    # One that is aborted puts it back before it ends: as soon as it is aside (the second
    # Ctrl-C comes as that ``mv`` returns), and during ``uv sync``.
    at_once = 'command mv "$@"; case "$2" in */.venv.replaced) kill -INT $$; kill -INT $$ ;; esac'
    for moves in (f"mv() {{ {at_once}; }}\n", ""):
        ended = _rebuild_checkouts(
            f'{moves}PROJECT_DIR="{aborted}"\nrebuild_checkout_venv "{tmp_path}/uv-aborted"\n',
            home, tmp_path / "aborted-problems", callers,
        )
        assert ended.returncode == 130, ended.stdout + ended.stderr
        assert not (aborted / ".venv.replaced").exists(), ended.stdout + ended.stderr
    sealed_holds = os.geteuid() != 0
    workers: list[subprocess.Popen[bytes]] = []
    try:
        for command in (
            "exec .venv/bin/python worker.py relative",
            ". .venv/bin/activate && exec python worker.py activated",
            'exec tail -f "$PWD/.venv/pyvenv.cfg"',
        ):
            workers.append(
                subprocess.Popen(["bash", "-c", command], cwd=busy, stdout=subprocess.DEVNULL)
            )
        for name in ("relative", "activated"):
            assert Path(_read_when_there(busy / f"{name}.up")).samefile(busy / ".venv")
        (busy / ".venv" / "lib").chmod(0o555)
        sealed.chmod(0o555)
        result = _rebuild_checkouts(
            f'"${{CHECKOUT_UV[@]}}" uv venv -q --python "$APP_PYTHON_RANGE" "{current}/.venv"\n'
            f'mkdir "{current}/.venv/.replaced"\n'
            f'touch "{current}/.venv/kept" "{current}/.venv/.replaced/earlier"\n'
            f'mkdir "{halved}/.venv.replaced"\n'
            f'for half in "{halved}/.venv" "{halved}/.venv.replaced"; do\n'
            '    echo "$CHECKOUT_VENV_MARK" > "$half/.moved-by-install"\n'
            "done\n"
            f"for PROJECT_DIR in {' '.join(map(shlex.quote, map(str, checkouts)))} /nowhere; do\n"
            '    uv="$(command -v uv)"\n'
            f'    [ "$PROJECT_DIR" != "{owned}" ] || uv="$PROJECT_DIR/.venv/bin/uv"\n'
            '    rebuild_checkout_venv "$uv"\n'
            "done\n"
            f'PROJECT_DIR="{failing}"\n'
            f'BACKEND_RAN="{tmp_path}/backend-ran" rebuild_checkout_venv uv\n'
            f'PROJECT_DIR="{nolock}"\n'
            '(APP_PYTHON_RANGE=">=3.98,<3.99"; rebuild_checkout_venv uv)\n'
            f'chmod 755 "{sealed}"; chmod 555 "{sealed}/.venv"\n'
            f'PROJECT_DIR="{sealed}"\nrebuild_checkout_venv uv\n'
            f'PROJECT_DIR="{stuck}"\nrebuild_checkout_venv "{tmp_path}/uv-stuck"\n'
            f'chmod 755 "{stuck}"\nrebuild_checkout_venv uv\n'
            f'PROJECT_DIR="{clone}"\n'
            f'(HOME="{home}"; KISS_HOME_DIR=/nowhere; rebuild_checkout_venv uv)\n'
            "(HOME=/nowhere; rebuild_checkout_venv uv)\n"
            f'PROJECT_DIR="{brand}/kiss_ai"\n'
            f'(KISS_HOME_DIR="{brand}"; rebuild_checkout_venv uv)\n'
            f'(HOME="{home}"; rebuild_checkout_venv uv)\n'
            f'(_KISS_BRAND_PASS=1; KISS_HOME_DIR="{home}/.other"; rebuild_checkout_venv uv)\n'
            'echo "the install goes on with $UV_PYTHON $UV_PROJECT $UV_LOCKED"\n',
            home, problems, callers,
        )
        (busy / "go").touch()
        found = [_read_when_there(busy / name) for name in ("relative", "activated")]
    finally:
        for worker in workers:
            worker.kill()
            worker.wait(timeout=30)
        for path in (sealed, sealed / ".venv", stuck, *busy.glob(".venv*/**/lib")):
            path.chmod(0o755)
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert result.stdout.endswith("the install goes on with 3.98 /nowhere 1\n"), out
    late = (busy / packages / "late.py").resolve()
    assert [Path(module).resolve() for module in found] == [late, late], found
    new = _python_line(current / ".venv/bin/python")
    built = [dev, busy, failing, killed, cut, stuck] + ([] if sealed_holds else [sealed])
    as_it_was = [nolock, owned, blocked, claimed, halved, aborted, clone, moved]
    as_it_was += [sealed] if sealed_holds else []
    said = re.findall(r"^   Rebuilding the environment of the checkout (.+) on Python ", out, re.M)
    tried = [dev, nolock, busy, owned, failing, killed, sealed, blocked, claimed, failing, nolock]
    tried += ([sealed] if sealed_holds else []) + [stuck, stuck]
    assert said == [str(checkout) for checkout in tried], out
    for checkout in built:
        assert _python_line(checkout / ".venv/bin/python") == new != old, checkout
        # The old one is whole inside it, with what it held as ``.replaced`` itself, and said
        # to be: its programs find their packages.  The run that was killed did not say so,
        # and its mark is still in the old one.
        replaced = checkout / ".venv" / ".replaced"
        assert (replaced / "kept").exists() and not (checkout / ".venv" / "kept").exists()
        assert (replaced / ".replaced" / "earlier").exists() and (checkout / lib).is_symlink()
        assert (f" is in {replaced}, " in out) == (checkout != cut), out
        assert (replaced / ".moved-by-install").exists() == (checkout == cut), checkout
    for checkout in as_it_was:
        assert _python_line(checkout / ".venv/bin/python") == old, checkout
        assert sorted(path.name for path in (checkout / ".venv" / ".replaced").iterdir()) == [
            "earlier"
        ], checkout
        assert (checkout / ".venv" / "kept").exists() and not (checkout / lib).is_symlink()
        marked = checkout in (claimed, halved)
        assert os.path.lexists(checkout / ".venv" / ".moved-by-install") == marked, checkout
    for checkout in (*built, *as_it_was):
        assert (checkout / packages / "late.py").exists(), checkout
        assert (checkout / ".venv.replaced").exists() == (checkout in (blocked, halved)), checkout
    assert (dev / "uv.lock").read_text() == lock
    kept = [".git", ".python-version", ".venv", "pyproject.toml", "uv.lock"]
    assert sorted(path.name for path in dev.iterdir()) == kept and (dev / ".git").is_file()
    assert (owned / ".venv/bin/uv").is_symlink() and (tmp_path / "backend-ran").exists()
    not_built = "WARNING: the Python environment of {} was not built anew on Python "
    pinned = "WARNING: the .python-version file of {} "
    as_was = ", and is as it was: "
    failed = f"{as_was}uv failed to build it (its messages are in {home}/install.log); "
    unmoved = [(not_built, sealed, f"{as_was}it could not be moved aside")] if sealed_holds else []
    not_back = ("WARNING: the Python environment of {} is in ", stuck, " could not be put back ")
    in_two = ("WARNING: the Python environment of {} is in ", halved, ", one of them whole ")
    reported = [
        (pinned, dev, " (uv finds no Python by it): "),
        (not_built, nolock, failed),
        (pinned, busy, f" (uv takes Python {old} by it): "),
        (not_built, owned, f"{as_was}the uv of this install is inside it; "),
        (not_built, failing, failed),
        *unmoved,
        (not_built, blocked, f"{as_was}{blocked}/.venv.replaced is in the way; "),
        (not_built, claimed, f"{as_was}{claimed}/.venv/.moved-by-install is in the way; "),
        in_two,
        (not_built, nolock, failed),
        *unmoved,
        not_back if sealed_holds else (not_built, stuck, failed),
    ]
    warnings = problems.read_text().splitlines()
    assert len(warnings) == len(reported), out
    for warning, (start, checkout, why) in zip(warnings, reported):
        assert warning.startswith(start.format(checkout)) and why in warning, out
        assert warning in result.stdout, out
    assert (tmp_path / "aborted-problems").read_text().startswith("ERROR: the install stopped")
    assert (current / ".venv" / "kept").exists()
    assert (current / ".venv" / ".replaced" / "earlier").exists()
    mark = ".moved-by-install"
    for checkout, own in ((current, ["mine"]), (blocked, [mark, "mine"]), (halved, [mark])):
        assert sorted(path.name for path in (checkout / ".venv.replaced").iterdir()) == own
    for mine in (blocked / ".venv.replaced", claimed / ".venv"):
        assert (mine / ".moved-by-install").read_text() == "mine", mine
    assert (claimed / ".venv" / ".moved-by-install").is_symlink()
    assert (linked / ".venv").is_symlink() and (silent / ".venv/bin/python").is_symlink()
    assert not (bare / ".venv").exists() and not elsewhere.exists()


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_the_staging_build_builds_the_project_on_a_line_of_the_range_and_goes(
    tmp_path: Path,
) -> None:
    """The checkout's project is built once in a directory of the run's own, which then goes.

    uv is the real one, through a script that notes where the staged
    environment is and the line of its interpreter while it exists.  The
    project is built too (its backend notes that it ran), so what builds
    it is fetched with the rest.  The project environment and the Python
    of the caller's shell are not taken.  What a killed run left behind
    goes: the directory the installer's own file names, by its name (the
    state directory may be spelled another way by now).  No other
    directory does, whatever its name and whatever it holds, and a path
    in that file is not followed.  A build that fails (no CPython of the
    range; then, on the range again, a checkout without a lock file)
    leaves no directory either, and none is started where the file
    cannot be written: a directory of that name keeps what it holds.
    """
    env = _uv_env()
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "pyproject.toml").write_text(
        TINY_PROJECT
        + '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n'
    )
    (checkout / "backend.py").write_text(IN_TREE_BACKEND)
    subprocess.run(
        ["uv", "lock", "--offline"], check=True, capture_output=True, env=env, cwd=checkout,
        timeout=TIMEOUT,
    )
    home = tmp_path / "home"
    killed, stray, saved = (
        home / f".python-staging.{name}" for name in ("aBc123", "xYz789", "saved-by-user")
    )
    for directory in (killed, stray, saved):
        (directory / "venv").mkdir(parents=True)
        (directory / "venv" / "pyvenv.cfg").touch()
    (saved / "notes.txt").write_text("keep")
    (home / ".python-staging").write_text(f"{killed.name}\n")
    built = tmp_path / "built.txt"
    backend_ran = tmp_path / "backend-ran"
    uv = tmp_path / "uv"
    uv.write_text(
        "#!/bin/bash\n"
        'uv "$@" || exit\n'
        f'echo "$UV_PROJECT_ENVIRONMENT" > "{built}"\n'
        '"$UV_PROJECT_ENVIRONMENT/bin/python" -c'
        f" 'import sys; print(\"%d.%d\" % sys.version_info[:2])' >> \"{built}\"\n"
    )
    uv.chmod(0o755)
    harness = (
        "set -eo pipefail\n"
        f"{_extract_signal_helpers(INSTALL_APP)}\n"
        f'PROJECT_DIR="{checkout}"\n'
        f'KISS_HOME_DIR="{home}"\n'
        f"{extract_app_files_block()}\n"
        f'stage_python_environment "{uv}"\n'
        f'if python_line_in_range "$(tail -n 1 "{built}")"; then echo staged; fi\n'
        'range="$APP_PYTHON_RANGE"\n'
        'APP_PYTHON_RANGE=">=3.98,<3.99"\n'
        f'echo "../home/{stray.name}" > home/.python-staging\n'
        f'stage_python_environment "{uv}" || echo "rc=$?"\n'
        'APP_PYTHON_RANGE="$range"\n'
        'mkdir home/.python-staging\n'
        'echo keep > home/.python-staging/notes.txt\n'
        f'stage_python_environment "{uv}" 2>/dev/null || echo "rc=$? beside a directory"\n'
        'cat home/.python-staging/notes.txt\n'
        'rm -r home/.python-staging\n'
        f'rm "{checkout}/uv.lock"\n'
        'echo "without a lock file:"\n'
        f'stage_python_environment "{uv}" 2>&1 || echo "rc=$?"\n'
    )
    elsewhere = tmp_path / "elsewhere"
    result = run_process_group(
        ["bash", "-c", harness],
        TIMEOUT,
        env={
            **env, **CALLERS_UV, "UV_PROJECT_ENVIRONMENT": str(elsewhere),
            "BACKEND_RAN": str(backend_ran),
        },
        cwd=str(tmp_path),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    before, _, without_lock = result.stdout.partition("without a lock file:\n")
    assert before.splitlines()[-4:] == ["staged", "rc=1", "rc=1 beside a directory", "keep"], (
        result.stdout + result.stderr
    )
    # The range has a CPython again: what fails the last build is the missing lock file.
    assert "uv.lock" in without_lock and without_lock.endswith("rc=1\n"), (
        result.stdout + result.stderr
    )
    staged = Path(built.read_text().splitlines()[0])
    assert staged.name == "venv" and staged.parent.parent == home
    assert re.fullmatch(r"\.python-staging\.\w{6}", staged.parent.name), staged
    assert backend_ran.exists()
    assert sorted(path.name for path in home.iterdir()) == [saved.name, stray.name]
    assert (saved / "notes.txt").read_text() == "keep"
    assert not elsewhere.exists()
    # uv wrote nothing into the checkout (the cache is Python's, of the backend it imported).
    assert sorted(path.name for path in checkout.iterdir() if path.name != "__pycache__") == [
        "backend.py", "pyproject.toml",
    ]
