# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``install.sh`` makes a developer's install with ``--dev`` and a customer's without it.

A developer's install is what every install was before the flag: the
checkout stays, the SEAs are installed as Python scripts, the launchers
of the checkout's scripts are installed, and the state directory gets
the file ``.dev-install``.  A customer's install keeps only the
binaries: every module is byte-compiled, each SEA with a
``.declarations.json`` beside it, and the run ends by deleting the source
code -- the tree it was run from and the copies an installer made.  A
machine that has a developer's install is not given a customer's
unasked: the run stops before it installs or deletes anything, and
``--customer`` asks for it by name.

The real ``install.sh`` runs from a git checkout of a tiny KISS Sorcar
that is pushed to a remote, with a fake HOME, the real ``git`` and the
stubs of ``test_install_update_lock`` and
``test_install_brand_homes_vscode_notice`` (``uv``, ``curl``, ``uname``,
``cloudflared``, the editor CLI) on a whitelisted PATH.  The tests of
the functions that delete the source code extract the
``kiss-source-removal`` block and run it against real git checkouts.
The deleting that a deferred restart of kiss-web finishes is in
``test_install_restart_only``.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

import kiss
from kiss.tests.conftest import find_free_port, is_root
from kiss.tests.scripts.test_install_app_script import extract_block
from kiss.tests.scripts.test_install_brand_homes_vscode_notice import HOOK, STUB_CODE, STUB_UV
from kiss.tests.scripts.test_install_update_lock import (
    ACTIVE_TASKS_SCRIPT,
    SCRIPT,
    STUB_CLOUDFLARED,
    STUB_CURL,
    STUB_UNAME,
    WHITELISTED_TOOLS,
    _alive,
)
from kiss.tests.test_install_open_webapp import install_sh_function

pytest.importorskip("fcntl", reason="POSIX-only: bash install.sh and flock")

GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}
"""Makes the real git independent of the configuration of whoever runs the tests."""

TREE = {
    "pyproject.toml": '[project]\nname = "kiss-test"\nversion = "0"\n',
    "rsorcar": "#!/bin/bash\n",
    "sorcar-docker": "#!/bin/bash\n",
    ".gitignore": ".venv/\nenv.sh\n",
    "src/kiss/__init__.py": "",
    "src/kiss/core/_version.py": '__version__ = "0"\n',
    "src/kiss/core/models/MODEL_INFO.json": "{}\n",
    "src/kiss/agents/seas/__init__.py": "",
    "src/kiss/agents/seas/demo/demo_sea.py": 'ADD_TO_PROMPT = "demo"\n',
    "src/kiss/webapp/media/index.html": "<html></html>\n",
    "singularity/__init__.py": "",
    "singularity/sdlc/__init__.py": "",
    "singularity/sdlc/gitcheck.py": "",
}
"""The tracked files of the tiny KISS Sorcar, beside ``install.sh`` and its task probe."""

SEA = "src/kiss/agents/seas/demo/demo_sea"
VERSION = "src/kiss/core/_version.py"
GITCHECK = "singularity/sdlc/gitcheck.py"
REFUSED = (
    "ERROR: {home} has a developer's install, and an install without --dev is a customer's: it "
    "would replace that one and delete the source code in {tree}. Nothing was installed or "
    "deleted. Run './install.sh --dev' to update the developer's install, or './install.sh "
    "--customer' to replace it with a customer's."
)


def git(*args: str, cwd: Path) -> str:
    """Run the real git with *args* in *cwd*; return what it printed."""
    done = subprocess.run(
        ["git", *args], cwd=cwd, env={**os.environ, **GIT_ENV}, capture_output=True, text=True,
        check=True,
    )
    return done.stdout


def files_of(tree: Path) -> list[str]:
    """Return the files under *tree*, relative to it, sorted."""
    return sorted(str(path.relative_to(tree)) for path in tree.rglob("*") if path.is_file())


def python_sources(app: Path) -> list[str]:
    """Return the ``.py`` files of the app *app*, relative to it, its environment left out."""
    return sorted(
        str(path.relative_to(app))
        for package in ("singularity", "src") for path in (app / package).rglob("*.py")
    )


class Sandbox:
    """A fake HOME, the installer's tools on a whitelisted PATH, and a remote to clone from."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.home = root / "home"
        self.marks = root / "marks"
        self.origin = root / "origin.git"
        tools = root / "tools"
        stubs = root / "stubs"
        for directory in (self.home, self.marks, tools, stubs):
            directory.mkdir()
        for name in (
            *WHITELISTED_TOOLS, "git", "xargs", "rmdir", "nohup", "chmod", "id", "cp", "mv", "env",
            "basename",
        ):
            real = shutil.which(name)
            assert real is not None, f"{name} is required by this test"
            os.symlink(real, tools / name)
        for name, body in (
            ("curl", STUB_CURL), ("uv", STUB_UV), ("uname", STUB_UNAME),
            ("cloudflared", STUB_CLOUDFLARED), ("code", STUB_CODE),
        ):
            (stubs / name).write_text(body)
            (stubs / name).chmod(0o755)
        (root / "release2").touch()
        self.env = {
            **GIT_ENV,
            "PATH": f"{stubs}:{tools}",
            "HOME": str(self.home),
            "PYTHONPATH": str(Path(kiss.__file__).parents[1]),
            "KISS_TEST_MARK_DIR": str(self.marks),
            "KISS_TEST_RELEASE2": str(root / "release2"),
            "KISS_TEST_PYTHON": sys.executable,
            "KISS_WEB_PORT": str(find_free_port()),
            # The stand-in daemon opens no port and writes no URL file: nothing waits for it.
            "KISS_WEB_START_TIMEOUT": "0",
            "KISS_WEBAPP_WAIT_SECS": "0",
            "LANG": "C",
        }
        seed = root / "seed"
        for rel, text in TREE.items():
            (seed / rel).parent.mkdir(parents=True, exist_ok=True)
            (seed / rel).write_text(text)
        (seed / "scripts").mkdir()
        shutil.copy(SCRIPT, seed / "install.sh")
        shutil.copy(ACTIVE_TASKS_SCRIPT, seed / "scripts" / ACTIVE_TASKS_SCRIPT.name)
        git("init", "-q", "--bare", "-b", "main", str(self.origin), cwd=root)
        git("init", "-q", "-b", "main", cwd=seed)
        git("add", "-A", cwd=seed)
        git("commit", "-q", "-m", "seed", cwd=seed)
        git("remote", "add", "origin", str(self.origin), cwd=seed)
        git("push", "-q", "origin", "main", cwd=seed)
        git("tag", "v1", cwd=seed)
        git("push", "-q", "origin", "v1", cwd=seed)

    def checkout(self, where: Path, *clone_args: str) -> Path:
        """Clone the remote to *where*, pushed and clean, with a file of the user's (``env.sh``)."""
        where.parent.mkdir(parents=True, exist_ok=True)
        git("clone", "-q", *clone_args, self.origin.as_uri(), str(where), cwd=self.root)
        (where / "env.sh").write_text("export MINE=1\n")
        return where

    def brand_home(self, name: str) -> Path:
        """Make ``~/.<name>`` a brand home (an executable post-install hook); return it."""
        home = self.home / f".{name}"
        (home / "post-install.d").mkdir(parents=True)
        (home / "post-install.d" / "hook").write_text(HOOK)
        (home / "post-install.d" / "hook").chmod(0o755)
        return home

    def install(
        self, tree: Path, *args: str, env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run ``install.sh --non-interactive`` of *tree* with *args*, from *tree*.

        ``stdout`` of the result holds both streams.
        """
        return subprocess.run(
            ["bash", str(tree / "install.sh"), "--non-interactive", *args],
            cwd=tree,
            env={**self.env, **(env or {})},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
        )

    def daemon_directory(self) -> str:
        """Return the directory the last daemon was started in, once it has said so."""
        mark = self.marks / "daemon-pwd"
        deadline = time.monotonic() + 10.0
        while not mark.exists():
            assert time.monotonic() < deadline, "the daemon was not started"
            time.sleep(0.05)
        return mark.read_text().splitlines()[-1]

    def stop_daemons(self) -> None:
        """Kill the stand-in daemons the installs left running."""
        daemon = self.marks / "daemon"
        if daemon.exists():
            for pid in daemon.read_text().split():
                if _alive(int(pid)):
                    os.kill(int(pid), signal.SIGKILL)


@pytest.fixture
def sandbox(tmp_path: Path) -> Iterator[Sandbox]:
    """A sandbox whose daemons are killed when the test ends."""
    box = Sandbox(tmp_path)
    yield box
    box.stop_daemons()


def run_removal(
    box: Sandbox, project: Path, commands: str, mode: str = "",
) -> subprocess.CompletedProcess[str]:
    """Run *commands* after the mode and source-removal blocks of install.sh.

    The variables are those of a run of kind *mode* (``--dev``,
    ``--customer`` or empty) made from the tree *project* in the sandbox *box*.
    """
    blocks = ("kiss-install-problems", "kiss-install-mode", "kiss-source-removal")
    harness = (
        "set -eo pipefail\n"
        'KISS_HOME_DIR="$HOME/.kiss"; APP_DIR="$KISS_HOME_DIR/kiss"; LOG_DIR="$HOME/.kiss"\n'
        'BIN_DIR="$HOME/.local/bin"; PROBLEMS_FILE="$KISS_HOME_DIR/.install-problems"\n'
        f'PROJECT_DIR="{project}"; _KISS_MODE="{mode}"; _KISS_RESTART_ONLY=0\n'
        'report_step() { echo ">>> $1"; }\n'
        'installed_homes() { echo "$KISS_HOME_DIR"; }\n'
        + install_sh_function("app_dir_of")
        + "".join(extract_block(name) for name in blocks)
        + commands + "\n"
    )
    (box.home / ".kiss").mkdir(exist_ok=True)
    return subprocess.run(
        ["bash", "-c", harness], capture_output=True, text=True, cwd=box.home,
        env={**os.environ, **GIT_ENV, "HOME": str(box.home)},
    )


NOT_DELETED = (
    "WARNING: the source code in {tree} was not deleted, which could lose work of yours: {why}. "
    "Delete the directory yourself once nothing in it is needed, or run './install.sh --dev' to "
    "keep the source code."
)


def test_a_pushed_checkout_loses_what_git_tracks_and_keeps_the_users_files(
    sandbox: Sandbox,
) -> None:
    """A checkout that holds nothing of the user's goes with its directory."""
    tree = sandbox.checkout(sandbox.root / "work" / "kiss")
    (tree / "notes").mkdir()
    (tree / "notes" / "todo.md").write_text("mine\n")
    for generated in (".venv/bin/python", "src/kiss/__pycache__/a.pyc"):
        (tree / generated).parent.mkdir(parents=True)
        (tree / generated).write_bytes(b"")
    done = run_removal(sandbox, tree, "remove_source_code")
    assert done.returncode == 0, done.stdout + done.stderr
    assert files_of(tree) == ["env.sh", "notes/todo.md"]
    assert done.stdout.splitlines() == [
        ">>> Deleting the source code...",
        f"   Deleted the source code in {tree}; what else was in that directory is still there.",
    ]

    # A clone of a release tag has no branch, and nothing that is on no remote.
    for tree in (
        sandbox.checkout(sandbox.root / "bare"),
        sandbox.checkout(sandbox.root / "tagged", "--depth", "1", "--branch", "v1"),
    ):
        (tree / "env.sh").unlink()
        done = run_removal(sandbox, tree, "remove_source_code")
        assert done.stdout.splitlines()[1:] == [f"   Deleted {tree}"], done.stdout + done.stderr
        assert not tree.exists()


@pytest.mark.parametrize(
    ("kind", "why"),
    [
        ("changed", "it has changes that are not committed"),
        ("stashed", "it has stashed changes"),
        ("unpushed", "it has commits that are on no remote"),
        ("worktrees", "it has worktrees of other branches"),
        ("linked", "it is a worktree of another checkout"),
        ("broken", "git could not be asked what it holds"),
        # Each question git is asked counts when it has no answer: here ``git status`` and
        # ``git log`` fail on a checkout that has changes, or commits, of the user's.
        ("unanswered", "git could not be asked what it holds"),
        ("ghost", "git could not be asked what it holds"),
        # An edit that ``git status`` does not show.
        ("assumed", "it has files whose changes git was told not to look for"),
        ("skipped", "it has files whose changes git was told not to look for"),
        # No history of its own, in a checkout that begins further up and tracks its files.
        ("inside", "it holds files of a git checkout that begins further up"),
    ],
)
def test_a_checkout_that_holds_work_of_the_users_is_kept(
    sandbox: Sandbox, kind: str, why: str,
) -> None:
    """Nothing is deleted from it; a warning, also on record for the daemon, says why."""
    tree = sandbox.checkout(sandbox.root / "work" / "kiss")
    if kind in ("changed", "stashed", "unpushed"):
        (tree / "pyproject.toml").write_text("changed\n")
    if kind == "stashed":
        git("stash", "-q", cwd=tree)
    elif kind == "unpushed":
        git("commit", "-q", "-a", "-m", "mine", cwd=tree)
    elif kind == "worktrees":
        git("worktree", "add", "-q", "-b", "other", str(sandbox.root / "other"), cwd=tree)
    elif kind == "linked":
        git("worktree", "add", "-q", "-b", "linked", str(sandbox.root / "linked"), cwd=tree)
        tree = sandbox.root / "linked"
    elif kind == "broken":
        shutil.rmtree(tree / ".git")
        (tree / ".git").mkdir()
    elif kind == "unanswered":
        (tree / "pyproject.toml").write_text("changed\n")
        git("config", "status.showUntrackedFiles", "invalid", cwd=tree)
    elif kind == "ghost":
        (tree / "pyproject.toml").write_text("changed\n")
        git("commit", "-q", "-a", "-m", "mine", cwd=tree)
        (tree / ".git" / "refs" / "heads" / "ghost").write_text("1" * 40 + "\n")
    elif kind in ("assumed", "skipped"):
        flag = "--assume-unchanged" if kind == "assumed" else "--skip-worktree"
        git("update-index", flag, "pyproject.toml", cwd=tree)
        (tree / "pyproject.toml").write_text("changed\n")
    elif kind == "inside":
        tree = tree / "src"
    before = files_of(tree)
    done = run_removal(sandbox, tree, "remove_source_code")
    assert done.returncode == 0, done.stdout + done.stderr
    warning = NOT_DELETED.format(tree=tree, why=why)
    assert f"   {warning}\n" in done.stdout
    assert warning in (sandbox.home / ".kiss" / ".install-problems").read_text()
    assert files_of(tree) == before


def test_a_tree_without_git_history_and_the_installers_copies_go_whole(sandbox: Sandbox) -> None:
    """But for the uninstaller that the Windows setup program keeps beside its payload."""
    # The tree is in a checkout that begins further up, which tracks none of its files.
    payload = sandbox.checkout(sandbox.root / "outer") / "payload"
    (payload / "src" / "kiss").mkdir(parents=True)
    (payload / "src" / "kiss" / "__init__.py").write_text("")
    (payload / "README.txt").write_text("a tree without git history has no list of its files\n")
    link = sandbox.root / "link"
    link.symlink_to(payload)
    clone = sandbox.checkout(sandbox.home / ".kiss" / "kiss_ai")
    package = sandbox.home / ".kiss" / "kiss_pkg"
    for name in ("uninstall.exe", "install.sh", "scripts/uninstall.exe"):
        (package / name).parent.mkdir(parents=True, exist_ok=True)
        (package / name).write_text("")
    done = run_removal(sandbox, link, "remove_source_code")
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines()[1:] == [
        f"   Deleted {payload}",
        f"   Deleted {clone}",
        f"   Deleted the source code in {package}; what else was in that directory is still there.",
    ]
    assert not payload.exists()
    assert not clone.exists()
    assert files_of(package) == ["uninstall.exe"]


def test_a_link_named_as_a_copy_of_an_installer_is_the_users(sandbox: Sandbox) -> None:
    """What it names is not deleted as the installer's own: not a directory, not a checkout."""
    stock = sandbox.home / ".kiss"
    documents = sandbox.home / "Documents"
    for directory in (stock, documents):
        directory.mkdir()
    (documents / "unrelated.txt").write_text("mine\n")
    (stock / "kiss_pkg").symlink_to(documents)
    tree = sandbox.checkout(sandbox.root / "work" / "kiss")
    (stock / "kiss_ai").symlink_to(tree)
    done = run_removal(sandbox, tree, "remove_source_code")
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines()[1:] == [
        f"   Deleted the source code in {tree}; what else was in that directory is still there.",
        f"   WARNING: {stock}/kiss_pkg is a link to another directory, not a copy an installer "
        "made: nothing was deleted there. Delete the source code in it yourself, if it holds any.",
    ]
    assert files_of(documents) == ["unrelated.txt"]
    assert files_of(tree) == ["env.sh"]


def test_a_tree_that_holds_a_directory_the_install_needs_is_kept(sandbox: Sandbox) -> None:
    """The home directory, unpacked into by mistake, is not emptied."""
    (sandbox.home / "src" / "kiss").mkdir(parents=True)
    (sandbox.home / "src" / "kiss" / "__init__.py").write_text("")
    done = run_removal(sandbox, sandbox.home, "remove_source_code")
    assert done.returncode == 0, done.stdout + done.stderr
    assert (
        f"   WARNING: the source code in {sandbox.home} was not deleted: that directory is or "
        f"holds {sandbox.home}, which this install needs. Delete the source code yourself.\n"
    ) in done.stdout
    assert files_of(sandbox.home) == [".kiss/.install-problems", "src/kiss/__init__.py"]


@pytest.mark.skipif(is_root(), reason="root deletes a file from a directory nobody may write")
def test_source_code_that_cannot_be_deleted_is_reported(sandbox: Sandbox) -> None:
    tree = sandbox.checkout(sandbox.root / "work" / "kiss")
    locked = tree / "src" / "kiss" / "core"
    locked.chmod(0o555)
    try:
        done = run_removal(sandbox, tree, "remove_source_code")
    finally:
        locked.chmod(0o755)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (
        f"   WARNING: the source code in {tree} could not be deleted in full (the reason is "
        "above). Delete it yourself.\n"
    ) in done.stdout
    assert (locked / "_version.py").exists()


QUESTIONS = ("dev_install", "removes_source", 'has_dev_install "$KISS_HOME_DIR"')


def answers(box: Sandbox, project: Path, mode: str = "", before: str = "") -> list[str]:
    """Return ``yes`` or ``no`` for each of :data:`QUESTIONS`.

    The run is of kind *mode* and made from the tree *project*, once the
    shell commands *before* have run.
    """
    asked = "\n".join(f"if {question}; then echo yes; else echo no; fi" for question in QUESTIONS)
    done = run_removal(box, project, f"{before}\n{asked}", mode)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout.split()


def test_the_kind_of_a_run_and_of_the_install_a_machine_has(sandbox: Sandbox) -> None:
    """What ``--dev`` and ``--customer`` make of a run, and what tells a developer's machine."""
    kiss_home = sandbox.home / ".kiss"
    tree = sandbox.checkout(sandbox.root / "work" / "kiss")
    assert answers(sandbox, tree, "--dev") == ["yes", "no", "no"]
    assert answers(sandbox, tree) == ["no", "yes", "no"]
    assert answers(sandbox, tree, "--customer") == ["no", "yes", "no"]
    # A --restart-only run is of neither kind: it deletes the tree only where a customer's
    # run left it the file that says so.
    restart_only = "_KISS_RESTART_ONLY=1"
    assert answers(sandbox, tree, "", restart_only)[1] == "no"
    (tree / ".remove-after-restart").touch()
    assert answers(sandbox, tree, "--dev", restart_only)[1] == "yes"

    # A developer's machine has the file that --dev writes...
    (kiss_home / ".dev-install").touch()
    assert answers(sandbox, sandbox.root)[2] == "yes"
    (kiss_home / ".dev-install").unlink()
    # ... or an app from before the flag existed (compiled library, SEAs as scripts) and a
    # checkout of the user's that the run is made from, not a copy an installer made.
    package = kiss_home / "kiss" / "src" / "kiss"
    (package / "agents" / "seas").mkdir(parents=True)
    (package / "__init__.pyc").touch()
    assert answers(sandbox, tree)[2] == "no"
    (package / "agents" / "seas" / "__init__.py").touch()
    assert answers(sandbox, tree)[2] == "yes"
    assert answers(sandbox, sandbox.root)[2] == "no"
    assert answers(sandbox, sandbox.checkout(kiss_home / "kiss_ai"))[2] == "no"


def launchers(box: Sandbox) -> list[str]:
    """Return the names of the programs the installs put on the user's PATH."""
    return sorted(path.name for path in (box.home / ".local" / "bin").iterdir())


def assert_customers(app: Path) -> None:
    """The app *app* is a customer's: compiled, but for what is read or started as a source."""
    assert python_sources(app) == [GITCHECK, VERSION]
    assert (app / "singularity/__init__.pyc").exists()
    assert (app / f"{SEA}.pyc").exists()
    assert (app / f"{SEA}.declarations.json").exists()


def test_a_customers_install_keeps_only_the_binaries(sandbox: Sandbox) -> None:
    """Every app is compiled, the SEAs too, and the checkout it was installed from is gone."""
    tree = sandbox.checkout(sandbox.root / "work" / "kiss")
    brand = sandbox.brand_home("brandx")
    done = sandbox.install(tree)
    out = done.stdout
    assert done.returncode == 0, out
    assert (
        f"Install: a customer's; the source code in {tree} is deleted when the app is installed"
    ) in out
    for home in (sandbox.home / ".kiss", brand):
        assert_customers(home / home.name.removeprefix("."))
        assert not (home / ".dev-install").exists()
    # Once, by the run that was started: its pass for the brand's home leaves it to that run.
    assert out.count("Deleting the source code...") == 1
    assert (
        f"   Deleted the source code in {tree}; what else was in that directory is still there."
    ) in out
    assert files_of(tree) == ["env.sh"]
    assert launchers(sandbox) == ["sorcar"]
    # The daemon is not started in a directory that the run deletes.
    assert sandbox.daemon_directory() == str(sandbox.home)


def assert_refused(box: Sandbox, tree: Path, home: Path, before: list[str]) -> None:
    """A run without ``--dev`` from *tree* stops for the install in *home*; *tree* is as *before*.

    The run is on record as any install that failed is: in the log, and for the web app.
    """
    done = box.install(tree)
    refused = REFUSED.format(home=home, tree=tree)
    assert done.returncode == 1, done.stdout
    assert f"   {refused}\n" in done.stdout
    assert "[1/5]" not in done.stdout
    assert files_of(tree) == before
    assert (box.home / ".kiss" / ".install-problems").read_text() == f"{refused}\n"


def test_a_developers_install_is_not_replaced_by_a_customers_unasked(sandbox: Sandbox) -> None:
    """``--dev`` keeps the checkout; a run without it stops; ``--customer`` replaces the install."""
    tree = sandbox.checkout(sandbox.root / "work" / "kiss")
    stock, brand = sandbox.home / ".kiss", sandbox.brand_home("brandx")
    hook = brand / "post-install.d" / "hook"
    hook.write_text(
        hook.read_text() + 'echo "${KISS_DEV_INSTALL-unset}" >> "$KISS_TEST_MARK_DIR/hook-env"\n',
    )
    apps = (stock / "kiss", brand / "brandx")
    marks = (stock / ".dev-install", brand / ".dev-install")
    before = files_of(tree)

    # --dev is what every install was before the flag, and leaves the file that says so.
    # The tree stays, also one that a customer's run left for a restart to delete.
    (tree / ".remove-after-restart").touch()
    done = sandbox.install(tree, "--dev")
    assert done.returncode == 0, done.stdout
    assert f"Install: a developer's (--dev); the source code stays in {tree}" in done.stdout
    assert "Deleting the source code" not in done.stdout
    for app, mark in zip(apps, marks, strict=True):
        assert mark.is_file()
        assert (app / f"{SEA}.py").exists()
        assert not (app / f"{SEA}.pyc").exists()
    assert files_of(tree) == before
    assert launchers(sandbox) == ["rsorcar", "sorcar", "sorcar-docker"]
    assert sandbox.daemon_directory() == str(tree)

    # A run without --dev stops before it installs or deletes anything, also on a machine
    # whose install was made before that file existed...
    assert_refused(sandbox, tree, stock, before)
    marks[0].unlink()
    assert_refused(sandbox, tree, stock, before)
    assert (apps[0] / f"{SEA}.py").exists()
    # ... and where the developer's install is a brand's alone: the pass for its home would
    # stop, and leave the run that started it to delete the checkout.
    shutil.rmtree(apps[0])
    assert_refused(sandbox, tree, brand, before)
    assert (apps[1] / f"{SEA}.py").exists()

    # The variable that kiss-web's Update button sets says what --dev says; the pass for
    # the brand's home hears it as the flag, and nothing the run starts inherits it.
    done = sandbox.install(tree, env={"KISS_DEV_INSTALL": "1"})
    assert done.returncode == 0, done.stdout
    assert all(mark.is_file() for mark in marks)
    assert set((sandbox.marks / "hook-env").read_text().split()) == {"unset"}

    # --customer asks for the customer's install by name: it replaces the developer's.
    done = sandbox.install(tree, "--customer")
    assert done.returncode == 0, done.stdout
    for app, mark in zip(apps, marks, strict=True):
        assert not mark.exists()
        assert_customers(app)
    assert files_of(tree) == ["env.sh"]
    assert launchers(sandbox) == ["sorcar"]
    assert sandbox.daemon_directory() == str(sandbox.home)


def test_an_update_of_a_customers_machine_deletes_the_copies_an_installer_made(
    sandbox: Sandbox,
) -> None:
    """The app is from before the flag existed, and the run is the bootstrap's, from its clone."""
    stock = sandbox.home / ".kiss"
    package = stock / "kiss" / "src" / "kiss"
    (package / "agents" / "seas").mkdir(parents=True)
    (package / "__init__.pyc").touch()
    (package / "agents" / "seas" / "__init__.py").touch()
    clone = sandbox.checkout(stock / "kiss_ai")
    (clone / "env.sh").unlink()
    payload = stock / "kiss_pkg"
    payload.mkdir()
    for name in ("uninstall.exe", "install.sh"):
        (payload / name).touch()
    done = sandbox.install(clone)
    assert done.returncode == 0, done.stdout
    assert not clone.exists()
    assert files_of(payload) == ["uninstall.exe"]
    assert_customers(stock / "kiss")
    assert sandbox.daemon_directory() == str(sandbox.home)


def test_a_developers_install_that_cannot_leave_its_file_says_so(sandbox: Sandbox) -> None:
    tree = sandbox.checkout(sandbox.root / "work" / "kiss")
    mark = sandbox.home / ".kiss" / ".dev-install"
    mark.mkdir(parents=True)
    done = sandbox.install(tree, "--dev")
    assert done.returncode == 0, done.stdout
    assert (
        f"   WARNING: could not write {mark}: this machine is taken for a customer's "
        "(no /sync_history_and_memory)."
    ) in done.stdout
