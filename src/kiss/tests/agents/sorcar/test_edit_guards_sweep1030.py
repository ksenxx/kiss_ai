# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-30, slice S7: the shell scanner and the edit guards.

* F7: the files of two submodules shared one read-before-modify key
  (``_main_checkout`` took the parent of any ``.git`` path segment, so a
  submodule's ``gitdir: ../.git/modules/x`` named the superproject).
* F9: ``$((1 << 2))`` and ``((x << 3))`` opened a fake here-document
  that swallowed the rest of the command, hiding later writes and sleeps.
* F10: a wrapper option's value (``sudo -u root``) was taken for the
  program, and a pipe into a group fed only the group's first command.
* F11: ``shell_view_target`` split the command on ``&&``/``|``/``;``
  inside quotes and ignored comments and subshells.
* F12: ``rewrite_guard`` missed ``sed -E -i`` and ``sed -e ... -i`` and
  refused a one-line ``sed -i`` followed by any ``\\n`` in the command.
* F15: ``output_shows_file`` read the whole file before its cap and
  searched only the head, so a ``tail`` of a big log never counted.

Audit 2026-12-13, slice S4:

* S4-1: ``output_shows_file`` and the read of a worktree's ``.git`` file
  waited for good on a FIFO that took the file's name after ``is_file``
  saw a file there, and a ``gitdir:`` with a NUL failed the ``Read``.
* S4-2: the members of a group piped into a group each followed the rest
  of the pipeline again, so a chain of such groups was walked two to the
  power of its length times, and its one file probed as often.
"""

from __future__ import annotations

import contextlib
import functools
import os
import subprocess
import sys
import threading
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import pytest

from kiss.agents.sorcar.edit_guards import (
    HEREDOC_UNKNOWN_VERDICT,
    HEREDOC_VERDICT,
    _main_checkout,
    heredoc_guard,
    heredoc_targets,
    output_shows_file,
    repo_read_key,
    rewrite_guard,
    shell_view_target,
)
from kiss.agents.sorcar.useful_tools import UsefulTools, sleep_guard
from kiss.tests.agents.seas.conftest import HERMETIC_GIT_WITH_IDENTITY, git
from kiss.tests.conftest import posix_only

SOURCE = "".join(f"line {i}\n" for i in range(1, 31))


@pytest.fixture
def work(tmp_path: Path) -> Path:
    """A work dir holding ``a.py``, ``notes.md`` and ``sub/log.txt``."""
    (tmp_path / "a.py").write_text(SOURCE)
    (tmp_path / "notes.md").write_text("old\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "log.txt").write_text("one\n")
    return tmp_path


def _git(cwd: Path, *args: str) -> None:
    git(cwd, "-c", "protocol.file.allow=always", *args, env=HERMETIC_GIT_WITH_IDENTITY)


def _repo(path: Path, readme: str) -> Path:
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    (path / "README.md").write_text(readme)
    _git(path, "add", ".")
    _git(path, "commit", "-qm", "init")
    return path


def test_files_of_two_submodules_have_their_own_read_keys(tmp_path: Path) -> None:
    """F7: reading ``sub-one/README.md`` does not make ``sub-two/README.md`` editable."""
    source = _repo(tmp_path / "source", "module readme\n")
    superproject = _repo(tmp_path / "super", "super readme\n")
    for name in ("sub-one", "sub-two"):
        _git(superproject, "submodule", "add", "-q", str(source), name)
    one = (superproject / "sub-one" / "README.md").resolve()
    two = (superproject / "sub-two" / "README.md").resolve()
    top = (superproject / "README.md").resolve()
    assert (superproject / "sub-one" / ".git").is_file()
    assert len({repo_read_key(one), repo_read_key(two), repo_read_key(top)}) == 3
    assert repo_read_key(one) == f"{one.parent}::README.md"
    tools = UsefulTools(work_dir=str(superproject))
    tools.Read(str(one))
    assert tools.Edit(str(two), "module readme", "changed").startswith("Error:")
    assert two.read_text() == "module readme\n"
    assert tools.Edit(str(top), "super readme", "changed").startswith("Error:")
    assert tools.Edit(str(one), "module readme", "changed").startswith("Successfully")


def test_a_worktree_still_shares_the_main_checkout_key(tmp_path: Path) -> None:
    """F7: the linked-worktree layout (``<main>/.git/worktrees/<name>``) keeps one key."""
    repo = _repo(tmp_path / "repo", "v = 1\n")
    wt = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", str(wt), "-b", "side")
    assert repo_read_key((wt / "README.md").resolve()) == (
        f"{repo.resolve()}::README.md") == repo_read_key((repo / "README.md").resolve())


@posix_only("bash arithmetic and here-documents")
def test_arithmetic_shift_does_not_open_a_here_document(work: Path) -> None:
    """F9: what follows an arithmetic ``<<`` is still read as commands."""
    cwd, notes = str(work), work / "notes.md"
    refusal = HEREDOC_VERDICT.format(path=notes)
    for command in (
        "echo $((1<<2))\ncat > notes.md <<EOF\nx\nEOF",
        "x=$(( (1 + 2) << 3 )); cat > notes.md <<EOF\nx\nEOF",
        "((x = 1 << 3))\ncat > notes.md <<EOF\nx\nEOF",
        "for ((i = 0; i << 1; i++)); do cat > notes.md <<EOF\nx\nEOF\ndone",
        "cat <<EOF > notes.md\n$((1<<2))\nEOF",
    ):
        assert heredoc_guard(command, cwd, os.path.lexists) == refusal, command
    assert sleep_guard("y=$((1<<4))\nsleep 60") is not None
    # A $( ( ... ) ) that does not close as `))` is a command substitution.
    assert heredoc_guard("x=$((cat <<EOF > notes.md\nx\nEOF\n) )", cwd, os.path.lexists) == (
        refusal)
    # One that never closes (a syntax error for bash) is read the same way.
    assert heredoc_guard("x=$((cat <<EOF > notes.md\nx\nEOF\n", cwd, os.path.lexists) == refusal
    assert heredoc_guard("echo $((1 + 2)) > notes.md; ((n++))", cwd, os.path.lexists) is None
    tools = UsefulTools(work_dir=str(work))
    assert tools.Bash("echo $((1<<2))\ncat > notes.md <<EOF\nx\nEOF", "rewrite") == refusal
    assert notes.read_text() == "old\n"
    assert tools.Bash("echo $((1<<2)) $(( (2 + 3) * 4 ))", "arithmetic") == "4 20\n"


@posix_only("bash here-documents")
def test_wrapper_option_values_and_pipes_into_groups(work: Path) -> None:
    """F10: ``sudo -u root tee`` is tee; a group's ``cat`` copies the pipe it reads."""
    cwd, notes = str(work), work / "notes.md"
    refusal = HEREDOC_VERDICT.format(path=notes)
    for command in (
        "sudo -u root tee notes.md <<EOF\nx\nEOF",
        "timeout -s KILL 5 cat <<EOF > notes.md\nx\nEOF",
        "stdbuf -o L cat <<EOF > notes.md\nx\nEOF",
        "nice -n +5 cat <<EOF > notes.md\nx\nEOF",
        "cat <<EOF | while true; do cat > notes.md; break; done\nx\nEOF",
        "cat <<EOF | (cat) > notes.md\nx\nEOF",
        "cat <<EOF | ( (cat) ) | tee notes.md\nx\nEOF",
    ):
        assert heredoc_guard(command, cwd, os.path.lexists) == refusal, command
    # the ``..`` is the filesystem's to resolve (audit 2026-11-10 S10-F6): the path keeps it
    through_sub = HEREDOC_VERDICT.format(path=f"{work}/sub/../notes.md")
    for command in (
        "cat <<EOF | (cd sub && cat > ../notes.md)\nx\nEOF",
        "cat <<EOF | { cd sub; cat > ../notes.md; }\nx\nEOF",
    ):
        assert heredoc_guard(command, cwd, os.path.lexists) == through_sub, command
    for command in (
        # A group command that is no copier writes output of its own.
        "cat <<EOF | (grep x) > notes.md\nx\nEOF",
        "cat <<EOF | { read l; echo \"$l\"; } > notes.md\nx\nEOF",
        # ...and one fed by another pipe inside the group does not read the heredoc.
        "cat <<EOF | (grep x | cat > notes.md)\nx\nEOF",
        # The shell opens a redirection before `env -C` moves the program:
        # this writes ../notes.md of the work dir, a new file.
        "env -C sub cat <<EOF > ../notes.md\nx\nEOF",
        # A pipe into an arithmetic command reaches no later command.  (Its operand is a
        # number: the value of one only the shell knows may run a command that reads the pipe.)
        "x=1; cat <<EOF | ((x)); cat > notes.md\nx\nEOF",
    ):
        assert heredoc_guard(command, cwd, os.path.lexists) is None, command
    assert heredoc_targets("cat <<EOF | (grep x | sort) > out.txt\nx\nEOF") == ["out.txt"]
    tools = UsefulTools(work_dir=str(work))
    out = tools.Bash("cat <<EOF | (cd sub && cat > ../notes.md)\nnew\nEOF", "rewrite")
    assert out == through_sub
    assert notes.read_text() == "old\n"


@posix_only("the host Bash tool runs bash")
def test_shell_view_target_reads_the_command_as_bash_does(
    work: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F11: quotes, comments and subshells do not hide the one file shown."""
    a, log = (work / "a.py").resolve(), (work / "sub" / "log.txt").resolve()
    cwd = str(work)
    assert shell_view_target("grep -n 'line 1 && x' a.py", cwd) == a
    assert shell_view_target("grep -n 'x | y; z' a.py", cwd) == a
    assert shell_view_target("cat a.py # the module", cwd) == a
    assert shell_view_target("(cd sub && cat log.txt)", cwd) == log
    assert shell_view_target("/bin/cat a.py", cwd) == a
    assert shell_view_target("cd sub; cat ../a.py", cwd) == a
    # The script or pattern given by a long, an attached or a file option, a long
    # option's value and ``--`` are no file operand either.
    for command in (
        "grep -n --regexp=line a.py",
        "sed -n --expression=1p a.py",
        "grep -n -f sub/log.txt a.py",
        "sed -n --file=sub/log.txt a.py",
        "head --lines 1 a.py",
        "tail --bytes 20 a.py",
        "grep -n --context 1 line a.py",
        "grep -n -- line a.py",
        "cat -- a.py",
    ):
        assert shell_view_target(command, cwd) == a, command
    # Text, a here-document body and an unresolvable operand show no file.
    assert shell_view_target("echo 'cat a.py'", cwd) is None
    assert shell_view_target("cat > x.md <<'EOF'\ncat a.py\nEOF", cwd) is None
    assert shell_view_target('cat "$F"', cwd) is None
    assert shell_view_target("cat sub", cwd) is None
    tools = UsefulTools(work_dir=str(work))
    assert "line 1" in tools.Bash("grep -n 'line 1 && x\\|line 1' a.py", "view")
    assert tools.Edit(str(a), "line 2\n", "line two\n").startswith("Successfully")
    assert "one" in tools.Bash("(cd sub && cat log.txt) # look", "view")
    assert tools.Edit(str(log), "one", "two").startswith("Successfully")
    # Audit 2026-11-21 B7-O1: with ``sub`` in the ``CDPATH`` the tool's shell inherits, bash
    # takes ``cd d`` to ``sub/d``: the file shown is not the ``d/seen.txt`` the text spells.
    (work / "d").mkdir()
    (work / "sub" / "d").mkdir()
    (work / "d" / "seen.txt").write_text("spelt\n")
    (work / "sub" / "d" / "seen.txt").write_text("searched\n")
    monkeypatch.setenv("CDPATH", "sub")
    shown = subprocess.run(["bash", "-c", "cd d > /dev/null && cat seen.txt"], cwd=work,
                           capture_output=True, text=True, check=True, timeout=30).stdout
    assert shown == "searched\n"
    assert shell_view_target("cd d && cat seen.txt", cwd) is None
    assert shell_view_target("cd ./d && cat seen.txt", cwd) == (work / "d" / "seen.txt").resolve()


def test_sed_in_place_is_judged_per_command() -> None:
    """F12: any in-place spelling with a newline escape in that sed's own words."""
    for command in (
        "sed -E -i 's/a\\nb/c/' README.md",
        "sed -e 's/a\\nb/c/' -i f",
        "sed -i.bak -e 's/a\\nb/c/' f",
        "sed --in-place 's/a\\nb/c/' f",
        "sed --in-place=.bak 's/a\\nb/c/' f",
        # GNU sed takes any prefix of --in-place: these ran unrefused
        "sed --in-pl 's/a\\nb/c/' f",
        "sed --i 's/a\\nb/c/' f",
        "sed --in=.bak 's/a\\nb/c/' f",
        "/usr/bin/sed -ni 's/a\\nb/c/p' f",
        "cd d && sed -i \"s/a\\nb/c/\" f",
    ):
        refusal = rewrite_guard(command)
        assert refusal is not None and refusal.startswith("REFUSED: the `sed -i`"), command
    for command in (
        "sed -i 's/x/y/' f.txt; printf 'done\\n'",
        "sed 's/a\\nb/c/' f",
        "sed -e 's/a\\nb/c/' f > g",
        "cat > notes.md <<'EOF'\nsed -i 's/a\\nb/c/' f\nEOF",
        "echo \"sed -i 's/a\\nb/c/' f\"",
    ):
        assert rewrite_guard(command) is None, command


def test_output_shows_file_reads_only_the_ends_of_a_big_file(tmp_path: Path) -> None:
    """F15: a ``tail`` of a big file counts, and the read stays bounded."""
    big = tmp_path / "big.log"
    with big.open("w") as file:
        for n in range(350_000):
            file.write(f"filler line number {n:08d}\n")
        file.write("the very last line\n")
    assert big.stat().st_size > 8_000_000
    assert output_shows_file("the very last line\n", big)
    assert output_shows_file("filler line number 00000001\n", big)
    assert not output_shows_file("filler line number 00175000\n", big)  # the middle is not read
    sparse = tmp_path / "sparse.log"
    with sparse.open("wb") as file:
        file.write(b"first line\n")
        file.truncate(64_000_000)
        file.seek(0, os.SEEK_END)
        file.write(b"\nlast line\n")
    shown, peak = _peak_growth(output_shows_file, "last line\n", sparse)
    assert shown and peak < 40_000_000, peak


@posix_only("the host Bash tool runs bash")
def test_a_tail_of_a_big_file_counts_as_a_read(tmp_path: Path) -> None:
    """F15 end to end: ``tail -n 1`` of a 4 MB+ file lets the next Edit through."""
    big = tmp_path / "big.log"
    with big.open("w") as file:
        for n in range(150_000):
            file.write(f"filler line number {n:08d}\n")
        file.write("the very last line\n")
    tools = UsefulTools(work_dir=str(tmp_path))
    # (the first short read-only call of an instance carries the batching hint)
    assert tools.Bash("tail -n 1 big.log", "tail").startswith("the very last line\n")
    out = tools.Edit(str(big), "the very last line", "edited last line")
    assert out.startswith("Successfully"), out[:200]
    assert big.read_text().endswith("edited last line\n")


def _peak_growth(call: Callable[..., object], *args: object) -> tuple[object, int]:
    """Return ``call(*args)`` and the traced memory peak it grew by over what was held.

    A session already tracing (``-X tracemalloc``) keeps its own peak out of
    the figure, and goes on tracing.
    """
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        held = tracemalloc.get_traced_memory()[0]
        result = call(*args)
        return result, tracemalloc.get_traced_memory()[1] - held
    finally:
        if not tracing:
            tracemalloc.stop()


def _collect(results: list[object], call: Callable[..., object], *args: object) -> None:
    """Append ``call(*args)`` to *results*."""
    results.append(call(*args))


def _answer_without_a_writer(fifo: Path, call: Callable[..., object], *args: object) -> object:
    """Return ``call(*args)``, which must not wait for a writer of *fifo* (10 s at most).

    The call runs in a daemon thread: one a regression leaves waiting (in
    ``open`` before or after the wake-up below, or anywhere else) fails the
    test and is abandoned, never joined.
    """
    results: list[object] = []
    worker = threading.Thread(target=_collect, args=(results, call, *args), daemon=True)
    worker.start()
    worker.join(10)
    if worker.is_alive():
        # A reader waiting in ``open`` gets its writer and ends; a result it
        # publishes after the deadline does not count.
        with contextlib.suppress(OSError):  # ENXIO: no reader is waiting
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        pytest.fail(f"{call.__name__} waited for a writer of {fifo}")
    assert results, f"{call.__name__} raised instead of answering"
    return results[0]


@posix_only("named pipes")
def test_a_fifo_that_took_the_files_name_is_not_waited_for(tmp_path: Path) -> None:
    """S4-1: a file swapped for a FIFO after ``is_file`` saw it is no read, and no wait.

    ``output_shows_file`` and the read of a worktree's ``.git`` file opened
    whatever held the name by then with a plain ``open``: a FIFO with no
    writer, for good.  A ``gitdir:`` with a NUL in it names no checkout,
    and only the one line of a ``.git`` file is read.
    """
    shown = tmp_path / "shown.txt"
    os.mkfifo(shown)
    assert _answer_without_a_writer(shown, output_shows_file, "a shown line\n", shown) is False
    marker = tmp_path / "marker"
    os.mkfifo(marker)
    assert _answer_without_a_writer(marker, _main_checkout, marker) is None
    worktree = tmp_path.resolve() / "wt"
    worktree.mkdir()
    (worktree / "a.txt").write_text("hello\n")
    with (worktree / ".git").open("wb") as file:
        file.write(b"gitdir: /x/\0y/.git/worktrees/wt\n")
        file.truncate(64_000_000)  # sparse
    key, peak = _peak_growth(repo_read_key, worktree / "a.txt")
    assert key == f"{worktree}::a.txt" and peak < 4_000_000, peak
    assert "hello" in UsefulTools(work_dir=str(worktree)).Read(str(worktree / "a.txt"))


def _probe(probed: list[str], existing: str, path: str) -> bool:
    """Record *path* in *probed*; whether it is the *existing* file."""
    probed.append(path)
    return path == existing


class _CallCounter:
    """A profile function that counts the Python calls made while it is set."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, frame: object, event: str, arg: object) -> None:
        self.calls += event == "call"


def _calls_of_rewrite_guard(command: str) -> int:
    """Return how many Python calls ``rewrite_guard`` makes for *command*, which it lets run."""
    counter = _CallCounter()
    previous = sys.getprofile()
    sys.setprofile(counter)
    try:
        verdict = rewrite_guard(command, "/w")
    finally:
        sys.setprofile(previous)
    assert verdict is None
    return counter.calls


def test_a_chain_of_piped_groups_is_followed_once() -> None:
    """S4-2: a file after ``cat <<EOF | { cat; cat; } | { cat; cat; } ...`` counts once.

    Each member of a group piped into a group was followed through the
    rest of the chain again: two to the power of its length copies of
    the one file, each probed by the guard, before any verdict.
    """
    chain = "cat <<'EOF'" + " | { cat; cat; }" * 10
    one = f"{chain} > out.txt\nabc\nEOF\n"
    assert heredoc_targets(one) == ["out.txt"]
    probed: list[str] = []
    assert heredoc_guard(one, "/w", functools.partial(_probe, probed, "")) is None
    assert probed == ["/w/out.txt"]
    assert heredoc_guard(one, "/w", functools.partial(_probe, probed, "/w/out.txt")) == (
        HEREDOC_VERDICT.format(path="/w/out.txt"))
    # two files and a reader only the shell knows after the chain: each once, in order
    three = f"{chain} | {{ cat > a.txt; tee b.txt | $X; }}\nabc\nEOF\n"
    assert heredoc_targets(three) == ["a.txt", "b.txt"]
    probed.clear()
    assert heredoc_guard(three, "/w", functools.partial(_probe, probed, "")) == (
        HEREDOC_UNKNOWN_VERDICT.format(command="$X"))
    assert probed == ["/w/a.txt", "/w/b.txt"]
    assert heredoc_guard(three, "/w", functools.partial(_probe, probed, "/w/b.txt")) == (
        HEREDOC_VERDICT.format(path="/w/b.txt"))
    # the walk that tells a script copied into a file from one that runs: linear in the chain
    script = (" > s.py\npython3 - <<PY\ntext = open('a').read().replace('a', 'b')\n"
              "open('a', 'w').write(text)\nPY\nEOF\n")
    short, long = (
        _calls_of_rewrite_guard("cat <<'EOF'" + " | { cat; cat; }" * stages + script)
        for stages in (6, 12))
    assert long < 4 * short, (short, long)
