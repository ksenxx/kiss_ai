# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the trajectory/YAML findings F5 and F6.

* **F5** — importing ``kiss.core.base`` called ``yaml.add_representer``
  without a ``Dumper=``, which mutates PyYAML's *process-global*
  ``yaml.Dumper``.  Every ``yaml.dump`` in the interpreter — including
  third-party code that merely shares the process — changed shape
  because of an unrelated KISS import, and the literal block style was
  applied to every string, keys and one-liners included.
* **F6** — ``Base._save`` truncated the trajectory with ``open("w")``
  and then streamed the dump into it, so the trajectory visualizer
  (which reads the same file out of the jobs root) could observe an
  empty or half-written document.

Real agents, real files, real threads and a real fresh subprocess.  No
mocks, patches, fakes or test doubles, and no LLM calls.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import itertools
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

import kiss.core.config as config_module
from kiss.core.base import Base, collecting_trajectories
from kiss.core.utils import (
    SHARING_RETRY_SECONDS,
    _try_chmod,
    atomic_write_text,
    finish,
    read_bytes_waiting_for_writer,
    rmtree_force,
    seed_file_atomically,
)
from kiss.tests.conftest import HOT_READER_PAUSE, IS_WINDOWS, is_root, posix_only
from kiss.tests.lock_injection import hammer

# The alphabetically last top-level key of a trajectory document: a
# reader that cannot see it is looking at a truncated file.
_TRAILING_KEY = "\ntotal_budget:"

_ISOLATION_SCRIPT = """
import json
import yaml

sample = {"one_line": "svc", "multi_line": "a\\nb\\n"}
before = yaml.dump(sample)
import kiss.core.base  # noqa: F401
after = yaml.dump(sample)
print(json.dumps([before, after]))
"""


@pytest.fixture
def artifact_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Redirect this process's artifact directory into a temp tree."""
    job_dir = tmp_path / "jobs" / "job_test"
    job_dir.mkdir(parents=True)
    monkeypatch.setattr(config_module, "_artifact_dir", str(job_dir))
    yield job_dir


def _large_agent(messages: int) -> Base:
    """Return a real agent, asked to save, carrying a trajectory big enough to tear."""
    with collecting_trajectories():
        agent = Base("trajectory writer")
    agent.model_name = "unknown-test-model"
    for index in range(messages):
        agent._add_message("user", f"message {index}: " + "x" * 400)
    return agent


def test_importing_kiss_does_not_change_global_yaml_dump() -> None:
    """F5: a fresh interpreter's ``yaml.dump`` output must survive the import."""
    completed = subprocess.run(
        [sys.executable, "-c", _ISOLATION_SCRIPT],
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    before, after = json.loads(completed.stdout)
    assert before == after, f"global yaml.dump changed:\n{before!r}\n{after!r}"


def test_trajectory_yaml_still_uses_literal_blocks_for_multiline(
    artifact_dir: Path,
) -> None:
    """F5: the readable trajectory formatting is kept, just no longer global.

    Multi-line values (prompts, tool results) stay literal blocks so the
    saved trajectory is diffable and human-readable; single-line values
    and keys are plain scalars again instead of being wrapped in ``|-``.
    """
    with collecting_trajectories():
        agent = Base("literal blocks")
    agent._add_message("user", "first line\nsecond line\n")
    agent._save()

    raw = agent.get_trajectory_path().read_text(encoding="utf-8")
    assert "content: |" in raw
    assert "  first line\n" in raw
    assert "name: literal blocks\n" in raw
    assert yaml.safe_load(raw)["messages"][0]["content"] == "first line\nsecond line\n"


def test_finish_result_keeps_its_literal_block_summary() -> None:
    """F5: ``finish()`` must not depend on whether ``base`` was imported.

    Its YAML is handed to the parent agent verbatim, so the readable
    block-scalar shape is part of the contract and has to be requested
    explicitly rather than inherited from a global side effect.
    """
    dumped = finish(True, summary_in_html="<h3>Done</h3>\n<p>All good.</p>\n")

    assert "summary: |" in dumped
    parsed = yaml.safe_load(dumped)
    assert parsed["success"] is True
    assert parsed["summary"] == "<h3>Done</h3>\n<p>All good.</p>\n"


def test_a_failed_write_leaves_the_previous_file_and_no_debris(
    tmp_path: Path,
) -> None:
    """F6: if the write fails, the old content survives and no temp file is left.

    Staging in a temp file means a failure mid-write cannot damage what
    is already on disk — the opposite of ``open("w")``, which destroys
    the previous content before the first byte is produced.
    """
    target = tmp_path / "trajectory.yaml"
    atomic_write_text(target, "first: complete\n")

    with pytest.raises(UnicodeEncodeError):
        atomic_write_text(target, "lone surrogate: \ud800\n")

    assert target.read_text(encoding="utf-8") == "first: complete\n"
    assert list(tmp_path.iterdir()) == [target]


def _write_and_seed(folder: Path, seeds: Iterator[int]) -> None:
    """One atomic write of ``doc.txt`` and one first seed of a new file in *folder*."""
    atomic_write_text(folder / "doc.txt", "x" * 100)
    seed_file_atomically(folder / f"seed{next(seeds)}", "x" * 100)


def _open_files() -> set[tuple[int, int]]:
    """The regular files this process holds a descriptor on, by device and inode.

    What a write can lose is the descriptor on its staging file, a file
    no earlier descriptor is on.  A count of ``/dev/fd`` before and
    after is no measure of that: other threads go on closing what
    earlier tests left (a model client's sockets, an event loop's pipe)
    for a moment after the collector has run, and the count went down
    during the test (``assert 37 == 46`` in a full run on a loaded Mac).
    """
    files = set()
    for name in os.listdir("/dev/fd"):
        try:
            status = os.fstat(int(name))
        except OSError:  # the listing's own descriptor, or one closed since
            continue
        if stat.S_ISREG(status.st_mode):
            files.add((status.st_dev, status.st_ino))
    return files


@posix_only("open descriptors are listed through /dev/fd")
def test_a_stop_during_a_write_leaks_no_descriptor_and_no_staging_file(tmp_path: Path) -> None:
    """A task's Stop landing as the staging file is created leaves nothing behind.

    The Stop is a ``KeyboardInterrupt`` raised in the task thread as the
    blocking call it interrupted returns.  The staging file was created
    by a bare ``os.open`` outside every ``try``, so a Stop landing on
    that call lost the descriptor for the life of the daemon and left
    the ``.<name>-<hex>`` file next to the target: about one in seven of
    the Stops injected here.
    """
    files = _open_files()

    hammer(functools.partial(_write_and_seed, tmp_path, itertools.count()), {})

    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []
    assert _open_files() <= files


class _StopsAtCheckPoints:
    """``sys.monitoring`` callback raising a Stop at chosen check points of its thread.

    The interpreter raises a task's Stop where it checks for one: at the
    entry of a Python function and at the return of a call into C, the
    check points of code without a loop, which ``sys.monitoring`` reports
    as ``PY_START`` and ``C_RETURN``.  Raising from the callback puts the
    Stop on an exact check point instead of wherever a timer finds the
    thread.
    """

    def __init__(self) -> None:
        self.thread = threading.get_ident()
        self.first = 0  # the check point of the first Stop, counted from 1; 0 raises none
        self.again = False  # whether every check point after that one raises too
        self.seen = 0
        self.raised = 0

    def arm(self, first: int, again: bool) -> None:
        """Raise at check point *first* of the code run next, and at each later one if *again*."""
        self.first, self.again, self.seen, self.raised = first, again, 0, 0

    def __call__(self, *call: object) -> None:
        """Count one check point of the armed thread and raise the Stop due there.

        The reported call is dropped first.  The traceback of the Stop
        holds this frame, and the call's arguments with it: the staging
        file object, for its ``__enter__``.  A real Stop holds no such
        reference, the file is closed as its frame unwinds, and Windows
        refuses to unlink a file that is still open.
        """
        del call
        if not self.first or threading.get_ident() != self.thread:
            return
        self.seen += 1
        if self.seen == self.first or (self.again and self.seen > self.first):
            self.raised += 1
            raise KeyboardInterrupt


@contextlib.contextmanager
def _stops_at_check_points() -> Iterator[_StopsAtCheckPoints]:
    """Report the calling thread's check points to a :class:`_StopsAtCheckPoints`."""
    monitoring, stops = sys.monitoring, _StopsAtCheckPoints()
    check_points = (monitoring.events.PY_START, monitoring.events.C_RETURN)
    tool = next(i for i in range(6) if monitoring.get_tool(i) is None)
    monitoring.use_tool_id(tool, "kiss.tests stop at a check point")
    for event in check_points:
        monitoring.register_callback(tool, event, stops)
    monitoring.set_events(tool, monitoring.events.PY_START | monitoring.events.CALL)
    try:
        yield stops
    finally:
        monitoring.set_events(tool, 0)
        for event in check_points:
            monitoring.register_callback(tool, event, None)
        monitoring.free_tool_id(tool)


@pytest.mark.parametrize("again", [False, True], ids=["one-stop", "stops-from-there-on"])
def test_a_stop_at_any_check_point_of_a_write_leaves_no_staging_file(
    tmp_path: Path, again: bool
) -> None:
    """A Stop raised at any check point of a write or a seed leaves no staging file.

    The seed removed its staging file in a ``finally`` that began with
    Python-level calls (``contextlib.suppress``, the waiting unlink,
    ``Path.unlink``): a Stop landing on one of their nine check points
    skipped the removal.  A second Stop landing in either cleanup did
    the same, which the hammer above produces on a loaded machine, where
    one write spans several of its interrupts: about 25 staging files per
    million interrupts with five processes per core, and one failure of
    that test in a full run of the suite.  Every check point is visited
    here, with one Stop and with a Stop at each later check point too.
    """
    seeds = itertools.count()
    atomic_write_text(tmp_path / "doc.txt", "old")
    files = set() if IS_WINDOWS else _open_files()

    with _stops_at_check_points() as stops:
        first = 0
        while first == 0 or stops.raised:
            first += 1
            stops.arm(first, again)
            try:
                _write_and_seed(tmp_path, seeds)
            except KeyboardInterrupt:
                pass
            finally:  # whatever came out: armed, the Stops would go on into pytest itself
                stops.first = 0
            staged = [p.name for p in tmp_path.iterdir() if p.name.startswith(".")]
            assert staged == [], f"a Stop at check point {first} left {staged}"

    assert first > 50, "the Stops did not reach the write"
    assert IS_WINDOWS or _open_files() <= files


_AUDITED_STOPS_SCRIPT = """
import json
import sys
from pathlib import Path

from kiss.core.utils import atomic_write_text, seed_file_atomically

folder = Path(sys.argv[1], "folder")
sealed = Path(sys.argv[1], "sealed")  # read-only once the removal of a staging file in it begins
stops = []  # the audit events a Stop is raised at, in order


def stop_at(event, args):
    if stops and event == stops[0]:
        del stops[0]
        if event == "os.remove" and Path(args[0]).parent == sealed:
            sealed.chmod(0o500)
        raise KeyboardInterrupt


def stopped(events, call, name):
    stops[:] = events
    try:
        call(folder / name, "new")
    except KeyboardInterrupt:
        return sorted(p.name for p in folder.iterdir())
    return "no Stop came out"


def refused(events, call):
    stops[:] = events
    try:
        call(sealed / "doc.txt", "new")
    except BaseException as error:
        return type(error).__name__
    finally:
        sealed.chmod(0o700)
    return "no Stop came out"


folder.mkdir()
sealed.mkdir()
atomic_write_text(folder / "doc.txt", "old")
sys.addaudithook(stop_at)
print(json.dumps({
    "write, publish and removal": stopped(["os.rename", "os.remove"], atomic_write_text, "doc.txt"),
    "write, creation and removal": stopped(["open", "os.remove"], atomic_write_text, "doc.txt"),
    "seed, removal": stopped(["os.remove"], seed_file_atomically, "seed"),
    "seed, creation and removal": stopped(["open", "os.remove"], seed_file_atomically, "unborn"),
    "doc.txt": (folder / "doc.txt").read_text(),
    "write, removal refused": refused(["os.rename", "os.remove"], atomic_write_text),
    "seed, removal refused": refused(["os.remove"], seed_file_atomically),
}))
"""


def test_a_stop_raised_by_an_audit_hook_inside_the_removal_leaves_no_staging_file(
    tmp_path: Path,
) -> None:
    """A Stop raised as the removal of the staging file begins does not skip the removal.

    ``os.unlink`` raises the audit event ``os.remove`` before it removes
    anything, and the entry of a Python audit hook is a check point: a
    Stop pending there came out of the call with the staging file still
    in place.  ``filelock`` registers such a hook when its first lock is
    created, which ``harbor`` does: in a process that had run a harbor test the
    hammer above left staging files on a loaded machine (50 of 400 runs
    at five processes per core, none of 400 without the hook).  The
    monitoring events of the test above are off inside an audit hook, so
    the hook of a fresh interpreter raises the Stops here: one as the
    publish or the creation begins and one as the removal does, and for
    a seed one as the removal of its published staging name does.

    The removal made again may fail: the staging file was never created
    (the Stops at the creation), or the folder refuses it by then (made
    read-only by the hook; refused on POSIX only, and not to root).  It
    is the Stop that comes out, not that failure.
    """
    completed = subprocess.run(
        [sys.executable, "-c", _AUDITED_STOPS_SCRIPT, str(tmp_path)],
        capture_output=True, text=True, check=True, timeout=180,
    )
    assert json.loads(completed.stdout) == {
        "write, publish and removal": ["doc.txt"],
        "write, creation and removal": ["doc.txt"],
        "seed, removal": ["doc.txt", "seed"],
        "seed, creation and removal": ["doc.txt", "seed"],
        "doc.txt": "old",
        "write, removal refused": "KeyboardInterrupt",
        "seed, removal refused": "KeyboardInterrupt",
    }


@posix_only("a 255-character name under a temp dir exceeds Windows' MAX_PATH")
@pytest.mark.parametrize("name", ["n" * 251 + ".txt", "é" * 125 + ".txt"])
def test_a_file_name_of_the_full_length_is_written_and_seeded(tmp_path: Path, name: str) -> None:
    """A target whose name is as long as the file system allows is staged like any other.

    The staging file carried the target's whole name plus 34
    characters, so a name over 221 bytes answered ``File name too
    long`` although the file itself is legal (a memory page name has
    no length limit of its own).  The second name is cut inside a
    two-byte character.
    """
    _assert_written_and_seeded(tmp_path / name)


def _assert_written_and_seeded(target: Path) -> None:
    """*target*, alone in its folder, takes two atomic writes and a seed that leave no debris."""
    atomic_write_text(target, "first")
    atomic_write_text(target, "second")
    assert target.read_text(encoding="utf-8") == "second"
    target.unlink()
    seed_file_atomically(target, "seed")

    assert target.read_text(encoding="utf-8") == "seed"
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.skipif(not IS_WINDOWS, reason="the 259-character limit of a path is Windows'")
@pytest.mark.parametrize("character", ["n", "\U0001f600"], ids=["one-unit", "two-units"])
def test_a_path_of_the_full_length_is_written_and_seeded(tmp_path: Path, character: str) -> None:
    """A target whose path is as long as Windows allows is staged like any other.

    A Windows path holds 259 UTF-16 units unless the machine enables
    long paths.  The staging file carried the target's whole name plus
    34 characters, so a target whose own path is legal but longer than
    225 units answered ``FileNotFoundError``: the trajectory of an agent
    with a long name, which is saved from the ``finally`` of its run
    (``test_long_agent_name_still_saves_a_trajectory`` in a full run of
    the suite, once the agent's id had three digits).  The folder's path
    has 160 units and the name 98, of which the staging name has room
    for 64: the second name is cut inside a character of two units.
    """
    folder = tmp_path / ("d" * (159 - len(str(tmp_path))))
    folder.mkdir()
    width = len(character.encode("utf-16-le")) // 2
    target = folder / ("n" + character * (97 // width) + "n" * (97 % width))
    assert len(str(target).encode("utf-16-le")) // 2 == 259

    _assert_written_and_seeded(target)


@pytest.mark.skipif(not IS_WINDOWS, reason="the 259-character limit of a path is Windows'")
@pytest.mark.parametrize("form", ["drive", "share", "extended"])
def test_a_file_in_a_folder_too_deep_for_a_staging_name_is_written_and_seeded(
    tmp_path: Path, form: str
) -> None:
    r"""A target in a folder that leaves no staging name room is staged like any other.

    A folder's path may hold 247 units, which leaves its files 11.  The
    shortest staging name takes 34, so every write into a folder deeper
    than 224 units answered ``FileNotFoundError``.  The folder is
    reached through the drive, through the drive's administrative share
    (``\\localhost\C$``, which needs an administrator: skipped without
    it) and by a path already in the extended-length form (``\\?\``),
    whose four units count for nothing.
    """
    root, units = tmp_path, 247
    if form == "share":
        root = Path(rf"\\localhost\{tmp_path.drive[0]}$") / tmp_path.relative_to(tmp_path.anchor)
        if not root.is_dir():
            pytest.skip("the administrative share of the drive is not reachable")
    if form == "extended":
        root, units = Path("\\\\?\\" + str(tmp_path)), 251
    folder = root / ("d" * (units - 1 - len(str(root))))
    folder.mkdir()
    assert len(str(folder)) == units

    _assert_written_and_seeded(folder / "f.txt")


def test_publish_onto_a_directory_fails_at_once(tmp_path: Path) -> None:
    """A directory at the target is a permanent failure, not a replace in flight.

    Windows reports it as the same ``PermissionError`` a reader's open
    handle causes, but no amount of waiting clears it, so the publish
    must fail immediately instead of after the multi-second sharing
    budget -- and leave neither the staged file nor the directory changed.
    """
    target = tmp_path / "occupied"
    target.mkdir()
    (target / "keep").write_text("x", encoding="utf-8")
    started = time.monotonic()
    with pytest.raises(OSError):
        atomic_write_text(target, "new content\n")
    assert time.monotonic() - started < 1.0
    assert (target / "keep").read_text(encoding="utf-8") == "x"
    assert list(tmp_path.iterdir()) == [target]


def test_publish_over_a_file_held_open(tmp_path: Path) -> None:
    """Publishing while another handle holds the target.

    POSIX renames over an open file freely: the holder keeps reading the
    old inode.  Windows denies the rename until the handle closes; the
    writer waits :data:`SHARING_RETRY_SECONDS` for it and then gives up
    with the original error, the previous content intact and no staging
    residue beside it.
    """
    target = tmp_path / "held.txt"
    atomic_write_text(target, "old\n")
    started = time.monotonic()
    with open(target, encoding="utf-8") as holder:
        if IS_WINDOWS:
            with pytest.raises(PermissionError):
                atomic_write_text(target, "new\n")
            assert time.monotonic() - started >= SHARING_RETRY_SECONDS
            assert holder.read() == "old\n"
        else:
            atomic_write_text(target, "new\n")
            assert holder.read() == "old\n"
    expected = "old\n" if IS_WINDOWS else "new\n"
    assert target.read_text(encoding="utf-8") == expected
    assert list(tmp_path.iterdir()) == [target]


_SHORT_WRITE_PROBE = """
import resource
import signal
import sys
from pathlib import Path

from kiss.core.utils import atomic_write_text

target = Path(sys.argv[1])
payload = "A" * 4096

# POSIX lets write(2) succeed with a partial count.  A real RLIMIT_FSIZE
# is the portable way to provoke one: with SIGXFSZ ignored the kernel
# writes up to the limit and reports how far it got instead of killing
# the process.
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (1024, 1024))
try:
    atomic_write_text(target, payload)
except OSError as e:
    print(f"RAISED {type(e).__name__}")
else:
    print("PUBLISHED")
"""


@posix_only("RLIMIT_FSIZE / SIGXFSZ short-write provocation")
def test_a_short_write_never_publishes_truncated_content(tmp_path: Path) -> None:
    """F6: a partial ``write(2)`` must fail loudly, not publish a stub.

    ``os.write`` may return fewer bytes than it was given.  Ignoring
    that count and then ``os.replace``-ing the staged file turns a
    transient quota/limit/signal condition into a *permanently*
    truncated trajectory that looks perfectly intact — the very damage
    the atomic write exists to prevent.

    The limit is applied in a real child process because it is
    process-wide and irreversible once lowered.
    """
    probe = tmp_path / "probe.py"
    probe.write_text(_SHORT_WRITE_PROBE, encoding="utf-8")
    target = tmp_path / "trajectory.yaml"
    atomic_write_text(target, "first: complete\n")

    result = subprocess.run(
        [sys.executable, str(probe), str(target)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )

    assert result.stdout.strip().startswith("RAISED"), (
        f"a short write was reported as success: {result.stdout!r}"
    )
    assert target.read_text(encoding="utf-8") == "first: complete\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["probe.py", "trajectory.yaml"]


@posix_only("0o600 mode bits; Windows chmod only toggles read-only")
def test_atomic_write_applies_the_requested_mode(tmp_path: Path) -> None:
    """F6: the secure variant used for shell RC files keeps 0600."""
    target = tmp_path / "rc"
    atomic_write_text(target, "export X=1\n", mode=0o600)

    assert target.read_text(encoding="utf-8") == "export X=1\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_chmod_failure_does_not_break_the_write(tmp_path: Path) -> None:
    """F6: an unchmod-able path degrades instead of raising.

    Some filesystems (and Windows) refuse or ignore permission changes;
    that must never turn a successful write into an exception.
    """
    _try_chmod(str(tmp_path / "does-not-exist"), 0o600)


def test_a_reader_never_sees_a_partial_trajectory(artifact_dir: Path) -> None:
    """F6: concurrent trajectory reads must never observe a torn document.

    ``KISSAgent.run`` saves from a ``finally`` on every run while the
    server serves the very same file to the trajectory visualizer.
    """
    agent = _large_agent(messages=900)
    path = agent.get_trajectory_path()
    agent._save()
    assert path.stat().st_size > 200_000, "trajectory too small to tear"

    stop = threading.Event()
    bad: list[str] = []

    def reader() -> None:
        while not stop.is_set():
            time.sleep(HOT_READER_PAUSE)
            try:
                # On Windows a plain open racing os.replace is denied for a
                # few ms; the helper waits that out (a torn read would not).
                raw = read_bytes_waiting_for_writer(path).decode("utf-8")
            except FileNotFoundError:
                bad.append("trajectory disappeared")
                continue
            if not raw:
                bad.append("empty document")
            elif _TRAILING_KEY not in raw:
                bad.append(f"truncated document ({len(raw)} bytes)")

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        for _ in range(15):
            agent._save()
    finally:
        stop.set()
        thread.join(timeout=60)

    assert not bad, bad[:3]
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["name"] == "trajectory writer"


def test_concurrent_saves_leave_one_complete_trajectory(artifact_dir: Path) -> None:
    """F6: two agent threads saving at once must not interleave their bytes."""
    agents = [_large_agent(messages=300) for _ in range(2)]
    for agent in agents:
        agent.model_name = f"model-{agent.id}"

    def save_repeatedly(agent: Base) -> None:
        for _ in range(10):
            agent._save()

    threads = [threading.Thread(target=save_repeatedly, args=(a,)) for a in agents]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
        assert not thread.is_alive()

    for agent in agents:
        loaded = yaml.safe_load(agent.get_trajectory_path().read_text(encoding="utf-8"))
        assert loaded["model"] == f"model-{agent.id}"
        assert len(loaded["messages"]) == 300


_UNSCOPED_RUN_SCRIPT = """
import json
import os
import sys
from pathlib import Path

import yaml

import kiss.core.config as config_module
from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve

# A project root of this run's own: the checkout's jobs directory is that of
# every test process running beside this one, and their job directories
# appear in it at any moment.
config_module._PROJECT_DIR = Path(sys.argv[1])
with serve([finish_body("<p>ok</p>", prompt_tokens=500)]) as (url, requests):
    agent = RelentlessAgent("unscoped run")
    result = agent.run(
        prompt_template="Say ok.", model_name=MODEL, max_steps=2, max_budget=1.0,
        model_config={"base_url": url, "api_key": "local"}, verbose=False,
    )
print(json.dumps({
    "success": yaml.safe_load(result)["success"],
    "requests": len(requests),
    "artifact_dir": config_module._artifact_dir,
    "work_dir": agent.work_dir,
    "kiss_tmp": str(kiss_tmp_dir()),
    "pid": os.getpid(),
}))
"""


def test_a_run_outside_every_scope_writes_nothing_under_the_artifacts_dir(tmp_path: Path) -> None:
    """A run nobody asked trajectories of writes no file and makes no job directory.

    A real :class:`RelentlessAgent` run with no ``work_dir`` against a
    local model, in a fresh interpreter so the process-wide artifact
    directory starts unset, under a project root of its own (*tmp_path*):
    the run finishes, the artifact directory is never chosen (choosing it
    creates ``.kiss.artifacts/jobs/job_*``), no artifacts directory
    appears, and the run worked in the per-process default work dir of
    the agents' temp directory.
    """
    completed = subprocess.run(
        [sys.executable, "-c", _UNSCOPED_RUN_SCRIPT, str(tmp_path)],
        capture_output=True, text=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["success"] is True and report["requests"] >= 1
    assert report["artifact_dir"] is None
    assert not (tmp_path / config_module._ARTIFACTS_DIR_NAME).exists()
    work_dir = Path(report["work_dir"])
    assert work_dir.name == "kiss_workdir" and work_dir.is_dir()
    assert work_dir.parent.parent == Path(report["kiss_tmp"]).resolve()
    assert work_dir.parent.name.startswith(f"workdir-{report['pid']}-")
    assert config_module._ARTIFACTS_DIR_NAME not in work_dir.parts


def test_rmtree_force_removes_read_only_trees_and_tolerates_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A git-style tree (read-only objects, and on POSIX a read-only directory) goes away.

    Plain ``shutil.rmtree`` stops at a read-only file on Windows and at a
    directory without the write bit on POSIX; removing a missing tree is
    not an error.
    """
    tree = tmp_path / "clone"
    objects = tree / ".git" / "objects"
    objects.mkdir(parents=True)
    blob = objects / "ab"
    blob.write_text("x")
    blob.chmod(stat.S_IREAD)
    locked = tree / "locked"
    locked.mkdir()
    (locked / "inner").write_text("y")
    for name in ("kept", "sealed"):
        (tree / name / "inner").mkdir(parents=True)
    if not IS_WINDOWS and not is_root():
        objects.chmod(stat.S_IREAD | stat.S_IEXEC)  # no write bit: unlink of ``ab`` is denied
        locked.chmod(0)  # cannot even be opened: removed as a tree of its own after chmod
        (tree / "kept").chmod(stat.S_IREAD | stat.S_IEXEC)  # the rmdir of its folder is denied
        (tree / "sealed").chmod(stat.S_IREAD)  # listed, not entered: its folder does not open
        with pytest.raises(PermissionError):
            shutil.rmtree(tree)
        tree.chmod(0)  # nor can the tree's own folder be opened
    rmtree_force(tree)
    assert not tree.exists()
    rmtree_force(tree)  # already gone
    rmtree_force(tree / "inner")  # and so is the folder it would lie in
    (tmp_path / "bare" / "inner").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    rmtree_force("bare")  # a name alone is one of the folder the process is in
    assert not (tmp_path / "bare").exists()
    # A path that ends in ``.`` or ``..`` is refused on every system before anything
    # is removed, in that system's separators and with one after it too.
    (tmp_path / "dotted" / "inner").mkdir(parents=True)
    inner = f"dotted{os.sep}inner"
    for spelling in (f"dotted{os.sep}.", f"{inner}{os.sep}..", f"{inner}{os.sep}.{os.sep}", "."):
        with pytest.raises(OSError) as refused:
            rmtree_force(spelling)
        assert refused.value.errno == errno.EINVAL, spelling
        assert (tmp_path / "dotted" / "inner").is_dir(), spelling
    # Not covered, as not reproducible as this user without a test double: on
    # Windows the "one retry per path" guard of the hook, a file system whose
    # listing does not tell a folder from a file and whose entry cannot be asked
    # either, and a Linux without ``/proc``.  Nor, on Linux, the bits given to a
    # folder by its name (``_open_up``, for a ``chmod`` that can leave a link
    # alone: ``os.chmod in os.supports_follow_symlinks``, which Linux does not
    # have): a Mac takes that branch where Linux takes the one through ``/proc``,
    # for ``locked`` and the tree above and for the folder that cannot be opened of
    # ``test_rmtree_force_does_nothing_through_a_link_put_on_its_way``.


@posix_only("directory write bits deny the unlink of a link only on POSIX")
@pytest.mark.skipif(is_root(), reason="root is never denied the unlink")
def test_rmtree_force_unlinks_links_without_following_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A symlink in a read-only directory is unlinked, not followed: its
    target outside the tree keeps its mode, and a dangling link (whose
    referent cannot be chmod'ed at all) is removed too, so the tree goes.

    A link is not followed to the tree either, however the path is spelled:
    ``link/.`` emptied the directory behind the link, and ``link/..`` the
    one that directory lies in."""
    outside = tmp_path / "outside.txt"
    outside.write_text("keep")
    outside.chmod(0o640)
    tree = tmp_path / "tree"
    for name, target in (("a", outside), ("b", tmp_path / "missing")):
        folder = tree / name
        folder.mkdir(parents=True)
        (folder / "link").symlink_to(target)
        folder.chmod(stat.S_IREAD | stat.S_IEXEC)  # no write bit: the unlink is denied
    try:
        rmtree_force(tree)
    finally:
        for folder in tree.glob("*") if tree.exists() else ():
            folder.chmod(stat.S_IRWXU)
    assert not tree.exists()
    assert outside.read_text() == "keep"
    assert stat.S_IMODE(outside.stat().st_mode) == 0o640
    # A link where the tree itself should be is no tree, with a slash after its name
    # too (``link/`` is, to every system call, the directory behind the link).
    behind = tmp_path / "behind"
    behind.mkdir()
    (behind / "file").write_text("keep")
    (tmp_path / "link").symlink_to(behind)
    before = _snapshot(tmp_path)
    for spelling in (f"{tmp_path}/link", f"{tmp_path}/link/", f"{tmp_path}/link//"):
        with pytest.raises(OSError):
            rmtree_force(spelling)
        assert _snapshot(tmp_path) == before, spelling
    # A path that ends in ``.`` or ``..`` is refused as it is, whatever stands before
    # that: the name is looked up inside it, which is the directory behind a link.
    monkeypatch.chdir(tmp_path)
    dotted = (f"{tmp_path}/link/.", f"{tmp_path}/link/./", f"{tmp_path}/link/..", "./link/.")
    for spelling in dotted:
        with pytest.raises(OSError) as refused:
            rmtree_force(spelling)
        assert _snapshot(tmp_path) == before, spelling
        assert refused.value.errno == errno.EINVAL, spelling
    assert (tmp_path / "link").is_symlink()
    rmtree_force("")  # names nothing, and never the file system's root


_SWAPPED_REMOVAL_SCRIPT = """
import os
import shutil
import sys

from kiss.core.utils import rmtree_force

tree, event, name, folder, aside, elsewhere = sys.argv[1:]
swapped = []
retaken = []


def swap(heard, args):
    if swapped and not retaken and heard == "os.rmdir" and not os.path.lexists(tree):
        if os.path.basename(args[0]) == os.path.basename(tree):
            retaken.append(heard)
            os.mkdir(tree)
    if swapped or heard != event or not isinstance(args[0], str):
        return
    if os.path.basename(os.path.realpath(args[0])) == name:
        swapped.append(heard)
        if elsewhere:
            os.rename(folder, aside)
            os.symlink(elsewhere, folder)
        else:
            shutil.rmtree(folder)


sys.addaudithook(swap)
try:
    rmtree_force(tree)
    print("removed")
except OSError as error:
    print("refused", type(error).__name__)
print("swapped" if swapped else "not swapped")
if retaken:
    print("the folder that took the name was", "left" if os.path.isdir(tree) else "removed")
"""
"""A program that removes *tree* and says how it went, with a swap made meanwhile.

The first time the removal is about to do *event* (an audit event of
the interpreter, raised before the call it announces) to what *name*
names, *folder* is moved to *aside* and a link to *elsewhere* is put in
its place: what a second program that writes the tree can do, at the
one moment that counts.  Without an *elsewhere*, *folder* is removed
then, as by a second remover.

After that, the first time the removal is about to remove a directory
under the name of *tree* while nothing has that name, a folder is made
there: a third program's, which the removal never opened.  A last line
then says what became of that folder.
"""


def _snapshot(folder: Path) -> list[tuple[str, str, str]]:
    """What is in *folder*, itself included: each path, its mode bits and a file's text."""
    return [
        (
            str(path.relative_to(folder)),
            oct(stat.S_IMODE(path.stat().st_mode)),
            path.read_text() if path.is_file() else "",
        )
        for path in sorted((folder, *folder.rglob("*")))
    ]


@posix_only("the bits of a folder refuse a removal only on POSIX, and Windows has no links to make")
@pytest.mark.skipif(is_root(), reason="root is never refused a removal")
@pytest.mark.parametrize(
    ("mode", "event", "name", "swapped", "ends"),
    [
        (0o555, "os.remove", "secret.key", "tree/outer", "refused"),
        (0, "os.chmod", "held", "tree/outer", "refused"),
        (0o755, "os.remove", "secret.key", "tree", "refused"),
        (0o755, "os.remove", "secret.key", "", "removed"),
    ],
    ids=[
        "a file of a read-only folder", "a folder that cannot be opened",
        "the tree's own name", "the folder the tree lies in",
    ],
)
def test_rmtree_force_does_nothing_through_a_link_put_on_its_way(
    tmp_path: Path, mode: int, event: str, name: str, swapped: str, ends: str
) -> None:
    """A folder swapped for a link while its tree is removed leads the removal nowhere else.

    The tree is one that a second program can write, a guest's scratch
    folder that the daemon removes.  That program makes a folder
    read-only, or takes every bit off it, so that the removal has to
    give the bits back, and puts a link to a folder elsewhere on the way
    once the removal is inside.  Whatever gave the bits back or deleted
    by the path then did it elsewhere: that folder got ``u+rwx`` and
    lost the files that have the names of the tree's, and a tree behind
    such a link was deleted whole.  With the link in the place of the
    folder the tree itself lies in, the folder of that name elsewhere
    was removed in the end.

    Now nothing elsewhere changes and the removal goes on in the folders
    it had opened, wherever they were moved to: what was moved aside is
    left empty.  It ends with an error where the link stands in the
    tree or in its place (the link is what is left), and with the whole
    tree removed where the link stands for the folder the tree lies in.
    """
    home, elsewhere, aside = tmp_path / "home", tmp_path / "elsewhere", tmp_path / "aside"
    held = home / "tree" / "outer" / "held"
    held.mkdir(parents=True)
    (held / "secret.key").write_text("of the tree")
    for folder in (elsewhere / "held", elsewhere / "tree"):
        folder.mkdir(parents=True)
        folder.chmod(0o750)
    (elsewhere / "held" / "secret.key").write_text("keep")
    before = _snapshot(elsewhere)
    kept = os.open(held, os.O_RDONLY)  # gives the folder its bits back wherever it is by then
    os.fchmod(kept, mode)
    try:
        done = subprocess.run(
            [
                sys.executable, "-c", _SWAPPED_REMOVAL_SCRIPT, str(home / "tree"), event, name,
                str(home / swapped), str(aside), str(elsewhere),
            ],
            capture_output=True, text=True, check=True, timeout=180,
        )
    finally:
        os.fchmod(kept, 0o755)
        os.close(kept)
    assert _snapshot(elsewhere) == before
    said, hook = done.stdout.splitlines()
    assert (said.split()[0], hook) == (ends, "swapped")
    assert (home / swapped).is_symlink()
    assert list(aside.iterdir()) == []


@posix_only("Windows removes by paths: what is gone there is shutil.rmtree's to pass over")
def test_rmtree_force_passes_over_what_another_remover_took_first(tmp_path: Path) -> None:
    """What is gone when its turn comes is no error: a file, a folder not yet opened, the tree.

    A tree that is gone at the last look is asked nothing more: the removal
    of its name was still asked for then, and took the empty folder that
    another program had made under that name meanwhile.
    """
    tree = tmp_path / "tree"
    (tree / "folder").mkdir(parents=True)
    for name in ("first.txt", "folder/inner.txt"):
        (tree / name).write_text("x")
    done = subprocess.run(
        [
            sys.executable, "-c", _SWAPPED_REMOVAL_SCRIPT,
            str(tree), "os.remove", "first.txt", str(tree), "", "",
        ],
        capture_output=True, text=True, check=True, timeout=180,
    )
    # No third line: no removal was asked of the tree's name once nothing had it.
    assert done.stdout.splitlines() == ["removed", "swapped"]
    assert not tree.exists()


_DEEP_REMOVAL_SCRIPT = """
import errno
import os
import resource
import sys

from kiss.core.utils import rmtree_force

soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
before = len(os.listdir("/dev/fd"))
resource.setrlimit(resource.RLIMIT_NOFILE, (before + 8, hard))
try:
    rmtree_force(sys.argv[1])
    print("removed")
except OSError as error:
    print("refused", errno.errorcode[error.errno])
print(len(os.listdir("/dev/fd")) - before, "left open")
resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
rmtree_force(sys.argv[1])
print("there" if os.path.exists(sys.argv[1]) else "gone")
"""
"""Removes a tree with eight descriptors to spare, then with the ones the process had."""


@posix_only("a directory has a descriptor only on POSIX")
def test_rmtree_force_that_ends_with_an_error_leaves_no_directory_open(tmp_path: Path) -> None:
    """A removal that cannot go on closes the directories it had opened.

    One directory per level of the tree is open at a time.  Both halves
    of this tree are deeper than the descriptors the process may have:
    the removal ends inside the half it took first, with that half's
    directories open and the other half still to come.
    """
    tree = tmp_path / "tree"
    for half in ("p", "q"):
        (tree / half).joinpath(*["d"] * 12).mkdir(parents=True)
    done = subprocess.run(
        [sys.executable, "-c", _DEEP_REMOVAL_SCRIPT, str(tree)],
        capture_output=True, text=True, check=True, timeout=180,
    )
    assert done.stdout.splitlines() == ["refused EMFILE", "0 left open", "gone"]


def test_rmtree_force_reports_other_failures(tmp_path: Path) -> None:
    """A path that is a plain file is not a tree: the error propagates unchanged."""
    plain = tmp_path / "plain.txt"
    plain.write_text("x")
    with pytest.raises(NotADirectoryError) as refused:
        rmtree_force(plain)
    assert plain.exists()
    if os.path.isdir("/proc/self/fdinfo"):  # Linux: each entry is reached by its name there
        assert refused.value.filename == str(plain)  # and the error still gives its path
        # A tree that nobody can change, the kernel's list of this process's open files:
        # its bits cannot be given, and the refusal comes back with the entry's path.
        with pytest.raises(PermissionError) as denied:
            rmtree_force("/proc/self/fdinfo")
        assert os.path.dirname(denied.value.filename) == "/proc/self/fdinfo"
