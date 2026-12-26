# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A sub-agent leaves nothing behind: no process, no temp file, nothing in the work tree.

A sub-agent (``_subagent_info`` set, as the daemon does for every
``run_agent`` / ``run_parallel`` child) gets a private folder in the
agents' temp directory.  The folder is its scratch dir, holds its job
logs and spilled tool output, and is the temp directory of every command
its tools start; when the run ends, however it ends, its background jobs
and every process still carrying the folder in its environment are
killed and the folder is deleted.  A top-level task keeps its scratch dir
(the agents' temp directory, or its folder there) and its jobs.

Real agents against the scripted local model server, real processes,
real containers.

Not reached here, because no test double stands in for them: the sweep
giving up at its deadline (it needs a process ``SIGKILL`` cannot end);
its use of the ``ps`` listing where there is no ``/proc`` (macOS, BSD;
the listing itself, of the table and of one process, is read by the
sweep test, with the ``ps`` of this system: FreeBSD's, which prints the
environment before the command, and a line of ``ps`` that does not
begin with a pid are not); a process that ends between
the moment the sweep opens it and the moment it reads or signals it; a
Stop that lands in the two statements that note an earlier Stop of the
clean-up.  The sweep without a pidfd is reached, in a child process (a
seccomp filter cannot be taken off the test process again), so a
coverage run of the tests does not count its lines.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

import docker
import pytest
import yaml
from docker.errors import NotFound

from kiss.agents.sorcar.chrome_bridge import CONFIG_FILE_NAME, ChromeBridge, extension_dir
from kiss.agents.sorcar.container_jobs import GONE_STATUS, JOBS_DIR, ContainerJobs
from kiss.agents.sorcar.docker_manager import (
    _KILL_WAIT_S,
    _SWEEP_TIMEOUT_S,
    OWNER_LABEL,
    DockerManager,
    kill_tagged_tree_script,
    owner_label_value,
    remove_private_dir_script,
)
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.core.processes import (
    _SWEEP_SECONDS,
    _env_marked_pids,
    _env_marked_pids_ps,
    kill_env_marked,
    waitid_exited,
)
from kiss.core.tool_interrupt import inject_async_exception
from kiss.core.utils import rmtree_force
from kiss.tests.agents.sorcar.docker_test_containers import IMAGE, is_docker_available
from kiss.tests.agents.sorcar.local_model_server import (
    MODEL,
    ScriptedHandler,
    finish_body,
    serve,
    tool_call_body,
)
from kiss.tests.agents.sorcar.test_chrome_bridge import _TINY_PNG_B64, ExtensionPeer
from kiss.tests.conftest import posix_only
from kiss.tests.core.test_signal_unreaped_child import pidfds_left_by_a_stop
from kiss.tests.lock_injection import stop_as_it_takes_its_lock

pytestmark = posix_only("process groups, bash and /proc or ps")

SUB_AGENT = {"parent_task_id": "parent-task", "parent_tab_id": "", "reviewer": False,
             "side_channel": False}
#: A command that runs until it is killed (the Bash tool refuses a long ``sleep``).
FOREVER = "tail -f /dev/null"
#: The same for host process-table tests.  Apple's platform binaries hide their
#: environment from ``ps eww``, so the macOS fallback can inspect this interpreter.
HOST_FOREVER = (
    f"{shlex.quote(sys.executable)} -c "
    f"{shlex.quote('import time; time.sleep(600)')}"
)
#: Fork a process into a session of its own, out of its command's process group.
#: ``setsid(1)`` is not installed on stock macOS; ``os.setsid`` is POSIX itself.
_ESCAPE_SCRIPT = """
import os
import sys

pid = os.fork()
if pid == 0:
    os.setsid()
    null = os.open(os.devnull, os.O_RDWR)
    for descriptor in (0, 1, 2):
        os.dup2(null, descriptor)
    os.execl(sys.executable, sys.executable, "-c", "import time; time.sleep(600)")
print(pid)
"""
ESCAPE = (
    f"{shlex.quote(sys.executable)} -c {shlex.quote(_ESCAPE_SCRIPT)} > escaped.pid"
)
#: The Linux test container has ``setsid(1)`` but not the host interpreter path.
CONTAINER_ESCAPE = f"setsid nohup {FOREVER} > /dev/null 2>&1 & echo $! > escaped.pid"
#: Run as pid 1 of a pid namespace of its own, where the next pid can be chosen
#: (``ns_last_pid``): a marked process ends and a stranger takes its pid while the sweep
#: is still reading the process table.  With ``no-pidfd`` as its argument a seccomp filter
#: first refuses ``pidfd_open`` (system call 434) with ``ENOSYS``, as a kernel older than
#: the call or a sandbox does.  Prints whether a pidfd could be opened, whether the
#: stranger got the pid, and the stranger's exit status (``None``: it runs).
PID_REUSE = """
import ctypes, json, os, struct, subprocess, sys, threading
from kiss.core.processes import kill_env_marked

if sys.argv[1] == "no-pidfd":
    code = b"".join(struct.pack("HBBI", *instruction) for instruction in (
        (0x20, 0, 0, 0), (0x15, 0, 1, 434), (0x06, 0, 0, 0x00050000 | 38),
        (0x06, 0, 0, 0x7FFF0000)))
    filter_ = ctypes.create_string_buffer(code)
    program = ctypes.create_string_buffer(struct.pack("HP", 4, ctypes.addressof(filter_)))
    libc = ctypes.CDLL(None, use_errno=True)
    assert libc.prctl(38, 1, 0, 0, 0) == 0 and libc.prctl(22, 2, program) == 0
try:
    os.close(os.pidfd_open(os.getpid()))
    pidfd = True
except OSError:
    pidfd = False
forever = ["tail", "-f", "/dev/null"]
marked = subprocess.Popen(forever, env={"KISS_SUBAGENT_DIR": "/kiss-sub-a"})
pad = {f"PAD{i}": "x" * 120_000 for i in range(8)}  # 1 MB each: the reading lasts
slow = [subprocess.Popen(forever, env=pad) for _ in range(150)]
sweep = threading.Thread(target=kill_env_marked, args=("KISS_SUBAGENT_DIR=/kiss-sub-a",))
sweep.start()
try:
    marked.wait(timeout=0.03)  # the sweep kills it as soon as it has read it ...
except subprocess.TimeoutExpired:
    marked.kill()  # ... or it ends by itself while the sweep reads on
    marked.wait()
with open("/proc/sys/kernel/ns_last_pid", "w") as last:
    last.write(str(marked.pid - 1))
stranger = subprocess.Popen(forever, env={})
sweep.join()
print(json.dumps({"pidfd": pidfd, "reused": stranger.pid == marked.pid,
                  "stranger": stranger.poll()}))
for process in [*slow, stranger]:
    process.kill()
"""


def _scratch_dir(request: dict[str, Any]) -> str:
    """The ``Scratch dir`` a run's system prompt names (``""`` for a request without one)."""
    system = next((str(m["content"]) for m in request["messages"] if m["role"] == "system"), "")
    return system.partition("- Scratch dir: ")[2].partition("\n")[0]


class ScratchHandler(ScriptedHandler):
    """Scripted answers in which ``@SCRATCH@`` stands for the run's scratch dir.

    A model names the directory its system prompt gives it; the script
    cannot know a sub-agent's folder beforehand, so the server reads it
    from the request it answers.
    """

    def do_POST(self) -> None:  # noqa: N802
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cls = type(self)
        with cls.lock:
            cls.requests.append(request)
            body = cls.script[min(len(cls.requests), len(cls.script)) - 1]
            body = body.replace(b'"call_1"', f'"call_{len(cls.requests)}"'.encode())
        body = body.replace(b"@SCRATCH@", _scratch_dir(request).encode())
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _bash(command: str, **arguments: Any) -> bytes:
    """A scripted ``Bash`` call."""
    return tool_call_body("Bash", {"command": command, "description": "d", **arguments}, 1000)


def _run(agent: SorcarAgent, work_dir: Path, script: list[bytes], requests: list[dict],
         web_tools: bool = False, **run_kwargs: Any) -> dict[str, Any]:
    """Run *agent* in *work_dir* against *script*; *requests* receives the model's requests."""
    with serve(script, ScratchHandler) as (url, served):
        try:
            result = agent.run(
                prompt_template="Do the work.", model_name=MODEL, work_dir=str(work_dir),
                max_steps=12, max_budget=1.0, model_config={"base_url": url, "api_key": "local"},
                use_memory=False, verbose=False, web_tools=web_tools, **run_kwargs,
            )
        finally:
            requests.extend(served)
    loaded: dict[str, Any] = yaml.safe_load(result)
    return loaded


def _run_recording(agent: SorcarAgent, work_dir: Path, script: list[bytes],
                   raised: list[BaseException]) -> None:
    """Thread body: run *agent* against *script* and record in *raised* what the run raised."""
    try:
        _run(agent, work_dir, script, [])
    except BaseException as exc:  # noqa: BLE001 — the Stop, kept for the assertion
        raised.append(exc)


def _sub_agent(name: str) -> SorcarAgent:
    """An agent marked as the daemon marks a ``run_agent`` child."""
    agent = SorcarAgent(name)
    agent._subagent_info = dict(SUB_AGENT)
    return agent


def _tool_results(request: dict[str, Any]) -> list[str]:
    """The tool results the model saw in *request*, in order."""
    return [str(m.get("content", "")) for m in request["messages"] if m.get("role") == "tool"]


def _pid_from(path: Path, within: float = 10.0) -> int:
    """The pid a command wrote into *path*, waiting up to *within* seconds for it."""
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        text = path.read_text() if path.exists() else ""
        if text.strip():
            return int(text)
        time.sleep(0.02)
    raise AssertionError(f"no pid written to {path}")


def _running(pid: int) -> bool:
    """Whether process *pid* still runs (a zombie waiting for its parent does not)."""
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True,
                           text=True, check=False, timeout=10).stdout.strip()
    return bool(state) and not state.startswith("Z")


def _gone(pid: int, within: float = 5.0) -> bool:
    """Whether process *pid* is gone within *within* seconds."""
    deadline = time.monotonic() + within
    while _running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    return not _running(pid)


def _start_container(**options: Any) -> Any:
    """Start a container of :data:`IMAGE`; skip without a daemon.

    Unless *options* say otherwise it sleeps under an init that reaps orphans.
    """
    if not is_docker_available():
        pytest.skip("needs a Docker daemon")
    return docker.from_env().containers.run(
        IMAGE, detach=True, working_dir="/w", labels={OWNER_LABEL: owner_label_value()},
        **{"command": ["sleep", "600"], "init": True, **options},
    )


@pytest.fixture
def container() -> Iterator[Any]:
    """A running container of the test's own."""
    made = _start_container()
    try:
        yield made
    finally:
        with contextlib.suppress(NotFound):  # a timed-out _exec removed it
            made.remove(force=True)


#: Seconds the host waits for a command of :func:`_exec`: its waits for a process to get
#: going are bounded by it.
_SH_TIMEOUT_S = 60


def _exec_into(container: Any, command: str, answers: list[Any]) -> None:
    """Append to *answers* the ``exec_run`` result of *command* in *container*, or its error."""
    try:
        answers.append(container.exec_run(["/bin/sh", "-c", command]))
    except Exception as error:  # re-raised by the waiting test
        answers.append(error)


def _exec(container: Any, command: str) -> tuple[int, str]:
    """Run *command* by ``sh`` in *container*, outside any sub-agent's name.

    docker-py reads an exec's stream with no deadline, and a frozen container cannot end
    its own commands, so the host waits :data:`_SH_TIMEOUT_S` seconds for the answer; then
    it removes the container, which ends the stream, and fails the test.

    Returns:
        The exit status and the output, stripped.
    """
    answers: list[Any] = []
    # A daemon thread, abandoned at the timeout: an executor's worker is joined at
    # interpreter exit, and a stream that removing the container does not end would hang it.
    reader = threading.Thread(
        target=_exec_into, args=(container, command, answers), daemon=True,
    )
    reader.start()
    reader.join(_SH_TIMEOUT_S)
    if not answers:
        with contextlib.suppress(Exception):
            container.remove(force=True)
        pytest.fail(f"no answer from the container in {_SH_TIMEOUT_S} s: {command}")
    result = answers[0]
    if isinstance(result, BaseException):
        raise result
    output: bytes = result.output
    return result.exit_code, output.decode().strip()


def _sh(container: Any, command: str) -> str:
    """The output of :func:`_exec` of *command* (an ``ls`` or ``grep`` of nothing exits 1)."""
    return _exec(container, command)[1]


def _alive_in(container: Any, pids: list[str]) -> list[str]:
    """Those of *pids* that are running processes in *container* (a zombie has no command line)."""
    return _sh(container, f"for p in {' '.join(pids)}; do tr -d '\\0' 2>/dev/null "
               "< /proc/$p/cmdline | grep -q . && echo $p; done; true").split()


def test_sub_agent_leaves_no_process_no_temp_file_and_nothing_in_the_work_tree(
    tmp_path: Path,
) -> None:
    """Every command runs in the private folder's name; the end takes all of it away.

    The folder holds a FIFO, a socket, a nested git repository and a
    read-only directory by then, a background job is running and one
    process has left its command's group.  The scratch rules hold for the
    folder: an existing file in it is overwritten with no ``Read`` first,
    by ``Write`` and by a here-document (made as a ``Write``); outside a
    scratch dir the first is an error and the second is refused.  The
    work dir is a git repository: a ``Write`` into the folder needs no
    worktree.
    """
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    for git in (["init", "-q"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                                 "--allow-empty", "-m", "init"]):
        subprocess.run(["git", *git], cwd=work_dir, check=True, timeout=60)
    clutter = (
        'mkfifo "$TMPDIR/fifo" && git init -q "$TMPDIR/repo" && mkdir -p "$TMPDIR/ro/d" '
        '&& touch "$TMPDIR/ro/d/f" && chmod -R a-w "$TMPDIR/ro" && '
        f"{shlex.quote(sys.executable)} -c \"import os, socket; "
        "socket.socket(socket.AF_UNIX).bind(os.environ['TMPDIR'] + '/sock')\""
    )
    script = [
        _bash(f'echo "$TMPDIR|$TMP|$TEMP|$KISS_SUBAGENT_DIR" > env.txt; {clutter}; {ESCAPE}'),
        _bash(f"echo $$ > job.pid; exec {FOREVER}", background=True),
        _bash("seq 1 60000", max_output_chars=2000),
        tool_call_body("run_commands_parallel", {
            "commands": json.dumps(['echo "$KISS_SUBAGENT_DIR" > parallel.txt; seq 1 60000']),
            "description": "d", "max_output_chars": 200000}, 1000),
        _bash("echo old > @SCRATCH@notes.md"),
        tool_call_body("Write", {"file_path": "@SCRATCH@notes.md", "content": "new\n"}, 1000),
        _bash("cat > @SCRATCH@notes.md <<'EOF'\nnewer\nEOF\ncp @SCRATCH@notes.md notes_copy.txt"),
        finish_body("<p>done</p>", prompt_tokens=1000),
    ]
    requests: list[dict] = []
    result = _run(_sub_agent("sub-cleanup"), work_dir, script, requests)
    assert result["success"] is True and len(requests) == len(script)

    scratch = _scratch_dir(requests[0])
    folder = Path(scratch)
    assert scratch.endswith("/") and folder.name.startswith("kiss-sub-")
    assert folder.parent == kiss_tmp_dir()
    assert (work_dir / "env.txt").read_text().strip() == "|".join([str(folder)] * 4)
    assert (work_dir / "parallel.txt").read_text().strip() == str(folder)
    # the job's log and the spilled output were in the folder, as the model was told
    assert f"{folder}/bash_jobs/" in _tool_results(requests[2])[-1]
    assert f"{folder}/tool-out/" in _tool_results(requests[3])[-1]
    parallel = _tool_results(requests[4])[-1]  # the report was over the ceiling: a digest
    assert f"{folder}/tool-out/" in parallel and "-parallel.txt" in parallel
    assert _tool_results(requests[6])[-1].startswith("Successfully wrote")
    heredoc = _tool_results(requests[7])[-1]
    assert heredoc.startswith("Applied as Write(") and "Successfully wrote" in heredoc
    assert (work_dir / "notes_copy.txt").read_text() == "newer\n"

    assert _gone(_pid_from(work_dir / "escaped.pid")) and _gone(_pid_from(work_dir / "job.pid"))
    assert not folder.exists()
    assert not (work_dir / "tmp").exists()


def test_top_level_task_keeps_its_scratch_dir_and_its_jobs(tmp_path: Path) -> None:
    """A top-level task: the agents' temp directory as scratch, the daemon's temp dir, jobs kept.

    With no task id the scratch dir is the agents' temp directory itself; the job's log
    stays in it after the run, and no ``tmp`` folder is made in the work dir.
    """
    script = [
        _bash('echo "${KISS_SUBAGENT_DIR-unset}|${TMPDIR-unset}" > env.txt'),
        _bash(f"echo $$ > job.pid; exec {FOREVER}", background=True),
        finish_body("<p>done</p>", prompt_tokens=1000),
    ]
    requests: list[dict] = []
    agent = SorcarAgent("top-level")
    try:
        result = _run(agent, tmp_path, script, requests)
        assert result["success"] is True
        assert _scratch_dir(requests[0]) == f"{kiss_tmp_dir().as_posix()}/"
        # what this process has itself (no mark, unless a sub-agent runs this test)
        assert (tmp_path / "env.txt").read_text().strip() == "|".join(
            os.environ.get(name, "unset") for name in ("KISS_SUBAGENT_DIR", "TMPDIR"))
        log = Path(_tool_results(requests[2])[-1].partition("Log: ")[2].partition("\n")[0])
        assert log.parent == kiss_tmp_dir() / "bash_jobs" and log.is_file()
        assert _running(_pid_from(tmp_path / "job.pid"))
        assert not (tmp_path / "tmp").exists()
    finally:
        for job in agent._background_jobs.values():
            job.kill.set()
            job.ended.result(timeout=10)


def test_a_stopped_sub_agent_is_cleaned_up_too(tmp_path: Path) -> None:
    """A Stop that lands in a running command still kills what escaped and deletes the folder."""
    script = [_bash(f'echo "$KISS_SUBAGENT_DIR" > folder.txt; {ESCAPE}'),
              _bash(f"echo $$ > foreground.pid; exec {FOREVER}")]
    raised: list[BaseException] = []
    worker = threading.Thread(
        target=_run_recording, args=(_sub_agent("sub-stopped"), tmp_path, script, raised),
        daemon=True,
    )
    worker.start()
    try:
        escaped = _pid_from(tmp_path / "escaped.pid")
        folder = Path((tmp_path / "folder.txt").read_text().strip())
        assert _running(escaped) and folder.is_dir()
        foreground = _pid_from(tmp_path / "foreground.pid")  # the second command is running
        assert worker.ident is not None
        inject_async_exception(worker.ident, KeyboardInterrupt)
        worker.join(timeout=60)
        assert not worker.is_alive()
        assert len(raised) == 1 and isinstance(raised[0], KeyboardInterrupt)
        assert _gone(foreground) and _gone(escaped) and not folder.exists()
    finally:
        if worker.is_alive() and worker.ident is not None:
            inject_async_exception(worker.ident, KeyboardInterrupt)
            worker.join(timeout=60)


class _StopsInTheCleanUp:
    """Stop *thread* as its sweep starts, and again as its deletion unlinks its first file.

    A ``sys.monitoring`` tool of its own: a profile function is removed by
    the first exception raised in it, and the run's first Stop can land
    there.  Each Stop is the product's injection into the thread itself,
    raised as the callback returns; ``stops`` counts them.
    """

    _TOOL = 3

    def __init__(self, thread: int) -> None:
        self.thread = thread
        self.stops = 0

    def __enter__(self) -> _StopsInTheCleanUp:
        events = sys.monitoring.events
        sys.monitoring.use_tool_id(self._TOOL, __name__)
        sys.monitoring.register_callback(self._TOOL, events.PY_START, self._on_start)
        sys.monitoring.register_callback(self._TOOL, events.CALL, self._on_call)
        sys.monitoring.set_local_events(self._TOOL, kill_env_marked.__code__, events.PY_START)
        sys.monitoring.set_events(self._TOOL, events.CALL)
        return self

    def __exit__(self, *exc: object) -> None:
        events = sys.monitoring.events
        sys.monitoring.set_events(self._TOOL, 0)
        sys.monitoring.set_local_events(self._TOOL, kill_env_marked.__code__, 0)
        sys.monitoring.register_callback(self._TOOL, events.PY_START, None)
        sys.monitoring.register_callback(self._TOOL, events.CALL, None)
        sys.monitoring.free_tool_id(self._TOOL)

    def _on_start(self, code: CodeType, offset: int) -> None:
        if self.stops == 0 and threading.get_ident() == self.thread:
            self.stops += 1
            inject_async_exception(self.thread, KeyboardInterrupt)

    def _on_call(self, code: CodeType, offset: int, called: object, arg0: object) -> object:
        if called is not os.unlink:
            # A call site of the deletion's own module stays watched: its helpers take
            # their step as an argument, so the site that opens a folder unlinks a file later.
            own = code.co_filename == rmtree_force.__code__.co_filename
            return None if own else sys.monitoring.DISABLE
        if self.stops != 1 or threading.get_ident() != self.thread:
            return None
        frame: FrameType | None = sys._getframe()
        while frame is not None and frame.f_code is not rmtree_force.__code__:
            frame = frame.f_back
        if frame is not None:
            self.stops += 1
            inject_async_exception(self.thread, KeyboardInterrupt)
        return None


def test_a_stop_repeated_during_the_clean_up_does_not_cut_it_short(tmp_path: Path) -> None:
    """The sweep and the deletion complete although a Stop lands in each of them.

    A task's Stop is injected again while its thread lives.  The first ends
    a running command; the second lands as the sweep starts, the third as
    the deletion of the folder unlinks its first file.
    """
    script = [
        _bash('echo "$KISS_SUBAGENT_DIR" > folder.txt; mkdir "$TMPDIR/big" && '
              f'(cd "$TMPDIR/big" && seq 1 100 | xargs touch); {ESCAPE}'),
        _bash(f"echo $$ > job.pid; exec {FOREVER}", background=True),
        _bash(f"echo $$ > foreground.pid; exec {FOREVER}"),
    ]
    agent = _sub_agent("sub-stopped-thrice")
    raised: list[BaseException] = []
    worker = threading.Thread(target=_run_recording, args=(agent, tmp_path, script, raised),
                              daemon=True)
    worker.start()
    assert worker.ident is not None
    try:
        foreground = _pid_from(tmp_path / "foreground.pid", within=60)  # the third command runs
        escaped, job_pid = _pid_from(tmp_path / "escaped.pid"), _pid_from(tmp_path / "job.pid")
        folder = Path((tmp_path / "folder.txt").read_text().strip())
        with _StopsInTheCleanUp(worker.ident) as stops:
            assert inject_async_exception(worker.ident, KeyboardInterrupt) == 1
            worker.join(timeout=60)
        assert not worker.is_alive()
        assert stops.stops == 2
        assert len(raised) == 1 and isinstance(raised[0], KeyboardInterrupt)
        assert _gone(foreground) and _gone(job_pid) and _gone(escaped)
        assert not folder.exists()
    finally:
        if worker.is_alive() and worker.ident is not None:
            inject_async_exception(worker.ident, KeyboardInterrupt)
            worker.join(timeout=60)
        for job in agent._background_jobs.values():
            job.process.kill()


def test_a_stop_raised_as_the_clean_up_asks_a_job_to_end_leaves_no_job_running(
    tmp_path: Path,
) -> None:
    """Every job's watcher is asked to end it, whatever Stop lands in the asking.

    A Stop raised where the first job's ``kill.set()`` had taken the event's
    lock left that lock held: the watcher, which polls the event, blocked on
    it for good, and the jobs after it were never asked.  The sweep that
    follows ends what carries the folder in its environment; these jobs
    scrubbed theirs (``env -i``), so only their watchers end them.  Each job
    writes its pid from inside the scrubbed environment, and the run
    finishes only once both have.
    """
    scrubbed = f"exec env -i sh -c {shlex.quote(f'echo $$ > {{}}.pid; exec {FOREVER}')}"
    script = [
        _bash(scrubbed.format("first"), background=True),
        _bash(scrubbed.format("second"), background=True),
        _bash("i=0; until [ -s first.pid ] && [ -s second.pid ]; do "
              "[ $i -lt 600 ] || exit 1; sleep 0.05; i=$((i+1)); done"),
        finish_body("<p>done</p>", prompt_tokens=1000),
    ]
    agent = _sub_agent("sub-stopped-at-kill")
    raised: list[BaseException] = []
    previous = sys.getprofile()
    sys.setprofile(stop_as_it_takes_its_lock(threading.Event.set, SorcarAgent._remove_private_dir))
    try:
        _run_recording(agent, tmp_path, script, raised)
    finally:
        sys.setprofile(previous)
    jobs = list(agent._background_jobs.values())
    try:
        pids = [_pid_from(tmp_path / name) for name in ("first.pid", "second.pid")]
        assert pids == [job.process.pid for job in jobs]
        assert [type(exc) for exc in raised] == [KeyboardInterrupt]
        assert all(map(_gone, pids)), "a job outlived the sub-agent"
    finally:
        for job in jobs:
            job.process.kill()


class _TakesTheName:
    """Profile hook around the call that makes a sub-agent's private folder.

    The first name *agent* publishes is taken before that call runs, as by another
    task that drew the same name.  *stop* says where a Stop is raised: ``"before"``
    the call, as it has ``"failed"`` on the taken name, or as the call that ``"made"``
    the folder under the next name returns, before the run could store a path returned
    to it.  With ``"unsearchable"`` there is no Stop: the temp dir cannot be searched
    while the first call runs, which then fails, and not with "exists".
    """

    def __init__(self, agent: SorcarAgent, stop: str) -> None:
        self.agent = agent
        self.stop = stop
        self.root = kiss_tmp_dir()
        self.taken: Path | None = None
        self.made: Path | None = None

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        path = self.agent._private_dir
        if frame.f_code is not SorcarAgent._make_private_dir.__code__ or not path:
            return
        if event == "c_call" and self.taken is None:
            self.taken = Path(path)
            (self.taken / "theirs").mkdir(parents=True)
            if self.stop == "unsearchable":
                os.chmod(self.root, 0)
            if self.stop == "before":
                raise KeyboardInterrupt
        elif event == "c_exception":
            os.chmod(self.root, 0o700)
            if self.stop == "failed":
                raise KeyboardInterrupt
        elif event == "c_return" and Path(path) != self.taken and os.path.isdir(path):
            self.made = Path(path)
            raise KeyboardInterrupt


@pytest.mark.parametrize(
    "stops", [("before",), ("failed",), ("made",), ("unsearchable",), ("made", "before")],
    ids="-".join,
)
def test_a_stop_as_the_folder_is_made_leaves_no_folder_and_a_taken_name_is_left_alone(
    tmp_path: Path, stops: tuple[str, ...],
) -> None:
    """The clean-up deletes the folder this run made, and no folder it did not make.

    A Stop raised as the ``mkdir`` returned found a folder nobody had the path of
    (``tempfile.mkdtemp`` had not returned it yet): it stayed for good.  A name that
    is taken is another task's folder: the run draws the next name, and its clean-up
    deletes its own folder only.  So it does when the ``mkdir`` fails otherwise than
    with "exists" (the temp dir cannot be searched), which fails the run, and when a
    Stop is raised before the ``mkdir`` of the taken name or as it failed (audit
    2026-11-21 S14-F3: the published name counted as the run's own, and the clean-up
    deleted the other task's folder with what was in it), in a later run of an agent
    that made a folder too.
    """
    if "unsearchable" in stops and os.geteuid() == 0:
        pytest.skip("root searches every directory")
    agent = _sub_agent("sub-stopped-at-mkdir")
    for stop in stops:
        hook = _TakesTheName(agent, stop)
        raised: list[BaseException] = []
        previous = sys.getprofile()
        sys.setprofile(hook)
        try:
            _run_recording(agent, tmp_path, [], raised)
        finally:
            sys.setprofile(previous)
            os.chmod(hook.root, 0o700)
        try:
            stopped = [] if stop == "unsearchable" else [KeyboardInterrupt]
            assert [type(exc) for exc in raised] == stopped
            assert agent._private_dir is None
            assert hook.taken is not None and (hook.taken / "theirs").is_dir()
            assert (stop == "made") == (hook.made is not None)
            assert hook.made is None or not hook.made.exists()
        finally:
            for folder in (hook.taken, hook.made):
                if folder is not None:
                    shutil.rmtree(folder, ignore_errors=True)


def test_a_folder_that_cannot_be_deleted_does_not_fail_the_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """The result stands and a warning is logged; nothing is deleted through a link."""
    kept = tmp_path / "kept"
    kept.mkdir()
    (kept / "file").write_text("x")
    script = [
        _bash(f'rm -rf "$TMPDIR" && ln -s {shlex.quote(str(kept))} "$TMPDIR"'),
        finish_body("<p>done</p>", prompt_tokens=1000),
    ]
    requests: list[dict] = []
    result = _run(_sub_agent("sub-link"), tmp_path, script, requests)
    folder = Path(_scratch_dir(requests[0]).rstrip("/"))
    try:
        assert result["success"] is True
        assert folder.is_symlink() and (kept / "file").read_text() == "x"
        assert f"Could not delete the sub-agent folder {folder}" in caplog.text
    finally:
        folder.unlink(missing_ok=True)


def test_sub_agent_in_a_container_is_cleaned_up_in_the_container(
    container: Any, tmp_path: Path,
) -> None:
    """Docker mode: the folder, the temp directory, the job files, the sweep are the container's."""
    attached = f"container:{container.id}"
    job = _bash(f"echo $$ > job.pid; exec {FOREVER}", background=True)
    done = finish_body("<p>done</p>", success=True, prompt_tokens=1000)
    requests: list[dict] = []
    result = _run(_sub_agent("docker-sub"), tmp_path, [
        _bash('echo "$TMPDIR|$TMP|$TEMP|$KISS_SUBAGENT_DIR" > env.txt; '
              f'mkdir -p "$TMPDIR/ro/d" && chmod -R a-w "$TMPDIR/ro"; '
              f'{CONTAINER_ESCAPE}'),
        job,
        done,
    ], requests, docker_image=attached)
    assert result["success"] is True
    folder = _scratch_dir(requests[0]).rstrip("/")
    assert re.fullmatch(r"/tmp/kiss-tmp/kiss-sub-[0-9a-f]{8}", folder)
    assert _sh(container, "cat env.txt") == "|".join([folder] * 4)
    # the job kept its files in the folder, none in the directory the container's tasks share
    assert f"; log: {folder}/kiss-jobs/" in _tool_results(requests[2])[-1]
    assert _sh(container, f"ls -d {JOBS_DIR} 2>/dev/null") == ""
    pids = _sh(container, "cat escaped.pid job.pid").split()
    assert len(pids) == 2
    # no process of the two is left, none carries the mark, no folder
    assert _alive_in(container, pids) == []
    assert _sh(container, f"ls -d {folder} 2>/dev/null") == ""
    assert _sh(container, "grep -l KISS_SUBAGENT_DIR /proc/[0-9]*/environ 2>/dev/null") == ""
    # a top-level task in the same container: the agents' temp directory of the container as
    # its scratch dir (the work tree is the caller's directory), no mark, and the shared
    # directory for its job's files, which stay
    top: list[dict] = []
    _run(SorcarAgent("docker-top"), tmp_path, [
        _bash('echo "${KISS_SUBAGENT_DIR-unset}|${TMPDIR-unset}" > top.txt'), job, done,
    ], top, docker_image=attached)
    assert _scratch_dir(top[0]) == "/tmp/kiss-tmp/"
    assert _sh(container, "cat top.txt") == "unset|unset"
    assert f"; log: {JOBS_DIR}/" in _tool_results(top[2])[-1]
    assert _sh(container, f"ls {JOBS_DIR}/*.log") != ""
    assert _alive_in(container, _sh(container, "cat job.pid").split()) != []
    # neither task made a tmp folder in the work dir, the host's or the container's
    assert not (tmp_path / "tmp").exists() and _sh(container, "ls -d tmp 2>/dev/null") == ""


def test_a_sub_agents_container_jobs_keep_their_files_in_its_folder(container: Any) -> None:
    """A job started or adopted in a sub-agent's name keeps its files in the sub-agent's folder.

    They leave with the folder.  A job another task started in the same
    container keeps its files in the shared directory and runs on.
    """
    manager = DockerManager(f"container:{container.id}", workdir="/w")
    manager.open()
    try:
        jobs = ContainerJobs(manager.Bash)
        shared, report = jobs.start(FOREVER)
        assert shared is not None and f"; log: {JOBS_DIR}/{shared}.log." in report
        folder = manager.make_private_dir()
        assert folder is not None
        own, report = jobs.start(f"echo ready; exec {FOREVER}")
        assert own is not None and f"; log: {folder}/kiss-jobs/{own}.log." in report
        left = manager.Bash(f"nohup {FOREVER} > /dev/null 2>&1 & echo $!", "leave it running",
                            30, 500)
        adopted, report = jobs.adopt(int(left), FOREVER, "")
        assert adopted is not None and report.startswith(f"left running as job {adopted} ")
        in_folder = _sh(container, f"ls {folder}/kiss-jobs").split()
        assert {name.partition(".")[0] for name in in_folder} == {own, adopted}
        in_shared = _sh(container, f"ls {JOBS_DIR}").split()
        assert {name.partition(".")[0] for name in in_shared} == {shared}
        # each job is looked for where its files are
        assert jobs.last_running() == adopted
        assert f"log: {folder}/kiss-jobs/{own}.log" in jobs.bash_job(own, "tail")
        waited = jobs.bash_job(own, "wait", timeout_seconds=30, until="ready")
        assert "status: running" in waited and "ready" in waited
        assert "status: exited" in jobs.bash_job(adopted, "kill")
        assert jobs.last_running() == own
        manager.remove_private_dir()
        assert _sh(container, f"ls -d {folder} 2>/dev/null") == ""
        assert GONE_STATUS in jobs.bash_job(own, "tail")
        assert jobs.last_running() == shared
        assert _sh(container, f"ls {JOBS_DIR}").split() == in_shared
        # a job started now is the container's again
        again, report = jobs.start("true")
        assert again is not None and f"; log: {JOBS_DIR}/{again}.log." in report
    finally:
        manager.close()


#: The container's two sweeps: the variable that marks a process, its value, the script.
SWEEPS = [
    pytest.param("KISS_SUBAGENT_DIR", "/tmp/kiss-sub-a", remove_private_dir_script, id="folder"),
    pytest.param("KISS_EXEC_TOKEN", "0f1e2d3c4b5a6978", kill_tagged_tree_script, id="token"),
]


@pytest.mark.parametrize(("variable", "value", "script"), SWEEPS)
def test_container_sweep_kills_the_marked_processes_and_no_other(
    container: Any, variable: str, value: str, script: Callable[[str], str],
) -> None:
    """A sweep of the container takes the mark, and no look-alike.

    The folder's sweep takes a folder nested in it too, and deletes the folder.
    """
    folder = "/tmp/kiss-sub-a"
    environments = [
        f"{variable}={value}",
        f"{variable}={value}/kiss-sub-b",  # a folder nested in the value
        f"OTHER_{variable}={value}",  # another variable
        f"{variable}={value}b",  # another value
        f"NOTE=\"$(printf 'x\\n{variable}={value}')\"",  # a line of another's value
    ]
    pids = _sh(container, f"mkdir -p {folder}/ro/d {folder}b && chmod -R a-w {folder}/ro; "
               + " ".join(f"{environment} setsid {FOREVER} > /dev/null 2>&1 & echo $!;"
                          for environment in environments)).split()
    assert len(pids) == 5 and _alive_in(container, pids) == pids
    assert _exec(container, script(value))[0] == 0
    of_folder = script is remove_private_dir_script
    assert _alive_in(container, pids) == pids[2 if of_folder else 1:]
    assert _sh(container, f"ls -d {folder} {folder}b 2>/dev/null").split() == (
        [f"{folder}b"] if of_folder else [folder, f"{folder}b"])


@pytest.mark.parametrize(("variable", "value", "script"), SWEEPS)
def test_container_sweep_ends_a_tree_that_runs_on_while_it_is_read(
    container: Any, variable: str, value: str, script: Callable[[str], str],
) -> None:
    """No process of a marked tree outlives the sweep, and none gets a step further in it.

    A shell whose child the sweep reads first (``/proc`` is read in the
    order of the pids as text) does not go on to its next command when
    the child is killed, and the children a loop starts while the
    process table is read (200 idle processes make the reading last)
    are found as well.
    """
    mark = f"{variable}={value}"
    # The waiting shell gets a pid of two digits that begins with a 5 at least and
    # its child one of three that begins with a 1: the 200 pids after it lie between
    # the two in the sweep's order.
    burn = "i=0; while [ $i -lt 50 ]; do /bin/true; i=$((i+1)); done"
    waiting = ("last=$$; until [[ $((last + 1)) < $$ ]]; do /bin/true & last=$!; wait; done; "
               f"{FOREVER} & echo $$ $! > /w/waiting; wait; touch /w/went-on")
    parent, child = _sh(
        container, f"{burn}; {mark} setsid bash -c {shlex.quote(waiting)} > /dev/null 2>&1 & "
        "while [ ! -s /w/waiting ]; do sleep 0.05; done; cat /w/waiting").split()
    idle = _sh(container, "i=0; while [ $i -lt 200 ]; do "
               f"{FOREVER} > /dev/null 2>&1 & echo $!; i=$((i+1)); done").split()
    assert all(child < pid < parent for pid in idle), (child, parent, idle)
    spawning = f"while :; do {FOREVER} & sleep 0.02; done"
    _sh(container, f"{mark} setsid bash -c {shlex.quote(spawning)} > /dev/null 2>&1 &")
    assert _exec(container, script(value))[0] == 0
    assert _sh(container, "ls /w") == "waiting"
    marked = ("for d in /proc/[0-9]*; do tr '\\0' '\\n' 2>/dev/null < $d/environ "
              f"| grep -qxF {shlex.quote(mark)} && echo ${{d#/proc/}}; done; true")
    assert _sh(container, marked) == ""
    assert _alive_in(container, idle) == idle


@pytest.fixture
def long_sweep() -> Iterator[tuple[Any, DockerManager, str]]:
    """A container, its manager and a private folder whose sweep lasts over five seconds.

    The container's first process carries the folder's mark (it takes it
    from a file once the folder has a name), and no signal sent from
    inside a container ends that one: the sweep finds it in each of its
    100 readings of the process table.  A second marked process, whose
    pid is in ``/first-swept``, dies in the first.
    """
    first = 'while [ ! -s /mark ]; do sleep 0.1; done; exec env "$(cat /mark)" tail -f /dev/null'
    container = _start_container(command=["sh", "-c", first], init=False)
    manager = DockerManager(f"container:{container.id}", workdir="/w")
    try:
        manager.open()
        folder = manager.make_private_dir()
        assert folder is not None
        _sh(container, f"echo KISS_SUBAGENT_DIR={folder} > /mark; until tr '\\0' '\\n' "
            "< /proc/1/environ | grep -q KISS_SUBAGENT_DIR; do sleep 0.1; done; "
            f"KISS_SUBAGENT_DIR={folder} setsid {FOREVER} > /dev/null 2>&1 & "
            "echo $! > /first-swept")
        yield container, manager, folder
    finally:
        manager.close()
        with contextlib.suppress(NotFound):  # a timed-out _exec removed it
            container.reload()
            if container.status == "paused":
                container.unpause()
            container.remove(force=True)


def _await_sweep(container: Any) -> None:
    """Return once the sweep of the :func:`long_sweep` *container* has made its first kill."""
    victim = _sh(container, "cat /first-swept")
    deadline = time.monotonic() + 30
    while _alive_in(container, [victim]):
        assert time.monotonic() < deadline, "no sweep of the container started"


@pytest.mark.slow
def test_a_container_frozen_under_the_sweep_does_not_hold_the_sub_agents_end(
    long_sweep: tuple[Any, DockerManager, str],
) -> None:
    """The sweep of a container that froze under it is given up at its deadline."""
    container, manager, _ = long_sweep
    ending = threading.Thread(target=manager.remove_private_dir, daemon=True)
    ending.start()
    _await_sweep(container)
    container.pause()
    ending.join(_SWEEP_TIMEOUT_S + _KILL_WAIT_S + 15)
    assert not ending.is_alive()


def test_a_stop_during_the_containers_sweep_does_not_cut_it_short(
    long_sweep: tuple[Any, DockerManager, str],
) -> None:
    """A Stop injected while the container is swept is raised once the folder is gone."""
    container, manager, folder = long_sweep
    raised: list[BaseException] = []

    def end() -> None:
        try:
            manager.remove_private_dir()
        except KeyboardInterrupt as stop:
            raised.append(stop)

    ending = threading.Thread(target=end, daemon=True)
    ending.start()
    _await_sweep(container)
    assert inject_async_exception(ending.ident or 0, KeyboardInterrupt) == 1
    ending.join(60)
    assert not ending.is_alive() and len(raised) == 1
    assert _sh(container, f"ls -d {folder} 2>/dev/null") == ""


def _png_reply(command: dict[str, Any]) -> str:
    """The extension's answer to any command of the bridge: a screenshot."""
    return f"data:image/png;base64,{_TINY_PNG_B64}"


def test_host_tools_of_a_sub_agent_in_a_container_write_to_a_host_folder(
    container: Any, tmp_path: Path,
) -> None:
    """What a tool writes on the host for a sub-agent in a container is not left in the work tree.

    The screenshot the Chrome bridge saves goes to a private folder on the
    host, deleted when the sub-agent ends; the scratch dir stays the
    container's folder.
    """
    bridge = ChromeBridge.instance()
    peer = ExtensionPeer(bridge.port, bridge.token, _png_reply)
    requests: list[dict] = []
    try:
        result = _run(_sub_agent("docker-shot"), tmp_path, [
            _bash('echo "$KISS_SUBAGENT_DIR" > folder.txt'),
            tool_call_body("use_my_chrome", {"action": "screenshot", "tab_id": 1}, 1000),
            finish_body("<p>done</p>", prompt_tokens=1000),
        ], requests, web_tools=True, docker_image=f"container:{container.id}")
    finally:
        peer.close()
        ChromeBridge.shutdown()
        (extension_dir() / CONFIG_FILE_NAME).unlink(missing_ok=True)
    assert result["success"] is True
    saved = _tool_results(requests[2])[-1]
    assert saved.startswith("Screenshot saved to ")
    shot = Path(saved.removeprefix("Screenshot saved to ").partition(" (")[0])
    assert shot.name.startswith("chrome-shot-") and shot.parent.name.startswith("kiss-sub-")
    assert shot.parent.parent == kiss_tmp_dir()
    in_container = _sh(container, "cat folder.txt")
    assert _scratch_dir(requests[0]) == f"{in_container}/" and in_container != str(shot.parent)
    assert not shot.parent.exists() and not (tmp_path / "tmp").exists()


def test_a_container_that_cannot_hold_the_folder_gets_the_scratch_dir_of_a_task_there(
    tmp_path: Path,
) -> None:
    """Read-only, the container gets no folder: the scratch dir is the one a task has there.

    That is the container's ``/tmp/kiss-tmp/``: not the folder the tools that run on the
    host keep for the sub-agent, and nothing in the work tree.
    """
    container = _start_container(read_only=True)
    try:
        requests: list[dict] = []
        result = _run(_sub_agent("docker-read-only"), tmp_path, [
            _bash('echo "${KISS_SUBAGENT_DIR-unset}"'),
            finish_body("<p>done</p>", prompt_tokens=1000),
        ], requests, docker_image=f"container:{container.id}")
    finally:
        container.remove(force=True)
    assert result["success"] is True
    assert _scratch_dir(requests[0]) == "/tmp/kiss-tmp/"
    assert "unset" in _tool_results(requests[1])[-1]
    assert not (tmp_path / "tmp").exists()


class _EndsBeforeTheSecondListing:
    """Profile hook: end *victim* once ``ps eww`` has listed it and before ``ps ww`` runs."""

    def __init__(self, victim: subprocess.Popen) -> None:
        self.victim = victim

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        if event != "call" or frame.f_code is not subprocess.run.__code__:
            return
        if frame.f_locals["popenargs"][0][:2] == ["ps", "ww"] and self.victim.poll() is None:
            self.victim.kill()
            self.victim.wait(timeout=10)


def test_sweep_kills_the_marked_processes_and_no_other(tmp_path: Path) -> None:
    """The mark, a folder nested in it and what they fork meanwhile die; a look-alike lives,
    and so does a command that only names the mark among its arguments, also one that is
    replaced (``exec``) every few milliseconds.  A marked process that ends between the
    listing's two readings is not listed."""
    folder = f"{tmp_path}/kiss-sub-a"

    def start(value: str, command: str = f"exec {HOST_FOREVER}",
              stdin: int | None = None) -> subprocess.Popen:
        return subprocess.Popen(["bash", "-c", command], start_new_session=True, stdin=stdin,
                                env={**os.environ, "KISS_SUBAGENT_DIR": value})

    exact, nested, victim = start(folder), start(f"{folder}/kiss-sub-b"), start(folder)
    # The loop forks until its standard input ends, and what it forks waits for that end.
    # Nobody writes to that pipe and this process alone holds it open, so it ends with the
    # test, however the test ends.  A loop that forked until it was killed outlived a run
    # that was killed before its ``finally``: 45,000 sleepers of ten minutes each and a
    # load of 200, under which the ``ps`` listings of this test took more than 300 s.
    forking_script = """import os
import select
while not select.select([0], [], [], 0.01)[0]:
    if os.fork() == 0:
        os.read(0, 1)
        os._exit(0)
"""
    forking = start(
        folder,
        f"exec {shlex.quote(sys.executable)} -c {shlex.quote(forking_script)}",
        stdin=subprocess.PIPE,
    )
    lookalike = start(f"{folder}b")
    mark = f"KISS_SUBAGENT_DIR={folder}"
    naming = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)", mark],
                              start_new_session=True)
    restless = tmp_path / "restless.sh"
    # It replaces itself for as long as this process is its parent: not after a killed run.
    restless.write_text('#!/bin/bash\n[ "$PPID" = "$3" ] || exit\nsleep 0.005\n'
                        'exec "$0" "$1" "$(( ($2 + 1) % 1000 ))" "$3"\n')
    restless.chmod(0o755)
    renaming = subprocess.Popen([str(restless), mark, "0", str(os.getpid())],
                                start_new_session=True)
    try:
        time.sleep(0.5)  # the loop has forked a few dozen processes
        # the listing read where there is no /proc names the same processes
        listed = _env_marked_pids_ps(mark, os.getpid())
        assert {exact.pid, nested.pid, forking.pid} <= set(listed)
        assert not {lookalike.pid, naming.pid, renaming.pid} & set(listed)
        # ... and, read alone right before its signal, each is told from a look-alike
        assert _env_marked_pids_ps(mark, os.getpid(), nested.pid) == [nested.pid]
        assert _env_marked_pids_ps(mark, os.getpid(), lookalike.pid) == []
        assert _env_marked_pids_ps(mark, os.getpid(), naming.pid) == []
        # ... whatever its command was by the second of the listing's two readings
        alone = [_env_marked_pids_ps(mark, os.getpid(), renaming.pid) for _ in range(20)]
        assert alone == [[]] * 20
        # ... and a process that the second reading no longer holds is not listed
        previous = sys.getprofile()
        sys.setprofile(_EndsBeforeTheSecondListing(victim))
        try:
            listed = _env_marked_pids_ps(mark, os.getpid())
        finally:
            sys.setprofile(previous)
        assert victim.poll() == -9 and victim.pid not in listed
        assert {exact.pid, nested.pid, forking.pid} <= set(listed)
        kill_env_marked(mark)
        assert [p.wait(timeout=10) for p in (exact, nested, forking)] == [-9, -9, -9]

        def left() -> list[str]:
            groups = subprocess.run(["ps", "-eo", "pgid=,stat="], capture_output=True, text=True,
                                    check=True, timeout=10).stdout.split("\n")
            return [line for line in groups if line.split()[:1] == [str(forking.pid)]
                    and not line.split()[1].startswith("Z")]

        # A SIGKILLed process stays listed, not yet a zombie, until the kernel has torn it
        # down: a few milliseconds on an idle machine, and in a loaded full run 78 of the
        # forked sleepers were still there in state ``D``.  One that was missed waits on
        # until this test ends, so the wait hides no survivor.
        deadline = time.monotonic() + 30
        while left() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert left() == []
        assert lookalike.poll() is None and naming.poll() is None and renaming.poll() is None
    finally:
        assert forking.stdin is not None
        forking.stdin.close()  # what the loop forked ends with its input
        for process in (exact, nested, victim, forking, lookalike, naming, renaming):
            # Only a leader not yet reaped keeps its pid, and so its group's id, from being
            # given to another process: the group of one reaped is not signalled.  The group
            # is signalled by the kernel, not through ``pkill -g``: on macOS that found
            # nobody in the group of the script that replaces itself in 5 of 300 runs.
            # macOS refuses a group that holds only zombies.
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


class _OutlastsTheBudget:
    """Profile hook: the first pass of the sweep returns with the budget spent, a marked
    process started meanwhile."""

    def __init__(self, start: Callable[[], subprocess.Popen]) -> None:
        self.start = start
        self.late: subprocess.Popen | None = None

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        if event == "return" and frame.f_code is _env_marked_pids.__code__ and self.late is None:
            self.late = self.start()
            time.sleep(_SWEEP_SECONDS)


def test_sweep_goes_on_after_a_pass_that_outlasted_its_budget(tmp_path: Path) -> None:
    """What was started during the first pass dies, though that pass took the whole budget.

    Where there is no ``/proc`` a pass runs ``ps`` twice for each process it signals: on a
    loaded Mac the first pass, of 264 processes, took more than the sweep's five seconds.
    The sweep ended there, and the 27 processes forked during that pass lived on.
    """
    folder = f"{tmp_path}/kiss-sub-a"

    def start() -> subprocess.Popen:
        return subprocess.Popen(shlex.split(HOST_FOREVER), start_new_session=True,
                                env={**os.environ, "KISS_SUBAGENT_DIR": folder})

    early = start()
    slow_pass = _OutlastsTheBudget(start)
    previous = sys.getprofile()
    sys.setprofile(slow_pass)
    try:
        kill_env_marked(f"KISS_SUBAGENT_DIR={folder}")
        sys.setprofile(previous)
        assert slow_pass.late is not None
        assert [p.wait(timeout=10) for p in (early, slow_pass.late)] == [-9, -9]
    finally:
        sys.setprofile(previous)
        for process in (early, slow_pass.late):
            if process is not None:
                process.kill()
                process.wait(timeout=10)


_FORKS_AND_EXITS = """import os, sys, time
sys.stdin.buffer.read(1)
if os.fork() == 0:
    with open(sys.argv[1] + ".tmp", "w") as f:
        f.write(str(os.getpid()))
    os.rename(sys.argv[1] + ".tmp", sys.argv[1])
    time.sleep(600)
"""
"""Waits for a byte on stdin, forks a sleeper that writes its pid to ``argv[1]``, exits."""


class _ForksAndExitsWhileRead:
    """Profile hook: as the sweep opens *parent*'s environment, *parent* forks and exits.

    The sweep listed the processes before the fork, so the child is in
    no listing, and the parent is a zombie by the read: its environment
    is empty.
    """

    def __init__(self, parent: subprocess.Popen, marker: Path) -> None:
        self.parent = parent
        self.marker = marker
        self.child: int | None = None

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        if event != "c_call" or arg is not open or frame.f_code is not _env_marked_pids.__code__:
            return
        if frame.f_locals.get("pid") != self.parent.pid:
            return
        sys.setprofile(None)
        assert self.parent.stdin is not None
        self.parent.stdin.write(b"x")
        self.parent.stdin.flush()
        deadline = time.monotonic() + 30
        while not (self.marker.exists() and waitid_exited(self.parent.pid)):
            assert time.monotonic() < deadline, "the marked process never forked and exited"
            time.sleep(0.01)
        self.child = int(self.marker.read_text())


def _live(pid: int) -> bool:
    """Whether *pid* is listed and neither a zombie nor dead."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] not in ("Z", "X")


@pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="reads /proc")
def test_sweep_kills_what_a_marked_process_forked_as_it_exited(tmp_path: Path) -> None:
    """A child forked while the sweep read the processes, its parent gone by then, dies.

    The sweep found nothing (the parent a zombie, the child not yet
    listed) and ended at that first empty pass: the child lived on with
    the mark of a sub-agent that had ended.  A second empty pass is now
    needed.
    """
    marker = tmp_path / "child.pid"
    parent = subprocess.Popen(
        [sys.executable, "-c", _FORKS_AND_EXITS, str(marker)], stdin=subprocess.PIPE,
        start_new_session=True, env={**os.environ, "KISS_SUBAGENT_DIR": f"{tmp_path}/kiss-sub-a"},
    )
    hook = _ForksAndExitsWhileRead(parent, marker)
    try:
        previous = sys.getprofile()
        sys.setprofile(hook)
        try:
            kill_env_marked(f"KISS_SUBAGENT_DIR={tmp_path}/kiss-sub-a")
        finally:
            sys.setprofile(previous)
        assert hook.child is not None
        deadline = time.monotonic() + 10
        while _live(hook.child) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not _live(hook.child), "the child forked during the sweep outlived it"
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(parent.pid, signal.SIGKILL)
        parent.wait(timeout=10)
        assert parent.stdin is not None
        parent.stdin.close()


@pytest.mark.parametrize("pidfd", [True, False])
def test_sweep_spares_a_stranger_that_took_a_marked_pid(pidfd: bool) -> None:
    """A pid that passed to another process during the sweep is not signalled.

    With a pidfd the sweep signals the process it read, whatever became of
    the pid; without one (refused here by a seccomp filter) it signals the
    pid right after it read its environment.
    """
    unshare = ["unshare", "--user", "--map-root-user", "--pid", "--fork", "--kill-child",
               "--mount-proc"]
    if shutil.which("unshare") is None or subprocess.run(
            [*unshare, "true"], capture_output=True, check=False, timeout=30).returncode != 0:
        pytest.skip("needs a pid namespace of its own (unshare, user namespaces)")
    done = subprocess.run(
        [*unshare, sys.executable, "-c", PID_REUSE, "pidfd" if pidfd else "no-pidfd"],
        capture_output=True, text=True, check=False, timeout=120,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))},
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {"pidfd": pidfd, "reused": True, "stranger": None}


@pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="pidfds are Linux-only")
def test_a_stop_raised_as_the_sweep_opens_a_process_leaves_no_pidfd_open(tmp_path: Path) -> None:
    """A Stop that lands as the sweep opens a process is raised with that pidfd closed.

    The clean-up of a stopped sub-agent repeats the sweep after each Stop
    that cuts it short; every one raised as ``os.pidfd_open`` returned
    left a descriptor open in the daemon.
    """
    mark = f"KISS_SUBAGENT_DIR={tmp_path}/kiss-sub-a"
    setup = "from kiss.core.processes import kill_env_marked"
    assert pidfds_left_by_a_stop(setup, f"kill_env_marked({mark!r})") == set()
