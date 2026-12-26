# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Test suite for DockerManager without mocking."""

import contextlib
import functools
import os
import re
import threading
import time
import unittest
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import docker
import docker.errors
import pytest
import requests

from kiss.agents.sorcar.docker_manager import (
    OWNER_LABEL,
    DockerManager,
    _run_until,
    owner_label_value,
)
from kiss.core import tool_interrupt
from kiss.tests.agents.sorcar.docker_test_containers import (
    IMAGE,
    image_container_ids,
    is_docker_available,
    remove_new_image_containers,
)
from kiss.tests.server.pause import Pause


@unittest.skipUnless(is_docker_available(), "Docker daemon is not running")
class TestDockerManagerStreaming(unittest.TestCase):

    def test_streaming_error_exit_code(self) -> None:
        streamed: list[str] = []
        with DockerManager("python:3.11-slim") as env:
            env.stream_callback = streamed.append
            result = env.Bash("echo before_fail && false", "Error stream test")
        assert "[exit code:" in result

    def test_streaming_stderr(self) -> None:
        streamed: list[str] = []
        with DockerManager("python:3.11-slim") as env:
            env.stream_callback = streamed.append
            env.Bash("echo stdout_msg && echo stderr_msg >&2", "Stderr stream")
        joined = "".join(streamed)
        assert "stdout_msg" in joined
        assert "stderr_msg" in joined


def _run_fast_commands(env: DockerManager, count: int, results: list[str]) -> None:
    """Run *count* commands that print and exit at once; collect every result.

    A command that raises is collected as its error, so a failed worker
    shows up as lost output instead of as a shorter list of results.
    """
    for _ in range(count):
        try:
            results.append(env.Bash("echo printed-at-once", "fast command"))
        except Exception as exc:  # noqa: BLE001 - collected for the assert
            results.append(f"raised {exc!r}")


@pytest.mark.skipif(not is_docker_available(), reason="Docker daemon is not running")
def test_a_fast_command_keeps_the_output_that_arrives_with_the_header() -> None:
    """No command loses its output, however early the daemon sends it.

    The SDK reads an exec's frames from the raw socket underneath the
    HTTP response's buffered reader.  Output the daemon sent in the
    same read as the response header stayed in that reader: the command
    came back empty with exit code 0, about one run in fifty of a
    command that prints and exits at once on a loaded machine (the
    attach test in a full run of the suite, a tool's whole output).
    Twenty-four threads lost 8 to 14 of these 720 commands in each of
    three runs.
    """
    results: list[str] = []
    with DockerManager(IMAGE) as env:
        # Daemon threads: a wedged command cannot keep the test process alive.
        workers = [
            threading.Thread(target=_run_fast_commands, args=(env, 30, results), daemon=True)
            for _ in range(24)
        ]
        deadline = time.monotonic() + 300
        try:
            for worker in workers:
                worker.start()
        finally:
            for worker in workers:
                if worker.ident is not None:
                    worker.join(max(0.0, deadline - time.monotonic()))
        assert not any(worker.is_alive() for worker in workers), "a fast command wedged"

    assert len(results) == 720
    assert [r for r in results if "printed-at-once" not in r] == []


@pytest.fixture
def registry_repository() -> Iterator[str]:
    """A repository of :data:`IMAGE` in a private registry on a random host port.

    The registry runs in a container of its own; the image is pushed to
    it and then untagged locally, so every ``open()`` of the yielded
    ``localhost:<port>/kiss-registry-test`` has to pull it. The port is
    published as ``docker run -P`` does: on Docker Desktop an explicit
    binding with no host port left the daemon's push to ``localhost``
    dialing ``[::1]:<port>`` until it timed out.
    """
    with contextlib.ExitStack() as cleanup:
        client = docker.from_env()
        cleanup.callback(client.close)
        before = image_container_ids(client)
        # Runs last: sweeps a registry whose launch failed after it was created.
        cleanup.callback(remove_new_image_containers, client, before)
        registry = client.containers.run(
            "registry:2", detach=True, publish_all_ports=True,
            labels={OWNER_LABEL: owner_label_value()},
        )
        cleanup.callback(registry.remove, force=True)
        registry.reload()
        port = registry.attrs["NetworkSettings"]["Ports"]["5000/tcp"][0]["HostPort"]
        _wait_for_registry(f"http://127.0.0.1:{port}/v2/", time.monotonic() + 60)
        repository = f"localhost:{port}/kiss-registry-test"
        cleanup.callback(_remove_repository_images, client, repository)
        _local_image(client, IMAGE).tag(repository, "latest")
        pushed = client.images.push(repository, tag="latest")
        assert '"error"' not in pushed, pushed
        yield repository


def _wait_for_registry(url: str, deadline: float) -> None:
    """Poll *url* until it answers 200, backing off; fail with the last answer at *deadline*."""
    last: object = None
    pause = 0.1
    while True:
        try:
            last = requests.get(url, timeout=5).status_code
            if last == 200:
                return
        except requests.exceptions.RequestException as exc:
            last = exc
        assert time.monotonic() < deadline, f"the registry did not come up: {last!r}"
        time.sleep(pause)
        pause = min(pause * 2, 2.0)


def _local_image(client: docker.DockerClient, reference: str) -> Any:
    """Return the local image *reference*, pulling it when it is not there yet."""
    try:
        return client.images.get(reference)
    except docker.errors.ImageNotFound:
        return client.images.pull(reference)


def _remove_repository_images(client: docker.DockerClient, repository: str) -> None:
    """Remove every local tag and digest of *repository*."""
    for reference in client.images.list(name=repository):
        attrs = reference.attrs
        for name in [*(attrs.get("RepoTags") or []), *(attrs.get("RepoDigests") or [])]:
            # A containerd image store drops the digest with the tag.
            with contextlib.suppress(docker.errors.ImageNotFound):
                if name.startswith(repository):
                    client.images.remove(name)


@pytest.mark.slow
@pytest.mark.skipif(not is_docker_available(), reason="Docker daemon is not running")
def test_open_pulls_a_port_qualified_reference_and_a_digest(registry_repository: str) -> None:
    """``localhost:<port>/name`` and ``name@sha256:...`` pull as docker reads them.

    Split at their last colon they asked the daemon for image
    ``localhost`` with tag ``<port>/name`` ("invalid tag format") and
    for ``name@sha256`` with the digest's hex as its tag.

    The digest is the registry's own: the local ``RepoDigests`` entry of a
    containerd image store is the multi-platform index, which a push of
    one platform never uploads.
    """
    host, _, name = registry_repository.partition("/")
    accept = ", ".join((
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ))
    manifest = requests.head(
        f"http://{host}/v2/{name}/manifests/latest", headers={"Accept": accept}, timeout=10,
    )
    manifest.raise_for_status()
    digest = f"{registry_repository}@{manifest.headers['Docker-Content-Digest']}"
    with contextlib.closing(docker.from_env()) as client:
        for reference in (registry_repository, digest):
            client.images.remove(f"{registry_repository}:latest")
            with pytest.raises(docker.errors.ImageNotFound):
                client.images.get(reference)
            with DockerManager(reference) as env:
                assert env.Bash("echo pulled", "probe").split("\n")[0] == "pulled"
            client.images.get(reference)


@pytest.mark.skipif(not is_docker_available(), reason="Docker daemon is not running")
def test_close_empties_the_shared_volume_but_not_a_bind_mounted_below_it(tmp_path: Path) -> None:
    """``close()`` deletes what the container made under ``/testbed``, not the caller's mounts.

    S3/F1.  The container empties the shared volume itself (what its commands
    made there is root-owned on the host, out of ``rmtree``'s reach);
    the sweep used to descend into a caller's bind mount below
    ``/testbed`` and delete the caller's files.  All three mounts keep
    theirs, the glob character in one's path and the backslash in
    another's (an escape to ``find -path``, which ``glob.escape`` leaves
    as it is) notwithstanding, while the host side of the shared volume
    is gone.
    """
    project, data, back = tmp_path / "project", tmp_path / "data", tmp_path / "back"
    for directory in (project, data, back):
        directory.mkdir()
        (directory / "kept.txt").write_text(f"{directory.name} kept\n", encoding="utf-8")
    env = DockerManager(
        IMAGE,
        volumes={
            str(project): "/testbed/project/",
            str(data): "/testbed/da[t]a",
            str(back): "/testbed/da\\ta",
        },
    )
    with env:
        shared = env.host_shared_path
        assert shared is not None and os.path.isdir(shared)
        filled = env.Bash(
            "mkdir -p /testbed/owned/deep && echo made > /testbed/owned/deep/file"
            " && cat /testbed/project/kept.txt '/testbed/da[t]a/kept.txt'"
            " '/testbed/da\\ta/kept.txt'",
            "fill",
        )
        assert filled.split("\n")[:3] == ["project kept", "data kept", "back kept"], filled
    assert env.container_name is None
    assert (project / "kept.txt").read_text(encoding="utf-8") == "project kept\n"
    assert (data / "kept.txt").read_text(encoding="utf-8") == "data kept\n"
    assert (back / "kept.txt").read_text(encoding="utf-8") == "back kept\n"
    assert not os.path.exists(shared), os.listdir(shared)


@pytest.mark.skipif(not is_docker_available(), reason="Docker daemon is not running")
def test_bash_until_re_runs_the_command_until_its_output_matches() -> None:
    """``Bash(until=)`` polls inside one call: a later match, the deadline, the refusals."""
    with DockerManager(IMAGE, workdir="/tmp") as env:
        # The first run leaves a flag and misses; the second finds it, an interval later.
        t0 = time.monotonic()
        result = env.Bash("if [ -e /tmp/flag ]; then echo READY; else touch /tmp/flag; fi;"
                          " echo checked", "wait for the flag",
                          timeout_seconds=30, until="^READY$", poll_seconds=1)
        assert time.monotonic() - t0 < 20, result
        assert result.startswith("READY\nchecked\n")
        verdict = re.search(r"\[until '\^READY\$': matched on run (\d+) after (\d+\.\d) s\]$",
                            result)
        assert verdict is not None, result
        assert int(verdict.group(1)) == 2 and 1.0 <= float(verdict.group(2)) < 20
        # No match within the deadline: the call lasts the whole timeout and returns
        # the last run's output, its exit code and the tally.  A third run starts only
        # while a run and the search of its output cost under 0.5 s; where they cost
        # over a third of a second (a loaded machine's exec) that run is killed at the
        # deadline, and the result is its timeout.
        t0 = time.monotonic()
        result = env.Bash("echo still nothing; exit 3", "wait in vain", timeout_seconds=3,
                          until="NEVER", poll_seconds=0)
        elapsed = time.monotonic() - t0
        assert 2.9 <= elapsed < 10, result
        assert (result.startswith("still nothing\n") and "[exit code: 3]" in result
                or result.startswith("Error: command timed out after 3s\n")), result
        runs, seconds = _tally("NEVER", 3, result)
        assert runs >= 1 and 2.9 <= seconds <= elapsed + 0.1, result
        # An interval longer than the timeout: one run, its own result, and still the
        # whole timeout.
        t0 = time.monotonic()
        result = env.Bash("echo once", "wait once", timeout_seconds=3, until="NEVER",
                          poll_seconds=5)
        elapsed = time.monotonic() - t0
        assert 2.9 <= elapsed < 10, result
        assert result.startswith("once\n"), result
        runs, seconds = _tally("NEVER", 3, result)
        assert runs == 1 and 2.9 <= seconds <= elapsed + 0.1, result
        # A run the deadline kills ends the loop with the timeout result and the output
        # it printed first.  The deadline starts before the exec does: ten seconds leave
        # a loaded machine's exec time to start and print.
        result = env.Bash("echo early; tail -f /dev/null", "hang", timeout_seconds=10,
                          until="late")
        assert result.startswith("Error: command timed out after 10") and "early" in result
        runs, seconds = _tally("late", 10, result)
        assert runs == 1 and seconds >= 9.9, result
        # The second run cannot finish in what is left of the deadline: it is killed.
        t0 = time.monotonic()
        result = env.Bash("test -e /tmp/again && sleep 60; touch /tmp/again; echo slow",
                          "slow poll", timeout_seconds=6, until="NEVER", poll_seconds=1)
        assert time.monotonic() - t0 < 20, result
        assert result.startswith("Error: command timed out after 6"), result
        runs, seconds = _tally("NEVER", 6, result)
        assert runs == 2 and seconds >= 5.9, result
        # The refusals: a bad regex, a poll interval that is not a number; the
        # guards still apply first, and a plain call is untouched.
        assert env.Bash("true", "bad regex", until="[").startswith(
            "Error: until is not a valid regular expression: ")
        assert env.Bash("true", "bad poll", until="x", poll_seconds="soon").startswith(  # type: ignore[arg-type]
            "Error: poll_seconds must be a number of seconds, got 'soon'")
        # An integer no float can hold raised OverflowError out of the tool.
        assert env.Bash("true", "huge poll", until="x", poll_seconds=10**400).startswith(
            "Error: poll_seconds must be a number of seconds, got 1000")
        assert env.Bash("rm -rf /", "guarded", until="x").startswith("REFUSED: ")
        assert env.Bash("echo plain", "plain") == "plain\n"
        # A pattern the search child cannot be given as an argument (a NUL, a
        # character with no bytes) is refused too: accepted, nothing was searched
        # and the call ran to its deadline although its output matched.
        for unsearchable in ("a\0b", "\ud800"):
            t0 = time.monotonic()
            result = env.Bash("printf 'a\\0b'", "unsearchable", timeout_seconds=8,
                              until=unsearchable)
            assert result.startswith("Error: until is not a valid regular expression: "), result
            assert time.monotonic() - t0 < 4, result
        # An output too long to keep whole is not searched (the match may be in the
        # middle that was dropped): the poll ends on that run and says so, as on the host.
        flood = ("head -c 1500000 /dev/zero | tr '\\0' a; echo; echo MIDDLE; "
                 "head -c 1700000 /dev/zero | tr '\\0' b")
        t0 = time.monotonic()
        result = env.Bash(flood, "flood", timeout_seconds=20, until="MIDDLE", poll_seconds=1)
        assert time.monotonic() - t0 < 12, result[-300:]
        assert re.search(
            r"\[until 'MIDDLE': not searched on run 1: the output is too long to keep whole "
            r"\([\d,]+ characters dropped\); poll with a command that prints less "
            r"\(grep, tail\)\]$", result), result[-300:]
        # A task Stop that lands in the wait after a run ends the poll there.
        env.stop_event = threading.Event()
        results: list[str] = []
        poll = threading.Thread(target=_stopped_poll, args=(env, results), daemon=True)
        waits = functools.partial(_waits_its_interval, poll, 3.0)
        with Pause(tool_interrupt.wait_interruptible.__code__, waits) as pause:
            poll.start()
            # Stopped and joined whether or not the rendezvous happened: a missed one
            # left the minute-long poll running into the manager's teardown.
            began = pause.paused.wait(30)
            env.stop_event.set()
        poll.join(30)
        assert began, "the poll never began the wait of its interval"
        assert not poll.is_alive(), "the stopped poll did not end"
        (result,) = results
        assert "[until 'NEVER': not matched after 1 runs and" in result, result
        assert _tally("NEVER", 60, result)[1] < 30, result


def _tally(until: str, timeout: int, result: str) -> tuple[int, float]:
    """Return the runs and seconds of the not-matched verdict that ends *result*."""
    verdict = re.search(rf"\[until '{until}': not matched after (\d+) runs and (\d+\.\d) s "
                        rf"of the {timeout} s timeout_seconds\]$", result)
    assert verdict is not None, result
    return int(verdict.group(1)), float(verdict.group(2))


def _stopped_poll(env: DockerManager, results: list[str]) -> None:
    """Thread body: poll every 3 s for a minute and keep the result."""
    results.append(env.Bash("echo polled", "stopped wait", timeout_seconds=60, until="NEVER",
                            poll_seconds=3))


def _noted_run(runs: list[tuple[float, float]], seconds: float) -> tuple[int, str, int]:
    """One run of a poll that never matches: note when it began and the seconds it was given."""
    runs.append((time.monotonic(), seconds))
    return 0, "polled", 0


def _poll_for_5_seconds(runs: list[tuple[float, float]], verdicts: list[str]) -> None:
    """Thread body: poll every second for 5 s and keep the verdict."""
    verdicts.append(_run_until(functools.partial(_noted_run, runs), "NEVER", 1.0, 5.0, None)[1])


def _waits_its_interval(
    thread: threading.Thread, seconds: float, frame_locals: dict[str, Any],
) -> bool:
    """Whether *thread* begins the wait of a poll's whole interval of *seconds* (for ``Pause``)."""
    return threading.current_thread() is thread and frame_locals["timeout"] == seconds


def test_bash_until_starts_no_run_once_its_deadline_has_passed() -> None:
    """A wait between two runs that ends late is followed by no run (audit S3-7).

    The time left was taken before the wait and compared with the
    interval after it: a wait that ended past the deadline (a late
    wake-up, a suspended process) ran the command once more, with a
    negative timeout.  The poll's thread is held here as it begins the
    wait of its interval, a second, until its 5 s deadline has passed.
    """
    runs: list[tuple[float, float]] = []
    verdicts: list[str] = []
    poll = threading.Thread(target=_poll_for_5_seconds, args=(runs, verdicts), daemon=True)
    waits = functools.partial(_waits_its_interval, poll, 1.0)
    with Pause(tool_interrupt.wait_interruptible.__code__, waits) as pause:
        poll.start()
        limit = time.monotonic() + 30
        while not pause.paused.wait(0.1):
            # A search of the first output that left less than the interval: no such wait.
            assert poll.is_alive() and time.monotonic() < limit, f"no wait of an interval: {runs}"
        ((began, given),) = runs
        time.sleep(max(0.0, began + given - time.monotonic()) + 0.1)  # the deadline passes
    poll.join(30)
    assert not poll.is_alive(), "the poll did not end"
    assert [seconds for _, seconds in runs] == [5.0], runs
    assert verdicts and "not matched after 1 runs" in verdicts[0], verdicts


if __name__ == "__main__":
    unittest.main()
