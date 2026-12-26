# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Two threads importing two provider model modules at once must both succeed.

The ``openai`` package's import graph is cyclic (``openai.resources.chat``
and ``openai.resources.responses`` reach each other through
``openai.types``).  Python's per-module import locks resolve such a cycle
only when one thread walks it: a second thread entering it from the other
module trips the import system's deadlock detector, and its import fails
with ``_DeadlockError``.  This is exactly what happened to the first task
of a freshly started daemon, whose thread built its ``OpenAICompatibleModel``
while the server's prewarm thread was importing ``openai_compatible_model2``.

The same cycle is reached from ``transcribe_audio`` (``client.audio``
imports ``openai.resources.audio``), which an Anthropic task thread calls
for an audio attachment.

Each scenario runs in a fresh interpreter (the modules must not be imported
yet) with a barrier releasing both threads together; without the lock in
``kiss.core.models.model`` the deadlock is reproduced on every run.

OpenAI 2 consulted ``sys.modules["httpx2"]`` during client construction.
While the prewarm thread was importing the Anthropic SDK, a task could
see a half-initialised ``httpx2`` without ``URL``. Both SDKs now depend on
``httpx2``. ``HALF_IMPORTED_HTTPX2_CHILD`` holds the prewarm inside
that import, should it still start one once the daemon's modules are loaded.
The composer's mic (``kiss.server.dictation``) builds an OpenAI client of
its own on an executor thread; ``DICTATION_DURING_HTTPX2_IMPORT_CHILD``
holds another thread inside that import while an utterance is transcribed.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

from kiss.tests.conftest import source_pinned_env

CHILD = textwrap.dedent(
    """
    import io
    import os
    import threading
    import time
    import wave
    import kiss.core.models as models
    from kiss.core.models.model import transcribe_audio
    from kiss.server.server import _prewarm_task_dependencies
    from kiss.tests.server.test_dictation import SpeechApi
    from kiss.tests.server.test_voice_dual_check import _tone_pcm

    api = SpeechApi(heard={"text": "Run the tests."})
    os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{api.port}/v1"
    clip = io.BytesIO()
    with wave.open(clip, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(_tone_pcm(0.5))

    def transcribe():
        heard = transcribe_audio(clip.getvalue(), "audio/wav", api_key="dummy")
        assert heard == "Run the tests.", heard

    SCENARIOS = {
        "two_classes": (
            lambda: models.OpenAICompatibleModel,
            lambda: models.OpenAICompatibleModel2,
        ),
        "prewarm_vs_task": (
            _prewarm_task_dependencies,
            lambda: models.OpenAICompatibleModel2,
        ),
        "adapter_vs_transcription": (
            lambda: models.OpenAICompatibleModel,
            transcribe,
        ),
    }
    import sys
    first, second = SCENARIOS[sys.argv[1]]
    barrier = threading.Barrier(2)
    errors = []

    def run(step):
        try:
            barrier.wait()
            step()
        except BaseException as exc:  # noqa: BLE001 - reported to the parent
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=run, args=(step,)) for step in (first, second)]
    try:
        for t in threads:
            t.start()
        deadline = time.monotonic() + 120
        for t in threads:
            t.join(max(0.0, deadline - time.monotonic()))
        errors += [f"{t.name} still running" for t in threads if t.is_alive()]
    finally:
        api.close()
    print("|".join(errors) or "ok")
    """
)


#: The start of a child script: ``PauseHttpx2``, a finder that holds the
#: first import of ``httpx2`` half done (the module is in ``sys.modules``,
#: still empty) from ``entered`` until ``release`` is set.
PAUSE_HTTPX2 = textwrap.dedent(
    """
    import importlib.abc
    import importlib.util
    import sys
    import threading

    entered, release = threading.Event(), threading.Event()
    release_timed_out = threading.Event()

    class PausedLoader(importlib.abc.Loader):
        def __init__(self, loader):
            self.loader = loader

        def create_module(self, spec):
            return self.loader.create_module(spec)

        def exec_module(self, module):
            entered.set()
            if not release.wait(180):
                release_timed_out.set()
            self.loader.exec_module(module)

    class PauseHttpx2(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name != "httpx2":
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            spec.loader = PausedLoader(spec.loader)
            return spec
    """
)

HALF_IMPORTED_HTTPX2_CHILD = PAUSE_HTTPX2 + textwrap.dedent(
    """
    import time

    import kiss.core.models as models
    import kiss.server.server as server  # what the daemon has loaded when it starts

    # Looked at right at the daemon boundary, before anything imports an
    # adapter: either httpx2 is already whole there (the prewarm then has
    # no import of it to pause) or the prewarm must enter the paused import.
    preloaded = "httpx2" in sys.modules
    if preloaded:
        assert sys.modules["httpx2"].URL, "httpx2 half initialised at the daemon boundary"
    sys.meta_path.insert(0, PauseHttpx2())
    errors = []
    outcome = []

    def prewarm_target():
        try:
            server._prewarm_task_dependencies()
        except BaseException as exc:  # noqa: BLE001 - reported to the parent
            errors.append(f"prewarm {type(exc).__name__}: {exc}")

    def task_target():
        # The task's own lazy import of the adapter, then its client.
        try:
            adapter = models.OpenAICompatibleModel
            adapter("gpt-4o-mini", "http://127.0.0.1:9/v1", "key").initialize("hi")
            outcome.append("ok")
        except BaseException as exc:  # noqa: BLE001 - reported to the parent
            outcome.append(f"{type(exc).__name__}: {exc}")

    def waits_for_the_import_lock(thread):
        # The task is inside locked_call on a lock another thread holds
        # (the main thread fails a non-blocking take of it), while the
        # prewarm is still parked in the paused import.
        frame = sys._current_frames().get(thread.ident)
        while frame is not None:
            if frame.f_code.co_name == "locked_call":
                lock = frame.f_locals["lock"]
                if lock.acquire(blocking=False):
                    lock.release()
                    return False
                return prewarm.is_alive() and not release.is_set()
            frame = frame.f_back
        return False

    prewarm = threading.Thread(target=prewarm_target)
    task = threading.Thread(target=task_target)
    try:
        prewarm.start()
        if not preloaded:
            assert entered.wait(120), "the prewarm neither imported httpx2 nor finished"
        task.start()
        if not preloaded:
            # The prewarm holds the provider import lock inside the paused
            # import: the task must be seen waiting for it, not finishing.
            deadline = time.monotonic() + 120
            while not waits_for_the_import_lock(task):
                assert not outcome, f"the task did not wait for httpx2: {outcome}"
                assert time.monotonic() < deadline, "the task never reached the import lock"
                time.sleep(0.01)
    finally:
        release.set()
        for thread in (prewarm, task):
            if thread.ident is not None:  # never started: keep the setup error
                thread.join(120)
    assert not release_timed_out.is_set(), "the paused httpx2 import timed out"
    assert not prewarm.is_alive(), "the prewarm thread is still running"
    assert not task.is_alive(), "the task thread is still running"
    print("|".join([*outcome, *errors]))
    """
)


DICTATION_DURING_HTTPX2_IMPORT_CHILD = PAUSE_HTTPX2 + textwrap.dedent(
    """
    import concurrent.futures
    import importlib
    import os

    # OpenAI 3 imports httpx2 itself. Start the utterance before either loads.
    from kiss.server import dictation
    from kiss.tests.server.test_dictation import SpeechApi
    from kiss.tests.server.test_voice_dual_check import _tone_pcm

    api = SpeechApi(heard={"text": "Run the tests.", "languages": [{"code": "en"}]})
    os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{api.port}/v1"
    os.environ["OPENAI_API_KEY"] = "sk-kiss-dictation-test"
    sys.meta_path.insert(0, PauseHttpx2())
    import_errors = []

    def import_httpx2():
        try:
            importlib.import_module("httpx2")
        except BaseException as exc:  # noqa: BLE001 - reported to the parent
            import_errors.append(f"import {type(exc).__name__}: {exc}")

    importer = threading.Thread(target=import_httpx2)
    importer.start()
    try:
        assert entered.wait(60), "httpx2 was imported before the utterance came"
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            answer = pool.submit(dictation.transcribe_english, _tone_pcm(0.5))
            # The import ends when the utterance has its answer (it did not
            # wait for the module) or has waited this long for the module.
            concurrent.futures.wait([answer], timeout=2)
            release.set()
            heard = answer.result(60)
    finally:
        release.set()
        importer.join(60)
        api.close()
    assert not importer.is_alive(), "the httpx2 import is still running"
    print("|".join([str(heard), *import_errors]))
    """
)


def test_task_builds_its_openai_client_while_the_prewarm_imports_httpx2() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", HALF_IMPORTED_HTTPX2_CHILD],
        capture_output=True,
        text=True,
        timeout=300,
        env=source_pinned_env(),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok", proc.stdout + proc.stderr


def test_dictation_is_transcribed_while_another_thread_imports_httpx2() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", DICTATION_DURING_HTTPX2_IMPORT_CHILD],
        capture_output=True,
        text=True,
        timeout=300,
        env=source_pinned_env(),
    )
    assert proc.returncode == 0, proc.stderr
    heard = "{'text': 'Run the tests.', 'language': 'en'}"
    assert proc.stdout.strip() == heard, proc.stdout + proc.stderr


@pytest.mark.parametrize(
    "scenario",
    ["two_classes", "prewarm_vs_task", "adapter_vs_transcription"],
)
def test_concurrent_provider_imports_do_not_deadlock(scenario: str) -> None:
    # No network: the transcription goes to the child's own SpeechApi.
    proc = subprocess.run(
        [sys.executable, "-c", CHILD, scenario],
        capture_output=True,
        text=True,
        timeout=300,
        env=source_pinned_env(),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok", proc.stdout + proc.stderr


if __name__ == "__main__":
    pytest.main([__file__])
