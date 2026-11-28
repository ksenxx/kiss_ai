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

The lock cannot cover the OpenAI SDK's own look at ``sys.modules["httpx2"]``
(``openai._httpx2``, on every client construction and request): while the
prewarm thread imports the Anthropic SDK, and with it ``httpx2``, a task
thread building its OpenAI client found the module half initialised and
died with ``AttributeError: partially initialized module 'httpx2' has no
attribute 'URL'``.  ``HALF_IMPORTED_HTTPX2_CHILD`` holds the prewarm inside
that import, should it still start one once the daemon's modules are loaded.
The composer's mic (``kiss.server.dictation``) builds an OpenAI client of
its own on an executor thread; ``DICTATION_DURING_HTTPX2_IMPORT_CHILD``
holds another thread inside that import while an utterance is transcribed.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

CHILD = textwrap.dedent(
    """
    import threading
    import kiss.core.models as models
    from kiss.core.models.model import transcribe_audio
    from kiss.server.server import _prewarm_task_dependencies

    def transcribe():
        try:
            transcribe_audio(b"RIFF", "audio/wav", api_key="dummy")
        except RuntimeError:
            pass  # the request to the unroutable OPENAI_BASE_URL failed, as meant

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
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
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

    class PausedLoader(importlib.abc.Loader):
        def __init__(self, loader):
            self.loader = loader

        def create_module(self, spec):
            return self.loader.create_module(spec)

        def exec_module(self, module):
            entered.set()
            release.wait(60)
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
    import kiss.server.server as server  # what the daemon has loaded when it starts
    from kiss.core.models.openai_compatible_model import OpenAICompatibleModel

    sys.meta_path.insert(0, PauseHttpx2())
    prewarm = threading.Thread(target=server._prewarm_task_dependencies)
    prewarm.start()
    while prewarm.is_alive() and not entered.wait(0.01):
        pass
    try:
        OpenAICompatibleModel("gpt-4o-mini", "http://127.0.0.1:9/v1", "key").initialize("hi")
        print("ok")
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        print(f"{type(exc).__name__}: {exc}")
    release.set()
    prewarm.join(120)
    """
)


DICTATION_DURING_HTTPX2_IMPORT_CHILD = PAUSE_HTTPX2 + textwrap.dedent(
    """
    import concurrent.futures
    import importlib
    import os

    # The daemon has the SDK loaded by now; httpx2 comes with another SDK.
    import openai.resources.audio

    from kiss.server import dictation
    from kiss.tests.server.test_dictation import SpeechApi
    from kiss.tests.server.test_voice_dual_check import _tone_pcm

    api = SpeechApi(heard={"text": "Run the tests.", "languages": [{"code": "en"}]})
    os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{api.port}/v1"
    os.environ["OPENAI_API_KEY"] = "sk-kiss-dictation-test"
    sys.meta_path.insert(0, PauseHttpx2())
    importer = threading.Thread(target=importlib.import_module, args=("httpx2",))
    importer.start()
    assert entered.wait(60), "httpx2 was imported before the utterance came"
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        answer = pool.submit(dictation.transcribe_english, _tone_pcm(0.5))
        # The import ends when the utterance has its answer (it did not
        # wait for the module) or has waited this long for the module.
        concurrent.futures.wait([answer], timeout=2)
        release.set()
        print(answer.result(60))
    importer.join(60)
    api.close()
    """
)


def test_task_builds_its_openai_client_while_the_prewarm_imports_httpx2() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", HALF_IMPORTED_HTTPX2_CHILD],
        capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok", proc.stdout + proc.stderr


def test_dictation_is_transcribed_while_another_thread_imports_httpx2() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", DICTATION_DURING_HTTPX2_IMPORT_CHILD],
        capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    heard = "{'text': 'Run the tests.', 'language': 'en'}"
    assert proc.stdout.strip() == heard, proc.stdout + proc.stderr


@pytest.mark.parametrize(
    "scenario", ["two_classes", "prewarm_vs_task", "adapter_vs_transcription"],
)
def test_concurrent_provider_imports_do_not_deadlock(scenario: str) -> None:
    # No network: the transcription's request fails at once on a closed port.
    env = {**os.environ, "OPENAI_BASE_URL": "http://127.0.0.1:9/v1"}
    proc = subprocess.run(
        [sys.executable, "-c", CHILD, scenario],
        capture_output=True, text=True, timeout=300, env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok", proc.stdout + proc.stderr


if __name__ == "__main__":
    pytest.main([__file__])
