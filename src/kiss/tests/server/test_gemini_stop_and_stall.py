# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `gemini_endpoint` fixture is imported from
# gemini_sse_harness and injected via test parameters)
"""End-to-end tests: a quiet Gemini stream must be stoppable and must time out.

Finding **I2** of ``tmp/audit/03-core-models-c.md``: Gemini was the only
network adapter that iterated its stream bare — no
:func:`kiss.core.models.stream_abort.stop_aware_events`, no stop event,
and a ``genai.Client`` built with no timeout at all, so
``model_config["stream_stall_timeout"]`` (which every other adapter
honours) was silently ignored.  A user pressing Stop while the stream
was quiet therefore waited for the SDK's own — effectively unbounded —
streaming timeout, exactly the dead-Stop-button regression
``reports/stop_button_delay_2026-08-05.html`` documents for Anthropic.

The tests use no mocks, patches or test doubles: a real
``ThreadingHTTPServer`` speaks the genuine Gemini SSE wire format to the
real ``google-genai`` SDK (see :mod:`gemini_sse_harness`), the stop event
is bound the way ``task_runner`` binds it (by assigning
``JsonPrinter._thread_local.stop_event`` on the calling thread), and the
server then simply stops writing.
"""

from __future__ import annotations

import threading
import time

import pytest

from kiss.core.models.gemini_model import GeminiModel
from kiss.server.json_printer import JsonPrinter
from kiss.tests.core.models.gemini_sse_harness import (  # noqa: F401
    GeminiScript,
    chunk,
    gemini_endpoint,
    text_part,
)
from kiss.tests.core.models.test_gemini_stop_and_stall import _DEADLINE, _MODEL

_UNREACHABLE_STALL = 120.0


class TestStopAbortsQuietGeminiStream:
    """Stop must unblock a Gemini stream that has gone silent."""

    def test_stop_raises_keyboard_interrupt_quickly(
        self, monkeypatch: pytest.MonkeyPatch,
        gemini_endpoint: tuple[str, GeminiScript],
    ) -> None:
        """One chunk arrives, then silence; Stop must land within seconds."""
        base_url, script = gemini_endpoint
        script.play([chunk([text_part("Working on it")])], after="silent")
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", base_url)
        consumed = threading.Event()
        model = GeminiModel(
            _MODEL,
            api_key="test-key",
            model_config={"stream_stall_timeout": _UNREACHABLE_STALL},
            token_callback=lambda token: consumed.set(),
        )
        model.initialize("Explain the stop button.")

        stop_event = threading.Event()
        printer = JsonPrinter()
        outcome: dict[str, object] = {}

        def target() -> None:
            printer._thread_local.stop_event = stop_event
            try:
                outcome["result"] = model.generate()
            except BaseException as exc:  # noqa: BLE001 — reported to the test
                outcome["error"] = exc
            finally:
                printer._thread_local.stop_event = None
            outcome["finished_at"] = time.monotonic()

        worker = threading.Thread(target=target, daemon=True)
        worker.start()
        try:
            try:
                assert consumed.wait(timeout=_DEADLINE), "the client never consumed the chunk"
                assert worker.is_alive(), "generate() returned before the Stop"
                stopped_at = time.monotonic()
            finally:
                stop_event.set()
                worker.join(_DEADLINE)
                ended_by_stop = not worker.is_alive()
            assert ended_by_stop, (
                f"generate() still running {_DEADLINE}s after Stop — the stop "
                f"event never reaches the Gemini stream"
            )
        finally:
            # Pass or fail, free the silent handler so a generate() the Stop
            # missed returns; a raise here chains the original failure.
            script.release.set()
            worker.join(_DEADLINE)
            if worker.is_alive():
                raise AssertionError("generate() still running after the endpoint was released")
        assert isinstance(outcome.get("error"), KeyboardInterrupt)
        elapsed = float(outcome["finished_at"]) - stopped_at  # type: ignore[arg-type]
        assert elapsed < 5.0, f"Stop took {elapsed:.1f}s to land"
