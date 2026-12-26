# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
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

import pytest

from kiss.core.models.gemini_model import GeminiModel
from kiss.tests.core.models.gemini_sse_harness import (
    GeminiScript,
    chunk,
    text_part,
)
from kiss.tests.core.models.test_gemini_event_level_stall import _run_bounded

_MODEL = "gemini-stop-under-test"


_DEADLINE = 20.0


_SHORT_STALL = 2.0


def _make_model(
    monkeypatch: pytest.MonkeyPatch, base_url: str, stall_timeout: float,
) -> GeminiModel:
    """Build a real ``GeminiModel`` whose stream goes to the local endpoint."""
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", base_url)
    tokens: list[str] = []
    model = GeminiModel(
        _MODEL,
        api_key="test-key",
        model_config={"stream_stall_timeout": stall_timeout},
        token_callback=tokens.append,
    )
    model.initialize("Explain the stop button.")
    return model


class TestStallRaisesRetryableTimeout:
    """A stalled Gemini stream must raise the retryable ``TimeoutError``."""

    def test_stall_timeout_is_honoured(
        self, monkeypatch: pytest.MonkeyPatch,
        gemini_endpoint: tuple[str, GeminiScript],
    ) -> None:
        """``stream_stall_timeout`` must end a silent stream, with no Stop."""
        base_url, script = gemini_endpoint
        script.play([chunk([text_part("Working on it")])], after="silent")
        model = _make_model(monkeypatch, base_url, _SHORT_STALL)

        error, elapsed = _run_bounded(model)

        assert isinstance(error, TimeoutError), f"got {error!r}"
        assert "stall" in str(error).lower()
        assert elapsed < _SHORT_STALL + 6.0, f"stall took {elapsed:.1f}s"
