# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""An Anthropic stall still names the model, through the shared stop-or-stall classifier.

``AnthropicModel`` classified a timeout with its own copy of
``stream_abort.stop_or_stall_error`` and a ``_stall_error`` that put the
model's name in front of the shared stall message.  It now calls
``stop_or_stall_error`` with that name as the *label*.  A real local
Messages endpoint sends the response headers and then nothing, so the
stream's watchdog aborts it as stalled.
"""

from __future__ import annotations

import threading

import pytest

from kiss.core.models.anthropic_model import AnthropicModel
from kiss.core.models.stream_abort import is_stall_error
from kiss.tests.core.models.anthropic_sse_harness import ScriptedAnthropicServer

_MODEL = "claude-stall-label-under-test"


def test_a_stalled_anthropic_stream_names_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """The retryable stall error starts with the model's name and is still a stall."""
    # Headers, then no body byte until the server stops.
    with ScriptedAnthropicServer([], hold=threading.Event()) as server:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", server.base_url)
        model = AnthropicModel(
            _MODEL, api_key="local", model_config={"stream_stall_timeout": 1.0}
        )
        model.initialize("Say hello.")
        try:
            with pytest.raises(TimeoutError) as caught:
                model.generate()
        finally:
            model.client.close()

    assert str(caught.value).startswith(
        f"Anthropic model {_MODEL}: Model stream stalled: no data received for 1s"
    ), str(caught.value)
    assert is_stall_error(caught.value)
