# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the convenience agents of :mod:`kiss.agents.kiss`.

``prompt_refiner_agent`` names its model without an endpoint, so OpenAI's
row of the provider registry is pointed at a scripted local server
(registry data, as the model updater's tests do); no code is patched.
"""

from __future__ import annotations

import dataclasses

import pytest

from kiss.agents import prompt_refiner_agent
from kiss.core import config as config_module
from kiss.core.models import model_info
from kiss.tests.agents.sorcar.local_model_server import MODEL
from kiss.tests.core.models import openai_sse_harness as sse


def test_the_refiner_is_sent_both_templates_and_the_trajectory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each of the refiner's three inputs fills its own section of the prompt."""
    answer = {"type": "message", "content": [{"type": "output_text", "text": "REFINED {x}"}]}
    done = sse.responses_event("response.completed", {"response": {"output": [answer]}})
    with sse.ScriptedOpenAIServer(lambda request: sse.Reply(sse_chunks=[done])) as server:
        providers = tuple(
            dataclasses.replace(p, base_url=server.base_url) if p.name == "openai" else p
            for p in model_info.OPENAI_COMPATIBLE_PROVIDERS)
        monkeypatch.setattr(model_info, "OPENAI_COMPATIBLE_PROVIDERS", providers)
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, "OPENAI_API_KEY", "sk-local")
        refined = prompt_refiner_agent("ORIGINAL {x}", "PREVIOUS {x}", "TRAJECTORY", MODEL)
    assert refined == "REFINED {x}"
    (request,) = server.requests
    (part,) = request.body["input"][0]["content"]
    for title, value in (("Original Prompt Template", "ORIGINAL {x}"),
                         ("Previous Prompt Template", "PREVIOUS {x}"),
                         ("Agent Trajectory", "TRAJECTORY")):
        assert f"## {title} ##\n<user_input>\n{value}\n</user_input>" in part["text"]
