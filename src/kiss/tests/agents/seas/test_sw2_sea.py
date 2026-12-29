# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test of the bundled ``/sw2`` agent (:mod:`kiss.agents.seas.sw2.sw2_sea`)."""

from __future__ import annotations

from pathlib import Path

from kiss.agents.seas.sw2.sw2_sea import Sw2Sea
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.sea_commands import evaluate_sea
from kiss.tests.agents.seas.sea_contract import tool_names
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve


def test_the_model_gets_no_system_prompt(tmp_path: Path) -> None:
    """A real run with the SEA's settings sends the task and the tools, and no system message."""
    run = evaluate_sea([Sw2Sea()], "Say hello.")
    with serve([finish_body("<p>hello</p>", prompt_tokens=100)]) as (url, requests):
        ChatSorcarAgent("sw2-test").run(
            prompt_template=run.prompt,
            model_name=MODEL,
            work_dir=str(tmp_path),
            max_steps=2,
            max_budget=1.0,
            model_config=run.settings["model_config"] | {"base_url": url, "api_key": "local"},
            use_memory=run.settings["use_memory"],
            web_tools=False,
            current_editor_file="/somewhere/open.py",
            system_prompt_hook=run.system_prompt_hook,
            tools_hook=run.tools_hook,
            verbose=False,
        )
    assert len(requests) == 1
    messages = requests[0]["messages"]
    assert [m["role"] for m in messages] == ["user"], messages
    assert "Say hello." in str(messages[0]["content"])
    assert {"Bash", "Edit", "finish"} <= tool_names(requests[0])
