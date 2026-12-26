# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The ``skill`` tool's definition tells the model which skills exist (T216).

The definition of the tool is the only place the names and descriptions
of the configured skills are sent to a model.  They were written into the
tool's docstring below its first line, and only that line is sent as the
description of a tool that declares no schema, so the model was told to
pick a name "exactly as listed in available_skills" and given no list.

A real ``SorcarAgent`` run against the scripted local model server; no
test doubles.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve

#: Longest description of a function some OpenAI and Azure OpenAI models
#: accept: a longer one fails the whole request with HTTP 400.
_LONGEST_FUNCTION_DESCRIPTION = 1024


def test_the_model_is_sent_the_names_and_descriptions_of_the_skills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Empty homes of this test hide the skills of the user who runs it.
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("KISS_HOME", str(home / ".kiss"))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # what Path.home() reads on Windows
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    project = tmp_path / "project"
    purposes = {f"skill-{i}": f"Use for the task number {i}. " * 5 for i in range(12)}
    for name, purpose in purposes.items():
        (project / ".kiss" / "skills" / name).mkdir(parents=True)
        (project / ".kiss" / "skills" / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {purpose}\n---\nBODY-OF-{name}\n", encoding="utf-8"
        )
    with serve([finish_body("<p>ok</p>", prompt_tokens=500)]) as (url, requests):
        result = SorcarAgent("skill-catalog").run(
            prompt_template="Say ok.",
            model_name=MODEL,
            work_dir=str(project),
            max_steps=2,
            max_budget=1.0,
            model_config={"base_url": url, "api_key": "local"},
            use_memory=False,
            verbose=False,
            web_tools=False,
            tool_profile="skills",
        )
    assert yaml.safe_load(result)["success"] is True
    (tool,) = [t["function"] for t in requests[0]["tools"] if t["function"]["name"] == "skill"]
    listed = tool["parameters"]["properties"]["name"]["description"]
    for name, purpose in purposes.items():
        entry = f"<name>{name}</name>\n<description>{purpose.strip()}</description>"
        assert entry in listed, f"the model is not told that {name} exists"
    assert "BODY-OF-" not in str(tool), "a skill's instructions are sent only when it is loaded"
    # The list is as long as the user's skills are many: it is kept out of
    # the description of the function, which has a limit.
    assert len(listed) > _LONGEST_FUNCTION_DESCRIPTION >= len(tool["description"])
    assert "available_skills" in tool["description"]
