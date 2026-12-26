# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``run_agent``'s ``max_budget`` / ``timeout`` arguments: every shape a caller can pass.

Audit 2026-10-30 (S6), SIMP: ``_parse_number`` lost its ``"no"``
sentinel (a string stored in the float variable to mean "not a
number").  These pin the parse through the real ``run_agent`` tool,
whose planning refuses a bad number before anything is dispatched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.agent_dispatch import (
    DEFAULT_AGENT_PATH,
    DEFAULT_DISPATCH_TIMEOUT_SECONDS,
    make_run_agent_tool,
    plan_run_agent,
)


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (True, "max_budget must be a number, got True."),
        (False, "max_budget must be a number, got False."),
        ("cheap", "max_budget must be a number, got 'cheap'."),
        ([1], "max_budget must be a number, got [1]."),
        (10**400, f"max_budget must be a number, got {10**400!r}."),
        ("1e999", "max_budget must be a positive finite number, got '1e999'."),
        (" -2 ", "max_budget must be a positive finite number, got ' -2 '."),
        (0, "max_budget must be a positive finite number, got 0."),
    ],
)
def test_a_bad_number_is_refused_before_dispatch(tmp_path: Path, value: Any, error: str) -> None:
    run_agent = make_run_agent_tool(str(tmp_path))
    assert run_agent("task", DEFAULT_AGENT_PATH, max_budget=value) == f"Error: {error}"


def test_a_good_number_and_a_blank_one_pass_the_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    # The plan the tool dispatches: nothing is started, so no daemon and no detached
    # job can make the outcome depend on timing.  A blank is no value: the budget is
    # left to the daemon and the call blocks for the default time.  A model's tool
    # call can pass any JSON value, so the value is typed as such.
    value: Any
    for value, budget, timeout in (
        (" 2.5 ", 2.5, 2.5), (3, 3.0, 3.0), (0.25, 0.25, 0.25),
        ("", None, DEFAULT_DISPATCH_TIMEOUT_SECONDS),
        ("   ", None, DEFAULT_DISPATCH_TIMEOUT_SECONDS),
        (None, None, DEFAULT_DISPATCH_TIMEOUT_SECONDS),
    ):
        plan = plan_run_agent(str(tmp_path), "task", DEFAULT_AGENT_PATH,
                              max_budget=value, timeout=value)
        assert isinstance(plan, dict), plan
        assert (plan["budget"], plan["timeout"]) == (budget, timeout), value
