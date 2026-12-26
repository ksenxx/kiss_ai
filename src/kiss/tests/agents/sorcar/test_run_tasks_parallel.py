# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The ``run_parallel`` tool is offered by a ``SorcarAgent`` left at its default.

The explicit ``_is_parallel`` True/False cases live in
``test_run_parallel_integration.py``; this module keeps the one case that
sets nothing.

No mocks, patches, fakes, or test doubles.  All tests exercise the real
SorcarAgent code path.
"""

from __future__ import annotations

from kiss.agents.sorcar.sorcar_agent import SorcarAgent


def test_run_parallel_tool_included_by_default() -> None:
    """An agent whose ``_is_parallel`` was never set offers run_parallel."""
    agent = SorcarAgent("test")
    agent._use_web_tools = False
    names = [getattr(t, "__name__", "") for t in agent._get_tools()]
    assert "run_parallel" in names
