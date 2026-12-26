# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Sorcar-side checks that the core/sorcar layer split stayed intact.

``relentless_agent``, ``useful_tools``, ``docker_tools`` and
``docker_manager`` used to live in ``src/kiss/core/``.  They are agent
*machinery*, not framework primitives, and three of them are only ever
consumed by :class:`~kiss.agents.sorcar.sorcar_agent.SorcarAgent`, so
they now live in ``src/kiss/agents/sorcar/``.

The core-only half of this invariant (no core source mentions the moved
modules; every core module imports and works with ``kiss.agents``
blocked) lives in
``kiss.tests.core.test_core_sorcar_layer_separation``, which also owns
the shared helpers imported below.  The tests here exercise the sorcar
side: the moved modules exist in their new home, resolve at runtime,
and ``SorcarAgent`` still wires them up.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kiss.agents.sorcar.exec_bridge import ExecBridge
from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.core.kiss_error import KISSError
from kiss.tests.core.test_core_sorcar_layer_separation import MOVED_MODULES, _run_isolated


def test_sorcar_still_owns_the_moved_modules_at_runtime() -> None:
    """The relocated classes import from their new home and the old paths are gone."""
    result = _run_isolated(
        """
        import importlib.util

        from kiss.agents.sorcar.docker_manager import DockerManager
        from kiss.agents.sorcar.docker_tools import DockerTools
        from kiss.agents.sorcar.relentless_agent import RelentlessAgent
        from kiss.agents.sorcar.useful_tools import UsefulTools

        for cls in (RelentlessAgent, UsefulTools, DockerTools, DockerManager):
            print(cls.__module__)
        """,
        f"""
        for module in {MOVED_MODULES!r}:
            if importlib.util.find_spec("kiss.core." + module) is not None:
                print("LEFT_BEHIND", module)
        """,
    )
    assert result.returncode == 0, result.stderr
    for module in MOVED_MODULES:
        assert f"kiss.agents.sorcar.{module}" in result.stdout
    assert "LEFT_BEHIND" not in result.stdout


def test_relentless_agent_lazy_imports_resolve(tmp_path: Path) -> None:
    """A sandboxed run resolves the in-function imports of the sandbox managers.

    ``RelentlessAgent.run`` imports ``DockerManager`` and ``ExecBridge``
    only when a sandbox is asked for, so a stale path there passes every
    local run.  An exec bridge nobody answers gets past both imports and
    fails in the bridge's own connection probe, before any model call.
    """
    with pytest.raises(KISSError, match="Exec bridge http://127.0.0.1:9 is not answering"):
        RelentlessAgent("lazy-imports").run(
            model_name="gpt-4o-mini", prompt_template="x", work_dir=str(tmp_path),
            docker_image="exec:http://127.0.0.1:9", max_steps=1, max_budget=0.01,
            verbose=False,
        )


def test_get_tools_serves_file_tools_from_sorcar() -> None:
    """``SorcarAgent._get_tools()`` must hand back the relocated tools.

    This is the real wiring check: the previous tests prove the modules
    *moved*, this one proves the agent still *uses* them.  Both branches
    of ``_get_tools`` are exercised, because the docker branch reaches
    ``docker_tools`` through a lazy in-function import that no static
    scan can validate.  Every returned file tool must be a bound method
    of a class defined under ``kiss.agents.sorcar``.
    """
    from kiss.agents.sorcar.docker_tools import DockerTools
    from kiss.agents.sorcar.sorcar_agent import SorcarAgent
    from kiss.agents.sorcar.useful_tools import UsefulTools

    assert issubclass(SorcarAgent, RelentlessAgent)

    file_tools = ("Read", "Edit", "Write")

    agent = SorcarAgent("layer-wiring")
    # Keep the browser out of it; WebUseTool would spawn Chromium.
    agent._use_web_tools = False

    local_tools = {t.__name__: t for t in agent._get_tools()}
    for name in file_tools:
        owner = getattr(local_tools[name], "__self__", None)
        assert isinstance(owner, UsefulTools), (
            f"local {name} is not served by kiss.agents.sorcar.useful_tools"
        )
    # Bash is a thin wrapper around ``UsefulTools.Bash``; it keeps the
    # wrapped function's module, which must still be inside sorcar.
    assert local_tools["Bash"].__module__.startswith("kiss.agents.sorcar.")

    # A sandbox manager flips _get_tools onto the docker branch; DockerTools
    # only stores its callables, so an unconnected exec bridge is enough.
    agent.docker_manager = ExecBridge("exec:http://127.0.0.1:9")
    docker_tools = {t.__name__: t for t in agent._get_tools()}
    for name in file_tools:
        owner = getattr(docker_tools[name], "__self__", None)
        assert isinstance(owner, DockerTools), (
            f"docker {name} is not served by kiss.agents.sorcar.docker_tools"
        )

    for registry in (local_tools, docker_tools):
        for name in file_tools:
            owner = registry[name].__self__  # type: ignore[attr-defined]
            assert type(owner).__module__.startswith("kiss.agents.sorcar."), (
                f"{name} escaped the sorcar layer: {type(owner).__module__}"
            )
