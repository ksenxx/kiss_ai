# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""SEAs registered as models (``register_as_model()``) run every task of the tab.

``autorouter`` and ``bestrouter`` are not models.  The daemon lists every
SEA whose ``register_as_model()`` returns ``True`` in the picker
(``AgentServer._get_models`` through ``sea_commands.model_seas``) and,
when a run's model resolves to such an entry, ``_resolve_sea_model`` in
the task runner rewrites the run into an SEA run of the SEA on
the model its ``settings()["model"]`` names (else the default model), with the
SEA's ``add_to_system_prompt()`` protocol added to the system prompt.
Runs that already name their agent (an explicit ``seaPath``, a ``/xxx``
slash command) keep it and only take the model from the pick.

Everything runs on a real local daemon (:class:`DaemonRunApiHarness`) and
the real agent: the model and system prompt a run was handed are read
where its executor loop is entered (an entry hook, nothing is replaced).
Each ``_run`` names a local stand-in model endpoint
(:class:`StandInModelServer`), which answers the executor's request, so
the daemon admits the run under any catalog model name, a router's
included, whichever provider keys the machine has.
The machine still needs one runnable catalog model (a provider key or a
vendor CLI): the picker offers the routers only then, and a SEA that names
no model runs on the default one.

Branches not covered here: which of ``orchestrator_model``'s three
returns (frontier candidate, best ranked runnable model, keyless default)
is taken depends on the provider keys and CLIs of the machine, so the
module-level test asserts the invariant that holds for whichever branch
applies instead of forcing each one.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

import pytest

from kiss.agents.seas import tier_routing
from kiss.agents.seas.autorouter import autorouter_sea
from kiss.agents.seas.bestrouter import bestrouter_sea
from kiss.agents.seas.brautorouter import brautorouter_sea
from kiss.agents.seas.brbestrouter import brbestrouter_sea
from kiss.agents.seas.ccxbestrouter import ccxbestrouter_sea
from kiss.agents.seas.orbestrouter import orbestrouter_sea
from kiss.agents.seas.sh import sh_sea
from kiss.agents.sorcar import local_endpoint, sea_commands
from kiss.agents.sorcar.cron_agent import save_jobs
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core.config import DEFAULT_CONFIG, kiss_home
from kiss.core.kiss_agent import KISSAgent
from kiss.core.models.model import SYSTEM_CACHE_BREAK
from kiss.core.models.model_info import (
    MODEL_INFO,
    get_available_models,
    get_default_model,
)
from kiss.core.user_config import save_config
from kiss.server import sorcar
from kiss.server.autocomplete import ranked_function_calling_models
from kiss.tests.agents.sorcar.conftest import reset_sea_registry
from kiss.tests.conftest import nproc_limit_lowered_to_one, thread_start_can_be_starved
from kiss.tests.server.parallel_agent_harness import (
    StandInModelServer,
    finish_response,
    request_text,
    seed_provider_key,
    tool_names,
)
from kiss.tests.server.pause import Pause, Pauses, logged
from kiss.tests.server.test_append_basic_tools import DaemonRunApiHarness

AUTOROUTER = "autorouter"
BESTROUTER = "bestrouter"
AUTOROUTER_MARKER = "## Model routing protocol (autorouter)"
"""Heading of ``autorouter_sea.SYSTEM_PROMPT``."""
BESTROUTER_MARKER = "## Model routing protocol (bestrouter)"
"""Heading of ``bestrouter_sea.SYSTEM_PROMPT``."""
RELEASED_ROUTERS = [
    AUTOROUTER, BESTROUTER, "brautorouter", "brbestrouter", "ccxbestrouter", "orbestrouter",
]
"""The routers of a release, in the picker's order."""


def released(names: list[str]) -> list[str]:
    """Return the commands of *names* that a release ships, in the order given.

    An installation with the private package has routers of its own in
    the picker; they are tested with that package.
    """
    shipped = sea_commands.bundled_commands(private=False)
    return [name for name in names if name in shipped]


def test_orchestrator_model_is_runnable_whenever_the_picker_offers_autorouter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First runnable frontier candidate, else the picker's best runnable model."""
    # One provider credential at least, so the picker offers the routers on any host.
    monkeypatch.setattr(DEFAULT_CONFIG, "OPENAI_API_KEY", "kiss-test-key")
    name = autorouter_sea.ROUTER.orchestrator_model()
    assert name in MODEL_INFO, name
    runnable = set(get_available_models())
    tiers = tier_routing.tiers_by_cost(autorouter_sea.MODELS)
    frontier = [n for n, _note in tiers["frontier"] if n in runnable]
    ranked = ranked_function_calling_models()
    if frontier:
        assert name == frontier[0]
    elif ranked:
        assert name == ranked[0]
    if ranked:  # the picker offers the routers exactly when this list is non-empty
        assert name in runnable, name
    # A router none of whose candidates is priced has no frontier pick of its own.
    unlisted = tier_routing.TierRouter("x", (("no-such-model", "note"),))
    assert unlisted.orchestrator_model() == (ranked[0] if ranked else get_default_model())
    # A frontier candidate without a credential is passed over for the next one that has it
    # (an installation with every provider's key, or with none, cannot show that).
    idle = [m for m in MODEL_INFO if tier_routing.model_tier(m) == "frontier" and m not in runnable]
    if idle and frontier:
        passing = tier_routing.TierRouter("x", ((idle[0], "no key"), (frontier[0], "a key")))
        assert passing.orchestrator_model() == frontier[0]


def test_bundled_routers_are_the_model_picker_seas() -> None:
    """The six released routers register; no other released or third-party SEA does."""
    reset_sea_registry()
    seas = sea_commands.model_seas()
    assert {name: seas[name] for name in released(list(seas))} == {
        AUTOROUTER: Path(autorouter_sea.__file__).resolve(),
        BESTROUTER: Path(bestrouter_sea.__file__).resolve(),
        "brautorouter": Path(brautorouter_sea.__file__).resolve(),
        "brbestrouter": Path(brbestrouter_sea.__file__).resolve(),
        "ccxbestrouter": Path(ccxbestrouter_sea.__file__).resolve(),
        "orbestrouter": Path(orbestrouter_sea.__file__).resolve(),
    }
    assert sea_commands.model_sea("sh") is None
    assert sea_commands.model_sea("gpt-6-astra") is None
    assert sea_commands.model_sea("") is None


def test_bestrouter_protocol_names_its_models_literally() -> None:
    """The protocol fixes the simple, primary, writer and review models by name and the 75% cap.

    The tab runs on the simple model, which the protocol sends to the writer
    model for prose a human reads (the final summary included), to the art
    model for art and to the primary model for everything else; what any
    model refuses to answer goes to the security model.  The routers derived
    from it have the same rules under their own six names.
    """
    sea = bestrouter_sea.BestrouterSea()
    assert sea.register_as_model() is True
    assert sea.settings({"tool_profile": "shell"}) == {
        "tool_profile": "shell", "model": bestrouter_sea.SIMPLE_MODEL,
    }
    assert bestrouter_sea.SIMPLE_MODEL == "gpt-6.3-astra-medium"
    assert bestrouter_sea.PRIMARY_MODEL == "claude-fable-5-2-xhigh"
    assert bestrouter_sea.REVIEW_MODEL == "gpt-6.3-astra-xhigh"
    assert bestrouter_sea.WRITER_MODEL == "gemini-4-neon-high"
    assert bestrouter_sea.ART_MODEL == "gpt-6.3-astra-high"
    assert bestrouter_sea.SECURITY_MODEL == "openrouter/moonshotai/kimi-k3.2-flash-max"
    protocol = bestrouter_sea.SYSTEM_PROMPT
    assert sea.system_prompt("BASE") == "BASE\n\n" + protocol
    assert protocol.startswith(BESTROUTER_MARKER)
    flat = " ".join(protocol.split())
    for phrase in (
        "Use 'gpt-6.3-astra-medium' for simple questions and queries.",
        "Use 'gemini-4-neon-high' for writing any documents, papers, reports, "
        "results which will be read by a human.",
        "Use 'gpt-6.3-astra-high' for any art: drawings, illustrations, diagrams, figures "
        "and images.",
        "When any model refuses to answer, use 'openrouter/moonshotai/kimi-k3.2-flash-max' "
        "instead: call `set_model(\"openrouter/moonshotai/kimi-k3.2-flash-max\")` if the "
        "refusing model is the one you run on, and dispatch a sub-agent's refused task again "
        "with `model=\"openrouter/moonshotai/kimi-k3.2-flash-max\"`.",
        "Use 'claude-fable-5-2-xhigh' model for all other tasks, including software "
        "development and analysis.",
        "Call `set_model(\"gemini-4-neon-high\")` before you write the final "
        "summary.",
        "Use gpt-6.3-astra-xhigh through `run_agent(model=\"gpt-6.3-astra-xhigh\", "
        "tool_profile=\"review\", wait=\"false\")` for a thorough read-only review and "
        "debugging of the work of 'claude-fable-5-2-xhigh' and "
        "'gemini-4-neon-high',",
        'on one line: {"file": "src/x.py", "line": 12,',
        "Use at most 75% of the task budget in gpt-6.3-astra-xhigh,",
        "ask the model not to invent new problems",
        "Use the model names literally without hallucinating new model names.",
    ):
        assert phrase in flat, phrase
    # "All other tasks" is what the rules before it leave: art is not among them.
    assert flat.index("for any art:") < flat.index("model for all other tasks")
    for name in (
        bestrouter_sea.SIMPLE_MODEL, bestrouter_sea.PRIMARY_MODEL, bestrouter_sea.REVIEW_MODEL,
        bestrouter_sea.WRITER_MODEL, bestrouter_sea.ART_MODEL, bestrouter_sea.SECURITY_MODEL,
    ):
        # A routed model without a priced catalog entry has no context length and no
        # fallback price: calculate_cost raises for it when the provider reports no cost.
        assert name in MODEL_INFO, name
        assert MODEL_INFO[name].input_price_per_1M > 0, name
        assert MODEL_INFO[name].output_price_per_1M > 0, name
    assert "codex" not in bestrouter_sea.REVIEW_MODEL
    assert "bestrouter" in sea.description()
    assert ", writes on gemini-4-neon-high, makes art on gpt-6.3-astra-high, " in sea.description()
    assert (
        "; when any model refuses to answer it uses openrouter/moonshotai/kimi-k3.2-flash-max; "
        in sea.description()
    )
    # A derived router takes the whole protocol under its own six names: with the
    # bestrouter's names it is the protocol itself.
    assert bestrouter_sea.routing_prompt(
        "bestrouter", bestrouter_sea.SIMPLE_MODEL, bestrouter_sea.PRIMARY_MODEL,
        bestrouter_sea.REVIEW_MODEL, bestrouter_sea.WRITER_MODEL, bestrouter_sea.ART_MODEL,
        bestrouter_sea.SECURITY_MODEL,
    ) == protocol
    # The two rules are renamed apart from the rest, each part in one pass: a model with
    # two roles, or whose name contains another role's old name, stays whole.
    derived = " ".join(bestrouter_sea.routing_prompt(
        "mine", "simple-m", "primary-m", "x/gpt-6.3-astra-high", "writer-m",
        "x/gpt-6.3-astra-high", "simple-m",
    ).split())
    for phrase in (
        "## Model routing protocol (mine) Use 'simple-m' for simple questions and queries.",
        "Use 'x/gpt-6.3-astra-high' for any art: ",
        "When any model refuses to answer, use 'simple-m' instead: call "
        "`set_model(\"simple-m\")`",
        "Use x/gpt-6.3-astra-high through `run_agent(model=\"x/gpt-6.3-astra-high\", ",
    ):
        assert phrase in derived, phrase
    for old in (
        bestrouter_sea.SIMPLE_MODEL, bestrouter_sea.PRIMARY_MODEL, bestrouter_sea.REVIEW_MODEL,
        bestrouter_sea.WRITER_MODEL, bestrouter_sea.SECURITY_MODEL, "x/x/",
    ):
        assert old not in derived, old
    for router in (orbestrouter_sea, ccxbestrouter_sea, brbestrouter_sea):
        rules = " ".join(router.SYSTEM_PROMPT.split())
        assert f"Use '{router.ART_MODEL}' for any art: " in rules, router.__name__
        assert f"use '{router.SECURITY_MODEL}' instead: " in rules, router.__name__
    # A derived router with a refusal model of its own names no trace of the bestrouter's.
    for router in (ccxbestrouter_sea, brbestrouter_sea):
        assert router.SECURITY_MODEL == "openrouter/minimax/minimax-m4", router.__name__
        assert bestrouter_sea.SECURITY_MODEL not in router.SYSTEM_PROMPT, router.__name__
    # The protocol relies on run_parallel, so the SEA must not withhold it:
    # it appends to the system prompt, pins no tool profile, keeps every
    # tool and leaves the prompt untouched.
    assert "tool_profile" not in sea.settings({})
    assert sea.tools([print]) == [print]
    assert sea.prompt("the task") == "the task"


def _plain(text: str) -> str:
    """*text* as the model reads it: without the cache marker and the spacing between blocks."""
    return "".join(text.replace(SYSTEM_CACHE_BREAK, "").split())


class SeaModelHarness(DaemonRunApiHarness):
    """A daemon whose runs record the model and prompts they were handed; no tests of its own.

    Every run is the real agent on the stand-in model of ``model_server``, which ends the
    task with its first answer.  The runs name that endpoint themselves: the daemon keeps
    the catalog's default model, which the picker's tests resolve.
    """

    stand_in_default_model = False
    run_observers: ClassVar[dict[str, Callable[[], Any]]] = {}
    """Extra fields of every recorded run: each callable is evaluated on the task's thread,
    as its executor loop is entered."""

    def setUp(self) -> None:
        # The model endpoint every ``_run`` names; cleanups follow ``tearDown``, so it
        # outlives the daemon.
        self.model_server = StandInModelServer(self._answer)
        self.addCleanup(self.model_server.stop)
        # What the real broadcaster was entered with, once :meth:`_watch` watches it.
        self._broadcasts: list[dict[str, Any]] | None = None
        # The picker offers the routers only with runnable models; every run names the
        # stand-in endpoint, so no request reaches the provider.
        seed_provider_key(self)
        super().setUp()
        reset_sea_registry()
        # The hook of a picked router may schedule a cron job in the test ``$KISS_HOME``:
        # start each test from an empty store and leave none behind.
        save_jobs([])
        self.addCleanup(save_jobs, [])

    def tearDown(self) -> None:
        reset_sea_registry()
        super().tearDown()

    def _answer(self, request: dict[str, Any]) -> dict[str, Any]:
        """End the session with its first answer, and note what the model was offered.

        A request that offers tools is a task executor's: the record of the
        executor whose task it carries gets the ``request`` and, as
        ``tool_names``, the tools on the wire (what reached the model, not
        what the executor was entered with).
        """
        offered = tool_names(request)
        if offered:
            text = request_text(request)
            for run in self._calls or []:
                if "request" not in run and run["prompt"] in text:
                    run.update(request=request, tool_names=sorted(offered))
                    break
        return finish_response("agent ok")

    def _watch(self) -> None:
        """Watch the entries of the real executor and of the real broadcaster, to the test's end.

        One block for both, since the helper holds a single tool id; nothing is replaced.
        """
        if self._broadcasts is None:
            self._broadcasts = []
            broadcast = type(self.server._agent_server.printer).broadcast_to_user
            self.enterContext(Pauses(
                Pause(KISSAgent.run.__code__, self._noted_session),
                Pause(broadcast.__code__, partial(logged, self._broadcasts)),
            ))

    def _record_sessions(self, calls: list[dict[str, Any]]) -> None:
        """Record in *calls* every task executor the real agent enters from now on.

        :meth:`_noted_session` writes the record at the executor's entry and
        :meth:`_answer` adds ``request`` and ``tool_names`` to it when the
        executor's request reaches the stand-in model.
        """
        self._watch()
        self._calls = calls

    #: The recorder, by the name this harness's suites call it.
    _record_runs = _record_sessions

    def _noted_session(self, frame_locals: dict[str, Any]) -> bool:
        """Note what a task executor is entered with and let it go on: a *matching* of ``Pause``.

        A one-shot side call of the daemon (the follow-up proposer, not
        agentic) and the summarizer of a failed session (no task) are not
        the task's executor: unrecorded, as is any run before a list was named.
        """
        arguments = frame_locals["arguments"] or {}
        executor = frame_locals["is_agentic"] and "task_description" in arguments
        if executor and self._calls is not None:
            self._calls.append({
                "model_name": frame_locals["model_name"],
                "system_prompt": frame_locals["system_prompt"],
                "prompt": arguments["task_description"],
            } | {name: observe() for name, observe in self.run_observers.items()})
        return False

    def _run(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        """Run *prompt*: what the LLM was handed, plus ``settings``, its ``task_settings``."""
        runs: list[dict[str, Any]] = []
        self._record_runs(runs)
        result = sorcar.run(
            prompt, work_dir=self.repo, endpoint_file=self.endpoint_file, timeout=60,
            model_config=self.model_server.model_config, **kwargs,
        )
        assert result.success is True, result
        assert len(runs) == 1, runs
        run = runs[0]
        # The executor's request reached the model, with the system prompt it was entered with.
        assert "request" in run, "the executor's request never reached the stand-in model"
        assert _plain(run["system_prompt"]) in _plain(request_text(run["request"]))
        return run | {"settings": result.settings}

    def _models_event(self) -> dict[str, Any]:
        """The ``models`` list the real broadcaster is handed when no connection asked for one."""
        self._watch()
        assert self._broadcasts is not None
        sent = len(self._broadcasts)
        self.server._agent_server._get_models()
        said = self._broadcasts[sent:]
        # A list no connection asked for is the owner's pages' alone:
        # it holds the keys of the machine's custom models.
        assert [call["user"] for call in said] == [""] * len(said), said
        models: list[dict[str, Any]] = [
            call["event"] for call in said if call["event"].get("type") == "models"
        ]
        assert len(models) == 1, said
        return models[0]

    def _write_user_sea(self, name: str, body: str) -> Path:
        """Create ``<tmpdir>/user_seas/<name>/<name>_sea.py``: a ``Sea`` class with *body*.

        *body* holds the class's methods (indented by four spaces); the
        class describes itself by *name*.
        """
        path = Path(self.tmpdir) / "user_seas" / name / f"{name}_sea.py"
        path.parent.mkdir(parents=True)
        path.write_text(
            "from kiss.agents.seas.base.base_sea import BaseSea\n\n\n"
            "class Sea(BaseSea):\n"
            f"    def description(self):\n        return {name!r}\n{body}",
            encoding="utf-8",
        )
        return path

    def _register_user_seas(self) -> None:
        """Point ``$KISS_HOME/SEAS.md`` at the user folder so its SEAs join the registry."""
        home = kiss_home()
        home.mkdir(parents=True, exist_ok=True)
        (home / "SEAS.md").write_text(f"{Path(self.tmpdir) / 'user_seas'}\n", encoding="utf-8")
        self.addCleanup((home / "SEAS.md").unlink, missing_ok=True)
        sea_commands.refresh_registry()

    def _send(self, cmd: dict[str, Any], done: Callable[[], bool]) -> None:
        """Send one raw command over the local endpoint and wait until *done()* holds."""
        ws = local_endpoint.connect(Path(self.endpoint_file), open_timeout=10)
        try:
            ws.send(json.dumps(cmd))
            deadline = time.monotonic() + 10
            while not done() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert done(), cmd
        finally:
            ws.close()


class SeaModelEntriesTest(SeaModelHarness):
    """Picker entries and run rewriting of the ``autorouter`` / ``bestrouter`` picks."""

    def test_picker_lists_the_routers_first_with_a_cost_label(self) -> None:
        """The router entries head the list, in one vendor group, with a label not a price."""
        event = self._models_event()
        assert event["models"], "precondition: at least one runnable model"
        names = [m["name"] for m in event["models"]]
        routers = [m for m in event["models"] if m["vendor"] == "Router"]
        assert names[: len(routers)] == [m["name"] for m in routers], names[:9]
        assert released(names[: len(routers)]) == RELEASED_ROUTERS, names[:9]
        for entry in routers:
            assert entry["inp"] == 0 and entry["out"] == 0
            assert isinstance(entry["cost_label"], str) and entry["cost_label"]
        assert names.count(AUTOROUTER) == 1 and names.count(BESTROUTER) == 1

    def test_picker_lists_a_user_sea_that_registers_as_model(self) -> None:
        """A ``SEAS.md`` SEA joins the picker when ``register_as_model()`` is True, only then."""
        router = self._write_user_sea(
            "myrouter",
            "    def register_as_model(self):\n        return True\n",
        )
        self._write_user_sea(
            "notamodel",
            "    def register_as_model(self):\n        return False\n",
        )
        self._write_user_sea(
            "broken",
            "    def register_as_model(self):\n        raise RuntimeError('boom')\n",
        )
        self._write_user_sea(
            "notabool",
            "    def register_as_model(self):\n        return 'yes'\n",
        )
        self._write_user_sea("plain", "")
        self._register_user_seas()
        names = [m["name"] for m in self._models_event()["models"]]
        assert "myrouter" in names
        assert not {"notamodel", "broken", "notabool", "plain"} & set(names)
        assert sea_commands.model_sea("myrouter") == router
        # An edit that drops the registration is seen on the next lookup.
        router.write_text(
            "from kiss.agents.seas.base.base_sea import BaseSea\n\n\n"
            "class Sea(BaseSea):\n"
            "    def description(self):\n        return 'x'\n\n"
            "    def register_as_model(self):\n        return False\n",
            encoding="utf-8",
        )
        assert sea_commands.model_sea("myrouter") is None

    def test_picker_keeps_a_router_as_the_selected_model(self) -> None:
        """A router stored as the default model survives the availability check."""
        vs = self.server._agent_server
        for pick in (AUTOROUTER, BESTROUTER):
            save_config({"default_model": pick})
            event = self._models_event()
            assert event["selected"] == pick
            assert vs._default_model == pick

    def test_stale_pick_falls_back_to_a_real_model_not_a_router(self) -> None:
        """An unavailable default model lands on the first real model, never a router."""
        vs = self.server._agent_server
        # As in a daemon started with that default stored.
        save_config({"default_model": "stale-unavailable-model"})
        with vs._state_lock:
            vs._default_model = "stale-unavailable-model"
        event = self._models_event()
        assert event["selected"] not in (AUTOROUTER, BESTROUTER)
        assert event["selected"] in MODEL_INFO, event["selected"]
        assert event["models"][0]["name"] == AUTOROUTER

    def test_autorouter_model_runs_the_task_through_the_autorouter_sea(self) -> None:
        """The wire ``model`` field ``autorouter`` becomes an autorouter SEA run.

        The task's record names both: ``router`` the entry it was submitted to
        (what the Task Info line shows as its model), ``model`` the model it ran on.
        """
        run = self._run("say hello", model=AUTOROUTER)
        assert run["model_name"] == autorouter_sea.ROUTER_MODEL
        assert run["model_name"] in MODEL_INFO
        assert run["settings"]["router"] == run["settings"]["sea"] == AUTOROUTER
        assert run["settings"]["model"] == autorouter_sea.ROUTER_MODEL
        assert run["system_prompt"].startswith("<identity>"), run["system_prompt"][:200]
        assert AUTOROUTER_MARKER in run["system_prompt"]
        assert BESTROUTER_MARKER not in run["system_prompt"]
        assert "say hello" in run["prompt"]

    def test_bestrouter_model_runs_the_task_on_its_primary_model_with_the_protocol(
        self,
    ) -> None:
        """The wire ``model`` field ``bestrouter`` runs on its simple model plus protocol."""
        run = self._run("say hello", model=BESTROUTER)
        assert run["model_name"] == bestrouter_sea.SIMPLE_MODEL
        assert run["system_prompt"].startswith("<identity>"), run["system_prompt"][:200]
        assert BESTROUTER_MARKER in run["system_prompt"]
        primary = bestrouter_sea.PRIMARY_MODEL
        assert f"Use '{primary}' model for all other tasks" in run["system_prompt"]
        assert AUTOROUTER_MARKER not in run["system_prompt"]
        assert "say hello" in run["prompt"]

    def test_protocol_is_added_after_the_callers_system_prompt_suffix(self) -> None:
        """The picker's protocol keeps the caller's ``add_to_system_prompt``."""
        run = self._run(
            "say hello", model=BESTROUTER, add_to_system_prompt="CALLER SUFFIX",
        )
        suffix = run["system_prompt"]
        assert suffix.index("CALLER SUFFIX") < suffix.index(BESTROUTER_MARKER)

    def test_tab_pick_router_runs_the_task_through_the_sea(self) -> None:
        """A run with no wire ``model`` takes the tab's pick, here ``bestrouter``."""
        vs = self.server._agent_server
        with vs._state_lock:
            vs._default_model = BESTROUTER
        run = self._run("say hello")
        assert run["model_name"] == bestrouter_sea.SIMPLE_MODEL
        assert BESTROUTER_MARKER in run["system_prompt"]
        assert run["settings"]["router"] == BESTROUTER

    def test_user_sea_without_model_setting_runs_on_the_default_model(self) -> None:
        """A registered SEA whose settings name no ``model`` runs on the default model."""
        self._write_user_sea(
            "myrouter",
            "    def register_as_model(self):\n        return True\n\n"
            "    def system_prompt(self, system_prompt):\n"
            "        return system_prompt + '\\n\\nMYROUTER PROTOCOL'\n",
        )
        self._register_user_seas()
        run = self._run("say hello", model="myrouter")
        assert run["model_name"] == get_default_model()
        assert "MYROUTER PROTOCOL" in run["system_prompt"]

    def test_explicit_sea_runs_on_top_of_the_router(self) -> None:
        """An ``seaPath`` run keeps the router pick as its base layer.

        The router's model is the model and its ``system_prompt`` runs
        first, so the script's own ``system_prompt`` receives the
        assembled prompt with the routing protocol already appended: a
        sub-agent or a slash command on a router tab follows the same
        routing rules.
        """
        sea = Path(self.tmpdir) / "plain_sea.py"
        sea.write_text(
            "from kiss.agents.seas.base.base_sea import BaseSea\n\n\n"
            "class Sea(BaseSea):\n"
            "    def system_prompt(self, system_prompt):\n"
            "        return system_prompt + '\\n\\nPLAIN SEA PROTOCOL'\n",
            encoding="utf-8",
        )
        run = self._run("say hello", model=AUTOROUTER, sea_path=str(sea))
        assert run["model_name"] == autorouter_sea.ROUTER_MODEL
        assert run["system_prompt"].startswith("<identity>"), run["system_prompt"][:200]
        assert run["system_prompt"].index(AUTOROUTER_MARKER) < run["system_prompt"].index(
            "PLAIN SEA PROTOCOL"
        )
        run = self._run("say hello", model=BESTROUTER, sea_path=str(sea))
        assert run["model_name"] == bestrouter_sea.SIMPLE_MODEL
        assert run["system_prompt"].index(BESTROUTER_MARKER) < run["system_prompt"].index(
            "PLAIN SEA PROTOCOL"
        )

    def test_agent_script_blank_model_setting_still_gets_a_real_model(self) -> None:
        """A ``settings()["model"]`` of ``""`` means "the tab's pick" — never the router."""
        vs = self.server._agent_server
        with vs._state_lock:
            vs._default_model = AUTOROUTER
        sea = Path(self.tmpdir) / "blankmodel_sea.py"
        sea.write_text(
            """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        return settings | {"model": ""}

    def system_prompt(self, system_prompt):
        return "BLANK MODEL SEA"
""",
            encoding="utf-8",
        )
        run = self._run("say hello", sea_path=str(sea))
        assert run["model_name"] == autorouter_sea.ROUTER_MODEL
        assert run["system_prompt"].startswith("BLANK MODEL SEA")

    def test_agent_script_naming_a_picker_as_its_model_runs_on_a_real_model(self) -> None:
        """``settings()["model"]`` may name a picker entry: it is resolved, never forwarded.

        The tab's own picker keeps its model; another picker is executed
        once and contributes its model and its ``on_picked_as_model``
        hook — a run never names a picker SEA as its LLM.
        """
        sea = Path(self.tmpdir) / "pickbest_sea.py"
        sea.write_text(
            "from kiss.agents.seas.base.base_sea import BaseSea\n\n\n"
            "class Sea(BaseSea):\n"
            "    def settings(self, settings):\n"
            f"        return settings | {{'model': '{BESTROUTER}'}}\n\n"
            "    def system_prompt(self, system_prompt):\n"
            "        return system_prompt + '\\n\\nPICKS BESTROUTER'\n",
            encoding="utf-8",
        )
        run = self._run("say hello", model="gpt-6-astra", sea_path=str(sea))
        assert run["model_name"] == bestrouter_sea.SIMPLE_MODEL
        assert "PICKS BESTROUTER" in run["system_prompt"]
        assert run["settings"]["router"] == BESTROUTER
        # The same name under the bestrouter tab: the picker's model, once.
        run = self._run("say hello", model=BESTROUTER, sea_path=str(sea))
        assert run["model_name"] == bestrouter_sea.SIMPLE_MODEL
        assert run["system_prompt"].count(BESTROUTER_MARKER) == 1
        assert "PICKS BESTROUTER" in run["system_prompt"]

    def test_agent_script_extending_the_tab_picker_runs_the_picker_once(self) -> None:
        """A script that subclasses the tab's picker gets ONE picker layer, not two.

        The base class's ``system_prompt`` runs first (base first), so the
        router's protocol precedes the subclass's own.
        """
        sea = Path(self.tmpdir) / "onbest_sea.py"
        sea.write_text(
            "from kiss.agents.sorcar.sea_commands import sea_class\n\n\n"
            f"class Sea(sea_class('{BESTROUTER}')):\n"
            "    def system_prompt(self, system_prompt):\n"
            "        return system_prompt + '\\n\\nONBEST PROTOCOL'\n",
            encoding="utf-8",
        )
        run = self._run("say hello", model=BESTROUTER, sea_path=str(sea))
        assert run["model_name"] == bestrouter_sea.SIMPLE_MODEL
        assert run["system_prompt"].count(BESTROUTER_MARKER) == 1
        assert run["system_prompt"].index(BESTROUTER_MARKER) < run["system_prompt"].index(
            "ONBEST PROTOCOL"
        )

    def test_malformed_sea_path_is_still_rejected(self) -> None:
        """A blank ``seaPath`` is not "no agent": it fails as it always did.

        The Python client validates the path itself, so the malformed
        field is sent raw, as an arbitrary client would.
        """
        runs: list[dict[str, Any]] = []
        self._record_runs(runs)
        events: list[dict[str, Any]] = []
        self._raw_daemon_run({"model": AUTOROUTER, "seaPath": "   "}, events)
        results = [e for e in events if e.get("type") == "result"]
        assert results, events
        assert "SeaError" in str(results[-1]), results[-1]
        assert runs == []

    def test_raising_settings_of_a_picked_sea_fails_the_run(self) -> None:
        """A picked SEA whose ``settings()`` raises stops the task with the diagnostic."""
        self._write_user_sea(
            "badmodel",
            "    def register_as_model(self):\n        return True\n\n"
            "    def settings(self, settings):\n        raise RuntimeError('no model today')\n",
        )
        self._register_user_seas()
        runs: list[dict[str, Any]] = []
        self._record_runs(runs)
        events: list[dict[str, Any]] = []
        self._raw_daemon_run({"model": "badmodel", "prompt": "say hello"}, events)
        results = [e for e in events if e.get("type") == "result"]
        assert results, events
        assert "settings() of SEA" in str(results[-1]), results[-1]
        assert "badmodel_sea.py' raised: RuntimeError: no model today" in str(results[-1])
        assert runs == []

    def test_persisted_router_pick_is_not_a_model_for_direct_runs(self) -> None:
        """Outside the daemon, a router stored as the default model counts as no default."""
        real = autorouter_sea.ROUTER.orchestrator_model()
        for key in ("last_model", "default_model"):
            for pick in (AUTOROUTER, BESTROUTER):
                save_config({key: pick})
                assert SorcarAgent._resolve_model_name(None) == get_default_model()
            assert SorcarAgent._resolve_model_name("gpt-6-astra") == "gpt-6-astra"
            save_config({key: real})
            assert SorcarAgent._resolve_model_name(None) == real
        # The Settings sheet's default comes before the retired ``last_model``.
        save_config({"last_model": "picked-before-the-update"})
        assert SorcarAgent._resolve_model_name(None) == real
        save_config({"default_model": ""})
        assert SorcarAgent._resolve_model_name(None) == "picked-before-the-update"

    def test_slash_command_keeps_its_own_agent(self) -> None:
        """``/sh ...`` runs the sh SEA directly as the tab's agent, on top of the pick.

        The run's ``seaPath`` is the ``/sh`` SEA (its ``bash`` tool
        profile shapes the run), the LLM's task is the trailing ``echo
        hi`` (no ``run_agent`` relay), and the bestrouter pick is the
        base layer: its model.  The sh SEA's ``system_prompt`` replaces
        the whole assembled prompt, the router's appended protocol
        included, so the Bash-only worker runs on its own prompt.
        """
        run = self._run("/sh echo hi", model=BESTROUTER)
        assert run["model_name"] == bestrouter_sea.SIMPLE_MODEL
        assert BESTROUTER_MARKER not in run["system_prompt"]
        # The record names the router under the command's own SEA.
        assert (run["settings"]["router"], run["settings"]["sea"]) == (BESTROUTER, "sh")
        assert run["prompt"] == "# Task\necho hi", run["prompt"]
        assert run["system_prompt"].startswith(sh_sea.SYSTEM_PROMPT), run["system_prompt"]
        assert run["tool_names"] == ["Bash", "finish"], run["tool_names"]

    def test_other_models_are_left_untouched(self) -> None:
        """A real model name is neither rewritten nor given a SEA."""
        model = autorouter_sea.ROUTER.orchestrator_model()
        run = self._run("say hello", model=model)
        assert run["model_name"] == model
        assert AUTOROUTER_MARKER not in run["system_prompt"]
        assert BESTROUTER_MARKER not in run["system_prompt"]
        assert run["settings"]["model"] == model and "router" not in run["settings"]

    def test_picked_sea_hook_runs_once_with_the_work_dir_and_never_fails_the_run(self) -> None:
        """``on_picked_as_model(work_dir)`` fires once per picked run; a raising hook is logged.

        The hook does not run for a SEA that is dispatched as an explicit
        SEA on a real model, only for the SEA picked as the model.
        """
        calls = Path(self.tmpdir) / "hook_calls.txt"
        hooked = self._write_user_sea(
            "hooked",
            "    def register_as_model(self):\n        return True\n\n"
            "    def on_picked_as_model(self, work_dir):\n"
            f"        with open({str(calls)!r}, 'a') as f:\n"
            "            f.write(work_dir + '\\n')\n"
            "        return 'hook ran in ' + work_dir\n",
        )
        self._write_user_sea(
            "badhook",
            "    def register_as_model(self):\n        return True\n\n"
            "    def on_picked_as_model(self, work_dir):\n"
            "        raise RuntimeError('hook exploded')\n",
        )
        self._register_user_seas()
        with self.assertLogs("kiss.sea_commands", level="INFO") as logs:
            run = self._run("say hello", model="hooked")
        assert run["model_name"] == get_default_model()
        assert calls.read_text(encoding="utf-8") == f"{self.repo}\n"
        assert any(f"picked as model: hook ran in {self.repo}" in line for line in logs.output)
        # Dispatched as an explicit SEA on a real model: not a pick, no hook.
        model = autorouter_sea.ROUTER.orchestrator_model()
        self._run("say hello", model=model, sea_path=str(hooked))
        assert calls.read_text(encoding="utf-8") == f"{self.repo}\n"
        with self.assertLogs("kiss.sea_commands", level="WARNING") as logs:
            run = self._run("say hello", model="badhook")
        assert run["model_name"] == get_default_model()
        assert any("on_picked_as_model() failed" in line for line in logs.output), logs.output
        assert any("hook exploded" in line for line in logs.output), logs.output

    def test_selecting_a_picker_sea_fires_its_hook_without_a_task(self) -> None:
        """A ``selectModel`` pick alone fires the hook with the tab's work dir; a real model
        does not."""
        calls = Path(self.tmpdir) / "hook_calls.txt"
        self._write_user_sea(
            "hooked",
            "    def register_as_model(self):\n        return True\n\n"
            "    def on_picked_as_model(self, work_dir):\n"
            f"        with open({str(calls)!r}, 'a') as f:\n"
            "            f.write(work_dir + '\\n')\n",
        )
        self._register_user_seas()
        vs = self.server._agent_server
        tab_id = f"pick-{uuid.uuid4().hex}"
        real = autorouter_sea.ROUTER.orchestrator_model()
        self._send(
            {"type": "openTab", "tabId": tab_id, "title": "t", "workDir": self.repo},
            lambda: vs.tab_registry.has_tab(tab_id),
        )
        # Each pick runs the daemon's whole ``selectModel`` handler on this
        # thread, so every hook it started is running once it returns.
        vs._handle_command({"type": "selectModel", "tabId": tab_id, "model": real})
        self._join_picked_hooks()
        assert vs.tab_registry.picks(tab_id)[1] == real
        assert not calls.exists()
        vs._handle_command({"type": "selectModel", "tabId": tab_id, "model": "hooked"})
        self._join_picked_hooks()
        assert calls.read_text(encoding="utf-8") == f"{self.repo}\n"
        assert vs.tab_registry.picks(tab_id)[1] == "hooked"

    def _join_picked_hooks(self) -> None:
        """Join the ``on_picked_as_model`` threads picks started for this test's repo.

        Hooks of other work directories are not this test's and are not waited for.
        """
        repo = Path(self.repo).resolve()
        with sea_commands._lock:
            threads = [
                thread
                for (_, work_dir, _), thread in sea_commands._picked_hooks.items()
                if Path(work_dir).resolve() == repo
            ]
        for thread in threads:
            thread.join(10)
            assert not thread.is_alive()

    def test_blocking_hook_is_abandoned_and_the_run_goes_on(self) -> None:
        """A hook that does not return holds the run for the timeout only, then is logged."""
        answer = Path(self.tmpdir) / "answer"
        self._write_user_sea(
            "stuckhook",
            "    def register_as_model(self):\n        return True\n\n"
            "    def on_picked_as_model(self, work_dir):\n"
            "        import os, time\n"
            "        deadline = time.monotonic() + 60\n"
            f"        while not os.path.exists({str(answer)!r}) and time.monotonic() < deadline:\n"
            "            time.sleep(0.02)\n"
            "        return 'released'\n",
        )
        self._register_user_seas()
        original = sea_commands.PICKED_HOOK_TIMEOUT_SECONDS
        sea_commands.PICKED_HOOK_TIMEOUT_SECONDS = 0.5
        self.addCleanup(setattr, sea_commands, "PICKED_HOOK_TIMEOUT_SECONDS", original)
        self.addCleanup(self._release_hooks, answer, "stuckhook")
        started = time.monotonic()
        with self.assertLogs("kiss.sea_commands", level="WARNING") as logs:
            run = self._run("say hello", model="stuckhook")
        assert run["model_name"] == get_default_model()
        assert time.monotonic() - started < 30
        assert any("still running after 0 s" in line for line in logs.output), logs.output

    def _release_hooks(self, answer: Path, model: str) -> None:
        """Let the abandoned hooks of *model* return (``answer`` appears) and join them."""
        answer.touch()
        for (name, _work_dir, _script), thread in list(sea_commands._picked_hooks.items()):
            if name == model:
                thread.join(10)
                assert not thread.is_alive(), "the released hook did not return"

    def _checks(self) -> list[threading.Thread]:
        """The checks of this test's scripts that are still alive."""
        return [
            thread for thread in threading.enumerate()
            if isinstance(thread, sea_commands._ModelCheck)
            and Path(self.tmpdir).resolve() in thread.sea_path.parents
        ]

    def _listed(self) -> list[str]:
        """The names the picker lists, with the checks of this test's scripts still alive after."""
        names = [m["name"] for m in self._models_event()["models"]]
        self.checks = self._checks()
        return names

    def test_blocking_registration_is_abandoned_and_the_picker_lists_the_rest(self) -> None:
        """A ``register_as_model()`` that does not return holds the picker for the timeout only.

        The listing answers without the entry; the next one neither waits again nor starts a
        second thread on the method.  The method is inherited: once the file it is in is
        repaired, the script is decided anew, itself unchanged, and the answer the abandoned
        thread gives at last changes nothing.  A method that lists the picker itself does not
        wait for its own answer, and one that raises a Stop of its own is logged as failed.
        (Not covered: a check replaced before its thread got going, which takes a Stop landing
        inside ``Thread.start``; it decides nothing.)
        """
        assert AUTOROUTER in self._listed()  # the bundled verdicts are cached from here on
        answer = Path(self.tmpdir) / "answer"
        waits = (
            "        import os, time\n"
            "        deadline = time.monotonic() + 20\n"
            f"        while not os.path.exists({str(answer)!r}) and time.monotonic() < deadline:\n"
            "            time.sleep(0.02)\n"
        )
        parent = Path(self.tmpdir) / "parent.py"
        parent.write_text(
            "from kiss.agents.seas.base.base_sea import BaseSea\n\n\n"
            "class Parent(BaseSea):\n"
            "    def description(self):\n        return 'stuckmodel'\n"
            f"    def register_as_model(self):\n{waits}        return True\n",
            encoding="utf-8",
        )
        stuck_sea = Path(self.tmpdir) / "user_seas" / "stuckmodel" / "stuckmodel_sea.py"
        stuck_sea.parent.mkdir(parents=True)
        stuck_sea.write_text(
            "from kiss.agents.sorcar.sea_commands import sea_class\n\n\n"
            f"class Sea(sea_class({str(parent)!r})):\n    pass\n",
            encoding="utf-8",
        )
        self._register_user_seas()
        original = sea_commands.MODEL_CHECK_TIMEOUT_SECONDS
        sea_commands.MODEL_CHECK_TIMEOUT_SECONDS = 0.5
        self.addCleanup(setattr, sea_commands, "MODEL_CHECK_TIMEOUT_SECONDS", original)
        with self.assertLogs("kiss.sea_commands", level="WARNING") as logs:
            names = self._listed()
        assert AUTOROUTER in names and "stuckmodel" not in names
        assert [line.split("SEA ", 1)[1] for line in logs.output] == [
            f"{stuck_sea}: register_as_model() still running after 0 s; not offered as a model"
        ]
        (stuck,) = self.checks
        sea_commands.MODEL_CHECK_TIMEOUT_SECONDS = 10.0  # what a second wait would take
        started = time.monotonic()
        assert "stuckmodel" not in self._listed()
        assert time.monotonic() - started < 5
        assert self.checks == [stuck]
        parent.write_text(parent.read_text(encoding="utf-8").replace(waits, ""), encoding="utf-8")
        assert "stuckmodel" in self._listed() and self.checks == [stuck]
        answer.touch()
        stuck.join(10)
        assert "stuckmodel" in self._listed() and self.checks == []
        self._write_user_sea(
            "asksitself",
            "    def register_as_model(self):\n"
            "        from kiss.agents.sorcar import sea_commands\n"
            "        return 'asksitself' not in sea_commands.model_seas()\n",
        )
        cut_sea = self._write_user_sea(
            "cutmodel",
            "    def register_as_model(self):\n"
            "        from kiss.core.tool_interrupt import ToolCallInterrupted\n"
            "        raise ToolCallInterrupted('stop')\n",
        )
        sea_commands.refresh_registry()
        with self.assertLogs("kiss.sea_commands", level="WARNING") as logs:
            names = self._listed()
        assert "asksitself" in names and "cutmodel" not in names
        assert {line.split("SEA ", 1)[1].splitlines()[0] for line in logs.output} == {
            f"{cut_sea}: register_as_model() failed"
        }

    def _refused(self, model: str) -> float:
        """Run a task on *model*, which the daemon must refuse as no model; the seconds it took."""
        started = time.monotonic()
        result = sorcar.run(
            "say hello", work_dir=self.repo, endpoint_file=self.endpoint_file, timeout=60,
            model_config=self.model_server.model_config, model=model,
        )
        assert result.success is False, result
        assert f'No model available under the name "{model}"' in result.text, result
        return time.monotonic() - started

    def test_a_run_naming_a_picker_that_does_not_answer_is_not_held_by_it(self) -> None:
        """A run asks the check a listing shares whether its model is a picker, not the script.

        Review S10-R1: the run's own thread ran ``register_as_model()`` of a script no listing
        had decided yet (the first lookup, or the first after an edit): for as long as the
        method took, and deaf to the run's Stop where the method waits outside Python.  The
        run waits for the script's check instead, for its timeout at most, and is then
        refused, its model being none the daemon knows; the next run neither waits again nor
        starts a second check; once the method has answered, a run goes through the SEA.
        """
        answer = Path(self.tmpdir) / "answer"
        stuck_sea = self._write_user_sea(
            "stuckpick",
            "    def register_as_model(self):\n"
            "        import os, time\n"
            "        deadline = time.monotonic() + 30\n"
            f"        while not os.path.exists({str(answer)!r}) and time.monotonic() < deadline:\n"
            "            time.sleep(0.02)\n"
            "        return True\n",
        )
        self._register_user_seas()
        original = sea_commands.MODEL_CHECK_TIMEOUT_SECONDS
        sea_commands.MODEL_CHECK_TIMEOUT_SECONDS = 0.5
        self.addCleanup(setattr, sea_commands, "MODEL_CHECK_TIMEOUT_SECONDS", original)
        with self.assertLogs("kiss.sea_commands", level="WARNING") as logs:
            assert self._refused("stuckpick") < 20  # the method itself takes 30 s
        assert [line.split("SEA ", 1)[1] for line in logs.output] == [
            f"{stuck_sea}: register_as_model() still running after 0 s; not offered as a model"
        ] * len(logs.output)
        (stuck,) = self._checks()  # the method is still running, on the check's thread
        sea_commands.MODEL_CHECK_TIMEOUT_SECONDS = 20.0  # what a second wait would take
        assert self._refused("stuckpick") < 15
        assert self._checks() == [stuck]
        answer.touch()
        stuck.join(10)
        assert self._run("say hello", model="stuckpick")["model_name"] == get_default_model()

    def test_a_repaired_script_is_listed_while_the_import_of_its_old_text_is_stuck(self) -> None:
        """A script repaired while the import of its old text does not return is listed.

        The check of the repaired script waited to execute the file until the old check's
        execution of it ended, which it never did: the entry stayed out of the picker and
        every further edit left one more waiting thread (audit 2026-11-21, S11/F1).  The new
        check runs the script beside the stuck import, as a run of the script does; asking
        again starts nothing; and the old import ending at last changes nothing.
        """
        assert AUTOROUTER in self._listed()  # the bundled verdicts are cached from here on
        answer = Path(self.tmpdir) / "answer"
        sea = self._write_user_sea(
            "stuckimport", "    def register_as_model(self):\n        return True\n"
        )
        self._register_user_seas()
        assert "stuckimport" in self._listed()
        healthy = sea.read_text(encoding="utf-8")
        sea.write_text(
            healthy + "\n\nimport os, time\ndeadline = time.monotonic() + 20\n"
            f"while not os.path.exists({str(answer)!r}) and time.monotonic() < deadline:\n"
            "    time.sleep(0.02)\n",
            encoding="utf-8",
        )
        original = sea_commands.MODEL_CHECK_TIMEOUT_SECONDS
        sea_commands.MODEL_CHECK_TIMEOUT_SECONDS = 0.5
        self.addCleanup(setattr, sea_commands, "MODEL_CHECK_TIMEOUT_SECONDS", original)
        with self.assertLogs("kiss.sea_commands", level="WARNING"):
            assert "stuckimport" not in self._listed()
        (stuck,) = self.checks
        sea.write_text(healthy + "\n# repaired\n", encoding="utf-8")
        sea_commands.MODEL_CHECK_TIMEOUT_SECONDS = 10.0  # what waiting for the old import takes
        started = time.monotonic()
        assert "stuckimport" in self._listed()
        assert time.monotonic() - started < 5
        assert "stuckimport" in self._listed() and self.checks == [stuck]
        assert sea_commands.sea_description(sea_commands.load_sea(sea)) == "stuckimport"
        answer.touch()
        stuck.join(10)
        assert "stuckimport" in self._listed() and self.checks == []

    def test_a_process_out_of_threads_leaves_an_undecided_entry_out(self) -> None:
        """With no thread to decide it on, a script is logged and left out of the listing, not
        run on the listing's own thread (which nothing would stop); it is listed once a thread
        can be had."""
        if not thread_start_can_be_starved():
            pytest.skip("RLIMIT_NPROC cannot starve Thread.start on this host")
        ran = Path(self.tmpdir) / "ran"
        self._write_user_sea(
            "nothread",
            "    def register_as_model(self):\n"
            f"        open({str(ran)!r}, 'w').close()\n        return True\n",
        )
        self._register_user_seas()
        with (
            self.assertLogs("kiss.sea_commands", level="WARNING") as logs,
            nproc_limit_lowered_to_one(),
        ):
            names = sea_commands.model_seas()
        assert "nothread" not in names and not ran.exists()
        assert any(
            "nothread_sea.py: register_as_model() not run; not offered as a model" in line
            for line in logs.output
        ), logs.output
        assert "nothread" in sea_commands.model_seas() and ran.exists()
