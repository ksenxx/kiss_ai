# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Agent-script contract tests extracted from
``kiss.tests.agents.third_party_agents.test_agent_dispatch``.

Moved here because their full dependency closure touches only
kiss.agents.sorcar (the cron agent module) and kiss.server (the
daemon's ``apply_sea`` agent-file loader) — unlike the
rest of the dispatch suite, they never create a ``run_agent`` tool or
resolve a channel, so the third-party package is not involved.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.base.base_sea import channel_work_dir
from kiss.agents.sorcar import cron_agent
from kiss.agents.sorcar.run_config import PROVENANCE_EXPLICIT
from kiss.agents.sorcar.sea_apply import (
    CHANNEL_PREAMBLE,
    NO_TOOLS_PROFILE,
    SETTING_FIELDS,
    apply_sea,
    channel_workspace,
    load_layers,
)
from kiss.agents.sorcar.sea_settings import (
    WORKER_DEFAULTS,
    SeaError,
    base_class_defaults,
)
from kiss.core.config import kiss_home
from kiss.core.llm_reply import LLMReply
from kiss.core.tool_verdict import ALLOW


def test_cron_agent_module_is_a_valid_agent_script() -> None:
    # The contract the cron dispatch relies on: the cron module is a
    # ``ChannelSea`` whose ``settings()`` moves the session to
    # ~/.kiss/cron/work with no git lifecycle, whose ``tools()`` adds
    # the cron_job and gateway_command tools ON TOP of the tools the run
    # has (no tool profile is staged, so the daemon keeps the basics),
    # and whose ``system_prompt()`` appends the cron preamble to the
    # assembled system prompt while the channel preamble goes to the
    # ``appendToSystemPrompt`` suffix.  The hook callables are written
    # on every run (``BaseSea`` roots the chain), so only the settings
    # wire fields are reported as overridden.
    sea = cron_agent.CronAgentSea()
    assert sea.settings({}) == {"work_dir": cron_agent.cron_work_dir()}
    assert sea.system_prompt("BASE") == "BASE\n\n" + cron_agent.CRON_DISPATCH_PREAMBLE
    cmd: dict[str, Any] = {"seaPath": cron_agent.__file__, "appendToSystemPrompt": "CALLER"}
    overridden = apply_sea(cmd)
    assert overridden == {
        "appendToSystemPrompt", "workDir",
        "classifyTasks", "useWebTools", "useMemory",
    }
    # The workspace a channel run holds is decided from the settings
    # alone (entered by the task runner before the tools are built).
    assert channel_workspace(cmd, load_layers(cmd)) == "default"
    # The hooks are applied by the daemon on the run's own prompt and
    # tools; nothing is evaluated at staging time.
    assert [t.__name__ for t in cmd["toolsHook"]([_hello])] == [
        "_hello", "cron_job", "gateway_command",
    ]
    assert cmd["systemPromptHook"]("BASE") == "BASE\n\n" + cron_agent.CRON_DISPATCH_PREAMBLE
    assert "tools" not in cmd
    assert "toolProfile" not in cmd
    assert "appendBasicTools" not in cmd
    assert "toolsFile" not in cmd
    assert cmd["workDir"] == cron_agent.cron_work_dir()
    for key, value in WORKER_DEFAULTS.items():
        assert value is False, key
    assert base_class_defaults() == {
        "BaseSea": {},
        "WorkerSea": WORKER_DEFAULTS,
        "ChannelSea": {**WORKER_DEFAULTS, "work_dir": channel_work_dir()},
    }
    assert channel_work_dir() == str(kiss_home() / "channel_work")
    assert "useWorktree" not in cmd
    assert "autoCommit" not in cmd
    assert cmd["classifyTasks"] is False
    assert cmd["useWebTools"] is False
    assert cmd["useMemory"] is False
    assert cmd["appendToSystemPrompt"] == (
        "CALLER\n\n" + CHANNEL_PREAMBLE.format(name="cron_agent")
    )
    # Applied to the base prompt plus that suffix, the hook yields the
    # caller -> channel preamble -> cron preamble order of the old contract.
    assert cmd["systemPromptHook"]("BASE\n\n" + cmd["appendToSystemPrompt"]) == (
        "BASE\n\nCALLER\n\n" + CHANNEL_PREAMBLE.format(name="cron_agent")
        + "\n\n" + cron_agent.CRON_DISPATCH_PREAMBLE
    )


def _hello() -> str:
    """Say hello.

    Returns:
        A greeting.
    """
    return "hello"


_HELLO_TOOL = '''
from kiss.agents.seas.base.base_sea import BaseSea


def _hello() -> str:
    """Say hello.

    Returns:
        A greeting.
    """
    return "hello"
'''

# A SEA whose ``tools()`` adds ``_hello`` to the tools it is given.
_ADD_HELLO_SEA = _HELLO_TOOL + """

class Sea(BaseSea):
    def tools(self, tools):
        return tools + [_hello]
"""


def _settings_sea(tmp_path: Path, name: str, values: dict[str, Any]) -> str:
    """Write ``<name>.py``, a SEA whose ``settings()`` returns ``settings | values``.

    Args:
        tmp_path: The directory to write the SEA into.
        name: The file's stem.
        values: The literal mapping merged over the settings.

    Returns:
        The path of the written SEA.
    """
    script = tmp_path / f"{name}.py"
    script.write_text(
        "from kiss.agents.seas.base.base_sea import BaseSea\n\n"
        "class Sea(BaseSea):\n"
        "    def settings(self, settings):\n"
        f"        return settings | {values!r}\n"
    )
    return str(script)


def test_tools_with_none_profile_stages_hook_without_basic_tools(
    tmp_path: Path,
) -> None:
    # ``tools()`` plus ``settings()["tool_profile"] == "none"`` is how a
    # SEA gets ONLY its own tools (+ finish): the method is staged as
    # the daemon-side ``toolsHook`` callable and the ``none`` tool
    # profile is staged over the caller's, which the daemon turns into
    # ``append_basic_tools = False``.  Nothing names the script's path,
    # no ``tools`` list and no ``appendBasicTools`` field is written;
    # the hook (written on every run) is not among the reported fields.
    script = tmp_path / "self_tools_agent.py"
    script.write_text(_HELLO_TOOL + """

class Sea(BaseSea):
    def settings(self, settings):
        return settings | {'tool_profile': 'none'}

    def tools(self, tools):
        return tools + [_hello]
""")
    cmd: dict[str, Any] = {"seaPath": str(script), "toolProfile": "full"}
    assert apply_sea(cmd) == {"toolProfile"}
    staged = cmd["toolsHook"]([])
    assert [t.__name__ for t in staged] == ["_hello"]
    assert staged[0]() == "hello"
    assert cmd["toolProfile"] == NO_TOOLS_PROFILE == "none"
    assert "tools" not in cmd
    assert "appendBasicTools" not in cmd
    assert "toolsFile" not in cmd


def test_agent_script_tools_hook_extends_the_tools_it_is_given(
    tmp_path: Path,
) -> None:
    # ``tools()`` alone -> same staging, but ADDED to the built-in
    # toolset: no settings field is overridden, the caller's tool
    # profile stands, and the hook keeps the tools the daemon hands it
    # ahead of the SEA's own.
    script = tmp_path / "add_tools_agent.py"
    script.write_text(_ADD_HELLO_SEA)
    cmd: dict[str, Any] = {"seaPath": str(script), "toolProfile": "review"}
    assert apply_sea(cmd) == set()
    assert [t.__name__ for t in cmd["toolsHook"]([print])] == ["print", "_hello"]
    assert cmd["toolProfile"] == "review"
    assert "tools" not in cmd
    assert "appendBasicTools" not in cmd
    assert "toolsFile" not in cmd


def test_client_sent_tools_hook_field_is_replaced_by_the_method(
    tmp_path: Path,
) -> None:
    # ``toolsHook`` is a daemon-side field: whatever JSON a client puts
    # there is overwritten by the SEA's method.  A client-sent
    # ``appendBasicTools`` is not a field the loader knows: it is left
    # exactly as sent (and ignored downstream) rather than rewritten.
    script = tmp_path / "add_tools_agent.py"
    script.write_text(_ADD_HELLO_SEA)
    cmd: dict[str, Any] = {
        "seaPath": str(script), "toolsHook": "/client/tools.py", "appendBasicTools": False,
    }
    assert apply_sea(cmd) == set()
    assert [t.__name__ for t in cmd["toolsHook"]([])] == ["_hello"]
    assert cmd["appendBasicTools"] is False
    assert "toolProfile" not in cmd


def test_agent_script_tools_wrong_type_rejected_when_the_hook_runs(
    tmp_path: Path,
) -> None:
    # The method runs lazily (the daemon calls the staged hook on the
    # run's tools), so a wrong return type is diagnosed by the hook, not
    # at staging time.
    script = tmp_path / "bad_tools_agent.py"
    script.write_text("""
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def tools(self, tools):
        return 42
""")
    cmd: dict[str, Any] = {"seaPath": str(script)}
    assert apply_sea(cmd) == set()
    with pytest.raises(
        SeaError,
        match=(
            r"tools\(\) of SEA '.*bad_tools_agent\.py' must return "
            r"a list of tool callables \(not a file path\), got int"
        ),
    ):
        cmd["toolsHook"]([])
    assert "tools" not in cmd


def test_agent_script_tools_rejects_paths_tuples_and_non_callables(
    tmp_path: Path,
) -> None:
    # A file path (str or Path) is not a valid return value, nor is a
    # tuple or a list holding a non-callable; a method that raises is
    # reported with its exception.
    for body, message in (
        ("        return '/some/tools.py'\n", "list of tool callables.*got str"),
        (
            "        from pathlib import Path\n        return Path('/some/tools.py')\n",
            "list of tool callables.*got (Posix|Windows)Path",
        ),
        ("        return [1]\n", "list of tool callables.*got list"),
        ("        return tuple(tools)\n", "list of tool callables.*got tuple"),
        ("        return tools + 42\n", r"tools\(\) of SEA .* raised: "),
    ):
        script = tmp_path / "bad_tools_agent.py"
        script.write_text(
            "from kiss.agents.seas.base.base_sea import BaseSea\n\n"
            f"class Sea(BaseSea):\n    def tools(self, tools):\n{body}"
        )
        cmd: dict[str, Any] = {"seaPath": str(script), "appendBasicTools": True}
        assert apply_sea(cmd) == set()
        with pytest.raises(SeaError, match=message):
            cmd["toolsHook"]([])
        assert "tools" not in cmd
        assert cmd["appendBasicTools"] is True


def test_module_level_functions_are_not_sea_methods(tmp_path: Path) -> None:
    # ``scope_work_dir()`` and ``if_append_basic_tools()`` of the old
    # getter contract are plain module functions: a SEA file defining
    # them overrides nothing (and their return types are not checked).
    script = tmp_path / "legacy_getters_agent.py"
    script.write_text(
        "from kiss.agents.seas.base.base_sea import BaseSea\n\n"
        "class Sea(BaseSea):\n    pass\n\n"
        "def scope_work_dir():\n    return 7\n\n"
        "def if_append_basic_tools():\n    return False\n"
    )
    cmd = {"seaPath": str(script), "tabScopeWorkDir": "kept", "appendBasicTools": True}
    assert apply_sea(cmd) == set()
    assert cmd["tabScopeWorkDir"] == "kept"
    assert cmd["appendBasicTools"] is True


def test_file_without_a_sea_class_is_rejected(tmp_path: Path) -> None:
    # A file made of the old contract's module-level getters alone is
    # not a SEA: the loader wants exactly one BaseSea subclass.
    script = tmp_path / "getters_only_agent.py"
    script.write_text("def settings():\n    return {}\n\ndef add_to_tools():\n    return []\n")
    cmd: dict[str, Any] = {"seaPath": str(script), "appendBasicTools": True}
    with pytest.raises(
        SeaError,
        match=r"must define exactly one subclass of BaseSea .*; found none",
    ):
        apply_sea(cmd)
    assert cmd == {"seaPath": str(script), "appendBasicTools": True}


def test_legacy_per_field_getters_and_tools_are_plain_functions(tmp_path: Path) -> None:
    # The per-field getters of the old contract (``model()``,
    # ``use_memory()``, ``is_parallel()``, ...) and the whole-toolset
    # ``tools()`` are ordinary module functions now: a SEA file defining
    # them next to its class overrides nothing, their return values are
    # not type-checked, and the caller's wire fields stand exactly as
    # sent.
    script = tmp_path / "old_contract_agent.py"
    script.write_text(textwrap.dedent("""
        from kiss.agents.seas.base.base_sea import BaseSea


        class Sea(BaseSea):
            pass

        def model():
            return 42

        def use_memory():
            return "yes"

        def is_parallel():
            return False

        def use_web_tools():
            return 1

        def classify_tasks():
            return None

        def tools():
            return "/some/tools.py"

        def add_to_tools():
            return "/some/tools.py"

        def append_to_system_prompt():
            return 7

        def add_to_system_prompt():
            return 7

        def dispatch_timeout():
            return "soon"
    """))
    cmd: dict[str, Any] = {
        "seaPath": str(script),
        "model": "kept-model",
        "useMemory": True,
        "useWebTools": None,
        "classifyTasks": False,
        "appendToSystemPrompt": "CALLER",
    }
    assert apply_sea(cmd) == set()
    # The only writes are the provenance record of a script that
    # replaced nothing and the five hook callables every run gets,
    # all of them ``BaseSea``'s identities here.
    record = cmd.pop("_runConfig")
    # The command carries a model, a memory flag and a classifier flag; the
    # daemon fills the rest from its defaults.
    assert record.pop("defaulted") == sorted(
        k for k in SETTING_FIELDS if k not in ("model", "use_memory", "auto_classify")
    )
    assert record == {"sea": "old_contract_agent", "channel": False, "pinned": {}}
    assert cmd.pop("systemPromptHook")("BASE") == "BASE"
    assert cmd.pop("toolsHook")([_hello]) == [_hello]
    assert cmd.pop("llmCallHook")([1, 2]) == [1, 2]
    assert cmd.pop("toolCallHook")("Bash", {"command": "ls"}) == ALLOW
    assert cmd.pop("llmResponseHook")(LLMReply("hi")) == ALLOW
    assert cmd == {
        "seaPath": str(script),
        "model": "kept-model",
        "useMemory": True,
        "useWebTools": None,
        "classifyTasks": False,
        "appendToSystemPrompt": "CALLER",
    }


@pytest.mark.parametrize(
    ("values", "wire"),
    [
        ({"use_web_tools": False, "auto_classify": True},
         {"useWebTools": False, "classifyTasks": True}),
        ({"use_memory": False}, {"useMemory": False}),
    ],
)
def test_settings_keys_override_their_wire_fields(
    tmp_path: Path, values: dict[str, Any], wire: dict[str, Any],
) -> None:
    # ``use_web_tools``, ``auto_classify`` and ``use_memory`` are
    # ``settings()`` keys: each bool is written over its wire field on
    # the run command, whatever the caller sent there.
    cmd: dict[str, Any] = {
        "seaPath": _settings_sea(tmp_path, "settings_agent", values),
        **{field: not value for field, value in wire.items()},
    }
    assert apply_sea(cmd) == set(wire)
    assert {field: cmd[field] for field in wire} == wire


@pytest.mark.parametrize(
    ("values", "wire"),
    [
        ({"use_web_tools": None, "auto_classify": None},
         {"useWebTools": True, "classifyTasks": False}),
        ({"use_memory": None}, {"useMemory": True}),
    ],
)
def test_settings_none_is_no_override(
    tmp_path: Path, values: dict[str, Any], wire: dict[str, Any],
) -> None:
    # ``None`` means "no override": the key is dropped from the
    # settings, so the caller's wire value stands untouched (the task
    # runner then resolves it as it does for any client-sent value) and
    # the field is not reported as overridden.
    cmd: dict[str, Any] = {
        "seaPath": _settings_sea(tmp_path, "none_settings_agent", values), **wire,
    }
    assert apply_sea(cmd) == set()
    assert {field: cmd[field] for field in wire} == wire


def test_allow_fan_out_setting_is_refused(tmp_path: Path) -> None:
    # ``run_parallel`` is N ``run_agent`` calls, so ``allow_fan_out`` is
    # a removed key: the script fails to load, whatever the value, and
    # the caller's wire fields stand.
    cmd = {
        "seaPath": _settings_sea(tmp_path, "fan_out_agent", {"allow_fan_out": False}),
        "useWebTools": True,
    }
    with pytest.raises(
        SeaError,
        match=(
            r"SEA '.*fan_out_agent\.py': settings\(\) key 'allow_fan_out' was removed: "
            r"`run_parallel` is N `run_agent` calls"
        ),
    ):
        apply_sea(cmd)
    assert cmd["useWebTools"] is True, "a refused script must not override"


@pytest.mark.parametrize(
    ("key", "bad", "field", "type_name"),
    [
        ("use_web_tools", "yes", "useWebTools", "str"),
        ("auto_classify", 1, "classifyTasks", "int"),
        ("use_memory", 1, "useMemory", "int"),
        ("compaction", "off", "compaction", "str"),
    ],
)
def test_bool_setting_rejects_non_bool(
    tmp_path: Path, key: str, bad: Any, field: str, type_name: str,
) -> None:
    cmd = {"seaPath": _settings_sea(tmp_path, "bad_setting_agent", {key: bad}), field: None}
    with pytest.raises(
        SeaError, match=rf"settings\(\)\['{key}'\] must be bool, got {type_name}",
    ):
        apply_sea(cmd)
    assert cmd[field] is None, "a broken setting must not override"


def test_compaction_setting_is_a_bool_key_with_its_own_wire_field(tmp_path: Path) -> None:
    """``compaction`` is a ``settings()`` key: a bool overrides the run command's field.

    The wire field is the key itself (one word, so no camelCase), an
    explicit field of the caller beats the SEA's value, ``None`` is no
    override (a non-bool is a broken SEA: see
    ``test_bool_setting_rejects_non_bool``).
    """
    assert SETTING_FIELDS["compaction"] == "compaction"
    script = _settings_sea(tmp_path, "no_compaction_agent", {"compaction": False})
    cmd: dict[str, Any] = {"seaPath": script, "compaction": None}
    assert apply_sea(cmd) == {"compaction"}
    assert cmd["compaction"] is False
    # An explicit caller value (``run_agent(options='{"compaction": true}')``)
    # ranks above the SEA's.
    cmd = {
        "seaPath": script,
        "compaction": True,
        "provenance": {"compaction": PROVENANCE_EXPLICIT},
    }
    assert apply_sea(cmd) == set()
    assert cmd["compaction"] is True
    cmd = {
        "seaPath": _settings_sea(tmp_path, "none_compaction_agent", {"compaction": None}),
        "compaction": None,
    }
    assert apply_sea(cmd) == set()
    assert cmd["compaction"] is None
    assert "compaction" in cmd["_runConfig"]["defaulted"]
