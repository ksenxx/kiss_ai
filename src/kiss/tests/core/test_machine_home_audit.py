# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: which files follow a guest context and which stay the machine's.

Inside a guest context (``kiss.core.user_context``) ``kiss_home()`` is the
guest's store.  What belongs to the machine (the task history, the
machine's keys, ``machines.json``, the local endpoint file,
``config.json``, the model catalog) must still be found in the machine
home there, and what belongs to a user (a connector's credentials,
``api_keys.env``, ``mcp.json``, the memory folder, the browser profile,
the standing instructions) must be found in that guest's store.

Every check goes through the public function of the module that owns the
file.  ``persistence`` and ``model_info`` fix a path when they are
imported, and ``load_api_keys`` fills the process environment, so those
three run in a child process that enters the guest context first.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from kiss.agents.seas.recommendations.recommendations_sea import memory_read_tools
from kiss.agents.sorcar import local_endpoint, machines, mcp_servers
from kiss.agents.sorcar.web_use_tool import WebUseTool
from kiss.agents.third_party_agents._channel_agent_utils import ChannelConfig
from kiss.agents.third_party_agents._google_oauth import service_dir
from kiss.core import config, key_store, singularity, user_config, user_context
from kiss.core.config import DEFAULT_CONFIG, agents_md_path, kiss_home, remote_url_file
from kiss.core.machine_keys import machine_keys
from kiss.core.models import model_info
from kiss.core.user_context import UserContext
from kiss.server import relay_key, tunnel_backends
from kiss.tests.conftest import posix_only, source_pinned_env

_ENTER_GUEST = r"""
import os, sys
from pathlib import Path
from kiss.core import user_context
guest = user_context.UserContext("alice@example.com", Path(sys.argv[1]), Path(sys.argv[2]))
"""

_FIRST_IMPORT = _ENTER_GUEST + r"""
with user_context.use(guest):
    from kiss.agents.sorcar import persistence
    from kiss.core.models import model_info
    print(len(persistence.tasks_matching()), model_info.USER_MY_MODELS_PATH)
"""

_LOAD_KEYS = _ENTER_GUEST + r"""
from kiss.core import user_config
with user_context.use(guest):
    user_config.load_api_keys_readonly()
    read_only = [os.environ.get(name, "") for name in sys.argv[3:]]
    user_config.load_api_keys()
    print(read_only, [os.environ.get(name, "") for name in sys.argv[3:]])
"""


def guest(root: Path, name: str) -> UserContext:
    """Return the context of the guest *name*, whose empty store and home exist under *root*."""
    ctx = UserContext(f"{name}@example.com", root / name / "store", root / name / "home")
    ctx.store.mkdir(parents=True)
    ctx.home.mkdir()
    return ctx


def run_as_guest(script: str, machine: Path, account: Path, ctx: UserContext, *names: str) -> str:
    """Run *script* in a new process of the daemon's account and return what it printed.

    The process has *machine* as its ``KISS_HOME``, *account* as its
    ``HOME``, bash as its shell and no API key in its environment; the
    script gets the store and the home of *ctx*, then *names*, as its
    arguments.
    """
    env = source_pinned_env(KISS_HOME=str(machine), HOME=str(account), SHELL="/bin/bash")
    for name in user_config.API_KEY_ENV_VARS:
        env.pop(name, None)
    done = subprocess.run(
        [sys.executable, "-c", script, str(ctx.store), str(ctx.home), *names],
        env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@pytest.fixture
def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ``KISS_HOME`` at a machine home of the test's own and return it.

    A ``CONFIG_DIR``/``CONFIG_PATH`` pin an earlier test of the process
    left in ``user_config`` and a ``KISS_SORCAR_LOCAL`` of the environment
    would hide the home from the settings and the endpoint file: both are
    cleared for the test.
    """
    for name in ("CONFIG_DIR", "CONFIG_PATH"):
        if name in vars(user_config):
            monkeypatch.delattr(user_config, name)
    monkeypatch.delenv(local_endpoint.LOCAL_ENDPOINT_ENV, raising=False)
    home = tmp_path / "machine"
    home.mkdir()
    monkeypatch.setenv("KISS_HOME", str(home))
    return home


def test_the_machines_files_stay_in_the_machine_home(machine: Path, tmp_path: Path) -> None:
    """Registry, endpoint, settings, catalog and keys are the machine's for a guest."""
    alice = guest(tmp_path, "alice")
    (machine / "config.json").write_text(json.dumps({"max_budget": 42}))
    with user_context.use(alice):
        assert machines.machines_file() == machine / "machines.json"
        assert local_endpoint.default_endpoint_path() == machine / "sorcar-local.json"
        assert remote_url_file() == machine / "remote-url.json"
        assert model_info.user_model_info_path() == machine / "MODEL_INFO.json"
        assert user_config.CONFIG_PATH == machine / "config.json"
        assert user_config.load_config()["max_budget"] == 42
        assert tunnel_backends.saved_login_path() == machine / "relay" / "credentials.json"
        assert relay_key.pins_path() == machine / "relay" / "relay-keys.json"
        key = machines.own_key()  # made at its first use: here, for a guest
    assert (machine / "keys" / "machine.sig.pub").read_bytes() == key.public
    assert list(alice.store.iterdir()) == []


def test_a_kept_path_follows_the_machine_home(
    machine: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``machine_path`` keeps one ``Path`` for a home, and another for the home after a change."""
    kept = config.machine_path("config.json")
    assert kept == machine / "config.json" and config.machine_path("config.json") is kept
    assert config.machine_path() == machine
    # The registry's path, which every frame of a machine link looks at, is such a path.
    assert machines.machines_file() is machines.machines_file() == machine / "machines.json"
    moved = tmp_path / "moved"
    monkeypatch.setenv("KISS_HOME", str(moved))
    assert config.machine_path("config.json") == user_config.CONFIG_PATH == moved / "config.json"
    assert machines.machines_file() == moved / "machines.json"
    # Without KISS_HOME it is under the home of the account, looked up every time as well.
    monkeypatch.delenv("KISS_HOME")
    for account in (tmp_path / "one", tmp_path / "two"):
        monkeypatch.setenv("HOME", str(account))
        monkeypatch.setenv("USERPROFILE", str(account))
        assert config.machine_home().parent == account
        assert config.machine_path("relay", "x.json") == config.machine_home() / "relay" / "x.json"
    # A directory that a test pins for the settings wins over the home, and is not kept.
    monkeypatch.setitem(vars(user_config), "CONFIG_DIR", tmp_path / "pinned")
    assert user_config.CONFIG_PATH == tmp_path / "pinned" / "config.json"


def test_a_first_import_for_a_guest_still_finds_the_machine_home(tmp_path: Path) -> None:
    """The task history and the custom models are the machine's even when a guest's run
    is the first to import the modules that fix those paths."""
    machine = tmp_path / "machine"
    machine.mkdir()
    alice = guest(tmp_path, "alice")
    printed = run_as_guest(_FIRST_IMPORT, machine, tmp_path, alice)
    assert printed == f"0 {machine / 'MY_MODELS.json'}"
    assert (machine / "history.db").is_file()
    assert list(alice.store.iterdir()) == []


@pytest.mark.skipif(not singularity.installed(), reason="a machine of one user has no guest")
def test_a_users_files_are_in_the_guests_store(
    machine: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Connector sign-ins, keys, MCP, instructions, browser profile and memory are the guest's."""
    alice = guest(tmp_path, "alice")
    monkeypatch.setenv("KISS_USE_MEMORY", "1")
    # A connector builds its config object when its module is imported, for whoever runs then.
    connector = ChannelConfig(kiss_home() / "third_party_agents" / "demo", ("token",))
    for home, page in ((machine, "owner-page"), (alice.store, "guest-page")):
        (home / "memories").mkdir()
        (home / "memories" / f"{page}.md").write_text(f"written on {page}")
    with user_context.use(alice):
        assert service_dir("gmail") == alice.store / "third_party_agents" / "gmail"
        assert connector.path == alice.store / "third_party_agents" / "demo" / "config.json"
        connector.save({"token": "the guest's token"})
        assert user_config.api_keys_env_path() == alice.store / "api_keys.env"
        assert mcp_servers.user_mcp_config_path() == alice.store / "mcp.json"
        assert mcp_servers.mcp_auth_dir() == alice.store / "mcp_auth"
        assert agents_md_path() == alice.store / "AGENTS.md"
        assert WebUseTool().user_data_dir == str(alice.store / "browser_profile")
        read = {tool.__name__: tool for tool in memory_read_tools()}["memory_read"]
        assert read("guest-page") == "written on guest-page"
        assert read("owner-page") == "Error: no memory page named 'owner-page'."
        assert connector.load() == {"token": "the guest's token"}
    # The owner sees none of it: no sign-in of that connector, a profile and a memory of their own.
    assert connector.load() is None
    assert not (machine / "third_party_agents").exists()
    assert WebUseTool().user_data_dir == str(machine / "browser_profile")
    read = {tool.__name__: tool for tool in memory_read_tools()}["memory_read"]
    assert read("owner-page") == "written on owner-page"
    assert read("guest-page") == "Error: no memory page named 'guest-page'."


@posix_only("the shell RC of the daemon's account is found through $HOME")
def test_a_guests_api_key_is_kept_in_the_guests_store_alone(
    machine: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A guest saves, lists and deletes their own key, sealed to that guest's key in their
    store under ``users/``; the machine's key, environment and shell RC, and another
    guest's store, are neither shown to them nor changed."""
    machine_keys(machine / "keys")
    alice, bob = guest(machine / "users", "alice"), guest(machine / "users", "bob")
    rc = tmp_path / ".bashrc"
    rc.write_text("export GEMINI_API_KEY=rc-key\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SHELL", "/bin/bash")
    monkeypatch.setenv("GEMINI_API_KEY", "machine-key")
    configured = DEFAULT_CONFIG.GEMINI_API_KEY
    with user_context.use(alice):
        assert user_config.get_current_api_keys()["GEMINI_API_KEY"] == ""
        user_config.save_api_key("GEMINI_API_KEY", "alice-key")
        assert user_config.stored_api_keys() == {"GEMINI_API_KEY": "alice-key"}
        assert user_config.get_current_api_keys()["GEMINI_API_KEY"] == "alice-key"
    store_file = alice.store / "api_keys.env.kpq"
    assert "alice-key" in key_store.read(alice.store)
    assert b"alice-key" not in store_file.read_bytes()
    # The guest's store has the sealed file alone, and the key it is sealed to is the guest's.
    assert sorted(path.name for path in alice.store.iterdir()) == [
        ".api_keys.env.kiss.lock", "api_keys.env.kpq",
    ]
    assert (alice.store.parent / "store.key").exists()
    assert stat.S_IMODE(store_file.stat().st_mode) == 0o600
    assert os.environ["GEMINI_API_KEY"] == "machine-key"
    assert DEFAULT_CONFIG.GEMINI_API_KEY == configured
    assert rc.read_text() == "export GEMINI_API_KEY=rc-key\n"
    assert not any((machine / name).exists() for name in ("api_keys.env", "api_keys.env.kpq"))
    assert user_config.get_current_api_keys()["GEMINI_API_KEY"] == "machine-key"
    assert user_config.stored_api_keys() == {}
    with user_context.use(bob):
        assert user_config.get_current_api_keys()["GEMINI_API_KEY"] == ""
        (bob.store / "api_keys.env").mkdir()  # a store that cannot be read counts as empty
        assert user_config.stored_api_keys() == {}
    with user_context.use(alice):
        user_config.save_api_key("GEMINI_API_KEY", "")
        assert user_config.stored_api_keys() == {}


@posix_only("the legacy key migration reads ~/.bashrc")
def test_the_keys_loaded_at_start_up_are_the_machines(tmp_path: Path) -> None:
    """``load_api_keys`` and its read-only form import the machine's store into the
    environment, and migrate an RC key into it, even when called for a guest."""
    machine = tmp_path / "machine"
    machine.mkdir()
    alice = guest(tmp_path, "alice")
    (tmp_path / ".bashrc").write_text("export GEMINI_API_KEY=rc-key\n")
    (machine / "api_keys.env").write_text("export OPENAI_API_KEY=machine-key\n")
    (alice.store / "api_keys.env").write_text("export ANTHROPIC_API_KEY=alice-key\n")
    printed = run_as_guest(
        _LOAD_KEYS, machine, tmp_path, alice,
        "GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
    )
    assert printed == "['', 'machine-key', ''] ['rc-key', 'machine-key', '']"
    assert "export GEMINI_API_KEY=rc-key" in key_store.read(machine)
    assert (alice.store / "api_keys.env").read_text() == "export ANTHROPIC_API_KEY=alice-key\n"
