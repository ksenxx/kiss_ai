# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: hand-written model registries cannot break model lookup.

Each test runs a fresh Python process with its own ``KISS_HOME`` (or
``KISS_MODEL_INFO_PATH``), because the catalog and ``MY_MODELS.json``
are merged when :mod:`kiss.core.models.model_info` is imported.

* A ``MY_MODELS.json`` entry (or a user ``MODEL_INFO.json`` entry) whose
  price is a string, ``null`` or a boolean used to pass the schema check
  and then raise ``TypeError`` in the import-time cache-pricing loop,
  failing every KISS process until the file was fixed by hand; one added
  after start raised the same error out of every cost lookup.  So did a
  ``-{level}`` entry whose ``alias_of`` is not a string (``AttributeError``
  in the same loop, which reads it as a model name).
* An entry whose ``fallback`` or ``thinking`` is not a string was loaded:
  the fallback switch then asked the factory for the model ``123``
  (``AttributeError``), and the Anthropic adapter's lookup of the effort
  level ``["high"]`` raised ``TypeError`` on every request.
* :func:`model` stripped ``openai/`` / ``anthropic/`` / ``google/`` from a
  registered custom model's own name, so the endpoint received another id
  and every cost lookup for the renamed model failed.
* A custom model the registry held at start stayed in the loaded table
  after the settings panel deleted or renamed it: still offered, still
  admitted, and run against the vendor its name routes to.
* Reading the registry live for every lookup then left a model that was
  running without its prices as soon as its entry was deleted or renamed,
  or the file could not be read: the answer the provider had already
  charged for ended the task in ``Cannot calculate budget for unknown
  model``, its tokens and cost unrecorded.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from kiss.tests.conftest import source_pinned_env

_GOOD = {"context_length": 8192, "input_price_per_1M": 1.5, "output_price_per_1M": 3}
_ENDPOINT = "http://127.0.0.1:9/v1"


def _run(code: str, home: Path, extra_env: dict[str, str] | None = None) -> dict[str, Any]:
    """Run *code* in a fresh interpreter with ``KISS_HOME=home``; return its JSON output."""
    env = source_pinned_env(KISS_HOME=str(home))
    env.pop("KISS_MODEL_INFO_PATH", None)
    env.update(extra_env or {})
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    result: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    return result


def _home_with_registry(tmp_path: Path, registry: dict[str, Any]) -> Path:
    """Create a ``KISS_HOME`` whose ``MY_MODELS.json`` holds *registry*."""
    home = tmp_path / "kiss_home"
    home.mkdir()
    (home / "MY_MODELS.json").write_text(json.dumps(registry), encoding="utf-8")
    return home


_BAD_PRICES = {
    "claude-my-str": {
        "context_length": 200000, "input_price_per_1M": "3", "output_price_per_1M": 15
    },
    "gpt-my-null": {"context_length": 200000, "input_price_per_1M": None, "output_price_per_1M": 1},
    "gemini-my-bool": {
        "context_length": 1000, "input_price_per_1M": True, "output_price_per_1M": 1
    },
    "my-local-str-out": {
        "context_length": 1000, "input_price_per_1M": 1, "output_price_per_1M": "2"
    },
    "my-local-str-ctx": {
        "context_length": "8192", "input_price_per_1M": 1, "output_price_per_1M": 2
    },
    "claude-my-cache": {**_GOOD, "cache_read_price_per_1M": "0.1"},
    "gpt-my-alias-int-high": {**_GOOD, "alias_of": 123},
    "gpt-my-alias-list-high": {**_GOOD, "alias_of": ["gpt-4"]},
    "gpt-my-alias-dict-high": {**_GOOD, "alias_of": {"base": "gpt-4"}},
    "my-fallback-int": {**_GOOD, "fallback": 123},
    "my-fallback-list": {**_GOOD, "fallback": ["gpt-4"]},
    "my-openrouter-fallback-int": {**_GOOD, "openrouter_fallback": 123},
    "claude-my-thinking-bool": {**_GOOD, "thinking": True},
    "claude-my-thinking-list": {**_GOOD, "thinking": ["high"]},
}

_LOOKUPS = """
import json
from kiss.core.kiss_error import KISSError
from kiss.core.models import model_info as mi

def cost(name):
    try:
        return mi.calculate_cost(name, 1_000_000, 0)
    except KISSError:
        return "unknown"

names = %r
result = {name: [mi.is_known_model(name), cost(name)] for name in names}
"""


def test_import_skips_registry_entries_with_non_numeric_prices(tmp_path: Path) -> None:
    home = _home_with_registry(tmp_path, {**_BAD_PRICES, "my-good": _GOOD})
    code = _LOOKUPS % [*_BAD_PRICES, "my-good"] + "print(json.dumps(result))\n"
    result = _run(code, home)
    assert result.pop("my-good") == [True, 1.5]
    assert result == {name: [False, "unknown"] for name in _BAD_PRICES}


def test_entries_added_after_start_with_bad_prices_are_unknown(tmp_path: Path) -> None:
    home = _home_with_registry(tmp_path, {})
    late = json.dumps({**_BAD_PRICES, "my-good": _GOOD})
    code = (
        _LOOKUPS % [*_BAD_PRICES, "my-good"]
        + f"mi.USER_MY_MODELS_PATH.write_text({late!r}, encoding='utf-8')\n"
        + "result = {name: [mi.is_known_model(name), cost(name)] for name in names}\n"
        + "print(json.dumps(result))\n"
    )
    result = _run(code, home)
    assert result.pop("my-good") == [True, 1.5]
    assert result == {name: [False, "unknown"] for name in _BAD_PRICES}


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("claude-only-here", {"input_price_per_1M": "3"}),
        ("gpt-only-here-high", {"alias_of": 123}),
        ("gpt-only-here-high", {"alias_of": ["gpt-4"]}),
        ("gpt-only-here-high", {"alias_of": {"base": "gpt-4"}}),
        ("claude-only-here", {"fallback": 123}),
        ("claude-only-here", {"openrouter_fallback": ["openrouter/openai/gpt-4"]}),
        ("claude-only-here", {"thinking": ["high"]}),
    ],
)
def test_a_user_catalog_with_a_string_price_falls_back_to_the_bundled_one(
    tmp_path: Path, name: str, bad: dict[str, Any]
) -> None:
    home = _home_with_registry(tmp_path, {})
    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(json.dumps({name: {**_GOOD, **bad}}), encoding="utf-8")
    code = (
        "import json\n"
        "from kiss.core.models import model_info as mi\n"
        f"print(json.dumps([{name!r} in mi.MODEL_INFO, len(mi.MODEL_INFO) > 100]))\n"
    )
    assert _run(code, home, {"KISS_MODEL_INFO_PATH": str(catalog)}) == [False, True]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes are POSIX")
@pytest.mark.parametrize("linked", [False, True], ids=["pipe", "link-to-pipe"])
def test_a_named_pipe_for_the_registry_or_the_catalog_is_not_waited_on(
    tmp_path: Path, linked: bool
) -> None:
    """A pipe nobody writes to, at either path or behind a link there, is refused unread.

    A plain ``open`` of it never returns: the import, and with it every
    KISS process, hung there (as did a settings save, holding the edit
    locks).  Both now read as unreadable files: the bundled catalog is
    loaded, the registry holds no model and a save is refused.
    """
    home = tmp_path / "kiss_home"
    home.mkdir()
    places = {"registry": home / "MY_MODELS.json", "catalog": tmp_path / "MODEL_INFO.json"}
    for kind, place in places.items():
        pipe = tmp_path / f"{kind}.pipe" if linked else place
        os.mkfifo(pipe)
        if linked:
            place.symlink_to(pipe)
    code = (
        "import json\n"
        "from kiss.core.models import model_info as mi\n"
        f"saved = mi.save_custom_model('piped-model', {_ENDPOINT!r})\n"
        "print(json.dumps([len(mi.MODEL_INFO) > 100, mi.list_custom_models(), saved]))\n"
    )
    loaded, custom, saved = _run(code, home, {"KISS_MODEL_INFO_PATH": str(places["catalog"])})
    assert (loaded, custom) == (True, [])
    assert "unreadable" in saved


_CUSTOM_MODEL_RUN = """
import json
from kiss.core.models import model_info as mi

def run(name):
    built = mi.model(name, model_config=mi.custom_model_config(name))
    return [built.model_name, mi.calculate_cost(built.model_name, 1_000_000, 0)]

result = {"merged": run("openai/gpt-5-custom")}
mi.save_custom_model("anthropic/claude-custom-late", endpoint=%r)
result["hot_added"] = run("anthropic/claude-custom-late")
bundled = next(n for n in sorted(mi.MODEL_INFO) if n.startswith("gpt-"))
alias = mi.model("openai/" + bundled, model_config={"base_url": %r, "api_key": "x"})
result["harbor_alias"] = [alias.model_name == bundled]
print(json.dumps(result))
"""


def test_model_keeps_a_registered_custom_name(tmp_path: Path) -> None:
    home = _home_with_registry(
        tmp_path, {"openai/gpt-5-custom": {**_GOOD, "endpoint": _ENDPOINT, "api_key": "k"}}
    )
    result = _run(_CUSTOM_MODEL_RUN % (_ENDPOINT, _ENDPOINT), home)
    assert result["merged"] == ["openai/gpt-5-custom", 1.5]
    assert result["hot_added"] == ["anthropic/claude-custom-late", 0.0]
    assert result["harbor_alias"] == [True]


_BEDROCK = "bedrock/global.anthropic.claude-opus-4-6-v1"
_TWIN = "openrouter/acme/fx19-twin"
_REGISTERED_AT_START = {
    **{
        name: {**_GOOD, "endpoint": _ENDPOINT}
        for name in ("gpt-fx19-deleted", "gpt-fx19-renamed", "gpt-fx19-kept", "gpt-fx19-bundled")
    },
    _BEDROCK: _GOOD,
    _TWIN: _GOOD,
}

_DELETE_AND_RENAME = """
import json
import os
from pathlib import Path
from kiss.agents.sorcar.sea_lint import lint_all
from kiss.core.models import model_info as mi
from kiss.server.autocomplete import ranked_function_calling_models

SEA = '''
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def description(self):
        return "a test SEA"

    def settings(self, settings):
        return settings | {"model": %%r}
'''

def sea_naming(model, number):
    script = Path(os.environ["KISS_HOME"]) / f"lint{number}" / f"lint{number}_sea.py"
    script.parent.mkdir()
    script.write_text(SEA %% model, encoding="utf-8")
    return script

def state():
    return {
        "available": [n for n in gpt if n in mi.get_available_models()],
        "picker": [n for n in gpt if n in ranked_function_calling_models()],
        "known": [n for n in names if mi.is_known_model(n)],
        "lints_clean": [n for n, script in zip(gpt, seas) if not lint_all([script])],
        "bedrock": mi.registered_bedrock_model(cheapest=True),
        "twin": mi.openrouter_twin("fx19-twin"),
    }

names = %r
gpt = [n for n in names if n.startswith("gpt-")]
seas = [sea_naming(n, number) for number, n in enumerate(gpt)]
result = {"loaded": state()}
for name in ("gpt-fx19-deleted", "gpt-fx19-bundled", %r, %r):
    assert mi.delete_custom_model(name) is None
assert mi.save_custom_model("gpt-fx19-renamed-to", %r, original_name="gpt-fx19-renamed") is None
result["edited"] = state()
print(json.dumps(result))
"""


def test_a_custom_model_deleted_or_renamed_after_start_is_gone_at_once(tmp_path: Path) -> None:
    """A custom model loaded at start counts only while the registry holds its name.

    The loaded table kept the entry until the next start, so the deleted
    model was still offered by the picker and admitted with the vendor key
    of its name (a private ``gpt-*`` gateway model then ran against
    OpenAI), still the default Bedrock pick and still a fallback twin.
    ``sea lint`` read the loaded table too: a SEA naming the deleted model
    linted clean and one naming the new name was an ``unknown-model``.
    The catalog's own ``gpt-fx19-bundled`` keeps its loaded entry when its
    override goes.
    """
    home = _home_with_registry(tmp_path, _REGISTERED_AT_START)
    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(json.dumps({"gpt-fx19-bundled": _GOOD}), encoding="utf-8")
    names = [*_REGISTERED_AT_START, "gpt-fx19-renamed-to"]
    code = _DELETE_AND_RENAME % (names, _BEDROCK, _TWIN, _ENDPOINT)
    result = _run(code, home, {"KISS_MODEL_INFO_PATH": str(catalog), "OPENAI_API_KEY": "k"})
    gpt = [name for name in _REGISTERED_AT_START if name.startswith("gpt-")]
    assert result["loaded"] == {
        "available": gpt,
        "picker": gpt,
        "known": list(_REGISTERED_AT_START),
        "lints_clean": gpt,
        "bedrock": _BEDROCK,
        "twin": _TWIN,
    }
    assert result["edited"] == {
        "available": ["gpt-fx19-kept", "gpt-fx19-bundled"],
        "picker": ["gpt-fx19-kept", "gpt-fx19-bundled"],
        "known": ["gpt-fx19-kept", "gpt-fx19-bundled", "gpt-fx19-renamed-to"],
        "lints_clean": ["gpt-fx19-kept", "gpt-fx19-bundled", "gpt-fx19-renamed-to"],
        "bedrock": None,
        "twin": None,
    }


_REUSED = "gpt-fx182-reused"
_BEDROCK_CHEAP = "bedrock/global.acme.fx182-cheap-v1"
_BEDROCK_MID = "bedrock/global.acme.fx182-mid-v1"
_TWIN_BASE = "openrouter/openai/gpt-fx182"
_REUSE_REGISTRY = {
    _REUSED: {**_GOOD, "endpoint": _ENDPOINT},
    _BEDROCK_CHEAP: {**_GOOD, "output_price_per_1M": 1},
    _BEDROCK_MID: {**_GOOD, "output_price_per_1M": 10},
    _TWIN_BASE + "-high": {**_GOOD, "alias_of": _TWIN_BASE},
}

_REUSE_NAMES = """
import json
from kiss.core.models import model_info as mi

def state():
    return [
        %r in mi.get_available_models(),
        mi.registered_bedrock_model(cheapest=True),
        mi.openrouter_twin("gpt-fx182-high"),
    ]

result = {"loaded": state()}
mi.USER_MY_MODELS_PATH.write_text(%r, encoding="utf-8")
result["edited"] = state()
print(json.dumps(result))
"""


def test_a_selection_goes_by_the_entry_a_reused_name_has_now(tmp_path: Path) -> None:
    """The picker, the Bedrock default and the fallback twin read the registry as it is now.

    They read the flags and prices loaded at start: a chat model's name
    given to an embedding model stayed in the picker, a Bedrock id whose
    entry now costs $100/M was still the cheapest, and the OpenRouter
    effort alias the registry no longer holds was still the twin of the
    direct alias, whose bare twin is there.
    """
    home = _home_with_registry(tmp_path, _REUSE_REGISTRY)
    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(
        json.dumps({
            "gpt-fx182": _GOOD,
            "gpt-fx182-high": {**_GOOD, "alias_of": "gpt-fx182"},
            _TWIN_BASE: _GOOD,
        }),
        encoding="utf-8",
    )
    edited = {
        _REUSED: {**_GOOD, "endpoint": _ENDPOINT, "gen": False},
        _BEDROCK_CHEAP: {**_GOOD, "output_price_per_1M": 100},
        _BEDROCK_MID: {**_GOOD, "output_price_per_1M": 10},
    }
    code = _REUSE_NAMES % (_REUSED, json.dumps(edited))
    result = _run(code, home, {"KISS_MODEL_INFO_PATH": str(catalog), "OPENAI_API_KEY": "k"})
    assert result == {
        "loaded": [True, _BEDROCK_CHEAP, _TWIN_BASE + "-high"],
        "edited": [False, _BEDROCK_MID, _TWIN_BASE],
    }


_BEDROCK_CLAUDE = "bedrock/global.anthropic.claude-fx182-v1:0"
_BEDROCK_GPT_A = "bedrock/global.openai.gpt-fx182-a"
_BEDROCK_GPT_B = "bedrock/global.openai.gpt-fx182-b"

_STRONG_BEDROCK = """
import json, sys
from kiss.core.models import model_families as mf, model_info as mi

def edit_while_ranking(frame, event, arg):
    if event == "call" and frame.f_code is mf._bedrock_rank.__code__:
        sys.setprofile(None)
        mi.USER_MY_MODELS_PATH.write_text(%r, encoding="utf-8")

sys.setprofile(edit_while_ranking)
try:
    during = list(mf._strong_bedrock_models())
finally:
    sys.setprofile(None)
print(json.dumps({"during": during, "after": list(mf._strong_bedrock_models())}))
"""


def test_the_strongest_bedrock_model_of_the_other_family_is_ranked_by_one_reading(
    tmp_path: Path,
) -> None:
    """P182-5: the other family's Bedrock model is ranked by the registry as it is, read once.

    The candidates were filtered by the registry but ranked by the
    prices loaded at start: GPT profile A, whose name went to a $1
    model since, still outranked the $9 B.  An edit that lands while the
    ids are ranked is the next selection's: the one under way ranks by
    the reading it filtered by.
    """
    loaded = {
        _BEDROCK_CLAUDE: {**_GOOD, "output_price_per_1M": 100},
        _BEDROCK_GPT_A: {**_GOOD, "output_price_per_1M": 10},
        _BEDROCK_GPT_B: {**_GOOD, "output_price_per_1M": 9},
    }
    home = _home_with_registry(tmp_path, loaded)
    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(json.dumps({"gpt-fx182-other": _GOOD}), encoding="utf-8")
    reused = {**loaded, _BEDROCK_GPT_A: {**_GOOD, "output_price_per_1M": 1}}
    code = _STRONG_BEDROCK % json.dumps(reused)
    result = _run(code, home, {"KISS_MODEL_INFO_PATH": str(catalog)})
    assert result == {
        "during": [_BEDROCK_CLAUDE, _BEDROCK_GPT_A],
        "after": [_BEDROCK_CLAUDE, _BEDROCK_GPT_B],
    }


_RUNNING = "gpt-fx19c-running"
_GATEWAY = "openai/gpt-fx19c-listed"
_ROUTER = "fx19c-router-xhigh"

_ENDPOINT_SERVER = """
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

name = %r
registry = Path(os.environ["KISS_HOME"]) / "MY_MODELS.json"
sent = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        sent.append(json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"])
        if len(sent) == 2:
            edit_registry()
        body = json.dumps({
            "id": "chatcmpl-fx19c", "object": "chat.completion", "created": 1, "model": name,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "done"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
endpoint = f"http://127.0.0.1:{server.server_port}/v1"
entry = json.dumps({name: {**%r, "endpoint": endpoint}})


def price(model):
    try:
        return mi.calculate_cost(model, 1_000_000, 0)
    except KISSError:
        return "unknown"


def run(model_config):
    try:
        answer = agent.run(
            name, "Say done", is_agentic=False, model_config=model_config,
            verbose=False, print_prompts=False, compaction=False,
        )
    except KISSError as error:
        answer = str(error)
    return [answer, agent.total_tokens_used, agent.budget_used]
"""

_RUN_THROUGH_AN_EDIT = _ENDPOINT_SERVER + """
loaded, edit = %r, %r
if loaded:
    registry.write_text(entry, encoding="utf-8")

import yaml

from kiss.core.base import collecting_trajectories
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import KISSError
from kiss.core.models import model_info as mi

if not loaded:
    registry.write_text(entry, encoding="utf-8")


def edit_registry():
    # The reused model's request is in flight: the registry changes under it.
    if edit == "delete":
        assert mi.delete_custom_model(name) is None
    elif edit == "rename":
        assert mi.save_custom_model(name + "-to", endpoint, original_name=name) is None
    elif edit == "corrupt":
        registry.write_text("{", encoding="utf-8")
    else:
        registry.unlink()
        registry.mkdir()


def registration():
    return [
        mi.is_known_model(name),
        name in mi.get_available_models(),
        mi.custom_model_config(name) is not None,
    ]


def task(model_config):
    runs.append(run(model_config))
    models.append(agent.model)


with collecting_trajectories():  # The saved trajectory is checked below.
    agent = KISSAgent("fx19c tab")  # As a tab keeps its agent, and its model, between tasks.
config = mi.custom_model_config(name)
result = {"registered": registration()}
runs, models = [], []
# A task of the daemon runs on a thread of its own.  The second one names no endpoint, so the
# agent reuses the model the first one built.
for model_config in (config, None):
    thread = threading.Thread(target=task, args=(model_config,))
    thread.start()
    thread.join()
result.update(
    runs=runs,
    reused=models[0] is models[1],
    edited=registration(),
    name=price(name),
    running=[
        price(agent.model),
        mi.get_max_context_length(agent.model),
        mi.get_cache_discount(agent.model),
        mi.get_cache_write_ratio(agent.model),
    ],
    saved=yaml.safe_load(agent.get_trajectory_path().read_text(encoding="utf-8"))["max_tokens"],
    built_after=price(mi.model(name, model_config=config)),
)
if edit in ("corrupt", "unreadable"):
    if edit == "unreadable":
        registry.rmdir()
    registry.write_text(entry, encoding="utf-8")
    result["readable_again"] = [*registration(), price(name)]
server.shutdown()
print(json.dumps(result))
"""


@pytest.mark.parametrize("loaded", [True, False], ids=["loaded-at-start", "added-later"])
@pytest.mark.parametrize("edit", ["delete", "rename", "corrupt", "unreadable"])
def test_a_model_that_is_running_keeps_its_prices_when_its_registration_goes(
    tmp_path: Path, edit: str, loaded: bool
) -> None:
    """A registry edit is not a Stop: the running model's answers are still billed.

    One real :class:`KISSAgent` runs twice against a local endpoint, each
    run on a thread of its own, the second reusing the model the first
    built.  While the second request is in flight the model's registry
    entry is deleted or renamed, or the registry is left half-written or
    unreadable.  The answer is returned and its 15 tokens are billed at
    the prices the model was built with, whichever thread built it; its
    context window (the one the run's saved trajectory records too) and
    cache price ratios stay known.  New work sees the
    edit at once: the name is neither known nor available, has no
    endpoint and no price, although the model is still referenced, and a
    model built then is one of an unknown name.
    """
    home = tmp_path / "kiss_home"
    home.mkdir()
    entry = {**_GOOD, "cache_read_price_per_1M": 0.3, "cache_write_price_per_1M": 3}
    code = _RUN_THROUGH_AN_EDIT % (_RUNNING, entry, loaded, edit)
    result = _run(code, home, {"OPENAI_API_KEY": "k"})
    billed = ["done", 15, pytest.approx(3e-05)]
    # Only a model loaded at start is in the table the picker walks.
    assert result.pop("registered") == [True, loaded, True]
    if edit in ("corrupt", "unreadable"):
        assert result.pop("readable_again") == [True, loaded, True, 1.5]
    assert result == {
        "runs": [billed, billed],
        "reused": True,
        "edited": [False, False, False],
        "name": "unknown",
        "running": [1.5, 8192, pytest.approx(0.2), pytest.approx(10)],
        "saved": 8192,
        "built_after": "unknown",
    }


_DELETE_AS_THE_MODEL_IS_BUILT = _ENDPOINT_SERVER + """
loaded = %r
if loaded:
    registry.write_text(entry, encoding="utf-8")

from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import KISSError
from kiss.core.models import model_info as mi
from kiss.core.models.model import Model

if not loaded:
    registry.write_text(entry, encoding="utf-8")

step = %s
deleted = []


def delete_after_the_step(frame, event, arg):
    # Schedules only: the settings panel's delete, on its own thread, lands as the step of
    # the factory returns.
    if frame.f_code is not step.__code__:
        return None
    if event == "return":
        sys.settrace(None)
        editor = threading.Thread(target=mi.delete_custom_model, args=(name,))
        editor.start()
        editor.join()
        deleted.append(mi.custom_model_config(name) is None)
    return delete_after_the_step


agent = KISSAgent("fx19c gateway task")
config = mi.custom_model_config(name)
registered = mi.calculate_cost(name, 10, 5)
sys.settrace(delete_after_the_step)
try:
    ran = run(config)
finally:
    sys.settrace(None)
server.shutdown()
print(json.dumps({
    "deleted_as_built": deleted,
    "sent": sent,
    "effort": agent.model.model_config.get("reasoning_effort"),
    "run": ran,
    "registered": registered,
    "name_now": mi.calculate_cost(name, 10, 5),
}))
"""


@pytest.mark.parametrize(
    "step", ["mi._read_my_models", "Model.__init__"], ids=["registry-read", "adapter-built"]
)
@pytest.mark.parametrize(
    ("name", "loaded"), [(_GATEWAY, True), (_ROUTER, False)], ids=["gateway", "router-added-later"]
)
def test_a_model_is_billed_by_the_entry_its_route_was_chosen_by(
    tmp_path: Path, name: str, loaded: bool, step: str
) -> None:
    """The entry that routes a model to its gateway is the one its answers are billed by.

    ``openai/gpt-fx19c-listed`` is a gateway's id, registered with the
    gateway's prices; the catalog lists ``gpt-fx19c-listed``, so once the
    entry is deleted the name reads as the harbor form of the listed
    model.  The delete lands while the factory builds the model, as soon
    as it has read the registry or once the adapter is constructed: the
    request still goes to the gateway under the gateway's id, and is
    billed at the gateway's prices, not at the listed model's.

    ``fx19c-router-xhigh`` is a router's own id, registered after start
    with an effort; the catalog lists ``fx19c-router``, so once the entry
    is deleted the name reads as that model's ``-xhigh`` alias.  The
    adapter read the registry again for the id it sends and for its
    effort: the request reached the router as ``fx19c-router``, without
    the effort, at the prices of the entry that named neither.
    """
    home = tmp_path / "kiss_home"
    home.mkdir()
    catalog = tmp_path / "MODEL_INFO.json"
    listed = [_GATEWAY.removeprefix("openai/"), _ROUTER.removesuffix("-xhigh")]
    catalog.write_text(json.dumps(dict.fromkeys(listed, _GOOD)), encoding="utf-8")
    entry = {**_GOOD, "input_price_per_1M": 99, "output_price_per_1M": 99, "thinking": "high"}
    code = _DELETE_AS_THE_MODEL_IS_BUILT % (name, entry, loaded, step)
    result = _run(code, home, {"KISS_MODEL_INFO_PATH": str(catalog), "OPENAI_API_KEY": "k"})
    assert result == {
        "deleted_as_built": [True],
        "sent": [name],
        "effort": "high",
        "run": ["done", 15, pytest.approx(0.001485)],
        "registered": pytest.approx(0.001485),
        "name_now": pytest.approx(3e-05),
    }


_PRICE_EDIT = """
import json
from kiss.core.models import model_info as mi

name, config = "fx19c-edited", {"base_url": %r}


def register(price):
    entry = {**%r, "input_price_per_1M": price, "endpoint": config["base_url"]}
    mi.USER_MY_MODELS_PATH.write_text(json.dumps({name: entry}), encoding="utf-8")


def read(model):
    # By keyword, as callers of the name-only readers may have written them.
    return [
        mi.calculate_cost(model_name=model, num_input_tokens=1_000_000, num_output_tokens=0),
        mi.get_max_context_length(model_name=model),
        mi.get_cache_discount(model_name=model),
        mi.get_cache_write_ratio(model_name=model),
    ]


register(1.5)
older = mi.model(name, model_config=config)
register(2.5)
newer = mi.model(name, model_config=config)
print(json.dumps([read(older), read(newer), read(name)]))
"""


@pytest.mark.parametrize("loaded", [True, False], ids=["loaded-at-start", "added-later"])
def test_a_price_edit_reaches_the_models_built_after_it(tmp_path: Path, loaded: bool) -> None:
    """A model keeps the entry it was built with; the name and later models follow the edit.

    A custom model loaded at start follows it too (it stayed as loaded
    until the next start): only an entry of the bundled catalog,
    overridden by the registry or not, is the one loaded at start.
    """
    entry = {**_GOOD, "cache_read_price_per_1M": 0.3, "cache_write_price_per_1M": 3}
    home = _home_with_registry(
        tmp_path, {"fx19c-edited": {**entry, "endpoint": _ENDPOINT}} if loaded else {}
    )
    rest = [8192, pytest.approx(0.3 / 1.5), pytest.approx(10)]
    edited = [2.5, 8192, pytest.approx(0.3 / 2.5), pytest.approx(10)]
    assert _run(_PRICE_EDIT % (_ENDPOINT, entry), home) == [[1.5, *rest], edited, edited]


_STARTED_WITH = {
    "fx19c-reused": {**_GOOD, "thinking": "low", "endpoint": "http://127.0.0.1:9/old/v1"},
    "fx19c-renamed": {
        "context_length": 4096,
        "input_price_per_1M": 20,
        "output_price_per_1M": 40,
        "thinking": "high",
        "use_responses_api": True,
        "endpoint": "http://127.0.0.1:9/renamed/v1",
    },
    "fx19c-base": {**_GOOD, "endpoint": "http://127.0.0.1:9/base/v1"},
    "fx19c-base-xhigh": {**_GOOD, "thinking": "high", "endpoint": "http://127.0.0.1:9/own/v1"},
}

_A_NAME_GIVEN_TO_ANOTHER_MODEL = """
import json
from kiss.core.models import model_info as mi

reused, own_id = "fx19c-reused", "fx19c-base-xhigh"


def build(name):
    return mi.model(name, model_config=mi.custom_model_config(name))


def read(model):
    return [
        type(model).__name__, model.base_url, model._api_model_name,
        model.model_config.get("reasoning_effort"),
        mi.calculate_cost(model, 1_000_000, 0), mi.get_max_context_length(model),
    ]


result = {}
if %r:
    older = build(reused)
    # The settings panel: a delete, a rename onto the deleted name, a delete.
    assert mi.delete_custom_model(reused) is None
    new_endpoint = "http://127.0.0.1:9/new/v1"
    assert mi.save_custom_model(reused, new_endpoint, original_name="fx19c-renamed") is None
    assert mi.delete_custom_model(own_id) is None
    result["older"] = read(older)
result["now"] = [
    read(build(reused)), mi.calculate_cost(reused, 1_000_000, 0),
    mi.is_known_model(own_id), read(build(own_id)),
]
print(json.dumps(result))
"""


def test_a_deleted_name_given_to_another_model_is_that_model_at_once(tmp_path: Path) -> None:
    """A name the settings panel registers anew is the new model now, as after a restart.

    Four custom models are loaded at start.  One is deleted and its name
    given to another (a rename onto it, to a new endpoint); a router's
    own ``-xhigh`` id is deleted, which leaves the name as the alias of
    its base.  The loaded entry answered for a name while the registry
    held any entry under it: a model built for the reused name called
    the new endpoint on the old model's transport, at its prices, context
    length and effort, and the deleted id had no endpoint, yet was sent
    as itself with its effort.  Both now read as a fresh process reads
    them; a model built before the edits is still the one it was built as.
    """
    home = _home_with_registry(tmp_path, _STARTED_WITH)
    daemon = _run(_A_NAME_GIVEN_TO_ANOTHER_MODEL % True, home)
    old = "http://127.0.0.1:9/old/v1"
    assert daemon.pop("older") == ["OpenAICompatibleModel", old, "fx19c-reused", "low", 1.5, 8192]
    new = "http://127.0.0.1:9/new/v1"
    base = "http://127.0.0.1:9/base/v1"
    assert daemon == {
        "now": [
            ["OpenAICompatibleModel2", new, "fx19c-reused", "high", 20, 4096],
            20,
            True,
            ["OpenAICompatibleModel", base, "fx19c-base", None, 1.5, 8192],
        ]
    }
    assert _run(_A_NAME_GIVEN_TO_ANOTHER_MODEL % False, home) == daemon


_AN_ALIAS_UNDER_A_LITERALS_NAME = """
import json
from kiss.core.models import model_info as mi


def read(name):
    model = mi.model(name, model_config=mi.custom_model_config(name))
    return [model.info.alias_of, model._api_model_name, model.model_config.get("reasoning_effort")]


if %r:
    # The settings panel: a delete and a rename of an alias onto the deleted
    # name, and a rename of another alias to a name that is new.
    endpoint = "http://127.0.0.1:9/alias/v1"
    assert mi.delete_custom_model("fx20-gw-high") is None
    assert mi.save_custom_model("fx20-gw-high", endpoint, original_name="fx20-one-high") is None
    assert mi.save_custom_model("fx20-new-low", endpoint, original_name="fx20-two-low") is None
print(json.dumps({"sent": [read("fx20-gw-high"), read("fx20-new-low")]}))
"""


def test_an_alias_given_a_literals_name_or_a_new_name_is_sent_as_its_base(tmp_path: Path) -> None:
    """Round 2 (C6-R2): a name is an alias while the registry holds the marker under it.

    Only an entry that was loaded as an alias was looked up in the
    registry: a marked alias renamed onto the name of a literal model
    loaded at start, or to a name that is new, was sent under its own
    name until the restart, with the alias's effort, while its metadata
    already named the base.  Both are sent as the base at once, as a
    fresh process sends them.
    """
    alias = {**_GOOD, "alias_of": "fx20-base", "endpoint": "http://127.0.0.1:9/alias/v1"}
    home = _home_with_registry(tmp_path, {
        "fx20-base": {**_GOOD, "endpoint": "http://127.0.0.1:9/base/v1"},
        "fx20-gw-high": {**_GOOD, "endpoint": "http://127.0.0.1:9/gw/v1"},
        "fx20-one-high": {**alias, "thinking": "high"},
        "fx20-two-low": {**alias, "thinking": "low"},
    })
    daemon = _run(_AN_ALIAS_UNDER_A_LITERALS_NAME % True, home)
    sent = [["fx20-base", "fx20-base", "high"], ["fx20-base", "fx20-base", "low"]]
    assert daemon == {"sent": sent}
    assert _run(_AN_ALIAS_UNDER_A_LITERALS_NAME % False, home) == daemon


_PRICE_FAMILY = {
    "fx24-alias-high": {**_GOOD, "alias_of": "gpt-5.5", "endpoint": _ENDPOINT},
    "fx24-literal-high": {**_GOOD, "endpoint": _ENDPOINT},
}

_A_BUILT_MODELS_PRICE_FAMILY = """
import json
import os
from pathlib import Path
from kiss.core.models import model_info as mi

registry, loaded, edit = %r, %r, %r
alias, literal = registry
if not loaded:
    path = Path(os.environ["KISS_HOME"]) / "MY_MODELS.json"
    path.write_text(json.dumps(registry), encoding="utf-8")


def billed(model):
    # A prompt over the 272K tokens of GPT-5.5's long-context tier, and its Fast tier.
    return [
        mi.calculate_cost(model, 500_000, 0),
        model.cost_multiplier_for_response({"service_tier": "fast"}),
    ]


models = [mi.model(name, model_config=mi.custom_model_config(name)) for name in registry]
before = [billed(model) for model in models]
# The settings panel: both models deleted, each given the name of the other,
# or the alias renamed to a name without a level, which is sent as it is.
renamed = None
if edit == "delete":
    for name in registry:
        assert mi.delete_custom_model(name) is None
elif edit == "swap":
    for new, old in (("fx24-spare", alias), (alias, literal), (literal, "fx24-spare")):
        assert mi.save_custom_model(new, %r, original_name=old) is None
else:
    assert mi.save_custom_model("fx24-front", %r, original_name=alias) is None
    front = mi.model("fx24-front", model_config=mi.custom_model_config("fx24-front"))
    renamed = [front.model_name, billed(front)]
print(json.dumps({
    "before": before, "after": [billed(model) for model in models], "renamed": renamed,
}))
"""


@pytest.mark.parametrize("loaded", [True, False])
@pytest.mark.parametrize("edit", ["delete", "swap", "rename"])
def test_a_built_model_keeps_the_price_family_of_the_base_it_sends(
    tmp_path: Path, loaded: bool, edit: str
) -> None:
    """P182-4: a running model is billed by the family of the model its entry names.

    The prices of a built model are those of the entry it was built
    with, but the rules that go by the model family (the long-context
    uplift, the processing tier's factor) asked the registry, as it is
    now, what the model's name is an alias of.  A custom alias of
    GPT-5.5 that was deleted, or whose name went to a literal model,
    while it ran lost the 2x of its 500K-token prompt and the 2.5x of
    the Fast tier, though it still sent ``gpt-5.5``; a literal model
    whose name went to such an alias gained both.  An alias renamed to a
    name without a level sends that name, and is billed as the literal
    model it now is.
    """
    home = _home_with_registry(tmp_path, _PRICE_FAMILY if loaded else {})
    script = _A_BUILT_MODELS_PRICE_FAMILY % (_PRICE_FAMILY, loaded, edit, _ENDPOINT, _ENDPOINT)
    result = _run(script, home)
    assert result["before"] == [[1.5, 2.5], [0.75, 2.0]]
    assert result["after"] == result["before"]
    assert result["renamed"] == (
        ["fx24-front", [0.75, 2.0]] if edit == "rename" else None
    )


_AN_ALIAS_DELETED_WHILE_IT_IS_PRICED = """
import json
import os
import sys
from pathlib import Path
from kiss.core.models import model_info as mi

path = Path(os.environ["KISS_HOME"]) / "MY_MODELS.json"
path.write_text(json.dumps(%r), encoding="utf-8")


def delete_before_normalization(frame, event, arg):
    # The entry is read and built; its cache prices are about to be derived.
    if event == "call" and frame.f_code.co_name == "_normalize_entry":
        sys.settrace(None)
        path.write_text("{}", encoding="utf-8")


sys.settrace(delete_before_normalization)
cost = mi.calculate_cost("fx24-alias-high", 0, 0, 100_000)
sys.settrace(None)
print(json.dumps({"cached": cost}))
"""


def test_an_alias_added_after_start_is_priced_by_the_entry_that_was_read(tmp_path: Path) -> None:
    """P182-4: one reading of the registry gives an added alias its entry and its cache prices.

    The cache prices of an entry added after start are derived when it
    is looked up, by the family of the model it is an alias of, which
    was read from the registry a second time: deleted in between, the
    alias of GPT-5.5 was billed 100K cached tokens at the input price
    instead of at a tenth of it.
    """
    home = _home_with_registry(tmp_path, {})
    result = _run(_AN_ALIAS_DELETED_WHILE_IT_IS_PRICED % _PRICE_FAMILY, home)
    assert result == {"cached": pytest.approx(0.015)}


# One bundled model per capability a settings-panel save must keep: the
# Responses transport (its thinking aliases mirror the base's flag), a
# decisions-only model, an embedding model, a model with an OpenRouter
# fallback and the Anthropic thinking overrides, and one with a declared
# fallback.
_FLAGGED = (
    "gpt-6-astra",
    "openrouter/~typesafe/jev-latest",
    "text-embedding-3-small",
    "claude-fable-5",
    "openrouter/anthropic/claude-fable-5",
)
_FLAGS = (
    "is_function_calling_supported",
    "is_embedding_supported",
    "is_generation_supported",
    "is_decisions_supported",
    "use_responses_api",
    "fallback",
    "openrouter_fallback",
    "extended_thinking",
    "adaptive_thinking",
)

_FLAG_SNAPSHOT = """
import json
from kiss.core.models import model_info as mi

names, flags, save = %r, %r, %r
related = [n for n in sorted(mi.MODEL_INFO) if n in names or mi.MODEL_INFO[n].alias_of in names]
result = {n: {f: getattr(mi.MODEL_INFO[n], f) for f in flags} for n in related}
if save:
    for n in names:
        assert mi.save_custom_model(n, endpoint=%r, api_key="k") is None
else:
    name = "openrouter/~typesafe/jev-latest"
    built = mi.model(name, model_config=mi.custom_model_config(name))
    result["decisions_class"] = type(built).__name__
print(json.dumps(result))
"""


def test_a_saved_credential_keeps_the_catalog_capability_flags(tmp_path: Path) -> None:
    """A settings-panel save of a bundled model keeps that model's flags.

    The seeded entry copied the context length, thinking level and
    prices only, and the loader replaces the bundled entry with it on
    the next start: a decisions-only model came back as a generative
    tool-calling one (built by the chat adapter instead of the decisions
    one), an embedding model entered the generation picker, and the
    Responses transport flag, the fallback model and the Anthropic
    thinking overrides were gone — the transport flag from every
    thinking alias of the base as well, since the aliases mirror it.
    The OpenRouter fallback ``update_models.py`` writes is kept as such:
    a save does not turn it into a declared ``fallback``.
    """
    home = _home_with_registry(tmp_path, {})
    before = _run(_FLAG_SNAPSHOT % (_FLAGGED, _FLAGS, True, _ENDPOINT), home)
    assert before["gpt-6-astra"]["use_responses_api"] is True
    assert before["gpt-6-astra-high"]["use_responses_api"] is True
    assert before["openrouter/~typesafe/jev-latest"]["is_decisions_supported"] is True
    assert before["text-embedding-3-small"]["is_embedding_supported"] is True
    assert before["claude-fable-5"]["fallback"] is None
    assert before["claude-fable-5"]["openrouter_fallback"]
    assert before["openrouter/anthropic/claude-fable-5"]["fallback"]
    assert before["claude-fable-5"]["adaptive_thinking"] is True
    after = _run(_FLAG_SNAPSHOT % (_FLAGGED, _FLAGS, False, _ENDPOINT), home)
    assert after.pop("decisions_class") == "DecisionsModel"
    assert after == before


_ONE_USER = """
import json, sys
from kiss.core.models import model_info as mi

names, dropped = %r, %r
registry, reads = str(mi.USER_MY_MODELS_PATH), []


def count_read(event, arguments):
    if event == "open" and str(arguments[0]) == registry:
        reads.append(event)


def fields(info):
    unlisted = ("catalog_own", "catalog_measured", "registry_entry", "loaded_endpoint")
    return info and {name: value for name, value in vars(info).items() if name not in unlisted}


def read(name):
    built = mi.model(name, model_config=mi.custom_model_config(name))
    loaded = mi.MODEL_INFO[name]
    shaped_by = loaded.loaded_endpoint
    return [
        str(getattr(built, "base_url", "")), built.api_key, list(mi.get_model_prices(name)),
        mi.calculate_cost(built, 100_000, 1_000), mi.calculate_cost(name, 100_000, 1_000),
        mi.get_max_context_length(name), mi._output_price(name),
        fields(mi._loaded_model_info(name)),
        [shaped_by and shaped_by[0], fields(loaded.catalog_own)],
        fields(loaded.catalog_measured),
    ]


result = {name: read(name) for name in names}
sys.addaudithook(count_read)
for name in names:
    mi._output_price(name)
mi.registered_bedrock_model(False)
result["registry reads"] = len(reads)
if dropped:
    assert mi.delete_custom_model(dropped) is None
    result["dropped"] = [mi.is_known_model(dropped), mi._output_price(dropped)]
print(json.dumps(result))
"""
_PRICES = ("input_price_per_1M", "output_price_per_1M")
_VENDOR_KEYS = {
    "ANTHROPIC_API_KEY": "anthropic-key",
    "AWS_BEARER_TOKEN_BEDROCK": "bedrock-bearer",
    "AWS_REGION": "us-east-1",
}


@pytest.mark.parametrize("private_package", ["", "0"])
def test_a_custom_model_answers_the_one_user_beside_the_entry_the_table_holds_without_it(
    tmp_path: Path, private_package: str
) -> None:
    """One user is answered by the registry, as ever; the table keeps the entry without it.

    ``MY_MODELS.json`` may give a catalog name to an endpoint: a custom
    model.  The one user of the machine is then sent there and priced by
    the registry's entry: for the name, its generated aliases and a name
    the registry alone knows.  Beside each entry a custom model shaped,
    the table keeps the registry key of that model
    (``ModelInfo.loaded_endpoint``), and beside each catalog name the
    registry overrides the catalog's own entry
    (``ModelInfo.catalog_own``): also where the registry only states a
    price without an endpoint, which is everybody's until the name is
    given one.  Beside a Bedrock profile whose ``claude-*`` model the
    registry overrides, it keeps the profile measured against the
    catalog's own model (``ModelInfo.catalog_measured``):
    Bedrock's premium is on it once, also when the model is registered
    at the profile's prices.  Those entries answer a guest of the
    machine who is kept from the custom model, and guests exist only
    with the private package (``KISS_SINGULARITY=0`` runs without it).
    Nobody is answered by them here, and what ranks by the table reads
    no registry for it: the branches for a kept caller (in
    ``_usable_entry``, ``_endpoint_withheld``, ``_claude_entry_withheld``,
    ``_callers_entry``, ``_guests_registry``, ``_output_price``,
    ``model_picker_sort_key`` and ``_offered_models``) cannot be reached
    by one user and are covered by
    ``singularity/tests/core/test_model_access.py``.
    """
    env = {**_VENDOR_KEYS, "KISS_SINGULARITY": private_package}
    model, alias = "claude-fable-5", "claude-fable-5-high"
    dear, both, stated = "claude-fable-5-1", "claude-haiku-5-5", "claude-sonnet-5"
    profiles = [f"bedrock/us.anthropic.{name}" for name in (model, dear, both, "claude-opus-4-7")]
    profile, dear_profile, both_profile, lone_profile = profiles
    listed = [model, alias, dear, both, stated, *profiles]
    (tmp_path / "alone").mkdir()
    alone = _run(_ONE_USER % (listed, ""), _home_with_registry(tmp_path / "alone", {}), env)
    assert all(alone[name][8:] == [[None, None], None] for name in listed)

    custom = {**_GOOD, "endpoint": _ENDPOINT, "api_key": "house-key"}
    registry = {
        model: {**custom, **dict(zip(_PRICES, [0.0, 0.0]))},
        # Priced as their Bedrock profiles are; the second is registered with its profile.
        dear: {**custom, **dict(zip(_PRICES, alone[dear_profile][2]))},
        both: {**custom, **dict(zip(_PRICES, alone[both_profile][2]))},
        both_profile: custom,
        lone_profile: custom,  # a profile whose ``claude-*`` model the registry leaves alone
        # Prices stated for a provider's model, no endpoint: one the catalog lists, one not.
        stated: _GOOD,
        "claude-house-note": _GOOD,
        **dict.fromkeys(["house-llama", "house-note", "gpt-stub"], custom),
        # A Bedrock model of the registry alone that embeds: no default is chosen among such.
        "bedrock/house-embedder": {**custom, "gen": False, "emb": True},
    }
    bundled = json.loads((Path(__file__).parents[3] / "core/models/MODEL_INFO.json").read_text())
    catalog = tmp_path / "MODEL_INFO.json"
    # Two names the catalog holds nothing usable for: the registry's entries stand in.
    catalog.write_text(
        json.dumps({**bundled, "house-note": "no entry", "gpt-stub": {"context_length": 1}})
    )
    only_registered = ["house-llama", "house-note", "gpt-stub", "claude-house-note"]
    after = _run(
        _ONE_USER % ([*listed, *only_registered], "house-llama"),
        _home_with_registry(tmp_path, registry),
        {**env, "KISS_MODEL_INFO_PATH": str(catalog)},
    )

    for name, prices in (
        (model, [0.0, 0.0]), (alias, [0.0, 0.0]), (both, alone[both_profile][2]),
        (both_profile, [1.5, 3]), (lone_profile, [1.5, 3]), ("house-llama", [1.5, 3]),
        ("house-note", [1.5, 3]),
    ):
        cost = pytest.approx((100_000 * prices[0] + 1_000 * prices[1]) / 1e6)
        sent = [_ENDPOINT, "house-key", prices, cost, cost, 8192, prices[1]]
        assert after[name][:7] == sent, name
    for name in (stated, "claude-house-note"):
        assert after[name][:3] == ["", "anthropic-key", [1.5, 3]], name
    assert after[profile][:3] == ["", "bedrock-bearer", alone[profile][2]]
    # A custom model the registry has dropped is unknown, and ranked by its loaded entry.
    assert after["dropped"] == [False, 3]
    # What ranks by the table reads no registry for the one user, whatever the registry holds:
    # not for a name a custom model shaped, nor for a Bedrock model that cannot generate.
    assert alone["registry reads"] == after["registry reads"] == 0

    for name, endpoint_of in (
        (model, model), (alias, model), (dear, dear), (both, both),
        (both_profile, both_profile), (lone_profile, lone_profile),
    ):
        assert after[name][8] == [endpoint_of, alone[name][7]], name
    # What the registry states without an endpoint is no custom model.  Beside a catalog
    # name the catalog's own entry is kept all the same, for the day the name is given an
    # endpoint; beside a name of the registry alone there is nothing to keep.
    assert after[stated][8:] == [[None, alone[stated][7]], None]
    assert after["claude-house-note"][8:] == [[None, None], None]
    for name in only_registered[:3]:
        assert after[name][8:] == [[name, None], None]
    # A profile of the catalog measured against its model as the catalog holds it is the
    # profile of the machine without a registry; the registry's own keeps its prices.
    for name in (profile, dear_profile):
        assert after[name][8:] == [[None, None], alone[name][7]], name
    assert after[both_profile][9] == after[both_profile][7]
    assert after[lone_profile][9] is None
