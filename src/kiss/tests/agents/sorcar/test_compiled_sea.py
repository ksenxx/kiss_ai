"""Run real bytecode-only and native SEAs through discovery, dispatch and the launcher."""

from __future__ import annotations

import importlib
import importlib.machinery
import json
import os
import py_compile
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any

import pytest

import kiss
from kiss.agents.sorcar import sea_commands as seas
from kiss.agents.sorcar.agent_dispatch import resolve_agent
from kiss.agents.sorcar.daemon_client import resolve_sea_path
from kiss.agents.sorcar.headless import resolve_sea
from kiss.agents.sorcar.sea_apply import apply_sea
from kiss.agents.sorcar.sea_files import installed_sea
from kiss.agents.sorcar.sea_lint import lint_all
from kiss.agents.sorcar.sea_settings import (
    SeaError,
    declares_channel,
    declares_hidden,
    write_declarations,
)
from kiss.agents.sorcar.task_metadata import sea_name_of_agent
from kiss.tests.agents.sorcar.conftest import isolated_sea_registry
from kiss.tests.conftest import posix_only

_AGENT = '''\
from pathlib import Path
from kiss.agents.seas.base.base_sea import BaseSea

Path(__file__).with_suffix('.ran').touch()

class Agent(BaseSea):
    def description(self):
        return 'A compiled agent'

    def settings(self, settings):
        return {'use_memory': False}

    def prompt(self, task):
        return 'compiled: ' + task

    def register_as_model(self):
        return True
'''


def _bytecode(source: Path, code: str, *, cached: bool = False) -> Path:
    """Compile a SEA with the running interpreter and remove the original source."""
    source.write_text(code, encoding="utf-8")
    target = None if cached else str(source.with_suffix(".pyc"))
    result = py_compile.compile(str(source), cfile=target, doraise=True)
    assert result is not None
    source.unlink()
    return Path(result)


def test_bytecode_command_and_explicit_path(tmp_path: Path) -> None:
    """Discovery runs no code, prefers source, and ignores orphaned interpreter caches."""
    folder = tmp_path / "byteagent"
    folder.mkdir()
    source = folder / "byteagent_sea.py"
    cached = _bytecode(source, _AGENT, cached=True)
    with isolated_sea_registry():
        seas.seas_md_path().write_text(str(tmp_path), encoding="utf-8")
        assert "byteagent" not in seas.refresh_registry()
        assert resolve_agent(str(cached), "") == (str(cached), "byteagent")
        assert seas.load_sea(cached).description() == "A compiled agent"
        binary = _bytecode(source, _AGENT)
        source.write_text(_AGENT.replace("compiled:", "source:"), encoding="utf-8")
        assert seas.get_command("byteagent") == source
        assert not source.with_suffix(".ran").exists()
        assert seas.base_prompt([seas.load_sea(binary)], "explicit") == "compiled: explicit"
        assert seas.base_prompt([seas.load_sea(source)], "first") == "source: first"
        source.unlink()
        source.with_suffix(".ran").unlink()
        assert "byteagent" in seas.refresh_registry()
        assert not binary.with_suffix(".ran").exists()
        assert seas.slash_command_task("/byteagent work") == ("work", binary)
        assert resolve_agent(binary.name, str(folder)) == (str(binary), "byteagent")
        # A path saved while the source was installed finds the bytecode.
        assert resolve_sea_path(str(source)) == str(binary)
        assert resolve_sea("byteagent") == binary
        assert seas.model_sea("byteagent") == binary
        assert "A compiled agent" in (seas.help_text_if_command("/byteagent help") or "")
        cmd: dict[str, object] = {"seaPath": resolve_sea_path(str(binary)), "prompt": "work"}
        apply_sea(cmd)
        assert cmd["prompt"] == "compiled: work" and cmd["useMemory"] is False
        before = binary.read_bytes()
        assert lint_all([folder], fix=True) == []
        assert binary.read_bytes() == before


def test_bytecode_base_reload_and_rollback(tmp_path: Path) -> None:
    """A relative compiled base reloads, and bad bytecode never replaces its last good module."""
    folder = tmp_path / "bytechild"
    folder.mkdir()
    source = folder / "parent.py"
    parent = _bytecode(source, _AGENT)
    child = _bytecode(folder / "bytechild_sea.py", '''\
from pathlib import Path
from kiss.agents.sorcar.sea_commands import sea_class

Parent = sea_class("parent.pyc", Path(__file__).parent)
class Child(Parent):
    def prompt(self, task):
        return task + '!'
''')
    with isolated_sea_registry():
        seas.seas_md_path().write_text(str(tmp_path), encoding="utf-8")
        assert seas.get_command("bytechild") == child
        assert seas.model_seas("bytechild") == {"bytechild": child}
    first = seas.load_sea(child)
    assert seas.base_prompt([first], "one") == "compiled: one!"
    name = type(first).__bases__[0].__module__
    previous = sys.modules[name]
    parent.write_bytes(b"not bytecode")
    with pytest.raises(SeaError, match="bad magic number"):
        seas.load_sea(parent)
    assert sys.modules[name] is previous
    _bytecode(source, _AGENT.replace("compiled:", "replaced:"))
    assert seas.base_prompt([seas.load_sea(child)], "two") == "replaced: two!"
    _bytecode(source, _AGENT + "\nclass Another(BaseSea): pass\n")
    with pytest.raises(SeaError, match="exactly one subclass"):
        seas.load_sea(parent)


_HIDDEN = _AGENT.replace(
    "{'use_memory': False}",
    "{'hidden': True, 'timeout': 5, 'model': b'raw', 'max_budget': 1e999}",
)

_CHANNEL = '''\
from pathlib import Path
from kiss.agents.seas.base.base_sea import ChannelSea

Path(__file__).with_suffix('.ran').touch()

class Channel(ChannelSea):
    def description(self):
        return 'A compiled channel'
'''

_CHILD = '''\
from kiss.agents.sorcar.sea_commands import sea_class

class Child(sea_class("picked")):
    pass
'''


def _listing(scripts: dict[str, Path]) -> dict[str, list[str]]:
    """Return which of *scripts*, by name, the registry lists, the model picker offers, and
    which declare themselves hidden or a channel."""
    return {
        "commands": [name for name in seas.refresh_registry() if name in scripts],
        "models": sorted(name for name in scripts if seas.model_sea(name)),
        "hidden": sorted(name for name, script in scripts.items() if declares_hidden(script)),
        "channels": sorted(name for name, script in scripts.items() if declares_channel(script)),
    }


def test_bytecode_declares_what_its_source_declared(tmp_path: Path) -> None:
    """Bytecode installed with its declarations is hidden, a channel and a model as its source."""
    sources = {"hid": _HIDDEN, "chan": _CHANNEL, "picked": _AGENT, "kid": _CHILD}
    scripts = {name: tmp_path / name / f"{name}_sea.py" for name in sources}
    for name, script in scripts.items():
        script.parent.mkdir()
        script.write_text(sources[name], encoding="utf-8")
    absent = tmp_path / "absent_sea.py"
    assert installed_sea(absent) == absent
    with pytest.raises(SeaError, match="cannot be read"):
        write_declarations(absent)
    assert list(tmp_path.glob("absent*")) == []
    with isolated_sea_registry():
        seas.seas_md_path().write_text(str(tmp_path), encoding="utf-8")
        from_source = _listing(scripts)
        assert from_source == {
            "commands": ["chan", "kid", "picked"], "models": ["kid", "picked"],
            "hidden": ["hid"], "channels": ["chan"],
        }
        # What an installer does: the declarations, the bytecode, and then no source.
        sidecars = {name: write_declarations(str(script)) for name, script in scripts.items()}
        assert sidecars["hid"] == scripts["hid"].with_name("hid_sea.declarations.json")
        assert json.loads(sidecars["hid"].read_text(encoding="utf-8")) == {
            # JSON has no bytes and no infinity: ``model`` and ``max_budget`` are left out.
            "bases": ["BaseSea"], "literals": {"hidden": True, "timeout": 5},
            "mentions_register_as_model": True,
        }
        assert write_declarations(scripts["chan"]) == sidecars["chan"]
        declared = sidecars["chan"].read_text(encoding="utf-8")
        binaries = {name: _bytecode(script, sources[name]) for name, script in scripts.items()}
        assert installed_sea(scripts["hid"]) == binaries["hid"]
        assert seas.sea_script_in(tmp_path / "hid") == binaries["hid"]
        assert _listing(binaries) == from_source
        # Neither the hidden script nor the channel, which declares no model, has run.
        assert list(tmp_path.glob("*/*.ran")) == [binaries["picked"].with_suffix(".ran")]
        # A native build beside declarations declares nothing: only bytecode reads them.
        native = tmp_path / ("hid_sea" + importlib.machinery.EXTENSION_SUFFIXES[0])
        shutil.copyfile(sidecars["hid"], native.with_name(sidecars["hid"].name))
        native.write_text(_HIDDEN, encoding="utf-8")
        assert not declares_hidden(native)
        # The declarations are read once per revision of the bytecode.
        for sidecar in sidecars.values():
            sidecar.unlink()
        assert _listing(binaries) == from_source
        # New bytecode without declarations declares nothing, and the picker has to run it.
        binaries = {name: _bytecode(script, sources[name]) for name, script in scripts.items()}
        assert _listing(binaries) == {
            "commands": ["chan", "hid", "kid", "picked"], "models": ["hid", "kid", "picked"],
            "hidden": [], "channels": [],
        }
        assert binaries["chan"].with_suffix(".ran").is_file()
        # A file of another shape is no declaration; one that arrives later is read.
        shape = json.loads(declared)
        for broken in (
            "", "[" * 100_000, "[]", json.dumps(shape | {"bases": "ChannelSea"}),
            json.dumps(shape | {"bases": [1]}), json.dumps(shape | {"literals": []}),
            json.dumps(shape | {"mentions_register_as_model": "no"}),
        ):
            sidecars["chan"].write_text(broken, encoding="utf-8")
            assert not declares_channel(binaries["chan"]), broken[:80]
        sidecars["chan"].write_text(declared, encoding="utf-8")
        assert declares_channel(binaries["chan"])


def test_invalid_extension_does_not_run_as_source(tmp_path: Path) -> None:
    """An incompatible tag or non-library fails without treating its bytes as a script."""
    suffix = importlib.machinery.EXTENSION_SUFFIXES[-1]
    for name in ("broken", "wrong.cpython-000-unknown"):
        path = tmp_path / (name + suffix)
        path.write_text(_AGENT, encoding="utf-8")
        error = "failed to import" if name == "broken" else "not an existing"
        with pytest.raises(SeaError, match=error):
            seas.load_sea(path)
        assert not path.with_suffix(".ran").exists()


# A real extension: both the SEA class and its prompt are defined in C. Like Cython,
# the class records the build-time module name, not a loader-generated prefix, and
# a library creates one module: loading it again returns the module imported first.
# SINGLE builds the single-phase variant, whose module keeps its dotted m_name.
_NATIVE = """\
#include <Python.h>
static PyObject *prompt(PyObject *self, PyObject *task) {
    return PyUnicode_FromFormat("native: %U", task);
}
static PyMethodDef methods[] = {{"prompt", prompt, METH_O, NULL}, {NULL}};
static PyType_Slot slots[] = {{Py_tp_methods, methods}, {0}};
static PyType_Spec agent = {
    "dist.nativeagent_sea.Agent", 0, 0, Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, slots
};
static int init(PyObject *module) {
    if (PyObject_HasAttrString(module, "Agent")) return 0;
    PyObject *base_module = PyImport_ImportModule("kiss.agents.seas.base.base_sea");
    if (!base_module) return -1;
    PyObject *base = PyObject_GetAttrString(base_module, "BaseSea");
    Py_DECREF(base_module);
    if (!base) return -1;
    PyObject *cls = PyType_FromModuleAndSpec(module, &agent, base);
    Py_DECREF(base);
    if (!cls) return -1;
    return PyModule_Add(module, "Agent", cls);
}
#ifdef SINGLE
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "dist.nativeagent_sea", NULL, -1};
PyMODINIT_FUNC PyInit_nativeagent_sea(void) {
    PyObject *m = PyModule_Create(&module);
    if (m && init(m) < 0) Py_CLEAR(m);
    return m;
}
#else
static PyObject *created;
static PyObject *create(PyObject *spec, PyModuleDef *def) {
    if (!created) {
        PyObject *name = PyObject_GetAttrString(spec, "name");
        if (!name) return NULL;
        created = PyModule_NewObject(name);
        Py_DECREF(name);
        if (!created) return NULL;
    }
    return Py_NewRef(created);
}
static PyModuleDef_Slot module_slots[] = {{Py_mod_create, create}, {Py_mod_exec, init}, {0}};
static PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "nativeagent_sea", NULL, 0, NULL, module_slots
};
PyMODINIT_FUNC PyInit_nativeagent_sea(void) { return PyModuleDef_Init(&module); }
#endif
"""


@posix_only("Build a CPython extension with the interpreter's POSIX compiler driver")
def test_native_command_and_replacement(tmp_path: Path) -> None:
    """An ABI-tagged extension runs by path and name without the tag leaking into history."""
    compiler = shlex.split(sysconfig.get_config_var("LDSHARED") or "cc -shared")
    include = Path(sysconfig.get_path("include"))
    if not shutil.which(compiler[0]) or not (include / "Python.h").is_file():
        pytest.skip("building a native SEA requires the Python headers and a C compiler")
    folder = tmp_path / "nativeagent"
    folder.mkdir()
    binary = folder / ("nativeagent_sea" + importlib.machinery.EXTENSION_SUFFIXES[0])
    # A library path must not select Python's source loader through a symlink.
    script = tmp_path / "source.py"
    script.write_text(_AGENT, encoding="utf-8")
    binary.symlink_to(script)
    with pytest.raises(SeaError, match="not a Python extension"):
        seas.load_sea(binary)
    assert not script.with_suffix(".ran").exists()
    binary.unlink()
    single = tmp_path / "single" / binary.name
    single.parent.mkdir()
    for target, flags in ((binary, []), (single, ["-DSINGLE"])):
        subprocess.run(
            [*compiler, *flags, "-fPIC", "-I", str(include), "-x", "c", "-", "-o", str(target)],
            input=_NATIVE, text=True, check=True,
        )
    with isolated_sea_registry():
        seas.seas_md_path().write_text(str(tmp_path), encoding="utf-8")
        assert seas.get_command("nativeagent") == binary
        assert resolve_agent(binary.name, str(folder)) == (str(binary), "nativeagent")
        assert sea_name_of_agent("nativeagent") == "nativeagent_sea"
        assert sea_name_of_agent(binary.name) == "nativeagent_sea"
        first = seas.load_sea(binary)
        second = seas.load_sea(binary)
        assert first is not second and type(first) is type(second)
        assert seas.sea_name([first]) == "nativeagent" and first.path == binary
        assert seas.evaluate_sea([second], "work").prompt == "native: work"
        # A model-picker refresh must not try to execute the native base as source.
        child = tmp_path / "nativechild"
        child.mkdir()
        picker = _bytecode(child / "nativechild_sea.py", '''\
from kiss.agents.sorcar.sea_commands import sea_class

class Child(sea_class("nativeagent")):
    def register_as_model(self):
        return True
''')
        seas.refresh_registry()
        assert seas.model_seas("nativechild") == {"nativechild": picker}
        assert seas.base_prompt([first, seas.load_sea(picker)], "work") == "native: work"
        # A second installation shares its build name, not its class or methods.
        copy = shutil.copyfile(binary, tmp_path / binary.name)
        # Imported normally first, the library's module keeps its own name and class.
        imported = tmp_path / "site" / "dist" / binary.name
        imported.parent.mkdir(parents=True)
        shutil.copyfile(binary, imported)
        sys.path.insert(0, str(imported.parent.parent))
        try:
            ordinary = importlib.import_module("dist.nativeagent_sea")
            other = seas.load_sea(copy)
            again = seas.load_sea(imported)
            assert type(again) is ordinary.Agent and type(seas.load_sea(imported)) is ordinary.Agent
            assert ordinary.__name__ == ordinary.Agent.__module__ == "dist.nativeagent_sea"
            spec = importlib.reload(ordinary).__spec__
            assert spec is not None and spec.name == "dist.nativeagent_sea"
            assert seas.base_prompt([first, other], "work") == "native: native: work"
            assert seas.base_prompt([again, other], "work") == "native: native: work"
            assert seas.base_prompt([seas.load_sea(single)], "work") == "native: work"
            for sea in (first, other, again, seas.load_sea(single)):
                assert sys.modules[type(sea).__module__].__file__ == str(sea.path)
        finally:
            sys.path.remove(str(imported.parent.parent))
            sys.modules.pop("dist.nativeagent_sea", None)
            sys.modules.pop("dist", None)
        # Replace, never truncate, a file mapped by the operating system.
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"different binary")
        replacement.replace(binary)
        with pytest.raises(SeaError, match="restart"):
            seas.load_sea(binary)


# What the installer runs before it deletes the sources, and what an installation lists.
_DECLARE = (
    "import sys; from kiss.agents.sorcar.sea_settings import write_declarations; "
    "[write_declarations(source) for source in sys.argv[1:]]"
)

_INSTALLED = '''\
import json
import sys
from pathlib import Path

import kiss

package = Path(kiss.__file__).resolve().parent
assert str(package) == sys.argv[1], package

from kiss.agents.seas.revise_and_review_paper import revise_and_review_paper_sea as revise
from kiss.agents.sorcar import agent_dispatch, cron_agent, eta_observations, sea_commands
from kiss.agents.sorcar.sea_settings import declares_hidden
from kiss.server.commands import sea_commands_event

folders = [
    folder for bundled in (sea_commands._seas_dir(), sea_commands._third_party_dir())
    for folder in sorted(bundled.iterdir())
]
print(json.dumps({
    "menu": sea_commands_event(sea_commands.list_commands())["commands"],
    "registry": {
        name: script.relative_to(package).with_suffix("").as_posix()
        for name, script in sea_commands.registered_entries()
    },
    "hidden": [
        folder.name for folder in folders if declares_hidden(sea_commands.sea_script_in(folder))
    ],
    "models": sorted(sea_commands.model_seas()),
    "channels": agent_dispatch.available_channels(),
    "constants": {
        "PROMPT_SEA_PATH": str(cron_agent.PROMPT_SEA_PATH),
        "PREDICTOR_SCRIPT": str(eta_observations.PREDICTOR_SCRIPT),
        "WRITE_PAPER_SEA": revise.WRITE_PAPER_SEA,
        "REVIEW_PAPER_SEA": revise.REVIEW_PAPER_SEA,
    },
}))
'''


def _python(program: str, arguments: list[str], package: Path, scratch: Path) -> str:
    """Run *program* in a new interpreter that imports ``kiss`` from *package*, started in the
    empty folder *scratch* with an empty KISS home and no private features; return its output."""
    home = scratch / "home"
    home.mkdir(parents=True)
    env = os.environ | {
        "PYTHONPATH": str(package.parent), "KISS_HOME": str(home), "KISS_SINGULARITY": "0",
    }
    done = subprocess.run(
        [sys.executable, "-c", program, *arguments],
        cwd=scratch, env=env, capture_output=True, text=True, timeout=300,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_library_installed_as_bytecode_lists_what_its_source_lists(tmp_path: Path) -> None:
    """The package with every source but ``_version.py`` replaced by bytecode, as the installer
    leaves it, has the commands, hidden SEAs, models, channels and SEA files of its source."""
    source = Path(kiss.__file__).resolve().parent
    package = tmp_path.resolve() / "installed" / "src" / "kiss"
    shutil.copytree(
        source, package, ignore=shutil.ignore_patterns("tests", "node_modules", "__pycache__")
    )
    scripts = [*sorted(package.rglob("*_sea.py")), package / "agents" / "sorcar" / "cron_agent.py"]
    _python(_DECLARE, [str(script) for script in scripts], package, tmp_path / "declare")
    subprocess.run(
        [sys.executable, "-m", "compileall", "-q", "-f", "-b",
         "--invalidation-mode", "unchecked-hash", str(package)],
        check=True,
    )
    version = package / "core" / "_version.py"
    for script in list(package.rglob("*.py")):
        if script != version:
            script.unlink()
    for cache in list(package.rglob("__pycache__")):
        shutil.rmtree(cache)
    assert list(package.rglob("*.py")) == [version]
    views: dict[Path, dict[str, Any]] = {
        root: json.loads(_python(_INSTALLED, [str(root)], root, tmp_path / name).splitlines()[-1])
        for name, root in (("compiled", package), ("source", source))
    }
    installed, original = views[package], views[source]
    for part in ("menu", "registry", "hidden", "models", "channels"):
        assert installed[part] == original[part] and original[part], part
    assert sorted(installed["registry"]) == sorted(installed["menu"])
    assert not set(installed["hidden"]) & set(installed["menu"])
    for root, suffix in ((package, ".pyc"), (source, ".py")):
        files = {name: Path(file) for name, file in views[root]["constants"].items()}
        assert all(file.is_file() and file.suffix == suffix for file in files.values()), files
        assert {name: file.relative_to(root).with_suffix("") for name, file in files.items()} == {
            "PROMPT_SEA_PATH": Path("agents/sorcar/cron_prompt_sea"),
            "PREDICTOR_SCRIPT": Path("agents/seas/eta/eta_sea"),
            "WRITE_PAPER_SEA": Path("agents/seas/write_paper/write_paper_sea"),
            "REVIEW_PAPER_SEA": Path("agents/seas/review_paper/review_paper_sea"),
        }
