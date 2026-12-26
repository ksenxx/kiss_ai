# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Enforce the core-layer packaging invariant.

Core-only test (it scans nothing but ``src/kiss/core``) moved here from
the original root-level module; the sorcar-layer check lives in
``kiss.tests.agents.sorcar.test_layering_invariants`` and imports the
shared scanner helpers back from this module.

The invariant (user-specified) MUST always hold: code in
``src/kiss/core/`` MUST NOT depend on any code outside
``src/kiss/core/``.  "Depend on" means *any* import of a first-party
``kiss`` module — top-level, lazy (inside a function), or conditional —
so the scanner walks the full AST of every Python file in the layer and
resolves every ``import`` / ``from ... import`` statement (including
relative imports) to an absolute ``kiss.*`` module path.  Third-party
and standard-library imports are unconstrained.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import kiss

# Located via the installed ``kiss`` package rather than ``__file__`` so
# the paths stay correct no matter where this test module lives.
SRC_ROOT = Path(kiss.__file__).resolve().parents[1]
KISS_ROOT = SRC_ROOT / "kiss"


def _module_name_for(path: Path) -> str:
    """Return the absolute dotted module name for a source file.

    Args:
        path: Path to a ``.py`` file under ``src/``.

    Returns:
        Dotted module path, e.g. ``kiss.agents.sorcar.useful_tools``.
    """
    rel = path.relative_to(SRC_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_relative(module_name: str, is_package: bool, node: ast.ImportFrom) -> str:
    """Resolve a relative ``from ... import`` to an absolute module path.

    Args:
        module_name: Absolute dotted name of the importing module.
        is_package: Whether the importing module is a package
            ``__init__``.
        node: The ``ast.ImportFrom`` node (``node.level`` > 0).

    Returns:
        The absolute dotted module path being imported from.
    """
    parts = module_name.split(".")
    base = parts[: len(parts) - node.level + (1 if is_package else 0)]
    if node.module:
        base = [*base, *node.module.split(".")]
    return ".".join(base)


def _static_str(node: ast.expr) -> str | None:
    """Fold *node* into a string when it is statically knowable.

    Handles plain literals, implicit/explicit concatenation
    (``"kiss.agents." + "sorcar.useful_tools"``) and f-strings whose
    every part — including each ``{...}`` interpolation — is itself
    statically knowable.  Anything genuinely dynamic (a name, a call, a
    subscript) returns ``None``.

    Args:
        node: The expression to fold.

    Returns:
        The folded string, or ``None`` when *node* is not static.
    """
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _static_str(node.left)
        right = _static_str(node.right)
        return None if left is None or right is None else left + right
    if isinstance(node, ast.FormattedValue):
        # ``f"...{expr}..."`` — only foldable when the interpolation is
        # itself static and nothing reformats it.
        if node.conversion not in (-1, ord("s")) or node.format_spec is not None:
            return None
        return _static_str(node.value)
    if isinstance(node, ast.JoinedStr):
        parts = [_static_str(value) for value in node.values]
        return None if any(p is None for p in parts) else "".join(p or "" for p in parts)
    return None


def _importlib_bindings(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Return the names a file binds to ``importlib`` and to ``import_module``.

    Args:
        tree: The parsed file.

    Returns:
        ``(module_names, function_names)``: the names (aliases included)
        bound by ``import importlib [as x]``, by ``import importlib.util``
        (which binds ``importlib``, unlike ``import importlib.util as u``)
        and by ``from importlib import import_module [as y]``.
    """
    modules: set[str] = set()
    functions: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "importlib" or (not a.asname and a.name.startswith("importlib.")):
                    modules.add(a.asname or "importlib")
        elif isinstance(node, ast.ImportFrom) and node.module == "importlib" and not node.level:
            functions.update(a.asname or a.name for a in node.names if a.name == "import_module")
    return modules, functions


def _call_argument(node: ast.Call, position: int, keyword: str) -> ast.expr | None:
    """Return the argument of *node* at *position* or passed as *keyword*."""
    if len(node.args) > position:
        return node.args[position]
    return next((k.value for k in node.keywords if k.arg == keyword), None)


def _dynamic_import_target(
    node: ast.Call, bindings: tuple[set[str], set[str]], package: str,
) -> str | None:
    """Return the module path of a dynamic import call, if resolvable.

    Recognises ``__import__(...)`` and ``import_module(...)`` called
    through a name the file bound to ``importlib`` (``importlib.import_module``,
    ``il.import_module`` after ``import importlib as il``) or to the
    function itself (``from importlib import import_module as im``); a
    method of another object that happens to be called ``import_module``
    is not an import.  The module comes from the first positional
    argument or ``name=``, constant-folded by :func:`_static_str`, so
    concatenation and f-strings are caught.  A relative name
    (``".x"``) is resolved against the static ``package`` argument (or
    ``__package__``, the file's own package).  Genuinely dynamic
    arguments (a variable, a dict lookup) cannot be resolved statically;
    the runtime import tests cover those.

    Args:
        node: The ``ast.Call`` node to inspect.
        bindings: The file's :func:`_importlib_bindings`.
        package: The package the file's own module belongs to.

    Returns:
        The absolute module path, or ``None`` when the call is not a
        recognised dynamic import with a statically knowable argument.
    """
    modules, functions = bindings
    func = node.func
    if isinstance(func, ast.Name) and func.id == "__import__":
        argument = _call_argument(node, 0, "name")
        return None if argument is None else _static_str(argument)
    is_import_module = (isinstance(func, ast.Name) and func.id in functions) or (
        isinstance(func, ast.Attribute)
        and func.attr == "import_module"
        and isinstance(func.value, ast.Name)
        and func.value.id in modules
    )
    if not is_import_module:
        return None
    argument = _call_argument(node, 0, "name")
    name = None if argument is None else _static_str(argument)
    if name is None or not name.startswith("."):
        return name
    package_node = _call_argument(node, 1, "package")
    if isinstance(package_node, ast.Name) and package_node.id == "__package__":
        anchor: str | None = package
    else:
        anchor = None if package_node is None else _static_str(package_node)
    return None if not anchor else importlib.util.resolve_name(name, anchor)


def _kiss_imports(path: Path) -> list[tuple[int, str]]:
    """Collect every first-party ``kiss.*`` import in a file.

    Args:
        path: Path to the ``.py`` file to scan.

    Returns:
        List of ``(lineno, absolute_module_path)`` for every imported
        ``kiss`` module (lazy, top-level, and literal dynamic imports
        via ``importlib.import_module`` / ``__import__`` alike).
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    module_name = _module_name_for(path)
    is_package = path.name == "__init__.py"
    package = module_name if is_package else module_name.rpartition(".")[0]
    bindings = _importlib_bindings(tree)
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "kiss" or alias.name.startswith("kiss."):
                    found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                target = _resolve_relative(module_name, is_package, node)
            else:
                target = node.module or ""
            if target == "kiss" or target.startswith("kiss."):
                found.append((node.lineno, target))
        elif isinstance(node, ast.Call):
            dyn = _dynamic_import_target(node, bindings, package)
            if dyn is not None and (dyn == "kiss" or dyn.startswith("kiss.")):
                found.append((node.lineno, dyn))
    return found


def _violations(layer_dir: Path, allowed_prefixes: tuple[str, ...]) -> list[str]:
    """Return human-readable layering violations for a directory.

    Args:
        layer_dir: Directory whose ``.py`` files are scanned.
        allowed_prefixes: Dotted module prefixes that files in the
            layer may import (any other ``kiss.*`` import is a
            violation).

    Returns:
        List of ``"file:line imports module"`` violation strings.
    """
    bad: list[str] = []
    for path in sorted(layer_dir.rglob("*.py")):
        for lineno, target in _kiss_imports(path):
            ok = any(
                target == prefix or target.startswith(prefix + ".")
                for prefix in allowed_prefixes
            )
            if not ok:
                rel = path.relative_to(SRC_ROOT.parent)
                bad.append(f"{rel}:{lineno} imports {target}")
    return bad


def test_the_scanner_sees_dynamic_imports_through_importlib_bindings_only() -> None:
    """Each call is resolved through the names its file binds to ``importlib``."""
    cases = {
        "import importlib\nimportlib.import_module('kiss.agents')": "kiss.agents",
        "import importlib.util\nimportlib.import_module('kiss.agents')": "kiss.agents",
        "import importlib.util as u\nu.import_module('kiss.agents')": None,
        "import importlib as il\nil.import_module('..agents', 'kiss.core')": "kiss.agents",
        "from importlib import import_module as fetch\nfetch('kiss.agents.sorcar')": (
            "kiss.agents.sorcar"
        ),
        "import importlib\nother.import_module('kiss.agents')": None,
    }
    for source, expected in cases.items():
        tree = ast.parse(source)
        call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call))
        found = _dynamic_import_target(call, _importlib_bindings(tree), "kiss.core")
        assert found == expected, source


def test_core_depends_only_on_core() -> None:
    """``kiss.core`` code must not import any ``kiss`` module outside core.

    Note ``import kiss`` (the bare package) is also forbidden: it
    executes ``kiss/__init__.py``, which lives outside ``kiss/core``.
    """
    violations = _violations(KISS_ROOT / "core", ("kiss.core",))
    assert not violations, (
        "kiss.core must not depend on code outside src/kiss/core/:\n"
        + "\n".join(violations)
    )
