# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The private features of an installation: the package ``singularity``.

A checkout may hold a folder ``singularity`` next to ``src``.  It is the
Python package of the features a release leaves out (``scripts/exclude.json``):
several users on one machine, the chat between them, and more.  The
released code runs without it, for one user, and reaches it in two ways
only, both of this module:

* :func:`module` loads one of its modules, or answers ``None`` where the
  installation has none, for code that asks "is the feature there?";
* :func:`takes_over` is put on a function whose body is right for a
  machine of one user: where the private module is installed, its function
  of the same name answers the calls instead.

A machine of one user has no guest (:mod:`kiss.core.user_context`), and
a body written for it answers as for the owner.  Where the private
module is missing, such a body is therefore never run in a guest
context: the call raises :class:`kiss.core.guest.Refused`.  What is
left of an installation that lost a private module refuses a guest; it
does not take the guest for the owner.

No released file imports ``singularity`` with an ``import`` statement: it
would fail in a release, at run time and in the type check.  The package
is taken from this checkout, whatever ``sys.path`` holds, and is left out
of a process started with ``KISS_SINGULARITY=0``, which then runs as a
release does.
"""

from __future__ import annotations

import functools
import importlib
import importlib.util
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

PACKAGE = "singularity"
"""The name of the private package."""

ROOT = Path(__file__).resolve().parents[3] / PACKAGE
"""Where the private package is, when this installation has it: next to ``src``."""


def _init_file() -> Path | None:
    """Return the file that makes :data:`ROOT` a package, or None where there is none.

    A checkout has the source; a copy made by ``install.sh`` has the
    bytecode alone, as it has of the library.
    """
    for name in ("__init__.py", "__init__.pyc"):
        if (ROOT / name).is_file():
            return ROOT / name
    return None


@functools.cache
def installed() -> bool:
    """Report whether this process has the private package, making it importable on the way.

    The package is registered under its name from :data:`ROOT`, so that
    ``import singularity`` finds this checkout's copy in every module
    loaded afterwards.

    Returns:
        False in a release, and in a process started with ``KISS_SINGULARITY=0``.
    """
    init = None if os.environ.get("KISS_SINGULARITY") == "0" else _init_file()
    if init is None:
        return False
    if PACKAGE not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            PACKAGE, init, submodule_search_locations=[str(ROOT)],
        )
        assert spec is not None and spec.loader is not None
        package = importlib.util.module_from_spec(spec)
        sys.modules[PACKAGE] = package
        spec.loader.exec_module(package)
    return True


@functools.cache
def module(name: str) -> Any:
    """Return module *name* of the private package, or None when it is not installed.

    Only the absence of the module itself, or of a package it is in,
    reads as "not installed".  A module that is there and cannot import
    something it needs raises, as an ``import`` statement would.

    Args:
        name: The dotted name of the module inside the package, e.g.
            ``"multiuser.users"``.

    Returns:
        The module, or None in an installation without it.
    """
    if not installed():
        return None
    full = f"{PACKAGE}.{name}"
    try:
        return importlib.import_module(full)
    except ModuleNotFoundError as error:
        if error.name and (full == error.name or full.startswith(error.name + ".")):
            return None
        raise


def takes_over[**P, R](name: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Have the private module *name* answer the calls of a function where it is installed.

    The decorated function keeps its body for a machine of one user.
    Each call looks the private module up (:func:`module`): where it is
    installed, its function of the same name is called with the same
    arguments and its result returned.  Where it is not, the body
    answers, but never a guest: a call made in a guest context
    (:func:`kiss.core.user_context.current`) raises
    :class:`kiss.core.guest.Refused`, which the released code handles
    as any refusal of a guest.  The body is the owner's answer, and the
    module that knows what a guest may do is the one that is missing.

    Args:
        name: The dotted name of the private module, as for :func:`module`.

    Returns:
        The decorator.
    """

    def decorate(public: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(public)
        def call(*args: P.args, **kwargs: P.kwargs) -> R:
            private = module(name)
            if private is None:
                # Here only: this module imports nothing of the library when
                # it is loaded (an installed copy is asked through it for its
                # private package), and guest imports this module.
                from kiss.core import user_context

                if user_context.current() is not None:
                    from kiss.core import guest

                    raise guest.Refused(
                        f"This installation is missing {PACKAGE}.{name}: "
                        "without it nothing is done for a guest."
                    )
                return public(*args, **kwargs)
            answer: R = getattr(private, public.__name__)(*args, **kwargs)
            return answer

        return call

    return decorate


def main() -> int:
    """Run a private module as a program: ``python -m kiss.core.singularity <module> [arguments]``.

    A private module is not on ``sys.path``, so ``python -m
    singularity.<module>`` finds it only from the checkout's folder.
    This command finds it from anywhere, and the module then sees its
    own arguments in ``sys.argv``.

    Returns:
        2 after an error message when no module is named or this
        installation does not have it; otherwise what the module's
        ``main()`` returns (0 for None).
    """
    from kiss.core import singularity

    program = singularity.module(sys.argv[1]) if len(sys.argv) > 1 else None
    if program is None:
        print(
            "usage: python -m kiss.core.singularity <module> [arguments]\n"
            "<module> is a module of the private package of this installation, "
            "which a release does not have.",
            file=sys.stderr,
        )
        return 2
    del sys.argv[0]
    return int(program.main() or 0)


if __name__ == "__main__":
    sys.exit(main())
