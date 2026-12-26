"""File names shared by SEA discovery, the client and the in-process loader."""

from __future__ import annotations

import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

# Never shadow an editable SEA with a build left next to it. Among native
# builds use the interpreter's preference (specific ABI before generic).
SEA_SUFFIXES = (".py", *EXTENSION_SUFFIXES, ".pyc")


def is_sea_path(spec: str) -> bool:
    """Distinguish a SEA path, including a bare filename, from a registered name."""
    return spec.endswith(SEA_SUFFIXES) or "/" in spec or "\\" in spec


def extension_name(path: Path) -> str:
    """Return the native Python module's name, or an empty string for other files.

    Match the entire suffix: a build tagged for another interpreter also
    ends in ``.so`` but must not be loaded as an untagged extension.
    """
    name, dot, tag = path.name.partition(".")
    return name if dot + tag in EXTENSION_SUFFIXES else ""


def is_sea_filename(path: Path) -> bool:
    """Return whether *path* names a supported Python module, without touching the file."""
    return path.suffix in (".py", ".pyc") or bool(extension_name(path))


def sea_stem(path: Path) -> str:
    """Return the same SEA stem for source, explicit bytecode and native builds."""
    if path.suffix == ".pyc":
        return path.stem.partition(f".{sys.implementation.cache_tag}")[0]
    return extension_name(path) or path.stem


def installed_sea(source: Path) -> Path:
    """Return the file the SEA with the Python source path *source* is installed as.

    An installation may hold a SEA as its source, as a native build or
    as bytecode alone (``foo_sea.pyc`` beside where ``foo_sea.py``
    was).  Code that names a SEA by its source path asks here for the
    file that is there.  A stale ``__pycache__`` entry is never one.

    Args:
        source: The path the SEA's source has, or would have:
            ``.../foo_sea.py``.

    Returns:
        Of *source*, a native build and the ``.pyc`` of the same stem
        (the order of :data:`SEA_SUFFIXES`), the first that is a file;
        *source* itself when none is, so that a missing SEA is reported
        under the name it was asked for.
    """
    for suffix in SEA_SUFFIXES:
        candidate = source.with_name(source.stem + suffix)
        if candidate.is_file():
            return candidate
    return source
