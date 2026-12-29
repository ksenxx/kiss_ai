# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The plain folders that have a domain memory.

A git repository's domain memory is named after the repository.  A folder
that is no repository gets one when ``/git_extract_knowledge`` indexes it:
the folder is then listed in ``$KISS_HOME/knowledge/folders.json``
(:func:`register_folder`), and a Sorcar run that works in a listed folder,
or below it, attaches the folder's memory (:func:`folder_memory_domains`).
"""

from __future__ import annotations

import json
from pathlib import Path

from kiss.core.config import kiss_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.utils import atomic_write_text


def registry_path() -> Path:
    """The file that lists the indexed plain folders: ``$KISS_HOME/knowledge/folders.json``."""
    return kiss_home() / "knowledge" / "folders.json"


def _names_memory(root: str, slug: object) -> bool:
    """Whether the registry entry ``root: slug`` names the memory of a folder: an
    absolute path below the root of the file system, and a name a domain memory can have."""
    from kiss.core.memoryfield.pages import is_valid_page_name
    from kiss.core.memoryfield.tools import GENERAL

    folder = Path(root)
    return (
        folder.is_absolute() and folder != folder.parent
        and isinstance(slug, str) and is_valid_page_name(slug) and slug != GENERAL
    )


def registered_folders() -> dict[str, str]:
    """Return the indexed plain folders as ``{root: memory name}`` (empty when none).

    An entry that names no memory of a folder is left out: a file written by hand
    can hold one, and a run that attached it would not start.
    """
    try:
        folders = json.loads(registry_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(folders, dict):
        return {}
    return {root: slug for root, slug in folders.items() if _names_memory(root, slug)}


def register_folder(root: Path, slug: str) -> None:
    """Record that the memory *slug* is the one of the plain folder *root*.

    One process at a time changes the registry, under a lock file beside it.

    Args:
        root: The folder, as an absolute path.
        slug: The name of its domain memory.
    """
    path = registry_path()
    with exclusive_file_lock(path.with_name(path.name + ".lock")):
        folders = registered_folders()
        if folders.get(str(root)) != slug:
            folders[str(root)] = slug
            atomic_write_text(path, json.dumps(folders, indent=2, sort_keys=True) + "\n")


def folder_memory_domains(work_dir: Path) -> dict[str, str]:
    """The domain memory a Sorcar run in *work_dir* attaches when it is in no git
    repository: the one of the nearest indexed folder that is *work_dir* or above it.

    Args:
        work_dir: The directory the run works in.

    Returns:
        ``{memory name: description}``, empty when no such folder was indexed.
    """
    folders = registered_folders()
    here = work_dir.resolve()
    for folder in (here, *here.parents):
        slug = folders.get(str(folder))
        if slug:
            return {slug: f"memory of the folder {folder}"}
    return {}
