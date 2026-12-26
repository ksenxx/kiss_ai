# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The apps of the web app's Apps panel, one folder each, and the kit they share.

An app is a window that opens in a tab of the content pane when its
icon in the right sidebar's Apps panel is pressed: Explorer, Source
Control, Machines, Skills, Extensions, Plugins, Connectors, Schedule
and Spend.  Each folder holds the script that defines its app (its
icon, its colour, its tools and the markup of its window, given to
``window.KissApps.define`` of ``kit/appKit.js``); the Machines folder
holds the module that draws the machines' list as well.  The page's
``main.js`` fills the windows with the data of the chat's machine.

``apps.json`` names the files the page loads, in the order it loads
them: the kit first, then the apps in the order of their icons.  The
web server serves them by their bare names, like the files of
``kiss/webapp/media`` (:func:`media_folders`).
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

APPS_DIR = Path(__file__).resolve().parent


@functools.cache
def _manifest() -> dict[str, list[str]]:
    """Return ``apps.json``: the ``styles`` and ``scripts`` of the apps, by path here."""
    manifest: dict[str, list[str]] = json.loads((APPS_DIR / "apps.json").read_text())
    return manifest


def media_folders() -> list[Path]:
    """Return the folders the files of the apps are in, in the manifest's order.

    The web server serves each file by its bare name, so a name stands
    in one folder only.
    """
    paths = _manifest()["styles"] + _manifest()["scripts"]
    return list(dict.fromkeys(APPS_DIR / Path(path).parent for path in paths))


def media_names(kind: str) -> list[str]:
    """Return the bare names of the apps' files of one kind, in the order the page loads them.

    Args:
        kind: ``"styles"`` or ``"scripts"``.

    Returns:
        The file names, as the web server serves them under ``/media/``.
    """
    return [Path(path).name for path in _manifest()[kind]]
