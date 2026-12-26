# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Product branding: the one place the product name and identity live.

Every user-visible name ("KISS Sorcar", the "KISS:" command prefix, the
agent's identity sentence in ``SYSTEM.md``) comes from
``src/kiss/webapp/media/brand.json``.  The file sits in the webapp's
``media/`` directory because both consumers reach it there: this Python
package and the ``chat.html`` template kiss-web serves.  A custom
distribution re-brands the product by replacing that file (and the icon
files next to it) instead of editing source code: it drops its copies
into the git-ignored ``.brand/`` directory at the checkout root and
``install.sh`` copies them over the installed media (see "Brand
overlay" there), so the checked-in files always carry the stock brand.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from kiss.core._version import __version__

_MEDIA_DIR = Path(__file__).resolve().parents[1] / "webapp" / "media"
BRAND_FILE = _MEDIA_DIR / "brand.json"

DEFAULT_BRAND: dict[str, str] = {
    "product_name": "KISS Sorcar",
    "short_name": "Sorcar",
    "tagline": "When simplicity becomes your superpower",
    # The whole brand-specific part of the prompt's identity line: who the
    # agent is and where its code and website live.  A white-label brand
    # replaces the sentence wholesale, so none of the stock URLs leak into
    # its prompt.
    "identity": (
        "You are KISS Sorcar, an AI Assistant and a general-purpose multi-model, "
        "multi-modal, multi-agent AI Agent Framework researched and developed by "
        "Koushik Sen (ksen@berkeley.edu). Repo: https://github.com/ksenxx/kiss_ai. "
        "Website: https://kisssorcar.github.io/."
    ),
    # Name of the per-user state directory under $HOME (config.json,
    # history.db, memories, ...).  ``KISS_HOME`` in the environment
    # overrides it; see ``kiss.core.config.kiss_home``.  A white-label
    # brand sets its own name so it never shares state with a stock
    # install.  Must be a single path component (no separator, not ``.``
    # or ``..``); anything else falls back to ``.kiss``.
    "home_dir": ".kiss",
}

_PLACEHOLDER_RE = re.compile(
    r"\{\{(PRODUCT_NAME|SHORT_NAME|TAGLINE|IDENTITY|HOME_DIR|CHROME_EXTENSION_DIR|VERSION)\}\}"
)


def _is_dir_name(value: str) -> bool:
    """Return True when *value* is a usable single path component."""
    return value not in (".", "..") and "/" not in value and "\\" not in value


def load_brand(path: Path = BRAND_FILE) -> dict[str, str]:
    """Return the brand strings from *path*, falling back to the defaults.

    Missing or malformed files and missing keys fall back key-by-key to
    :data:`DEFAULT_BRAND`, so a partial ``brand.json`` (only a new
    ``product_name``) is enough to re-brand the product.  Non-string
    values are ignored the same way, as is a ``home_dir`` that is not a
    plain directory name.
    """
    brand = dict(DEFAULT_BRAND)
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return brand
    if isinstance(loaded, dict):
        for key in DEFAULT_BRAND:
            value = loaded.get(key)
            if isinstance(value, str) and value:
                brand[key] = value
    if not _is_dir_name(brand["home_dir"]):
        brand["home_dir"] = DEFAULT_BRAND["home_dir"]
    return brand


BRAND = load_brand()
PRODUCT_NAME = BRAND["product_name"]
HOME_DIR = BRAND["home_dir"]
"""Name of the state directory under ``$HOME`` (``~/.kiss`` for stock KISS)."""


def chrome_extension_dir_name(home_dir: str) -> str:
    """Return the name of the Chrome extension's folder in the user's home directory.

    The user picks that folder in Chrome's "Load unpacked" dialog, which
    shows no hidden folder, so the name is the state directory's without
    its leading dots, followed by ``_chrome_extension``:
    ``kiss_chrome_extension`` for ``.kiss``, ``s10s_chrome_extension``
    for ``.s10s``.  Two brands never share a folder: each daemon
    publishes its own bridge in its own.

    Args:
        home_dir: The state directory's name (a brand's ``home_dir``, or
            the last component of ``$KISS_HOME``).

    Returns:
        The folder's name.
    """
    return f"{home_dir.lstrip('.')}_chrome_extension"


def render_brand(text: str, brand: dict[str, str] = BRAND) -> str:
    """Fill the brand placeholders in *text*.

    Recognised tokens: ``{{PRODUCT_NAME}}``, ``{{SHORT_NAME}}``,
    ``{{TAGLINE}}``, ``{{IDENTITY}}``, ``{{HOME_DIR}}`` (the state
    directory name, so ``~/{{HOME_DIR}}/history.db`` names the brand's
    own file), ``{{CHROME_EXTENSION_DIR}}`` (the name
    :func:`chrome_extension_dir_name` gives the brand's ``home_dir``, so
    ``~/{{CHROME_EXTENSION_DIR}}`` names the folder the Chrome extension
    is installed into) and ``{{VERSION}}`` (the package version from
    ``kiss.core._version``, the same for every brand).  Used on the
    prompt files (``SYSTEM.md``, ``SYSTEM_LITE.md``) whose identity
    sentence is brand-specific.  Unknown ``{{...}}`` tokens are left
    untouched so other templating in the same file is unaffected.
    """
    values = {**brand, "version": __version__}
    if "home_dir" in brand:  # a caller's partial brand fills only the tokens it holds
        values["chrome_extension_dir"] = chrome_extension_dir_name(brand["home_dir"])
    return _PLACEHOLDER_RE.sub(lambda m: values[m.group(1).lower()], text)
