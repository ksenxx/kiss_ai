# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Read the same round plans from model replies and their stored events.

An explicit ``-1`` (unknown) replaces a previous plan; no declaration
(``None``) leaves it alone.
"""

from __future__ import annotations

import re


def _count(value: object) -> int | None:
    """Parse a whole number from a reply or a stringified tool argument."""
    try:
        return max(-1, int(str(value)))
    except ValueError:
        return None


def declared_rounds(text: str) -> int | None:
    """Read a complete plan prefix, not a quote or a number still streaming in."""
    match = re.match(r"Rounds left: (-1|[0-9]+)\.(?:\s|$)", text.lstrip())
    return _count(match[1]) if match else None


def tool_rounds(name: str, args: dict[str, object]) -> int | None:
    """Read a summary's count or the plan in a tool-only reply's description."""
    if name == "summary":
        return _count(args.get("rounds_left"))
    return declared_rounds(str(args.get("description") or ""))
