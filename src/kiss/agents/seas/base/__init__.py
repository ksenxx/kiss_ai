# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The base class of every SEA (``base_sea.py``); not a command.

The one part of ``kiss.agents.seas`` that :mod:`kiss.agents.sorcar` may import.
"""

PROMPT_ONLY_GUEST_REASON = "a system prompt and settings; the work is done by the guarded tools"
"""Why a guest may run a SEA that only adds a prompt and settings (``write``, ``discover``)."""

ROUTER_GUEST_REASON = "a system prompt and a choice of models, which the daemon calls itself"
"""Why a guest may run a router SEA (``bestrouter``, ``ksrouter``).

Shared by the ``GUEST_SEAS`` of :mod:`kiss.agents.sorcar.sea_commands`
and of the private package's ``seas`` folder.
"""
