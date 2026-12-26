# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Test support: put a server into an MCP config file, as an edit by hand does.

The product writes one MCP config file, the user's, and never replaces
a server that is configured
(:func:`kiss.agents.sorcar.mcp_servers.add_mcp_server`).  A test that
needs a server in a project's file, or another server under a name the
file already has, writes the JSON itself, with :func:`seed_mcp_server`.
"""

from __future__ import annotations

import json
from pathlib import Path

from kiss.agents.sorcar.mcp_servers import (
    MCPServerConfig,
    project_mcp_config_path,
    user_mcp_config_path,
)


def seed_mcp_server(cfg: MCPServerConfig, scope: str, work_dir: str) -> Path:
    """Write *cfg* into the user's or the project's MCP config file.

    The file's other servers stay; a server of *cfg*'s name is replaced.

    Args:
        cfg: The server to configure.
        scope: ``"user"`` (``$KISS_HOME/mcp.json``) or ``"project"``
            (``<work_dir>/.kiss/mcp.json``).
        work_dir: The project directory (used for the project's file).

    Returns:
        The config file written.
    """
    path = user_mcp_config_path() if scope == "user" else project_mcp_config_path(work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    raw.setdefault("mcpServers", {})[cfg.name] = cfg.to_json()
    path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    return path
