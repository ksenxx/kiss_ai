# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a model pick is its tab's alone; the default model is a setting of ``config.json``.

``_cmd_select_model`` sets the picking tab's model and counts and dates
the pick for the picker's lists.  It changes no default and writes
nothing to ``config.json``.  The daemon's default model is the Settings
sheet's ``default_model`` (a ``saveConfig`` stores it when the daemon
offers the model; ``""`` clears it, and the model picked last under the
releases that stored one stands in): what a new chat starts on and what
the ``models`` reply names as ``selected``.

Real daemon over its local WSS endpoint and real client connections.
"""

from __future__ import annotations

import functools
import json
import sqlite3
import sys
import unittest
from contextlib import closing
from typing import Any

from kiss.agents.sorcar import persistence
from kiss.core import user_config
from kiss.core.models.model_info import get_default_model
from kiss.tests.conftest import is_root
from kiss.tests.server.two_client_harness import Client, TwoClientHarness

FIRST = "gpt-5.5"
SECOND = "gpt-4o-mini"
THIRD = "claude-opus-4-1"

_needs_unreadable_file = unittest.skipIf(
    sys.platform == "win32" or is_root(),
    "needs POSIX permission bits that deny the owner (not root, not Windows)",
)


class ModelPickPersistTest(TwoClientHarness):
    """A pick stays in its tab; new chats start on the default model of the settings."""

    def _pages(self) -> list[Client]:
        """The ready pages a, b and c."""
        pages = [self.open_client(name) for name in ("a", "b", "c")]
        for page in pages:
            page.ready()
            self.wait_event(page, "models")
        return pages

    def _picked(self, page: Client, model: str, uses: int) -> bool:
        """Whether *model* is the model of *page*'s tab and was picked *uses* times."""
        agent_server = self.server._agent_server
        return (
            agent_server.tab_registry.picks(page.tab_id)[1] == model
            and persistence._load_model_usage().get(model, (0, 0))[0] == uses
        )

    def _pick(self, page: Client, model: str, uses: int = 1) -> None:
        """Pick *model* in *page*'s tab and wait until it is its *uses*-th pick.

        The tab is opened first, as the page does: a pick is kept with its tab.
        """
        page.send({"type": "openTab", "tabId": page.tab_id})
        page.send({"type": "selectModel", "tabId": page.tab_id, "model": model})
        self.wait_for(functools.partial(self._picked, page, model, uses), what=f"{model} picked")

    def _new_chat_model(self, page: Client) -> str:
        """The model a new chat of *page* starts on."""
        shown = len(page.of_type("showWelcome", tabId=page.tab_id))
        page.send({"type": "newChat", "tabId": page.tab_id})
        self.wait_for(
            lambda: len(page.of_type("showWelcome", tabId=page.tab_id)) > shown,
            what="the new chat's welcome",
        )
        return str(page.of_type("showWelcome", tabId=page.tab_id)[-1].get("model"))

    def _models(self, page: Client, generation: int) -> dict[str, Any]:
        """The ``models`` reply the picker of *page* is sent now."""
        page.send({"type": "getModels", "generation": generation})
        return self.wait_event(page, "models", generation=generation)

    def _listed(self, page: Client, generation: int) -> dict[str, dict[str, Any]]:
        """The models the picker of *page* is sent now, by name."""
        return {model["name"]: model for model in self._models(page, generation)["models"]}

    def _save(self, page: Client, generation: int, **config: Any) -> dict[str, Any]:
        """Save *config* from the Settings sheet of *page*; return the ``models`` reply."""
        page.send({"type": "saveConfig", "config": config, "generation": generation})
        return self.wait_event(page, "models", generation=generation)

    def test_the_picker_is_told_how_often_and_when_each_model_was_picked(self) -> None:
        """Each pick is counted and dated in the list the picker is sent.

        The picker shows the three models picked last first and then
        the others ever picked by how often, so the list carries both.
        """
        a = self.open_client("a")
        a.ready()
        self.wait_event(a, "models")
        before = self._listed(a, 1)
        if len(before) < 3:
            self.skipTest("the daemon lists models only with a provider credential")
        # The list's last three: models, not the routers that head it.
        first, second, third = list(before)[-3:]
        self.assertEqual([before[model]["last"] for model in (first, second, third)], [0, 0, 0])
        for model, uses in ((first, 1), (second, 1), (first, 2)):
            self._pick(a, model, uses)
        listed = self._listed(a, 2)
        self.assertEqual([listed[model]["uses"] for model in (first, second, third)], [2, 1, 0])
        self.assertGreater(listed[first]["last"], listed[second]["last"])
        self.assertGreater(listed[second]["last"], 0)
        self.assertEqual(listed[third]["last"], 0)

    def test_the_custom_endpoints_model_is_counted_like_any_other(self) -> None:
        """The model of the configured custom endpoint carries its picks too.

        Its row was built with ``uses: 0`` and never given its count:
        however often it was picked, the picker never showed it under
        "Frequently Used".
        """
        a = self.open_client("a")
        a.ready()
        self.wait_event(a, "models")
        self._save(a, 1, custom_endpoint="https://router.example.test/v1")
        for uses in (1, 2):
            self._pick(a, "custom/v1", uses)
        row = self._listed(a, 2)["custom/v1"]
        self.assertEqual(row["uses"], 2)
        self.assertGreater(row["last"], 0)

    def test_a_pick_is_its_tabs_alone_and_changes_no_default(self) -> None:
        """A and B pick: each tab runs on its own pick, and nothing else moves.

        A pick used to become the daemon's default and to be written to
        ``config.json`` as ``last_model``: every new chat, on every
        page, started on the model picked last anywhere.
        """
        agent_server = self.server._agent_server
        a, b, c = self._pages()
        default = self._models(c, 1)["selected"]
        self.assertEqual(agent_server._default_model, default)
        stored = user_config.CONFIG_PATH.read_bytes()
        self._pick(a, FIRST)
        self._pick(b, SECOND)
        # C picked nothing: its tab runs on the default.
        self.assertEqual(
            [agent_server._tab_model(page.tab_id) for page in (a, b, c)], [FIRST, SECOND, default],
        )
        # The default did not move: the daemon's, the one the picker is
        # told, the one a new chat starts on; and config.json is as it was.
        self.assertEqual(agent_server._default_model, default)
        self.assertEqual(self._models(c, 2)["selected"], default)
        self.assertEqual(self._new_chat_model(c), default)
        self.assertEqual(user_config.CONFIG_PATH.read_bytes(), stored)
        self.assertNotIn(b"model", stored)
        # A new chat in a tab that picked has no pick: it runs on the default.
        self.assertEqual(self._new_chat_model(a), default)
        self.assertEqual(agent_server.tab_registry.picks(a.tab_id), ("", ""))
        self.assertEqual(agent_server._tab_model(b.tab_id), SECOND)

    def test_the_default_model_is_the_one_the_settings_sheet_saved(self) -> None:
        """``saveConfig`` with ``default_model`` sets the default; ``""`` clears it.

        The ``models`` reply a save sends names the new default as
        ``selected``, every new chat starts on it, and a tab's own pick
        stays.  Cleared, the model picked last under the releases that
        stored one (``last_model``) stands in, then the catalog's.
        """
        agent_server = self.server._agent_server
        a, b, _ = self._pages()
        listed = self._listed(a, 1)
        if len(listed) < 3:
            self.skipTest("the daemon lists models only with a provider credential")
        usual, legacy, catalog = list(listed)[-3], list(listed)[-2], agent_server._default_model
        self._pick(b, FIRST)
        self.assertEqual(self._save(a, 2, default_model=usual)["selected"], usual)
        self.assertEqual(json.loads(user_config.CONFIG_PATH.read_text())["default_model"], usual)
        self.assertEqual(agent_server._default_model, usual)
        self.assertEqual(self._new_chat_model(a), usual)
        self.assertEqual(agent_server._tab_model(b.tab_id), FIRST)
        # Another page learns the default with its next list.
        self.assertEqual(self._models(b, 3)["selected"], usual)
        # A SEA the picker lists is a default as well, and a command that is no
        # model is not: the save asks the SEA of that name alone.
        self.assertEqual(self._save(a, 6, default_model="bestrouter")["selected"], "bestrouter")
        self.assertEqual(self._save(a, 7, default_model="sh")["selected"], "bestrouter")
        stored = json.loads(user_config.CONFIG_PATH.read_text())["default_model"]
        self.assertEqual(stored, "bestrouter")
        # Cleared: the model the releases before stored as picked last, when there is one.
        user_config.save_config({"last_model": legacy})
        self.assertEqual(self._save(a, 4, default_model="")["selected"], legacy)
        self.assertEqual(self._new_chat_model(a), legacy)
        user_config.save_config({"last_model": ""})
        self.assertEqual(self._models(a, 5)["selected"], catalog)
        self.assertEqual(self._new_chat_model(a), catalog)

    def test_a_default_model_the_daemon_does_not_offer_is_not_stored(self) -> None:
        """A ``saveConfig`` naming a model the picker does not list keeps the default as it is.

        Any string was stored, and every new chat then started on a
        model no task can run on.  The name is refused to its sender (a
        ``notice``, as a refused folder is) and the other fields of the
        save are stored all the same.
        """
        agent_server = self.server._agent_server
        a, b, _ = self._pages()
        # A model the daemon offers whatever credentials the environment has.
        self._save(a, 1, custom_endpoint="https://router.example.test/v1")
        self.assertEqual(self._save(a, 2, default_model="custom/v1")["selected"], "custom/v1")
        for page in (a, b):
            page.events.clear()
        reply = self._save(a, 3, default_model="offered-by-no-daemon", max_budget=7)
        self.assertEqual(reply["selected"], "custom/v1")
        self.wait_event(a, "configData")
        # The refusal comes after the model list, whose default it names.
        self.wait_event(a, "notice")
        (notice,) = a.of_type("notice")
        self.assertIn('"offered-by-no-daemon"', notice["text"])
        self.assertIn("custom/v1", notice["text"])
        stored = json.loads(user_config.CONFIG_PATH.read_text())
        self.assertEqual((stored["default_model"], stored["max_budget"]), ("custom/v1", 7))
        self.assertEqual(agent_server._default_model, "custom/v1")
        self.assertEqual(self._new_chat_model(a), "custom/v1")
        # The other page heard of no refusal (its list is its answer to what was sent before).
        self._models(b, 4)
        self.assertEqual(b.of_type("notice"), [])

    def test_a_pick_whose_usage_insert_fails_is_still_the_tabs_model(self) -> None:
        """The usage counter cannot be written; the tab runs on the pick all the same.

        The ``model_usage`` table is replaced by a view behind the
        daemon's back (a dropped table would be created again by the
        next connection), so the real insert raises
        ``sqlite3.OperationalError``, which is logged: the pick is not
        lost and its sender gets no error.
        """
        agent_server = self.server._agent_server
        a = self.open_client("a")
        a.ready()
        self.wait_event(a, "models")
        self._pick(a, FIRST)
        with closing(sqlite3.connect(persistence._DB_PATH)) as db, db:
            db.execute("DROP TABLE model_usage")
            db.execute(
                "CREATE VIEW model_usage AS "
                "SELECT '' AS model, 0 AS count, 0 AS is_last, 0 AS last_used WHERE 0"
            )
        with self.assertLogs("kiss.server.commands", level="WARNING") as logs:
            a.send({"type": "selectModel", "tabId": a.tab_id, "model": SECOND})
            self.wait_for(
                lambda: agent_server.tab_registry.picks(a.tab_id)[1] == SECOND and logs.output,
                what="the second pick",
            )
        self.assertIn("Could not count the pick", logs.output[0])
        self.assertEqual(a.of_type("error"), [])

    @_needs_unreadable_file
    def test_an_unreadable_config_costs_neither_a_pick_nor_the_default(self) -> None:
        """``config.json`` is unreadable: a pick still lands, new chats keep the default.

        A pick writes no file, so it has nothing to report.  The
        default model is re-read for every new chat and every list: a
        file that cannot be read is not taken for one that names no
        model, which would put new chats on the catalog's model until
        the file reads again.  A default the daemon offers only with
        the file (the model of the endpoint the settings name) does
        give way to the catalog's for as long.
        """
        agent_server = self.server._agent_server
        a, _, c = self._pages()
        listed = self._listed(a, 1)
        if len(listed) < 3:
            self.skipTest("the daemon lists models only with a provider credential")
        usual = list(listed)[-3]
        self.assertNotEqual(usual, agent_server._default_model)
        self._save(a, 2, default_model=usual)
        user_config.CONFIG_PATH.chmod(0)
        try:
            self._pick(a, FIRST)
            self.assertEqual(self._new_chat_model(c), usual)
            self.assertEqual(self._models(c, 3)["selected"], usual)
            self.assertEqual(a.of_type("error") + c.of_type("error"), [])
        finally:
            # Readable again before the daemon stops (it may read or write it).
            user_config.CONFIG_PATH.chmod(0o600)
        self.assertEqual(self._new_chat_model(c), usual)
        self._save(a, 4, custom_endpoint="https://router.example.test/v1")
        self.assertEqual(self._save(a, 5, default_model="custom/v1")["selected"], "custom/v1")
        user_config.CONFIG_PATH.chmod(0)
        try:
            self.assertEqual(self._new_chat_model(c), get_default_model())
        finally:
            user_config.CONFIG_PATH.chmod(0o600)
        self.assertEqual(self._new_chat_model(c), "custom/v1")
