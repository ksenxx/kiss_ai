# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end tests for the settings panel's Custom Models feature.

Covers the ``~/.kiss/MY_MODELS.json`` CRUD helpers in
``kiss.core.models.model_info`` and the daemon command handlers
(``getMyModels`` / ``saveMyModel`` / ``deleteMyModel``) in
``kiss.server.commands``, exercising the real file on disk: through a
real :class:`AgentServer`'s dispatcher, and through a real daemon with
two connected pages for which window each answer reaches.
"""

from __future__ import annotations

import json
import os
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import kiss.core.models.model_info as mi
from kiss.server.commands import _my_models_event
from kiss.server.server import AgentServer
from kiss.tests.conftest import is_root, posix_only
from kiss.tests.server.conftest import EntryGate
from kiss.tests.server.parallel_agent_harness import CapturePrinter
from kiss.tests.server.two_client_harness import TwoClientHarness


class _MyModelsFileCase(unittest.TestCase):
    """Base: redirect ``USER_MY_MODELS_PATH`` into a temp dir."""

    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self._orig_path = mi.USER_MY_MODELS_PATH
        mi.USER_MY_MODELS_PATH = Path(self._tmp.name) / "MY_MODELS.json"

    def tearDown(self) -> None:
        # A server's start-up thread reads the model registry, which seeds the file where
        # the path points: the folder goes once no such thread is left to write into it.
        for thread in threading.enumerate():
            if thread.name == "task-dependency-prewarm":
                thread.join(30)
        mi.USER_MY_MODELS_PATH = self._orig_path
        self._tmp.cleanup()

    def read_raw(self) -> dict[str, Any]:
        raw = json.loads(mi.USER_MY_MODELS_PATH.read_text(encoding="utf-8"))
        assert isinstance(raw, dict)
        return raw


class TestCustomModelCrud(_MyModelsFileCase):
    """save/list/delete_custom_model against the real file."""

    def test_add_lists_and_persists_all_fields(self) -> None:
        self.assertIsNone(
            mi.save_custom_model(
                " my-model ",
                endpoint="http://localhost:8080/v1",
                api_key="sk-1",
                headers="X-A: 1\nX-B: 2",
            )
        )
        rows = mi.list_custom_models()
        self.assertEqual(
            rows,
            [{
                "name": "my-model",
                "endpoint": "http://localhost:8080/v1",
                "api_key": "sk-1",
                "headers": "X-A: 1\nX-B: 2",
            }],
        )
        entry = self.read_raw()["my-model"]
        # The catalog loader requires these keys on every entry.
        self.assertEqual(entry["context_length"], 128000)
        self.assertEqual(entry["input_price_per_1M"], 0.0)
        self.assertEqual(entry["output_price_per_1M"], 0.0)

    def test_add_preserves_documentation_keys(self) -> None:
        mi.save_custom_model("m1", endpoint="http://x/v1")
        raw = self.read_raw()
        self.assertIn("_documentation", raw)
        self.assertIn("_example/my-org/my-custom-model", raw)
        self.assertEqual(mi.list_custom_models()[0]["name"], "m1")

    def test_rejects_empty_and_underscore_names(self) -> None:
        self.assertEqual(
            mi.save_custom_model("   "),
            "Custom model name must not be empty",
        )
        self.assertEqual(
            mi.save_custom_model("_hidden"),
            "Custom model name must not start with '_'",
        )
        self.assertEqual(mi.list_custom_models(), [])

    def test_update_merges_and_clears_empty_fields(self) -> None:
        mi.save_custom_model("m", endpoint="http://a/v1", api_key="k1")
        # A hand-written extra key must survive an endpoint edit.
        raw = self.read_raw()
        raw["m"]["thinking"] = "xhigh"
        raw["m"]["context_length"] = 42
        mi.USER_MY_MODELS_PATH.write_text(json.dumps(raw), encoding="utf-8")

        self.assertIsNone(
            mi.save_custom_model(
                "m", endpoint="http://b/v1", api_key="", original_name="m"
            )
        )
        entry = self.read_raw()["m"]
        self.assertEqual(entry["endpoint"], "http://b/v1")
        self.assertNotIn("api_key", entry)
        self.assertNotIn("headers", entry)
        self.assertEqual(entry["thinking"], "xhigh")
        self.assertEqual(entry["context_length"], 42)

    def test_rename_carries_entry_over_and_drops_old_key(self) -> None:
        mi.save_custom_model("old", endpoint="http://a/v1", api_key="k")
        mi.save_custom_model(
            "new", endpoint="http://a/v1", api_key="k", original_name="old"
        )
        raw = self.read_raw()
        self.assertNotIn("old", raw)
        self.assertEqual(raw["new"]["endpoint"], "http://a/v1")
        self.assertEqual(raw["new"]["api_key"], "k")

    def test_rename_from_missing_original_still_adds(self) -> None:
        self.assertIsNone(
            mi.save_custom_model(
                "n", endpoint="http://a/v1", original_name="ghost"
            )
        )
        self.assertEqual(mi.list_custom_models()[0]["name"], "n")

    def test_rename_onto_existing_name_is_refused(self) -> None:
        mi.save_custom_model("a", endpoint="http://a/v1")
        mi.save_custom_model("b", endpoint="http://b/v1", api_key="kb")
        # Renaming "a" onto the existing "b" would destroy two records
        # in one Save; it must be refused and the file left untouched.
        before = mi.USER_MY_MODELS_PATH.read_text(encoding="utf-8")
        error = mi.save_custom_model(
            "b", endpoint="http://c/v1", original_name="a"
        )
        self.assertEqual(error, "A custom model named 'b' already exists")
        self.assertEqual(
            mi.USER_MY_MODELS_PATH.read_text(encoding="utf-8"), before
        )

    def test_add_with_existing_name_is_refused(self) -> None:
        mi.save_custom_model("a", endpoint="http://a/v1")
        error = mi.save_custom_model("a", endpoint="http://b/v1")
        assert error is not None
        self.assertIn("already exists; use its Edit button", error)
        self.assertEqual(self.read_raw()["a"]["endpoint"], "http://a/v1")

    def test_underscore_original_name_is_refused(self) -> None:
        error = mi.save_custom_model(
            "x", endpoint="http://a/v1", original_name="_documentation"
        )
        self.assertEqual(
            error, "Original model name must not start with '_'"
        )

    def test_new_entry_shadowing_bundled_model_keeps_its_metadata(
        self,
    ) -> None:
        # Overriding a bundled catalog model must seed THAT model's
        # context/prices, not the generic 128K/$0 defaults, or the
        # override would silently break budget accounting.
        bundled_name = sorted(mi.MODEL_INFO)[0]
        info = mi.MODEL_INFO[bundled_name]
        self.assertIsNone(
            mi.save_custom_model(bundled_name, endpoint="http://a/v1")
        )
        entry = self.read_raw()[bundled_name]
        self.assertEqual(entry["context_length"], info.context_length)
        self.assertEqual(entry["input_price_per_1M"], info.input_price_per_1M)
        self.assertEqual(
            entry["output_price_per_1M"], info.output_price_per_1M
        )

    def test_new_entry_with_harbor_prefix_seeds_the_bundled_prices(self) -> None:
        # ``openai/gpt-6.1-sol`` is priced as ``gpt-6.1-sol`` everywhere
        # else (``_lookup_model_info`` strips the prefix); the seed must
        # agree, or the $0 entry shadows the real prices after a restart.
        bundled = mi._lookup_model_info("gpt-6.1-sol")
        assert bundled is not None
        self.assertIsNone(mi.save_custom_model("openai/gpt-6.1-sol", endpoint="http://a/v1"))
        entry = self.read_raw()["openai/gpt-6.1-sol"]
        self.assertEqual(entry["context_length"], bundled.context_length)
        self.assertEqual(entry["input_price_per_1M"], bundled.input_price_per_1M)
        self.assertEqual(entry["output_price_per_1M"], bundled.output_price_per_1M)
        self.assertGreater(entry["input_price_per_1M"], 0.0)

    def test_delete_refuses_reserved_keys(self) -> None:
        mi.list_custom_models()  # seed the file
        error = mi.delete_custom_model("_documentation")
        self.assertEqual(
            error, "Custom model name must not start with '_'"
        )
        self.assertIn("_documentation", self.read_raw())

    def test_custom_model_config_builds_from_entry(self) -> None:
        mi.save_custom_model(
            "m",
            endpoint="http://localhost:1/v1",
            api_key="sk",
            headers="X-A: 1\njunk-line\nX-B: 2",
        )
        self.assertEqual(
            mi.custom_model_config("m"),
            {
                "base_url": "http://localhost:1/v1",
                "api_key": "sk",
                "extra_headers": {"X-A": "1", "X-B": "2"},
            },
        )
        mi.save_custom_model("bare", endpoint="http://x/v1", original_name="")
        self.assertEqual(
            mi.custom_model_config("bare"), {"base_url": "http://x/v1"}
        )
        self.assertIsNone(mi.custom_model_config("ghost"))
        # An entry without an endpoint (a plain catalog override) has
        # no per-model transport config.
        mi.save_custom_model("no-endpoint")
        self.assertIsNone(mi.custom_model_config("no-endpoint"))

    def test_delete_removes_only_named_entry(self) -> None:
        mi.save_custom_model("m1", endpoint="http://a/v1")
        mi.save_custom_model("m2", endpoint="http://b/v1")
        mi.delete_custom_model("m1")
        self.assertEqual(
            [m["name"] for m in mi.list_custom_models()], ["m2"]
        )
        self.assertIn("_documentation", self.read_raw())

    def test_delete_missing_name_is_a_noop(self) -> None:
        mi.save_custom_model("m1", endpoint="http://a/v1")
        before = mi.USER_MY_MODELS_PATH.read_text(encoding="utf-8")
        mi.delete_custom_model("ghost")
        self.assertEqual(
            mi.USER_MY_MODELS_PATH.read_text(encoding="utf-8"), before
        )

    def test_list_tolerates_non_string_and_missing_fields(self) -> None:
        mi.USER_MY_MODELS_PATH.write_text(
            json.dumps({
                "weird": {
                    "context_length": 1,
                    "input_price_per_1M": 0,
                    "output_price_per_1M": 0,
                    "endpoint": 123,
                },
            }),
            encoding="utf-8",
        )
        self.assertEqual(
            mi.list_custom_models(),
            [{"name": "weird", "endpoint": "", "api_key": "", "headers": ""}],
        )

    def test_corrupt_file_refuses_writes_and_is_preserved(self) -> None:
        # A corrupt registry must never be "recovered" by clobbering:
        # whatever hand-edited models it still holds would be lost.
        mi.USER_MY_MODELS_PATH.parent.mkdir(parents=True, exist_ok=True)
        mi.USER_MY_MODELS_PATH.write_text("{not json", encoding="utf-8")
        self.assertEqual(mi.list_custom_models(), [])
        error = mi.save_custom_model("m", endpoint="http://a/v1")
        assert error is not None
        self.assertIn("unreadable", error)
        self.assertEqual(
            mi.USER_MY_MODELS_PATH.read_text(encoding="utf-8"), "{not json"
        )
        error = mi.delete_custom_model("m")
        assert error is not None
        self.assertIn("unreadable", error)

    @posix_only("symlinks need no privilege")
    def test_a_link_naming_no_file_refuses_writes_and_is_preserved(self) -> None:
        # An edit follows the registry's link only to a file (the one its
        # lock then guards); a link naming none is refused as it stands.
        mi.USER_MY_MODELS_PATH.symlink_to(Path(self._tmp.name) / "absent.json")
        error = mi.save_custom_model("m", endpoint="http://a/v1")
        assert error is not None
        self.assertIn("unreadable", error)
        self.assertTrue(mi.USER_MY_MODELS_PATH.is_symlink())
        self.assertEqual(
            sorted(os.listdir(self._tmp.name)), [".MY_MODELS.json.kiss.lock", "MY_MODELS.json"]
        )

    def test_non_object_json_reads_as_none(self) -> None:
        mi.USER_MY_MODELS_PATH.parent.mkdir(parents=True, exist_ok=True)
        mi.USER_MY_MODELS_PATH.write_text("[1, 2]", encoding="utf-8")
        self.assertIsNone(mi._read_my_models_file())


class TestMyModelsCommandHandlers(_MyModelsFileCase):
    """The daemon commands drive the file and broadcast myModelsData."""

    def setUp(self) -> None:
        super().setUp()
        self.printer = CapturePrinter()
        self.server = AgentServer(printer=self.printer)

    def send(self, cmd_type: str, cmd: dict[str, Any]) -> None:
        """Dispatch one *cmd_type* command; :meth:`last` then sees its events alone."""
        self.printer.clear()
        self.server._handle_command({"type": cmd_type, **cmd})

    def last(self, event_type: str) -> dict[str, Any] | None:
        """The last *event_type* event broadcast since the last :meth:`send`, if any."""
        events = self.printer.events_of_type(event_type)
        return events[-1] if events else None

    def test_get_my_models_is_conn_scoped(self) -> None:
        self.send("getMyModels", {"connId": "c1"})
        msg = self.last("myModelsData")
        assert msg is not None
        self.assertEqual(msg["connId"], "c1")
        self.assertEqual(msg["models"], [])

        self.send("getMyModels", {})
        msg = self.last("myModelsData")
        assert msg is not None
        self.assertNotIn("connId", msg)

    def test_save_my_model_writes_file_and_broadcasts_to_all(self) -> None:
        self.send("saveMyModel", {
            "name": "m1",
            "endpoint": "http://localhost:1/v1",
            "apiKey": "sk",
            "headers": "X: 1",
            "connId": "c1",
        })
        msg = self.last("myModelsData")
        assert msg is not None
        self.assertNotIn(
            "connId", msg,
            "mutations repaint every window, not only the sender",
        )
        self.assertEqual(
            msg["models"],
            [{
                "name": "m1",
                "endpoint": "http://localhost:1/v1",
                "api_key": "sk",
                "headers": "X: 1",
            }],
        )
        self.assertIn("m1", self.read_raw())

    def test_save_my_model_rename_via_original_name(self) -> None:
        self.send("saveMyModel", {"name": "m1", "endpoint": "http://a"})
        self.send("saveMyModel", {
            "name": "m2", "endpoint": "http://a", "originalName": "m1",
        })
        msg = self.last("myModelsData")
        assert msg is not None
        self.assertEqual([m["name"] for m in msg["models"]], ["m2"])

    def test_save_my_model_refuses_an_edit_begun_from_older_values(self) -> None:
        self.send("saveMyModel", {"name": "m", "endpoint": "http://a/0"})
        loaded = {"endpoint": "http://a/0", "apiKey": "", "headers": ""}
        # Two windows opened the row; the first saves a new endpoint.
        self.send("saveMyModel", {
            "name": "m", "endpoint": "http://a/1", "originalName": "m", "original": loaded,
        })
        self.assertIsNone(self.last("error"))
        # The second changes only the headers of its older copy.
        self.send("saveMyModel", {
            "name": "m", "endpoint": "http://a/0", "headers": "X: 1",
            "originalName": "m", "original": loaded, "generation": 3,
        })
        err = self.last("error")
        assert err is not None
        self.assertEqual(err["generation"], 3)
        self.assertIn("changed or removed elsewhere", err["text"])
        self.assertEqual(self.read_raw()["m"]["endpoint"], "http://a/1")
        self.assertNotIn("headers", self.read_raw()["m"])
        # Renamed or deleted since: the older copy does not bring it back.
        moved = {"endpoint": "http://a/1", "apiKey": "", "headers": ""}
        self.send("saveMyModel", {
            "name": "moved", "endpoint": "http://a/1", "originalName": "m", "original": moved,
        })
        stale = {
            "name": "m", "endpoint": "http://a/1", "headers": "X: 1",
            "originalName": "m", "original": moved,
        }
        for generation, models in ((4, ["moved"]), (5, [])):
            self.send("saveMyModel", {**stale, "generation": generation})
            err = self.last("error")
            assert err is not None
            self.assertEqual(err["generation"], generation)
            self.assertEqual([row["name"] for row in mi.list_custom_models()], models)
            mi.delete_custom_model("moved")
        # Windows line breaks of a hand-edited row read as the textarea's.
        mi.USER_MY_MODELS_PATH.write_text(
            json.dumps({"m": {"endpoint": "http://a/1", "headers": "X: 1\r\nY: 2"}}),
            encoding="utf-8",
        )
        self.send("saveMyModel", {
            "name": "m", "endpoint": "http://a/3", "headers": "X: 1\nY: 2", "originalName": "m",
            "original": {"endpoint": "http://a/1", "apiKey": "", "headers": "X: 1\nY: 2"},
        })
        self.assertIsNone(self.last("error"))
        self.assertEqual(self.read_raw()["m"]["endpoint"], "http://a/3")
        # A save without the values it began from (an older page) applies.
        self.send("saveMyModel", {
            "name": "m", "endpoint": "http://a/2", "originalName": "m",
        })
        self.assertEqual(self.read_raw()["m"]["endpoint"], "http://a/2")

    def test_save_my_model_bad_name_answers_error_to_sender(self) -> None:
        self.send("saveMyModel", {"name": "  ", "connId": "c9"})
        err = self.last("error")
        assert err is not None
        self.assertEqual(err["connId"], "c9")
        self.assertIn("must not be empty", err["text"])
        # Stamped with the command it answers: the page relays it to the
        # pending custom-model save alone.
        self.assertEqual(err["command"], "saveMyModel")
        self.assertIsNone(self.last("myModelsData"))

        # Unnumbered, the refusal names no save.
        self.assertNotIn("generation", err)

        # Without a connId the error still goes out (to all), echoing
        # the number the page stamped the save with: two saves may await
        # their answers, and the refusal is for this one.
        self.send("saveMyModel", {"name": "_x", "generation": 7})
        err = self.last("error")
        assert err is not None
        self.assertNotIn("connId", err)
        self.assertEqual(err["generation"], 7)

    def test_save_my_model_tolerates_non_string_fields(self) -> None:
        self.send("saveMyModel", {
            "name": "m1", "endpoint": 42, "apiKey": None, "headers": ["x"],
        })
        msg = self.last("myModelsData")
        assert msg is not None
        self.assertEqual(
            msg["models"],
            [{"name": "m1", "endpoint": "", "api_key": "", "headers": ""}],
        )

    def test_delete_my_model_removes_and_broadcasts(self) -> None:
        self.send("saveMyModel", {"name": "m1", "endpoint": "http://a"})
        self.send("deleteMyModel", {"name": "m1"})
        msg = self.last("myModelsData")
        assert msg is not None
        self.assertEqual(msg["models"], [])
        self.assertNotIn("m1", self.read_raw())

    def test_delete_my_model_non_string_name_still_broadcasts(self) -> None:
        self.send("saveMyModel", {"name": "m1", "endpoint": "http://a"})
        self.send("deleteMyModel", {"name": 42})
        msg = self.last("myModelsData")
        assert msg is not None
        self.assertEqual([m["name"] for m in msg["models"]], ["m1"])

    def test_delete_my_model_reserved_key_answers_error(self) -> None:
        mi.list_custom_models()  # seed the file
        self.send("deleteMyModel", {
            "name": "_documentation", "connId": "c2",
        })
        err = self.last("error")
        assert err is not None
        self.assertEqual(err["connId"], "c2")
        self.assertEqual(err["command"], "deleteMyModel")
        self.assertIn("_documentation", self.read_raw())

    @posix_only("chmod-based directory permission denial")
    def test_save_my_model_write_failure_answers_error(self) -> None:
        # A read-only registry directory makes the atomic write's temp
        # staging raise OSError; the handler must answer with an error
        # event instead of killing the connection's dispatch loop.
        if is_root():
            self.skipTest("root ignores directory permissions")
        mi.save_custom_model("m1", endpoint="http://a/v1")
        mi.USER_MY_MODELS_PATH.parent.chmod(0o555)
        try:
            self.send("saveMyModel", {
                "name": "m2", "endpoint": "http://b/v1", "connId": "c3",
            })
            err = self.last("error")
            assert err is not None
            self.assertIn("Could not write", err["text"])
            self.assertEqual(err["connId"], "c3")
            self.assertIsNone(self.last("myModelsData"))

            before = mi.USER_MY_MODELS_PATH.read_text(encoding="utf-8")
            self.send("deleteMyModel", {"name": "m1"})
            err = self.last("error")
            assert err is not None
            self.assertIn("Could not write", err["text"])
            self.assertEqual(err["command"], "deleteMyModel")
            self.assertIsNone(self.last("myModelsData"))
            self.assertEqual(mi.USER_MY_MODELS_PATH.read_text(encoding="utf-8"), before)
        finally:
            mi.USER_MY_MODELS_PATH.parent.chmod(0o755)

    def _last_list_after_racing(self, stale: dict[str, Any], doomed: str) -> list[str]:
        """The last list sent when *doomed* is deleted while *stale* holds an older list unsent."""
        self.printer.clear()
        gate = EntryGate(_my_models_event.__code__)
        parked = gate.start(self.server._handle_command, stale)
        newer = threading.Thread(
            target=self.server._handle_command,
            args=({"type": "deleteMyModel", "name": doomed},),
            daemon=True,
        )
        try:
            self.assertTrue(gate.reached.wait(30), "the stale publisher never read the list")
            threading.setprofile(None)  # only ``parked`` carries the gate
            newer.start()
            newer.join(0.5)  # over before the release only when nothing orders the two sends
        finally:
            threading.setprofile(None)
            gate.release.set()
            parked.join(30)
        newer.join(30)
        self.assertFalse(parked.is_alive() or newer.is_alive())
        msg = self.last("myModelsData")
        assert msg is not None
        return [m["name"] for m in msg["models"]]

    def test_an_older_list_is_never_sent_after_a_newer_one(self) -> None:
        """A model deleted while a save or a ``get`` holds an older list is not shown again."""
        save = {"type": "saveMyModel", "name": "m1"}
        self.assertEqual(self._last_list_after_racing(save, "m1"), [])
        self.send("saveMyModel", {"name": "m2"})
        get = {"type": "getMyModels", "connId": "c1"}
        self.assertEqual(self._last_list_after_racing(get, "m2"), [])
        self.assertEqual(mi.list_custom_models(), [])


class TestMyModelsWindowDelivery(TwoClientHarness):
    """Which connected page each custom-model answer reaches, over real connections."""

    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(setattr, mi, "USER_MY_MODELS_PATH", mi.USER_MY_MODELS_PATH)
        mi.USER_MY_MODELS_PATH = self.home.tmpdir / "MY_MODELS.json"
        self.a = self.open_client("a")
        self.b = self.open_client("b")

    def lists(self, client: Any) -> list[list[str]]:
        """The model names of every ``myModelsData`` *client* received, in order."""
        return [[m["name"] for m in e["models"]] for e in client.of_type("myModelsData")]

    def flush(self, client: Any) -> None:
        """Wait until *client*'s own ``getMyModels`` is answered.

        One connection's events arrive in order, so whatever an earlier
        command sent *client* has arrived by then.
        """
        count = len(self.lists(client))
        client.send({"type": "getMyModels"})
        self.wait_for(lambda: len(self.lists(client)) > count, what=f"{client.name}: getMyModels")

    def test_reads_and_refusals_reach_the_sender_and_saves_every_window(self) -> None:
        self.flush(self.a)
        self.flush(self.b)
        self.assertEqual((self.lists(self.a), self.lists(self.b)), ([[]], [[]]))

        self.a.send({"type": "saveMyModel", "name": "m1", "endpoint": "http://a/v1"})
        self.wait_for(
            lambda: ["m1"] in self.lists(self.a) and ["m1"] in self.lists(self.b),
            what="the saved list on both pages",
        )

        self.a.send({"type": "saveMyModel", "name": "_bad"})
        refusal = self.wait_event(self.a, "error", command="saveMyModel")
        self.assertIn("must not start with '_'", refusal["text"])
        self.flush(self.b)
        self.assertEqual(self.b.of_type("error", command="saveMyModel"), [])
        self.assertEqual(self.lists(self.b), [[], ["m1"], ["m1"]])


if __name__ == "__main__":
    unittest.main()
