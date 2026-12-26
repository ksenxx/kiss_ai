"""The retest takes no verdict on a row the updater's own model table holds otherwise.

A probe runs at the default effort and on the route of the catalog the process loaded at
import.  The catalog being updated is read later, so another updater may have replaced it in
between; a Responses flag verified at the loaded ``low`` was then published beside the
replaced row's ``high``, an effort nobody had asked the endpoint for.  A name the table
holds as an alias is probed as the model it stands for, which is no verdict either on a
model since listed under that name.  Review P187-15.
"""

from __future__ import annotations

import json
from pathlib import Path

from kiss.tests.core.models import openai_sse_harness as sse
from kiss.tests.scripts.test_update_models_responses_api import _answer_probe, _entry, _retest

# Runs after the runtime table is loaded and before ``main()`` reads the catalog.
_REPLACE_THE_CATALOG = (
    "import os, pathlib\n"
    "pathlib.Path(os.environ['KISS_MODEL_INFO_PATH']).write_text(os.environ['REPLACEMENT'])\n"
)


def test_the_retest_skips_a_row_replaced_since_the_model_table_was_loaded(tmp_path: Path) -> None:
    """Both models are loaded at ``low``; the catalog is then replaced with ``gpt-77`` at
    ``high``.  The endpoint answers at ``low`` only and leaves the ladder unverified, so the
    Responses probe asks for the loaded default.  ``gpt-78`` gets its flag; ``gpt-77`` is
    not probed and keeps its row."""
    target = tmp_path / "MODEL_INFO.json"
    loaded = {"gpt-77": _entry(thinking="low"), "gpt-78": _entry(thinking="low")}
    target.write_text(json.dumps(loaded))
    replaced = {**loaded, "gpt-77": _entry(thinking="high")}
    asked: list[str] = []

    def answer(request: sse.Request) -> sse.Reply:
        body = request.body
        asked.append(body["model"])
        effort = (body.get("reasoning") or {}).get("effort") or body.get("reasoning_effort")
        if effort not in (None, "low"):
            return sse.Reply(status=503, json_body={"error": {"message": "overloaded"}})
        return _answer_probe(request)

    done = _retest(target, answer, setup=_REPLACE_THE_CATALOG, REPLACEMENT=json.dumps(replaced))
    assert done.returncode == 0, done.stderr
    written = json.loads(target.read_text())
    assert written["gpt-77"] == replaced["gpt-77"]
    assert written["gpt-78"] == {**replaced["gpt-78"], "use_responses_api": True}
    assert set(asked) == {"gpt-78"}
    assert "gpt-77: loaded with other settings, stored capabilities kept" in done.stdout


def _answer_at_low_only(request: sse.Request) -> sse.Reply:
    """Answer a probe at the loaded ``low`` (or at no effort); the ladder stays unverified."""
    body = request.body
    effort = (body.get("reasoning") or {}).get("effort") or body.get("reasoning_effort")
    if effort not in (None, "low"):
        return sse.Reply(status=503, json_body={"error": {"message": "overloaded"}})
    return _answer_probe(request)


def test_the_retest_skips_a_model_listed_since_under_the_name_of_a_loaded_alias(
    tmp_path: Path,
) -> None:
    """``gpt-77-low`` is loaded as the alias of ``gpt-77``; the catalog is then replaced with
    one that lists a model of that very name.  Its probes would go out as ``gpt-77``, so it
    keeps its row (the flag verified for ``gpt-77`` used to be written into it)."""
    target = tmp_path / "MODEL_INFO.json"
    base = _entry(thinking="low")
    target.write_text(json.dumps({"gpt-77": base, "gpt-77-low": {**base, "alias_of": "gpt-77"}}))
    replaced = {"gpt-77": base, "gpt-77-low": base}

    done = _retest(
        target, _answer_at_low_only, setup=_REPLACE_THE_CATALOG, REPLACEMENT=json.dumps(replaced)
    )
    assert done.returncode == 0, done.stderr
    written = json.loads(target.read_text())
    assert written["gpt-77-low"] == base
    assert written["gpt-77"] == {**base, "use_responses_api": True}
    assert "gpt-77-low: loaded with other settings, stored capabilities kept" in done.stdout
