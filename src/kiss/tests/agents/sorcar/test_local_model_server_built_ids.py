# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A Responses call item built without an id carries a real id of its own.

Some responders send a script's bodies as they were built, without the
renumbering of ``serve``: their clients read the id the builder gave.
"""

from __future__ import annotations

import json
import re
import urllib.request

from kiss.tests.agents.sorcar.local_model_server import (
    responses_body,
    responses_call_item,
    serve,
)


def test_an_omitted_call_id_is_unique_as_built_and_no_spelling_is_taken_for_one() -> None:
    """Two items built without an id differ; ``serve`` renumbers them and nothing a script names."""
    first, second = responses_call_item("a", {}), responses_call_item("a", {})
    built = [first["call_id"], second["call_id"]]
    assert len(set(built)) == 2 and all(re.fullmatch(r"call_\w+", name) for name in built)
    # The marker the builder used to leave in place of an id is an id like any other,
    # and so is a name that starts with a built id.
    named = ["<generated>", built[0] + "_caller"]
    script = [responses_body(
        [first, second, *(responses_call_item("a", {}, name) for name in named)]
    )]
    with serve(script) as (url, _):
        request = urllib.request.Request(
            url + "/responses", b"{}", {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=30) as reply:
            output = json.loads(reply.read())["output"]
    assert [item["call_id"] for item in output] == ["call_1", "call_1_2", *named]
