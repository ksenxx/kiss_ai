# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: the default step budget of the sorcar agents is 10000.

When a caller does not pass ``max_steps``, the auto-continuing
:class:`RelentlessAgent` / :class:`SorcarAgent` family must allow 10000
steps per session, and the per-step usage banner handed to the model must
advertise that same number.  The agents are the real ones, run against
the local model server; the banner is read from the requests they sent
it.  The plain :class:`KISSAgent` half of this contract lives in
``kiss.tests.core.test_default_max_steps``.
"""

from __future__ import annotations

import json
import tempfile
import unittest

from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve, tool_call_body
from kiss.tests.core.test_default_max_steps import DEFAULT_MAX_STEPS, ping

_BANNER = f"Steps: 1/{DEFAULT_MAX_STEPS}"


class TestDefaultMaxSteps(unittest.TestCase):
    """The resolved default of ``max_steps`` is 10000 for the sorcar agents."""

    def test_relentless_agent_default_and_banner(self) -> None:
        """``RelentlessAgent`` defaults to 10000 and tells the model so."""
        script = [tool_call_body("ping", {}, prompt_tokens=500), finish_body("<p>done</p>")]
        with serve(script) as (url, requests), tempfile.TemporaryDirectory() as work_dir:
            agent = RelentlessAgent("DefaultStepsRelentless")
            agent.run(
                model_name=MODEL,
                prompt_template="Call ping, then finish.",
                tools=[ping],
                work_dir=work_dir,
                model_config={"base_url": url, "api_key": "sk-test"},
                verbose=False,
            )
        self.assertEqual(agent.max_steps, DEFAULT_MAX_STEPS)
        # The banner of step 1 comes with ping's result, in the second request.
        self.assertNotIn(_BANNER, json.dumps(requests[0]))
        self.assertIn(_BANNER, json.dumps(requests[1]))

    def test_sorcar_agent_default(self) -> None:
        """``SorcarAgent`` inherits the 10000-step default."""
        with serve([finish_body("<p>done</p>")]) as (url, _requests), \
                tempfile.TemporaryDirectory() as work_dir:
            agent = SorcarAgent("DefaultStepsSorcar")
            agent.run(
                model_name=MODEL,
                prompt_template="Call finish immediately.",
                work_dir=work_dir,
                model_config={"base_url": url, "api_key": "sk-test"},
                web_tools=False,
                verbose=False,
            )
        self.assertEqual(agent.max_steps, DEFAULT_MAX_STEPS)
