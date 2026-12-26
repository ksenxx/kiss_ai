# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests pinning the prompt/tool contract fixes in core (no mocks).

Covers:
- The summarizer prompt in relentless_agent instructs a ``finish(...)``
  call that the summarizer's actually-registered finish tool accepts
  (the summarizer registers ``SummarizerFinish.finish(result: str)``,
  which returns the structured continuation result).
- ``relentless_agent`` reuses the canonical ``kiss.core.utils.finish``
  (whose ``parse_result_yaml`` contract is pinned in
  ``kiss.tests.core.test_findings_wave_core``).
"""

import inspect
import re
import subprocess
import sys
import unittest

from kiss.agents.sorcar.relentless_agent import SUMMARIZER_PROMPT, SummarizerFinish
from kiss.agents.sorcar.relentless_agent import finish as relentless_finish
from kiss.core.utils import finish as utils_finish
from kiss.tests.conftest import source_pinned_env


class SummarizerFinishContract(unittest.TestCase):
    """The summarizer's real request/response path is in ``test_summarizer_prompt_leak``."""

    def test_prompt_instructs_kwargs_accepted_by_registered_finish(self) -> None:
        """The finish(...) kwargs named in SUMMARIZER_PROMPT bind to the real tool."""
        matches = re.findall(r"finish\(\s*(\w+)\s*=", SUMMARIZER_PROMPT)
        self.assertTrue(
            matches, "SUMMARIZER_PROMPT must instruct a keyword finish(...) call"
        )
        sig = inspect.signature(SummarizerFinish.finish)
        for kwarg in matches:
            sig.bind(**{kwarg: "detailed summary of work done so far"})

    def test_old_success_summary_call_does_not_bind(self) -> None:
        """The pre-fix prompt call finish(success=..., summary=...) is invalid."""
        sig = inspect.signature(SummarizerFinish.finish)
        with self.assertRaises(TypeError):
            sig.bind(success=True, summary="detailed summary")


class UtilsFinishContract(unittest.TestCase):
    def test_relentless_reuses_canonical_finish(self) -> None:
        """Core exposes one finish implementation, not two drifting copies."""
        self.assertIs(relentless_finish, utils_finish)


class FreshImportContract(unittest.TestCase):
    def test_relentless_agent_imports_in_fresh_interpreter(self) -> None:
        """Direct core import must not cycle through sorcar.__init__."""
        completed = subprocess.run(
            [sys.executable, "-c", "import kiss.agents.sorcar.relentless_agent"],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
            env=source_pinned_env(),
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
