# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression guard for the fixed bug I6: a docstring listing parameters
its method does not take.

Moved from ``kiss.tests.agents.third_party_agents.test_bugs_reproduction`` because this test
depends only on ``kiss.agents.sorcar`` (the Discord bug I2 test, which
depends on ``kiss.agents.third_party_agents``, remains in the original
module).  No mocks, patches, fakes, or test doubles are used.
"""

import inspect
import re


class TestI6DocstringReferencesNonExistentParams:
    def test_open_docstring_does_not_reference_args(self) -> None:
        """Every name open()'s docstring lists under Args: is a parameter."""
        from kiss.agents.sorcar.docker_manager import DockerManager

        doc = inspect.getdoc(DockerManager.open) or ""
        params = set(inspect.signature(DockerManager.open).parameters) - {"self"}
        args = doc.split("Args:", 1)[1] if "Args:" in doc else ""
        section = re.split(r"\n\S", args, maxsplit=1)[0]
        documented = set(re.findall(r"^\s+(\w+)(?: \(|:)", section, re.MULTILINE))

        assert documented <= params, (documented, params)
        assert "image_name" not in doc and "image_name" not in params
