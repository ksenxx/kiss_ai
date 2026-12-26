# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test for SorcarAgent: uses both browser and bash tools."""

import tempfile
import time
from pathlib import Path

import yaml

from kiss.agents.sorcar.sorcar_agent import SorcarAgent

_SUMMARY = "Created report with web content and bash commands"


def test_sorcar_agent_web_and_bash() -> None:
    """Test that the agent can use both browser tools and coding tools together."""
    agent = SorcarAgent("Integration Test Agent")
    task = f"""
**Task:** Research information from a website and create a local report using both
the browser and coding tools.

**Steps:**
1. Use go_to_url() to navigate to https://httpbin.org/html
2. Use get_page_content(text_only=True) to read the full text content of the page
3. Use Bash() to run: echo "Report generated at $(date)" > {{work_dir}}/report.txt
4. Use go_to_url() to navigate to https://httpbin.org/json
5. Use get_page_content(text_only=True) to read the JSON content
6. Use Write() to append the extracted content to {{work_dir}}/report.txt
7. Use Bash() to verify the file exists: cat {{work_dir}}/report.txt
8. Take a screenshot with screenshot("{{work_dir}}/screenshot.png")
9. Call finish(success=True, summary_in_html="{_SUMMARY}")

**Important:** You MUST use BOTH browser tools (go_to_url, get_page_content, screenshot)
AND coding tools (Bash, Write) to complete this task.
"""
    with tempfile.TemporaryDirectory() as work_dir:
        start_time = time.time()
        result = agent.run(
            prompt_template=task,
            arguments={"work_dir": work_dir},
            model_name="claude-sonnet-4-5",
            max_steps=15,
            max_budget=2.0,
            work_dir=work_dir,
            verbose=True,
        )
        elapsed = time.time() - start_time
        result_data = yaml.safe_load(result)

        print(f"\n{'=' * 60}")
        print(f"Test completed in {elapsed:.1f}s")
        print(f"Success: {result_data['success']}")
        print(f"Summary: {result_data['summary']}")
        print(f"Cost: ${agent.budget_used:.4f}")
        print(f"Tokens: {agent.total_tokens_used}")
        print(f"{'=' * 60}")

        assert result_data["success"], f"Agent task failed: {result_data.get('summary')}"
        assert _SUMMARY in result_data["summary"], result_data["summary"]

        report_path = Path(work_dir) / "report.txt"
        assert report_path.exists(), "report.txt was not created"
        content = report_path.read_text()
        assert len(content) > 0, "report.txt is empty"
        print(f"\nReport content:\n{content[:500]}")


def main() -> None:
    test_sorcar_agent_web_and_bash()
    print("\nAll integration tests passed!")


if __name__ == "__main__":
    main()
