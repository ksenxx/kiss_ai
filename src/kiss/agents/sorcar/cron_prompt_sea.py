# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The SEA of one scheduled run of a cron prompt job.

:func:`kiss.agents.sorcar.cron_agent._run_prompt_job` runs every LLM
cron job through ``run_agent(agent=<this file>, task=<preamble + job
prompt>, ...)``: the job's model travels as the tool's argument, its
work directory as ``options``, and the task text is the prompt.  The
run is an ordinary task otherwise: the pre-run classifier chooses its
system prompt as it does for a chat task, its budget is the default of
Settings and it has no time limit.  This file adds what an unattended
run needs on top, the rules of :data:`CRON_RUN_RULES`.  It is not
registered as a slash command.
"""

from kiss.agents.seas.base.base_sea import BaseSea

CRON_RUN_RULES = """

<scheduled_run>

## Scheduled (unattended) run

- Nobody is watching: never call ask_user_question or wait for approval; when an action is \
blocked, say so in the final summary and finish.
- The task message starts with a "# Run context" block: the current time, the schedule, \
the window start (the last successful run: cover everything since), the previous attempt \
and the tail of its result. Use it instead of running `date` or reading the job's log.
- Your final finish(summary_in_html=...) is delivered verbatim to the job's targets and \
appended to the job's log by the runner; reply with exactly [SILENT] when there is nothing \
worth reporting.
- Tools: Read a file before you Edit or Write it; keep scratch files in the Scratch dir of \
Task Settings; batch independent shell commands into one Bash call; a command expected to \
run longer than a minute goes to Bash(background=true) + bash_job(wait).

</scheduled_run>
"""


class CronPromptSea(BaseSea):
    """The SEA a scheduled cron prompt job runs as (not a slash command)."""

    def description(self) -> str:
        """Return the help text of this script."""
        return (
            "Runs one scheduled execution of a cron prompt job; launched by the "
            "cron agent, not meant to be invoked by hand."
        )

    def system_prompt(self, system_prompt: str) -> str:
        """Return *system_prompt* followed by the rules of a scheduled run.

        Args:
            system_prompt: The assembled system prompt of the run.
        """
        return system_prompt + CRON_RUN_RULES
