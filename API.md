# KISS Framework API Reference

> **Auto-generated** — run `uv run generate-api-docs` to regenerate.

<details><summary><b>Table of Contents</b></summary>

- [`kiss.core.kiss_agent`](#kisscorekiss_agent)
- [`kiss.agents.sorcar.relentless_agent`](#kissagentssorcarrelentless_agent)
- [`kiss.agents.sorcar.sorcar_agent`](#kissagentssorcarsorcar_agent)
- [`kiss.agents.sorcar.chat_sorcar_agent`](#kissagentssorcarchat_sorcar_agent)
- [`kiss.server.sorcar`](#kissserversorcar)
- [`kiss.agents.sorcar.daemon_client`](#kissagentssorcardaemon_client)

</details>

---

#### <a id="kisscorekiss_agent"></a>`kiss.core.kiss_agent` — *Core KISS agent implementation with native function calling support.*

##### `class NativeTurn` — The record of one turn's natively run tool calls.

**Constructor:** `NativeTurn(printer: Printer | None = None) -> None`

##### `class KISSAgent(Base)` — A KISS agent using native function calling.

**Constructor:** `KISSAgent(name: str) -> None`

- **budget_used** — Cumulative USD spend, derived from the atomic usage snapshot.<br/>`budget_used() -> float` *(property, settable)*
- **total_tokens_used** — Cumulative tokens, derived from the atomic usage snapshot.<br/>`total_tokens_used() -> int` *(property, settable)*
- **step_count** — Completed agentic steps, derived from the atomic usage snapshot.<br/>`step_count() -> int` *(property, settable)*
- **usage_snapshot** — Return one coherent ``(budget_used, total_tokens_used, step_count)``. Reads the immutable snapshot attribute ONCE, so the triple can never mix dimensions from two different accounting states — unlike three separate property reads, between which a concurrent response-accounting publish could land.  Concurrent readers (``sorcar_agent._executor_usage`` polled by the live usage monitor, the parent's session bank) rely on this.<br/>`usage_snapshot() -> tuple[float, int, int]`
- **spend_by_model** — Return the agent's spend as ``(model, usd, tokens)`` parts that add up to its totals. For a caller that ran the agent on the model *asked* and files its spend by model (a call made for a task outside the task's agent loop emits no ``llm_call``).  A generation that *asked* refused on content policy is made once more on the refusal fallback model of the settings (:meth:`_run_non_agentic`), so the spend of one run can be two models'.  The billed calls of every model the run switched to are a part under that model's name; all the rest is one part under *asked*, as the caller named it: the calls of the model the run started on and what no call explains (the model's helper spend, a total set from outside).  A run that never switched has one part, exactly its totals.  A part without spend is left out.  The totals, the calls and the model the run started on are read from ONE snapshot (:meth:`usage_snapshot`), so a run the agent starts meanwhile cannot relabel the calls of the one before.<br/>`spend_by_model(asked: str) -> tuple[tuple[str, float, int], ...]`
  - `asked`: The model name the caller started the run on.
  - **Returns:** The parts, the one under *asked* first.

- **reset_usage** — Zero this agent's usage counters before a run. The ``(budget_used, total_tokens_used, step_count)`` triple is replaced with ONE store, so a concurrent :meth:`usage_snapshot` reads either the previous totals or all zeros, never a mix. Called at construction, by :meth:`_reset` and by the task runner before a run (``task_runner._zero_usage_counters``).  Helper spend the model already holds belongs to an earlier run, so the mark starts at it.  The transcription fees billed so far stay billed (``fee_mark`` is kept): zeroing the counters must not make a later call pay them again.<br/>`reset_usage() -> None`
- **run** — Runs the agent's main ReAct loop to solve the task.<br/>`run(model_name: str, prompt_template: str, arguments: dict[str, str] | None = None, system_prompt: str = '', tools: list[Callable[..., Any]] | None = None, is_agentic: bool = True, max_steps: int | None = None, max_budget: float | None = None, model_config: dict[str, Any] | None = None, printer: Printer | None = None, verbose: bool | None = None, attachments: list[Attachment] | None = None, print_prompts: bool = True, llm_call_hook: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None, tool_call_hook: Callable[[str, dict[str, Any]], Verdict] | None = None, llm_response_hook: Callable[[LLMReply], Verdict] | None = None, compaction: bool = True) -> str`
  - `model_name`: The name of the model to use for the agent.
  - `prompt_template`: The prompt template for the agent.
  - `arguments`: The arguments to be substituted into the prompt template. Default is None.
  - `system_prompt`: Optional system prompt to provide to the model. Default is empty string (no system prompt).
  - `tools`: The tools to use for the agent. If None, no tools are provided (only the built-in finish tool is added).
  - `is_agentic`: Whether the agent is agentic. Default is True.
  - `max_steps`: The maximum number of steps to take. Default is 10000.
  - `max_budget`: The maximum budget to spend. Default is 10.0.
  - `model_config`: The model configuration to use for the agent. Default is None.
  - `printer`: Optional printer for streaming output. Default is None.
  - `verbose`: Whether to print output to console. Default is None (verbose enabled).
  - `attachments`: Optional file attachments (images, PDFs) to include in the initial prompt. Default is None.
  - `print_prompts`: Whether to print the system prompt and task prompt to the printer. Internal helper agents (e.g. the summarizer in RelentlessAgent) pass False so their internal prompts never surface as user-visible "prompt" events in a shared printer's event stream. Default is True.
  - `llm_call_hook`: Optional hook called before every ``generate_and_process_with_tools`` LLM call with the list of new messages (those added to the conversation since the previous LLM call) about to be sent to the LLM. Its return value — a possibly modified list of messages — replaces those new messages in the conversation before the call is made. After a turn in which the model called tools natively (Codex over MCP) the new messages include those calls and their results, and the turn's answer. Default is None (no hook).
  - `tool_call_hook`: Optional hook called before every tool call with the tool's name and its arguments dict; it returns a :class:`~kiss.core.tool_verdict.Verdict`: ``ALLOW`` lets the tool execute as usual, ``refuse(text)`` suppresses the execution and the model reads :func:`~kiss.core.tool_verdict.refusal_result` of *text* ("REFUSED: the X call did NOT run and had no effect. ..."), then a reminder to re-issue the call on the next allowed call of another tool. The hook runs before (and its rejection takes precedence over) the framework's :attr:`tool_call_guard`; allowing does not override a guard block. An implicit finish (text-only turns) also consults the hook (with ``("finish", {})``) and is suppressed when the hook refuses. :func:`~kiss.core.tool_verdict.end_run` ends the run instead: the call does not run, no later call of the turn runs, and the verdict's text becomes the run's result in the registered ``finish`` tool's contract. Default is None (no hook).
  - `llm_response_hook`: Optional hook called after every billed model call of the agentic loop with an :class:`~kiss.core.llm_reply.LLMReply` (the reply's text, its tool calls, its token usage and cost, the agent's totals), before any tool call of the reply runs; a tool Codex ran natively during the turn has run already. It returns a :class:`~kiss.core.tool_verdict.Verdict`: ``ALLOW`` lets the reply be acted on, any other verdict (``end_run(result)``) ends the run with the verdict's text as the result and none of the reply's tool calls run. Default is None (no hook).
  - `compaction`: Whether this run compacts its context: old, large tool outputs and arguments are replaced with short stubs once the context grows past the configured thresholds (:meth:`_maybe_compact_conversation`). False never compacts. True (the default) compacts while the global Compaction setting (``DEFAULT_CONFIG.tool_output_compaction``) is on; off, no run compacts.
  - **Returns:** str: The result of the agent's task.

- **switch_model** — Continue the run on the initialized *new_model*, named *new_name*. Shared by the fallback swap and Sorcar's ``set_model`` tool.  The live conversation is handed off (:func:`hand_off_conversation`) and the ``llm_call_hook`` boundary moves with it, so the messages appended since the last LLM call (the tool results of the switching step) stay new to the hook although the hand-off may change the message count.  Gemini keeps its thought signatures in a side map keyed by tool-call id, which ``initialize()`` cleared on the new model: a Gemini-to-Gemini switch carries them over, or a signature-enforcing model would reject the next request.  The cached tools schema is rebuilt for the new model.<br/>`switch_model(new_model: Model, new_name: str, model_config: dict[str, Any] | None) -> None`
  - `new_model`: The initialized model that continues the conversation.
  - `new_name`: Its model name.
  - `model_config`: The configuration it was built with, endpoint and credentials included, which a later fallback swap builds its model from (:meth:`_try_switch_to_fallback`).

- **finish** — The agent must call this function with the final answer to the task.<br/>`finish(result: str) -> str`
  - `result`: The result generated by the agent.
  - **Returns:** Returns the result of the agent's task.

**`is_routine_turn`** — Return whether the model turn after this tool call is a routine one. Routine turns are the one after a refused call, a :data:`ROUTINE_TOOLS` call, a ``bash_job`` / ``agent_job`` ``wait`` that ended with the job still running (the model only waits again), or a ``Read`` whose window was unchanged and already in the context. Planning, debugging and review turns are never routine: a wait that returned a finished job's result (a test run, a reviewer's findings) is one of those.<br/>`def is_routine_turn(name: str, args: dict[str, Any], result: str, refused: bool) -> bool`

- `name`: The tool that was called.
- `args`: Its arguments.
- `result`: Its result text (or the refusal text).
- `refused`: Whether a hook or guard refused the call.

**`unknown_argument_hint`** — Return a hint for the arguments of a tool call that its signature does not take. A tool that knows its own vocabulary says so through an ``unknown_arguments_hint`` attribute, a function from the unknown ``{name: value}`` pairs to the hint text (``run_agent`` and ``run_parallel`` tell an options key from a renamed, removed or misspelled one).  Otherwise a tool with an ``options`` parameter takes its run settings as one JSON object, so a setting passed as a keyword (``use_memory=False``) is pointed there; the agent cannot know the accepted keys, so that hint is conditional: the tool itself rejects a key that is not a setting.<br/>`def unknown_argument_hint(sig: inspect.Signature | None, args: dict[str, Any], tool: Any = None) -> str`

- `sig`: The tool's signature, ``None`` when unknown.
- `args`: The arguments of the call.
- `tool`: The tool callable, for its ``unknown_arguments_hint``.
- **Returns:** The hint (starting with a newline), or ``""`` when every argument is a parameter or the tool takes no ``options``.

**`is_content_policy_error`** — Return whether *e* is a provider error refusing the request on its content policy. Such a refusal (:data:`_CONTENT_POLICY_PHRASES`) arrives as a plain HTTP error of the SDK, not as a typed stop, yet retrying it on the same family is as pointless as retrying a ``content_filter`` stop: the 2026-11-01 audit lost three sub-agents to "3 consecutive errors" on OpenAI's cybersecurity flag before failing over by hand.<br/>`def is_content_policy_error(e: BaseException) -> bool`

- `e`: The exception the model call raised; only its text is read.

**`stop_reason_of`** — Why the provider ended *response*: its stop reason or finish reason. Anthropic carries ``stop_reason``; chat completions ``choices[0].finish_reason``; Gemini ``candidates[0].finish_reason``, recorded by its wire name (``STOP``, ``MAX_TOKENS``); the Responses API ``status`` (``completed``) or ``incomplete_details.reason`` (``max_output_tokens``).  ``None`` when the response says nothing.<br/>`def stop_reason_of(response: Any) -> str | None`

---

#### <a id="kissagentssorcarrelentless_agent"></a>`kiss.agents.sorcar.relentless_agent` — *Base relentless agent with smart continuation for long tasks.*

##### `class SummarizerFinish` — The failed-session summarizer's ``finish`` tool.

- **finish** — Finish the summary with the work done so far.<br/>`finish(result: str) -> str`
  - `result`: A precise chronologically-ordered account of the work done so far, formatted as HTML (never Markdown).
  - **Returns:** The structured continuation result (YAML with ``success``, ``is_continue`` and ``summary`` keys).

##### `class RelentlessAgent(Base)` — Base agent with auto-continuation for long tasks.

**Constructor:** `RelentlessAgent(name: str) -> None`

- `name`: The name identifier for the agent.

- **budget_used** — Cumulative USD spend banked so far (see :class:`_UsageEvent`).<br/>`budget_used() -> float` *(property, settable)*
- **total_tokens_used** — Cumulative tokens banked so far (see :class:`_UsageEvent`).<br/>`total_tokens_used() -> int` *(property, settable)*
- **total_steps** — Cumulative steps banked so far (see :class:`_UsageEvent`).<br/>`total_steps() -> int` *(property, settable)*
- **reset_usage** — Reset the whole accounting state to zero in ONE atomic store. Swaps in a fresh ledger epoch with a single ``STORE_ATTR`` — atomic under both thread interleaving and asynchronously injected exceptions.  A writer that already loaded the OLD epoch appends its record there: the transaction linearizes BEFORE the reset and is discarded with the old epoch.  A writer that loads the ledger after the swap lands in the new epoch with its whole triple.  Either way every observable state is coherent — never a mix of pre- and post-reset dimensions, and never a torn triple.  A session bank retried across the swap counts exactly once: its duplicate record carries the same session key, and the old epoch's record is no longer summed. The swap is also the EPOCH BOUNDARY for adjustment sources that outlive a run: a daemon sub-task's spend is tagged with the epoch token (:meth:`_usage_epoch`) when the job starts and its fold commits into that exact object, so a prior epoch's late spend settles in the discarded ledger and is never banked into the new epoch (an explicit, documented undercount versus real provider spend — see ``kiss.server.task_update``). Also the coherent replacement for zeroing the three counter properties one by one (the server's ``_zero_usage_counters``), which could otherwise interleave with a racing attribution.<br/>`reset_usage() -> None`
- **usage_snapshot** — Return one coherent ``(budget_used, total_tokens_used, total_steps)``. Sums ONE ledger epoch (see :func:`_ledger_totals`), so the triple always describes a single prefix of the append-only history.  Reading the three properties separately instead can TEAR: each property read sums the ledger afresh, and a concurrent append or reset between two of those reads yields an impossible mix (e.g. the old budget with the new tokens/steps), which a final save would then keep.<br/>`usage_snapshot() -> tuple[float, int, int]`
- **live_usage_snapshot** — Return :meth:`usage_snapshot` plus the in-flight session's spend, counted once. A session's spend is folded into the ledger only when the session ends, so mid-session it is visible only on ``_current_executor``.  ``perform_task`` banks the session BEFORE dropping it from ``_current_executor``, so a reader here can observe both; the executor's triple is read first and then added only when the ledger prefix that produced the totals does not already contain the session (:func:`_ledger_totals_and_banked`), so every interleaving counts the session exactly once.  A session handed off (or an epoch reset by :meth:`reset_usage`) between the executor read and the ledger read is detected by re-reading ``_current_executor`` afterwards, and the read starts over, so the live triple is never added to a ledger it does not belong to.<br/>`live_usage_snapshot() -> tuple[float, int, int]`
- **perform_task** — Execute the task with auto-continuation across multiple sub-sessions. Each sub-session is a fresh :class:`KISSAgent`; one that returns ``finish(is_continue=True, ...)`` hands its summary to the next. The ``IMPORTANT_INSTRUCTIONS`` suffix names the work dir when the tools can reach it: on the host, or in a container that bind-mounts it (every container kiss starts from an image does; see :data:`WORK_DIR_LINE`).<br/>`perform_task(tools: list[Callable[..., Any]], attachments: list[Attachment] | None = None) -> str`
  - `tools`: List of callable tools available to the agent during execution.
  - `attachments`: Optional file attachments (images, PDFs) for the initial prompt.
  - **Returns:** YAML string with 'success' and 'summary' keys on successful completion.

- **run** — Run the agent with the provided tools.<br/>`run(model_name: str | None = None, prompt_template: str = '', arguments: dict[str, str] | None = None, system_prompt: str = '', max_steps: int | None = None, max_budget: float | None = None, model_config: dict[str, Any] | None = None, work_dir: str | None = None, printer: Printer | None = None, max_sub_sessions: int | None = None, docker_image: str | None = None, verbose: bool | None = None, tools: list[Callable[..., Any]] | None = None, attachments: list[Attachment] | None = None, llm_call_hook: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None, tool_call_hook: Callable[[str, dict[str, Any]], Verdict] | None = None, llm_response_hook: Callable[[LLMReply], Verdict] | None = None, compaction: bool = True) -> str`
  - `model_name`: LLM model to use. Defaults to "claude-opus-4-6".
  - `prompt_template`: Task prompt template with format placeholders.
  - `arguments`: Dictionary of values to fill prompt_template placeholders.
  - `system_prompt`: System-level instructions passed to the underlying LLM via model_config. Defaults to empty string (no system instructions).
  - `max_steps`: Maximum steps per sub-session. Defaults to 10000.
  - `max_budget`: Maximum budget in USD. Defaults to 200.0.
  - `model_config`: Optional dictionary of additional model configuration parameters (e.g. temperature, top_p). Defaults to None.
  - `work_dir`: Working directory for the agent. Defaults to artifact_dir/kiss_workdir.
  - `printer`: Printer instance for output display.
  - `max_sub_sessions`: Maximum continuation sub-sessions. Defaults to 10000.
  - `docker_image`: Docker image name to run tools inside a container.
  - `verbose`: Whether to print output to console. Defaults to True.
  - `tools`: List of callable tools available to the agent during execution.
  - `attachments`: Optional file attachments (images, PDFs) for the initial prompt.
  - `llm_call_hook`: Optional hook installed on every per-session executor :class:`KISSAgent` (see :meth:`kiss.core.kiss_agent.KISSAgent.run`): called before every LLM call with the new messages about to be sent, and its return value replaces them.  Defaults to None (no hook).
  - `tool_call_hook`: Optional hook installed on every per-session executor :class:`KISSAgent` (see :meth:`kiss.core.kiss_agent.KISSAgent.run`): called before every tool call with the tool's name and arguments and returns a :class:`~kiss.core.tool_verdict.Verdict`: ``refuse(text)`` suppresses the call and the model reads *text* as the tool's result, ``ALLOW`` lets it run, ``end_run(result)`` ends the run with *result*. Defaults to None (no hook).
  - `llm_response_hook`: Optional hook installed on every per-session executor :class:`KISSAgent` (see :meth:`kiss.core.kiss_agent.KISSAgent.run`): called after every model reply with an :class:`~kiss.core.llm_reply.LLMReply` (text, tool calls, token usage); ``ALLOW`` goes on, ``end_run(result)`` ends the run.  Defaults to None (no hook).
  - `compaction`: Whether the run's sessions compact their context (see :meth:`kiss.core.kiss_agent.KISSAgent.run`): every per-session executor and the summarizer get it.  False never compacts; True (the default) compacts while the global Compaction setting is on.
  - **Returns:** YAML string with 'success' and 'summary' keys.

**`publish_usage_offsets`** — Publish *agent*'s banked totals as *printer*'s usage offsets. The printer adds its per-task offsets to every session-relative event, so the UI shows the task's cumulative usage.  The two writers — the session-start rebase on the agent thread (:meth:`RelentlessAgent._set_printer_offsets`) and a finished child's fold on its own thread (``sorcar_agent._attribute_sub_usage``) — both call this under :data:`_OFFSET_PUBLISH_LOCK`, so publishes land in snapshot order and the offsets never decrease. The offsets belong to the agent's own task: a fold runs on whatever thread finished the child (a dispatch job thread, the ``/update`` worker, a server thread), whose thread-keyed setters would file them under that thread's task, so the agent's persisted task is named when it has one (``last_task_id``) and the printer can take a task id (``set_usage_offsets``); otherwise the plain setters serve (a console printer, an agent without a task row).<br/>`def publish_usage_offsets(agent: RelentlessAgent, printer: Any) -> None`

- `agent`: The agent whose ledger totals are published.
- `printer`: Its printer.

**`resolve_work_dir`** — The absolute working directory a run with this ``work_dir`` argument uses. ``None`` or ``""`` means ``artifact_dir/kiss_workdir``.  The directory is not created here; :meth:`RelentlessAgent._reset` does that when the run starts. A *work_dir* inside a ``.kiss-worktrees/kiss_wt-*`` worktree that has already been torn down (a finished worktree task's ``work_dir`` handed to a follow-up run) is remapped to the parent repository (:func:`~kiss.agents.sorcar.useful_tools.remap_vanished_worktree`), so ``_reset``'s ``mkdir`` never resurrects the removed worktree directory.<br/>`def resolve_work_dir(work_dir: str | None) -> str`

- `work_dir`: The ``work_dir`` argument of :meth:`RelentlessAgent.run`.

**`container_limits_line`** — The :data:`CONTAINER_LIMITS_LINE` for these limits, ``""`` when neither is set.<br/>`def container_limits_line(cpus: float | None, memory_bytes: int | None) -> str`

- `cpus`: The container's CPU limit, or ``None``.
- `memory_bytes`: The container's memory limit in bytes, or ``None``.
- **Returns:** The prompt line, or ``""``.

---

#### <a id="kissagentssorcarsorcar_agent"></a>`kiss.agents.sorcar.sorcar_agent` — *Sorcar agent with both coding tools and browser automation.*

##### `class SorcarAgent(RelentlessAgent)` — Agent with coding tools, browser automation and git-worktree isolation.

**Constructor:** `SorcarAgent(name: str) -> None`

- **perform_task** — Execute the task, building docker-aware tools after docker_manager is set.<br/>`perform_task(tools: list, attachments: list | None = None) -> str`
  - `tools`: Extra tools passed by the caller (from run(tools=...)).
  - `attachments`: Optional file attachments for the initial prompt.
  - **Returns:** YAML string with 'success' and 'summary' keys.

- **classify_task_for_run** — Classify *task* now and pre-seed the verdict for coming runs. For external drivers that classify BEFORE calling :meth:`run` (the server's task runner shows a "Classifying task…" phase). The pre-seeded verdict is then reused by the run itself (system prompt selection) and by every later subtask of the same submission, so the driver and the agent can never disagree. The seed lasts until the next ``classify_task_for_run`` call on this agent. A driver that describes the run (*tool_profile* given) gets the run's own gate: when the verdict cannot choose the prompt (:func:`classification_chooses_prompt`, asked with the profile the run will have: the one named, or the one inferred for a reviewer's child) the seed is made without a model call.<br/>`classify_task_for_run(model_name: str | None, task: str, model_config: dict[str, Any] | None = None, enabled: bool | None = None, tool_profile: str | None = None, append_basic_tools: bool = True, base_system_prompt: str = '') -> TaskClassification | None`
  - `model_name`: The model the run will use, possibly None.
  - `task`: The (already substituted) task prompt about to run.
  - `model_config`: The model configuration the run will use.
  - `enabled`: Per-run override of the persisted ``classify_tasks`` setting — the ``classifyTasks`` wire field of the ``run`` command (the *auto_classify* parameter of :func:`kiss.server.sorcar.run`).  ``True`` forces classification on, ``False`` skips it (the run then behaves exactly as it would without a classifier), and ``None`` (the default) follows the config.  The ``KISS_DISABLE_TASK_CLASSIFIER`` environment kill switch wins over any override.
  - `tool_profile`: The run's *tool_profile*, as :meth:`run` takes it (``""`` when it names none); recorded as the run's. ``None`` (the caller does not describe the run) leaves the pre-seed ungated: *enabled* alone decides.
  - `append_basic_tools`: The run's *append_basic_tools*.
  - `base_system_prompt`: The run's *base_system_prompt*.
  - **Returns:** The task's classification, or ``None`` when classification is disabled, failed or could not choose the prompt.

- **run** — Run the assistant agent with coding tools and browser automation. A worktree still pending from an earlier run of this agent is retired first (:meth:`_retire_previous_worktree`: committed to its own branch, never merged), so the task starts in *work_dir* and its ``create_worktree`` tool makes a fresh worktree.  The warnings left by the retirement are flushed to *printer*.  A run that ends with a worktree unmerged leaves its branch marked preserved (:meth:`GitWorktreeOps.save_preserve_marker`), so no orphan reclaim in another process merges it behind the user's back.  An unexpected exception becomes a ``success: false`` result; a :class:`KISSError` or :class:`SeaError` (a setup failure the caller must see as a diagnostic) propagates.<br/>`run(model_name: str | None = None, prompt_template: str = '', arguments: dict[str, str] | None = None, system_prompt: str | None = None, tools: list[Callable[..., Any]] | None = None, max_steps: int | None = None, max_budget: float | None = None, model_config: dict[str, Any] | None = None, work_dir: str | None = None, printer: Printer | None = None, max_sub_sessions: int | None = None, docker_image: str | None = None, web_tools: bool = True, is_parallel: bool = True, verbose: bool | None = None, current_editor_file: str | None = None, attachments: list[Attachment] | None = None, ask_user_question_callback: Callable[[str], str] | None = None, base_system_prompt: str = '', append_basic_tools: bool = True, inherited_tools: list[Callable[..., Any]] | None = None, llm_call_hook: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None, tool_call_hook: Callable[[str, dict[str, Any]], Verdict] | None = None, llm_response_hook: Callable[[LLMReply], Verdict] | None = None, use_memory: bool | None = None, tool_profile: str = '', live_browser: Any = None, prompt_suffix: str = '', system_prompt_hook: Callable[[str], str] | None = None, tools_hook: Callable[[list[Callable[..., Any]]], list[Callable[..., Any]]] | None = None, task_begun: bool = False, compaction: bool = True) -> str`
  - `model_name`: LLM model to use. Defaults to config value.
  - `prompt_template`: Task prompt template with format placeholders.
  - `arguments`: Dictionary of values to fill prompt_template placeholders.
  - `system_prompt`: system prompt to be appended to the actual system prompt.  Also forwarded to every sub-agent spawned via ``run_parallel``, appended to each sub-agent's own base system prompt — like *base_system_prompt*, so the extra instructions constrain the whole task tree.
  - `tools`: List of tools to be added in addition to bash and web tools.
  - `max_steps`: Maximum steps per sub-session. Defaults to 10000.
  - `max_budget`: Maximum budget in USD. Defaults to config value.
  - `model_config`: The model's provider settings (``base_url``, ``api_key``, ...) and framework flags.  A run no launcher configured (the daemon's task runner does) on a ``MY_MODELS.json`` model with an endpoint gets that entry's endpoint, key and headers when this is ``None`` or holds framework flags alone.
  - `work_dir`: Working directory for the agent. Defaults to the current directory.
  - `printer`: Printer instance for output display.
  - `max_sub_sessions`: Maximum continuation sub-sessions. Defaults to config value.
  - `docker_image`: Docker image name to run tools inside a container.
  - `web_tools`: Whether to include browser/web tools. Defaults to True. Set to False for terminal-only environments.
  - `live_browser`: The daemon's ``BrowserTabService``; when given, ``show_browser()`` opens the page in the Browser tab on every surface (forwarded to every sub-agent).  None (no daemon) shows a local window instead.
  - `prompt_suffix`: The caller-supplied text (the daemon's ``appendToPrompt`` wire field, e.g. a ``run_agent`` call's ``add_to_prompt`` option) that the caller has ALREADY appended to *prompt_template*; it is not added again here.  Recorded as ``_prompt_suffix`` so a ``run_agent`` sub-task dispatched during the run inherits it as its own ``add_to_prompt`` option (see ``agent_dispatch.inherit_from_parent``).  Defaults to "" (the run has no suffix).
  - `is_parallel`: Whether to include the run_parallel tool. Defaults to True. When True, the agent can spawn parallel sub-agents for independent tasks.
  - `verbose`: Whether a run without a *printer* prints to the console. Defaults to False.
  - `current_editor_file`: Path to the currently active editor file, appended to prompt.
  - `attachments`: Optional file attachments (images, PDFs) for the initial prompt.
  - `ask_user_question_callback`: Optional callback used by the ask_user_question tool to collect a text response from the user.
  - `base_system_prompt`: Custom base system prompt.  When non-blank it REPLACES the default ``SYSTEM.md`` system prompt (:data:`kiss.core.base.SYSTEM_PROMPT`) for this agent and for every sub-agent it spawns via ``run_parallel``.  The *system_prompt* suffix, the active-editor-file line, and the per-run operational instructions (work dir, PID, ``$KISS_HOME/AGENTS.md``) are still appended.  Blank (default) keeps the default system prompt.  Appended after the historical positional arguments so every one of them keeps its position.
  - `append_basic_tools`: Whether :meth:`perform_task` prepends the built-in basic toolset (:meth:`_get_tools`: Bash, Read, Edit, Write, browser tools, run_agent, ask_user_question, talk, set_model, decide, run_parallel, ...) to the caller's *tools*.  Defaults to True.  When False the agent runs with ONLY the ``finish`` tool (added by ``RelentlessAgent.perform_task``) and the caller's *tools* — *web_tools* and *is_parallel* then have no effect, since the tools they toggle are never built.
  - `inherited_tools`: Extra tools taken over from the task that dispatched this run (a ``run_agent`` sub-task gets the caller's SEA ``tools()``, see ``task_runner``).  Added after the built-in toolset and *tools*; one whose name this run already has (a built-in the caller lacked, or one of *tools*) is skipped rather than registered twice.  ``None`` (default) adds nothing.
  - `llm_call_hook`: Optional hook forwarded to the underlying :meth:`kiss.core.kiss_agent.KISSAgent.run` of every sub-session this agent runs (see that docstring): called before every LLM call with the new messages about to be sent, and its return value replaces them.  Applies to this agent only, not to ``run_parallel`` sub-agents. Defaults to None (no hook).
  - `tool_call_hook`: Optional hook forwarded to the underlying :meth:`kiss.core.kiss_agent.KISSAgent.run` of every sub-session this agent runs (see that docstring): called before every tool call with the tool's name and arguments and returns a :class:`~kiss.core.tool_verdict.Verdict` (``ALLOW``, or ``refuse(text)``: the call is suppressed and the model reads *text* as its result; or ``end_run(result)``: the run ends with *result*).  Applies to this agent only, not to ``run_parallel`` sub-agents.  Defaults to None (no hook).
  - `llm_response_hook`: Optional hook forwarded the same way: called after every model reply with an :class:`~kiss.core.llm_reply.LLMReply` (text, tool calls, token usage and cost); ``ALLOW`` goes on, ``end_run(result)`` ends the run with *result*.  Defaults to None (no hook).
  - `use_memory`: Per-run persistent-memory toggle (:mod:`kiss.core.memoryfield`).  ``True`` gives the run the ``memory_*`` tools and the ``MEMORY_PROTOCOL`` prompt block, ``False`` withholds them, and ``None`` (the default) falls back to the ``KISS_USE_MEMORY`` environment variable / the stored ``use_memory`` setting (see :func:`_memory_settings`).  A boolean never bypasses the hard gates of :func:`_memory_root_for_run` (stripped basic tools, a tool profile without memory tools, Docker runs, a caller ``model_config["system_instruction"]``).  Forwarded to every ``run_parallel`` sub-agent, so one override governs the whole task tree.
  - `tool_profile`: Name of the tool profile this run's built-in toolset is cut down to — a key of :data:`TOOL_PROFILES` (the composites ``"full"``, ``"review"``, ``"assistant"``, ``"bash"`` or the groups ``"shell"``, ``"edit"``, ``"browser"``, ``"memory"``, ``"agents"``, ``"mcp"``, ``"skills"``, ``"user"``, ``"decide"``, ``"control"``), several keys joined with ``+`` (``"shell+edit+browser"`` keeps the union of their tools; see :func:`resolve_tool_profile`), or ``""`` (the default) to let :meth:`_tool_profile` decide (``full`` for a top-level task, ``review`` for a reviewer sub-agent). That rule reads the whole prompt as the task: a caller that puts other text around the task decides itself and passes the verdict (``ChatSorcarAgent.run``, whose prompt starts with the chat history). Applies to this agent only: ``run_parallel`` children pick their own profile.
  - `system_prompt_hook`: The SEA's ``system_prompt`` method (:func:`kiss.agents.sorcar.sea_commands.base_system_prompt`): called once with the assembled system prompt (base or *base_system_prompt*, plus *system_prompt*) and its return value is the run's system prompt, verbatim.  Not forwarded to sub-agents (their own SEA layers apply theirs; they inherit *base_system_prompt* and *system_prompt* as given).  ``None`` (default) changes nothing.
  - `tools_hook`: The SEA's ``tools`` method (:func:`kiss.agents.sorcar.sea_commands.base_tools`): called once by :meth:`perform_task` with the built-in toolset plus *tools* and *inherited_tools*, and its return value is the run's toolset.  ``None`` (default) changes nothing.
  - `task_begun`: True when the caller already ran :meth:`_begin_task` for this task (``ChatSorcarAgent.run`` does, before it replaces the chat state the retirement's commit message is generated from).
  - `compaction`: Whether the run compacts its context (see :meth:`kiss.core.kiss_agent.KISSAgent.run`): False never compacts, True (the default) compacts while the global Compaction setting (the settings panel's checkbox, persisted as ``compaction``) is on.  A ``run_agent`` / ``run_parallel`` sub-agent inherits it unless its call passes its own.
  - **Returns:** YAML string with 'success' and 'summary' keys.

- **worktrees** — Every worktree pending merge/discard, in creation order.<br/>`worktrees() -> list[GitWorktree]` *(property)*
- **create_worktree** — Create a git worktree for the repository of *path* (default: the work dir). Call this once per repository, before the first change (create, edit, write, or make a folder) to a Git-tracked file or folder of that repository.  The task's edits to the repository then land on a private ``kiss/wt-*`` branch checked out under ``<repo>/.kiss-worktrees/`` instead of the user's checkout.  For the repository containing the work dir the work dir moves into the worktree, so relative paths and Bash commands use it from then on; for any other repository, edit its files under the returned worktree directory (``<repo>/x.py`` becomes ``<worktree>/x.py``).  Call ``commit_and_merge`` when the work is done: it merges every worktree.  A no-op when the repository already has a worktree or *path* is not inside a git repository.<br/>`create_worktree(path: str = '') -> str`
  - `path`: A file or directory inside the repository to isolate; relative to the work dir.  Empty: the work dir itself.
  - **Returns:** The worktree directory and branch (and the new work dir when it moved), or the reason no worktree was created (edit the files in place then).

- **commit_and_merge** — Commit every worktree's changes and merge them into their original branches. For each worktree created by ``create_worktree``, commits every change on its task branch (with a generated commit message), squash-merges the branch into the branch the task started from, deletes the branch and removes the worktree; the work dir returns to the user's checkout.  A merge conflict is resolved by the merge SEA running as a sub-agent; when it cannot, that branch is kept and the manual steps are returned.  Call this after the work is complete and verified, before ``finish``.<br/>`commit_and_merge() -> str`
  - **Returns:** What was merged, or why a merge did not complete.

- **inherit_worktrees** — Adopt the calling tasks' worktrees before this agent runs as a sub-agent. A sub-agent never creates a worktree for a repository a calling task (any ancestor) has already isolated: ``create_worktree`` points at the ancestor's worktree instead, and the write guard maps the repository's checkout paths into it.  The ancestors commit and merge those worktrees.<br/>`inherit_worktrees(worktrees: dict[Path, Path]) -> None`
  - `worktrees`: Repository root -> worktree directory, as :meth:`isolated_repos` of the calling agent returns it.

- **isolated_repos** — Repository root -> worktree directory for every repo this task isolates. Its own worktrees and the ones it inherited from calling tasks, so a sub-agent of a sub-agent still sees the top task's worktrees. Runs on a sub-task's thread (``task_runner`` reads the parent's map at the child's run start) while this agent's own thread keeps storing into and popping from ``_wts``: ``list(...)`` is one C-level copy under the GIL, so the Python-level loop never sees the dict change size.  ``_inherited_worktrees`` is only ever replaced wholesale, never mutated.<br/>`isolated_repos() -> dict[Path, Path]`
- **merge** — Merge every pending task branch into its original branch. Every step is idempotent — safe to re-run after a crash. Commits any uncommitted changes in each worktree before merging it.  If a main working tree has uncommitted changes, they are stashed before the merge and restored afterward.  A worktree whose merge fails stays pending; the others are still merged.<br/>`merge(conflict_resolver: MergeConflictResolver | None = None) -> str`
  - `conflict_resolver`: Resolves a merge conflict and completes the merge (see :meth:`_do_merge`) instead of this method returning the manual-resolution steps.
  - **Returns:** One success or error message per worktree, blank-line separated.

- **leave_as_is** — Detach from the pending worktrees, leaving them untouched on disk. Serves the "Do nothing" button of the post-task worktree bar: each branch, its worktree directory, and any uncommitted changes inside it are left exactly as the task ended.  A preserve-for-review marker is persisted on every branch so :meth:`GitWorktreeOps.reclaim_orphaned_worktrees` in a future process also refuses to silently publish it.<br/>`leave_as_is() -> str`
  - **Returns:** Messages telling the user where the untouched worktrees are.

- **discard** — Throw away every pending task branch and worktree. The user's checkout keeps its branch; only a checkout of the task branch itself is moved back to the branch the task started from, so the branch can be deleted.  Every step is idempotent — safe to call multiple times.<br/>`discard() -> str`
  - **Returns:** One confirmation message per worktree (including a warning if checkout to the original branch failed).

- **retire_for_disposal** — Retire the pending worktree because its tab is going away.<br/>`retire_for_disposal() -> bool`
  - **Returns:** True when this agent no longer holds a worktree claim and the caller may drop it; False when the claim is retained (the keep decision could not be made durable) and the caller must keep this agent reachable so a later disposal attempt can retry.

- **new_chat** — Start afresh (the chat page's 'Clear'), preserving any pending worktree. The warning the preserve sets is flushed to the attached printer now: if the user never runs another task on this agent, no later :meth:`run` would flush it.<br/>`new_chat() -> None`
- **add_warning** — Combine *text* with the pending warning atomically.<br/>`add_warning(text: str, *, prepend: bool = False) -> None`
  - `text`: The warning to add.  Joined to the pending warning with a newline; becomes the whole warning when none is pending.
  - `prepend`: Put *text* before the pending warning instead of after it.

**`canonical_tool_profile`** — Return *name* with every part a :data:`TOOL_PROFILES` key, or raise.<br/>`def canonical_tool_profile(name: str) -> str`

- `name`: A profile name: one key or alias, or several joined with ``+``.  Whitespace around a part is ignored; the empty name (no profile chosen) is returned unchanged.
- **Returns:** The parts, aliases replaced by their key (:data:`~kiss.agents.sorcar.sea_settings.PROFILE_ALIASES`), joined with ``+``.

**`endpoint_is_own`** — Return whether a run given *model_config* has its model's own endpoint. A settings-panel custom model runs against the endpoint of its ``MY_MODELS.json`` entry.  A run of that model sent elsewhere (its configuration names a gateway) has the run's endpoint instead, which ``set_model`` carries over to the next model, while a model's own goes to no other.  Whoever reads the registry for a run's configuration says which it is from that one read: the task runner, else :func:`launch_model_config`.<br/>`def endpoint_is_own(own_config: dict[str, Any] | None, model_config: dict[str, Any] | None) -> bool`

- `own_config`: The model's registry configuration (:func:`~kiss.core.models.model_info.custom_model_config`); ``None`` when it has no endpoint of its own.
- `model_config`: The configuration the run is given.
- **Returns:** ``True`` when the model has an endpoint of its own and the run names no other.

**`launch_model_config`** — Return the configuration a run of *model_name* given *model_config* has, and whose endpoint. One read of the registry gives the run its model's own endpoint unless it names another (the task runner's rule) and says whose it has.  A run the task runner did not configure is configured here, once, ahead of its classifier, which is then asked where the run is and during whose round trip the settings panel may delete the model's entry or add one: by a driver that classifies itself (``ChatSorcarAgent.run``, ``headless.run_sea``), else by :meth:`SorcarAgent.run` at its entry.<br/>`def launch_model_config(model_name: str, model_config: dict[str, Any] | None, stated: bool | None = None) -> tuple[dict[str, Any] | None, bool]`

- `model_name`: The run's resolved model name.
- `model_config`: The configuration the run is given, or ``None``.
- `stated`: What the agent whose configuration *model_config* is recorded about its endpoint (an in-process child's parent), from the earlier read that configured it; ``None``: nobody said.  It stands where the run gets *model_config* as it is, as the task runner takes a dispatching caller's word.
- **Returns:** ``(model configuration, whether its endpoint is the model's own)``; the second is the run's ``_launch_owns_endpoint``.

**`classification_chooses_prompt`** — Return whether a run's task classification can affect its system prompt. A run that cannot edit files — no built-in toolset (*append_basic_tools* off: a script-only SEA such as a channel agent) or a profile without the edit tools (``review``, ``shell``, ...) — has no use for the coding, testing and research rules of SYSTEM.md: it runs on the reduced SYSTEM_LITE.md prompt whatever the task, so classifying the task would only cost a model call (a small channel child could pay most of its budget for a prompt it has no use for).  A run with the caller's own base prompt runs on that one whatever the task.  Every run that does classify shares this gate so none pays for a verdict it would ignore.<br/>`def classification_chooses_prompt(allowed: frozenset[str] | None, append_basic_tools: bool, base_system_prompt: str) -> bool`

- `allowed`: The run's tool names as :func:`resolve_tool_profile` returns them (``None`` for every tool).
- `append_basic_tools`: Whether the run offers the built-in toolset.
- `base_system_prompt`: The caller's replacement for both prompts; blank for none.
- **Returns:** ``True`` when the verdict chooses between SYSTEM.md and SYSTEM_LITE.md, ``False`` when the run's prompt is fixed anyway.

**`resolve_tool_profile`** — Return the tool names a (possibly composite) profile *name* allows. *name* is one :data:`TOOL_PROFILES` key (or an alias of one) or several joined with ``+``; the result is the union of their tool sets.  ``None`` means every tool the agent can build: the ``full`` profile, alone or as a part of a composite, and the empty name (no profile chosen).<br/>`def resolve_tool_profile(name: str) -> frozenset[str] | None`

- `name`: The profile name, e.g. ``"review"`` or ``"shell+edit+browser"``.
- **Returns:** The allowed tool names, or ``None`` for everything.

**`summary`** — Every 10 steps: summarize your steps since the last `summary` call.<br/>`def summary(description: str) -> str`

- `description`: Natural language summary in 5-10 sentences of what the agent did since the last call to `summary`, written in Markdown format (use bullet lists for the steps, and ``**bold**`` / backtick code spans).
- **Returns:** A short confirmation string.

**`without_summary_rules`** — Return system prompt *prompt* without the rules that ask for ``summary`` calls. A run with the settings panel's "Show/hide summaries" off has no ``summary`` tool, so its prompt must not ask for one.  Two things are removed: the ``SYSTEM.md`` section (:data:`SUMMARY_RULES`) and every bullet that names both the `` `Steps:` `` footer and the `` `summary` `` tool, which is how the SEAs that restate the rule in their own prompt word it (``bestrouter`` and the routers derived from it, ``merge``, ``git_extract_knowledge``).<br/>`def without_summary_rules(prompt: str) -> str`

- `prompt`: The run's system prompt, the SEA's additions included.
- **Returns:** *prompt* without those rules; unchanged when it has none.

**`auto_commit_changes`** — Stage all changes, generate a commit message, and commit. Stages once so *message_fn* can compute the diff, runs *message_fn* (typically a slow LLM call) to generate the commit subject/body, then re-stages immediately before the commit so any file that appeared in the worktree during the LLM call (e.g. ``PROGRESS.md`` rewrites, macOS ``.DS_Store`` materializing after an ``open`` of the report, an editor side-channel saving swap files) is included in the same commit.  Without the second ``stage_all`` those late-arriving files would be left uncommitted, ``_finalize_worktree`` would see them via ``has_uncommitted_changes`` and abort the auto-merge with the misleading "pre-commit hook may have rejected" warning (observed in production on 2026-06-26 07:23:14 for worktree ``kiss_wt-1782483430-cb03445c`` even though the repo had no custom pre-commit hooks installed). Falls back to a generic commit message when *message_fn* raises (e.g. the LLM-based generator is unavailable).<br/>`def auto_commit_changes(commit_dir: Path, user_prompt: str | None, message_fn: Callable[[Path, str | None, str | None], str], notify_fn: Callable[[str, str], None] | None = None, task_result: str | None = None) -> bool`

- `commit_dir`: Directory whose changes are staged and committed.
- `user_prompt`: The user's task prompt, woven into the commit message (or its fallback), or ``None`` when unavailable.
- `message_fn`: Callable producing a commit message from ``(commit_dir, user_prompt, task_result)``.
- `task_result`: The task's result summary, appended to the commit message (or its fallback) under a ``Result:`` heading, or ``None`` when unavailable.
- `notify_fn`: Optional UI callback invoked at two life-cycle points so the chat page can render toasts: - ``notify_fn("generating", "")`` immediately before *message_fn* runs (typically a slow LLM call) so the user sees "Generating commit message" while the LLM works. - ``notify_fn("committed", subject)`` immediately after a successful commit, where *subject* is the first non-empty line of the committed message. Both hooks are SKIPPED when there is nothing to commit (no staged diff after the initial ``stage_all``), so the chat page never sees a misleading "Generating commit message" toast without a follow-up.  When ``commit_staged`` returns ``False`` after *message_fn* (e.g. a pre-commit hook rejected the commit), or when a Stop (``KeyboardInterrupt``) lands during *message_fn* or the git commands after it (a slow pre-commit hook), ``notify_fn("failed", "")`` is invoked instead so the sticky "generating" toast always gets a terminal update. All ``notify_fn`` exceptions are swallowed so a broken UI hook can never block the commit itself.
- **Returns:** True if a commit was created, False if nothing to commit.

**`subagent_parent_tab_id_of`** — Return the frontend tab id children of *parent_agent* hang off. The daemon's helper sub-agents (task update, merge-conflict resolver, ``run_agent`` dispatches) stamp this as their ``parent_tab_id``; it is :meth:`SorcarAgent._subagent_parent_tab_id` when the parent has it, else the parent's raw ``_tab_id`` (a duck-typed parent).  A parent that is itself a sub-agent carries a synthetic ``_tab_id`` no chat page has, so stamping that raw id would make every client drop the child's ``new_tab``.<br/>`def subagent_parent_tab_id_of(parent_agent: Any) -> str`

- `parent_agent`: The agent spawning the child.
- **Returns:** The tab id, or ``""`` when the parent runs headless.

**`side_call_binding`** — Bind a model call about to be made for *agent*'s task to that task. Taken as the call starts and handed to :func:`_attribute_side_call_usage`, so a call that returns after the task ended (its row saved, or the agent reset for its next task) still charges the task it was made for.<br/>`def side_call_binding(agent: Any) -> tuple[Any, str]`

- `agent`: The agent whose task the call is made for.
- **Returns:** ``(ledger epoch, persisted row id)``: *agent*'s current usage epoch (``None`` for an agent without one) and its row id (``""`` for none).

**`save_attachments`** — Write each attachment to its own new file in *folder*. A pasted image reaches the model as inline content only; a tool that takes a file path (a messaging channel's ``send_attachment``, an image editor) needs it on disk.  Each file is created exclusively under a name of its own (``attachment-k3x9q2ab.png``, the suffix from the MIME type), so neither a follow-up message's files nor another task saving into the same folder can overwrite one whose path a prompt already names. A guest's folder is in the guest's home, where the guest's programs write: the folder is made and each file created so that a symbolic link put in the path leads nowhere (:func:`_new_attachment`).<br/>`def save_attachments(attachments: list[Attachment], folder: Path) -> list[Path]`

- `attachments`: The files the user attached.
- `folder`: The directory to write them to (created if missing).
- **Returns:** The paths of the written files, in the order of *attachments*.

---

#### <a id="kissagentssorcarchat_sorcar_agent"></a>`kiss.agents.sorcar.chat_sorcar_agent` — *Stateful Sorcar agent with chat-session persistence.*

##### `class ChatSorcarAgent(SorcarAgent)` — SorcarAgent with chat-session state management.

**Constructor:** `ChatSorcarAgent(name: str) -> None`

- **chat_id** — Return the current chat session ID ("" means new session).<br/>`chat_id() -> str` *(property)*
- **last_task_id** — Return the ``task_history`` row id this agent last allocated. The readers live on other threads — the WebSocket command handler stamping a queued user message, the merge/discard flow, the printer's broadcast fan-out — so the read takes ``_task_id_lock``, the same lock the publishing assignment in :meth:`run` takes.  That pairing is what makes the lock mean anything: a lock only the writer holds excludes nobody.<br/>`last_task_id() -> str` *(property)*
  - **Returns:** The row id, or ``""`` before this agent's first ``run``.

- **last_user_prompt** — Return the task text of this agent's current (or last) :meth:`run`. The text as submitted — what the user typed, or the ``task`` a ``run_agent`` dispatch passed — before the chat history, the bare-path directive or ``AGENTS.md`` are added to the prompt the model sees.  A SEA's tool reads it through :func:`kiss.server.agent_state.current_agent` to parse options out of its own task.<br/>`last_user_prompt() -> str` *(property)*
  - **Returns:** The text, or ``""`` before this agent's first ``run``.

- **new_chat** — Reset to a new chat session: the next :meth:`run` starts a fresh chat. Library API; the chat page never calls it (a new chat there is a new tab, whose agent is created for its first run).  Retires any pending worktree first (``SorcarAgent.new_chat``), and drops any pending one-shot :meth:`resume_from_task_id` seed: a brand-new chat must never have its first prompt augmented with the path to a task loaded before it.<br/>`new_chat() -> None`
- **resume_chat_by_id** — Resume a chat session using a stable chat identifier.<br/>`resume_chat_by_id(chat_id: str) -> None`
  - `chat_id`: String chat session identifier to resume.

- **resume_from_task_id** — Make the next task continue *task_id* instead of the chat's last task. Called when the user loaded a task before running the next one (a CHATS click: ``resumeSession`` with ``taskId``, or the ``continueTaskId`` of the run): the first :meth:`build_chat_prompt` after this call makes that task the parent of the new one in the chat's tree.  The load is one-shot — later tasks continue the chat's last task again, which is then the one that continued *task_id*.<br/>`resume_from_task_id(task_id: str) -> None`
  - `task_id`: The ``task_history.id`` the user loaded. Empty strings are ignored.

- **build_chat_prompt** — Augment *prompt* with the tasks and results it continues. The tasks of a chat form a tree rooted at the chat's first task.  The new task's parent is the task loaded with :meth:`resume_from_task_id` (taken here, once), else the chat's last task; the prompt carries the tasks on the path from the root to that parent (:func:`_load_task_lineage`), the first 2 and the last ``MAX_TASKS - 2`` of them when there are more than :data:`MAX_TASKS`.  Only tasks the run's user may read count (:attr:`readable_tasks`): the parent is the last of those, and the path ends at the first task on it that is not one.<br/>`build_chat_prompt(prompt: str, name_commands: bool = False) -> str`
  - `prompt`: The original task prompt.
  - `name_commands`: Whether to append the help of the slash commands that *prompt* and the chat's earlier tasks loaded here name (:func:`named_commands_help`; also one the history digest drops for size), so a task told to "use /write_paper" knows what it does.  Only for a plain task the user wrote: a SEA run or a sub-agent sees the same chat and must not be sent after itself.
  - **Returns:** The augmented prompt with chat history prepended, or the original prompt if no prior context exists.

- **run** — Run the agent with chat-session context management. Loads prior chat context, persists the new task, augments the prompt with previous tasks/results, runs the underlying agent, and saves the result back to history. Only the result summary is persisted here.  Callers that record chat events (e.g. the daemon) persist events incrementally via :func:`~kiss.agents.sorcar.persistence._append_chat_event`.<br/>`run(prompt_template: str = '', model_name: str | None = None, arguments: dict[str, str] | None = None, system_prompt: str | None = None, tools: list[Callable[..., Any]] | None = None, max_steps: int | None = None, max_budget: float | None = None, model_config: dict[str, Any] | None = None, work_dir: str | None = None, printer: Printer | None = None, max_sub_sessions: int | None = None, docker_image: str | None = None, web_tools: bool = True, is_parallel: bool = True, verbose: bool | None = None, current_editor_file: str | None = None, attachments: list[Attachment] | None = None, ask_user_question_callback: Callable[[str], str] | None = None, base_system_prompt: str = '', append_basic_tools: bool = True, inherited_tools: list[Callable[..., Any]] | None = None, llm_call_hook: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None, tool_call_hook: Callable[[str, dict[str, Any]], Verdict] | None = None, llm_response_hook: Callable[[LLMReply], Verdict] | None = None, use_memory: bool | None = None, tool_profile: str = '', live_browser: Any = None, prompt_suffix: str = '', system_prompt_hook: Callable[[str], str] | None = None, tools_hook: Callable[[list[Callable[..., Any]]], list[Callable[..., Any]]] | None = None, _skip_persistence: bool = False, _on_task_id_allocated: Callable[[str, str], None] | None = None, _history_prompt: str | None = None, _open_bare_path: bool = True, _start_ms: int = 0, _task_id: str = '', compaction: bool = True) -> str`
  - `prompt_template`: The task prompt.  First so the historical ``run("task", ...)`` call keeps working; every other parameter up to *tools_hook* but *arguments* is forwarded verbatim to :meth:`SorcarAgent.run`, in that method's order and with its defaults — see its docstring for what each one does.  *model_name* is resolved here once (:meth:`_resolve_model_name`) and the resolved name is what the base run receives, as is the profile decided for *tool_profile*.
  - `model_name`: LLM model to use.  Defaults to the config value.
  - `arguments`: Values filling the placeholders of *prompt_template*, and of nothing else: they are filled in here, before the chat history is put in front.
  - `system_prompt`: Suffix appended to the actual system prompt.
  - `tools`: Tools added on top of the built-in toolset.
  - `max_steps`: Maximum steps per sub-session.
  - `max_budget`: Maximum budget in USD; also recorded on the task-history row (``DEFAULT_MAX_BUDGET`` when omitted).
  - `model_config`: Extra model configuration.
  - `work_dir`: Working directory; its resolved absolute path is recorded on the task-history row.
  - `printer`: Printer for output display; its ``broadcast`` (if any) carries the ``task_settings`` / ``new_tab`` / ``tasks_updated`` events of this run.
  - `max_sub_sessions`: Maximum continuation sub-sessions.
  - `docker_image`: Docker image to run tools inside.
  - `web_tools`: Whether to include browser/web tools.
  - `is_parallel`: Whether to include the ``run_parallel`` tool.
  - `verbose`: Whether to print output to the console.
  - `current_editor_file`: Active editor file appended to the prompt.
  - `attachments`: File attachments for the initial prompt.
  - `ask_user_question_callback`: Callback of the ``ask_user_question`` tool.
  - `base_system_prompt`: Replacement for the default base system prompt.  A non-blank value also disables the bare-path "open it" directive (see *_open_bare_path*).
  - `append_basic_tools`: Whether the built-in toolset is prepended.
  - `inherited_tools`: Tools taken over from the dispatching task.
  - `llm_call_hook`: Hook called before every LLM call.
  - `tool_call_hook`: Hook called before every tool call.
  - `llm_response_hook`: Hook called after every model reply.
  - `use_memory`: Per-run persistent-memory toggle.
  - `tool_profile`: Tool profile name the toolset is cut down to. The EFFECTIVE profile (``review`` for a reviewer sub-agent asked for none) is decided here, on the task without the chat history: the ``task_settings`` event reports it and the base run is given it.
  - `live_browser`: The daemon's ``BrowserTabService``.
  - `prompt_suffix`: Caller-supplied suffix already appended to *prompt_template*, recorded so a ``run_agent`` sub-task inherits it.
  - `system_prompt_hook`: The SEA's ``system_prompt`` method.
  - `tools_hook`: The SEA's ``tools`` method.
  - `_skip_persistence`: When True the final result / usage / replay-event save is skipped (the daemon persists them itself); the task-history row is still allocated.
  - `_on_task_id_allocated`: Called with ``(task_id, chat_id)`` as soon as the history row exists, before any event of the run is broadcast.
  - `_history_prompt`: The raw user text to persist and display (history row, last-user-prompt cache) in place of *prompt_template*, which may carry an internal directive the LLM must see (a slash-command run).  ``None`` or blank: *prompt_template* with its *arguments* filled in is used.
  - `_open_bare_path`: Whether a *prompt_template* that is only a filesystem path gets the "open it" directive.  The task runner passes False for a run it starts on behalf of a SEA or of another agent.
  - `_start_ms`: The run's start as a ms epoch, when the caller stamped it before calling (the daemon's ``<task>`` block); 0 (default) dates the run at row allocation.
  - `_task_id`: The id of the run's ``task_history`` row, when the caller chose it (the daemon's ``<task>`` block, whose row ids name their run); ``""`` (default) picks a random one.
  - `compaction`: Whether the run compacts its context (see :meth:`SorcarAgent.run`): False never compacts, True (the default) compacts while the global Compaction setting is on.
  - **Returns:** YAML string with 'success' and 'summary' keys.

---

#### <a id="kissserversorcar"></a>`kiss.server.sorcar` — *The Sorcar server API and a minimal synchronous client for it.*

##### `class Need(NamedTuple)` — What the sender of a command must be allowed to do with something the command names.

##### `class ApiCommand` — One command of the Sorcar server API.

##### `class Auth` — The outcome of a successful ``auth`` handshake.

##### `class ApiContext` — Transport context of one in-flight server API call.

##### `class ServerBackend(Protocol)` — Daemon capabilities the server API dispatches onto.

- **local_token**<br/>`local_token() -> str` *(property)*
- **local_only**<br/>`local_only() -> bool` *(property)*
##### `class ServerApi` — The Sorcar server's code-level API.

**Constructor:** `ServerApi(backend: ServerBackend) -> None`

- `backend`: The daemon object providing the transports and command implementations (in production the ``RemoteAccessServer``).

- **dispatch** — Route one client command to its API method. The single entry point of the code API.  Applies, in order: 1. Canonicalises a string ``tabId`` (surrounding whitespace stripped) and writes it back into *cmd*, so the registry, the agent-state registry, the printer and the cleanup tail all key the tab identically. 2. Validates *cmd* against the catalog (:func:`validate_command`) and answers an invalid command with a direct ``error`` event to the sender only. 3. Stamps the connection's ``conn_id`` as ``connId`` — overwriting any client-supplied value so it cannot be spoofed — which keys the backend's per-connection autocomplete state, and drops a ``tabUser`` that no other daemon's stream wrote (:meth:`_tab_user`). 4. Stamps whose command it is, ``user`` and ``isOwner``, whatever the client wrote there (:meth:`_stamp_sender`): every check below and every handler reads these two. 5. Refuses, to the sender alone (:meth:`_turn_down`) and before a handler or another machine sees the command: a command that is not the owner's (:meth:`_guest_refusal`: this daemon serves one user; one that serves several lets a guest send what the catalog marks for guests, :attr:`ApiCommand.guest`); a command that names the tab of another user, as ``tabId`` or, in a command of a terminal tab (one a guest may send that requires it), as ``tab_id`` (:meth:`TabRegistry.claim <kiss.server.tab_registry.TabRegistry.claim>`; a program on this machine that acts for the owner is taken at its word, save where it starts a sub-agent there); and a command whose sender may not do it to the task, chat or project it names (:attr:`ApiCommand.needs`, :meth:`_access_refusal`; the ids of a command for a registered machine are that machine's to check, :meth:`_names_history`).  What a need cannot say (what a tab shows, a task that is running, a project named inside ``project``) the command's handler checks (:mod:`kiss.server.commands`). 6. Records the command's ``tabId`` in the connection's bookkeeping (:meth:`_record_tab`). 7. Hands the command to :meth:`_route`, which does the rest. (A daemon that serves several users runs a guest's command as that guest there, with the guest's files.) 8. Blanks a ``workDir`` naming a filesystem root (``/``, ``C:\`` — see :func:`kiss.core.utils.is_root_dir`) so it is treated exactly like an absent one: a client whose cwd degenerated to the root can never make the daemon's single global working directory the whole disk, nor run a task there.  A task whose command names no ``workDir`` runs in the folder picked in its chat's header (``pickWorkDir``: the tab's alone, it changes no default), else in its project's, else in that global directory (``config.json`` ``work_dir``: the default the Settings sheet stores with ``saveConfig``; ``setWorkDir`` sets it for API clients and for the header of a chat of another daemon whose tasks run on this machine). 9. Sends a task command of a tab bound to a remote machine to that machine (:class:`~kiss.server.remote_tabs.RemoteTabs`), and a workspace command stamped ``machine`` (the Explorer, Source Control view, folder picker and file editor of such a tab: :data:`kiss.server.sidebar_panels.MACHINE_WORKSPACE_REPLIES`), a settings command stamped ``machine`` (the settings sheet opened for the machine: :data:`kiss.server.sidebar_panels.MACHINE_SETTINGS_REPLIES`) a subpanel command stamped ``machine`` (the Schedule, Skills, Connectors, Spend and Recommendations subpanels shown for it: :data:`kiss.server.sidebar_panels.MACHINE_PANEL_REPLIES`) or the task-info panel's ``getTaskUpdate`` stamped ``machine`` (the Task update of the task such a tab runs there: :func:`kiss.server.sidebar_panels.machine_task_update_reply`) to the machine's daemon, answering the sender with its reply. 10. Invokes the :class:`ServerApi` method named by the command's catalog entry.<br/>`async dispatch(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The parsed JSON command dictionary (the transport guarantees a dict).
  - `ctx`: The transport context of this call.

- **await_history_reply** — Wait, briefly, for the CHATS page *conn_id* asked for to be answered. The desktop page asks for its CHATS rows (``getHistory``, answered in the background by :meth:`get_history`) right before its ``ready``, whose handler then queues the shown tab's transcript, megabytes that a slow link carries for a minute. The transcript is queued only once the page's reply is (:meth:`RemoteAccessServer._handle_ready` calls this before the replays), so the rows are on the wire first whatever sits between the daemon and the browser, and the transcript streams in under them.  The wait is bounded by :data:`HISTORY_FIRST_WAIT`, past the fan-out's own bound (:data:`~kiss.agents.sorcar.machines.HISTORY_FANOUT_WAIT`), and a connection with no page under way (the phone's drawer is closed) does not wait.<br/>`async await_history_reply(conn_id: str) -> None`
  - `conn_id`: The connection whose ``ready`` is being handled.

- **cancel_background_replies** — Cancel and await every background reply and detached command (at shutdown). The threads they wait on (``asyncio.to_thread``) run to their own bounds; only the tasks, which would otherwise hold the loop open for a slow machine's answer, end here.  A command dispatched from here on (one received while the cancelled tasks are awaited) spawns no reply, so none outlives this. The brand's running sign-in hook, a child process, is ended too, and none is started from here on (a click may still be on its way to one, on a thread): it must not finish a login after the daemon is gone.<br/>`async cancel_background_replies() -> None`
- **authenticate** — Authenticate a WSS client with the ``auth`` handshake. Every client's entry point into the API: before a connection may issue any catalog command, its very first frames must complete this handshake.  The remote webapp's transport sends ``{"type": "auth", "password": ...}`` as soon as the socket opens; local Python clients send ``{"type": "auth", "token": ...}`` with the daemon's per-start local token read from the endpoint file (:mod:`kiss.agents.sorcar.local_endpoint`), whose 0600 mode gates the token to the owning user. Protocol serviced here, in order: 0a. An ``auth`` frame carrying a ``token`` equal to the backend's ``local_token`` (constant-time compare) from a LOOPBACK peer is answered with ``auth_ok`` (``"local": true``) and returns ``"local"`` (checked before a machine hello if a loopback frame carries both).  A token from a non-loopback peer is never honoured, whatever the password setting; a wrong token on an ``auth`` frame counts as a wrong guess once it reaches the password check (not when the frame is routed to machine authentication in step 0b, nor when an earlier gate such as ``local_only``, the no-password check, or an active lockout refuses it first).  A token client that looks like the retired VS Code extension (no ``User-Agent`` and no ``Origin`` upgrade header, see :func:`_is_legacy_vscode_client`) is then also sent a ``notice`` event pointing it at the web app. 0b. An ``auth`` frame that carries a hello (``machine``) is another daemon's machine link, wherever it comes from: on a daemon that is not ``local_only``, the handshake of :meth:`_admit_machine` admits a registered machine's key on a non-enrolment hello as ``"local"``, whatever the password setting or the lockout, and enrols a machine that proves the remote password when the peer IP is not locked out (even a previously registered key asking to enrol is subject to lockout before and during enrolment); a ``local_only`` daemon refuses machine handshakes even for registered keys. Nothing below is tried for such a frame. 0c. On a daemon that is not ``local_only``, an ``auth`` frame without a token from a LOOPBACK BROWSER (:meth:`_is_loopback_browser`: the raw TCP peer is loopback, :meth:`_client_ip` is loopback too, so the upgrade request carried no forwarded client IP, and its ``Origin`` names a loopback host) is answered with ``auth_ok`` (``"local": false``) whatever password it carries and returns ``"loopback"``: the web app opened at ``http://127.0.0.1`` on the daemon's own machine needs no password, and no later frame of it is password-checked.  It gets no local privileges.  Visitors relayed by cloudflared also arrive from loopback but carry ``Cf-Connecting-Ip`` / ``X-Forwarded-For``; programs on this machine (machine links, the Python client) send no ``Origin``.  Neither is admitted by step 0c, so they remain subject to the daemon's other auth rules (local token in step 0a, machine-key handshake in step 0b, or the password / guest-token / empty-password rules below).  Any OTHER reverse proxy on loopback that neither sets a forwarded-IP header nor changes the page's origin would expose the daemon to everyone it relays. 1. A source IP that is still rate-limited after too many failed logins is answered with ``auth_locked`` (carrying ``retry_after`` seconds) and closed — telling the client WHY instead of leaving its loading overlay spinning.  The local token (0a), a registered machine key on a non-enrolment hello to a non-``local_only`` daemon (0b), and the loopback browser (0c) are still admitted: the lockout guards the password, which none of them is guessing. 2. When no ``remote_password`` is configured, a peer that is not direct loopback is refused (``error`` + close) before any credential is examined unless a machine key is registered here; while a machine key is registered, the peer's first frame is read first so a local-token client (0a) or a registered machine link (0b) can authenticate, and anything else is refused.  The check runs before the handshake AND again for every attempt (against a freshly re-loaded config), so it mirrors the transport's 403 gate (``RemoteAccessServer._process_request``) and also covers a password cleared at any point mid-handshake.  A direct loopback peer whose ``Origin`` names another site (a page of some website open in a browser on this machine, a DNS-rebound name) is refused the same way (:meth:`_is_foreign_page`): the browser lets any page connect to localhost, and with no password its empty probe would be the whole login. 3. Otherwise up to two ``auth`` attempts are read: a correct password (a constant-time compare against the configured ``remote_password`` as re-loaded for that attempt, so a password change applies immediately) is answered with ``auth_ok``; the first wrong password elicits an ``auth_required`` retry prompt; the second failure is answered with an ``error`` event and the socket is closed. A first message that is not an ``auth`` at all closes the socket without counting a failed login. 4. Only NON-EMPTY wrong guesses count toward the brute-force lockout: every fresh page load probes with the (possibly empty) password stored in ``localStorage``, and behind the shared cloudflared tunnel penalising that benign empty probe would let a handful of normal page loads lock the password prompt away from every visitor.<br/>`async authenticate(websocket: Any) -> Auth | None`
  - `websocket`: The client's WebSocket connection.
  - **Returns:** The :class:`Auth` of the admitted client (``kind`` ``"local"`` for a token-authenticated loopback client or key-authenticated machine connection, ``"loopback"`` for a direct loopback peer admitted without a password, ``"remote"`` for a password- or guest-token-authenticated one; ``link`` when its ``auth`` frame, or its sealed finish for a machine connection, declared it a daemon link), ``None`` when authentication failed or when a one-shot password enrolment completed without admitting a persistent client (the socket is already closed in either case).

- **forward** — Run *cmd* on the backend agent server. The default handler: commands with no daemon-side special casing (``run``, ``stop``, ``getModels``, ``getConfig``, ``getHistory``, ``complete``, …) are executed by the backend ``AgentServer`` in the thread-pool executor.<br/>`async forward(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The validated, connection-stamped command.
  - `ctx`: The transport context of the current call (unused).

- **resume_session** — Resume a chat session in the issuing tab. Translates the wire field ``id`` to the backend's ``chatId`` (:func:`translate_client_command`), then forwards.<br/>`async resume_session(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``resumeSession`` command.
  - `ctx`: The transport context of the current call.

- **worktree_action** — Merge, discard or detach a tab's pending worktree in the background. The backend's ``worktreeAction`` handler reports through a tab-stamped ``worktree_result`` broadcast and claims the tab's ``is_merging`` flag atomically before it starts, so a second click is refused and a ``run`` on the tab is turned down while it works.  A merge generates its commit message with an LLM call and may run the merge-conflict SEA for minutes, and each connection's commands are dispatched one at a time, so the command runs as a background task: a ``stop`` of another tab's task, a ``submit`` or the transport's ``ping`` sent right after the click is not held up behind the merge.<br/>`async worktree_action(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``worktreeAction`` command.
  - `ctx`: The transport context of the current call (unused).

- **autocommit_action** — Run the Git Commit button's command on the backend. The backend reports through a tab-stamped ``autocommit_done`` broadcast, which a daemon-link peer is never sent.  Another daemon forwards the Git Commit of a tab picked onto this machine over such a link and waits for that event as the reply, so a link's command is stamped ``replyTo`` with its connection id and the backend sends that connection its own copy of the outcome (``_commit_main_tree`` of :mod:`kiss.server.merge_flow`).<br/>`async autocommit_action(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``autocommitAction`` command.
  - `ctx`: The transport context of the current call.

- **create_pr_action** — Run the Create PR button's command on the backend. Its tab-stamped ``pr_done`` reaches a daemon-link peer the way the Git Commit's ``autocommit_done`` does: through the ``replyTo`` stamp of :meth:`autocommit_action` (``_create_pr`` of :mod:`kiss.server.pr_flow`).<br/>`async create_pr_action(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``createPrAction`` command.
  - `ctx`: The transport context of the current call.

- **ready** — Initialize a (re)loaded chat page. Sanitizes the command's ``restoredTabs`` (warnings included) and writes the cleaned list back for the backend's ready handler, then fans the command out through it (models / input history / config / session replay).<br/>`async ready(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``ready`` command.
  - `ctx`: The transport context of the current call.

- **submit** — Start a task from a chat page's ``submit``. The backend translates the ``submit`` into a ``run`` (path resolution, follow-up routing) including the path-only shortcut: a prompt that is just the path of an existing file is answered on the submitting connection with the file's ``fileContent`` and starts no task.<br/>`async submit(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``submit`` command.
  - `ctx`: The transport context of the current call; its endpoint receives a path-only prompt's reply.

- **open_file** — Serve a clicked file link. A client clicked a file or directory link in a chat page.  The daemon resolves the path (``~``, the tab's work dir, its pending worktree) and answers with the file's content (or a plain-text directory listing) for an in-page content tab.  A binary file no tab can show is answered ``unsupported``: the client has it opened by the default application (``openWithDefaultApp``) or asks for its bytes to save (``download``).<br/>`async open_file(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``openFile`` command.
  - `ctx`: The transport context of the current call.

- **save_file** — Write a remote-web client's edits back to a file on disk. The remote webapp opens a file (``openFile``) in an editable Monaco editor inside a content tab; Ctrl/Cmd+S or the tab's Save button sends the editor's full text here.  The file must already exist (the editor never creates files) and is replaced atomically; the ``version`` stamp taken from the ``fileContent`` reply lets the daemon refuse to overwrite a file that changed on disk since it was opened unless ``force`` is set.  The reply is a ``fileSaved`` event sent to the requester only.<br/>`async save_file(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``saveFile`` command (``path``, ``content``, optional ``workDir``, ``tabId``, ``token``, ``version``, ``force``).
  - `ctx`: The transport context of the current call.

- **open_in_browser** — Open an HTML file in the default browser of the daemon's machine. The "Open in Browser" button of an HTML content tab sends this when its page runs on the daemon's own machine and the daemon can start a browser there.  The path is resolved like ``openFile`` resolves it and must name an existing ``.html`` / ``.htm`` file.  The reply is an ``openInBrowserResult`` event sent to the requester only; when nothing opened, the page shows the document through ``stageHtmlView`` instead. The opener can wait a few seconds for a launcher that fails at once, and each connection's commands are dispatched one at a time, so the reply is produced by a background task.<br/>`async open_in_browser(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``openInBrowser`` command (``path``, optional ``workDir``, ``tabId``, and a ``token`` the reply echoes).
  - `ctx`: The transport context of the current call.

- **open_with_default_app** — Open a file no tab can show with its default application on the daemon's machine. A click on a link to a file that ``openFile`` answers ``unsupported`` (binary, and neither a PDF nor an image) sends this when the page runs on the daemon's own machine and the daemon can start programs there.  The path is resolved like ``openFile`` resolves it and must name an existing regular file; the operating system's file association picks the application, and a program (a native executable, a type the shell runs) is never started.  The reply is an ``openWithDefaultAppResult`` event sent to the requester only. The command is this daemon's own: it is never forwarded to a registered machine, whose screen the user is not at. The opener can wait a few seconds for a launcher that fails at once, and each connection's commands are dispatched one at a time, so the reply is produced by a background task.<br/>`async open_with_default_app(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``openWithDefaultApp`` command (``path``, optional ``workDir``, ``tabId``, and a ``token`` the reply echoes).
  - `ctx`: The transport context of the current call.

- **stage_html_view** — Keep an HTML document for the browser tab a page is opening on it. The "Open in Browser" button of an HTML content tab, on a page that cannot have the daemon open the file (a remote page, a headless daemon, a file of a registered machine): the page uploads the document its preview shows under a random ``token`` and opens ``/view/<token>/<name>`` in a new tab, which the daemon answers with the document.  There is no reply.<br/>`async stage_html_view(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``stageHtmlView`` command (``token``, ``html``, optional ``name``).
  - `ctx`: The transport context of the current call.

- **check_paths** — Report which file paths exist to the requesting client. The chat page linkifies file-path-looking strings in event panel contents lazily: a path only becomes a clickable link after this check confirms that clicking it (``openFile``) would actually open something — a file or a directory — with the same resolution ``openFile`` applies.<br/>`async check_paths(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``checkPaths`` command.
  - `ctx`: The transport context of the current call.

- **get_replay_image** — Serve a picture a replayed transcript left out, to the asking client. A replay carries each picture of a ``tool_result`` as a ``lazy: {taskId, index}`` handle; the chat page asks for the picture with it when the picture comes into view.  A request stamped ``machine`` (the tab is bound to a registered machine, whose transcript it is) never reaches this handler: :meth:`dispatch` forwards it to the machine's daemon and relays its reply (:func:`~kiss.server.sidebar_panels.machine_replay_image_reply`).<br/>`async get_replay_image(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getReplayImage`` command (``taskId``, ``index``, optional ``token``, ``machine``).
  - `ctx`: The transport context of the current call.

- **get_task_events** — Serve a piece of a lazily loaded transcript, to the asking client. A page that loads transcripts in pieces (``lazy`` on its ``ready`` and ``resumeSession``) is sent a task's folded panels only when the reader opens them: it asks with the handle the folded panel carries.  A request stamped ``machine`` (the tab is bound to a registered machine, whose transcript it is) never reaches this handler: :meth:`dispatch` forwards it to the machine's daemon and relays its reply (:func:`~kiss.server.sidebar_panels.machine_task_events_reply`).<br/>`async get_task_events(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getTaskEvents`` command (``taskId``, optional ``seg``, ``upto``, ``token`` and ``machine``).
  - `ctx`: The transport context of the current call.

- **get_task_timeline** — Serve the timeline of a task's sub-agents as an SVG chart, to the asking client. The Timeline line of compact mode asks for the chart of the task its tab runs when the reader opens the line, and again while it stays open.  A request stamped ``machine`` (the tab is bound to a registered machine, whose history holds the task) never reaches this handler: :meth:`dispatch` forwards it to the machine's daemon and relays its reply (:func:`~kiss.server.sidebar_panels.machine_task_timeline_reply`).<br/>`async get_task_timeline(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getTaskTimeline`` command (``taskId``, optional ``token`` and ``machine``).
  - `ctx`: The transport context of the current call.

- **get_task_update** — Report the ``/eta`` agent's task update to a task-info panel. The remote webapp's task-info panel (docked on desktop, a drawer on mobile) polls this command while the visible tab's task runs: the top of its Task Info section shows the :mod:`~kiss.agents.seas.eta.eta_sea` agent's short answer to what that task has done so far, its partial results and the time it has left.  The task's first poll runs the agent (as a sub-agent of the task, in the task's chat; its cost counts towards the task), later polls re-run it every 5 minutes (sooner after an estimate of the time left), and a poll with ``refresh: true`` (the panel's refresh button) re-runs it at once.  The direct ``taskUpdate`` reply goes back to the asking endpoint, local or remote.  A poll stamped ``machine`` (the tab is bound to a registered machine, where its task runs) never reaches this handler: :meth:`dispatch` forwards it to the machine's daemon and relays its reply (:func:`~kiss.server.sidebar_panels.machine_task_update_reply`).<br/>`async get_task_update(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getTaskUpdate`` command (``tabId``, optional ``knownSig``, ``token``, ``refresh``, ``machine``).
  - `ctx`: The transport context of the current call.

- **get_cron_jobs** — Send a client the scheduled cron jobs for its Schedule subpanel. The right sidebar's "Schedule" subpanel polls this command. The direct reply, to whichever endpoint (local or remote) asked, is ``{"type": "cronJobs", "jobs": [...]}`` with the rows of :func:`kiss.server.sidebar_panels.cron_jobs_report`.<br/>`async get_cron_jobs(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getCronJobs`` command (no fields).
  - `ctx`: The transport context of the current call.

- **get_apps_status** — Send a client every third-party agent's authentication status and accounts. Feeds the right sidebar's "Connectors" subpanel.  The direct reply is that of :func:`kiss.server.sidebar_panels.apps_reply`: ``{"type": "appsStatus", "apps": [...]}`` (a cached probe subprocess; ``refresh: true`` — the subpanel's refresh button, or an app waiting for its connect task — probes again, and refreshes that overlap share one probe) with the ``run`` and ``serial`` that order the replies. A probe takes seconds, and each connection's commands are dispatched one at a time, so the reply is produced by a background task: a ``submit`` or ``stop`` sent right after the poll is not held up behind the probe.<br/>`async get_apps_status(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getAppsStatus`` command (optional ``refresh``).
  - `ctx`: The transport context of the current call.

- **app_action** — Apply a button of an account in an app's accounts window and send the fresh status. A click on a tile of the "Connectors" subpanel opens the window of the app's accounts.  An account's ``stopChannel`` ends its task channel (the always-on gateway that runs the messages of one of its chats as tasks); its ``disconnect`` also forgets the account's sign-in on this machine (:func:`kiss.server.sidebar_panels.app_action`). The direct reply is an ``appsStatus`` message (as for ``getAppsStatus``) carrying the ``action``, the ``app`` and the ``account`` it named and an ``error`` text when it did not go through; after an action that raised it carries those and no ``apps``.  The page shows the action as under way until this reply.  A disconnect probes the apps again, which takes seconds, so the reply is produced by a background task like that of ``getAppsStatus``.<br/>`async app_action(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``appAction`` command (``action``, ``app`` and the ``account``, without which it is on the account ``default``; an ``account`` that is no string names none, and the action is refused: :func:`kiss.server.sidebar_panels.action_account`).
  - `ctx`: The transport context of the current call.

- **get_skills** — Send a client the skills the agent can use. Feeds the list of the Skills tab of the right sidebar's "Skills · Extensions · Plugins" subpanel.  The direct reply is the ``skills`` event of :func:`kiss.agents.sorcar.skill_install.skills_reply`: the bundled and the user's skills plus the project skills of the command's ``workDir`` (the daemon's work dir when it has none). It names that ``workDir`` ("" for none): the page drops the list of another folder than the one it browses by then.<br/>`async get_skills(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getSkills`` command (optional ``workDir``).
  - `ctx`: The transport context of the current call.

- **search_skills** — Search the skills.sh registry for the Skills subpanel. The direct reply is the ``skillSearch`` event of :func:`kiss.agents.sorcar.skill_install.search_reply`: the registry's skills for ``query``, the most installed first (its all-time leaderboard for a query under two characters), or its ``error``, and the command's ``generation`` (0 when it had none): the page shows the answer to its newest search only, and two searches may ask for the same text.  The registry may take seconds to answer, so the reply is produced by a background task, like an app probe's.<br/>`async search_skills(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``searchSkills`` command (``query``, optional ``workDir`` and ``generation``).
  - `ctx`: The transport context of the current call.

- **install_skill** — Check a registry skill for vulnerabilities and install it. The + button of a found skill in the Skills subpanel.  The direct reply is the ``skillInstall`` event of :func:`kiss.agents.sorcar.skill_install.install_reply`, which downloads the skill, checks it (rules, the registry's audits and a model's reading) and installs it only when the check allows; ``review`` is the user's answer to a ``review`` reply, that reply's ``review``, and installs the files the reply was about.  A fresh ``skills`` event follows an install, naming the command's ``workDir`` as a ``getSkills`` reply does.  The download and the model call take from seconds to minutes, so all of it runs in a background task.<br/>`async install_skill(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``installSkill`` command (``id``, optional ``review`` and ``workDir``).
  - `ctx`: The transport context of the current call.

- **delete_skill** — Delete a skill of the user's or of the project. The confirmed trash button of a skill in the Skills subpanel. The direct reply is the ``skillDelete`` event of :func:`kiss.agents.sorcar.skill_install.delete_reply`: ``ok`` when the folder of the skill ``name`` that the agent takes from ``source`` was removed, else the ``message`` that says why not (a skill that comes with Sorcar, an extension or a plugin is never deleted).  It names the command's ``workDir`` when the command has one, and none otherwise: the page drops the answer for another folder than the one it shows by then. No list follows: the page asks for it.  A folder may take a while to remove, so the reply is produced by a background task.<br/>`async delete_skill(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``deleteSkill`` command (``name``, ``source``, optional ``workDir``).
  - `ctx`: The transport context of the current call.

- **get_packages** — Send a client the installed extensions or plugins. Feeds the list of the Extensions or of the Plugins tab of the right sidebar's "Skills · Extensions · Plugins" subpanel.  The direct reply is the ``packages`` event of :func:`kiss.agents.sorcar.package_install.packages_reply`: the packages of ``kind`` (``extension`` or ``plugin``) with what the agent uses of each and what it still needs, or the ``error`` of a kind that is neither.<br/>`async get_packages(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getPackages`` command (``kind``).
  - `ctx`: The transport context of the current call.

- **search_packages** — Search the catalogue of extensions or the marketplaces of plugins. The direct reply is the ``packageSearch`` event of :func:`kiss.agents.sorcar.package_install.search_reply`: the packages of ``kind`` found for ``query`` (each row says where it is installed from and whether it is installed), or its ``error``, and the command's ``generation`` (0 when it had none), as a ``skillSearch`` has it.  The catalogues are downloads, so the reply is produced by a background task.<br/>`async search_packages(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``searchPackages`` command (``kind``, optional ``query`` and ``generation``).
  - `ctx`: The transport context of the current call.

- **install_package** — Check an extension or a plugin for vulnerabilities and install it. The + button of a found package in the Extensions or the Plugins tab.  The direct reply is the ``packageInstall`` event of :func:`kiss.agents.sorcar.package_install.install_reply`, which downloads the folder ``path`` of the GitHub repository ``repo`` at ``ref`` (the fields of the row), checks it (rules, what its MCP servers would run, a model's reading) and installs it only when the check allows; ``review`` is the user's answer to a ``review`` reply, that reply's ``review``, and installs the files the reply was about.  No list follows: the page asks for it.  The download and the model call take from seconds to minutes, so all of it runs in a background task.<br/>`async install_package(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``installPackage`` command (``kind``, ``id``, ``repo``, ``ref``, ``path``, ``name``, optional ``review``).
  - `ctx`: The transport context of the current call.

- **delete_package** — Delete an installed extension or plugin. The confirmed trash button of a package in the Extensions or the Plugins tab.  The direct reply is the ``packageDelete`` event of :func:`kiss.agents.sorcar.package_install.delete_reply`: ``ok`` when the folder of the package ``name`` of ``kind`` was removed, with its skills, commands, sub-agents and MCP servers, else the ``message`` that says why not.  No list follows: the page asks for it.  A folder may take a while to remove, so the reply is produced by a background task.<br/>`async delete_package(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``deletePackage`` command (``kind``, ``name``).
  - `ctx`: The transport context of the current call.

- **cron_action** — Apply a Schedule subpanel button to a cron job and send the fresh list. ``action`` is ``create`` (the header's ``+`` form: ``name``, ``schedule``, ``what`` and ``kind``, ``prompt`` or ``command``; no ``jobId``), or ``remove``, ``pause``, ``resume``, ``run_now`` or ``update`` (with ``name``, ``schedule`` and ``what``) on the job ``jobId``, applied by :func:`kiss.agents.sorcar.cron_agent.apply_job_action`.  The direct reply is a ``cronJobs`` message (as for ``getCronJobs``) carrying the ``action``, the ``jobId`` it named, an ``error`` text when it was refused and the command's ``generation`` (0 when it had none), so the subpanel re-renders either way (closes its in-place form only when its own create or update went through, matched on the generation it stamped the save with, and re-arms a refused removal's Delete only on the reply naming that job).  A ``run_now`` is refused once the daemon is shutting down.<br/>`async cron_action(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``cronAction`` command (``action``, optional ``jobId``, ``name``, ``schedule``, ``what``, ``kind``, ``generation``).
  - `ctx`: The transport context of the current call.

- **get_machines** — Send a client the machines that its chat header's drop-down offers. The rows come from :func:`kiss.server.sidebar_panels.machines_report` (the local machine first, then every registered one with its reachability; ``refresh: true`` pings again).  The direct reply is ``{"type": "machines", "machines": [...], "action": "", "name": "", "error": ""}``, produced by a background task like ``appsStatus`` so the pings never hold up the connection's other commands.<br/>`async get_machines(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getMachines`` command (optional ``refresh``).
  - `ctx`: The transport context of the current call.

- **broadcast_machines** — Push a fresh ``machines`` reply (pinged anew) to owner, local, and link peers. Called by the backend when ``machines.json`` changed under the daemon (a ``/machine add`` task or the CLI registered or removed a machine), so the owner's browsers, local clients, owner-level daemon links, and daemon streams get the new list at once instead of at their next poll (guest browsers do not receive ``machines`` broadcasts).  The reply's ``action`` is ``""`` as for a poll.<br/>`async broadcast_machines() -> None`
- **broadcast_machine_listing** — Push the registry as it is, without a ping, to those :meth:`broadcast_machines` tells. Sent by the backend when the pings of a changed registry take longer than ``web_server.MACHINES_LISTING_GRACE_SECONDS`` (a machine that does not answer keeps its ping for the link's whole budget): the drop-down of every page lists a machine that was added, and drops one that was removed, without waiting for them.  A machine not pinged yet has the status ``checking``; the pinged list follows.  Sent too when a machine was renamed (*renamed*: its old and its new name, :meth:`_machines_event`), so every page learns the new name of what it shows under the old one.<br/>`async broadcast_machine_listing(renamed: tuple[str, str] | None = None) -> None`
- **machine_action** — Add, remove, rename or reboot a machine and send the fresh list. ``add``, ``remove`` and ``rename`` are applied by :func:`kiss.server.sidebar_panels.machine_action`; the direct reply is a ``machines`` message (as for ``getMachines``, pinged anew) carrying the ``action`` and an ``error`` text when it was refused.  Produced by a background task like ``getMachines``: an ``add`` of an unreachable host runs its handshakes to their timeouts, which must not hold up the connection's ``submit``, ``stop`` or ``ping``. A ``rename`` gives the registered machine ``name`` the name ``newName`` on this machine alone (the machine is not told); what this daemon files under the name follows (:meth:`_follow_rename`), and every page is first sent a ``machines`` message with ``renamed: {name, newName}``. A ``reboot`` restarts the operating system of the machine ``name``: a registered machine's daemon is asked over its link, and ``""`` or this machine's own name mean this machine (:meth:`_reply_reboot`).  It is answered with a ``machines`` message whose ``info`` says the machine is rebooting, before the command runs, and with a second one when the command failed, whose ``error`` is what the command wrote (the daemon that reboots sends the second one whenever its command ended).  These carry the registry without a new ping.<br/>`async machine_action(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``machineAction`` command (``action``: ``add``, ``remove``, ``rename`` or ``reboot``; ``name``; optional ``address`` and ``machinePassword`` for ``add``, the machine's own password travelling under that name because the frame's ``password`` is this daemon's credential; ``newName`` for ``rename``; optional ``fingerprint`` and ``address`` for ``remove``, ``rename`` and ``reboot``, those the page listed for ``name``: the action is refused when another machine has the name by now, :func:`~kiss.agents.sorcar.machines.not_the_machine`).  The reply includes ``info`` on a successful ``add`` (what it did), on a ``rename`` (the two names), on a ``reboot`` (that the machine is rebooting) and on a ``remove`` whose peer did not confirm removal (no URL, unreachable, lost reply, or peer error, warning that it may still have this machine registered and to remove this machine there too); a confirmed or keyless ``remove`` omits ``info`` from the reply.
  - `ctx`: The transport context of the current call.

- **machine_introduce** — Register the machines that a linked machine introduces to this one. When a machine adds another one (:func:`kiss.agents.sorcar.machines.add_and_introduce`), it sends the new machine's card to its other surviving keyed peers that have a URL (excluding replaced entries of the same name or key, and queuing offline or URL-less peers), so each admits the new one's links and can dial it when its card has a reachable URL.  Taken from the link of a registered machine only, and only as the owner's command (:meth:`_guest_refusal`): a page cannot register a machine this way.  The direct reply is ``{"type": "machineIntroduced", "added": [the names the new machines got here], "error": "", "generation": <command generation or 0>}``. When a card is malformed or the registry has no room for the new machines, ``error`` is set, nothing is written, and no list is broadcast; whenever ``machines.json`` actually changes, the registry watcher pushes the fresh ``machines`` list to the owner's browsers, local clients, owner-level daemon links, and daemon streams (excluding guest browsers).<br/>`async machine_introduce(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``machineIntroduce`` command (``cards``: a list of card objects requiring ``"key"`` with optional ``"name"``, ``"url"``, and ``"cert"``; missing ``"name"`` defaults to ``"machine"`` and missing ``"url"`` or ``"cert"`` defaults to ``""``, see :func:`~kiss.agents.sorcar.machines.checked_card`).
  - `ctx`: The transport context of the current call.

- **machine_forget** — Remove the registered machine whose link sent the command: it removed this one. The other half of a removal (:func:`kiss.agents.sorcar.machines.remove_and_tell`): the entry of the key the link was admitted with goes, so neither machine admits the other any more.  The direct reply is ``{"type": "machineForgotten", "name": <removed machine's name, or "" if the key was already absent or refused>, "error": <"" on success or already-absent key, else the refusal/error message>, "generation": <command generation or 0>}``; when a registered machine was removed, its connections are closed once the registry is read again.<br/>`async machine_forget(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``machineForget`` command.
  - `ctx`: The transport context of the current call.

- **follow_renames** — Follow the machines the registry shows renamed since the last look; tell every page. A machine is known by its key, or by its address while it has none (:func:`_names_by_identity`).  One the registry has under another name than before is a machine that was renamed: by this daemon's ``machineAction``, by a ``/machine rename`` task or the CLI (another process), or by registering the machine again under a new name.  What this daemon files under the old name moves to the new one (:meth:`_follow_rename`), and every page is sent the registry with ``renamed: {name, newName}`` (:meth:`broadcast_machine_listing`).  Called by the ``rename`` command, before its write and after it, and by the backend's registry watch, one call at a time: whichever looks first after a rename follows it and the other finds none, so a rename is told once, and the command's answer waits for a follow the watch began.<br/>`async follow_renames() -> None`
- **get_machine_work_dirs** — Send a client the working directories of a registered machine. The chat header's WORKDIR drop-down of a tab bound to a machine lists that machine's directories: its daemon's working directory and the directories selected there so far; the task-info panel shows the directory and the machine's default task budget for a chat headed there whose task has no settings yet.  The direct reply is ``{"type": "machineWorkDirs", "machine": <name>, "workDir": <dir>, "recentWorkDirs": [{"path", "ts"}, ...], "maxBudget": <number or null>, "error": ""}`` from :func:`kiss.server.sidebar_panels.machine_work_dirs` (an unreachable or unknown machine answers with ``error``). The machine round trip runs in a background task so it never holds up the connection's other commands.<br/>`async get_machine_work_dirs(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getMachineWorkDirs`` command (``machine``).
  - `ctx`: The transport context of the current call.

- **set_work_dir** — Make ``workDir`` the global working directory -- here or on a machine. Without ``machine`` the backend adopts the directory (``_cmd_set_work_dir``: persisted, ``workDirChanged`` broadcast).  With ``machine`` (the chat header's pick for a tab bound to that machine) the directory is one of the machine's: its daemon adopts it, and the direct reply is the machine's fresh ``machineWorkDirs`` (as for ``getMachineWorkDirs``, with ``set: true`` and the command's ``token``; ``error`` names a machine that could not be reached) -- this daemon's own working directory is untouched.<br/>`async set_work_dir(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``setWorkDir`` command (``workDir``; optional ``machine`` and ``token``).
  - `ctx`: The transport context of the current call.

- **get_spend_report** — Send a client the task history's spend for its Spend subpanel. The right sidebar's "Spend" subpanel polls this command for its all-time totals, daily cost heatmap and cost-by-model bars.  The direct reply is ``{"type": "spendReport", ...}`` carrying the ``total``, ``days``, ``totalByModel`` and ``daysByModel`` fields of :func:`kiss.server.sidebar_panels.spend_report`. The spend is the sender's own: that of the tasks they started, in whoever's chat, and of nobody else's (:func:`access.own_rows_sql <kiss.server.access.own_rows_sql>`).<br/>`async get_spend_report(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getSpendReport`` command (no fields).
  - `ctx`: The transport context of the current call.

- **get_recommendations** — Send a client the suggested tasks for its Recommendations subpanel. The right sidebar's "Recommendations" subpanel polls this command for the tasks the last ``/recommendations`` run suggested that the user has not run.  The direct reply is ``{"type": "recommendations", "generatedAt": ms, "tasks": [...]}`` from :func:`kiss.server.sidebar_panels.recommendations_report`.<br/>`async get_recommendations(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getRecommendations`` command (no fields).
  - `ctx`: The transport context of the current call.

- **recommendation_clicked** — Record that the user opened a suggestion of the Recommendations subpanel. The page sends the command when a row is clicked; the next ``/recommendations`` run reads the recorded clicks and suggests more of what the user opens (:func:`kiss.server.sidebar_panels.recommendation_clicked`). There is no reply.<br/>`async recommendation_clicked(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``recommendationClicked`` command: ``task`` (the sentence), ``position`` (its place in the list on show, from 1) and ``shown`` (that list's length).
  - `ctx`: The transport context of the current call.

- **list_dir** — List a directory for the remote webapp's Explorer view. The remote webapp's task-history panel carries an activity bar whose Explorer view browses the workspace: opening the view lists the work dir, expanding a folder lists that folder, and clicking a file goes through ``openFile``.  The reply is a ``dirListing`` event sent to the requester only. ``sort`` is the order the folder's context menu ("Sort") picked (:data:`kiss.server.explorer.DIR_SORT_ORDERS`). With ``machine`` (the Explorer, folder picker and the pick check of the chat header's WORKDIR drop-down of a tab bound to that machine) the listing is the machine's, from its daemon: :meth:`dispatch` forwards it, ``sort`` included, before this handler runs (:data:`kiss.server.sidebar_panels.MACHINE_WORKSPACE_REPLIES`).<br/>`async list_dir(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``listDir`` command (optional ``path``, ``workDir``, ``tabId``, ``token``, ``sort``, ``machine``).
  - `ctx`: The transport context of the current call.

- **terminal_open** — Start (or re-attach) the shell of a terminal tab.<br/>`async terminal_open(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``terminalOpen`` command (``tab_id``; optional ``cols``, ``rows``, ``workDir``).
  - `ctx`: The transport context of the current call.

- **terminal_input** — Write the keystrokes of a terminal tab to its shell.<br/>`async terminal_input(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``terminalInput`` command (``tab_id``, ``data``).
  - `ctx`: The transport context of the current call.

- **terminal_resize** — Resize the pty of a terminal tab.<br/>`async terminal_resize(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``terminalResize`` command (``tab_id``, ``cols``, ``rows``).
  - `ctx`: The transport context of the current call.

- **terminal_close** — Hang up the shell of a closed terminal tab.<br/>`async terminal_close(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``terminalClose`` command (``tab_id``).
  - `ctx`: The transport context of the current call.

- **git_status** — Report working-tree changes for the remote Source Control view. The activity bar's Source Control view lists the repository's staged, unstaged and untracked changes (VS Code's "Changes" section) from this command's ``gitStatus`` reply, sent to the requester only.<br/>`async git_status(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``gitStatus`` command (optional ``workDir``, ``tabId``, ``token``).
  - `ctx`: The transport context of the current call.

- **git_log** — Report recent commits for the remote Source Control graph. The activity bar's Source Control view draws a commit graph (VS Code's "Graph" section) with each commit's modified files from this command's ``gitLog`` reply, sent to the requester only.<br/>`async git_log(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``gitLog`` command (optional ``workDir``, ``tabId``, ``token``, ``limit``).
  - `ctx`: The transport context of the current call.

- **git_show** — Serve a commit's patch / a file at a commit / a revision diff. The remote Source Control graph's commit context menu ("Open Changes", "Open File", "Compare with...") reads its text from this command's ``gitShow`` reply, sent to the requester only.<br/>`async git_show(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``gitShow`` command (``sha``, optional ``path``, ``base``, ``mode``, ``workDir``, ``tabId``, ``token``).
  - `ctx`: The transport context of the current call.

- **git_action** — Run a commit context-menu git action for the remote graph. "Checkout (Detached)", "Create Branch...", "Create Tag..." and "Cherry Pick" of the remote Source Control graph's commit menu each send one ``gitAction``; the outcome comes back as a ``gitActionResult`` to the requester only.<br/>`async git_action(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``gitAction`` command (``action``, ``sha``, optional ``name``, ``message``, ``workDir``, ``tabId``, ``token``).
  - `ctx`: The transport context of the current call.

- **fs_action** — Run an Explorer context-menu file action for the remote webapp. New File..., New Folder..., Rename..., Delete, Paste, Find in Folder... and Compare Selected of the remote Explorer's context menu each send one ``fsAction``; the outcome comes back as an ``fsResult`` to the requester only.<br/>`async fs_action(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``fsAction`` command (``action``, ``path``, optional ``dest``, ``name``, ``query``, ``overwrite``, ``workDir``, ``tabId``, ``token``).
  - `ctx`: The transport context of the current call.

- **share_chat** — Write a chat page's transcript as a standalone HTML page. The chat page serialized the highlighted tab's static task panel and event panels (its ``shareChat`` command carries the markup) and asks the daemon to save them as ``reports/chat-<title-slug>-<chatId>.html`` under the tab's work dir.  The reply is a direct ``share_done`` event to the requester.<br/>`async share_chat(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``shareChat`` command (``chatId``, ``html``, optional ``title``, ``workDir``, ``tabId`` and ``token``, echoed in the reply).
  - `ctx`: The transport context of the current call.

- **share_chat_tasks** — Send the requester every task of a chat for a share export. The chat page's share button exports the whole chat, but after a reload its DOM holds only one task's transcript — the daemon's session replay repaints a single task.  This command returns the persisted transcripts of ALL of the chat's tasks (oldest first) as a direct ``share_tasks`` reply; the page replays them into detached containers, splices in the live DOM for the on-screen task, and sends the assembled page back via ``shareChat``.  A tab bound to a machine stamps the command ``machine``: that machine's history answers it (:func:`~kiss.server.sidebar_panels.machine_share_tasks_reply`, in the background), never this handler.<br/>`async share_chat_tasks(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``shareChatTasks`` command (``chatId``, optional ``tabId``, optional ``taskId`` — a sub-agent tab's share narrows the reply to that one task and its sub-agents — and optional ``token``, echoed in the reply).
  - `ctx`: The transport context of the current call.

- **get_history** — Answer a CHATS panel page in the background, in the connection's order. The page merges every registered machine's history (:func:`kiss.agents.sorcar.machines.merged_history`): a second or more over the machines' links, up to their timeout when one is down.  Each connection's commands are dispatched one at a time, so producing it inline would hold up a ``submit`` or ``stop`` sent right after it, and the page would itself wait behind the slow forwards in front of it (a transcript's ``checkPaths`` on a remote machine, a panel poll).  The connection's pages are answered in the order they were asked for: a later page of a view extends the earlier one.<br/>`async get_history(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getHistory`` command.
  - `ctx`: The transport context of the current call.

- **voice_transcribe** — Transcribe a browser's post-wake utterance. The chat page heard the "Hey Sorcar" wake word and captured the utterance that followed.  The audio is translated by gpt-audio (:func:`kiss.server.speech.transcribe_pcm`) and answered with the ``voiceSpeech`` message ``voice.js`` handles.  The transcription is a network round-trip (and, on first use, the speaker model's download), so it runs in the background: a ``stop`` or ``submit`` the page sends meanwhile is not held up behind it.  The page's dictations are answered in the order they were sent, though: ``voice.js`` pairs a ``voiceSpeech`` that carries no ``round`` tag with the oldest of its outstanding rounds (the conversation the words were spoken into), so a short dictation answered before a longer earlier one would put each transcript into the other's conversation.<br/>`async voice_transcribe(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``voiceTranscribe`` command carrying the audio.
  - `ctx`: The transport context of the current call.

- **voice_stream** — Take a piece of the utterance a browser's composer mic is recording. The page sends the audio of a dictated utterance as it records it, ahead of the ``voiceTranscribe`` that carries it whole, so that the transcription can start early and the words can be shown while they are spoken (:mod:`kiss.server.dictation`).  The pieces are taken in the order they were sent, at once: they are audio to keep, and nothing here waits for a network.<br/>`async voice_stream(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``voiceStream`` command carrying the audio.
  - `ctx`: The transport context of the current call.

- **active_tasks_query** — Report in-flight agent tasks back to the requesting client.<br/>`async active_tasks_query(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``activeTasksQuery`` command; its ``holdSeconds`` has an idle daemon admit no new task for that long, for the restart the asking installer makes next.
  - `ctx`: The transport context of the current call.

- **get_welcome_info** — Send the welcome-screen info (the active remote URL) to the asking client.<br/>`async get_welcome_info(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getWelcomeInfo`` command (unused).
  - `ctx`: The transport context of the current call (its connection id addresses the reply).

- **get_brand_logos** — Send the welcome pictures of the brand installed on this machine to the asking client. The welcome screen of a chat whose tasks run on a registered machine shows that machine's brand: the page's request is stamped ``machine`` and never reaches this handler on its own daemon, :meth:`dispatch` forwards it to the machine's, which answers here (:func:`~kiss.server.sidebar_panels.machine_brand_logos_reply`).<br/>`async get_brand_logos(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getBrandLogos`` command (no fields are used).
  - `ctx`: The transport context of the current call; the ``brandLogos`` reply (``logo``, ``logoDark``: ``data:`` URLs) goes to this sender only.

- **get_tunnel_status** — Tell the Settings sheet how this machine is reached from the Internet. Answers the "Access my machine from the Internet" subpanel with the ``tunnelStatus`` event of :meth:`RemoteAccessServer._tunnel_status <kiss.server.web_server.RemoteAccessServer._tunnel_status>`: the tunneling modes on offer, the one in force, its public URL and, where the installation has one, the tunnel server's sign-in. The sheet polls it while a tunnel starts or a sign-in waits, so the reply is produced by a background task.  Like every ``tunnelStatus``, it repeats the command's ``generation`` (0 when it carries none): the sheet stamps its poll's questions, and takes only the answer to one of them for the outcome of a sign-in, not a status that was on its way before.<br/>`async get_tunnel_status(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``getTunnelStatus`` command (optional ``generation``).
  - `ctx`: The transport context of the current call; the reply goes to this sender only.

- **set_tunnel_mode** — Switch this machine to the tunneling mode picked in the Settings sheet. The mode is stored and the running tunnel replaced at once (:meth:`RemoteAccessServer._set_tunnel_mode <kiss.server.web_server.RemoteAccessServer._set_tunnel_mode>`); every page then receives the ``remote_url`` events of the new tunnel.  The direct reply is the ``tunnelStatus`` after the change, with the ``error`` when the mode was refused.  The change is made in the background, so it holds up none of the sender's later commands, and after the connection's earlier one: of two modes picked in quick succession the second is the one kept (each on a thread of its own, the first could be stored last).<br/>`async set_tunnel_mode(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``setTunnelMode`` command (``mode``: the id of one of the status's ``modes``; for the named Cloudflare tunnel also ``token`` and ``url``, its token and its public address, each optional once one is stored).
  - `ctx`: The transport context of the current call.

- **tunnel_logout** — Sign the Settings sheet's user out of the tunnel server. The machine then runs no tunnel until somebody signs in again (:meth:`RemoteAccessServer._tunnel_logout <kiss.server.web_server.RemoteAccessServer._tunnel_logout>`); every page receives the ``remote_url`` event that withdraws the public address.  The direct reply is the ``tunnelStatus`` after the sign-out.<br/>`async tunnel_logout(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``tunnelLogout`` command (no fields are used).
  - `ctx`: The transport context of the current call.

- **cancel_tunnel_login** — Abandon the sign-in to the tunnel server that waits for the Settings sheet's user. The Cancel of the card that shows the sign-in's page and code: the client that waits for the approval is stopped (:meth:`RemoteAccessServer._cancel_tunnel_login <kiss.server.web_server.RemoteAccessServer._cancel_tunnel_login>`), so the code signs nobody in any more.  The direct reply is the ``tunnelStatus`` after that, in which no sign-in waits.<br/>`async cancel_tunnel_login(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``cancelTunnelLogin`` command (no fields are used).
  - `ctx`: The transport context of the current call.

- **start_tunnel_login** — Sign the Settings sheet's user in to the tunnel server. The direct reply is the ``tunnelLogin`` event of :meth:`RemoteAccessServer._start_tunnel_login <kiss.server.web_server.RemoteAccessServer._start_tunnel_login>`: the page and the one-time code the user approves the sign-in with, or the ``error``.  It goes to this sender only: whoever reads the code can approve the sign-in with an account of their own.  The server's client may take a minute to print the code, so the reply is produced by a background task; the sheet then polls ``getTunnelStatus`` for the outcome.<br/>`async start_tunnel_login(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``startTunnelLogin`` command (``provider``: ``google`` or ``okta``; optional ``server``, the tunnel server's address, and ``name``, the name to ask for).
  - `ctx`: The transport context of the current call.

- **run_update** — Run the KISS Sorcar installer to update the checkout.<br/>`async run_update(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``runUpdate`` command (unused).
  - `ctx`: The transport context of the current call; supplies the requesting ``conn_id`` so acknowledgement notifications reach only the requesting window.

- **update_models** — Refresh the user-local model catalog (``~/.kiss/MODEL_INFO.json``). Services the settings panel's "Update Models" button: the daemon runs ``kiss.scripts.update_models --model-info`` against the user-local catalog copy as a detached subprocess.<br/>`async update_models(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``updateModels`` command (unused).
  - `ctx`: The transport context of the current call; supplies the requesting ``conn_id`` so acknowledgement notifications reach only the requesting window.

- **snooze_update** — Snooze the update notification for 24 hours. Services the "Remind me later" action of the update toast: records the snooze in the update-check cache and rebroadcasts the ``update_available`` state so every client's toast disappears.<br/>`async snooze_update(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``snoozeUpdate`` command; its optional ``latest`` field names the release being snoozed.
  - `ctx`: The transport context of the current call (unused — the resulting rebroadcast must reach every window).

- **tips_opt_out** — Persist, or forget, the "Don't show tips again" choice. Services the tips window's checkbox.  The choice is the marker file ``$KISS_HOME/TIPS_DISABLED`` that ``tips_data`` reads, so a choice made in one browser holds in every browser.  ``optOut`` ``false`` (checkbox unticked again) removes the marker; absent or any other value opts out.<br/>`async tips_opt_out(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``tipsOptOut`` command with an optional boolean ``optOut``.
  - `ctx`: The transport context of the current call (unused).

- **dismiss_notice** — Service a toast's "Do not show this again" checkbox. The notices that offer the box are those of :attr:`notice_dismissals` ("VS Code extension removed").  The dismissal of each is a marker file under ``$KISS_HOME``, so the choice holds in every browser of this daemon.  Every window then gets a ``close`` for the toast.  An unknown id is ignored. The id joins :attr:`dismissed_notices` before the marker is written.  A ``ready`` reads the marker on a worker thread and sends the notice later, on the event loop, where it skips the ids of that set: a notice read before this dismissal is sent before the ``close`` below or not at all, never after it (the page would put the toast back).<br/>`async dismiss_notice(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``dismissNotice`` command with the notification ``id``.
  - `ctx`: The transport context of the current call (unused — the close must reach every window).

- **signin_login** — Service a click on a provider button of the sign-in window. Starts the brand's ``$KISS_HOME/signin login <provider>`` (:class:`kiss.server.signin.SigninLogin`); the window gets ``signinUrl`` as soon as the hook prints the page to open, every window ``signinDone`` when the sign-in succeeds, the clicking window ``signinError`` when it fails or another window ends it.<br/>`async signin_login(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``signinLogin`` command with the ``provider`` id and, from a page that tells its clicks apart, the click's ``attempt`` token.
  - `ctx`: The transport context of the current call; supplies the ``conn_id`` the URL and errors are stamped with.

- **signin_paste** — Forward a pasted redirect URL or code to the running sign-in hook. For a browser on another machine, whose redirect to the hook's loopback port cannot land.  Without a running login of the window's own click (:meth:`kiss.server.signin.SigninLogin.paste`) the window gets a ``signinError`` saying to start over.  A connection that has clicked nothing is a page that reconnected since its click (it keeps its paste row), not another window.<br/>`async signin_paste(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``signinPaste`` command with the pasted ``text`` (and the click's ``attempt`` token, echoed on the error).
  - `ctx`: The transport context of the current call.

- **signin_cancel** — End the running sign-in hook: the window was closed with "Not now".<br/>`async signin_cancel(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``signinCancel`` command (unused).
  - `ctx`: The transport context of the current call; supplies the ``conn_id``, so another window's sign-in hears it was ended.

- **user_browser_answer** — Take another daemon's answer to a request for the browser of its machine. This daemon asked the daemon that shows a task's chat tab to open a sign-in page there, or to run a ``use_my_chrome`` action in the Chrome there (:class:`~kiss.server.user_browser.UserBrowser`); the answer wakes the task thread that waits for it.<br/>`async user_browser_answer(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``userBrowserOpened`` command (``requestId``, ``surface``, ``chromeTab``) or a ``userChromeResult`` (``requestId``, ``data``, ``more``); one that answers no waiting request is dropped.
  - `ctx`: The transport context of the current call.

- **user_browser_loopback** — Answer a GET that a sign-in's redirect made on another daemon's machine. The sign-in page this daemon asked that daemon to open ended with the browser redirected to a loopback port, which that daemon listens on in this one's stead.  The GET is made against this machine's own loopback and its answer returned as a ``userBrowserLoopbackReply`` (``requestId``, ``status``, ``contentType``, ``body`` in base64) to the requester only; :meth:`~kiss.server.user_browser.UserBrowser.serve_loopback` says for which ports.  The listener may take seconds, and each connection's commands are dispatched one at a time, so the reply is produced by a background task.<br/>`async user_browser_loopback(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``userBrowserLoopback`` command (``requestId``, ``port``, ``target``).
  - `ctx`: The transport context of the current call.

- **update_when_idle** — Arm (or cancel) an update that runs once no task is running. Services the "Update when idle" action of the update toast: the daemon polls its agent registry and launches ``install.sh`` the first time no task is in flight.  The ``update_available`` state is rebroadcast with ``pendingIdle`` so every chat window's toast reflects the armed state.<br/>`async update_when_idle(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``updateWhenIdle`` command; ``cancel: true`` disarms a pending idle update instead of arming one.
  - `ctx`: The transport context of the current call (unused — the resulting rebroadcast must reach every window).

- **ping** — Answer a client's ordering probe with a direct ``pong``. A connection's commands are dispatched one after another, so the ``pong`` reaches the sender only once every command it sent before the ``ping`` has been taken.  The chat page's transport (``media/transport.js``) relies on that: after a (re)connect it flushes the commands queued while the socket was down, sends ``ping`` and keeps the batch until ``pong`` arrives, re-sending it on the next connection if this one dies first.  Another daemon's :class:`~kiss.agents.sorcar.machines.MachineLink` pings this one the same way; the ``pong`` names this machine (its short host name, ``machine``) so that daemon can label this machine by its name rather than by the address it was registered at, and the brand installed here (``brand``, :func:`~kiss.server.machine_brand.brand_info`), which that daemon's pages greet with on the welcome screen of a chat whose tasks run here.<br/>`async ping(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``ping`` command (no fields are used).
  - `ctx`: The transport context of the current call; the reply goes to this sender only.

- **auth** — Discard an ``auth`` frame on an already-authenticated connection. The real handshake is :meth:`authenticate`, run before the dispatch loop starts; a repeated frame (a client re-sending its queued batch after a reconnect) carries nothing to act on.<br/>`async auth(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``auth`` command (unused).
  - `ctx`: The transport context of the current call (unused).

- **server_reset** — Restart the kiss-web daemon at the user's request.<br/>`async server_reset(cmd: dict[str, Any], ctx: ApiContext) -> None`
  - `cmd`: The ``serverReset`` command (unused).
  - `ctx`: The transport context of the current call; supplies the requesting ``conn_id`` so acknowledgement notifications reach only the requesting window.

- **trajectory_jobs** — List all trajectory jobs (the ``/api/jobs`` endpoint). Mirrors the ``/api/jobs`` endpoint of the standalone trajectory visualizer (:mod:`kiss.viz_trajectory.server`, imported lazily so this client-importable module stays light).<br/>`trajectory_jobs() -> tuple[int, str, bytes]`
  - **Returns:** ``(200, "application/json", body)`` with the JSON job list.

- **job_trajectories** — Serve one job's trajectory list (``/api/jobs/<job>/trajectories``). Mirrors the ``/api/jobs/<job_name>/trajectories`` endpoint of the standalone trajectory visualizer.<br/>`job_trajectories(path: str) -> tuple[int, str, bytes]`
  - `path`: Request path of the form ``/api/jobs/<job_name>/trajectories``.  The transport has already URL-decoded it exactly once; the job segment must NOT be unquoted again or names containing literal percent-escapes would spuriously 404.
  - **Returns:** ``(200, "application/json", body)`` with the trajectory list, a 400 reply for an invalid job name, or a 404 reply when the job directory does not exist.

**`validate_command`** — Validate one client command against a server API catalog.<br/>`def validate_command(cmd: Any, commands: Mapping[str, ApiCommand] = API) -> str | None`

- `cmd`: The parsed JSON value received from a client.
- `commands`: The catalog of the daemon that received it (:attr:`ServerApi.commands`).
- **Returns:** ``None`` when *cmd* is a valid API command, otherwise a human-readable error string (unknown command name or missing required field).

**`translate_client_command`** — Translate a chat-page wire command into a backend command. The chat page (``media/main.js``) speaks the wire dialect of this API; the backend agent server expects slightly different field names for one command.  Translation applied: * ``resumeSession`` → renames the ``id`` field to ``chatId`` (``media/main.js`` posts ``userAnswer`` directly, so no ``userActionDone`` rewrite is needed here.)<br/>`def translate_client_command(cmd: dict[str, Any]) -> dict[str, Any]`

- `cmd`: Raw command dictionary received from a client.
- **Returns:** The (possibly copied and modified) command dictionary ready for the backend agent server (``AgentServer._handle_command``).

**`passwords_equal`** — Compare two secrets (the local token) in constant time.<br/>`def passwords_equal(a: str, b: str) -> bool`

**`is_loopback_ip`** — Return True when *ip* is an IPv4/IPv6 loopback address. A loopback TCP peer on the public port is the local ``cloudflared`` tunnel relaying a remote visitor, or a process (a browser, a Python client) on this host.  IPv6-mapped IPv4 loopback (``::ffff:127.0.0.1``) counts too.  A malformed / empty string is not loopback.<br/>`def is_loopback_ip(ip: str) -> bool`

- `ip`: A textual IP address (no port).
- **Returns:** True when *ip* parses to a loopback address.

---

#### <a id="kissagentssorcardaemon_client"></a>`kiss.agents.sorcar.daemon_client` — *Synchronous client for running tasks on the ``kiss-web`` daemon.*

##### `class StopUnconfirmedTimeoutError(TimeoutError)` — Timeout whose ``stop_on_timeout`` stop was sent but never confirmed.

**Constructor:** `StopUnconfirmedTimeoutError(message: str, result: TaskResult) -> None`

##### `class CancelledError(Exception)` — The caller's *cancel* event was set while :func:`run` waited.

**Constructor:** `CancelledError(message: str, result: TaskResult, confirmed: bool) -> None`

##### `class ConnectionLostError(ConnectionError)` — The daemon connection failed after the ``run`` was sent.

##### `class RunRefusedError(Exception)` — The daemon turned the ``run`` down, so no task was started.

##### `class StoppedOnTimeoutError(TimeoutError)` — Timeout whose ``stop_on_timeout`` stop the daemon confirmed.

**Constructor:** `StoppedOnTimeoutError(message: str, result: TaskResult) -> None`

- `message`: The timeout message.
- `result`: The stopped task's :class:`TaskResult`.

##### `class TaskResult` — Final outcome of one synchronous daemon task run.

##### `class LostRun` — A run whose wait ended while it may still be running (:func:`outcome_of` asks after it).

**`resolve_sea_path`** — Validate a client-supplied SEA path and resolve it. Client-side counterpart of the daemon's ``kiss.agents.sorcar.sea_apply.apply_sea``: the path is resolved against the CLIENT's working directory (the daemon may run with a different one) and validated eagerly so a bad value fails fast, before any daemon connection is made.<br/>`def resolve_sea_path(sea_path: str | None) -> str`

- `sea_path`: Path string of a SEA file (a Python file defining a ``BaseSea`` subclass), or ``None``/empty for no SEA.
- **Returns:** The absolute path as a string, or ``""`` when *sea_path* is ``None`` or empty.

**`outcome_of`** — Ask the daemon what the run *lost* names ended with; ``None`` while that is not known. One recovery ``resumeSession`` on a connection of its own, read up to its ``replayDone`` and closed: the question a reconnect of :func:`run` asks (:meth:`_Inbox.reconnect`), decided as :meth:`_Inbox.replay_done` decides it.  The run is over when the daemon attached the tab to no running task and the run has a result, live or in the rows replayed: its totals are then those of every row of the run, a block that ran after the wait ended included.  A run the daemon still has, one it replays no result of (it knows nothing of the run, or died in it), a replay it could not read and a daemon that does not answer within *timeout* all leave the question open.<br/>`def outcome_of(lost: LostRun, timeout: float = _OUTCOME_SECONDS) -> TaskResult | None`

- `lost`: The ``lost_run`` of the abort that ended the run's wait.
- `timeout`: Seconds allowed for the connection and the answer.
- **Returns:** The run's :class:`TaskResult`, or ``None``.

**`run_command`** — Encode a run's arguments as the ``run`` command :func:`run` sends the daemon. One wire field per argument; the setting arguments land in the fields :data:`~kiss.agents.sorcar.sea_apply.SETTING_FIELDS` names, and *provenance* marks which of them the caller passed explicitly.  Pure: :func:`run` sends what this returns.  The arguments not listed below are those of :func:`run`.<br/>`def run_command(prompt: str, *, tab_id: str, run_token: str, work_dir: str = '', scope_work_dir: str = '', parent_task_id: str = '', parent_tab_id: str = '', parent_reviewer: bool = False, side_channel: bool = False, cron_job: bool = False, model: str = '', chat_id: str = '', system_prompt: str = '', sea_path: str = '', max_budget: float | None = None, model_config: dict[str, Any] | None = None, use_web_tools: bool | None = None, auto_classify: bool | None = None, use_memory: bool | None = None, compaction: bool | None = None, is_parallel: bool = True, add_to_system_prompt: str = '', add_to_prompt: str = '', tool_profile: str = '', docker_image: str = '', inherit_tools: bool = False, isolated_repos: dict[str, str] | None = None, workspace: str = '', provenance: dict[str, str] | None = None, timeout: float | None = None, machine: str = '', machine_id: str = '', sea_command: str = '', attachments: list[dict[str, str]] | None = None, budget_cap: float | None = None, model_owns_endpoint: bool | None = None, no_user: bool = False) -> dict[str, Any]`

- `prompt`: The task text.
- `tab_id`: The tab the run is shown under.
- `run_token`: The client-minted per-submission run token.
- `cron_job`: Whether the run is a cron run, settled: :func:`run` has read the environment for its ``None``.
- `sea_path`: The resolved SEA file (``""`` for none).
- `timeout`: The seconds recorded as the run's ``timeout`` setting (``None`` for the daemon default).
- `budget_cap`: The bound a dispatch puts on the run's budget, the caller's unreserved remainder and no more than the job's reservation (``agent_dispatch.budget_cap_of``; wire field ``budgetCap``, set only when not ``None``); the daemon lowers the effective ``maxBudget`` to it after the SEA's settings apply.
- `model_owns_endpoint`: Whether the endpoint *model_config* names is *model*'s own (its ``MY_MODELS.json`` entry's) rather than the run's, as the caller the configuration is inherited from recorded it (wire field ``modelOwnsEndpoint``, set only when not ``None``).  The daemon takes it for the configuration as sent; without it, its own read of the registry answers.
- `machine`: The registered remote machine the run executes on (wire field ``machine``, set only when non-empty).
- `machine_id`: The key, or the address, of the machine *machine* named when the caller read it (wire field ``machineId``, set only when non-empty): the daemon refuses the run when the name is another machine's by the time it binds the tab.
- `sea_command`: The registered command whose SEA the executing daemon runs as its own copy (wire field ``seaCommand``, set only when non-empty).
- `attachments`: The prompt's files, each ``{"mimeType", "data"}`` with base64 *data* (wire field ``attachments``, set only when non-empty).
- `no_user`: Whether no signed-in person sent the run: a process of a cron command job does (wire field ``noUser``, set only when true; see :data:`CRON_JOB_ENV`).
- **Returns:** The command dict.

**`run`** — Run *prompt* as a task on the local Sorcar daemon and block until done. Connects to the ``kiss-web`` daemon's local WSS endpoint, sends the same ``run`` command a chat page would, streams the task's events, and returns once the daemon reports the task finished.<br/>`def run(prompt: str, *, work_dir: str = '', scope_work_dir: str = '', parent_task_id: str = '', parent_tab_id: str = '', parent_reviewer: bool = False, side_channel: bool = False, cron_job: bool | None = None, model: str = '', chat_id: str = '', system_prompt: str = '', sea_path: str = '', max_budget: float | None = None, model_config: dict[str, Any] | None = None, use_web_tools: bool | None = None, auto_classify: bool | None = None, use_memory: bool | None = None, compaction: bool | None = None, is_parallel: bool = True, add_to_system_prompt: str = '', add_to_prompt: str = '', tool_profile: str = '', docker_image: str = '', inherit_tools: bool = False, isolated_repos: dict[str, str] | None = None, workspace: str = '', provenance: dict[str, str] | None = None, timeout: float | None = 3600.0, stop_on_timeout: bool = False, record_timeout: float | None = None, endpoint_file: str | Path | None = None, cancel: threading.Event | None = None, running: threading.Event | None = None, machine: str = '', machine_id: str = '', sea_command: str = '', attachments: list[dict[str, str]] | None = None, budget_cap: float | None = None, model_owns_endpoint: bool | None = None, reconnect_seconds: float = 300.0) -> TaskResult`

- `prompt`: The task instruction to run.
- `work_dir`: Working directory for the task; the daemon's current default is used when empty.
- `scope_work_dir`: The CALLING workspace recorded on the task's tab in the daemon's shared tab registry (``scopeWorkDir``), kept separate from *work_dir* (the channel/cron scratch directory a standalone dispatch executes in). Informational only: every client shows every registry tab whatever folder it runs in.  Empty (the default) records nothing.  Irrelevant for a sub-agent run (non-empty *parent_task_id*), which gets no registry tab at all.
- `parent_task_id`: The persisted ``task_history`` row id of the CALLING task, when this run is dispatched on behalf of one (the ``run_agent`` tool).  Non-empty marks the run as a SUB-AGENT of that task, giving its tab the same frontend behavior as a ``run_parallel`` sub-task: no top-level tab of its own — instead every client viewing the parent gets a nested sub-agent tab (via the run's ``new_tab`` broadcast), the run's history row nests under the parent task, and a ``subagentDone`` broadcast stops the tab's running indicator when the run ends.  Empty (the default) runs as an ordinary top-level task.  It is a client/UI-transport parameter with no SEA setting: a dispatched script must not be able to re-parent itself under an unrelated task.
- `parent_tab_id`: Frontend tab id of the calling task's tab, forwarded on the sub-agent's ``new_tab`` broadcast so the chat page knows which tab spawned it (nested placement and cascade-close).  Only meaningful with *parent_task_id*; empty spawns a parentless sub-agent tab, exactly like a headless ``run_parallel`` fan-out.  No SEA setting.
- `parent_reviewer`: Whether the dispatched run belongs to a reviewer's sub-tree — the caller is a reviewer sub-agent, or *prompt* itself is a review task (see :mod:`kiss.agents.sorcar.fanout_guard`).  Stamped on the child's ``_subagent_info`` so it and its helpers keep the read-only ``review`` tool profile.  Only meaningful with *parent_task_id*; no SEA setting, for the same reason as *parent_task_id*.
- `side_channel`: Whether the run is a side channel of the parent — a sub-agent whose result is delivered into the PARENT's transcript (the ``/ask`` answer panel), so its own nested tab is scaffolding that is closed when the run ends and never re-opened by a replay.  Persisted on the child's history row; only meaningful with *parent_task_id*; no SEA setting.
- `cron_job`: Whether the run is a cron run: one the scheduler launched (an in-chat job; prompt jobs are recognised by their preamble) or one that a cron command job's script starts.  ``None`` (default) takes it from the environment: true when :data:`CRON_JOB_ENV` is ``1``, which the scheduler sets for every command job.  Persisted as the history row's ``is_cron`` flag, which the CHATS list hides unless its Cron chip is on; no SEA setting.  A cron run is recorded without a user, and so is every run sent from inside a command job, whatever this argument says (see :data:`CRON_JOB_ENV`).
- `model`: Model name; the daemon's selected default when empty.
- `chat_id`: Optional existing chat session id to continue.  Pass the ``chat_id`` of a previous :class:`TaskResult` to run this task in the same chat — the agent then sees the prior tasks and results of that chat as context.  A new chat is started when empty.
- `system_prompt`: Optional custom system prompt for the run. When non-empty it is used as the system prompt of the agent AND of every sub-agent it spawns (``run_parallel``), replacing the default system prompt shipped in ``src/kiss/SYSTEM.md``.  The daemon still appends its per-run operational instructions (work directory, process id, ``$KISS_HOME/AGENTS.md``) so the agent's tool contract keeps working.  Empty (default) runs with the default system prompt as usual.
- `sea_path`: Optional path — a string — to a Python file defining a Sorcar Extension Agent (SEA) that configures this run **on the daemon**.  When non-empty, the daemon loads the file's one subclass of :class:`kiss.agents.seas.base.base_sea.BaseSea` and applies its methods (:mod:`kiss.agents.sorcar.sea_commands`, :func:`kiss.agents.sorcar.sea_apply.apply_sea`) on top of the values passed to this call: a setting the SEA declares replaces the parameter of the same name; one it does not declare keeps the value passed here. File format — one class deriving from ``BaseSea`` that overrides any of its methods (every one has an identity default):: from kiss.agents.seas.base.base_sea import BaseSea class MySea(BaseSea): def description(self) -> str: ...            # /xxx help text def settings(self, settings: dict) -> dict:  # settings | {kind, run() keywords} ... def prompt(self, task: str) -> str: ...      # the task text -> the prompt def system_prompt(self, system_prompt: str) -> str:  # assembled -> the run's ... def tools(self, tools: list) -> list: ...    # toolset -> the run's toolset def llm_call_hook(self, new_messages: list) -> list: ... # the verdicts: ALLOW, refuse(text) (tool hook only), end_run(result) def tool_call_hook(self, name: str, args: dict) -> Verdict: ... def llm_response_hook(self, reply: LLMReply) -> Verdict: ... def register_as_model(self) -> bool: ...     # model-picker entry def on_picked_as_model(self, work_dir: str) -> str: ... A SEA extends another by deriving from its class (the launcher runs every class of the chain, base first; do not call ``super()``).  ``settings`` returns its argument with any of the keyword parameters of this function except the transport, identity and prompt ones (``prompt`` and ``system_prompt`` are the methods above, not settings) laid over it: ``work_dir``, ``model``, ``chat_id``, ``max_budget`` (finite), ``model_config``, ``use_web_tools``, ``auto_classify``, ``use_memory``, ``tool_profile``, ``docker_image``; plus two dispatcher keys: ``timeout`` (seconds a ``run_agent`` call waits for this SEA's sub-task) and ``locked`` (keys an explicit caller argument may not change).  ``prompt(task)`` receives the task text and returns the prompt body; every ``{task_id}`` of the result is replaced by *parent_task_id*.  A ``None`` value, or ``""`` for a string key, means "no override".  The base class says what the SEA is: ``BaseSea`` changes nothing; ``WorkerSea`` lays the worker defaults under the explicit keys (``auto_classify``, ``use_web_tools``, ``use_memory`` all off) and drops the worktree tools; ``ChannelSea`` (a worker) marks a messaging channel: it defaults ``work_dir`` to ``$KISS_HOME/channel_work`` and locks it with the worker keys, gives the run the channel preamble and a workspace held for the run, makes a ``run_agent`` sub-task of it inherit nothing from the caller, and lists it as a channel. ``system_prompt(system_prompt)`` receives the run's assembled system prompt (the base prompt plus *add_to_system_prompt*) and returns the run's: the same text with additions, or a replacement.  ``tools(tools)`` receives the built-in toolset and returns the run's: a list of tool callables (never a file path); with ``"tool_profile": "none"`` it starts empty, so what it returns and ``finish`` are the run's whole tool set (the default ``SYSTEM.md`` prompt, whose workflow rules name ``Read``, ``Edit``, ``Bash`` and the browser tools, should then usually be replaced by a ``system_prompt`` written for the tools the run has).  Each tool's name, docstring (Google-style ``Args:`` section) and annotated keyword-bindable parameters define the tool schema the agent sees, exactly like a native tool. The two hook methods are passed to the underlying :meth:`kiss.core.kiss_agent.KISSAgent.run` of every task-executor sub-session of the task's agent (internal helper sessions, e.g. the failed-session trajectory summarizer, are not hooked).  Per that method's contract, ``llm_call_hook(new_messages)`` is called before every LLM call and its return value replaces the new messages about to be sent, and ``tool_call_hook(name, args)`` is called before every tool call and returns a ``Verdict``: the tool executes on ``ALLOW``; on ``refuse(text)`` the model is given *text* as the tool's result instead; on ``end_run(result)`` the run ends with *result*. ``llm_response_hook(reply)`` is called after every model reply with its text, tool calls and token usage and returns ``ALLOW`` or ``end_run(result)``.  The hooks apply to the task's own agent, not to sub-agents it spawns via ``run_parallel``. A SEA whose ``register_as_model()`` returns ``True`` is listed in the model picker under its command name (the bundled ``autorouter`` and ``bestrouter``); picking it runs every task of the tab through the SEA on the model its ``settings()["model"]`` names (else the default model), with the protocol its ``system_prompt`` method adds to the system prompt. Everything the script defines runs **in the daemon process**; nothing is serialized by the client. ``timeout``, *stop_on_timeout*, *endpoint_file*, *scope_work_dir*, *parent_task_id*, and *parent_tab_id* have no settings key by design: the first three are client-transport parameters — the script only runs on the daemon that *endpoint_file* selects, *timeout* bounds this client's local wait, and *stop_on_timeout* picks this client's timeout behavior — and *scope_work_dir* / *parent_task_id* / *parent_tab_id* are the CALLING task's identity, which the script must not be able to forge.  The *sea_path* itself is resolved against this process's working directory and validated eagerly.  A broken SEA (deleted before the daemon reads it, raising at import time, a non-callable getter, a raising ``settings()`` or getter, an unknown settings key or kind, or a wrong-typed value) stops the task: the daemon fails the run and the returned :class:`TaskResult` carries the diagnostic error in its ``text`` with ``success=False``.
- `max_budget`: Per-task budget override in USD; ``None`` uses the daemon's configured default.
- `model_config`: Per-task model configuration override (custom endpoint / headers); ``None`` uses the daemon's configured model endpoint.  Must be JSON-serializable.
- `use_web_tools`: Per-task browser-tool enablement override, mapped to the agent's ``web_tools`` toggle (:meth:`kiss.agents.sorcar.sorcar_agent.SorcarAgent.run`); ``None`` uses the daemon's configured default (the settings panel's "Use web tools" checkbox, persisted as ``use_web_browser``).
- `auto_classify`: Per-task override of pre-run task classification (``kiss.agents.sorcar.task_classifier``), which runs one lightweight model call before the task — a typed question to a decisions model when an OpenRouter key is configured and the settings panel's "Use Jev" checkbox (``classify_with_decisions``) is on, else a non-agentic call on the run's own LLM — to pick the system prompt (lite vs. full).  ``True`` forces classification on, ``False`` skips it — the run then uses the full system prompt — and ``None`` (the default) uses the daemon's configured default (the settings panel's "Classify tasks before running" checkbox, persisted as ``classify_tasks``).
- `use_memory`: Per-task persistent-memory override (``kiss.core.memoryfield``), mapped to the agent's ``use_memory`` toggle (:meth:`kiss.agents.sorcar.sorcar_agent.SorcarAgent.run`). ``True`` gives the run (and its ``run_parallel`` sub-agents) the ``memory_*`` tools plus the ``MEMORY_PROTOCOL`` prompt block, ``False`` withholds them, and ``None`` (the default) uses the daemon's configured default (the settings panel's "Use persistent memory" checkbox, persisted as ``use_memory``, or the daemon process's ``KISS_USE_MEMORY`` environment variable).  A boolean override never bypasses the memory safety gates: a run without the basic toolset (the ``none`` tool profile), a Docker run, or a caller-supplied ``model_config["system_instruction"]`` stays memory-free even with ``True``.
- `compaction`: Per-task context-compaction override, mapped to the agent's ``compaction`` option (:meth:`kiss.agents.sorcar.sorcar_agent.SorcarAgent.run`). ``False`` keeps the run (and the sub-agents that inherit it) from replacing old tool outputs in its context with stubs; ``True`` or ``None`` (the default) lets it compact while the daemon's global Compaction setting (the settings panel's "Compaction" checkbox, persisted as ``compaction``) is on.
- `is_parallel`: Whether the agent gets the ``run_parallel`` tool (the user's parallel-mode toggle).  Defaults to True.
- `add_to_system_prompt`: Extra text appended to the run's system prompt when the agent is executed — after the default ``SYSTEM.md`` prompt (or the *system_prompt* replacement) and before the daemon's per-run operational instructions.  ``run_parallel`` sub-agents inherit the suffix on their own system prompts, like a *system_prompt* replacement, so the extra instructions constrain the whole task tree.  Empty (default) appends nothing.
- `add_to_prompt`: Extra text appended to the executed task prompt.  A multi-``<task>`` *prompt* runs the agent once per subtask, and the text is appended to EACH subtask's prompt.  The appended text is part of the prompt the agent actually runs with, so it is also what the chat history records and what follow-up tasks of the same chat see as context.  Empty (default) appends nothing.
- `tool_profile`: Name of the tool profile the task's built-in toolset is cut down to — a key of :data:`kiss.agents.sorcar.sorcar_agent.TOOL_PROFILES` (the composites ``"full"``, ``"review"``, ``"assistant"``, ``"bash"`` or the groups ``"shell"``, ``"edit"``, ``"browser"``, ``"memory"``, ``"agents"``, ``"mcp"``, ``"skills"``, ``"user"``, ``"decide"``, ``"control"``), or several keys joined with ``+`` for the union of their tools (``"shell+edit+memory"``); ``bash`` is the single-command runner of the bundled ``/sh`` agent: ``Bash`` and ``finish`` only; ``none`` keeps no built-in tool at all (``finish`` plus what the SEA's ``tools()`` returns, the bundled ``/ask`` agent).  Empty (the default) keeps the daemon's usual choice (the full toolset). An unknown name stops the task with a diagnostic error.
- `docker_image`: Run the task's file and shell tools (``Bash``, ``run_commands_parallel``, ``Read``, ``Edit``, ``Write``) inside a Docker container instead of on the daemon's host. An image name (``"python:3.12"``) starts a fresh container that is removed when the task ends; ``container:<name-or-id>`` attaches to a container the caller already runs and leaves it running.  ``run_parallel`` sub-agents share the task's container.  ``bash_job`` and persistent memory are unavailable in a Docker run.  Empty (default) runs the tools on the host.
- `isolated_repos`: Repository root -> worktree directory of the calling agent's git worktrees (its ``isolated_repos()``). The task never creates a worktree for one of these repositories: it edits the caller's worktree, which the caller merges.  Carried on the wire because a caller run outside the daemon (the CLI) has no registered state for the daemon to read it from.
- `inherit_tools`: Whether the task also gets the extra tools of the task *parent_task_id* names — the tool callables that parent's SEA added through ``tools()`` (and those the parent inherited itself), resolved on the daemon from the running parent (a callable cannot travel the wire).  They are added to the task's built-in toolset before the task's own SEA's ``tools()`` sees it, skipping names the task already has; a SEA on the ``none`` tool profile keeps exactly its own set. ``run_agent`` sets this for the sub-tasks it dispatches in path mode, so a sub-task that inherits the caller's system prompt also has the tools that prompt refers to.  ``False`` (default) adds nothing; ignored without *parent_task_id*.
- `workspace`: Workspace/account identifier for multi-account channels.  A channel SEA's run (``channel: True``) holds it (``KISS_CHANNEL_WORKSPACE``) for its whole lifetime, so its channel tools load that account's credentials; empty means ``"default"``.  Ignored by every other run.
- `provenance`: Where the command's values come from, ``{setting key: "explicit" | "inherited"}`` (see :mod:`kiss.agents.sorcar.run_config`): a field the caller was given explicitly, or one it filled from the agent calling it.  Recorded in the task's ``task_settings`` event (``inherited``), so the result's ``ran:`` line and the persisted history show which values the sub-task took over. ``None`` (default): every value is a persisted setting or the daemon's default.
- `timeout`: Maximum seconds to wait for the task to finish; ``None`` waits indefinitely.  With *stop_on_timeout* it is also sent to the daemon (wire field ``timeout``), which records it in the task's ``task_settings`` event.
- `stop_on_timeout`: Whether a *timeout* expiry also STOPS the task.  ``False`` (the default) keeps the documented timeout contract — the caller stops waiting, the task keeps running.  With ``True`` the client sends the daemon a ``stop`` for the task and keeps reading until the task's terminal status confirms it is dead (waiting up to :data:`_STOP_CONFIRM_GRACE_SECONDS`; on a wedged daemon :class:`StopUnconfirmedTimeoutError` is raised instead, the stop then staying best-effort) before raising the ``TimeoutError``. ``True`` is for callers that must not let the task outlive the wait (the ``/ask`` side channel, ``commands.py``).  The ``run_agent`` dispatch does not use it: its ``timeout`` bounds the call only, and its sub-task is stopped through *cancel* (an ``agent_job`` kill, or the calling run's end). When the task finished ON ITS OWN — a SUCCESSFUL terminal ``result`` AND the terminal status raced the stop onto the wire — the completed :class:`TaskResult` is returned instead of a ``TimeoutError`` that would discard the finished work (only natural completions carry ``success: true``; every daemon stop/cancel/failure path broadcasts ``success: false``).  A successful result WITHOUT the terminal status never settles the wait: the daemon's persistence / worktree cleanup still run after the result is emitted, so only the terminal status proves the task is dead, and the grace expiring with just the result in hand raises :class:`StopUnconfirmedTimeoutError` all the same.
- `record_timeout`: A bound to send as the wire field ``timeout`` (recorded in the task's ``task_settings`` and checked against a SEA's locked ``timeout``) when this wait itself has none: ``run_agent`` waits here without a deadline on a job thread and bounds the call by joining that thread, so it passes the call's bound through this.  ``None`` sends *timeout* when *stop_on_timeout*, else nothing.
- `endpoint_file`: Daemon endpoint file override; empty or ``None`` means :func:`local_endpoint.default_endpoint_path` (``$KISS_SORCAR_LOCAL`` or ``$KISS_HOME/sorcar-local.json``).
- `cancel`: An event the caller may set from another thread to stop the task (``agent_job(..., "kill")``): the daemon is sent a ``stop`` and the wait continues until the task's terminal status confirms it is dead (or the confirmation grace expires), then :class:`CancelledError` is raised with ``confirmed`` set accordingly.  ``None`` (the default) waits for the task or the timeout.
- `running`: An event set when the task's initial ``status running=true`` arrives — the moment its tab exists on every client.  Not set by a wait that ends without one: the ``run_agent`` job thread sets it after recording the dispatch's outcome, so a ``wait="false"`` call woken by it either has a tab to report or the finished result.
- `machine`: The name of a registered remote machine (:func:`kiss.agents.sorcar.machines.load_machines`) the task executes on: the local daemon forwards the ``run`` to that machine's daemon and relays its frames back (:mod:`kiss.server.remote_tabs`), so this wait is the same. *work_dir* and *sea_path* are then paths on that machine (*sea_path* is still checked to exist here).  Empty (the default) runs the task on the local daemon.
- `machine_id`: The key, or the address, of the machine the caller means by *machine*: the run is refused when the name is another machine's by the time the daemon binds the tab.
- `sea_command`: The name of a registered command: the executing daemon runs its own copy of that command's SEA (the wire field ``seaCommand``, resolved by the daemon's SEA pipeline; an unknown name fails the run).  How a run on a *machine* names a SEA that machine has under its own paths; it replaces *sea_path*.  Empty (the default) sends *sea_path*.
- `attachments`: Files sent with the prompt (an image or PDF the user attached), each ``{"mimeType", "data"}`` with base64 *data* — the webapp's ``submit`` wire shape.
- `budget_cap`: The bound a ``run_agent`` dispatch puts on the task's budget (:func:`run_command`); ``None`` for none.
- `model_owns_endpoint`: A ``run_agent`` dispatch's word on whose endpoint the *model_config* it inherited names (:func:`run_command`); ``None`` for none.
- `reconnect_seconds`: How long, in seconds, to keep reconnecting when the daemon connection closes while the task runs (after its ``status running=true``, with no stop pending). The client reconnects to the same endpoint with exponential backoff (at once, then 1 s, 2 s, 4 s, ... up to 30 s between attempts), re-attaches to its tab and has the daemon replay the tab's events, so a ``result`` or terminal status published while it was away is still delivered and the wait goes on as if nothing had happened (``TaskResult.reconnects`` counts the reconnects).  Spend is not double counted: the replayed transcript restarts the totals.  A stop (*stop_on_timeout*, *cancel*) that cannot be written on a broken connection is sent after one such reconnect too.  The window opens at the first drop and closes once the daemon has replayed the run; a connection that dies before that is one more attempt within it, and one that stays silent spends it too.  A *timeout* that expires while the client is still trying ends the wait on time, as it would on a live connection (the attempts stop; with *stop_on_timeout* the stop is still sent after one reconnect, as above).  When the run is not resumed within the window (no connection, or no replay on the one established), :class:`ConnectionLostError` is raised with the spend seen so far.  A run the daemon has not named yet (no chat or task id was announced, so there is nothing to re-attach to) is not resumed either.  ``0`` keeps the pre-reconnect behaviour: the first close raises :class:`ConnectionLostError` at once.
- **Returns:** A :class:`TaskResult` with the result text, success flag, cost (USD), total tokens, step count, chat id, and task id of the task.  ``chat_id`` is the daemon chat session id and ``task_id`` the persisted ``task_history`` row id — both usable later to look up or resume the run in the daemon's history.

---
