# Slash Commands for Sorcar Extension Agents

> Every Sorcar Extension Agent (SEA) is a folder `xxx/` that holds the script `xxx_sea.py` plus the helper modules and data files the agent needs. Every such folder the `kiss-web` daemon can see becomes a chat command `/xxx`, named after the folder. The bundled channel agents (`/slack`, `/gmail`, `/github`, ...) are registered automatically; you add your own by listing the parent folders in `$KISS_HOME/SEAS.md`. `/xxx help` prints the SEA's one-sentence `description()`. This page describes the layout and what happens between typing `/xxx` and the SEA running, so you can plug in your own agents without reading the source.

## What a slash command does

Typing this in the chat box of the web app:

```
/slack tell #eng that the deploy is done
```

runs the `slack/slack_sea.py` agent directly, in the tab's own run, on the task "tell #eng that the deploy is done": the daemon makes that file the run's SEA and your text its prompt, so the SEA's `settings()`, system prompt and tools apply to the very session you are looking at. There is no relay turn in which a model is told to call `run_agent`, no nested sub-agent tab, and no chance for the model to pick a different agent or explore the code first. A slash command is therefore the predictable way to invoke a specific SEA; from inside a running task, `run_agent(agent="slack", task="...")` dispatches the same SEA as a sub-task.

Any file that is a valid SEA works: a bundled channel agent, or a file of your own that defines one class deriving from `kiss.agents.seas.base.base_sea.BaseSea`, whose `description()`, `settings(settings)`, `prompt(task)`, `system_prompt(system_prompt)`, `tools(tools)`, `tool_call_hook(name, args)` and `llm_call_hook(new_messages)` methods configure the run. `prompt(task)` receives the text after the command and returns the prompt body; a SEA builds on another by deriving from its class (`class MySea(sea_class("sh"))`, or import the bundled class), and the model picked on the tab (`bestrouter`, `autorouter`) is applied before the SEA of every run there. The SEA file format is described in [Client Interfaces: Sorcar Extension Agents](cli.md#sorcar-extension-agents-seas).

## Where commands come from

The daemon builds the command list from three sources:

1. **Bundled channel agents** in `src/kiss/agents/third_party_agents/` of the installed package. These always win a name clash.
2. **Bundled Sorcar-extending agents** in `src/kiss/agents/seas/` of the installed package: `/sh`, `/ask`, `/merge`, `/write_paper`, `/review_paper`, `/remember`, `/forget`, `/task_update`, `/rsi7d` and the rest of the [bundled commands table](#bundled-commands) below, which is generated from each SEA's `description()`. Any `SEAS.md` folder may shadow these.
3. **Your folders** listed in `$KISS_HOME/SEAS.md` (`$KISS_HOME` is the Sorcar home: `~/.kiss` for the stock brand, `~/.s10s` once Seamless Loop is installed, or the `KISS_HOME` environment variable).

The command name is the SEA's folder name: `deploy/deploy_sea.py` is `/deploy`, `pr-review/pr-review_sea.py` is `/pr-review`. A folder is registered only when it directly contains a regular file named `<folder>_sea.py` and the folder name uses ASCII letters, digits, `_`, or `-` only. `release.notes/` (a dot) or `my agent/` (a space) is skipped silently because the command could not be typed, and so is a folder whose script has another name (`deploy/main_sea.py`). A leading underscore is allowed: `_scratch/_scratch_sea.py` is `/_scratch`. A loose `xxx_sea.py` placed directly in a listed folder is not a command: every SEA needs its own folder, which is also where its helper modules, prompts and data files live.

## SEAS.md syntax

`$KISS_HOME/SEAS.md` is a plain text file with one folder per line. Despite the `.md` suffix, it is not rendered Markdown; the rules are:

| Rule | Example |
| --- | --- |
| One folder path per line | `/opt/team-agents` |
| Blank lines are ignored | |
| A line starting with `#` is a comment | `# personal agents` |
| ` #` (a space, then `#`) starts an inline comment | `~/my-seas   # personal` |
| `~` and `$VARIABLE` are expanded | `$WORK/agents` |
| A relative path is resolved against your home directory, not the current project | `my-seas` means `~/my-seas` |
| Spaces inside a path work verbatim; no quoting or escaping | `/Users/alice/team seas` |
| Missing or unreadable folders are skipped | `/does/not/exist` has no effect |

Do not shell-quote paths. `"~/my seas"` would look for a folder whose name starts with a literal quote. Backslashes are kept as typed, so Windows paths such as `C:\Users\alice\seas` need no escaping.

A complete example:

```
# $KISS_HOME/SEAS.md
~/my-seas              # personal agents
$WORK/agents           # agents shared by the team
/opt/agents/experimental
```

### Precedence when two folders define the same name

Later lines override earlier ones: the folder at the bottom of `SEAS.md` beats the folder at the top. The bundled `third_party_agents/` folder beats every `SEAS.md` folder, and every `SEAS.md` folder beats the bundled `seas/` folder (the Sorcar-extending agents such as `/merge`, `/sh` and `/task_update`). In the example above, if `~/my-seas` and `/opt/agents/experimental` both contain `deploy/deploy_sea.py`, `/deploy` runs the experimental one; if either contains `slack/slack_sea.py`, `/slack` still runs the bundled Slack agent; if either contains `merge/merge_sea.py`, `/merge` runs your copy instead of the bundled one.

### Changes take effect while the daemon runs

The daemon rescans `SEAS.md` and every listed folder every 2 seconds. Adding a line, dropping a new `xxx/xxx_sea.py` into a listed folder, or deleting one updates the command list without a restart, and every open chat receives the new list, so the autocomplete popup updates too. A command that has just appeared is also resolved on first use even if the scan has not run yet.

## The slash-command flow

```
  you type "/deploy ship v2.3" and press Enter
        |
        v
  chat client (web app)
    - shows a "Commands" popup while you type the command word
    - submits the prompt unchanged
        |
        v
  kiss-web daemon
    - prompt starts with "/deploy" and "deploy" is registered?
        |                       |
        | yes                   | no  -> handled as an ordinary prompt
        v
    - the tab's run becomes an SEA run:
        SEA = /abs/path/to/deploy/deploy_sea.py
        prompt       = ship v2.3
        |
        v
  daemon executes deploy_sea.py, instantiates its BaseSea subclass,
  applies its settings(), prompt(), system_prompt() and tools() to
  this run, and the model works on "ship v2.3"
        |
        v
  the result is the task result in your tab
```

Details worth knowing:

- **Autocomplete.** As soon as the first character in the box is `/`, a popup lists the matching commands (substring match, case-insensitive). Pick one with the mouse, or move with the arrow keys and press Tab or Enter; the client inserts `/name ` with a trailing space and closes the popup. Once you type a space after the command word, the popup hides and normal `@file` mentions and ghost-text suggestions resume.
- **Only at position 0.** The command must be the first character of the prompt with no leading whitespace or blank line. `/deploy` on a later line of a multi-line prompt is ordinary text.
- **Exact word match.** `/deployx ship` looks up a command named `deployx`; it does not match `/deploy`.
- **Text is required, unless the SEA has a default task.** A `/name` that is not registered is not a command: it is sent to the model as a normal prompt and answered like any other question. `/deploy` alone runs the SEA only when its `prompt()` turns the empty task into text (a default task, as the bundled `/sync` has: `/sync` alone commits the checkout's uncommitted changes, fetches `origin/main`, merges and pushes); a SEA that passes the empty task through, like the stock `BaseSea`, has nothing to run, so the bare command is an ordinary prompt too. Write such a `prompt()` to append its default text to the task rather than replace an empty task with it, so a caller that prefixes text of its own (a cron job's preamble) keeps the default.
- **`/deploy help` shows the description.** One of the two reserved sub-tasks (any letter case, nothing after it): the daemon does not run the SEA or call a model; it loads the class in `deploy_sea.py`, calls its `description()` and posts the returned sentence as the task result. A SEA whose `description()` does not return a non-empty string gets a diagnostic instead.
- **`/deploy check` shows what a run would use.** The other reserved sub-task loads the class without running a task and posts: the classes of its inheritance chain, the effective settings after the base classes' defaults, the model a run takes, the names of the tools `tools()` adds, which methods are defined, and the prompt `prompt(task)` yields for a sample task (`{task_id}` shown as `<task id>`). A broken script yields the first error in the words the daemon would use, so a settings typo is found before the first run.
- **`<task>` blocks stay intact.** A prompt such as `/deploy <task>build</task><task>publish</task>` reaches the SEA as one sub-task with the tags in place; the daemon does not split it into two Sorcar tasks.
- **History keeps what you typed.** The task panel, the task list and the chat history record `/deploy ship v2.3`; the model sees `ship v2.3` as its task.
- **Where the run happens.** The SEA runs in the tab's working directory with the tab's settings (model, worktree, auto-commit, ...) unless its own class says otherwise: `/sh` derives from `WorkerSea` and declares `{"tool_profile": "bash", "locked": ["tool_profile"]}`, so it runs with the Bash tool alone, directly on the checkout, without a worktree or auto-commit. A tab passes nothing explicitly, so for every run setting the SEA's `settings()` apply over the tab's values (see the precedence rule below).
- **How long it may run.** A slash-command run is the tab's own task and runs as long as any chat task would. The `timeout` setting matters when another task dispatches the SEA through `run_agent` or `run_parallel`: the call waits that many seconds (`/write_paper` 6 h, `/review_paper` 2 h, `/revise_and_review_paper` 24 h, `/write` 1 h), else 3600 seconds; when that bound expires the sub-task is not stopped — it keeps running as an `agent_job` and the call returns its job id (`agent_job(id, "wait")` collects the result; a job still running when the calling task ends is killed). An explicit `timeout` argument to `run_agent` or `run_parallel` overrides both.

## Running a command's SEA from another task

A running task reaches the same SEAs through its `run_agent` tool: `run_agent(agent="sh", task="git status --short")` runs the `/sh` SEA as a sub-task (own tab, own history row, result returned as YAML). `agent` is resolved by three rules: empty or a generic label such as `"general"` or `"assistant"` runs a plain Sorcar sub-agent (`"reviewer"` is refused: a reviewer is a plain sub-agent with `tool_profile="review"`); a path (a `.py` suffix or a path separator) runs that script; a registered command name runs that command's SEA (`"write_paper"`, `"sh"`, a channel such as `"slack"`, `"cron"`, a `SEAS.md` folder; case, spaces, hyphens and underscores are ignored). Anything else is an error naming the closest command. The arguments are the same for `run_agent(task, agent, model, tool_profile, max_budget, timeout, options)` and `run_parallel(tasks, agent, model, tool_profile, max_budget, timeout, options)`, which is `run_agent` once per task: every child is a daemon sub-task in its own tab, and the one `timeout` is how long the call blocks before returning the job ids of the children still running; `options` is a JSON object in the SEA settings vocabulary (`work_dir`, `workspace` for a multi-account channel, `add_to_prompt`, `add_to_system_prompt`, `inherit`, the booleans, ...) such as `{"use_web_tools": false}`. `run_agent(..., wait="false")` returns a job id at once instead of blocking; `agent_job(job_id, "wait" | "tail" | "kill")` then returns the result, reports the status or stops the sub-task.

A SEA runs in one of three ways; the table says what differs:

| | `/<name> task` in a tab | `run_agent(agent=<name>)` | `run_parallel(agent=<name>)` |
|---|---|---|---|
| Where | the tab's own run | a daemon sub-task with its own tab | one daemon sub-task with its own tab per task |
| Settings honoured | all but `timeout` | all | all |
| Inherits from the caller | nothing (the tab's settings apply) | model, budget share, chat, prompt suffixes, tools, container — unless the SEA is a channel or the call passes `inherit: false` | the same; the budget is shared among the children and the caller |
| `timeout` | none | argument, else the setting, else 3600 s: how long the call blocks, never a stop | the same, once for the whole call |
| channels (`ChannelSea`) | allowed | allowed | allowed |

The sub-task's settings follow one rule, generated here from `sea_settings.PRECEDENCE_RULE`:

<!-- sea-docs: precedence -->
> For every setting of a sub-task: what the call passes explicitly (a `run_agent` / `run_parallel` argument or `options` key) wins, then the SEA's `settings()`, then what the calling task passes on (and, for `/<name>`, the chat panel's persisted settings), then the user's defaults. A SEA may list keys in `locked`: a call that passes a different value for a locked key is refused with an error, never silently overruled.
>
> For example, `/sh` declares `{"tool_profile": "bash", "locked": ["tool_profile"]}`, so `run_agent(agent="sh", task=..., tool_profile="review")` is refused with `Error: sh: the script locks tool_profile='bash' (asked for 'review')`, while `run_agent(agent="sh", task=..., model="gpt-5")` runs it with that model: `model` is not locked, so the explicit argument wins.
<!-- /sea-docs -->

The example is generated from the bundled `/sh` by `sea docs`, and `sea lint` checks every sentence of the form "/name declares {...}" in these pages against the script's `settings()`. A `/<name> task` run in a tab passes nothing explicitly, so there the SEA's settings apply over the tab's. See [Client Interfaces: Dispatching SEAs from a task](cli.md#dispatching-seas-from-a-task-with-run_agent-and-run_parallel).

Every `run_agent` and `run_parallel` result starts with what the sub-task actually ran with, so the calling model does not have to guess:

```yaml
ran: sh model=gpt-5 tools=bash budget=$1.00 timeout=3600s inherited=model,chat_id,max_budget pinned=use_worktree(True->False)
success: true
summary: ...
```

`inherited` lists the settings the sub-task took over from the calling task; `pinned` lists each inherited or default value the SEA's `settings()` replaced, as `key(before->pinned)` (here `/sh` ran without a worktree from a task that uses one). An explicit argument never appears under `pinned`: it either won or the call was refused. A plain sub-agent whose worktree default the pre-run classifier dropped (a non-development task) ends with `classified=use_worktree(True->False)`; an explicit `use_worktree` option is never dropped. `tools=review(inferred)` says nobody named the profile: the sub-agent is a reviewer (a child of one, or one whose task reads as a review and asks for no changes) and got the read-only toolset. A SEA reached by its path that is also a registered command ends the line with `(also agent="name")`, the shorter spelling for the next call. The same record is persisted in the sub-task's `task_settings` event (keys `sea`, `channel`, `tool_profile`, `tool_profile_inferred`, `timeout`, `inherited`, `pinned`, `classified` next to `model`, `work_dir` and `max_budget`), which the task panel shows and `rsi7d` mines.

## The settings vocabulary

The tables below are generated from the code by `uv run sea docs` (`uv run check` keeps them current), so they are the normative list: a key that is not here is an error. `settings()` returns a dict of these keys; `run_agent` / `run_parallel` `options` take the same keys (less the ones a sub-task cannot take as data, plus the call-only `inherit`, `workspace`, `add_to_prompt` and `add_to_system_prompt`).

### `settings()` keys

<!-- sea-docs: settings -->
| Key | Type | `run` wire field | Meaning |
|---|---|---|---|
| `work_dir` | `str` | `workDir` | The directory the run works in; default: the calling task's or the tab's. A relative path is a path under the calling task's directory (the tab's for `/<name>`), in a SEA's settings and in a call's `work_dir` option alike. |
| `model` | `str` | `model` | The LLM model, a catalogue name or a model-picker SEA; default: the caller's (`""`, like `None`, is no override — true of every string key). |
| `chat_id` | `str` | `chatId` | The chat the run's events go to; default under `run_agent`: the calling task's chat, or a new chat when nothing is inherited (a channel, an `inherit: false` call); a `/<name>` run keeps the tab's chat. |
| `max_budget` | `int \| float` | `maxBudget` | USD budget of the run, a finite number; default: the caller's share or the daemon's default. |
| `model_config` | `dict` | `modelConfig` | Model configuration dict passed to the LLM (temperature, ...). `base_url` (with `api_key`) routes every model call of the run, in a tab and headless alike, to that OpenAI-compatible endpoint (a proxy the SEA starts, say); `model` must still name a catalogued model so the calls are priced. `plain_io: true` leaves the framework's own additions out of what the model reads: the system prompt is the SEA's `system_prompt` return alone (no `# Restricted tool profile` or `# Web tools are off` note, no `# MOST IMPORTANT INSTRUCTIONS`, `# Task Settings` or `AGENTS.md` trailer; the memory protocol stays while the run has the memory tools, and a CLI-backed model's text tool catalog stays) and tool results carry no usage line (`Steps: ..., Context: ...`). Replaces the caller's `model_config` whole, except that a dict of such framework flags alone is added to the configuration that applies anyway (a settings-panel endpoint stays). |
| `use_web_tools` | `bool` | `useWebTools` | Give the run the browser tools (daemon default: on). |
| `auto_classify` | `bool` | `classifyTasks` | Let the pre-run classifier decide whether the task is simple (lite prompt) (daemon default: the persisted setting). |
| `use_memory` | `bool` | `useMemory` | Give the run the `memory_*` tools (daemon default: the persisted setting). |
| `compaction` | `bool` | `compaction` | Let the run compact its context: old, large tool outputs and arguments become short stubs once the context grows large (default: on). `false` turns it off for the run; the daemon's global Compaction setting (the settings panel's checkbox) off turns it off for every run, whatever a SEA or a call passes. |
| `tool_profile` | `str` | `toolProfile` | The run's toolset: `review`, `bash`, `shell+edit`, ... (default: the full toolset). |
| `docker_image` | `str` | `dockerImage` | Run inside this Docker image (default: the host). |
| `timeout` | `int \| float` | — | Seconds a `run_agent` / `run_parallel` call blocks for the run: the call's `timeout` argument wins, then this setting, then 3600. When it expires the run is not stopped: it keeps going as an `agent_job` and the call returns its job id (a job still running when the calling task ends is killed). Ignored by `/<name>`. |
| `locked` | `list` | — | Keys an explicit `run_agent` / `run_parallel` argument or option may not change: a differing value is an error. |
| `hidden` | `bool` | — | `True`: the script is no `/command` and no `run_agent` agent name (loadable by path and as a base class only). It must be the literal `True` in the class's `settings()` because the command registry reads it from the source without running the script (a computed value is ignored). |
<!-- /sea-docs -->

### Base classes

The base class says what the run is; `WorkerSea` and `ChannelSea` lay a dict of defaults under the subclass's explicit keys.

<!-- sea-docs: bases -->
| Base class | Lays | Use |
|---|---|---|
| `BaseSea` | nothing | The default: an ordinary Sorcar session with the caller's or the user's settings (`/write`, `/write_paper`, `bestrouter`). |
| `WorkerSea` | `auto_classify=False`, `use_web_tools=False`, `use_memory=False` | A focused tool-bound run on the caller's tree as it is: lays the worker defaults (no classifier, no browser, no memory) under the SEA's own keys and drops the `create_worktree` / `commit_and_merge` tools (`/sh`, `/ask`, `/merge`, `/remember`, `/forget`, `/task_update`). |
| `ChannelSea` | `auto_classify=False`, `use_web_tools=False`, `use_memory=False`, `work_dir='<home>/channel_work'` | A worker that serves an external service (Slack, email, cron), not the caller's project; every behaviour this adds is listed in the channel table. The command registry reads the base name from the source, so a channel derives from `ChannelSea` by that name. |
<!-- /sea-docs -->

### Channels

A SEA that serves an external service (Slack, email, cron) derives from `ChannelSea`, by that name; every bundled channel is `class XSea(ChannelSea)` with no `settings()` method, and cron is `CronAgentSea(ChannelSea)` with `work_dir: cron_work_dir()`. The base class is the one thing with behaviour beyond a value passed through; every behaviour:

<!-- sea-docs: channel -->
| Behaviour | What deriving from `ChannelSea` does |
|---|---|
| worker | It is a `WorkerSea`, and the worker keys are locked, so no call may give it the classifier, the browser or memory (`resolve_settings`). |
| scratch directory | It runs in the shared `<home>/channel_work` scratch directory unless its own `work_dir` says otherwise (`/cron` runs in `<home>/cron/work`); `work_dir` is locked, so it never works in the caller's project (`resolve_settings`); a cron prompt job that runs a channel command (`/slack ...`) therefore passes no `work_dir` option unless the job names a directory of its own (`cron_agent`: the scratch directory is already the dispatch's default, and an explicit value would be refused by the lock). |
| no inheritance | Its `run_agent` dispatch takes nothing from the calling task: not the chat, model, budget share, container or exec bridge, or prompt suffixes; the `inherit: true` option is refused (`agent_dispatch`). |
| workspace | It holds its channel workspace — the `run_agent` option `workspace`, default `default`, the account its tools load credentials for — from before its `tools()` run until the run ends; `workspace` is refused for any other SEA (`sea_apply.channel_workspace`, `agent_dispatch`). |
| preamble | The channel preamble is appended to its system prompt before its own `system_prompt()` runs (`sea_apply.CHANNEL_PREAMBLE`). |
| listed as a channel | A third-party SEA folder whose class derives from `ChannelSea` by that name is a channel agent: `run_agent(agent="<folder>")` finds it by name and the `run_agent` tool's description lists it among the installed channels (`agent_dispatch.available_channels`, `declares_channel`). |
<!-- /sea-docs -->

### `options` keys of `run_agent` and `run_parallel`

<!-- sea-docs: options -->
| Option | Type | Meaning |
|---|---|---|
| `work_dir` | `str` | The directory the sub-task works in; a relative path is a path under the calling task's directory, as a SEA's own `work_dir` setting is. |
| `chat_id` | `str` | The chat the run's events go to; default under `run_agent`: the calling task's chat, or a new chat when nothing is inherited (a channel, an `inherit: false` call); a `/<name>` run keeps the tab's chat. |
| `model_config` | `dict` | Model configuration dict passed to the LLM (temperature, ...). `base_url` (with `api_key`) routes every model call of the run, in a tab and headless alike, to that OpenAI-compatible endpoint (a proxy the SEA starts, say); `model` must still name a catalogued model so the calls are priced. `plain_io: true` leaves the framework's own additions out of what the model reads: the system prompt is the SEA's `system_prompt` return alone (no `# Restricted tool profile` or `# Web tools are off` note, no `# MOST IMPORTANT INSTRUCTIONS`, `# Task Settings` or `AGENTS.md` trailer; the memory protocol stays while the run has the memory tools, and a CLI-backed model's text tool catalog stays) and tool results carry no usage line (`Steps: ..., Context: ...`). Replaces the caller's `model_config` whole, except that a dict of such framework flags alone is added to the configuration that applies anyway (a settings-panel endpoint stays). |
| `use_web_tools` | `bool` | Give the run the browser tools (daemon default: on). |
| `auto_classify` | `bool` | Let the pre-run classifier decide whether the task is simple (lite prompt) (daemon default: the persisted setting). |
| `use_memory` | `bool` | Give the run the `memory_*` tools (daemon default: the persisted setting). |
| `compaction` | `bool` | Let the run compact its context: old, large tool outputs and arguments become short stubs once the context grows large (default: on). `false` turns it off for the run; the daemon's global Compaction setting (the settings panel's checkbox) off turns it off for every run, whatever a SEA or a call passes. |
| `docker_image` | `str` | Run inside this Docker image (default: the host). |
| `inherit` | `bool` | `false`: the sub-task takes nothing from the calling task (no model, chat, prompt suffixes, tools or container; its budget is the daemon default); default `true`. A channel never inherits, so `true` is refused there. |
| `workspace` | `str` | The account a channel's run holds (its channel workspace); refused for any SEA that is not a channel. |
| `add_to_prompt` | `str` | Text appended to the task after the SEA's `prompt(task)`. |
| `add_to_system_prompt` | `str` | Text appended to the system prompt before the SEA's `system_prompt(system_prompt)` sees it. |
<!-- /sea-docs -->

## Add your own command in three steps

1. Create a parent folder, a folder named after the command, and the SEA file inside it. The file defines one class deriving from `BaseSea`; a command's class must define `description()`, one sentence that says what it does and how to use it (this is what `/standup help` prints). The smallest useful SEA adds to the system prompt; everything else keeps the daemon's defaults:

   ```python
   # ~/my-seas/standup/standup_sea.py
   from kiss.agents.seas.base.base_sea import BaseSea


   class StandupSea(BaseSea):
       def description(self) -> str:
           return (
               "Turns your text into a three-bullet daily stand-up note "
               "(done, next, blocked); use it as /standup <what happened>."
           )

       def system_prompt(self, system_prompt: str) -> str:
           return system_prompt + (
               "\n\nYou write terse daily stand-up notes from the user's text. "
               "Three bullets: done, next, blocked. No preamble."
           )
   ```

   Helper modules, prompt files and data the SEA needs go into the same `standup/` folder. To change how the run is configured, add a `settings(self, settings)` method returning `settings | {...}` with any of the per-run settings listed in [Client Interfaces](cli.md#sorcar-extension-agents-seas) (`model`, `max_budget`, `tool_profile`, `timeout`, ...), for example `{"tool_profile": "bash", "locked": ["tool_profile"]}` (what `/sh` declares) or `{"timeout": 3600}` (`/write`). What the SEA *is* is its base class: `BaseSea` is an ordinary session; `WorkerSea` lays the worker defaults under your keys (worktree, auto-commit, classifier, browser and memory off); `ChannelSea` is a worker that serves an external service: it runs in `$KISS_HOME/channel_work`, holds its channel workspace, gets the channel preamble and never inherits from a calling task (the channel table below lists every behaviour). `settings()` is data; text and code come from the other methods: `system_prompt(system_prompt)` (return the argument plus your text to append, anything else to replace), `prompt(task)` (its result may contain `{task_id}`, replaced by the calling task's id), `tools(tools)` and the two call hooks. For a SEA that carries its own tools, return `tools + [your callables]` from `tools()`; with `"tool_profile": "none"` in `settings()` the method receives `[]` and what it returns plus `finish` is the agent's whole toolset (what `/ask` does). To build on another SEA, derive from its class (`class MySea(sea_class("sh"))`, with `sea_class` from `kiss.agents.sorcar.sea_commands`, or import the bundled class); the launcher runs the base's methods first, so do not call `super()`. The bundled channel agents are a good template (see [`src/kiss/agents/third_party_agents/`](https://github.com/ksenxx/kiss_ai/tree/main/src/kiss/agents/third_party_agents), one folder per agent).

2. Register the folder:

   ```bash
   echo '~/my-seas' >> $KISS_HOME/SEAS.md
   ```

3. Within two seconds, type `/st` in the chat box: the popup offers `/standup`. Send `/standup help` to see the description you wrote, then `/standup finished the docs page, next is the release, blocked on review` and the note comes back in the chat.

If the command does not appear, check that the script is `<folder>/<folder>_sea.py` (`standup/standup_sea.py`, not `standup_sea.py` at the top of `~/my-seas`), that the folder name uses only `A-Z a-z 0-9 _ -`, and that the folder line in `SEAS.md` resolves to the folder you expect (remember that relative paths are anchored at `~`, not at the project). A broken SEA (import error, no or several `BaseSea` subclasses, `settings()` or another method raising, wrong return type, unknown, renamed or removed settings key) is still listed as a command; the failure surfaces as a diagnostic in the task result when you run it.

## Bundled commands

Every command the package ships, with the first sentence of its `description()` (what `/<name> help` prints). Commands in your `SEAS.md` folders are added to this list on your machine.

<!-- sea-docs: commands -->
| Command | Script | Description |
|---|---|---|
| `/a2a` | `agents/third_party_agents/a2a/a2a_sea.py` | Speaks the Agent-to-Agent (A2A) protocol: discovers a peer agent's card and calls it over JSON-RPC 2.0 (`message/send` / `tasks/get`), and serves this agent's own card and inbound `message/send` requests from an embedded HTTP server; use it as `run_agent(agent="a2a", task="Discover the agent at http://host:port and greet it")` or through the `kiss-a2a` CLI. |
| `/ask` | `agents/seas/ask/ask_sea.py` | Answers a question about the currently running task in two or three plain sentences, from its status, progress log and latest transcript entries, without editing files, running commands or using the internet; type `/ask <question>` into the task's chat tab. |
| `/autorouter` | `agents/seas/autorouter/autorouter_sea.py` | Splits a task into units, runs each on the cheapest cost tier (small, medium, frontier) of one candidate list that passes its acceptance check, escalating on failure and logging every decision to ~/.kiss/MODEL_DECISIONS.md; pick `autorouter` in the model picker, use `/autorouter <task>` in the chat, or run_agent(agent="autorouter", task="..."). |
| `/bestrouter` | `agents/seas/bestrouter/bestrouter_sea.py` | Answers simple questions on claude-opus-5-5-medium, writes on gemini-4-neon-high, runs every other task on claude-fable-5-2-xhigh and has gpt-6-astra-high review and debug the result read-only through a non-blocking run_agent on at most 75% of the task budget; pick `bestrouter` in the model picker, use `/bestrouter <task>` in the chat, or run_agent(agent="bestrouter", task="..."). |
| `/bluebubbles` | `agents/third_party_agents/bluebubbles/bluebubbles_sea.py` | Reads and sends iMessages through a BlueBubbles server running on a local Mac (macOS only; server URL and password in ~/.kiss/third_party_agents/bluebubbles/config.json); use it with `run_agent(agent="bluebubbles", task=...)` or the `kiss-bluebubbles -t "<task>"` CLI (`kiss-bluebubbles --channel <chat guid>` polls a chat and answers new messages). |
| `/brautorouter` | `agents/seas/brautorouter/brautorouter_sea.py` | Splits a task into units, runs each on the cheapest cost tier (small, medium, frontier) of one Amazon Bedrock candidate list that passes its acceptance check, escalating on failure and logging every decision to ~/.kiss/MODEL_DECISIONS.md; pick `brautorouter` in the model picker, use `/brautorouter <task>` in the chat, or run_agent(agent="brautorouter", task="..."). |
| `/brave` | `agents/third_party_agents/brave/brave_sea.py` | Runs web, news, image and video searches through the Brave Search REST API with a stored subscription token; use it with `run_agent(agent="brave", task="Find recent news about quantum computing")` or the `kiss-brave -t '<task>'` CLI (outbound-only, no --channel poll mode). |
| `/brbestrouter` | `agents/seas/brbestrouter/brbestrouter_sea.py` | Answers simple questions on bedrock/global.anthropic.claude-opus-5-5-medium, writes on bedrock/global.anthropic.claude-opus-5-5, runs every other task on bedrock/global.anthropic.claude-fable-5-2 and has bedrock/global.openai.gpt-6.2-astra review and debug the result read-only through a non-blocking run_agent on at most 75% of the task budget (the bestrouter on Amazon Bedrock models only); pick `brbestrouter` in the model picker, use `/brbestrouter <task>` in the chat, or run_agent(agent="brbestrouter", task="..."). |
| `/ccxbestrouter` | `agents/seas/ccxbestrouter/ccxbestrouter_sea.py` | Answers simple questions on cc/claude-opus-5-5-medium, writes on cc/claude-opus-5-5-max, runs every other task on cc/claude-fable-5-2-max and has codex/gpt-6-astra-xhigh review and debug the result read-only through a non-blocking run_agent on at most 75% of the task budget (the bestrouter on Claude Code and Codex models); pick `ccxbestrouter` in the model picker, use `/ccxbestrouter <task>` in the chat, or run_agent(agent="ccxbestrouter", task="..."). |
| `/cron` | `agents/sorcar/cron_agent.py` | Scheduled automations: create, list, pause, resume, remove or run now the cron jobs of this KISS home (a polled messaging gateway is a cron job too). |
| `/devtools` | `agents/seas/devtools/devtools_sea.py` | Drives a web app like a developer in DevTools, verifying every click with evaluate_script, list_console_messages, list_network_requests and wait_for instead of re-reading the accessibility tree blindly, with the browser tools switched on and the user's own Chrome reachable through attach_to_chrome or use_my_chrome; use `/devtools <page or app, what to do or what is broken>` in the chat or run_agent(agent="devtools", task="..."). |
| `/dingtalk` | `agents/third_party_agents/dingtalk/dingtalk_sea.py` | Sends messages to a DingTalk group through a custom-robot webhook and receives messages from an outgoing robot through an embedded HTTP callback server; use it as run_agent(agent="dingtalk", task="...") or the `kiss-dingtalk` CLI (`-t <task>` for one task, `--channel <id>` for a poll tick). |
| `/discord` | `agents/third_party_agents/discord/discord_sea.py` | Channel agent for Discord that signs in with click-Allow OAuth (or a bot token for reading, polling and managing messages), posts to the authorized channel through its webhook and lists servers and channels via the REST API v10; use `run_agent(agent="discord", task=...)` or the `kiss-discord` CLI. |
| `/discover` | `agents/seas/discover/discover_sea.py` | Runs an AI discovery loop with the full toolset: it fixes a dev / held-out split, searches the state of the art, implements and evaluates one idea per round as a git commit, keeps a Pareto frontier of the winners, and stops when a frontier point meets the task's goal and passes the held-out check, or at the budget or round limit (100 rounds by default); give it the work, not a question, with `/discover <what to improve, the metric and the goal>` in the chat or run_agent(agent="discover", task="..."), and a task told to use /discover runs its improvement work through it, calling it again while the goal is unmet (a research-only task still gets measured rounds; one that forbids changing its repository gets them in a lab copy under the scratch dir and the best point back as a patch). |
| `/discover_viz` | `agents/seas/discover_viz/discover_viz_sea.py` | Animates the Pareto frontier of a /discover run from its persisted trajectory: one self-contained HTML page in which the evaluated points appear one by one under their parents, a tooltip shows a point's pareto.md details, and every round says how its idea was picked and whether the point entered the frontier or was discarded; use it as `/discover_viz <task id>` (no id: the newest /discover run) or run_agent(agent="discover_viz", task="<task id>"). |
| `/email` | `agents/third_party_agents/email/email_sea.py` | Reads, lists, marks and sends mail in any IMAP/SMTP mailbox (unread mail over IMAP4_SSL, replies over SMTP, automated senders skipped); use it with `run_agent(agent="email", task="...")` or the `kiss-email -t '...'` CLI, starting with `kiss-email -t 'authenticate'` to store the mailbox credentials. |
| `/feishu` | `agents/third_party_agents/feishu/feishu_sea.py` | Channel agent for Feishu/Lark that authenticates with an app_id/app_secret and can list chats, get chat and user info, and list, send, reply to and delete messages; use run_agent(agent="feishu", task="...") or the `kiss-feishu -t '<task>'` CLI (start with the task `authenticate`). |
| `/firecrawl` | `agents/third_party_agents/firecrawl/firecrawl_sea.py` | Scrapes pages, maps sites, searches the web and manages crawls through the Firecrawl v2 REST API (cloud or self-hosted, authenticated with an API key); use it as `run_agent(agent="firecrawl", task="Scrape https://example.com and summarize it")` or through the `kiss-firecrawl` CLI. |
| `/forget` | `agents/seas/forget/forget_sea.py` | Removes a standing instruction that /remember stored in ~/.kiss/AGENTS.md so later tasks stop following it; use it as `/forget <instruction text>` in the chat or `run_agent(agent="forget", task="<instruction text>")`. |
| `/gcal` | `agents/third_party_agents/gcal/gcal_sea.py` | Lists the signed-in user's Google Calendars and lists, searches, creates, updates and deletes their events through the Calendar REST API (signed in to Google directly); use run_agent(agent="gcal", task="...") or the `kiss-gcal` CLI. |
| `/gdocs` | `agents/third_party_agents/gdocs/gdocs_sea.py` | Creates, reads, edits and lists Google Docs through the Docs and Drive REST APIs with a direct Google sign-in (outbound only, no message polling); use it with `run_agent(agent="gdocs", task=...)` or the `kiss-gdocs -t "<task>"` CLI. |
| `/gdrive` | `agents/third_party_agents/gdrive/gdrive_sea.py` | Lists, searches, reads, uploads, moves and shares files in the user's Google Drive through the Drive v3 REST API with a direct Google sign-in; use it with `run_agent(agent="gdrive", task="Find my spreadsheets modified this week")` or the `kiss-gdrive -t '<task>'` CLI (outbound-only, no --channel poll mode). |
| `/gepa` | `agents/seas/gepa/gepa_sea.py` | Runs GEPA (Genetic-Pareto), the reflective optimizer of the text components of a system (prompts, instructions, code, configuration), with the full toolset, as the loop of the official implementation (gepa-ai/gepa) with a fresh call of its model on the official reflection prompt as the reflection LM: it scores the seed texts on the validation set, then per iteration draws a candidate from the per-example Pareto front, runs it on a minibatch of 3 training examples, has the reflection LM rewrite one component from the outputs and their feedback, keeps the rewrite only when the minibatch total improves and then scores it on the whole validation set, optionally merges two frontier candidates, and stops at the metric-call budget (10 validation passes unless the task names one), reporting the candidate with the best validation average; give it the work with `/gepa <the texts to optimize, the training and validation data, the evaluation command or the metric with its feedback, and the budget>` in the chat or run_agent(agent="gepa", task="..."). |
| `/git_extract_knowledge` | `agents/seas/git_extract_knowledge/git_extract_knowledge_sea.py` | Indexes every tracked file and commit of a git repository into its domain memory (curated Markdown pages plus a full-text block store) and schedules a daily incremental refresh; use `/git_extract_knowledge <repo path or clone URL>`, `/git_extract_knowledge update <repo>`, `/git_extract_knowledge ask <question>` or run_agent(agent="git_extract_knowledge", task=...). |
| `/github` | `agents/third_party_agents/github/github_sea.py` | Works with GitHub repositories, issues, pull requests, commits and files through the GitHub REST API after a device-flow sign-in (outbound only, no message polling); use it as run_agent(agent="github", task="...") or the `kiss-github -t <task>` CLI. |
| `/gmail` | `agents/third_party_agents/gmail/gmail_sea.py` | Channel agent for Gmail that reads, searches, sends, labels and trashes email of the Google account the user signed in to directly (the token stays on this machine); use `run_agent(agent="gmail", task=...)` or the `kiss-gmail` CLI. |
| `/good_morning` | `agents/seas/good_morning/good_morning_sea.py` | Greets you, lists the recommendations the last scheduled /recommendations run stored (never generated on the fly) and asks what you want done today; the default morning cron job runs `/good_morning now` in a new chat. |
| `/googlechat` | `agents/third_party_agents/googlechat/googlechat_sea.py` | Lists, gets and creates Google Chat spaces, lists their members, and reads, posts, edits and deletes messages as the user signed in to Google or as a Chat bot with a service account; use `run_agent(agent="googlechat", task="...")` or the `kiss-gchat -t '...'` CLI. |
| `/gsheets` | `agents/third_party_agents/gsheets/gsheets_sea.py` | Google Sheets agent (signed in to Google directly) that creates and lists spreadsheets, adds sheets, and reads, updates, appends, clears and batch-updates cell ranges; use run_agent(agent="gsheets", task="...") or the `kiss-gsheets -t '<task>'` CLI (outbound-only, no message polling). |
| `/homeassistant` | `agents/third_party_agents/homeassistant/homeassistant_sea.py` | Controls a Home Assistant instance through its REST API with a long-lived access token (reading entity states, calling services and posting persistent notifications); use it as `run_agent(agent="homeassistant", task="Turn off all the lights in the kitchen")` or through the `kiss-ha` CLI. |
| `/imessage` | `agents/third_party_agents/imessage/imessage_sea.py` | Sends iMessages and attachments and reads conversations through the macOS Messages app via AppleScript (macOS only); use run_agent(agent="imessage", task="...") or the `kiss-imessage` CLI. |
| `/install` | `agents/seas/install/install_sea.py` | Runs `./install.sh --non-interactive` in the private kiss checkout (the clone of https://github.com/ksenxx/kiss.git) of every machine registered over ssh (`/machine list`), concurrently, and reports each machine's outcome; use `/install` in the chat, `/install <machine>[,<machine>]` for some of them, or run_agent(agent="install", task=""). |
| `/irc` | `agents/third_party_agents/irc/irc_sea.py` | Joins IRC channels and sends and reads messages on the IRC server configured in ~/.kiss/third_party_agents/irc/config.json (server, nick, optional TLS); use it with `run_agent(agent="irc", task=...)` or the `kiss-irc -t "<task>"` CLI (`kiss-irc --channel <#channel>` polls a channel and answers new messages). |
| `/ksrouter` | `agents/seas/ksrouter/ksrouter_sea.py` | Answers simple questions on openrouter/anthropic/claude-opus-5.5-high, writes on openrouter/google/gemini-4-neon-xhigh, runs every other task on openrouter/anthropic/claude-fable-5.2-max and has openrouter/openai/gpt-6.2-astra-xhigh review and debug the result read-only through a non-blocking run_agent on at most 75% of the task budget (the bestrouter on OpenRouter models only); pick `ksrouter` in the model picker, use `/ksrouter <task>` in the chat, or run_agent(agent="ksrouter", task="..."). |
| `/kssync` | `agents/seas/kssync/kssync_sea.py` | Runs /sync, then /sync_history_and_memory, then /install, one after the other, and reports each step's outcome (a failed step does not stop the next); use `/kssync` in the chat (`/kssync this machine only` or `/kssync <remote>/<branch>` is passed on to /sync) or run_agent(agent="kssync", task="origin/main"). |
| `/line` | `agents/third_party_agents/line/line_sea.py` | Sends text and image push/reply messages, reads profiles and quota and leaves groups on LINE through the Messaging API with a stored channel access token, receiving inbound messages via a local webhook queue; use it with `run_agent(agent="line", task="Send 'Hello!' to user U123456789")` or the `kiss-line -t '<task>'` CLI (`kiss-line --channel <id>` runs one inbound poll tick). |
| `/machine` | `agents/seas/machine/machine_sea.py` | Registers, forgets or lists remote Sorcar machines whose tasks the CHATS panel shows next to the local ones: `/machine add user@host` (an SSH login used once to enroll this daemon's certificate there; no password), `/machine add <name> <https://host:port> <password>`, `/machine remove <name>`, `/machine list`. |
| `/matrix` | `agents/third_party_agents/matrix/matrix_sea.py` | Sends and reads messages in Matrix rooms through matrix-nio, signing in with the homeserver's OAuth 2.0 device grant or a hand-supplied access token; use it as run_agent(agent="matrix", task="...") or the `kiss-matrix` CLI (`-t <task>` for one task, `--channel <room>` for a poll tick). |
| `/mattermost` | `agents/third_party_agents/mattermost/mattermost_sea.py` | Channel agent for Mattermost that lists teams, channels and users and reads, posts and manages messages through the REST API with a personal access token stored under ~/.kiss/third_party_agents/mattermost; use `run_agent(agent="mattermost", task=...)` or the `kiss-mattermost` CLI. |
| `/memory_consolidate` | `agents/seas/memory_consolidate/memory_consolidate_sea.py` | Merges near-duplicate memory pages. |
| `/memory_quiz` | `agents/seas/memory_quiz/memory_quiz_sea.py` | Checks that what finished tasks learned can be found in memory. |
| `/merge` | `agents/seas/merge/merge_sea.py` | Resolves the git merge conflicts left in the current repository by reading both sides of every conflict block, writing a resolution that keeps the intent of both, and staging the resolved files without committing; use it as `/merge <task>` in the chat (e.g. |
| `/msteams` | `agents/third_party_agents/msteams/msteams_sea.py` | Lists teams, channels, chats and members and reads or posts channel and chat messages in Microsoft Teams through Microsoft Graph as the user signed in with the device code flow; use it with `run_agent(agent="msteams", task="...")` or the `kiss-msteams -t '...'` CLI. |
| `/nextcloud` | `agents/third_party_agents/nextcloud/nextcloud_sea.py` | Channel agent for Nextcloud Talk that signs in with Login Flow v2 (or a username and app password) and can list, create and rename rooms, list participants, and list, post and delete messages; use run_agent(agent="nextcloud", task="...") or the `kiss-nextcloud -t '<task>'` CLI (start with the task `authenticate`). |
| `/nostr` | `agents/third_party_agents/nostr/nostr_sea.py` | Publishes notes and replies, sends encrypted DMs, reads and sets profiles and manages relays on the Nostr decentralized protocol via pynostr; use it as `run_agent(agent="nostr", task="Post a note saying hello")` or through the `kiss-nostr` CLI. |
| `/notion` | `agents/third_party_agents/notion/notion_sea.py` | Searches Notion, reads and queries databases, reads, creates and updates pages and blocks, and reads and adds comments through the Notion REST API with an internal-integration token; use run_agent(agent="notion", task="...") or the `kiss-notion` CLI. |
| `/ntfy` | `agents/third_party_agents/ntfy/ntfy_sea.py` | Publishes notifications to and reads messages from the ntfy topic configured in ~/.kiss/third_party_agents/ntfy/config.json (optional self-hosted server and access token); use it with `run_agent(agent="ntfy", task=...)` or the `kiss-ntfy -t "<task>"` CLI (`kiss-ntfy --channel <topic>` polls the topic and answers new messages). |
| `/orbestrouter` | `agents/seas/orbestrouter/orbestrouter_sea.py` | Answers simple questions on openrouter/anthropic/claude-opus-5.5-medium, writes on openrouter/google/gemini-4-neon-xhigh, runs every other task on openrouter/anthropic/claude-fable-5.2-max and has openrouter/openai/gpt-6.2-astra-xhigh review and debug the result read-only through a non-blocking run_agent on at most 75% of the task budget (the bestrouter on OpenRouter models only); pick `orbestrouter` in the model picker, use `/orbestrouter <task>` in the chat, or run_agent(agent="orbestrouter", task="..."). |
| `/overleaf` | `agents/third_party_agents/overleaf/overleaf_sea.py` | Lists, reads and edits Overleaf projects and their files through the editor's web routes using the user's pasted `overleaf_session2` browser cookie (outbound only, no message polling); use it as run_agent(agent="overleaf", task="...") or the `kiss-overleaf -t <task>` CLI. |
| `/phone` | `agents/third_party_agents/phone/phone_sea.py` | Channel agent that controls an Android phone through its companion REST app (configured by device IP under ~/.kiss/third_party_agents/phone) to send and read SMS, make and end calls, read the call log and list, dismiss or reply to notifications; use `run_agent(agent="phone", task=...)` or the `kiss-phone` CLI. |
| `/postgres` | `agents/third_party_agents/postgres/postgres_sea.py` | Queries a PostgreSQL database given by a postgresql:// URI (read-only by default, with schema, table, index and EXPLAIN inspection and optional write statements); use it with `run_agent(agent="postgres", task="...")` or the `kiss-postgres -t '...'` CLI. |
| `/qq` | `agents/third_party_agents/qq/qq_sea.py` | Channel agent for the official QQ bot platform that sends group and C2C (private) messages with a bot appid/secret and receives inbound events on an embedded Ed25519-verified webhook server; use run_agent(agent="qq", task="...") or the `kiss-qq -t '<task>'` CLI (start with the task `authenticate`). |
| `/recommendations` | `agents/seas/recommendations/recommendations_sea.py` | Reviews your recent tasks (the last 24 hours and at least 20 completed ones), checks which third-party apps you are signed in to and what you did in them, and stores twenty suggested tasks, at least three combining those apps, in <home>/recommendations.json, shown in the sidebar's RECOMMENDATIONS subpanel. |
| `/remember` | `agents/seas/remember/remember_sea.py` | Stores the prompt as a standing instruction in ~/.kiss/AGENTS.md so every future Sorcar task follows it; use `/remember <instruction>` in the chat or run_agent(agent="remember", task="<instruction>"), and `/forget` to remove it. |
| `/review_paper` | `agents/seas/review_paper/review_paper_sea.py` | Reviews a research paper (PDF, .tex, .md or .txt) for a venue like a careful human reviewer, searching the related work and writing a Summary/Strengths/Weaknesses/Detailed review/Scores (seven dimensions, 1 to 10) review that passes the word-limit and AI-slop gates; use it as `/review_paper Review <paper path> for <venue>; <word limit> words; to <output path>` or `run_agent(agent="review_paper", task=...)`. |
| `/review_patent` | `agents/seas/review_patent/review_patent_sea.py` | Reviews a patent application draft or a published patent like an examiner: prior-art search, 101/102/103/112 analysis claim by claim, drafting defects, rewritten claims; use `/review_patent <path, jurisdiction, review path>` or run_agent(agent="review_patent"). |
| `/revise_and_review_paper` | `agents/seas/revise_and_review_paper/revise_and_review_paper_sea.py` | Writes a research paper with /write_paper from your writing instructions, has /review_paper review it as a fresh reviewer under your review instructions, and repeats the revise-and-review loop (with experiments, ablations or /discover runs when the review asks for evidence) until the review says strong accept or the paper cannot improve further; use `/revise_and_review_paper Writing: <...> Review: <...>`. |
| `/rsi7d` | `agents/seas/rsi7d/rsi7d_sea.py` | Mines the last 7 days of the indexed SEAs' runs in ~/.kiss/history.db for agentic mistakes, cost sinks and quality problems and hands each SEA (its own included) to the /discover SEA, which edits the SEA's script directly in a worktree of the checkout, one replay of a past run per evaluated point (file-modifying tasks are replayed in a clone at the task's commit); the best point comes back through a gate that keeps the script loading and lint-clean: instructions in its prompt, settings() limits tuned from the runs, tools and guardrail hooks in its code; mines eval sets for skillopt; refreshes the autorouter SEA's model evidence and, with the user's permission (asked for, unless the task text grants it), improves KISS Sorcar itself: src/kiss/SYSTEM.md, ~/.kiss/AGENTS.md and its code. |
| `/sh` | `agents/seas/sh/sh_sea.py` | Runs the shell command given in the prompt directly on the tab's working directory with only the Bash tool and returns its verbatim output; use it as `/sh <command>` in the chat (e.g. |
| `/signal` | `agents/third_party_agents/signal/signal_sea.py` | Sends and receives Signal messages and attachments and lists contacts and groups through the signal-cli subprocess, linking to your phone's Signal account with a QR code like Signal Desktop; use it as `run_agent(agent="signal", task="Send 'Hello!' to +14155238886")` or through the `kiss-signal` CLI. |
| `/simplex` | `agents/third_party_agents/simplex/simplex_sea.py` | Sends and receives SimpleX Chat messages and lists contacts through a locally running `simplex-chat` CLI's WebSocket API (default ws://127.0.0.1:5225); use run_agent(agent="simplex", task="...") or the `kiss-simplex` CLI. |
| `/skillopt` | `agents/seas/skillopt/skillopt_sea.py` | Optimizes the prompt text of a skill (SKILL.md), of a SEA (its system_prompt() constant) or of a named module constant against a JSON eval set, writing accepted text next to the target as `<target>.proposed`; use `/skillopt optimize <target> with <evals.json> for one epoch`, `run_agent(agent="skillopt", task=...)`, or `uv run python -m kiss.agents.seas.skillopt.skillopt_sea --target ... |
| `/slack` | `agents/third_party_agents/slack/slack_sea.py` | Messages, channels, users, reactions and search in a Slack workspace the user authorizes once in the browser (OAuth user token, refreshed automatically); use it with `run_agent(agent="slack", task=...)` or the `kiss-slack -t "<task>"` CLI (`kiss-slack --channel <channel>` polls a channel and answers new messages, `--workspace <name>` selects among several signed-in workspaces). |
| `/sms` | `agents/third_party_agents/sms/sms_sea.py` | Sends and lists SMS, MMS and WhatsApp messages and places or lists voice calls through a Twilio account (account SID, auth token and from-number stored in ~/.kiss/third_party_agents/sms/config.json); use it with `run_agent(agent="sms", task="Send 'Hello!' to +14155238886")` or the `kiss-sms -t '<task>'` CLI (`kiss-sms --channel <number>` runs one inbound poll tick). |
| `/sync` | `agents/seas/sync/sync_sea.py` | Commits the uncommitted changes of the tab's working directory on its current branch, fetches origin/main, merges it into that branch and pushes, resolving merge conflicts when they stop the merge; with machines registered (`/machine list`) it first does the same on every machine, one at a time, on that machine's checkout of the same repository (found by its remote URL), then here, then on every machine once more, so each checkout ends up with what the others pushed; use `/sync` in the chat (`/sync <remote>/<branch>` to merge another remote branch, `/sync this machine only` to skip the machines) or run_agent(agent="sync", task="origin/main"). |
| `/sync_history_and_memory` | `agents/seas/sync_history_and_memory/sync_history_and_memory_sea.py` | Brings the task/chat history (history.db) and the agent memory (memories/) of this machine and of every registered machine (`/machine list`) to the same state in one run, while tasks keep running (a task in flight waits for the next run); use `/sync_history_and_memory` in the chat (`/sync_history_and_memory dry run` to preview, `/sync_history_and_memory <machine>` for one machine) or run_agent(agent="sync_history_and_memory", task=""). |
| `/synology` | `agents/third_party_agents/synology/synology_sea.py` | Sends messages to Synology Chat through an incoming webhook and receives messages from an outgoing webhook through an embedded HTTP server; use it as run_agent(agent="synology", task="...") or the `kiss-synology` CLI (`-t <task>` for one task, `--channel <id>` for a poll tick). |
| `/task_update` | `agents/seas/task_update/task_update_sea.py` | Reports what a running or finished Sorcar task has done so far and its partial results by reading its persisted transcript from ~/.kiss/history.db; use it as `/task_update <task_id>` in the chat or `run_agent(agent="task_update", task="<task_id>")`. |
| `/telegram` | `agents/third_party_agents/telegram/telegram_sea.py` | Channel agent for Telegram that uses a @BotFather bot token (stored under ~/.kiss/third_party_agents/telegram) to send, edit, forward, pin and delete messages, photos, documents and polls, read updates and inspect or moderate chat members through the Bot API; use `run_agent(agent="telegram", task=...)` or the `kiss-telegram` CLI. |
| `/timeline` | `agents/seas/timeline/timeline_sea.py` | Draws the timeline of a task as an SVG Gantt chart and shows it in the result: one bar per sub-agent in start order, coloured by role, with the task updates and /ask questions, the messages you sent to the running task and the waits of over 10 minutes in which no sub-agent ran; use it as `/timeline <task id>` or `run_agent(agent="timeline", task="<task id>")`. |
| `/tlon` | `agents/third_party_agents/tlon/tlon_sea.py` | Lists groups and channels, reads and posts messages, reads profiles and runs pokes and scries on an Urbit ship (Tlon) through its Eyre HTTP server; use it with `run_agent(agent="tlon", task="...")` or the `kiss-tlon -t '...'` CLI. |
| `/twitch` | `agents/third_party_agents/twitch/twitch_sea.py` | Channel agent for Twitch (Helix API and chat, signed in with the OAuth2 device code grant) that gets stream, channel and user info, lists chatters, sends chat messages, bans users, and lists or creates clips; use run_agent(agent="twitch", task="...") or the `kiss-twitch -t '<task>'` CLI (start with the task `authenticate`). |
| `/vulnaudit` | `agents/seas/vulnaudit/vulnaudit_sea.py` | Audits the Python sources of the task's work directory for candidate security weaknesses (command, code, SQL and template injection, path traversal, SSRF, unsafe deserialization, disabled TLS verification, weak password hashes, insecure temporary files) and reports each with its line, CWE and fix. |
| `/webhook` | `agents/third_party_agents/webhook/webhook_sea.py` | Runs an embedded HTTP server that accepts HMAC-SHA256-signed `POST /hook/<route>` webhooks (GitHub or generic scheme) and turns each event into a prompt rendered from the route's template, with tools to add, remove and list routes; use it as `run_agent(agent="webhook", task="Add a webhook route for GitHub pushes")` or through the `kiss-webhook` CLI. |
| `/wecom` | `agents/third_party_agents/wecom/wecom_sea.py` | Posts text and markdown messages to a WeCom (WeChat Work) group through a group-robot incoming webhook (outbound only, no inbound messages); use run_agent(agent="wecom", task="...") or the `kiss-wecom` CLI. |
| `/weixin` | `agents/third_party_agents/weixin/weixin_sea.py` | Sends customer-service messages from a WeChat Official Account (appid and appsecret in ~/.kiss/third_party_agents/weixin/config.json) and receives inbound messages on an embedded callback server; use it with `run_agent(agent="weixin", task=...)` or the `kiss-weixin -t "<task>"` CLI (`kiss-weixin --channel <openid>` polls for new messages and answers them). |
| `/whatsapp` | `agents/third_party_agents/whatsapp/whatsapp_sea.py` | Sends messages, files and audio and searches contacts, chats and message history on a personal WhatsApp account through the locally built lharries/whatsapp-mcp Go bridge, pairing once by scanning a QR code from the phone; use it with `run_agent(agent="whatsapp", task="Send 'Hello!' to +1234567890")` or the `kiss-whatsapp -t '<task>'` CLI (`kiss-whatsapp --channel <chat>` runs one poll tick). |
| `/write` | `agents/seas/write/write_sea.py` | Writes concise, professional American English for a general audience that reads as if a person wrote it, with the vocabulary and sentence patterns of machine text banned; use `/write <what to write, its sources and, optionally, the output path>` in the chat or run_agent(agent="write", task="..."). |
| `/write_paper` | `agents/seas/write_paper/write_paper_sea.py` | Writes or revises a LaTeX research paper from your sources and results, running AI-slop/consistency gates (`check_paper`) and a pdflatex+bibtex build (`build_paper`) with a read-only reviewer model; use `/write_paper <venue, .tex path, topic, sources, options>` or run_agent(agent="write_paper", task=...). |
| `/write_patent` | `agents/seas/write_patent/write_patent_sea.py` | Writes or revises a utility patent application (37 CFR 1.77 layout, claims, abstract, drawings) from an invention disclosure, with proofreader gates (`check_patent`) and a DOCX/PDF build (`build_patent`); use `/write_patent <sources, draft path, jurisdiction, options>` or run_agent(agent="write_patent"). |
| `/zalo` | `agents/third_party_agents/zalo/zalo_sea.py` | Sends and receives Zalo Official Account messages through the Zalo OA API with an access token and an embedded webhook server; use it as run_agent(agent="zalo", task="...") or the `kiss-zalo` CLI (`-t <task>` for one task, `--channel <id>` for a poll tick). |
<!-- /sea-docs -->
