# Writing Sorcar Extension Agents (SEAs) for KISS Sorcar

## What is a SEA?

A **Sorcar Extension Agent (SEA)** is a small Python file that describes
a specialised version of the Sorcar assistant.  Think of Sorcar as a
capable general employee, and a SEA as a job description plus a rulebook
you hand that employee before a particular kind of job.  The file can say:

- **What the job is.**  The base class says what the run is: `BaseSea`
  is an ordinary session, `WorkerSea` a lightweight worker with no git
  worktree, browser or memory, `ChannelSea` a worker that serves an
  external service.  `settings()` sets the run parameters the SEA
  cares about: the model, the tool profile, the working directory, how
  long a caller waits for it.  A caller may still ask for a different
  value unless the SEA marks the key `locked`; whatever the SEA does
  not set keeps what the caller asked for.
- **How to phrase the task.**  `prompt(task)` rewrites the text the user
  typed into the prompt the agent actually receives.
- **What the agent knows and may do.**  `system_prompt()` adjusts the
  standing instructions; `tools()` adds, removes or replaces the tools
  the agent can call, so a SEA can bring its own tools (a weather
  lookup, a task database) or lock the agent down to a bare shell.
- **What to watch.**  `tool_call_hook` and `llm_call_hook` run before
  each tool and model call the agent makes, so a SEA can guard, log or
  veto actions.
- **What it is for.**  `description()` is the one-sentence help text
  shown for the SEA's chat command.

A SEA only writes down what it changes; everything else is inherited
from a base that already does the right thing, and one SEA can build on
another the way one job description can extend another.  Users reach a
SEA by typing `/<name>` in the chat, by picking it on a tab, by calling
`sorcar.run()` with its path, or when an agent delegates to it with
`run_agent`.  The file runs inside the Sorcar daemon; editable `.py` source files
are re-read on every run, so editing one takes effect immediately.  The rest
of this document is the precise contract behind that picture.

## The contract

A **Sorcar Extension Agent (SEA)** is a Python file that defines one
class deriving from `kiss.agents.seas.base.base_sea.BaseSea` —
directly for an ordinary session, through `WorkerSea` for a focused
tool-bound run on the caller's tree, through `ChannelSea` for an agent
that serves an external service; you pass the file's path as
`sea_path` to `kiss.server.sorcar.run()`.
The daemon executes the file, instantiates the class and threads the
run's configuration through its methods: `settings(settings)` returns
the `run()` parameters the SEA pins (the daemon writes them over the
run's parameters; the rest keep what the caller passed), `prompt(task)`
turns the task text
into the prompt,
`system_prompt(system_prompt)` and `tools(tools)` receive the run's
assembled system prompt and toolset and return the ones to use, and
`tool_call_hook(name, args)` / `llm_call_hook(new_messages)` are
called around every tool and LLM call.  Every method on `BaseSea`
passes its input through (the root layer's own rules are the
round-plan reminder and the `summary` cadence, see
[Customizing every run](#customizing-every-run)), so a SEA defines
only what it changes.  A SEA builds on another by Python inheritance.  `BaseSea` is also the root
layer of every run made from the chat: a plain prompt runs the bare
`BaseSea`, a `/xxx` command or a picker tab runs its SEA on top of it,
and `run_agent` / `run_parallel` children go through it too — so
editing `src/kiss/agents/seas/base/base_sea.py` (and restarting the
daemon, which imports it once) customizes every such run at once (see
[Customizing every run](#customizing-every-run)).  Everything the file defines
executes **in the daemon process** through the one loader
`kiss.agents.sorcar.sea_settings.execute_python_file`: editable `.py`
source files and explicit `.pyc` bytecode builds run from a fresh
snapshot on every run (no `__pycache__` is written), while a native
extension (`.so`/`.pyd`) is loaded once per path by Python's dynamic
loader so a changed native library or one of its imported bases
requires a daemon restart.  Compiled SEAs
are supported everywhere a `.py` SEA path is accepted (slash commands,
`run_agent`, headless runs, and the daemon's `seaPath`):
`kiss.agents.sorcar.sea_files.SEA_SUFFIXES` lists `(".py",
*EXTENSION_SUFFIXES, ".pyc")`, preferring `.py` source over a native
extension (`.so`/`.pyd`) or `.pyc` bytecode build so an editable script
is never shadowed, and ignoring stale `__pycache__` entries;
`sea_files.installed_sea(source)` resolves a `.py` source path to the
first matching installed build, and `sea_files.sea_stem(path)` strips
cache/ABI tags so the recorded SEA name stays clean.

Each SEA lives in its own folder named after it, `<name>/<name>_sea.py`
(or a compiled `<name>_sea<ext>` discovered by
`sea_commands.sea_script_in`, which calls `sea_files.installed_sea`),
together with the helper modules and data files it needs (the bundled
`src/kiss/agents/seas/sh/sh_sea.py` and
`src/kiss/agents/third_party_agents/slack/slack_sea.py` are laid out this
way).  A SEA exposed as a command must define `description()`,
returning one sentence that says what the SEA does and how to use it.
It is what the chat command `/<name> help` prints (see the
slash-command bullet under [Tips](#tips)).

This tutorial covers every `settings()` key and base class, the other
methods, how `run_agent` and `/xxx` commands run a SEA, error
handling, and ends with a complete working example.

### Prerequisites

- A running `kiss-web` daemon (start one with `kiss-web`).
- At least one model available to the daemon: an LLM provider API key
  (Anthropic, OpenAI, Google, OpenRouter, etc.) or an installed Claude
  Code / Codex CLI executable (`cc/*`, `codex/*` models).
- Any Python packages your SEA imports must be available
  in the daemon's Python environment.


## Quick start

```python
# weather/weather_sea.py — a minimal SEA

from typing import Any

import requests

from kiss.agents.seas.base.base_sea import WorkerSea


def get_weather(city: str) -> str:
    """Return current weather for a city from wttr.in.

    Args:
        city: City name to look up.
    """
    resp = requests.get(f"https://wttr.in/{city}?format=3", timeout=10)
    resp.raise_for_status()
    return resp.text.strip()


class WeatherSea(WorkerSea):  # a worker: no worktree tools, classifier, browser or memory
    def description(self) -> str:
        return (
            "Reports the current weather in a city (San Francisco when none "
            "is given) from wttr.in; pass its path as sea_path or send "
            "`/weather Paris` once its parent folder is listed "
            "in $KISS_HOME/SEAS.md."
        )

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        return settings | {
            "tool_profile": "none",  # no built-in tool: get_weather + finish only
            "max_budget": 0.50,
        }

    def prompt(self, task: str) -> str:
        # The task is what the caller typed after ``/weather`` or passed
        # to ``run_agent``; the SEA turns it into the prompt body.
        return f"Look up the current weather in {task or 'San Francisco'} and report it."

    def system_prompt(self, system_prompt: str) -> str:
        # Replaces the assembled system prompt.
        return (
            "You are a weather assistant. Use the get_weather tool "
            "to look up weather, then call finish with the result."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        # ``tools`` is the run's toolset so far (empty under ``tool_profile: "none"``).
        return tools + [get_weather]
```

Launch it:

```python
from kiss.server import sorcar

result = sorcar.run(
    "Paris",  # the task; the SEA's prompt(task) turns it into the prompt
    sea_path="weather/weather_sea.py",
)
print(result.text, result.success, result.cost)
```

The client-side `prompt` argument must be non-empty (the client
validates this before connecting to the daemon); it is the task the
SEA's `prompt(task)` receives on the daemon.  A SEA without `prompt()`
runs the task text as its prompt.


## How it works

```
 Client process                          Daemon process
 ──────────────                          ──────────────
 sorcar.run(                             receive "run" JSON command
   prompt=...,                               │
   sea_path="agent.py"           ▼
 )                                       seas = sea_layers(agent.py, base=<picker SEA>)
   │                                         │ execute agent.py ONCE, instantiate its
   │ validate path exists                    │   BaseSea subclass (sea_commands.load_sea)
   │ resolve to absolute                     ▼
   │ send JSON {"seaPath": "…", …}       ChannelSea: enter the workspace
   │ over the local ws:// endpoint           │ (held until the run ends)
   │                                         ▼
   │                                     apply_sea(cmd, seas), bound to that workspace
   │                                         │ evaluate_sea(seas, task, task_id):
   │                                         │   settings: fold settings() over the class's
   │                                         │   MRO, base first (WorkerSea / ChannelSea lay
   │                                         │   their defaults there); type-checked,
   │                                         │   prompt(task) chain ({task_id} filled),
   │                                         │   system_prompt / tools / llm_call_hook /
   │                                         │   tool_call_hook / llm_response_hook folded
   │                                         │   into one hook each
   ▼                                         │ stage one wire field per setting, the
 block, read events ◄───────────────────     │   prompt, and the five daemon-side hooks
                                             │ apply staged overrides to cmd
                                             ▼
                                         agent.run(system_prompt_hook=…, tools_hook=…, …)
                                             │ system_prompt(base + suffix) once, at start
                                             │ tools(built-ins + inherited) once, at start
                                             │ llm_call_hook / tool_call_hook per call
```

1. **Client side** — `sorcar.run()` (`daemon_client.resolve_sea_path`)
   validates that `sea_path` is a supported SEA file (`.py`, `.pyc`, or
   a compatible native extension in `sea_files.SEA_SUFFIXES`), resolves
   it to an absolute path (keeping an explicitly named existing build
   even beside `.py` source, or falling back through
   `sea_files.installed_sea` when the named path is missing), and sends
   it as `"seaPath"` on the wire.  `None` or `""` means
   no SEA; any other non-string value (including a
   `pathlib.Path`), an unsupported suffix, or a path with no existing
   file or installed build raises
   `ValueError` immediately (before any daemon connection).

2. **Daemon side** — the task runner executes the file once and
   instantiates the one `BaseSea` subclass it defines
   (`kiss.agents.sorcar.sea_commands.load_sea`; a model-picker SEA
   chosen on the tab is loaded too and applied first,
   `sea_commands.sea_layers`), a channel run then enters its workspace
   (see [Channels](#channels-class-xseachannelsea)), and `apply_sea()`
   (in `kiss.agents.sorcar.sea_apply`) evaluates the SEA on the task
   (`sea_commands.evaluate_sea`): settings first, then the prompt.
   The settings are folded over the
   class's inheritance chain, base first (`sea_commands.base_settings`:
   each class's own `settings(settings)` receives the dict so far and
   returns the next one — `WorkerSea` and `ChannelSea` lay their
   defaults there, under the subclass's keys), then resolved
   (`kiss.agents.sorcar.sea_settings.resolve_settings`: every value
   type-checked, a channel's locked keys enforced).  The record each
   class returns is checked the same way as it is folded
   (`sea_commands.declared_settings`), so an unknown key or an
   ill-typed value is refused even when a later class writes over it,
   and the error names the method that wrote it (`SEA '...':
   settings()['max_budget'] must be int or float, got str (in
   MySea.settings)`).
   `apply_sea()` then writes each
   setting into the command dict's wire field and the result of the
   `prompt(task)` chain into `prompt`, and stages the five daemon-side
   hooks (`systemPromptHook`, `toolsHook`,
   `llmCallHook`, `toolCallHook`, `llmResponseHook`), each a fold of
   that method over the chain, base first.  Overrides are staged: they apply atomically
   only after everything succeeds.  A broken script raises
   `SeaError` and the task fails with a diagnostic message in
   `TaskResult.text`.

3. **Run-time hooks** — the hooks never travel the wire (a callable
   cannot).  When the agent starts, `systemPromptHook` is called once
   with the assembled system prompt (the daemon's base prompt or the
   caller's `system_prompt`, plus the caller's `add_to_system_prompt`
   and the channel preamble) and its return value is the run's system
   prompt, after which the executor appends its own notes, including
   the list of tools of a profile other than `full`, a note when the
   browser tools are off, and the memory protocol of a run with memory
   (`SorcarAgent.run`); the generic executor then
   appends its framework instructions (`RelentlessAgent.perform_task`,
   `_framework_instructions()`): with the `order` prompt-cache lever on
   (the default), a `SYSTEM_CACHE_BREAK` separator followed by the
   user's `AGENTS.md` when it exists as a second cached shared block,
   the continuation contract, another cache break, and then the work
   dir, PID, and `# Task Settings` section ending with `- File open in
   the editor: <path>` when the surface sent an active file (with
   `order` off, the editor-file note stays in the shared prefix and
   `AGENTS.md` is appended after Task Settings).  A run whose `model_config` sets
   `plain_io: true` gets none of these trailers except the memory
   protocol: the hook's return is the system prompt on the wire, plus
   only what the adapter needs to offer the run's tools (see "Model
   configuration").  The daemon's base prompt is
   `SYSTEM.md`, or the reduced `SYSTEM_LITE.md` for a run with a
   fixed toolset — `tool_profile` `none`, or a profile without the
   `edit` group such as `review`, `bash` or `shell`, chosen without
   consulting the classifier's verdict
   (`sorcar_agent.classification_chooses_prompt`; the daemon's task
   runner still classifies the task before the run when
   classification is on, while `ChatSorcarAgent.run` itself skips
   the classifier for such a run) — and for a
   task the pre-run classifier (`auto_classify`) deems
   simple.  The prompt is what the `prompt(task)` chain returned plus
   the caller's `add_to_prompt`; a run with memory also gets a block
   listing the memory pages relevant to the task text (its first and
   last 2,000 characters when longer than 4,000) appended by the
   executor (`MemoryTools.recall`, up to five non-generated pages plus
   up to three generated knowledge pages), not by any
   layer, and a task with attachments gets a note that they are
   inline in the message.  `toolsHook` is called once with the
   built-in toolset (of the run's tool profile; empty under `"none"`)
   plus the tools inherited from the calling task, and its return
   value is the run's toolset (`finish` is always added).  `llmCallHook`
   runs before every LLM call, `llmResponseHook` after every reply
   (before its tool calls run) and `toolCallHook` before every tool
   call.  Nothing is re-imported.


## `settings()`: the run parameters

A SEA pins the parameters of its run with ONE optional method,
`settings(self, settings)`, which receives the dict its base classes
built (`{}` for a direct `BaseSea` subclass, the worker defaults for
a `WorkerSea`) and returns the dict to use: any of the keys below
(`sea_settings.SETTING_TYPES`).  What the run *is* — a session, a
worker, a channel — is the base class, not a key.  Return `settings |
{...}` to add or override keys and keep the base's; return a dict
without a key to drop it.  Every key but `timeout`, `locked` and
`hidden` (`sea_settings.DISPATCHER_SETTINGS`) is a parameter of
`sorcar.run()` and lands on that parameter's wire field
(`sea_apply.SETTING_FIELDS`); the wire name is the keyword in camelCase
(`sea_settings.wire_field`: `use_web_tools` → `useWebTools`), with
one alias kept from the wire protocol's earlier vocabulary
(`auto_classify` → `classifyTasks`, `sea_settings._WIRE_ALIASES`), so
no hand-kept table is needed.  (The prompt suffixes `add_to_prompt`
and `add_to_system_prompt` are not settings; `daemon_client` spells
them `appendToPrompt` / `appendToSystemPrompt`.)
Extra tools have no `run()` parameter at all (a callable cannot travel
the wire): they come from the `tools(tools)` method (see below).  The
bundled `/sh` agent is the whole pattern:

```python
class ShSea(WorkerSea):
    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """A worker with Bash only, on the real checkout, running SYSTEM_PROMPT."""
        return settings | {
            "tool_profile": "bash",
            "locked": ["tool_profile"],
        }
```

Generated by `uv run sea docs` from `sea_settings.SETTING_TYPES`; the
`run()` default of a key the script leaves out is the daemon's.
`sea docs [--check] [pages...]` rewrites every `<!-- sea-docs: <table> -->`
block (`sea_docs.TABLES`: `precedence`, `settings`, `bases`, `channel`,
`options`, `commands`) of the pages it is given, by default those of
`sea_docs.GENERATED_FILES` (`docs/sea-commands.md` and `docs/cli.md` of
the website and this file) that exist, so an installed package without
the website checks only this file; `--check` rewrites nothing and exits
1 when a block is stale, and a page named on the command line that does
not exist is reported as `missing: <path>` and fails the run either way.
So does a page that is left as it is, reported as `error: <path>: <why>`:
one with a block that has no closing marker before the next block, and
one saved or removed while its tables were rendered (run it again).
A rewritten page is swapped in whole (`sea_docs.publish_rewrite`, which
`sea lint --fix` publishes a script through too): the file is read
again before the new text is staged and right before the swap, and one
that was saved, removed or replaced, or whose mode changed, since the
command read it is left as it is.  Both reads are made under a lock
every `sea` command that publishes a rewrite takes
(`$KISS_HOME/sea-publish.lock`), so of two that rewrite one file the
second reads what the first published; a command that waits for it
longer than 30 s (`sea_docs.PUBLISH_LOCK_SECONDS`) reports the page as
`locked by another sea command`.  An editor takes no such lock: a save
between the last read and the swap is replaced.

<!-- sea-docs: settings -->
| Key | Type | `run` wire field | Meaning |
|---|---|---|---|
| `work_dir` | `str` | `workDir` | The directory the run works in; default: the calling task's or the tab's. A relative path is a path under the calling task's directory (the tab's for `/<name>`), in a SEA's settings and in a call's `work_dir` option alike. |
| `model` | `str` | `model` | The LLM model, a catalogue name or a model-picker SEA; default: the caller's (`""`, like `None`, is no override — true of every string key). |
| `chat_id` | `str` | `chatId` | The chat the run's events go to; default under `run_agent`: the calling task's chat, or a new chat when nothing is inherited (a channel, an `inherit: false` call); a `/<name>` run keeps the tab's chat. |
| `max_budget` | `int \| float` | `maxBudget` | USD budget of the run, a finite number; default: the caller's share or the daemon's default. |
| `model_config` | `dict` | `modelConfig` | Model configuration dict passed to the LLM (temperature, ...). `base_url` (with `api_key`) routes every model call of the run, in a tab and headless alike, to that OpenAI-compatible endpoint (a proxy the SEA starts, say); `model` must still name a catalogued model so the calls are priced. `plain_io: true` leaves the framework's own additions out of what the model reads: the system prompt is the SEA's `system_prompt` return alone (no `# Restricted tool profile` or `# Web tools are off` note, no `# MOST IMPORTANT INSTRUCTIONS`, `# Task Settings` or `AGENTS.md` trailer; the memory protocol stays while the run has the memory tools, and a CLI-backed model's text tool catalog stays) and tool results carry no usage line (`Steps: ..., Context: ...`). `run_effort: "low"` (or another level) is the reasoning effort the run's model calls are made at, on a model that takes one, unless a retry or the routine-turn effort names another (`/eta` answers at `low`). `run_speed: "fast"` asks the provider for its faster serving of the same model at its higher price, about twice the standard one (the Anthropic API's fast mode, OpenRouter's fast service tier); a model or an endpoint without one is served as usual (`/eta` asks for it). Replaces the caller's `model_config` whole, except that a dict of such framework flags alone is added to the configuration that applies anyway (a settings-panel endpoint stays). |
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

A key whose value is `None` is dropped and behaves like an absent
key — as is a `model` of `""` — so the caller's or the persisted
value stands (a `WorkerSea` subclass returning `settings |
{"use_memory": None}` writes "no override" over the worker default;
leave the key out to keep the default).  A `bool` key given a
non-`bool`, an `int`/`float` key given a `bool`, an unknown, renamed or
removed key (`kind`, `channel` and `allow_fan_out` among the removed
ones), a non-finite `max_budget` / `timeout`, or a `timeout` of zero
or less stops the task with a diagnostic (see
[Error handling](#error-handling)).

What the source readers — the registry's `hidden` check
(`sea_settings.declares_hidden`) and `sea lint`'s key checks — take
for a settings dict is settled by one rule, `sea_settings.settings_dicts`:
the dict literals of the `settings` method whose entries reach its
return value — returned as they are, merged with `|`, unpacked with
`**`, chosen by a conditional expression, or assigned to (or
`update`d into) a local name the return value is built from in those
same ways.  The statements are read in order: a name holds what the
last assignment at the method's top level gave it (an earlier dict it
held is data then, unless the new value is built from the name, `mine
= mine | {...}`), plus what an assignment under an `if` or a loop,
which may or may not run, an `update` or a `|=` added since, and a
`return` reads the names as they are where it stands; the entries
are laid in the order Python evaluates them (`_settings_entries`), so
of two literal values for one key the last one written wins in
`settings_literals`, as it does at run time, and a computed value
written after a literal drops the key, as it overwrites the literal.
Every `def settings` in a class body of the file is read, a helper
class's too (`sea_settings.sea_methods`), since a mixin may reach the
SEA class through an alias or a call; a `"hidden": True` literal
that one of them writes but the script's folded `settings()` does not
return is the linter's `hidden-not-returned` finding.  A dict inside the *value* of another dict's key
(`model_config`'s contents, however deep) and a dict the method only
reads a value from (`info["model"]`) are data, not settings, so the
linter's rewrites never touch their keys.

The prompt itself is not a setting: `settings()` is data, text and
code come from the other methods.  Two optional methods are the only
prompt surfaces:

| Method                           | Returns | Effect                                                                 |
|----------------------------------|---------|------------------------------------------------------------------------|
| `prompt(self, task)`             | `str` (non-empty) | the prompt body for the task text the run was submitted with (the text after `/xxx`, the `run_agent` task, the `sorcar.run()` prompt); every `{task_id}` of the final text is replaced by the calling task's id (the command's `parentTaskId`, `""` without one); without it the task text is the prompt |
| `system_prompt(self, system_prompt)` | `str` | receives the run's assembled system prompt (the base prompt plus the caller's suffix and the channel preamble) and returns the one to use: `return SYSTEM_PROMPT` replaces it, `return system_prompt + "\n\n" + PROTOCOL` appends to it |

### Base classes

The base class says what the run is.  `BaseSea` lays nothing;
`WorkerSea(BaseSea)` lays `WORKER_DEFAULTS` under its subclass's keys;
`ChannelSea(WorkerSea)` adds the scratch `work_dir` and the behaviours
of the next section (`sea_settings.base_class_defaults()` is the
table).  A subclass that writes one of those keys overrides the
default, as with any base.

<!-- sea-docs: bases -->
| Base class | Lays | Use |
|---|---|---|
| `BaseSea` | nothing | The default: an ordinary Sorcar session with the caller's or the user's settings (`/write`, `/write_paper`, `bestrouter`). |
| `WorkerSea` | `auto_classify=False`, `use_web_tools=False`, `use_memory=False` | A focused tool-bound run on the caller's tree as it is: lays the worker defaults (no classifier, no browser, no memory) under the SEA's own keys and drops the `create_worktree` / `commit_and_merge` tools and the two app tools (`/sh`, `/ask`, `/merge`, `/remember`, `/forget`, `/task_update`). |
| `ChannelSea` | `auto_classify=False`, `use_web_tools=False`, `use_memory=False`, `work_dir='<home>/channel_work'` | A worker that serves an external service (Slack, email, cron), not the caller's project; every behaviour this adds is listed in the channel table. The command registry reads the base name from the source, so a channel derives from `ChannelSea` by that name. |
<!-- /sea-docs -->

### Channels: `class XSea(ChannelSea)`

A SEA that serves an external service (Slack, email, cron) derives
from `ChannelSea`, by that name (the command registry reads the base
name from the source, or from the `<stem>.declarations.json` sidecar
written by `sea_settings.write_declarations` when a SEA is installed as
compiled bytecode without source: `DECLARATIONS_SUFFIX =
".declarations.json"`, storing `bases`, JSON-serializable `literals`,
and `mentions_register_as_model` so `parsed_sea`, `declares_hidden`,
and `declares_channel` answer without executing the module).  Every bundled channel is `class
XSea(ChannelSea)` with no `settings()` method at all; cron is
`CronAgentSea(ChannelSea)` with `work_dir: cron_work_dir()`.  The base
class is the one thing with behaviour beyond a value passed through;
every behaviour is listed in `sea_settings.CHANNEL_BEHAVIOURS`,
rendered here, and the module named in each row is where it is
enforced.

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

The channel preamble (`sea_apply.CHANNEL_PREAMBLE`, "You are the
{name} agent: this session already has the {name} tools ... Never call
run_agent here ...", `{name}` being the script's file stem without
`_sea`) is appended to the system prompt suffix the SEA's
`system_prompt()` receives.  The workspace (the account the channel
tools load credentials for, exported as
`KISS_CHANNEL_WORKSPACE`) is held from before `tools()` runs until
the run ends, whether the run came from `/slack ...`,
`run_agent("slack")` or `run_agent(".../slack_sea.py")`; a run
whose workspace differs from a running channel task's waits
(bounded by `channel_workspace.WORKSPACE_WAIT_TIMEOUT_SECONDS`)
instead of handing that task the wrong credentials.  The bundled
connectors do not read the variable when they
look for an account's config file and vault entry: they ask
`channel_workspace.current_workspace()`, the account the calling code
is bound to (`use_workspace(account)`, a `ContextVar` block; a channel
CLI binds its whole process with `use_workspace_in_process`), which
is `"default"` outside every binding.  The task runner binds the
run's workspace around the SEA's `settings()` and `prompt()` and
around its `tools()` (the staged tools hook is called through
`run_in_workspace`), and a channel agent keeps the account it was
built for and binds it around every call of each of the connector's
own tools, its sign-in tools and its backend's
(`_channel_agent_utils._account_tool`; `use_my_chrome`, added
after them, is not wrapped), so such a tool
works on its account on whatever thread the run calls it; nothing
else of the run is bound, so its built-in tools stay on `default`.
A plain `threading.Thread` starts without the binding: a thread that
must work on the account of the code that starts it gets
`run_in_workspace` as its target, with the account read where the
thread is made
(`Thread(target=run_in_workspace, args=(current_workspace(), fn))`).
A child process does not get the exported variable either:
`kiss.core.processes.child_environ()`, the copy of the daemon's
environment its children are started with (a command of the `Bash`
tool, a terminal, an MCP server that inherits the environment, git, a
CLI model), leaves `KISS_CHANNEL_WORKSPACE` out, since it names
whichever channel task runs in the daemon at that moment: a command of
another task that was given it found a workspace held that it had not
entered, and a shell started meanwhile kept it for good.  A channel
CLI is told its account on its command line (`--workspace`).
A channel is not meant as a base class (see
[Extending a SEA](#extending-a-sea-python-inheritance)).  A
channel SEA is three methods and its base class:

```python
class SlackSea(ChannelSea):
    def description(self) -> str:
        return "Messages, channels, users, reactions and search in a Slack workspace ..."

    def system_prompt(self, system_prompt: str) -> str:
        return system_prompt + "\n\n" + SlackAgent.channel_system_prompt

    def tools(self, tools: list[Any]) -> list[Any]:
        # authentication + API tools of the workspace the run entered
        return tools + SlackAgent(workspace=active_workspace())._get_tools()
```

Slack names its account itself (`channel_workspace.active_workspace()`:
the bound account, else the exported variable); every other
bundled channel builds its agent without one
(`return tools + TelegramAgent()._get_tools()`), and the agent takes
the account its `tools()` call is bound to.

`_get_tools()` returns the channel's authentication tools and, once
the channel is signed in, its backend's API tools
(`_channel_agent_utils.BaseChannelAgent._get_tools`).  A channel that
is not signed in holds `use_my_chrome` instead of the API tools: its
sign-in ends on a page of the service, which the agent completes in
the user's own Chrome (see `use_web_tools` under
[Setting semantics](#setting-semantics)).  A signed-in channel never
holds it, since its agent may be answering a message a third party
sent, and what such a message says must not reach the user's browser.

### Extending a SEA: Python inheritance

A SEA refines another by deriving from its class.  Import the bundled
class, or ask the registry for it by command name or path with
`kiss.agents.sorcar.sea_commands.sea_class(spec, relative_to="")`
(a registered name such as `"bestrouter"` or `"sh"`, or a SEA path
recognised by `sea_files.is_sea_path` — any suffix in `SEA_SUFFIXES` or
a path separator — resolved against the directory
`relative_to`, normally `Path(__file__).parent`, else the current
directory):

```python
# strict_sh/strict_sh_sea.py
from typing import Any

from kiss.agents.seas.base.base_sea import ALLOW, Verdict, refuse
from kiss.agents.seas.sh.sh_sea import ShSea          # or: sea_class("sh")


class StrictShSea(ShSea):
    def description(self) -> str:
        return (
            "Runs a shell command like /sh on a small budget; "
            "refuses one that contains `rm `."
        )

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        return settings | {"max_budget": 0.25}          # ShSea's keys stay

    def tool_call_hook(self, name: str, args: dict[str, Any]) -> Verdict:
        if name == "Bash" and "rm " in str(args.get("command", "")):
            return refuse("Blocked: the command contains `rm `")
        return ALLOW
```

The hook shows the mechanism only: a substring test is not a read-only
shell or a sandbox (`printf x > file`, `mv` and `truncate` pass it).

The launcher applies every class of the inheritance chain that defines
a method, base class first (`sea_commands._chain` walks the MRO), so a
method must **not** call `super()`: the base's `settings()` has already
run when the subclass's receives the dict.  Per method:

- `settings(settings)`: each class receives the dict so far and returns
  the next; a later class's key wins and a key it leaves out of its
  return is dropped.  Return `settings | {...}` to keep the base's keys.
  Every class's return is checked as the final record is (known keys,
  typed values), so an ill-typed value is refused even when a later
  class overwrites it.
- `prompt(task)`: chained; the subclass's receives what the base's returned.
- `system_prompt(system_prompt)`, `tools(tools)`, `llm_call_hook(new_messages)`:
  folded the same way, base first; each class receives the previous
  result and returns the next.
- `tool_call_hook(name, args)`: the classes are asked in order and the
  first refusal (`refuse(text)`) wins; `ALLOW` allows, and the notes
  of the allowing verdicts (`allow_with_note(text)`) are joined in
  chain order onto the result.  The model never
  reads a refusal bare: the agent returns `REFUSED: the <tool> call did
  NOT run and had no effect. <text>` (`tool_verdict.refusal_result`),
  and the next allowed call of another tool gets a reminder appended
  to its result to re-issue the refused call (a call of the refused
  tool itself settles it silently; `finish` carries no reminder).
- `description()`, `register_as_model()`, `on_picked_as_model(work_dir)`:
  ordinary Python inheritance; the most derived definition is the one
  called.

`BaseSea` heads every chain, so its methods run first on every run.
For a run with `Bash`, if the first reply omits the planned round count,
`llm_call_hook` adds one reminder to the first tool result's `Steps:`
footer, even on a refusal. For tools Codex ran during the reply it checks
the replayed calls too and uses the existing continuation's footer.
It never changes the verdict or the tool's output. `/eta` reads the
latest `Rounds left: N.` prefix in the task's
own reply or tool description, or `rounds_left` on a `summary` call.

The `summary` cadence (`base_sea.SUMMARY_EVERY_STEPS`, 10): `tools()`
resets the run's step count and records whether the toolset holds the
`summary` tool (`self.has_summary_tool`), `llm_response_hook` reads
each reply's `step` (the `Steps:` count of the tool-result footer, which
restarts with every continuation session) and marks a summary due at
every 10th step of a run that has the tool, and `tool_call_hook` then
lets every call but `summary` and `finish` run with
`base_sea.SUMMARY_DUE_NOTE` appended to its result ("A summary is due (one
is owed at every step that is a multiple of 10): make summary(description=...,
rounds_left=...) the first tool call of your next reply, ...") until `summary` runs (an allowing
verdict with a note: `allow_with_note`).  When the `summary` prompt-cache
lever is enabled and `step_summaries.small_model_for` selects a fast model,
`SorcarAgent` drops the `summary` tool and generates those 10-step summaries
via `StepSummaries` instead, so `self.has_summary_tool` is `False` and this
hook stays inactive.  A SEA whose own `tools()` drops `summary` should set
`self.has_summary_tool = False` there (every bundled SEA only appends
tools).  `system_prompt` is folded exactly
like `prompt`: each class receives the text so far and what it returns
is the text, whether it appended to it or replaced it; the last
return is the run's system prompt, with the executor's own notes and
its operational / Task Settings instructions appended after it (see
"Run-time hooks" above) unless the SEA's `model_config` sets
`plain_io: true`, which appends only the memory protocol (while the
run has the memory tools) and, for a CLI-backed `cc/*` / `codex/*`
model, the `## Available Tools` text catalog (a native adapter sends
the tool schemas in the request instead).  Neither method's return reaches a
sub-agent: a `run_agent` / `run_parallel` child inherits only the
caller-supplied `system_prompt` and `add_to_system_prompt` options and
its own layers build its prompt, so a rule a layer appends is stated
once per run without any deduplication.

### Customizing every run

Every run made from the chat — a plain prompt, a `/xxx` command, a run
on a model-picker tab, a `run_agent` or `run_parallel` child — goes
through `src/kiss/agents/seas/base/base_sea.py` as its first layer.  To
change what all of them do, edit that file's methods and restart the
daemon (the file is imported once, unlike editable `.py` and `.pyc` SEA
files, which run from a fresh snapshot on every run; native
`.so`/`.pyd` SEAs also require a daemon restart when they or their
imported bases change):

```python
class BaseSea:
    def settings(self, settings):
        return settings | {"use_memory": True}   # subject to sea_settings.PRECEDENCE_RULE

    def system_prompt(self, system_prompt):
        return system_prompt + "\n\nAnswer in British English."

    def tools(self, tools):
        return tools + [my_house_tool]

    def tool_call_hook(self, name, args):
        if name == "Bash" and "rm -rf" in str(args.get("command", "")):
            return refuse("Blocked: destructive command")
        return ALLOW
```

(The file's real `tools`, `llm_response_hook`, `llm_call_hook`, and
`tool_call_hook` bodies handle the two built-in rules described above:
`tools` resets the run's step count, records `self.has_summary_tool`,
and arms `_ask_for_rounds` when `Bash` is offered; `llm_response_hook`
reads each reply's `step` and notes whether the reply already declared
a round plan; `llm_call_hook` appends the one-time round-plan reminder
when omitted; and `tool_call_hook` enforces the ten-step `summary`
cadence.  Keep those lines when you edit the bodies and add yours
around them.)
A plain chat prompt still names no SEA and runs the bare `BaseSea`; a
`run_agent` or `run_parallel` call with an empty `agent` runs the
hidden `seas/sorcar/sorcar_sea.py` and is reported as `sorcar`.
`/xxx check` lists the methods a SEA adds on top of `BaseSea`, not the
base's own.

A model-picker SEA chosen on the tab (`bestrouter`, `autorouter`) is
applied before the SEA of every daemon-run task whose model names the
picker (`sea_commands.sea_layers`, `task_runner._picker_sea`): a
`/xxx` command typed into that tab, or a `run_agent` call that passes
the picker's name as `model`, runs its own SEA on top of the picker's
model, and the picker's methods are folded first, so a
SEA whose `system_prompt()` appends keeps the picker's routing
protocol while one that replaces the prompt (`/sh`) drops it.  A
`run_agent` or `run_parallel` child that inherits the tab's model
inherits the real model the picker resolved to, not the picker layer.
A class both share (a SEA that derives from the
tab's picker class, or a common ancestor) contributes once, in the
picker's place.  A `model` setting that names a picker entry is
resolved the same way: the run gets the picker's model (the default
model when it names none), never the picker's name.  A file must
define exactly one subclass of `BaseSea` of its own (an imported base
class does not count); none or several is an error (`load_sea`).  Do
not derive from a bundled channel SEA: the subclass would inherit the
channel's base class, workspace handling and credential-bound tools.

### Precedence

One rule decides every setting of a dispatched run
(`sea_settings.PRECEDENCE_RULE`, enforced by `locked_conflicts`; this
block is generated from the constant):

<!-- sea-docs: precedence -->
> For every setting of a sub-task: what the call passes explicitly (a `run_agent` / `run_parallel` argument or `options` key) wins, then the SEA's `settings()`, then what the calling task passes on (and, for `/<name>`, the chat panel's persisted settings), then the user's defaults. A SEA may list keys in `locked`: a call that passes a different value for a locked key is refused with an error, never silently overruled.
>
> For example, `/sh` declares `{"tool_profile": "bash", "locked": ["tool_profile"]}`, so `run_agent(agent="sh", task=..., tool_profile="review")` is refused with `Error: sh: the script locks tool_profile='bash' (asked for 'review')`, while `run_agent(agent="sh", task=..., model="gpt-5")` runs it with that model: `model` is not locked, so the explicit argument wins.
<!-- /sea-docs -->

Example of a refused call: `Error: sh: the script locks
tool_profile='bash' (asked for 'review')`.  A `/<name>` run in a tab
and a `run()` call with an `sea_path` pass nothing
explicitly (unless the `run()` call marks values `"explicit"` in its
`provenance` argument, as the dispatcher does), so there the SEA's
settings apply over the tab's or the client's values.  The `ran:` line of every sub-task result reports the
outcome: `inherited=` names the keys taken from the calling task,
`pinned=` the inherited or default values the SEA's `settings()`
replaced (`pinned=use_web_tools(True->False)` for `/sh` run from a
task with the browser); an explicit argument never appears there,
because it either won or was refused.  A `tools=review(inferred)`
says nobody named the profile and the sub-agent got `review` because
it is a reviewer (see `run_parallel`'s `tool_profile`).

One value stands above the rule: the Max budget the user sets by hand
in a tab's Task Info line.  The page sends it as `maxBudget` with
the message that starts the task, the daemon marks it `"user"` in the
command's `provenance` (`web_server._handle_submit`,
`run_config.set_user_budget`), and the task runs under exactly that
budget: a SEA's `max_budget`, locked or not, is not written over it
(`sea_apply.apply_run`; a lock guards a setting against the calls of
agents), a dispatch's `budgetCap` does not lower it
(`sea_apply.cap_budget`), the project's and the Settings sheet's
budgets give way to it, and the task's record calls it neither a
SEA's nor a default.  A message typed into a running task
(`appendUserMessage`) may carry a `maxBudget` of its own, which the
daemon keeps with the message (`task_runner._prompt_of`); the page
sends the tab's amount with a message that holds a `<task>` block and
none with a plain one.  The `<task>` blocks of a message run under
the budget the message was sent with, and so does a message no agent
read, which the daemon runs as the tab's next task; consecutive plain
messages of one sender that no agent read make one such task, under
the budget of the last of them that was sent with one
(`task_runner._pending_message_reruns`).  A `<task>` message sent
without one behind a task whose budget was the user's own runs under
the defaults again.  Such a task of plain messages of the run's
sender, none of which was sent with a budget, starts from the
finished run's command as it was submitted
(`TaskRunner._redispatch_leftover_prompts`), so it runs under the
`maxBudget` that command was sent with, the user's own included, and
not under an amount that a SEA gave the run or that the task was
given on the fly.  While
a task runs,
the page's `setTaskBudget` command changes its budget on the fly, for
that task alone (`commands._cmd_set_task_budget`, described with the
Task Info line's commands under "Tips").

The last tier, the user's defaults, has two layers under the daemon.
A chat can be in a project (the web app's Projects page; table
`projects` of `history.db`, `chat_summaries.project_id`), and a run
whose chat is in one reads the project's settings before
`config.json` and the key store.  A project can override
`default_work_dir`, `default_model`, `refusal_fallback_model`,
`max_budget`, `use_web_browser`,
`use_memory`, `compaction`, `summaries`, `chrome_bridge`,
`claude_code_use_subscription` and `codex_use_subscription`
(`projects.CONFIG_KEYS`) and any variable of
the key store (`API_KEY_ENV_VARS`); it stores only what differs from
the product's settings (`projects.settings_overrides`), so the rest
keeps following them.  It also keeps, for the page, what the "Sounds"
and "Notifications" groups of its panel say of its chats, which no
run reads (`projects._page_preferences`): a bool for each box
(`send_sound`, `finish_sound` and the older `victory_sound`, the one
box there was for both, which a page reads for each of the two the
project does not name, and in whose place a save that changes one of
the two stores both;
`notify_finished`, `notify_question`, `notify_desktop`), the id of a
clip for `send_sound_choice` and `finish_sound_choice` (1 to 32
characters of `a-z`, `0-9` and `-`) and a whole number from 0 to 100
for `sound_volume`, each stored as sent and left out when it is
anything else.  The page sends one only where the project's choice
differs from that of the browser it is saved in (`media/projects.js`
`collectSettings`), so a project without a choice follows each
browser's (how the page uses them is under `run()`'s `cron_job`
argument below).  The task runner resolves the project's settings
once the run
knows its chat (`TaskRunner._enter_project`, after `_apply_sea` has
written the SEA's settings on the command), so a `run()` argument, a
`run_agent` option and a SEA's `settings()` win over the project, and
the project wins over the Settings sheet: a `maxBudget` or
`useWebTools` the command does not carry is the project's
(`projects.config_with`), and so is an absent `useMemory`.  The
Compaction switch, the "Show/hide summaries" switch, the API keys,
the two subscription switches and the refusal fallback model (the
model a run continues on when its model refuses a request on content
policy, `model_families.refusal_fallback_model`) are
not carried on the command: the run reads them through a `Config`
overlay (`kiss.core.config.run_overlay`, filled from
`projects.overlay_fields`; a context variable, so two tasks of
different projects use different keys at the same time).  A project's
Compaction switch therefore stands in for the daemon's global one for
that run, which compacts only while that switch is on and its own
`compaction` is not `false`; a project's `summaries` decides the same
way whether its runs emit 10-step summaries — either via the `summary`
tool and its 10-step rule, or via the small-model `StepSummaries`
writer when the `summary` prompt-cache lever is enabled (off: neither,
so no token is spent on a summary;
`SorcarAgent.run` reads `summaries` once, under the overlay, builds
no `summary` tool, takes the name out of a tool profile's offer and
strips the rule from the run's system prompt with
`sorcar_agent.without_summary_rules`: the "Periodic Activity
Summaries" section of `SYSTEM.md` and every bullet of a SEA's prompt
that names both the `Steps:` footer and the `summary` tool, as the
routers, `merge` and `git_extract_knowledge` word it; such
a run records `summaries: false` in its `task_settings` event; the
global switch is `summaries` in `config.json`, applied as
`DEFAULT_CONFIG.summaries` by `apply_config_to_env`, and its default
is seeded from `KISS_SUMMARIES`, so `=0` in the environment opts out
until the switch is saved from the panel); the
run's model is built anew when the
overlay differs from the one the agent's model was built under; and
its shell commands and CLI children (`cc/`, `codex/`) find the
project's keys in their environment in place of the daemon's
(`run_overlay_env`).  A `run_agent` / `run_parallel` sub-task that
inherits the caller's chat id runs under the same project.  `run()`
has no project argument: a run is in the project its `chat_id` is in,
and a new chat is in none.  Each project lives in its own machine's
`history.db` (this daemon's or a registered machine's) and overrides
that machine's global settings.
The web page names a project of the chat's machine for a new chat with
`projectId` on its first `submit` (`""` for none; a project of another
machine is never sent, and a project that is gone leaves the chat
where it is).  For a registered `machine`, `RemoteTab._frame`
(`remote_tabs.py`) forwards `projectId` untouched, so that machine's
daemon puts the chat in that project and applies its settings
(`TaskRunner._enter_project`, `_apply_project_defaults`).  A
headless `run_sea()` and a library run read no project.
The daemon resolves both working directory and model on every run
(`TaskRunner._enter_project` and `_apply_project_defaults`).  The
model: an explicit `model` on the command wins first, then the
chat-level pick kept on the tab in `TabRegistry` (`pickedModel`,
`pickedModelMachine`, broadcast in `tabs_state` and cleared when the
tab switches to another chat), then the chat's project
(`default_model`), then the Settings sheet's global `default_model`
in `config.json`.  The folder of a task in no project: an explicit
`workDir` on the command, then the tab's `pickedWorkDir`, then the
global `work_dir`.  A task in a project runs in the project's
`default_work_dir`, else in the global `work_dir`, whatever folder
its command names or its tab picked (`projects.run_project` tells a
project that overrides nothing from no project); only a sub-agent
dispatch (`parentTaskId`) keeps the folder its command names.  On
this machine, the page shows the same rule: the folder drop-down of a
project's chat is locked on that folder (`tabFolderProjectId`,
`tabInProject`, `renderChatWorkDir`).  For a chat of a registered
machine in a project of that machine (`machineTabWorkDir`,
`renderChatWorkDir`), when the project sets a `default_work_dir`, the
strip shows that folder and is locked (disabled), with a tooltip
naming the folder and the machine, and Explorer, Source Control, the
Task Info folder row, terminals opened from the chat, and transcript
file links use it (`sidebarWorkDir`, `tabBrowseWorkDir`,
`transcriptFileWorkDir`); when that project sets no folder of its
own, the strip shows that machine's own folder, unlocked (a pick
changes that machine's folder, as for a chat in no project).  A
`submit` for a registered `machine` names that folder as
`machineWorkDir` (`machineTabWorkDir`): the forwarder sends it on as
the command's `workDir` (`RemoteTab._frame`) and drops a `workDir` of
the page, which is a path of this machine, and when the chat is in a
project on that machine, that daemon's `_apply_project_defaults` runs
the task in the project's `default_work_dir` (else that machine's
global `work_dir`).  A SEA's own `work_dir` setting
still replaces the settled folder; a relative one is anchored at it
(`sea_apply.calling_work_dir`).  At daemon start, `user_config.startup_work_dir`
resolves `--workdir`, stored `work_dir` (first folding in and
removing the retired `default_work_dir` key via
`_fold_default_work_dir_locked`), `$KISS_WORKDIR`, and then the user's
home directory (skipping file-system roots), storing the home
directory on a first installation; when `default_model` is empty,
`persistence._load_default_model` falls back to any legacy
`last_model` (no longer written), then `$KISS_MODEL`, then
`get_default_model`.  The daemon passes over a source that names a
model it does not offer (`AgentServer._offered_models`, the list of
the `models` reply; `_refresh_default_model`), `saveConfig` does not
store such a `default_model` (a `notice` to the sender, the other
fields saved), and a relative folder is refused by `pickWorkDir`,
`setWorkDir` and `saveConfig` and passed over as a project's.
`_refresh_default_model` returns that list and the default so
resolved, and the daemon adopts it as the machine's
(`AgentServer._default_model`).  A list that the settings, an API key
or a custom model was saved under (`_models_revision`) is built again
first: the older list would vouch for a model the save removed.  At
the end of a run in which an agent took the picker of its tab over,
the picker is handed back to the model picked in the tab, else the
default model of the run's project, else the machine's default
(`task_runner._own_model`; `restore_model_pick` sends nothing to a tab
whose picker no agent took over).  A
folder picked in the top strip on this machine sends `pickWorkDir`
(`tabId`, `workDir`, optional `isDefault`), which records or clears
`pickedWorkDir` on the tab, appends the folder to `recent_work_dirs`
and broadcasts `recentWorkDirs` without changing the global `work_dir`
(`setWorkDir` changes the global `work_dir`, and is still what a chat
on a registered remote machine sends with `machine`).

The Projects page speaks five commands, all also registered in
`sidebar_panels.MACHINE_FORWARDERS` so an optional `machine` forwards
them to that registered machine's daemon.  `getProjects` is answered
to the asking page with `projects` (every project, oldest first, as
`{id, name, description, settings, isPinned, createdAt, updatedAt}`
and the six keys `access.project_view` adds: `owner` (the `user` of
the project's row, `""` for every project `saveProject` creates),
`access` (`"owner"`), `sharedBy` (`""`), `sharedWith` (`0`),
`sharedAll` (`false`) and `sharedGroups` (`[]`); plus `chatProjects`,
chat id to project id); stamped `machine`,
`sidebar_panels.machine_projects_reply` forwards it on the machine's
default link lane (so lists stay ordered after writes; the remote
daemon's `_cmd_get_projects` echoes the link's `generation` via
`commands.link_answer`) and returns `projects` stamped `machine` and
`forwarded: true` (or `{type: "projects", error, machine,
forwarded: true}` on refusal or link error).  `saveProject`
(`project`: `id` for an update, `name`, `description`, `isPinned`,
the whole `settings` form, which an update may leave out to keep the
stored settings; `requestId`; and for an update `changed`, the list
of what it changes: `name`, `description`, `settings.<key>` for a
setting and `api_keys.<NAME>` for an API key.  The daemon writes
those, a named setting or key that is not carried being dropped, and
keeps the rest as stored, inside the transaction of the write: the
page sends what its user left alone from its copy of the project,
which is older than the row once another page or process has saved
it.  A page names what its user edited (not a choice it leaves out
of the settings on its own, being the browser's as well) and, in the
next save too, what its unconfirmed saves changed (`changesOf` in
`media/projects.js`).  An update without
`changed` replaces name, description and settings) is answered to
its sender with
`projectSaved` or with `projectError` (`A project needs a name.` for
a request without one, `This project no longer exists.` for a project
that is gone, `Could not save the project: …` when the write fails),
the name cut to 200 and the description to 2,000
characters; `deleteProject` and `setProjectPinned` (`pinned`) name a
`projectId`; each change is followed by a `projects` broadcast
without `chatProjects`.  `setChatProject` (`chatId`, `projectId`,
`""` for none) is broadcast as `chatProject`, and one that names a
project that is gone or fails to write is an `error` to its sender
(`code: "chat_project_refused"`, `chatId`, and any `moveId`, so the
page undoes the move it showed; `_refuse_project_write` also sends a
plain `error` to the sender when `deleteProject` or `setProjectPinned`
fails to write).  The four write commands
(`sidebar_panels.MACHINE_PROJECT_WRITES`: `saveProject`,
`deleteProject`, `setProjectPinned`, `setChatProject`) are forwarded
by `sidebar_panels.machine_project_write` on the machine's default
link lane and queued in `ServerApi.history_writes` so a
`tasks_updated` broadcast nudges every page to refresh merged history
and machine projects after a write:
`saveProject` uses `MachineLink.request(..., also="projectError")`
(both `projectSaved` and `projectError` echo the link's `generation`
via `commands.link_answer`) and returns the reply stamped `machine`
(without `forwarded`; an unregistered or unreachable machine or a
command refusal synthesises `projectError`
with `id`, `requestId`, `text` and `machine`); `deleteProject` and
`setProjectPinned` run with `taken=True`, returning nothing on
success or a `notice` (`text`, `tabId`) on refusal or failure; and
`setChatProject` runs with `taken=True`, returning `chatProject`
(`chatId`, `projectId`, `machine`, optional `moveId`) on success or
`error` (`code: "chat_project_refused"`, `chatId`, `machine`, `text`,
optional `moveId`) on refusal or failure.  On the Projects page
(`media/projects.js`, `media/main.js`), **New project** creates the
project on the machine shown in the top strip (`headerMachine`),
pre-filling from that machine's global settings (`projectDefaults`,
`requestMachineSettings`: `getConfig`, plus `getModels` when that
machine's models are not cached yet, both stamped `machine`) and
following changes to the top strip's machine drop-down until Save is
sent (`followMachine`); once a machine is registered, every project
panel shows `.project-machine` (rendered `On <machine>` via CSS
`::before`) over its name and fills its model, fallback-model and
folder pickers from `panel.dataset.machine` (`pickFieldMachine`).
In the CHATS list (`makeHistoryProjectPanel`, `makeTaskMachineLabel`),
a project of a registered machine shows that machine's name on a
second line under its own name (`.history-project-machine`, matching
the machine name on the second line of a task row or chat header that
ran on a registered machine; a project of this machine shows no second
line, just as this machine's tasks and chats omit the machine name on
theirs), and every project's "…" menu ends with the machine's name
(tooltip `On this machine` or `On machine <name>`, as a chat's menu
does); clicking the project's header opens a new chat in that project
on that machine (`openNewChatInProject`), and the **Machine** filter
narrows the listed projects to that machine
(`historyMachineListsProject`).  The page sends `setChatProject`
(stamped `machine` for a registered machine's chat) from three places
(`moveChatToProject` in `media/main.js`, which lists the chat in its
new place ahead of the daemon's answer): the project drop-down in
the top strip (`#chat-project`, `renderChatProject`, listing
"Default" and the projects of the chat's own machine for a chat on
any machine) for a chat the daemon has created (a new chat's project
goes with its first `submit`, above), the chat's menu in the CHATS
list ("Move to project" there lists only the projects of that chat's
own machine, `historyMoveTargets` / `listHistoryMoveTargets`:
`Move to <name>` for every other project on that machine and
"Remove from project" for a chat that is in one; a press on such a
line sends the move), and a drop in that list, while it groups its
chats by project, of a chat dragged by its header with the mouse or,
after a press of half a second, with a finger (`beginHistoryChatDrag`,
`historyDropProject`): on a project's panel of the same machine the
drop takes the chat into that project (a project of another machine
is no drop target), and on the rest of the list or on the "Remove
from project" bar (`historyDropBar`) under it out of the project it
is in.  A chat held by two machines (a `history.db` copied from one
to the other) is one panel of the CHATS list (`noteHistoryChatOwners`,
`historyChatOwner`, `historyGroupFor`): it stands for this
machine's copy when the list holds a task of it that ran here or a
listed project of this machine has the chat, and otherwise for the
copy of the machine its newest task ran on (of tasks launched at
once, the one the list has first); the panel is listed under the
project that copy's machine has the chat in, with the other copy's
tasks, its header opens that copy, its menu holds the buttons the
user has for that copy (`putHistoryOwnerButtons`: none of the
owner's where that machine says another user shared the chat), and a
move (drag, "Move to project") acts on it.
`projects` carries API keys, so it goes to this daemon's pages only
and never to a daemon-link peer, which gets the list only as the
reply to its own `getProjects` (`web_server.OWN_PAGES_EVENT_TYPES`).
`getHistory` with `project` (and `limit`, default
`HISTORY_PROJECT_PAGE`, 200) returns the task rows of that project's
chats, on this machine when `machine` is empty or fetched from that
registered machine alone via `machines.fetch_history` (with `project`
and `offset`) when `machine` names one (returning no rows under a
local `work_dir` filter, and returning `error` with no rows when
unreachable so the panel keeps what it has), and echoes `project` and
`limit`.  A page of everything takes
`limit` too (default `HISTORY_PAGE`, 50, and `HISTORY_MAX_PAGE`, 500,
at most) and echoes it: a CHATS list that does not fill its panel asks
for as many rows again as it holds, and a refresh asks in one request
for as many rows as the list has asked for so far.  Once the user has
scrolled the list, it asks as soon as less than a panel's height of
rows is left under the view for as many rows as fill the panel.  A
page that is granted fewer rows than its refresh asked for asks for
the rest and builds the list when all are in.  The browser keeps the
first `HISTORY_CACHE_ROWS`, 200, rows of the unfiltered list's page
one (`localStorage` key `sorcar-history-page1`,
`rememberHistoryPage`) and paints them into an empty unfiltered list
once per page load (`paintCachedHistory`): before the first request
goes out or, since 12-22, in a list that groups its chats by project,
when the daemon has listed its projects (the page asks for them before
it asks for the list), so that the rows are first drawn under the
panels of the projects and not pushed down by them; a daemon that
never lists its projects lists its chats with the first page.  Since
12-19 the kept page names the sign-in
it was listed for (`owner`, a 32-bit FNV-1a digest of the remote
password the daemon let the connection in with, left out on a page
let in without one, `historySignInTag`): a page kept for another
sign-in is dropped unpainted (`ownHistoryCache`), and when the
transport's `daemonStatus` finds the page under another sign-in than
before, or under none once the daemon refused it or ended its
session, the list is emptied (`noteHistorySignIn`).  Since 12-20 the
list keeps its place when live updates build it again
(`media/main.js`): the view on screen built again, a refresh of its
rows, gets its scroll offset back (unless the scroll to the task on
screen, which had waited for the task's row, ran in the build),
while another view (another
search text, another tag, machine or WORKDIR filter, another
grouping of the rows) starts at the list's top (`noteHistoryView`,
`historyViewKey`).
The list goes to the row of the task on screen, or to the header of
the folded panel that holds the row, its project's or else its chat's
(`historyShownFor`, `scrollIntoView({block: 'center'})`), when that
task becomes another one, when its chat moves to another project,
when it starts to run and when the view changes, never because a task
ended, and not at all while the user is at the list, that is while
their last key, press, turn of the wheel or touch was in it
(`noteHistoryInUse`, `setHistoryActiveTask`): rows they scroll
through, or one they press, stay where they are.  Which task row is
highlighted (`reportVisibleTask`, `updateVisibleTask`) follows the
task the reader is viewing: clicking a task pins its region until the
transcript scrolls away (`pinTaskRegion`, also when clicking a running
task lands at the end of its transcript via `landOpenedTranscript` or
when the scrollbar does not move), scrolling a multi-task transcript
to the end (`distanceFromBottom(O) <= 1`) highlights the last task
even when it is too short to fill the viewport unless a click pinned
another task, a spliced `.adjacent-task` neighbour falls back to its
own `dataset.taskId` when its saved settings omit one, and selecting a
sub-agent tab (`isSubagentTab`) keeps its root chat tab's main task
highlighted (`rootTabOf`).

Inheritance (`agent_dispatch.inherit_from_parent`) applies to every
dispatched script that is not a channel, unless the call's `inherit`
option is `false`: the `run_agent` or `run_parallel`
arguments the caller leaves empty are first filled from the calling
agent: its model (and its
`model_config`, but only when the sub-task runs the model the caller
runs now (the one a `set_model` switch left it on, whose
configuration replaced the launch model's with the name) and the
script's `model` setting does not pick the
model, because the script names none or the call passes `model`
itself: a script-chosen model runs with default provider routing),
its remaining budget, less what the still-running sub-tasks of its
*other* `run_agent` / `run_parallel` calls hold, divided by N+1 for
N sub-tasks (half for one `run_agent` call; the last share stays
reserved for the caller; a `wait="false"` child or a job left behind
by an expired `timeout` keeps the budget it was given reserved until
it finishes, and one whose dispatch ended with the sub-task possibly
still running — a Stop the daemon did not confirm, or a daemon
connection lost once the `run` was sent (`AgentJob.left_running`,
`agent_dispatch.may_still_run`) — keeps what it had not spent
reserved, since nothing charges its later spend, and stays the
caller's job even once its result is read, among the ones the
caller's guard names before a finish or a merge removes the worktree
under them (`live_agent_jobs`), until the daemon says that its run is
over: before the caller's remainder is shared with a new sub-task
(`launch_agent_job`), before that guard names the jobs still running
and on every `agent_job` call, the daemon is asked how each such run
ended (`agent_dispatch.settle_lost_jobs`, for a sub-task of this
daemon, since one on another machine has its rows there; it asks
through `daemon_client.outcome_of`, one recovery `resumeSession` on a
connection of its own, with 10 s for the whole round,
`daemon_client._OUTCOME_SECONDS`, and a job asked about at most every
5 s, `agent_dispatch._SETTLE_PAUSE_SECONDS`, so a daemon that does not
answer costs a call those 10 s once; the question, the charge and the
record of a job run on a thread of their own,
`_ask_and_settle_on_a_thread`, so a Stop of the caller ends the tool
call's wait and not the settlement, where one landing between the
daemon's answer and the record used to leave the job unsettled, or
claimed with its reservation lapsed and the rest of its spend charged
to nobody), and once the run is over the
caller is charged what it spent since, once and never as a credit,
the reservation lapses and the job's result is the sub-task's own,
unread (on 2026-12-13, 49 sub-tasks of two launches that lost their
connections ran to their ends on the daemon while their $1,613 stayed
reserved and refused every later sub-task of their caller):
an explicit `max_budget`, else the SEA's own
`max_budget` setting (the value the daemon pins the inherited share
to, `sea_apply.apply_run`, so that value, not the share, is what the
sub-task can spend, up to what the caller has left after its other
live jobs' reservations, the siblings of the job's own `run_parallel`
call included, divided among the call's sub-tasks not yet admitted
(`AgentJob.siblings`, `agent_dispatch._unreserved_share`): the
dispatch sends that bound as `budgetCap`
(`agent_dispatch.budget_cap_of`, `daemon_client.run_command`; none
for an `inherit: false` call) and
the daemon lowers the effective `maxBudget` to it after the SEA's
settings have applied, `sea_apply.cap_budget`, whoever named the
budget, the call, the SEA or the share (only a budget the user set by
hand in the Task Info line is left as it is,
`run_config.user_budget`), the SEA's settings, the
provenance marks and the `ran:` line untouched; the job's
reservation is lowered with it and bounds the cap in turn, never
more than what the job holds, since a remainder grown meanwhile may
already be granted to a call registered since; the budget a call or
its SEA names is admitted in the critical section that registers the
job, `_register_and_start`, lowered to its share of the unreserved
remainder or the job refused there before its thread starts, finished
with `Error: the <name> agent task could not run:
<BudgetExceededError>`, so a request never counts against another
call's admission before its own, two calls registered before either
ran cannot refuse each other over one remainder, and the siblings of
one `run_parallel` call that each name more than their part of the
remainder share it instead of overrunning it), is on its `AgentJob.budget` from registration
(`new_agent_job`), an inherited share once the job's thread resolves
it, and `agent_dispatch._inherited_budget` reads the live jobs, sums
their reservations (`reserved_budget`, the siblings of the job's own
`run_parallel` call included), divides what is left among the call's
sub-tasks still without a budget plus one for the caller
(`_unreserved_share`, capped at the call's even share of what other
calls leave so what a capped review sibling does not take stays with
the caller) and records the new share all under the job registry's
lock, so two concurrent children never each get the whole remainder,
the second one sees the first one's share, and a sub-task that
finishes in between is re-read rather than counted twice or dropped;
a call made while running
children hold all of it is refused with `BudgetExceededError`; a
read-only review the call gives no `max_budget` — `tool_profile="review"`,
or no profile and a task that reads as a review without asking for
changes — gets at most `fanout_guard.review_budget(task_spend(parent))`,
1/8 of what the calling task has spent so far (its own model calls,
including the live session, plus the spend of every sub-agent that has
ended) and at least $10, a cap on the inherited share (`budget_cap` of
`inherit_from_parent`, applied only when the budget is inherited) that
never raises it and that the dispatcher applies before the SEA's own
`max_budget` setting, which still takes precedence; because the spend is
the caller's, a review dispatched to another `machine` is capped the
same way), its
chat id (so the sub-task sees the conversation's earlier
tasks and results), its own replacement system prompt and appended
system-prompt text (the `system_prompt` / `add_to_system_prompt`
its run was given, so a run's extra system instructions constrain its
whole task tree; the classifier's
lite-vs-full choice is not among them, the sub-task is classified on
its own), the text appended to its own prompt, the extra tools its
own SEA added (so the tools the inherited system prompt
refers to exist; not into a run on the `none` profile), its web-tools
and memory settings,
and its live Docker container (`container:<id>`) or exec bridge
(`exec:<url>`), so a sandboxed task's children never reach the
host.  A sub-task starts
in the caller's current directory (the caller's worktree once it has
called `create_worktree`) and decides on its own whether to call
`create_worktree` before editing; the Task Settings block of its
system prompt names a scratch directory of its own, a private folder
inside the agents' temp directory (`<OS temp dir>/kiss-tmp/kiss-sub-…`
on the host, `/tmp/kiss-tmp/kiss-sub-…` in a container,
`SorcarAgent._scratch_dir`; see [Setting semantics](#setting-semantics)),
so siblings in one work directory do not share a scratch file; a
sub-agent whose container cannot create that folder gets the
container's `/tmp/kiss-tmp/<task-id>` (`/tmp/kiss-tmp` with no task
id) instead.  `run_parallel` children are
`run_agent` sub-tasks started by the same code
(`agent_dispatch.plan_run_agent`), so this is their table too (the
precedence rule above decides between the
inherited values and the SEA's).  A channel SEA (`agent="slack"`,
`agent="cron"`, ...) inherits none of these: it runs on the daemon's
default model and budget unless the call passes its own, and
`ChannelSea` locks its `work_dir` and the worker keys (`auto_classify`,
`use_web_tools`, `use_memory`), so a call whose `options` contradict
one is refused.

The model of the sub-task is judged against the caller's before it
starts (`agent_dispatch.family_verdict`).  A sub-agent on the caller's
own model at the caller's own reasoning effort
(`model_families.same_model_and_effort`: the route does not make a
model another one, so `openrouter/anthropic/claude-fable-5.2-max` is
`claude-fable-5-2-max` and a Bedrock model or inference-profile id is
the Claude or GPT model behind it, the one of the id Bedrock is
sent, which carries no effort suffix, while a Bedrock name sent to a
gateway, a `base_url` in the model configuration, is read as
written, so a regional id the catalog does not list takes neither
alias nor effort from the name behind it; a `MY_MODELS.json` model
with an endpoint of its own keeps the whole name it is registered
under and equals only itself, whatever bundled model it resembles,
since 12-20 only in a run that goes to that endpoint (one given no
model configuration, or framework flags alone, or a `base_url` that
is the registered endpoint once one trailing `/` is dropped from
each and all before the path, the scheme and the host, is in lower
case, `_endpoint_url`, which makes nothing else alike: a default
port written out, `:443`, is another endpoint), a registered name
sent to another `base_url`
being that gateway's model as any name sent there is, and one
given a provider setting without a `base_url` the model its name
stands for at that provider;
the effort does, and it is the one the tool turns of the run ask
the provider for, read as the agent and the adapter built for the
name read it, `_model_and_effort`: since 12-20 the `run_effort` of
the model configuration on a model whose entry carries a `thinking`
level (`model_info.run_effort`, the rule `KISSAgent._turn_effort`
sends by), else a `reasoning_effort` in the model
configuration, else the setting in the provider's own spelling
(`_asked_effort`: `reasoning.effort` for an OpenAI-compatible
adapter, where a key holding only nulls asks for the provider's
default, `output_config.effort` for the Anthropic, Bedrock and
Claude Code adapters), else the catalog effort of the name,
else, on the Codex CLI alone, the one a suffix the catalog does not
list names, so `codex/gpt-6-astra-xhigh` runs at `xhigh` and
`cc/opus-xhigh` is `cc/opus`; a Gemini model's is, since 12-20, the
level or the budget its adapter says its requests carry
(`gemini_model.sent_thinking_config`): a `reasoning_effort` of
`xhigh` or `max` is the
model's top level, `xhigh` where the catalog lists an `-xhigh` alias
of the model and `high` elsewhere,
`model_info.gemini_top_thinking_level`, so since 12-19
`gemini-4-neon-xhigh` and `gemini-4-neon-high` are two workers, and
a level or a budget of the caller's own `thinking_config` counts as
given; since 12-20 two runs of one model at one effort are still
two workers when they ask for another amount of thinking beside it
(`_thinking_of`: Anthropic's `thinking` parameter where it is not
the model's default, `_claude_thinking`, and the `max_tokens` and
`enabled` of a Responses request's `reasoning`, as OpenRouter takes
them), and model, effort and thinking are those of the request's
body: what the configuration's `extra_body` puts there (`model`,
`reasoning`, `reasoning_effort`, `output_config`, `thinking`; for
Gemini the `thinkingConfig` in the `extra_body` of `http_options`)
stands for what the adapter wrote, a level the route lowers is the
one it runs (`_level_run`: the Claude Code CLI and OpenRouter's
OpenAI models run a level the model lacks at the highest one the
catalog lists for it below, so `xhigh` on `cc/claude-opus-4-6` is
`high`), a Chat Completions request with tools carries no effort of
the adapter's to an endpoint known to refuse the two together
(`_chat_tool_turn`), only one that `extra_body` puts in its body,
and levels are compared in lower case, the name without the white
space around it, which the model factory, `model_info.model`, drops
since 12-20 as well) is
the same model with less context (the benchmark
trials of 2026-10-31 that fanned out passed 29% against 37% without),
so inside a task it is refused (`fanout_guard.same_model_conflict`,
prefixed with the resolved SEA's name, `sorcar` for an empty `agent`:
`Error: sorcar: a sub-agent on <model> is this task's own model at its
own effort, the same model with less context, and <shortfall>. Ways
out: do the work inline in this task; or name the disjoint
files/commands in each task of a run_parallel; or pass another model
or effort (model="<name>").`; `<name>` is the first of the strongest
configured model of another family, the caller's model at the nearest
other effort and the strong models of the caller's own family that
the rule lets through as the sub-task would run it
(`model_families.other_worker_model`: with its own `model_config`,
else with the caller's when the name is the caller's current model),
so no effort alias where that configuration sets the effort, never
the caller's own name, and the clause ends at `effort.` where
nothing configured differs) unless (i) the call is a fan-out of two or more tasks
over disjoint named pieces of work (`undivided_work` /
`named_pieces`: every task names a slash path, a directory ending in
`/`, a dotted module or file name, a URL or a backticked command, and
no piece is named by two tasks; scratch pieces (`tmp/…`, `/tmp/…`, or
under `kiss-tmp` or a sub-agent's private `kiss-sub-…` folder,
`is_scratch_piece`) and, in a
fan-out of three or more, pieces every task names (shared
instructions) do not count; a directory a task also names a more specific piece under
is context for that piece, not a claim on the directory, so `src/x/`
with `src/x/a.py` in one task and `src/x/` with `src/x/b.py` in the
other is no overlap, while a piece two tasks claim, and a directory
one task claims whole while the other claims a piece under it
(`src/x/` against `src/x/b.py` or `src/x/nested/`), are; the
shortfall names the task that names nothing of its own, or every pair
of tasks sharing a piece and up to three of the pieces each, in one
clause), (ii) the caller's own
task asks for sub-agents in so many words (`asks_for_sub_agents`:
"sub-agent", "sub-task", `run_parallel`, `run_agent`, "parallel
agents", "adversarial testing" / "training", "second opinion" or
"reviewer", case-insensitive), (iii) the call or the SEA's `model`
setting names another model or another effort of the caller's model,
whatever its vendor (the rule compared vendors until 2026-11-11 and
refused 29 launches of Fable 5.2 max by an Opus 5.5 medium caller),
(iv) the sub-task is a review, or (v) the call is a `run_agent` of a
SEA that overrides `system_prompt` (another agent, with rules and
often tools the caller lacks, so no work the caller can do inline: a
task that started such a command on its own model was refused on
2026-12-13 and changed its own model to get it through; a
`run_parallel` of such a SEA is judged like any other fan-out, by (i)
to (iv), and a SEA that only pins settings is a plain sub-agent).  A
family is the vendor that trained
the model whatever the route (`model_families.family_of`: a Claude
model called directly, through Bedrock, OpenRouter or the `cc/` CLI
is one family, and a GPT model on Bedrock,
`bedrock/us.openai.gpt-6-astra`, belongs to OpenAI's as `gpt-6-astra`
itself does).  A review that would run on the caller's family and that
neither the call's `model` nor the SEA's `model`
setting pinned (`tool_profile="review"`, or no profile and a task
that reads as a review without asking for changes) runs on the
strongest configured model of another family instead
(`second_opinion_model`, `model_families.other_family_model`, chosen
among `SECOND_OPINION_MODELS` — `gpt-6-astra`, `claude-opus-5-5`,
`gemini-3.1-pro-preview`, their `openrouter/...` twins,
`openrouter/deepseek/deepseek-v4-pro`, `cc/opus`, `codex/default`
and, last, the strongest `bedrock/` models the catalog
registers (the bare `BEDROCK_PREFIX` entry, resolved at lookup time:
`registered_bedrock_model(cheapest=False)`: a Bedrock id of the
Anthropic default model when one is registered, else the entry with
the highest output price; then the strongest Bedrock model of the
other family) — by the
first of another family whose provider has a credential; a reviewer
on the caller's own model shares its blind spots, and in the replay
of the benchmark's reviews a `DONE` from a reviewer of the agent's
own family was contradicted by the hidden tests in 29-30% of the
last reviews with Opus and in 66-67% with GPT-5.6 and DeepSeek),
and the `ran:` line says so after `model=`:
`(another family than the caller's, for a second opinion)`, or `(no
other family configured)` when the review had to stay on the
caller's family because no other family has a credential, `(no
other family configured: this daemon pins every task to its model)`
under a daemon that does (`model_families.task_model_pinned`).
Nothing is judged for a channel, an `inherit: false` call
(neither inherits a model), a sub-task on another `machine` (work
the caller cannot do inline here), or when either model is unknown.

### `description()` — mandatory, not a run parameter

| Method              | Return type         | Used by                                   |
|---------------------|---------------------|-------------------------------------------|
| `description(self)` | `str` (one sentence, non-empty) | `/<name> help` in the chat (`kiss.agents.sorcar.sea_commands`) |

Every SEA exposed as a command must define `description()`, returning
one sentence saying what the SEA does and how to use it (the `BaseSea`
default returns `""`, which is fine for a hidden base class).  It
is not a run parameter: `apply_sea()` ignores it and it
never reaches the command dict.  The slash-command registry calls it
when the prompt is `/<name> help` (the bare word `help`, any letter
case, nothing after it; `sea_commands.help_text_if_command`): the
daemon does not run the SEA and calls no model, it loads the class,
calls `description()` and posts the returned sentence as the task
result.  A `description()` that raises or returns something other than
a non-empty string yields a diagnostic instead
(`sea_commands.sea_description`).

A plain task the user wrote (typed, or an in-chat cron job's prompt)
also gets the sentence of every command it names, so a task told to
"use /write_paper" knows what the command does and how to call it: a
`/<name>` in its text or in the chat's earlier tasks (the ones
`build_chat_prompt` loads, even one the history digest drops for size;
at a text's start or after whitespace, an opening bracket, a quote or
Markdown emphasis; `~/x`, `a/x`, `/x/`, `/x.py`, `/x?q=1`, `/x#a` and
`[t](/x)` do not count) adds a ``- `/<name>`: <description()>`` line
under `# Slash commands the user named` after the task
(`sea_commands.named_commands_help`, called by
`ChatSorcarAgent.build_chat_prompt`).  A bare `/x` that fell back to a
plain prompt gets no block, so its SEA file stays executed once, and a
SEA whose file or `description()` is broken is left out.  So is one
whose script has not answered within the 15 s a prompt waits for all
the commands it names (`DESCRIPTION_TIMEOUT_SECONDS`), and with it the
commands named after it: each description is read on a thread of its
own, for the prompt that asks and one script by one thread at a time,
so a script that never returns holds one thread and no task, until it
is edited (two threads at most, however often it is edited without
answering: `DESCRIBERS_PER_SCRIPT`).  A SEA run and
a `run_agent` sub-task get no block either: they see the same chat, and
a SEA run told about its own command could call itself.

### `timeout` — optional, for SEAs that run longer than an hour

A `run_agent` or `run_parallel` call waits for its sub-task(s) for a
bounded time (`agent_dispatch.resolve_timeout`): an explicit `timeout`
argument wins; an empty one takes the SEA's `settings()["timeout"]`
when that is positive; with neither,
`DEFAULT_DISPATCH_TIMEOUT_SECONDS`, 3600 s.  When the bound expires
the sub-task is NOT stopped: it keeps running as an `agent_job` and
the call returns the job's id (`agent_job(id, "wait")` collects the
result, `agent_job(ids, "wait_any")` the result of whichever of several
finishes first, `"kill"` stops it; a job still running when the calling task
ends is killed).  A SEA whose runs may take longer than an hour
declares it so a caller is not handed a job id too early (`/write_paper` and `/write_patent`
6 h, `/review_paper` and `/review_patent` 2 h, `/revise_and_review_paper` 24 h); `/write`
pins the default
explicitly:

```python
DISPATCH_TIMEOUT_SECONDS = 3600.0


class WriteSea(BaseSea):
    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        return settings | {"timeout": DISPATCH_TIMEOUT_SECONDS}
```

The setting is read for every `run_agent` and `run_parallel` dispatch,
whatever spelling `agent` used (a path, a registered command name, a
channel name or `cron`): the dispatcher resolves the agent to its
script and reads that script's merged `settings()` before it waits.
The timeout has this one meaning everywhere — the seconds the call
blocks before returning the job id(s) — and never stops a child.  Not
a run parameter: the setting is staged on no wire field (the `timeout`
field of the `run` command carries the caller's own bound, which the
daemon records in the task's `task_settings` and checks against a
locked `timeout`, never a deadline of the child; see `timeout` and
`record_timeout` among the `run()` parameters without a `settings()`
key, below), and a `/xxx text` command,
which runs the SEA directly in the tab's own run, has no dispatch
timer at all.

### Running a SEA headless: `run_sea()`

`kiss.agents.sorcar.headless.run_sea(sea, task, ...)` runs a SEA in
the calling process — no daemon, no UI — through the daemon's SEA
evaluation and run path (`sea_layers` + `evaluate_sea` +
`SorcarAgent.run` with the SEA's settings, prompt and hooks) but
without a tab's settings: the web tools are off unless the SEA sets
`use_web_tools: true`, and a `tool_profile` of `none` strips the run
to `finish` plus what its `tools()` returns, as on the daemon.  It
first imports the `$KISS_HOME` key store (`api_keys.env.kpq`, plus any
plain lines still in `api_keys.env`) into
`os.environ` without writing anything (`load_api_keys_readonly`; a
missing store is empty, and one that cannot be read or opened on this
machine imports nothing and is logged, so keys already in the
environment serve),
then applies the settings saved in `$KISS_HOME/config.json` as the
daemon does at start-up (`apply_config_to_env(load_config())`: the
default `max_budget`, the Claude Code / Codex subscription switches,
the global Compaction switch, `compaction`, the global
"Show/hide summaries" switch, `summaries`, `refusal_fallback_model`,
and `voice_languages`), so a headless run
honours what the user saved instead of the declared defaults.
`budget_cap=<USD>` bounds the run's budget whatever the SEA's
`max_budget` setting names, and is the budget when neither the SEA
nor the caller names one: what a harness that runs scripts it did not
write may spend on one run (the judge of `/eta` replays a script
under it).
It returns a `SeaRunResult`: the
`result` text, `success`, the `error` that ended the run (`""` when it
returned), the `model` the run asked (the SEA's `model` setting, else
the caller's, else the configured default), `budget_used`,
`total_tokens_used`, `total_steps`, and
`trajectory_paths`, every trajectory file the run saved — the agent's
own and those of the helper agents it created (session executors,
the summarizer, the task classifier, ...), collected as they were
written, not guessed from their names.  A run writes trajectory files
only with `save_trajectories=True`; by default it writes none and
`trajectory_paths` is empty.  The collector is
`kiss.core.base.collecting_trajectories`, and it is the only way to
get a trajectory file: an agent constructed outside every such scope
saves none and makes no `.kiss.artifacts` directory.
`with collecting_trajectories() as scope:` makes every `Base` agent
constructed in the block — on the entering thread or on a tool thread
running under a copy of its context, so helper agents are included —
save its trajectory under `.kiss.artifacts/jobs/job_*/trajectories/`
and records the files in `scope.paths`, in write order;
`collecting_trajectories(save=False)` makes those agents save none;
scopes nest and the innermost applies; a child dispatched through
the daemon (`run_agent`, `run_parallel`) is another task, outside the
scope.  A benchmark harness or a training loop uses it in place
of the `SorcarAgent` / `evaluate_sea` internals:

```python
from kiss.agents.sorcar.headless import run_sea

outcome = run_sea(
    "weather", "What is the weather in Paris?", max_budget=0.5, save_trajectories=True
)
print(outcome.success, outcome.result)
for path in outcome.trajectory_paths:
    path.unlink()
```

`uv run python scripts/run_sea.py <sea> "<task>" [--work-dir DIR]
[-m MODEL] [-b USD] [--json] [--trajectories]` is the command-line
form (`--trajectories` writes the trajectory files, which it does not
by default): `<sea>` is a registered SEA name or a SEA file path; `-m`,
`--work-dir` and `-b` are the fallbacks for a SEA whose `model`,
`work_dir` or `max_budget` setting names none (the `run_sea()`
arguments of those names are the same fallbacks, as its docstring
says: there is no calling task here to pass anything explicitly);
`--work-dir`, the current directory by default, is also what a
relative `work_dir` setting is resolved against
(`sea_settings.anchored_work_dir`), as the calling task's directory
is under `run_agent`;
`--json` prints the whole `SeaRunResult`
as JSON (`trajectory_paths` as strings) where the default prints the
`finish` YAML (or the error), and the exit status is 0 when the
result's `success` is true, 1 otherwise; a SEA that fails to load
(`SeaError`) exits with the message.  The `run_agent` /
`run_parallel` tools need the daemon, so a SEA meant for headless runs
leaves the `agents` tool group out of its `tool_profile`.

### Running a SEA: `run_agent`, `run_parallel` and `/xxx` commands

A running agent dispatches a SEA with the `run_agent` tool
(`agent_dispatch.make_run_agent_tool`), or several at once with
`run_parallel` (`agent_dispatch.make_run_parallel_tool`), which is
`run_agent` made once per task:

```text
run_agent(task, agent="", model="", tool_profile="", max_budget="", timeout="", options="", wait="", machine="", description="")
run_parallel(tasks, agent="", model="", tool_profile="", max_budget="", timeout="", options="", description="")
agent_job(job_id, action="tail", timeout_seconds="")
```

`task` is the sub-task's task text (the SEA's `prompt(task)`, if
defined, turns it into the prompt); `description` is a title for the
call that the chat shows on the folded tool panel (`run_agent <description>`,
as the Bash panel does; `run_commands_parallel` takes the same argument)
and is ignored at run time; `options` is a JSON object in the
`settings()` vocabulary (`agent_dispatch.OPTION_TYPES`: every settings
key except the ones that describe a script, `locked` and `hidden`
(`sea_settings.META_SETTINGS`), and except the
four the tool takes as arguments, plus `inherit`, `workspace`, `add_to_prompt`
and `add_to_system_prompt`, the caller's text appended to the prompt
and the system prompt); `model`, `tool_profile`, `max_budget` and
`timeout` (number strings; a JSON number is read like its text,
`agent_dispatch._parse_number`, as is `agent_job`'s `timeout_seconds`,
`parse_wait_seconds`) are arguments only, and `options` refuses
those keys with a message naming the argument.  Every value given is
explicit: it wins over the SEA's settings, or is refused when the SEA
locks the key.  Each option replaces the inherited value (and the
SEA's, unless locked) of one key: `work_dir` (relative to
the calling task's directory; a leading `~` or `~user` is expanded,
`sea_settings.expand_user`, wherever a `work_dir` is written — a
`~user` that names no user is kept as written, as a shell keeps it,
and on Windows, which has no user database, a `~name` is kept as
written unless `name` equals, case-insensitively, the last component
of the current user's home directory, when it is expanded as
`os.path.expanduser` expands it), `chat_id`, `workspace` (the account of
a multi-account channel; refused for any SEA that is not a channel),
`model_config`, `inherit`, `auto_classify`, `use_web_tools`,
`use_memory`, `compaction` (`false`: the sub-task never compacts its
context; unset, it takes the caller's), `docker_image`,
`add_to_prompt` and `add_to_system_prompt`, e.g. `'{"use_web_tools":
false}'`.  `wait="false"`
returns with a job id as soon as the sub-task's tab exists (its
initial `status running=true`, so the spawn lands inside the call's
time window on every surface), the dispatch has already failed (then
the error is the answer), or a 30 s start grace
(`agent_dispatch._JOB_START_GRACE_SECONDS`) has passed; the dispatch
runs in a daemon thread
of the calling process (`agent_dispatch.launch_agent_job`), its spend
is bound to the calling run's usage epoch (a finished child's cost
is folded into the caller's task, and the `Budget:` figure of the
usage line the caller's model reads reports the task's cumulative
spend, earlier sessions and sub-agents included, against the task's
cap; `RelentlessAgent._budget_status`, installed as
`KISSAgent.budget_status_hook`, recomputes it after every tool call,
so a SEA's prompt must not add a child's reported cost again; the
spend of the helper calls made on the run's behalf — a side call
such as the commit message, the vision model that describes an
attachment for a model that cannot see — is attributed the same way,
`sorcar_agent._attribute_sub_usage` and `Model.helper_usage`, each
keyed per call, so a retry or a stop never
bills one twice and a session hand-off carries the record along, and
a helper call that ends after its run billed for the last time (a
picture still being described when a forced Stop abandoned the call or,
since 2026-12-27, an OpenRouter generation record fetched in the
background after a stream was cut before reporting usage)
is charged to the run's task all the same, once per key, through the
run's `late_helper_charge_hook`
(`SorcarAgent._charge_late_helper_call`); a
child run on another machine, `machine=<name>`, keeps its row there,
and what that row spends after the dispatch returned — an `/ask`
answer, a Task Progress update finishing after it — is fetched from the machine
(`getTaskUsage`, `task_update.sync_remote_subtask_usage`, never
periodic: run only when a first-page CHATS refresh, a Spend refresh or
another daemon's usage request starts one, `start_remote_usage_sync`,
at most one at a time, over the sub-agents recorded in the last
`REMOTE_USAGE_WINDOW_S`, 7 days, widened to every recorded one when
the machine's last full sweep is `REMOTE_USAGE_FULL_SWEEP_S`, an hour,
or more ago)
and the growth over the caller's record of it,
`persistence._charge_remote_subtask`, charged to the caller and its
finished ancestors once: the share a still-running row owes is kept
in `remote_charges` and banked on its live agent under the key
`remote:<id>` (`task_update._bank_remote_charge`), one that arrived
while no live agent held the row is banked by the row's final save
(`ChatSorcarAgent._bank_pending_remote_charges`), and the final save
or orphan recovery settles what the row's totals do not hold yet into
the row exactly once, `persistence._settle_remote_charges`, a repeated
snapshot of the ledger re-settling the retained charges rather than
overwriting them), the budget
it was given stays reserved against the caller's remainder until it
finishes (`AgentJob.budget`, see [Precedence](#precedence)), and only
the calling agent's `agent_job` tool sees the job: `agent_job(job_id, "wait")`
blocks for its result, `"tail"` reports whether it still runs,
`"kill"` sets the job's cancel event, which `daemon_client.run`'s read
loop turns into a stop of the sub-task confirmed by its terminal
status (an unconfirmed stop is reported as such, never as "stopped"),
and `agent_job(ids, "wait_any")` (`agent_dispatch.wait_any_agent_job`;
`ids` is several job ids separated by commas or spaces, or empty for
every job of the task) blocks until any of the named jobs whose result
the tool has not returned yet finishes, or `timeout_seconds` pass, and
returns the results of all that have — a lead line `Finished: <ids>;
running: <ids or none>.` then one section per job opened by `Job <id>
(<name> agent task) finished:` — so a follow-up (a reviewer, a re-fix)
starts as soon as its job returns instead of after the slowest of a
wave; the unread-results note of `Bash(until=)` and `bash_job` is the
same call.  A result any action has returned is marked `AgentJob.reported`
and never returned by `wait_any` again (a `wait_any` on jobs all
reported says so; one that times out says `None of <ids> finished
within <N>s; they are still running. agent_job('', 'wait_any') waits
again.`; an unknown id, or a task with no
job, is an `Error:`), and the mark is set only once the text to return
exists, so an interrupt before that leaves the result for the next
call.  The poll runs in `_JOB_WAKE_SECONDS` slices like a plain wait, so
a Stop lands; the job notice a timed-out `run_agent` returns names the
action.  Every `agent_job` call first runs the settlement check
(`agent_dispatch.settle_lost_jobs`, see [Precedence](#precedence)):
the daemon is asked how the run of each job left possibly running by
a lost connection or an unconfirmed Stop ended, except a sub-task on
another machine, a job asked about in the last 5 s and the jobs the
round's 10 s leave no time for.  A job whose run is over gets the
sub-task's own result in place of the error it held, marked unread
again (`AgentJob.reported` and `nudged` cleared), so a `wait_any`
returns it and the unread-results note names it once more.
When the `run_agent` or `run_parallel` call itself is interrupted,
by its Stop button or because the calling task stops, every child it
started is cancelled too (`agent_dispatch._abandon_job`); the call
does not wait for them, so the Stop stays prompt, and the run's end
(`kill_jobs_of`) collects what is left.
`agent` names WHICH agent to run; every spelling resolves to one
SEA path and takes the same dispatch
(`agent_dispatch.resolve_agent` tries, in order):

1. empty, or a generic label a model may invent (`general`,
   `assistant`, `default`, ...; not `worker`, which is a base class, and
   not `reviewer`, which is refused with "pass `tool_profile="review"`"
   because a reviewer is a toolset, not an agent): the plain
   sub-agent, `seas/sorcar/sorcar_sea.py`;
2. a path (`sea_files.is_sea_path`: any suffix in `SEA_SUFFIXES` or a
   path separator): that SEA file, a
   relative path resolved against the calling task's work directory;
3. a registered slash-command name (case, spaces, hyphens and
   underscores are ignored, so "Home Assistant" is `homeassistant`):
   a bundled SEA (`write_paper`, `sh`), a channel
   (`third_party_agents/<name>/<name>_sea.py`), `cron`
   (`sea_commands.BUILTIN_COMMANDS`, the scheduled-automations agent
   `kiss.agents.sorcar.cron_agent`) or a `SEAS.md` folder: that
   command's script, located by path.  The calling process executes
   the script once, reads its class (a `ChannelSea` or not) and folds
   `settings()` over its class chain to read the effective settings
   (`sea_commands.load_sea` and `base_settings`, in
   `agent_dispatch.plan_run_agent`: the `timeout`, `work_dir` and `locked`
   the dispatch needs); the run itself, with the prompt, system-prompt
   and tool methods, happens on the daemon.

Anything else returns `Error: unknown agent '...' — not a registered
slash command and not a path to a .py SEA file or a compiled SEA.` with
the closest
command and the registered commands.  The sub-task is reported under
the resolved name: the command name, else the script's file stem
without `_sea`.

A `/xxx text` prompt typed into a chat tab is NOT a dispatch: the
daemon (`task_runner._apply_sea`, via `sea_commands.slash_command`)
runs the SEA `xxx` directly in the tab's own run, with `text` as the
prompt and the SEA's path as the run's `seaPath`, so the SEA's
settings, system prompt and tools apply to that very run; there is no
relay LLM turn and no nested sub-agent tab, and the raw `/xxx text`
line stays what the task panel and the chat history show
(`displayPrompt`).  A bare `/xxx` runs the SEA on the empty task
when its `prompt()` turns that into text (a default task, as `/sync`
has); when the SEA passes the empty task through (the stock
`BaseSea`), the bare command stays an ordinary prompt without the
SEA, on the tab's prior SEA or picker SEA if any.  The SEA's file is
executed once either way: `slash_command` only splits the prompt,
and the daemon reads whether a default task exists off the layers it
has already loaded (`load_layers(..., loaded=layers)` reuses them for
the fallback).  The run's start status (`status running=true`, with
`startTs` and the client's run token) is broadcast BEFORE the
script's overrides run: they are untrusted code of unbounded
duration and the chat is already busy, so every surface shows the
tab running from there on, and a script that fails to load fails the
task through the ordinary handler, result then end status.
`startTs` is the time the run was admitted (`AgentState.run_start_ms`),
the same in every status that shows the run, to a viewer and on a
replay alike.  The page sends it back with a Stop (`runStartTs`): a
Stop is sent once, and one held back by a dropped connection can
arrive when the tab runs its next task.  A Stop that names another
run than the one the tab shows stops nothing; its sender gets
`stop_ack` with `accepted: false, stale: true` and the status of the
run the tab shows (`_cmd_stop`), so its next Stop is for that run.  A
Stop that names no start (a status that carried none, a client other
than the page) is not refused this way, nor is one that reaches a
state without a stamp, a sub-agent's
(`commands._stop_names_another_run`).  A Stop without a run token is
for the running task the tab shows, if any, which need not be the
run the tab launched (`_resolve_running_state`): in a tab that views
a task another tab launched it stops that task, and in a tab resumed
onto another chat than its own run's it stops that chat's task, or
nothing when that chat runs none, never the run the tab no longer
shows.  The stop of a `daemon_client.run` names its run by the run
token (`taskId`) and stops that run alone, whatever the tab shows.
`/xxx help` answers with `description()` without
running anything (and the `<task>` follow-ups typed while
`description()` ran are run next, see `_end_run_before_loop`
below); `/xxx check` loads the class and answers with the
classes of its inheritance chain, effective settings, model,
the tools `tools()` adds, the methods it defines and the prompt for a
sample task, or the first error (`sea_commands.sea_check`).  A
model-picker SEA (`bestrouter`) selected on the
tab is applied before `/sh` under `/sh ...`: `/sh`'s own `seaPath`
stays, on the picker's model (`/sh` replaces the system prompt, so
the picker's routing protocol does not reach it; a SEA that appends
keeps it).

`run_agent(..., machine="box")` runs the sub-task on a registered
remote machine (`/machine add`; `machine` is its name or its host/IP
address, `machines.find_machine`; this machine's own name, `localhost`
or one of its addresses, `machines.is_local_machine`, is an ordinary
local call), with that machine's tools, files and models.  The call is the same dispatch: the SEA is resolved and
its settings checked here, and the `run` command goes to the local
daemon with a `machine` field, which `server.remote_tabs` forwards to
the machine's daemon over the registered link and whose frames it
relays back, as it does for a chat tab bound to a machine (a `submit`
or `appendUserMessage` typed into a bound tab, `remote_tabs.TYPED_COMMANDS`,
is also written to this daemon's `steer_inputs` table,
`persistence._record_steer_input`, with the address it was sent under
in its `user` column (a text typed again takes the later address),
before it is handed to the machine:
the task row and the steer echo are the machine's, and the composer
history that `inputHistory` builds (ArrowUp/ArrowDown, ghost
completions, the `/` popup's order) reads only this daemon's database
(leaving out texts longer than `persistence.INPUT_HISTORY_TEXT_CHARS`,
4,000 characters, which stay persisted, a task prompt in its Chats
row, a steering message in `steer_inputs` alone: a pasted document
is not something the arrow keys recall, and a hundred of them made the
list a fresh page downloads two megabytes),
and `server/prompt_vocabulary.py` likewise reads this daemon's
top-level `task_history` prompts and `steer_inputs`
(`autocomplete._complete_many` emits `word` suggestions, shown under
"From your tasks", from an in-memory sorted index of their words and
symbols; a background thread brings the index up to date, and a
completion request only wakes it when SQLite's `PRAGMA data_version`
moved: the request itself never reads the history, so the words of a
prompt are offered a moment after it is stored; the composer's "Turn
off autocomplete" button, left of Save, is the page's own, kept per
browser as `kissAutocomplete` in `localStorage`: turned off, the page
sends no `complete` for the ghost text and the suggestion list, while
the `@` file list and the `/` command list still ask; the page's
other boxes for free text ask the same `complete` for their ghost
text under a tab id of their own, `text-autocomplete-<n>`, each kind
of box with its own on/off button, `kissAutocomplete:<kind>`, and
complete after `@` the e-mail addresses the page has been given
(`TextAutocomplete.setPeople`, which no script of the page calls, so
`@` opens no list in them), with no command,
`media/textAutocomplete.js`),
so a prompt or a `/ask` line typed there would otherwise be forgotten;
a `run` and a `userAnswer` are not recorded, and a refused local write
is logged as a warning rather than failing the command).  What
differs is what travels: the SEA runs as the machine's own copy (a
registered command by its name, the run's `seaCommand`, which the
machine's daemon resolves to its own copy in `task_runner._apply_sea` and
refuses when it has none; the default agent as the machine's plain
run; a SEA path (`.py` or compiled build recognised by
`sea_files.is_sea_path`) at the same path there), the
`work_dir` option is a path on the machine as given (empty: its
configured folder; the SEA's own `work_dir` setting, a path here, is
not sent), the task's paths are not rewritten, and the caller's chat,
container and extra tools, which name nothing there, are not
inherited (its model, budget share, prompt suffixes and model
configuration are).  The forwarded `parentTaskId`/`parentTabId` make
it a sub-agent run on the remote daemon too: no top-level tab on
either daemon, the `new_tab` it broadcasts is relayed (once the run's
own frames have told its task id, since the remote announces other
sub-agent runs on the same stream) under the caller's tab, so every
surface here opens the nested sub-agent tab,
streams its transcript (a forwarded `resumeSession`) and closes it on
the relayed `subagentDone` (a link lost meanwhile, or the caller's
tab leaving the stream on a `newChat`, a re-bind or a resume into it,
ends those tabs with a `subagentDone` of this daemon's, so none spins
for good, and a lost link refuses the bound tab's own run with a
`status running:false` stamped `lost: <machine>` before the
`prompt_refused` error, since the task may still be running there,
which `daemon_client.run` raises as `ConnectionLostError` rather than
taking for the task's end; one a client bound to a stream of its own
meanwhile is left to it); a surface
connecting while it runs gets
the same `new_tab` from `RemoteTabs.replay_to`, and one connecting
after the sub-agent finished gets its `subagentDone` again
(`RemoteTab.closed_tabs`: kept per sub-agent tab from the relayed end,
which also takes the tab off the stream, `RemoteTabs.end_sub_tab`, since
no page answers a `subagentDone` with a `closeTab` any more, until the tab
shows something else — a resume into it, a new chat, a bind — or the
stream retires), since a page that was away when the child finished
still has its tab and would otherwise show it spinning for good.  The result's `ran:`
line ends with `machine=<name>`; an unregistered name or host is
refused with the registered names before anything runs, as is a run
whose tab is not already bound to that machine when the thread that
warms the machine's view stream cannot start (`<machine>: the stream could not start: out
of threads`, `RemoteTabs._bind`).  The command names the machine twice:
by `machine`, its registered name, and by `machineId`, its key,
or its address for an entry an older version
wrote, which has no key until it is reached
(`agent_dispatch.plan_run_agent`, read once, when the dispatch is planned).
A name that is another machine's by the time the tab binds is refused
(`<name> names another machine than when the task was sent`).

The Terminal and Browser tiles of the side panel's Apps section
(`#meta-launcher-section`; `#terminal-btn` and `#browser-btn`, moved
from the strip under that panel on 12-15) open, for a chat bound to a
machine,
the shell, or the page, on that machine (`server.remote_views`): the
webapp stamps `terminalOpen`/`browserOpen` with `machine`, and
`RemoteViews` keeps one authenticated stream per machine in use
(opened on the first such command or when a chat tab is bound to the
machine, `RemoteViews.bind` from `RemoteTabs._bind`, which starts the
stream's handshake in a background thread, `RemoteViews.warm`, as
the bind begins, alongside the tab's own stream rather than after it,
so a chat opened from the machine waits for one round of TLS and
login handshakes, not two; `_bind` joins that thread and `release`s
the stream, which closes it only when the bind was refused or stood
down and left it idle and unbound, before `open_for`; closed once
it carries no terminal or page and no tab is bound there), forwarding
the terminal and browser commands without
`connId`/`machine` and relaying the machine's `terminal*` and browser
events back stamped `machine`
(`RemoteViewStream._relay_frame` drops any frame already carrying
`machine`, so mutually registered daemons do not bounce each other's
relayed tabs back and forth).  A terminal's events go to the
connection that opened it (a dropped connection's shell is hung up
after the terminal grace period unless a reload claims it first —
`SIGHUP` to the shell's process group, and one still alive 2 s later
is killed together with its foreground job, which runs in a process
group of its own that an ignored `SIGHUP` never reached and would
otherwise keep running, holding the pty, reachable from no tab; a
shell not collected 2 s after its `SIGKILL`, stuck in the kernel, is
given up on and reported as killed, so its session ends and its tab
and pty are free, while a thread that only waits collects its exit
whenever it comes, `TerminalService._reap`; a
reopen that arrives once the hang-up has started waits for that
session to end and then starts a fresh shell, so the old shell's exit
is not reported under the new page; one whose old session is still
there after 4 s starts no shell and gets `The previous shell is still
closing; try again.`); a page's
tab id is namespaced `browser__N@machine`, so a tab-addressed browser
command finds its machine from the id, its frames go to the local
connections whose last `browserViewport` for the tab was visible
(`{tab_id, width, height, scale, visible}`: the CSS size a viewer
shows the page at and `scale`, the device pixels its screen has per
CSS pixel, `window.devicePixelRatio`, sent again when either changes
and forwarded to the machine as sent; the page takes the size of the
viewer that reported last, each side cut to 16,384 CSS pixels
(`browser_tab._MAX_VIEWPORT_SIDE`), as its viewport and is streamed at that
viewer's scale, at most 3 and at most what keeps a frame within the
pixels of a 4K screen, and never less than 1, so a viewer larger than
that at scale 1 is streamed at 1,
`browser_tab._frame_scale`, so a frame has one pixel per device pixel
of that screen while its `width`/`height` stay the page's CSS size,
which pointer positions are sent in; a surface or a machine's daemon
from before the field streams at scale 1, as every viewer did when a
frame stretched over the 2x2 device pixels of a HiDPI screen looked
grainy; `BrowserTabService._fit` draws the page of a browser nobody
looks at, headless or on the virtual display, that many times larger,
and `server.cdp_relay.CdpRelay`, the DevTools endpoint an agent that
drives the page attaches to, `open_for_agent`, keeps the agent's
pointer positions and screenshots in CSS pixels (for sessions attached
with `flatten`, as Playwright attaches them) and, like the browser's
own endpoint, refuses a handshake that carries an `Origin`; a browser
on a real desktop is drawn by its display and streamed at up to the
viewer's scale; each frame acknowledged to the machine as it arrives,
`browserFrameAck`, and paced per viewer by
`server.frame_flow.FrameFlow`, which the local `BrowserTabService`
uses for its own viewers too: at most `MAX_IN_FLIGHT` (2) frames
await a viewer's acknowledgement, the newest frame produced meanwhile
is held back and goes out on the acknowledgement, a resize keeps the
viewer's frames in flight on its account, and a viewer that never
acknowledges, an older surface, has a frame counted as delivered after
`ACK_GRACE` (5 s), so a slow link carries the latest picture at its
own pace instead of a backlog that delayed the link's keepalive and
lost the stream), as does its `browserTouch` (the answer to a
`browserInput` of `kind: "touch"`, the point where a viewer's finger
went down: `{tab_id, id, scrollsLeft}`, whether a drag to the right
from there would scroll something on the page — the element under
the point, an ancestor through open shadow roots and slots, the
window, or the page an iframe there embeds, cross-origin included;
`true` as well on what a plugin draws, an `<embed>` or `<object>`,
since nothing can look into it — so that the webapp's phone layout
turns such a drag into its swipe back to the chat only when the
page had nothing to scroll that way, within 600 ms of the swipe;
`BrowserTabService._answer_touch`, `_scrolls_left`, every viewer
told and the `id` naming whose finger it was), and
its `openBrowserTab` goes to every client (the focused reply to a
`browserOpen` to its requester alone; a focused one nobody asked for
is the machine's agent calling for the user, `show_browser`, and
every surface here switches to it as the machine's own would).  A
stream that opens sends `browserList` in the name of this machine's
owner, answered with the machine's `browserTabs` snapshot, or with an
`error` by an older daemon or one whose owner is somebody else (the
stream turns a refusal into a `browserError` when a `browserOpen`
waits, and otherwise drops it): the pages open there before the
stream are shown here unfocused.  A connection that a registered
machine's key admitted is sent a user's events only once a command of
it was admitted for that user (which `browserList` does for the owner
once answered), and a machine's link gets the replies to its requests
and nothing else.  `replay_to`
tells a connecting client the known remote pages in one
`browserTabs {remote: true, tabs}` snapshot, each tab stamped
`machine`; a lost stream ends its terminals with a `terminalError`
naming the machine and closes its pages everywhere, and is opened
again after `REOPEN_DELAY` while a tab is still bound to the machine.
`RemoteViews.bind` only records the binding (under `RemoteTabs`'
registry lock, in the registry's order; `_announce` drops a binding
the registry has moved past, and a `ready` is told every binding
under the same lock); `RemoteTabs`
then opens the stream (`open_for`, before the run is forwarded, so
the page its agent opens finds the stream subscribed) or releases the
previous one (`release`); `close_all` fences every later registration.

`run_parallel(tasks, ..., agent=...)` is N `run_agent` calls
(`agent_dispatch.run_agents_parallel`; `tasks` is a JSON array of
non-empty strings, `fanout_guard.parse_tasks_json`, which
`run_commands_parallel` shares for `commands`; the decoder is lenient
(`_decode_json_leniently`): raw control characters and newlines inside
a string are accepted (`strict=False`), and when decoding still fails
it retries after doubling every lone backslash that begins no JSON
escape (grep's `\|`, `\(`); the error of one that still does not
decode says where decoding stopped, as a rule a double quote
inside a string not written `\"`, that a shell substitution such as
`$(cat file)` is never expanded, or that text that is no array must
be one, and an array that is empty, nests past the decoder's depth or
holds a non-string or blank member is refused too): one plan per
task with the same `agent`, arguments and `options` (the SEA is
resolved, loaded and checked once, by the first task's
`plan_run_agent`; `sibling_plan` re-makes for each other task what
depends on its text, the prompt and the model verdict, of which a
call has two at most, one for its read-only reviews and one for the
rest; and every task is planned before any child starts, so a refused
task starts none), so every child is
a daemon sub-task in its own tab, what `run_agent` would
start, under the same precedence rule and the same inheritance table
(the caller's remaining budget is shared among the N children plus the
caller); its `prompt(task)` shapes each child's prompt, its
system-prompt texts, tools and hooks apply on the daemon.  Every
`options` key `run_agent` takes is accepted here too — `auto_classify`,
`chat_id`, `workspace` and a channel SEA included — and
`inherit: false` makes the children take nothing
from the caller, their budget included (each then gets the explicit
`max_budget`, else the SEA's, else the daemon default, exactly like a
`run_agent` child).  The call blocks for the one
`timeout` (argument > the SEA's setting > 3600) and returns a YAML
list with one entry per task: the child's result text or, for a child
still running at that point, its `agent_job` notice; no child is
stopped by the timeout.  On the host, a list longer than the daemon's
`tool_output_max_chars` is written to `tool-out/<tag>-agents.txt`
in the caller's scratch dir (`useful_tools.spill_report`; a caller
whose tools run in a container or behind an exec bridge gets the
whole list) and the call returns its digest instead
(`agent_dispatch.digest_agent_results`: one `[i/N] ok|FAILED: <first
200 characters of the summary>` line per child, `running (job <id>)`
for one not finished, `FAILED: <the error>` for one whose dispatch
could not run and so has neither a result nor a job).  The `summary`
of every sub-task result
(`run_agent`, `agent_job` and each `run_parallel` entry alike,
`agent_dispatch.format_dispatch_result`) of a child that ran several
sessions (a hand-off, see [Refusals and session
hand-off](#refusals-and-session-hand-off)) is the final session's
summary alone, opened with `(the last of N sessions; the earlier
sessions' handoff notes are in the task's stored result)`
(`agent_dispatch.result_summary`): the `<h3>Previous Session N</h3>`
notes stay in the stored result for the user.

### `system_prompt()`, `register_as_model()` and `on_picked_as_model()` — model routing SEAs

| Method                         | Return type | Effect                                                     |
|--------------------------------|-------------|------------------------------------------------------------|
| `system_prompt(self, system_prompt)` | `str` | the run's system prompt; `system_prompt + "\n\n" + PROTOCOL` **adds** the protocol after what is already there |
| `register_as_model(self)`      | `bool`      | `True` lists the SEA in the model picker under its command name |
| `on_picked_as_model(self, work_dir)` | `str` | hook run once per run whose model is the SEA; the returned text is logged |

A model-routing SEA's `system_prompt()` carries its *model routing
protocol*: it appends the protocol to the system prompt it receives
(the base prompt plus the caller's `appendToSystemPrompt` text, or the
channel preamble), separated by a blank line.  Because it returns the
received text plus a suffix, the caller's own additions survive.  The
result is this run's prompt only: a sub-agent gets the protocol when
its own layers include the picker (a `/xxx` command typed into the
picker's tab, or a `run_agent` call that names the picker as its
`model`), not by inheritance: a child that inherits the tab's model
gets the real model the picker resolved to.
`register_as_model()` is a registry flag,
not a run parameter: `kiss.agents.sorcar.sea_commands.model_seas()`
lists every registered SEA whose `register_as_model()` returns `True`
(the verdict is cached per script, stamped with the mtime, size and
inode of the script and of every file its class derives from
(`_base_stamps`), a mixin's or a library's that has no
`register_as_model` included, since one edited to gain the method, or
to regain it, changes the verdict —
a base named by command, `sea_class("name")`, as it was read before
the load ran and with the script the name resolved to, an imported
base as found once the load has returned — so
an edit of a custom base alone, `class X(sea_class(...))`, one of a
command-named base made while the load was in flight, or a
re-registration of the command is re-read; a base the script imports
the ordinary way, `from parent_sea import Parent`, which Python would
execute once per process, is re-executed from its current
source once it changed, `sea_settings.refresh_imported_module` — not
`importlib.reload`, which would run the bytecode cached for an
earlier revision of the same size and second; each run in a fresh
`types.ModuleType` that is named in `sys.modules` while its source
runs, under the module's import lock with its spec marked
initializing, so an `import` on another thread waits for the run
instead of reading a half-run module (`sea_settings._run_imported`);
a run that raises puts the old module back, so it publishes nothing
and the globals of a class another task is running are never
half-rewritten under it; for a submodule, the attribute of its package
that `from package import parent` reads is rebound only once every
module ran through; a module another thread is still importing is
not waited for — it is left as that import leaves it under a revision
no file has (`_MID_IMPORT`), and the next call tries again;
never a module of the
kiss package itself — before the script runs, then every base of the
loaded class root first (`_refresh_bases`), and the script is loaded
again when its class still derives from a superseded one
(`_superseded`), so the stamp describes the class the script derives
from; the pass before the script runs re-executes every watched file
that changed, a plain mixin's or a library's included, and the pass
after the load only the bases with a say in the registration, a SEA
class or any class that has the method (`_registration_base`), so an
unchanged library's module does not run a second time for a script
that merely derives from it;
only a script whose source (or `.declarations.json` sidecar) mentions
`register_as_model` or derives from something other than the plain bases
is imported for it (a compiled SEA without source declarations asks
the loaded class directly, `_registers_as_model`),
the daemon offers them in the model picker (vendor `Router`, once at
least one catalog model is runnable),
and a task run with such a pick
becomes a run of the SEA on the model its
`settings()["model"]` names (else the default model) — `/xxx` slash
commands and runs that already carry an `seaPath` keep their agent,
with the picker's methods folded in first (see
[Extending a SEA](#extending-a-sea-python-inheritance)).  The
picker's name stays on the run's record (`router`,
`task_runner._apply_sea`): since 12-15 the run's `task_settings` event
carries it beside `model`, which by then names the real model the run
started on, and the Model row of the Task Info line (`#meta-model`,
labelled Base model until then) shows the event's `router` when it
names one, else the task's SEA when the model list of the task's
machine offers that SEA under the vendor `Router` (`isModelRouter`;
this is how a task recorded before the event carried `router` still
names its router), else the model (`metaModelText`).  A SEA that
takes longer than `MODEL_CHECK_TIMEOUT_SECONDS`, 15 s, to load and
answer `register_as_model()` is left out of the list until it has
(`_listed_as_model`, one check per script, shared by every listing
that asks meanwhile), so one that never answers does not keep the
picker from listing the others.  A task asks about its own model
alone (`model_seas(name)`, in `task_runner._picker_sea`): a name that
is no registered command, as every real model name is, costs one
dictionary lookup and loads no script, and a script that does not
answer holds the task for those 15 s at most, however often it is
edited meanwhile (each edit a new check, all under the one
deadline), open to the task's Stop, and counts as no entry until it
has answered.  The bundled
`autorouter`, its Amazon Bedrock twin `brautorouter` (one routing
protocol and one set of routing tools over two candidate lists:
`seas/tier_routing.py` holds what the two share, and each SEA file
builds one `tier_routing.TierRouter` over its own `MODELS`),
`bestrouter`, its OpenRouter-only twin
`orbestrouter`, `ccxbestrouter` (the bestrouter on `cc/` and `codex/`
models) and `brbestrouter` (the bestrouter on Amazon Bedrock models) are
such SEAs; `bestrouter` is three methods besides `description()`:

```python
class BestrouterSea(BaseSea):
    def register_as_model(self) -> bool:
        return True

    def system_prompt(self, system_prompt: str) -> str:
        return system_prompt + "\n\n" + SYSTEM_PROMPT  # the routing protocol

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        return settings | {"model": SIMPLE_MODEL}
```

`on_picked_as_model(work_dir)` is the picked SEA's chance to act on
being chosen.  `kiss.agents.sorcar.sea_commands.run_picked_hook` runs it
on a daemon thread at two moments: when the user picks the SEA in the
model picker (`selectModel`, which stores `pickedModel` and
`pickedModelMachine` on the tab in `TabRegistry`, records `count` and
`last_used` in `model_usage` without changing `default_model` or
`last_model`, and runs the hook with the tab's registered work
directory, else the daemon's global one, without waiting; a pick
stamped `machine` records the tab pick in this daemon's registry first
and is then forwarded to that machine's daemon via
`sidebar_panels.machine_models_reply` so that daemon counts the pick
and runs its own hook; `models` replies carry both `uses` and `last`;
a `model_usage` table from before `last_used` gains the column at the
first start, where only the row of the stored `last_model` is dated),
and once per run whose model is the SEA (after the
SEA overrides, with the run's effective work directory,
waiting at most `PICKED_HOOK_TIMEOUT_SECONDS`, 15 s, before the task
starts).  It is not a run parameter: the return value is only logged,
a hook that raises is logged as a warning, and one that blocks is
abandoned on its thread; none of them fails the run.  It does not run
for a `/xxx` command's agent or an explicit `seaPath`, only for the
SEA the model pick names.  A pick whose
hook is still running from an earlier pick of the same model, directory
and script revision shares that run, so a hook that never returns holds
one thread, not one per pick.  The revision is a digest of the text the
SEA ran from, taken from the bytes its load read once and executed (a
run picks the SEA it loaded; a pick in the model picker is keyed by the
text the registered script holds then, and runs under the revision its
thread loads), so the hook of a script fixed since runs beside the stuck
hook of its old text, however long that load waited for another load of
the script, and a script saved again unchanged is the same hook.  The
text is the picked script's own: a fix in a file its class derives from
is no new revision of it.  The hook's thread is entered as that run
before it is started, and runs the hook only while the entry is its own,
so a Stop that lands while a run starts it leaves no hook that later
picks cannot find.  Hooks of picks from different directories may
overlap — an editable `.py` or `.pyc` SEA file is executed afresh on
every call and cannot hold a
lock of its own — so a hook that must not race gets its atomicity from
what it calls (`cron_job("ensure")` for a hook that schedules a job).

The `run()` parameters without a `settings()` key (the allowlist is
`sea_settings.SETTING_TYPES`; naming one of these stops the task with
`settings() has an unknown key ...`, or `settings() key ... was
removed: ...` for `add_to_system_prompt`, `add_to_prompt` and
`is_parallel`, which `sea_settings.REMOVED_SETTINGS` names):

- **`system_prompt`** — a replacement base system prompt the caller
  supplies (what `run_agent` forwards from the calling run's own
  replacement prompt); the SEA's `system_prompt()` method receives it,
  with the caller's `add_to_system_prompt` already appended, and
  returns the run's.  The method is the SEA's way to set the prompt;
  `settings()` has no key for it.
- **`timeout`** — bounds the *client's* local wait (`None` waits
  indefinitely; the default is 3600 s).  The daemon does not enforce
  it.  The wire field `timeout` carries `record_timeout` when one is
  given, else this value when `stop_on_timeout` is `True`, else
  nothing; a sent value is recorded in the task's `task_settings`, and
  it is checked against a SEA's locked `timeout` only when the call's
  `provenance` marks `timeout` explicit, which `run_agent` does for
  an explicit `timeout` argument (it sends that as `record_timeout`
  with `timeout=None`).  (The `timeout` KEY of `settings()` is a
  different thing: the dispatcher's wait for a `run_agent` sub-task,
  see above.)
- **`stop_on_timeout`** — whether a `timeout` expiry also stops the
  task, awaiting the stop's confirmation (default `False`: the task
  keeps running); a client-side choice the script must not override.
- **`record_timeout`** — a bound sent as the wire field `timeout` (so
  the daemon records it in the task's `task_settings` event and checks
  it against a SEA's locked `timeout`) when the client's own wait has
  none: `run_agent` waits without a deadline on a job thread and bounds
  the call by joining that thread, so it passes the call's bound here.
- **`cancel` / `running`** — two `threading.Event`s of the client's
  wait: setting `cancel` from another thread stops the task
  (`agent_job(id, "kill")`, or the calling run's end) and the wait
  continues until the task's terminal status confirms it is dead or
  the confirmation grace expires, then raises `CancelledError` with
  `confirmed` set accordingly; `running` is set when the task's
  initial `status running=true` arrives, the moment its tab exists on
  every surface, and not by a wait that ends without one; the
  `run_agent` job thread sets it itself once it has recorded the
  dispatch's outcome.  A background `run_agent` call waits for that
  signal for up to the 30 s start grace, then answers with the
  finished result when there is one and with a job notice otherwise
  (also when the grace expired before the tab existed).
- **`provenance`** — `{setting key: "explicit" | "inherited"}`, where
  each of the command's values came from (`kiss.agents.sorcar.run_config`);
  the dispatcher fills it from what the call passed and what it took
  from the calling agent, the daemon records it in the task's
  `task_settings` event, and the result's `ran:` line reads its
  `inherited=` list from there.  A third value, `"user"`, marks the
  `max_budget` the user set by hand in the Task Info line (see
  "Precedence" above); the daemon puts it on the command a page's
  `submit` starts.
- **`endpoint_file`** — selects which daemon to connect to (default:
  `$KISS_SORCAR_LOCAL`, else `$KISS_HOME/sorcar-local.json`, the file the
  daemon writes with its plain-loopback `ws://` URL and per-start local
  token); the script
  already runs on that daemon.
- **`parent_task_id` / `parent_tab_id` / `parent_reviewer`** — the
  CALLING task's identity (how `run_agent` nests a dispatched run under
  its caller) and whether that caller sits in a reviewer sub-tree (a
  marker the child and its own sub-agents inherit; `run_agent` also
  sets it when the submitted task itself reads as a review,
  `fanout_guard.is_review_task`, and the daemon re-checks the
  effective prompt after the SEA's `prompt()` has shaped it, so a
  `prompt()` override that turns a dispatch into a review marks it
  too; with tool profiles enabled, a marked run whose task is not an
  implementation task and that names no explicit profile gets the
  `review` profile, the one without edit and dispatch tools (its
  `Bash` is unrestricted: not a sandbox, see
  [Setting semantics](#setting-semantics)); the task is judged once
  per run, with its `{arguments}` substituted, and that one verdict
  picks the restricted-profile note, the base prompt and the toolset,
  `SorcarAgent._run_profile`), which a dispatched script must not be
  able to forge.
- **`side_channel`** — marks the run as a side channel of its parent
  (a sub-agent whose result is shown outside its own tab: the `/ask`
  answerer delivers its answer into the PARENT's transcript, the
  periodic in-process `/eta` run of `kiss.server.task_update` fills the
  parent task's Task Info line (and Compact mode's Live card), and the in-process `/merge` run that
  resolves a conflicting
  auto-merge works in the parent's repository; so its own tab closes
  when the run ends and is not re-opened when the chat is reloaded);
  only
  meaningful with `parent_task_id`, and not forgeable for the same
  reason.
- **`sea_path`** — the script cannot override its own path.
- **`scope_work_dir`** — the calling task's directory, sent as
  `tabScopeWorkDir`: `run_agent` fills it from the caller (or with
  `<home>/agent_work` when the calling agent has no directory, as one
  built through the Python API: the base `plan_run_agent` itself
  anchored the relative `work_dir` at and compared the lock against,
  so a call the dispatcher admits is one the daemon admits and the run
  lands in `agent_work/x`, not `agent_work/x/x`), and it is
  the directory a relative `work_dir` (the SEA's setting or the call's
  option) is anchored at and compared against a locked `work_dir`
  (`sea_apply.calling_work_dir`; the command's own `workDir` when it
  is absent, as for a `/<name>` run).  It is also recorded on the
  run's tab in the daemon's shared tab registry.
- **`inherit_tools`** — whether the run also gets the extra tools of
  the task `parent_task_id` names (the callables that parent's SEA
  kept or added beyond the built-ins in its `tools()`, and those the
  parent inherited itself), appended to the built-in toolset under
  names it does not have yet before the run's own `tools()` sees the
  list; a run on the `none` profile keeps exactly what its `tools()`
  returns.  `run_agent` sets it for every inheriting dispatch (not a
  channel, no `inherit: false` option), so a sub-task that inherits the caller's system
  prompt also has the tools that prompt refers to; a script decides
  nothing here.
- **`isolated_repos`** — `{repository root: worktree directory}` for
  every git worktree the calling agent holds (its `isolated_repos()`:
  its own and the ones it inherited, so a sub-agent of a sub-agent
  still sees the top task's worktrees).  The run never creates a
  worktree for one of these repositories: `create_worktree` reports
  that the caller already isolates it, and the run edits the caller's
  worktree, which the caller merges.  `run_agent` and `run_parallel`
  fill it in; a caller outside the daemon (the CLI) passes it on the
  wire because the daemon has no registered state to read it from.
- **`workspace`** — the multi-account channel workspace a
  `ChannelSea` run holds for its lifetime (see
  [Channels](#channels-class-xseachannelsea)); the `run_agent` option
  `workspace` or a channel launcher supplies it, every other run
  ignores it.
- **`add_to_system_prompt` / `add_to_prompt`** — the caller's
  additions; the SEA's `system_prompt()` receives the system prompt
  with the caller's suffix already in it, and the caller's
  `add_to_prompt` is appended after what `prompt(task)` returned.
- **`is_parallel`** — whether the run's built-in toolset includes
  `run_parallel` and `number_of_cores` (the user's parallel-mode
  toggle, wire field `isParallel`, default `True`); a client/UI
  choice with no SEA key (`is_parallel` is a removed settings key):
  a SEA that wants no fan-out picks a `tool_profile` without the
  `agents` group.
- **`machine`** — the registered remote machine the run executes on
  (`/machine add`; its name or host/IP, `machines.find_machine`): the
  local daemon forwards the `run` command, stamped `machine`, to that
  machine's daemon over the registered link and relays its frames
  back (`server.remote_tabs`), so the client's wait is unchanged.
  `work_dir` is then a path on that machine.  Empty (the default)
  runs on the local daemon.  `run_agent(..., machine=...)` fills it;
  see [Running a SEA](#running-a-sea-run_agent-run_parallel-and-xxx-commands).
- **`machine_id`** — the key, or the address, of the machine the
  caller means by `machine`, sent as the wire field `machineId` when
  not empty: the run is refused when the name is another machine's by
  the time the daemon binds the tab (`RemoteTabs._bind`).  Empty (the
  default) sends no such field and the name alone decides.
  `run_agent` fills it with the identity it read when the dispatch
  started.
- **`sea_command`** — the name of a registered command, sent as the
  wire field `seaCommand` in place of `sea_path`: the executing daemon
  resolves it to its own copy of that command's SEA
  (`task_runner._apply_sea`, which refuses a name it has no
  command for).  How a run on a `machine` names a SEA the machine has
  under its own paths; `run_agent` sets it when `agent` is a command
  name and `machine` is given.  Empty (the default) sends `sea_path`.
- **`cron_job`** — whether the run is a cron run: one the cron
  scheduler launched (an in-chat job; a prompt job is recognised by
  its unattended preamble in the submitted text, and a cron run's
  sub-tasks say so on the wire) or one a cron command job's script
  starts.  `None` (the default) reads the environment: the scheduler
  starts every command job with `KISS_CRON_JOB=1`
  (`daemon_client.CRON_JOB_ENV`), so a script it runs sends `cronJob:
  true` without saying so.  In addition, **`user_initiated`** (default
  `False`, wire field `userInitiated`) distinguishes interactive `run`
  calls (such as CLI launchers like `kiss-<channel>` that pass
  `user_initiated=True`) from programmatic ones.  In `sorcar.py`, a
  non-peer `submit` takes `automatic` from `ctx.is_local` (so browser
  submissions, which send `submit` without `userInitiated`, are
  interactive, local-API `submit` calls are automatic, and forwarded
  peer submits preserve their origin), whereas `run` sets `automatic`
  whenever `userInitiated` is not true and the command either arrives
  from a peer daemon (even with `parentTaskId`) or has no
  `parentTaskId` (a script run via `sorcar.run()`, a scheduled job, a
  channel gateway tick, or a cross-daemon run).  Task history persists
  `is_cron = 1` when either `is_cron_job` or `automatic` is true
  (`ChatSorcarAgent.is_cron_row`), which the CHATS list hides unless
  the Cron tasks row of its Filter and group menu is set to Shown.
  The run's end event, by contrast, sets `cron` from `cronJob` alone
  (true for a scheduled run or a prompt job recognised by its
  unattended preamble, false for a non-cron `automatic` run): the web
  app plays no "received" sound for a `task_done` marked `cron`, as
  for a sub-agent's (`subagent`).  The end event also names the run's chat as `chatId`:
  a page finds the chat's project with it, whether or not it holds the
  launching tab, and that project's own "Chat finished"
  setting, when the project has one, decides instead of the
  browser's (the "sent" sound has its own box, "Message sent" in the
  Settings sheet's "Sounds" subpanel as in a project's, and each
  sound follows its
  own; that subpanel, `media/kissSounds.js` (`window.KissSounds`),
  keeps per browser in `localStorage`, for each of two kinds, whether
  it sounds and which of its clips it plays, each with a preview: a
  message sent (`kissSendSound`) and a chat finished
  (`kissFinishSound`), the clip chosen under the key with `Choice`
  appended, and one volume for them both (`kissSoundsVolume`); a chat
  sound whose box was never touched still follows the older
  `kissVictorySound`).  A project has a say on more than the two
  boxes: the "Sounds" group of its panel also names the clip of each
  sound and one volume for both, and `KissSounds.play` takes each of
  the three (whether, which, how loud) from the project where it has
  a choice of its own and from the browser where it has none (a clip
  id the page does not list is no choice).  On mobile
  (`isMobileRemote`) where `navigator.vibrate` is available,
  `buzzPhone` in `media/main.js` also requests an 8 ms vibration when
  the corresponding chat sound is enabled (project setting first, else
  the browser's setting) for sending a message (`playSendSound`) and
  for a live completion of the user's own task (`task_done`, not for
  replays or for a question sound).  The page also tells its
  user what a chat did (`main.js` `notifyOfChat`), as the three boxes
  of the Settings sheet's "Notifications" subpanel say, each kept per
  browser in `localStorage` as `on` or `off` where the page can use
  it (a page that cannot read it takes each box as never chosen, and
  one that cannot write it keeps the choice in memory only): "Notify
  when a chat finishes" (`kissNotifyFinished`) and "Notify when a chat
  asks a question" (`kissNotifyQuestion`), both ticked until the user
  clears them, and "Also notify on the desktop" (`kissDesktopNotices`),
  clear until the user ticks it.  Each tick of that box, in a
  project's panel too, has the page ask the browser for its permission
  to notify (`askDesktopNotices`): a browser that was given an answer
  repeats it, a request left unanswered is made again by clearing the
  box and ticking it, and a line under the ticked box says what the
  browser answered or that it was not told; without the Notification
  API nothing is asked, and the box of the Settings sheet is disabled.
  The events told are those the "received"
  clip is for, whether or not it plays, and a failure: the
  `task_done` of the
  user's own task as "Chat finished", or as "Chat failed" when its
  `success` is false; the `task_error` of such a task, which has no
  clip, as "Chat failed" (a `task_stopped` and a `task_interrupted`
  are not told); and a question asked anew (`askUser`) as "Chat asks
  a question", the first box deciding for an end and the second for
  a question.  A page that has the tab the event names tells it (an
  end names the tab that launched its task: the copy of the end sent
  to a tab that views the task under another id, marked `viewer`, is
  not told) in two ways, each one per tab, the latest replacing the
  one before (the notice's id and the notification's tag carry the
  tab's id, not the chat's): a notice in the top right corner of the
  window that names the chat, goes away by itself (after 5 s, 6 s for
  a failure, counted anew once neither the pointer nor the keyboard
  focus is on it) and
  has a **Show chat** button, unless that chat is the one on screen
  (a new question brings its tab forward, so its Question panel is
  that notice); and, where "Also notify on the desktop" is ticked and
  the browser allows it, a notification of the system while the
  window is hidden or without the focus, for the chat on screen too,
  unless the browser's Web Locks show another page of the app to have
  the focus (whether or not that page shows a notice; a browser
  that refuses to say is taken to show none) or another page has
  claimed the event (below).  A browser that takes no notification
  from a page (Chrome on Android) shows none.  A project's
  "Notifications" group decides each of the three boxes for its chats
  where it has a choice of its own (`chatNoticeChoice`).  A chat's
  project is one of the machine its tasks go to (`tabProjectId`,
  `chatProjectOn`): a project of another machine picked in its tab
  before switching machines does not count, while a project on that
  chat's registered machine does.  What a sub-agent asks sounds, and is
  told, as the project of the chat it works for has it (`main.js`
  `tabNoticeProject`).  A
  user who is away from every page of the browser is told of a finish
  or a question by one of them: the page that is given the Web Lock
  `kiss-chat-notice:<tab>:<id>` shows the notification of the
  system and keeps the lock for 10 s (`unlessToldElsewhere`); the id
  is the daemon's, the same in every page: the `endTs` of the end or
  the `questionId` of the question.  A page asks for that lock also
  when the browser would not say which page has the focus.  Without
  Web Locks, for an event an older daemon sent without the id, or
  when the browser refuses the lock, nothing is claimed, and each
  page that meets the conditions above shows the notification.  The
  clips added with the choice are the
  `media/sound-<kind>-<name>.mp3` files that
  `scripts/make_chat_sounds.py` renders (the kinds are `send` and
  `receive` for a chat finished), and the page is served
  their URLs as `soundUrls` (`web_server._sound_urls`) beside the two
  older `chatSendAudioUrl` and `chatReceiveAudioUrl`; the subpanel
  shows the speaker of "Voice and Speech" again as its **Output
  device**.  A chat sound starts as soon as it is asked for, over one
  that still plays (`KissSounds.play`; a "sent" clip that does not
  play is dropped, and a preview stops the preview before it); only the
  "received" clips the browser's autoplay policy refused, on a page
  that has had no gesture yet, wait (`deferred`) and sound one after
  the other at the next pointer or key press: a clip in its turn that
  reports neither an outcome nor a step of its playback for 10 s
  (`STALL_MS` in `kissSounds.js`: a speaker that never answers, bytes
  that stop coming) passes the turn as one that ended, where the clips
  after it used to wait for good.  The Settings sheet's "Voice and
  Speech" subpanel is
  the page's own too (`media/audioPrefs.js`, `window.KissAudio`): the
  microphone the voice trigger and dictation listen on, the speaker
  the sounds and the `talk` clips play on and "Mute sounds and
  speech" are kept per browser in `localStorage` (`kissAudioMic`,
  `kissAudioSpeaker`, `kissAudioMuted`), never sent to the daemon,
  and a mute silences the sounds and the speech whatever those
  checkboxes or a project say; a clip that was still waiting for
  its speaker when the page was muted does not sound though the page
  is unmuted before the speaker answers (`KissAudio.play` counts the
  mutes), and one whose speaker the user changed during that wait
  starts on the new one.  The
  unattended verdict is decided on the text as submitted
  (plus `appendToPrompt`), before the SEA a `/xxx` prompt turns into
  can replace the text (the scheduled `/recommendations now` does),
  and stamped on the
  agent as `is_unattended` (read by `cron_agent.is_unattended`, which
  makes `ask_user_question` refuse); `is_cron_job` is stamped from the
  wire flag.  No SEA setting.  A cron run is recorded without a user
  (`task_history.user` is empty): no signed-in person sent it.  So is
  every run sent from a process of a command job, whatever `cron_job`
  says (wire field `noUser`, set from `KISS_CRON_JOB`): the tasks of
  a messaging channel's scheduled tick, which pass `cron_job=False`,
  are nobody's too.  The daemon takes this from a program only (the
  local Python client, another daemon's link); a page's task is its
  user's whatever it sends.
- **`attachments`** — the files sent with the prompt (an image or
  PDF the user attached), each `{"mimeType", "data"}` with base64
  `data`, the webapp's `submit` wire shape; sent as the wire field
  `attachments` only when non-empty.  The `mimeType` is advisory:
  the bytes' own header decides the type the model is told when it
  is one of `image/png`, `image/jpeg`, `image/gif` or `image/webp`
  (`Attachment.from_bytes`, `model.image_mime_type`), since a vision
  API rejects the whole request when the declared type and the bytes
  disagree (a `.png` file holding WebP bytes), and an iPhone HEIC
  photo is transcoded to JPEG when the host has a HEIF decoder; the
  declared type is used only for bytes the header does not identify.  The `/ask` side channel passes
  the files attached to the question on to its answering run this
  way.  The model sees an attachment inline, and the agent also writes
  each one to the `attachments` folder of the task's scratch dir on
  the host, under a new name of its own (`attachment-<random><suffix>`,
  the suffix from the MIME type, `.bin` for an unknown one;
  `sorcar_agent.save_attachments`), and names the paths in the prompt
  (`The attached files are saved at: ...`), so a tool that takes a
  file path, a channel's `send_attachment` for one, can be handed a
  pasted image; the files of a steering message are saved the same
  way when the agent reads it (`SorcarAgent._save_attachments_note`).
  A file dragged in from the Explorer also carries `path`, the
  absolute path of that file on the machine the task runs on
  (`Attachment.path`, read by `task_runner._wire_path`): the prompt
  names its saved copy as `<copy> (a copy of <path>)` and adds that a
  request about such a file is about the original.  The daemon only
  repeats the string, never reads the file; a `path` that is not a
  string, not absolute, longer than 4096 characters or holding a
  control or line-separator character counts as none, and the file is
  still sent.  The path travels with a steering message's files into
  a leftover re-run, and is never echoed to the transcript.
  The transcript shows what a message was sent with
  (`JsonPrinter.sent_file_previews`, built from the wire entries,
  which may also name the file, `name`): a picture the chat page can
  draw is embedded as `images` (`path`, here the file's name, `mime`
  and `b64`, the shape of a tool result's pictures, so a replay hands
  it out as a lazy handle) when it is no larger than a tool result's
  may be (`_MAX_RESULT_IMAGE_BYTES`) and fits the event
  (`_MAX_SENT_IMAGES_B64_BYTES`, 3 MiB of base64, and what the event's
  row has left under `persistence.MAX_EVENT_ROW_CHARS` after its text)
  and the running task's picture budget (`_MAX_TASK_IMAGE_B64_BYTES`);
  any other file, and a picture past a limit, is named only, as
  `files` (`name` and `mime`), while the row has room for its entry
  (entries that would push the row past `MAX_EVENT_ROW_CHARS` are left
  out so a replay never cuts the message's text).
  A run records them in an `attachments` event once its task has a row
  (`_on_run_task_id_allocated`, and `_finish_sea_help_task` for
  `/xxx help` rows; the launching tab is sent an
  unrecorded copy after each `clear` that announces the run,
  `_broadcast_early_files`, so a run that ends without a row shows
  them too, and a later row of a `<task>` run records its event
  without sending it), which the
  chat page shows in the task's own panel; a message typed into a
  running task has them on its `prompt` echo, the recorded copy
  included, and shows them in its Message panel.  A message sent
  without files adds neither the event nor the fields.
  A message with files sent to a running task is queued for
  that task instead of starting a run: a steering message's files
  reach the live agent with its text, a `<task>` follow-up's become
  the follow-up run's attachments (one entry per block), and leftover
  prompts re-submitted after the run keep theirs
  (`task_runner._redispatch_leftover_prompts`: consecutive plain
  messages sent under one address become one prompt joined by blank
  lines with their files pooled, a `<task>` message is a re-run of its own with its own
  files, the first re-run is the tab's next run and the rest are
  submitted to it one by one as if typed while it runs; a run that returned before its
  subtask loop — a `/xxx help` answer, a run refused for want of a
  model or during a merge, a setup failure — closes its follow-up
  queue and acknowledges any Stop at once (`_end_run_before_loop`)
  and hands the `<task>` follow-ups it never drained to that
  re-dispatch, one re-tagged re-run each, instead of dropping them;
  a loop that a failure or a Stop cut short drops them).  A queued
  `<task>` follow-up that is a registered `/xxx` command is not run as
  a subtask of the current run, where its text would reach the model
  verbatim and its SEA would never be invoked: after each subtask the
  loop takes only the follow-ups queued before the first such command
  (`_drain_followup_subtasks`, `_first_command_index`), and once
  nothing else is left to run it moves the command and every follow-up
  queued after it, re-tagged and with their files, to the tab's
  leftover prompts and closes the queue.  The re-dispatch above then
  submits them in order, the command as a run of its own, and
  `_apply_sea` turns a prompt that is exactly one
  `<task>/xxx ...</task>` block naming a registered command into that
  command, so it goes through the slash-command pipeline (a prompt
  with text outside the block is left as typed, and a `<task>` block
  inside a command's own text stays that text).  A sub-agent's
  leftovers are never re-dispatched, so there a queued command still
  runs as a plain subtask.  A `<task>` message sent after a CHATS click
  carries the clicked task as `continueTaskId`: its first block
  continues that task and each later block the one before it, as a
  follow-up of the subtask loop or as a re-dispatched run
  (`IdentifiedPrompt.continued_task_id`, `continued_task_of`,
  `task_runner._retagged`).  A plain steering message names no task:
  it is for the running task, and the page keeps the click for the
  next `<task>` message or run.  It waits in the task's queue until
  the agent's next step reads it (the pre-step hook's
  `JsonPrinter.drain_pending_user_messages`, whose `steer_settled`
  event names the messages read); until then its echo carries
  `queued` and the chat page shows Edit, Force and Delete on it.  Edit
  (`editSteerMessage`: `tabId`, `promptIds`, the new `text` and an
  optional `editId`) rewrites the message in the queue, so the agent
  reads the new words, and a `steer_edited` event (`promptIds`, `text`,
  `editId`), recorded with the task's events, gives them to the task's
  viewers and to a later replay (while the task has no row yet, only
  the asking tab is told and the event is not recorded: the message's
  echo, recorded when the agent reads it, carries the new words); a
  blank text, a message that no longer waits and
  anybody but the message's sender are refused, to the asking
  connection alone, with an `error` event of
  `code: "steer_edit_refused"` (`promptIds`, `editId`, the reason as
  `text`; `commands._cmd_edit_steer_message`).  Delete
  (`deleteSteerMessage`) takes the message and its files out of the
  queue, and a `steer_settled` event flagged `deleted` tells the
  task's viewers, and a later replay, to drop its panel.  Force
  (`forceSteerMessage`) ends the step the agent is in so that the
  next one reads every waiting message: the tool call in progress is
  interrupted as from its panel, a model call in flight is dropped
  (`kiss.core.step_interrupt.request`), and the calls of the model's
  reply that were not made yet are answered
  `kiss_agent.STEP_INTERRUPTED_NOTE` instead of run.  Neither button
  does anything for a message the agent has read meanwhile or whose
  task is over (`commands._cmd_delete_steer_message`,
  `_cmd_force_steer_message`).  A task spoken after the voice wake
  word is a `submit` stamped `voiceChat`, sent from the page's voice
  chat tab: the daemon gives it the id of its one voice chat
  (`user_config.voice_chat_id`, the `voice_chat_id` key of
  `config.json`, drawn on first use and sent to every page with the
  settings), so the spoken tasks share one conversation whatever chat
  is on screen, and while a task of that chat runs the words are a
  steering message to it, whichever tab sent them
  (`commands._voice_chat_run_locked`).  Spoken input is transcribed on
  the daemon through `kiss.server.language_id`, `kiss.server.speech`
  and `kiss.server.dictation`.  The `voice_languages` key of
  `config.json` (default `""`, seeded from `KISS_VOICE_LANGUAGES` and
  mirrored into `DEFAULT_CONFIG.voice_languages` by
  `user_config.apply_config_to_env`) lists the comma-separated
  language tags the user speaks (normalized to lowercase and
  deduplicated by `language_id.voice_languages()`; empty means any
  language, and `language_id.LANGUAGE_NAMES` maps 21 tags to English
  names).  `language_id.identify_language(wav, languages)` returns the
  sole tag when one is listed, `None` when none, and with two or more
  asks `LANGUAGE_ID_MODEL` (`"gemini-3.8-flash-low"`,
  `LANGUAGE_ID_TIMEOUT_SECONDS` 10.0 s; `request_language` runs it on
  a thread of its own, at most `MAX_REQUESTS` (4) at once)
  to pick one listed tag (`None` when the request fails or the reply
  names none of them).  Every voice input gets its text from one
  transcription, `speech.transcribe_pcm`, which writes the words in
  the language and the script they were said in and never translates
  them (`TRANSCRIPTION_USER_PROMPT`).  It defaults to
  `DEFAULT_AUDIO_MODEL` (`"gpt-audio"`) when no languages are listed
  and `LISTED_LANGUAGES_AUDIO_MODEL` (`"gemini-4-hydrogen-low"`) when
  languages are listed (naming those languages in its prompt and,
  when two or more are listed, running `identify_language` in
  parallel on the audio after `wake_samples`).  Its callers hand it
  the recording with the trailing silence trimmed
  (`trim_trailing_silence`, once for each utterance).
  It makes at most two attempts.  The second appends
  `RETRY_EXTRA_TAIL_SECONDS` (1.0 s) of silence and runs on
  `DEFAULT_AUDIO_MODEL`; it follows a first attempt whose request
  raised while the first model was not `DEFAULT_AUDIO_MODEL` (a
  failure of `DEFAULT_AUDIO_MODEL` itself is not retried) or whose
  text looked like a refusal (`looks_like_stt_refusal`, which flags
  only replies without a language tag; one branch of `_STT_REFUSAL_RE`
  pairs `_ASKS_FOR_AUDIO` with a word beginning `transcri` or
  `translat`, in either order, with at most 80 intervening characters
  on the same line).
  `_transcription_config` uses
  temperature 0, with `stream_stall_timeout` for a non-GPT model and
  `timeout` plus `modalities: ["text"]` for a `gpt-*` model; the
  latter also gets `base_url` and `api_key` only when the
  `OPENAI_BASE_URL` redirect is nonempty
  (`model_access.environment_redirect`; the key is the environment's
  `OPENAI_API_KEY`, else the configured one).  `_spoken_language`
  returns the one listed language; of several it
  prefers `identify_language`'s result, then the transcription model's
  guess when its part before the first hyphen is a listed language
  (`en-us` for `en`) or none are listed, else `None`.  Composer dictation sends an utterance's audio while it is
  recorded (`voiceStream` chunks `{round, audio}`).
  `DictationStreams` buffers it (an utterance stops growing at
  `MAX_UTTERANCE_BYTES`, 90 s of audio, and a connection has at most
  `MAX_OPEN_UTTERANCES`, 4, open, the oldest being given up for a new
  one) and starts transcribing the audio so far once its trailing
  silence has settled; that result is the answer only when the
  finished utterance trims to the same bytes.  `dictation.LivePreview`
  passes the audio to a `PREVIEW_MODEL` (`"gpt-live-transcribe"`)
  session at `PREVIEW_SAMPLE_RATE` 24,000 Hz
  (`PREVIEW_OPEN_TIMEOUT_SECONDS` 5.0 s,
  `PREVIEW_CLOSE_TIMEOUT_SECONDS` 0.5 s), and each transcription delta
  of that session, not each chunk, is answered with a `voicePartial`
  `{round, text}` holding the words so far.  The preview is
  best-effort: a session that cannot be opened or breaks sends nothing
  more, and the transcript does not depend on it.
  `dictation.transcribe_said(pcm)` is the transcription of every voice
  input that follows no wake word.  The composer's mic reaches it
  through `voiceTranscribe` with `dictation` and the async
  `dictation.transcribe`, which runs it on the 4-thread pool
  `_REQUESTS` and answers a failure with empty text.  It returns what
  `transcribe_pcm(keep_wake_word=True, raise_failure=True)` writes for
  the trimmed recording (its prompt extended by `PRODUCT_NAME_PROMPT`,
  so that the product's name said in English speech is spelled
  "Sorcar") and meanwhile asks `DICTATION_MODEL`
  (`"gpt-transcribe"`, `DICTATION_KEYWORDS` `["Sorcar"]`;
  `transcribe_english` on the 4-thread pool `_HEARD`) only whether the
  recording holds words: one in which `gpt-transcribe` made out none
  is answered with empty text (the audio models write sentences of
  their own for a keyboard or a cough).  That answer is waited for
  until `TRANSCRIBE_TIMEOUT_SECONDS`, 15.0 s, after it was asked, or
  until the audio model's answer when that comes later: one that has
  not come by then decides nothing, like a request that fails, and a
  request whose turn on the pool has not come by then, or when the
  audio model fails, is not sent.
  Wake-word commands (`voiceTranscribe` without `dictation`) call
  `dictation.transcribe_command`, which runs `transcribe_pcm` (its
  prompt extended by `WAKE_WORD_PROMPT`, in place of
  `PRODUCT_NAME_PROMPT`, when the recording begins with
  the wake word's audio, `expect_wake_prefix`, so that the word is
  written in Latin letters
  whatever the language of the rest, and alone when nothing follows
  it; when `expect_wake_prefix` is set and no `voice_languages` are
  listed, `transcribe_pcm` also starts a second transcript of the
  same trimmed recording in parallel on the `MAX_SECOND_TRANSCRIPTS`
  (4) pool `_SECOND_TRANSCRIPTS` without expecting the wake word,
  `_ask_for_second_transcript`, carrying an `unwanted` event set as
  soon as the recording is decided so an unstarted attempt makes no
  model call or guest spend charge, and when the first transcript
  confirms the wake word with words after it `_wake_word_was_added`
  waits up to `SECOND_TRANSCRIPT_WAIT_SECONDS` (3.0 s) and drops the
  utterance if the second transcript is English, holds a letter or
  digit and does not begin with the wake word) and,
  when `"en"` is in `voice_languages`, has `transcribe_english` hear
  the post-wake audio meanwhile.  That answer counts only when it has
  come by the time `transcribe_pcm` returns, the command text is
  nonempty and in Latin letters (all of it, or at least
  `FAST_PATH_WORDS`, 4, of its words that are more than half of them,
  `_is_mostly_latin`) and its language is not `"en"` already:
  the language
  becomes `"en"` when the English transcript, a leading wake phrase
  stripped (`strip_leading_wake_word`), has at least `FAST_PATH_WORDS`
  words or the very words of the command text (`_same_words`).
  `voiceTranscribe` keeps the audio it received for debugging, with
  the wake flags and the outcome (`speech.save_voice_recording`,
  `update_voice_recording_info`: the newest `VOICE_DEBUG_KEEP`, 200,
  recordings under `$KISS_HOME/voice-debug`).
  `WebPrinter._fanout_talk` plays the synthesized clip of a `talk`
  event on this machine's speakers (`kiss.server.talk_player`) when a
  local client, which has no player of its own, addressed one of the
  tabs the event goes to (`_local_client_addressed`); a browser plays
  the clip itself.

### Setting semantics

- **`None` and `""`** — a key whose value is `None` is dropped like an
  absent key (`sea_settings.resolve_settings`); so is a string key
  (`work_dir`, `model`, `chat_id`, `tool_profile`,
  `docker_image`) whose value is `""`, exactly as a blank `run_agent`
  option is.  Either means "no override": the caller's or the
  persisted value stands — also when the key is one a base class lays
  (a `WorkerSea` subclass returning `settings | {"use_memory": None}`
  drops the worker default; leave the key out to keep it).
- **`model`** — leave the key out (or write `""` / `None`) to keep the
  caller's model (the tab's pick, or the calling task's model for a
  `run_agent` dispatch); a run whose command names no model at all gets
  the model picked in its tab, else the default model of the project
  its chat is in, else the daemon's default model
  (`TaskRunner._apply_project_defaults`, `AgentServer._tab_model`; the
  layers are listed under [Precedence](#precedence)).  A non-empty string must name a model in
  the daemon's available model list (or be an effort alias the catalog
  does not list whose base model is in it: a `codex/` alias such as
  `codex/gpt-6-astra-xhigh`, or any Claude 5+ effort alias recognized
  by `model_info.claude_alias_level`, such as `claude-opus-5-6-high`,
  across Anthropic, Bedrock, Claude Code, and OpenRouter routes) or the
  task fails, unless the
  effective `model_config` has a `base_url` and the name is one the
  bundled catalog or `$KISS_HOME/MY_MODELS.json` knows (so it can be
  priced): such an endpoint run skips the availability check.
- **`chat_id`** — a non-empty string resumes that chat session.  A
  fresh chat comes from not inheriting one (a channel run, a
  `run_agent` call with `inherit: false`), not from `chat_id: ""`,
  which is dropped like every empty string.
- **`system_prompt(system_prompt)`** — the method that receives the
  assembled system prompt and returns the run's (`/sh`, `/merge`,
  `/ask` replace it, `bestrouter` and `/write` append to it; it is not
  a settings key).  Without it the prompt is the daemon's: a run
  whose built-in tool profile lacks the `edit` group —
  `tool_profile: "none"` (no built-in toolset), `review`, `shell`,
  `bash`, ... (not a sandbox of its own: `review`'s
  `Bash` is unrestricted) —
  runs on the reduced `SYSTEM_LITE.md` whatever the classifier's
  verdict; otherwise, with task classification enabled (the default), a
  task classified as simple runs on `SYSTEM_LITE.md` and everything
  else (a failed or disabled classification included) on the full
  `SYSTEM.md`.  Both files are loaded with their `{{IDENTITY}}`,
  `{{HOME_DIR}}` and `{{VERSION}}` placeholders filled in
  (`kiss.core.brand.render_brand`: the brand's identity sentence, which
  for the stock brand also names the repo and website, the brand's state
  directory, and the package version from `_version.py`); the
  string `system_prompt()` returns is used verbatim, with no
  placeholder rendering.  Either way the agent still appends its
  per-run operational instructions after the prompt
  (`RelentlessAgent.perform_task`, `_framework_instructions()`): the work directory (the
  container's own working directory when the tools run in an attached
  container that does not mount the host's), then, when the tools run
  in a container that has a CPU or a memory limit, a `Container
  limits` line (`relentless_agent.container_limits_line`, from
  `DockerManager.resource_limits`: the `NanoCpus` of the container's
  `HostConfig`, else its `CpuQuota` over its `CpuPeriod`, the kernel's
  100 ms when no period is set, and its `Memory`, shown in GiB; an
  exec bridge reports no limits, `ExecBridge.resource_limits`) that
  tells the model to size `make -j`, worker pools and library thread
  counts (`OMP_NUM_THREADS`, `torch.set_num_threads`) to those limits:
  inside the container `nproc` and `/proc` show the host's cores and
  memory, and a build sized for them (`make -j80` in a 1-CPU, 2 GiB
  container) thrashes and runs out of memory, the
  process id, the task settings (model, budget, start time in local
  and UTC, parallel mode, the `Interpreter` the work dir's Python
  runs on (`project_interpreter.project_interpreter`: the nearest
  `.venv` at or above the work dir, no further up than the project's
  root, the nearest `pyproject.toml`, for a task worktree that of the
  main checkout and only without one its own, else the
  one on `PATH`, with its version, which is asked of the binary once
  and kept until its device, inode, modification or change time or
  size changes; left out when the tools run in a
  container; every pytest run prints the same line first, from the
  root `conftest.py`, so a fixer, a reviewer and the full run can be
  seen to share one Python), `Commands not on PATH`, the ones of `rg`,
  `fd` and `python` that the host's `PATH` lacks
  (`sorcar_agent._missing_commands`; the line is left out when all
  three are found and when the tools run in a container: models reach
  for these out of habit, the call fails with exit 127 and a step is
  lost: 248 tasks of 2026-12-06..13 called `rg` and 65 a bare
  `python` on a host that has neither), the `Scratch dir` the prompt sends temporary
  files to — inside the agents' temp directory
  `<OS temp dir>/kiss-tmp/`
  (`kiss_tmp.kiss_tmp_dir`, `0700`, private to the user, `kiss-tmp-<uid>`
  when `kiss-tmp` is taken in a shared `/tmp`, emptied on the first
  use after a reboot (on Windows after a shutdown or restart, not after
  a crash; the folder's marker names the boot that filled it, and a
  process that cannot read the boot id empties nothing and deletes the
  marker, which may be an earlier boot's and would have a process that
  can read the id empty the folder of what this one makes next;
  `kiss_tmp._enter_boot`), and the same directory for a command of a sub-agent, whose
  temp directory is a private folder in it):
  `<kiss-tmp>/<task-id>/` under a chat, `<kiss-tmp>/`
  with no task id (`/tmp/kiss-tmp/<task-id>/` and `/tmp/kiss-tmp/` when
  the tools run in a container) —
  and for a sub-agent a private folder `<kiss-tmp>/kiss-sub-…`
  (`SorcarAgent._private_dir`; when its commands run in a container,
  the container's `/tmp/kiss-tmp/kiss-sub-<8 hex>/`, `DockerManager.make_private_dir`)
  that is also the `TMPDIR`, `TMP` and `TEMP` of its
  commands (on a Windows host the `TMPDIR` only,
  `useful_tools._clean_env`: Git Bash keeps one mount table for all
  of a user's shells, filled in by the first of them from its own
  `TMP` and `TEMP`, so a private folder there became the `/tmp` of
  every Git Bash shell of the user, each of which started with
  "could not find /tmp" once the sub-agent had ended and the folder
  was gone) and holds its job logs and spilled output: when the
  sub-agent's run ends, its background jobs and every process whose
  environment still carries `KISS_SUBAGENT_DIR=<folder>` are killed
  (`processes.kill_env_marked`, which finds a process that left its
  group through `setsid` or `nohup` and sweeps the process table
  again until a sweep finds none, so a process forked while a sweep
  ran does not survive; it gives up on processes that outlive their
  `SIGKILL` after `_SWEEP_SECONDS`, 5 s, to which a sweep that
  signalled a process for the first time is not charged, however
  long it took: charged for its own work, the first sweep of a loaded
  Mac, `ps` twice for each of 264 processes, used the 5 s up and was
  not repeated, so what was forked during it lived on; Windows, which
  has no such process table, is skipped; in a container its twin
  `docker_manager.remove_private_dir_script`) and the folder is deleted, so a
  sub-agent leaves no process and no temp file behind, short of a
  process started with a scrubbed environment (`env -i`), which the
  sweep cannot find, and of a folder that cannot be deleted, which is
  logged; only a
  sub-agent whose container cannot create the folder (a read-only `/tmp`)
  has none of this and gets `/tmp/kiss-tmp/<task-id>/` (`/tmp/kiss-tmp/`
  with no task id) instead —
  chat and task ids, and `- File open in the editor: <path>` when the
  `order` prompt-cache lever is on, ...), and the user's standing
  instructions from `$KISS_HOME/AGENTS.md` (the file the bundled
  `/remember` and `/forget` SEAs maintain; placed ahead of the
  continuation contract as a second cached shared block when the
  `order` lever is on, or appended after Task Settings when `order` is
  off) when that file exists.  A `model_config["system_instruction"]` value, if present,
  takes precedence over the composed prompt (`KISSAgent.run` only
  `setdefault`s it).
- **`prompt(task)`** — the method that turns the task text into the
  prompt body (`/merge` wraps the user's text with the standing merge
  instructions; the coding harness ignores the runner's label and
  uses its config's instruction).  It must return a non-empty string.
  Without it the task text is the prompt.
- **`{task_id}` in `prompt(task)`** — every `{task_id}` of the final
  prompt, written by a `prompt()` method or present in the task text
  itself, is replaced by the calling task's
  id (the command's `parentTaskId`; the empty string when the run has
  no parent), which is how `/ask` names the task a question is about:

  ```python
  def prompt(self, task: str) -> str:
      return task + "\n\n" + (
          "The question above is about the task with id {task_id}. "
          "Call task_context with that task id, then answer the question."
      )
  ```

  A run with a SEA executes its prompt as one task: the
  task runner does not split `<task>` blocks into subtasks for an
  `seaPath` run (they are the SEA's to interpret), so the text is
  appended once.  A prompt that is nothing but a filesystem path is
  likewise handed to the SEA as-is rather than turned into an "open
  this file" request, as it is for a path typed into a chat box.  The
  shaped prompt becomes the recorded prompt in chat history, except
  for a `/xxx text` run, whose history keeps the `/xxx text` line the
  user typed.
- **`use_web_tools`** — per-run browser-tool enablement.  `None`
  falls back to the "Use web tools" setting of the project the run's
  chat is in, when that project sets one (`projects.config_with`),
  else to the daemon's configured default (the settings panel's
  "Use web tools" checkbox, persisted as `use_web_browser`).  Under
  the daemon, the browser tools include
  `show_browser()`, which moves the page the agent is browsing into
  the Browser tab on the user's surfaces (the daemon's
  `BrowserTabService`, passed to the run as `live_browser` and
  forwarded to its sub-agents) so the user can watch and act on it,
  plus `attach_to_chrome` and `use_my_chrome` to drive the user's
  own Chrome, and since 12-15 `open_in_user_browser(url)`, which
  opens a sign-in, consent or authorization page for the user.  A
  connector's sign-in page (a channel's `authenticate_*` tool,
  `connect_mcp_server`) and the page `open_in_user_browser` is
  given (an `http(s)` URL; any other is answered `Error: only an
  http(s) URL can be opened for the user, not <the URL's repr>.`)
  are each put in front of the user on the first
  surface that takes it (`kiss.core.browser_handoff.open_for_user`,
  for an `http(s)` or `file` URL): the user's own Chrome through the
  bridge extension, where they are signed in already — the Chrome of
  the machine they sit at when a stream of that machine's daemon
  showed a chat tab of this machine's owner
  (`user_browser.UserBrowser.open`, a `userBrowserOpen` frame on the
  machine stream that names this machine's owner in `user`; that
  daemon opens the page in its Chrome, else in its default browser,
  and forwards the OAuth redirect to `http://localhost:<port>/...`
  back to the task's daemon for `GRANT_SECS`, 30 minutes — or answers
  "nowhere" when the frame names another account), else this
  machine's
  (`my_chrome.open_here`, only where the extension is connected
  already) — then this machine's default browser (a headless process
  starts none), then the Browser tab.  A daemon that is watched only
  from elsewhere (a phone through the tunnel) and reaches no such
  Chrome opens a web page nowhere and leaves the link to the user
  (`HAND_OVER`), who is signed in in the browser they look from; a
  sign-in that ends on a redirect to this machine's loopback, or a
  `file` page, goes to the Browser tab instead.  Inside a
  `browser_handoff.no_pages()` context (backed by a `ContextVar`, so
  nested blocks stay suppressed until the outermost exits),
  `open_for_user` answers `NOT_OPENED` without opening any browser or
  tab and without recording the page as opened (`_recent`), so the
  same page still opens for whoever signs in next; code that calls a
  connector's sign-in tool with nobody there to sign in (a sync in the
  background) runs it inside such a block.  The tool's result
  says where the page is and what to do there
  (`browser_handoff_note`): in the user's Chrome (with
  `use_my_chrome`) and in the Browser tab the agent works the page
  itself; a secret the page asks for (a password, a passkey, a
  one-time code, a CAPTCHA) the user enters on the page themselves,
  and beyond that the agent asks only which account or workspace to
  pick when the page offers several and none was named, for a press
  of a control its own click has had no effect on twice, and before
  a step that costs money or changes the account beyond this
  connection (`_work_the_page`; an agent without the tools to drive
  the page asks the user to complete it); a page in a default
  browser is the user's to complete.  The "Sign-in pages" rule of
  the system prompt (`SYSTEM.md`) makes `open_in_user_browser` the
  first step whenever a task has a URL the user would have to open
  for an authentication step with a third-party website, app,
  command-line tool or connector (an OAuth consent page, a
  device-code page, a `gh auth login` or `gcloud auth login` link,
  a developer console where a token or API key is made): the agent
  is to open the page, follow the tool's answer, and give the URL as
  text only when the answer says no browser could be opened; a
  connector tool that opens the page itself needs no second open.
  The answer itself (`browser_handoff_note`) asks for the URL in two
  more cases: after a launch in a default browser the agent still
  shows it, in case no window appeared, and for a page in the
  Browser tab it gives it when the user says they cannot see the
  page.
  A page the daemon
  opened in a Browser tab for the user (`BrowserTabService.open_for_user`)
  is the agent's to complete: its
  `go_to_url` of the same URL takes that tab over
  (`BrowserTabService.take_for_agent`, once per hand-off and never a
  tab a surface opened; `WebUseTool._take_handoff_tab`), so no second
  tab opens and the page is not loaded again, and
  `show_browser(visible=False)` closes it, as the end of the run
  does.  No session is carried
  into such a tab or out of it: the agent's own session is kept aside
  and comes back when its headless browser starts again.  The browser the
  tab launches is the one `core.default_browser.resolve_browser`
  picks — `$KISS_BROWSER`, else the machine's default browser when it
  is Chromium-based, else the first installed Chromium-family
  browser, else Playwright's bundled Chromium (`ResolvedBrowser`:
  name, executable, whether it is the default, and a `note` saying
  why a fallback was taken, which the tab's badge shows on every
  surface, `openBrowserTab.note`) — and one that is installed but
  cannot start (a Chrome whose update replaced the launcher but lost
  the framework it loads, say) is replaced by the bundled Chromium
  (`BrowserTabService._launch_resolved`), the badge's note naming the
  browser that failed and why in the lines `launch_failure_summary`
  keeps of Playwright's message: the headline without the API name
  in front, the first line of the browser's own stderr (`[err]`, cut
  at 300 characters) and the `<process did exit ...>` line, rather
  than the whole command line and call log; a launch that fails
  outright (the bundled Chromium itself) reaches the client that
  asked for the tab as a `browserError` with the same summary.  After
  `launch_persistent_context`, `BrowserTabService._cdp_url_published`
  polls `DevToolsActivePort` every `_PORT_FILE_POLL` (0.02 s) for up
  to `_PORT_FILE_TIMEOUT` (10.0 s) until a fresh DevTools URL
  different from any stale one in the profile before launch is
  written, so an agent attaching right after launch neither races
  before the file appears nor dials a gone browser's port (a browser
  that still publishes none after 10 s keeps showing its tabs while
  logging a warning that no agent can attach).  A
  browser or a Playwright driver that answers no more is ended
  instead of kept as the service's: when the page of an open is not
  there after 5 s (`_TEARDOWN_TIMEOUT`), or a close runs out of its
  time, the browser is asked a question that needs no page, its
  process id, and one that does not answer that within 5 s either is
  withdrawn (`BrowserTabService._withdraw_if_silent`): every surface
  is told that its tabs are closed, the open fails with `The browser
  stopped answering and was closed.`, and the next open launches
  another, where every later open used to wait its whole time behind
  the launch lock.  A page that hangs while the browser answers is
  left to the user.  A driver whose stop is overdue is killed, and a
  browser that outlives it by 2 s is killed by its pid
  (`web_use_tool.end_driver_and_browser`) when the launch could read
  that pid (`BrowserTabService._note_process`) and the process still
  has the identity recorded with it; one whose pid or identity is not
  known is sent no signal and left to exit as the pipe to its driver
  closes.  The toolset
  (`WebUseTool.get_tools`, sixteen tools, `sorcar_agent.BROWSER_TOOL_NAMES`)
  is `go_to_url` (a URL, `tab:list` or `tab:N`), `click`, `type_text`,
  `press_key`, `scroll`, `screenshot` (its `file_path`, default
  `screenshot.png`, is resolved against the task's work dir, parents
  created; optional `description`, default `''`, titles the folded
  tool panel via `DESCRIPTION_TITLED_TOOLS` and captions the image in
  the **Artifacts** line), `get_page_content`, `open_in_user_browser`,
  `show_browser`, `close_browser`, and
  six developer tools — four DevTools inspection tools over the page's
  CDP session and two routes into the user's own Chrome: `evaluate_script(script)`
  runs a function (invoked, and awaited when it returns a promise) or
  a bare expression through one `Runtime.evaluate` and returns a
  string as is, anything else as JSON cut at 20,000 characters (the
  page gets 10 s, the call 3 s more; `_cdp_call(..., timeout_secs=3.0)`
  is the deadline every CDP round trip gets so a renderer that never
  answers cannot hang the tool); `list_console_messages(clear=False)`
  lists the page's console output and uncaught errors as `[level] text
  (url:line)` lines, recorded per page from the moment the tool
  adopts it (`_observe_page`; a tab that existed before an
  `attach_to_chrome` is observed from the attach on), the
  last 200 kept, texts cut at 500 characters; `list_network_requests(url_filter="",
  clear=False)` lists `METHOD status URL (type)` lines (`...` while
  pending, `FAILED: <reason>`), the last 300 per page, URLs cut at
  300 characters; `clear=True` empties the buffer after listing so the
  next call shows only what the next action caused; `wait_for(text,
  timeout=15, disappear=False)` polls the page's rendered text (runs
  of white space read as one space) until the substring appears or is
  gone — `timeout` is clamped to 0.5–120 s — and returns the
  accessibility tree, or `Timed out after Ns waiting for text ...`.
  The `[N]` ids of that tree are one snapshot of the page
  (`_get_ax_tree`, `_number_interactive_elements`): every read takes
  Playwright's `mode="ai"` ARIA snapshot, which gives each reachable
  element a reference to that very DOM node (`aria-ref`), and replaces
  the ids of the read before it; `click` and `type_text` resolve an id
  to that node wherever the page has moved it since, and an id the
  last tree does not have, or whose node left the page (removed,
  replaced, or of a document the tab has navigated away from), is
  refused with `Element with ID N has changed since the page was read.
  Call get_page_content() to read the page again and use the IDs it
  shows.` — never handed to a neighbouring element.
  Two routes lead into the user's own logged-in Chrome instead of the
  tool's Chromium.  `attach_to_chrome(cdp_url="http://localhost:9222")`
  connects over CDP to a Chrome the user started with
  `--remote-debugging-port` and adopts its newest tab; from then on
  every browser tool drives that browser, `close_browser` detaches
  without closing it (the built-in Chromium takes over on the next
  call), a Chrome that goes away is reported with the way back
  (`Reconnect with attach_to_chrome(...)`, or `close_browser()`)
  rather than silently replaced, and a `show_browser` relaunch carries
  only the current URL out of it — the cookie jar and localStorage are
  the user's profile and stay there (`_capture_session`).
  `use_my_chrome(action, tab_id, url, script, uid, text, timeout=30)`
  drives the user's everyday Chrome — where Chrome ignores
  `--remote-debugging-port` on the default profile since Chrome 136 —
  through the bundled "KISS Sorcar Bridge" MV3 extension
  (`chrome_bridge.py`): `list_tabs`, `open_tab`, `navigate` (what
  is no URL on its own, which Chrome would open as a file of the
  extension, fails with `'example.com' is not a complete URL: write it
  in full, as in https://example.com`; in a Chrome running with no
  window, as on a Mac once the last one is closed, `open_tab` gives the
  tab a window of its own),
  `activate_tab`, `close_tab`, `evaluate` (a script whose page goes
  away under it, by a link, a reload or a closed tab, fails at once
  with `the page went away (it navigated, reloaded or closed) before
  the script finished` instead of at its deadline), `screenshot` (the PNG is
  decoded into `<scratch dir>/chrome-shot-<ns>.png` — `<kiss-tmp>/chrome-shot-<ns>.png`
  with no scratch dir, and in a sub-agent's private `kiss-sub-…`
  folder, which goes with the sub-agent — and its path returned; the extension takes its
  captures a second apart,
  since Chrome refuses a third `captureVisibleTab` within one second;
  the capture is of whatever tab the window shows, so one during
  which another tab of the window was activated, by the user or by a
  page that opened a tab, is not handed back as this tab's: `tab N was
  not the tab its window showed while its picture was taken (another
  tab was activated): take the screenshot again`),
  `snapshot` (an interactive-element listing whose
  numbers feed `click` and `type_text`; what a password field holds
  is never listed, nor repeated by `click`; a control its fieldset
  disables is marked `[disabled]` like one disabled itself; a number is stable across
  snapshots and never reused for another element of the page, nor
  after the extension's worker, the bridge or KISS restarts (each
  snapshot numbers from a block it reserves in the profile's
  `chrome.storage.local`, `reserveUids`; counted from the bridge's
  commands, the numbers began again and gave an older chat's handles
  to other elements), and the
  element owns it through the document's `kissUids` registry, which
  `cloneNode` and an `innerHTML` round trip do not copy into, so a copy of the element, or a
  replacement that took its place, never answers to it — `click` and
  `type_text` on a number whose element is gone fail with `element [N]
  no longer exists — the page changed; take a fresh snapshot`;
  `click` on a disabled control fails with `element [N] is disabled:
  nothing was clicked`, and on a link into another tab (`_blank` or a
  named target), which Chrome's pop-up blocker opens for a user's click
  only, its reply adds `the link targets <target>, and Chrome blocks a
  new tab for a scripted click: if none opened, open_tab <address>`
  (the link's `href` as the page resolves it);
  `type_text` replaces what an input, a text area or an editor holds
  and changes nothing else: a checkbox, a button or a list fails with
  `element [N] is a <input type=checkbox>, not a text field`, and a
  field whose type drops the text, letters in a number field, with
  `element [N] <input type=number> did not take the text and was left
  unchanged`, and a disabled or read-only field with `element [N]
  <input type=text> is read-only and was left unchanged` (the `readonly`
  of a slider or a colour well is no lock)), each waiting `timeout`
  seconds for the extension's answer (`ChromeBridge.call`; the frame
  carries a `timeout_ms` a tenth short of that, at least
  `_REPLY_MARGIN_MIN_SECS` (0.3 s: Chrome on macOS fires the timer of
  an extension's service worker up to 0.15 s late) and at most
  `_REPLY_MARGIN_SECS` (1 s) short, never more than half of it, so the
  extension's own deadline
  normally answers first with an ordinary error, `command exceeded its
  Ns deadline`, and keeps the connection — `COMMAND_DEADLINE_MS`, 30 s,
  applies only to a frame without `timeout_ms`; an answer still
  missing at the tool's timeout is waited for `_LATE_REPLY_SECS` (10 s,
  the timeout again at most) longer, because Chromium runs an
  extension's service worker at background priority and its answer
  leaves a machine short of CPU late; a command the extension has not
  answered by then drops the
  connection, shutting the socket down before the close so the close
  returns at once instead of waiting on a stuck sender, and the
  extension reconnects.  A tab with no page loaded in it (one Chrome's
  Memory Saver discarded, one not loaded yet after a session restore,
  one whose page crashed) is loaded again where it is before
  `evaluate`, `snapshot`, `click`, `type_text`, `screenshot` or
  `activate_tab` reads or shows it: a script there would read an empty
  page and a capture show a blank one; the commands of a tab share
  one such load, which is waited for 15 s at most, whether Chrome
  answers the reload or not (`restore`), so a load that never ends
  does not hold every later command of the tab.
  A result of more bytes than the bridge takes
  in one frame (`MAX_MESSAGE_BYTES`, 64 MiB, which would close the
  connection with every other command on it) is answered by the
  extension as an error instead, `the result is larger than the 64 MB a
  reply may be: return less of it`.  The write itself is bounded too: a watchdog
  bound to that connection's socket shuts it down when the deadline
  passes mid-`send` (a peer that stopped draining its socket would
  otherwise block `sendall` for good), the call fails with `the
  extension stopped reading; '<cmd>' could not be sent within the Ns
  left of its timeout`, and the watchdog is cancelled once the write
  returned so it never cuts a later, healthy connection.  A command
  that gets the connection with less than `_SEND_MIN_SECS` (0.05 s) of
  its timeout left is not written at all (the wait for a busy
  connection can end late and still get it; a watchdog of nothing
  would cut a healthy connection and lose every answer in flight): it
  fails with `the extension connection stayed busy past Ns; '<cmd>'
  was not sent`, the connection stays, and a detach is asked for
  again.  The
  bridge's locks are reentrant and taken through
  `kiss.core.locked.locked_call`, so a Stop landing right after an
  acquire cannot leave a lock held by a dead thread.  On the
  extension's side the deadline travels into every stage of an
  `evaluate`/`snapshot`/`click`/`type_text`: a command whose deadline
  passed while it waited in a queue (`command waited out its Ns
  deadline in the queue`), on a busy renderer (`command exceeded its
  deadline before the page ran it`, checked by the injected script
  itself against the page's clock) or before the CSP fallback's
  debugger attach refuses to run, since KISS was already told it
  failed, and the deadline detaches only the debugger attachment the
  timed-out command itself made, never the next command's on the same
  tab; a command whose connection is gone, dropped by KISS or
  replaced by another, is past its deadline too (`pastDeadline`), so
  what it has not begun by then, an injection or a switch of tabs,
  does not land on a page nobody asked it of any more).  `timeout` is
  bounded to 1–120 s (`my_chrome._wait_secs`), and one that is no
  number of seconds, NaN included, sends nothing: `Error: the timeout
  must be a number of seconds, not ...`.
  Under the daemon both routes show the user what the agent does in
  that Chrome: the tab `attach_to_chrome` adopts and each tab the
  agent moves on to (`WebUseTool._mirror_page`), and the tab a
  `use_my_chrome` action worked in (`chrome_mirror.show`: the new tab
  of `open_tab`, none for `list_tabs`; the tab is shown for the
  connection that answered the action, `ChromeBridge.call_from`, so
  an answer that arrives once another Chrome profile has connected,
  or once that connection reported the tab closed, shows nothing,
  `tab_shown`, and a removal an older connection reports does not
  close a tab of the same id that a later one showed, `tab_gone`),
  are streamed as Browser tabs
  on every surface (`tab_mirror.mirror`, `BrowserTabService.mirror`,
  `server/browser_mirror.py`), where the user can watch, click and
  type, also from a device that cannot see that Chrome.  Such a tab
  stays the user's: it is cast as it is, never resized, navigated or
  closed by the daemon, and the mirror's DevTools session is attached
  only while a surface shows it, so the mirror puts Chrome's
  "debugging this browser" bar on a `use_my_chrome` tab only while
  somebody watches.  Watched or not, the bar also shows on a page
  whose CSP forbids `eval`, for as long as one `evaluate`,
  `snapshot`, `click` or `type_text` script runs there through the
  debugger instead (the CSP fallback, `background.js`
  `evalViaDebugger`).  Closing the Browser tab leaves the Chrome tab open, and
  the tab is not shown again before its tool has let go of it
  (`BrowserTabService.unmirror`); the Browser tab closes when the
  Chrome tab is gone (`TabGoneError`), on `close_tab`, and when the
  tool lets go of an attached Chrome (`close_browser`, the end of the
  run).  When Chrome detaches the debugger with `reason: "target_closed"`
  (used both for a closed tab and for navigating to a restricted page
  no extension may debug), `chrome_mirror` wraps the detach as
  `tab_mirror.Taken`: `MirroredTab._on_ended` keeps the Browser tab
  open, stops casting, and has `_sync` run again `_ATTACH_INTERVAL`
  (2.0 s) later.  `_sync` attaches the session only while a viewer
  shows the tab: with none it lets the session go and schedules no
  further try, and the next viewer's `show` runs it again.  If
  attaching or casting raises a `MirrorError` (such as Chrome refusing
  to debug a `chrome://` page; when Chrome refuses the attach because
  the page holds another extension's frame, `_OTHER_EXTENSION`,
  `chrome_mirror._in_plain_words` prepends a plain-English notice
  saying the picture resumes once that frame is gone, `_NO_PICTURE`,
  before Chrome's refusal, while a casting command refused in the
  same words is reported as Chrome worded it,
  `ChromeTabSession.send`), `_sync` lets the session go, records
  `_refusal`, emits `browserError` and tries again `_ATTACH_INTERVAL`
  later (closing the tab only on `TabGoneError`), and `_tell_state`
  re-emits `browserError` after each `browserState` while `_refusal`
  holds, because the page takes a `browserState` for the end of an
  error (`view.state` clears it); in `media/browserTab.js`,
  `view.error` shows the error bar under the address bar and hides the
  `"Connecting to the browser…"` placeholder so both are never visible
  together.  A process that serves
  no surfaces mirrors nothing, and a tab that cannot be shown is
  driven all the same.  A task that runs on another machine than the
  one the user sits at reaches the Chrome of the user's machine:
  `use_my_chrome` is relayed to the daemon the task's chat tab is
  shown through (`my_chrome.call`, `user_browser.UserBrowser.call`; a
  `userChromeCall` frame on the machine stream that names this
  machine's owner in `user`, answered in `userChromeResult` pieces),
  which runs it for its own owner alone (failing otherwise with `the
  machine you sit at runs Chrome calls for its own owner alone, and
  this task is another account's`) and only while its `chrome_bridge`
  setting is on, failing otherwise with `the Chrome bridge is switched
  off in the settings of the machine you sit at`; a task shown through
  no such daemon uses this machine's bridge
  (`my_chrome.call_here`).  The bridge is a loopback
  WebSocket server on an ephemeral `127.0.0.1` port with a mutual
  challenge–response handshake (`challenge` nonce → `hello` with
  `sha256(token:nonce)` → `hello_ok` with `sha256(nonce:token)`; the
  token never crosses the wire, a wrong proof gets `hello_error` and
  a 4001 close, a `hello` whose `version` is not the installed
  manifest's (`extension_version()`) gets `hello_error` and a 4004
  close, a second Chrome profile connecting replaces the first
  with a 4002 close — sent from a thread of its own, since the close
  waits up to websockets' 10 s close timeout for the old peer's close
  frame and a wedged old profile must not hold the new connection's
  reads for that long — `ping`/`pong` frames keep the service worker
  alive, and a `chrome.alarms` tick every 30 s, armed from the first
  connection attempt until another profile replaces this one, starts
  the next worker after Chrome ended one; a replaced profile stays
  down across its workers, by an alarm that never rings and only
  marks it, `kiss-bridge-displaced`, so a worker Chrome starts for a
  closed tab does not take the bridge back, and what the user does,
  starting Chrome, installing the extension or clicking its toolbar
  icon, connects it again, `wake`).  The extension files
  (`manifest.json`, with the product
  name filled in so a white-label install never shows "KISS Sorcar",
  and the worker it names, `background-<version>.js`) are installed
  into `chrome_bridge.extension_dir()`, a folder directly in the home
  directory named after the state directory (`~/kiss_chrome_extension`
  for `~/.kiss`, `~/s10s_chrome_extension` for a brand's `~/.s10s`:
  the "Load unpacked" dialog shows no hidden folder such as `~/.kiss`;
  a `$KISS_HOME` that is not directly in the home directory keeps
  `$KISS_HOME/chrome_extension/`),
  on the first bridge start and refreshed when the bundled copy
  changes; the user loads that directory once as an unpacked
  extension (`chrome://extensions` → Developer mode → Load unpacked),
  and the tool's error says so while no extension is connected.
  Until 2026-11-29 the folder was `$KISS_HOME/chrome_extension/`
  everywhere: an install turns such a folder into a symbolic link to
  the new one, after copying every file the new one lacks (the
  workers of other builds, the `bridge-config.json` of a daemon still
  running, anything else put there, subfolders included, a link as a
  link; only the bridge's own lock and staging files are left behind),
  so a Chrome
  that loaded the extension from the old
  path keeps running it, also after a restart (it is the same
  extension to Chrome, whose id comes from the path it stored); where
  the link cannot be made (Windows without the privilege) a warning
  is logged and the extension has to be loaded from the new folder.
  The installed manifest's `version` names the build (`1.` and three
  numbers of a hash of both bundled files), and every build's worker
  has a file of its own: Chrome reads a worker's size and, about a
  millisecond later, its bytes, and a worker replaced in between by a
  longer one was cut off at the old size, leaving an extension whose
  worker did not parse.  So no worker file is ever replaced or
  removed: an install writes its worker, then replaces the manifest
  atomically, and leaves the workers of other builds (the
  `background.js` of earlier installs among them, some 50 KB each)
  where they are, since a Chrome that loaded an earlier manifest
  starts that manifest's worker from disk whenever the extension is
  switched on.  On Windows that replace is not atomic for Chrome,
  which opens the file without sharing deletion: for an instant
  after the rename (some 0.2 ms on an idle machine, longer on a
  loaded one) Chrome is refused the file (`Manifest is not valid
  JSON.  File locked.`) and, far more rarely, finds no file under
  the name (`Manifest file is missing or unreadable`).  A Chrome that
  happens to start in that instant runs without the extension until
  it is started again or the extension is loaded again by hand; an
  upgrade replaces the manifest once, and no other way of replacing
  the file is rid of the instant (the docstring of
  `install_extension` has the counts measured with a rename and with
  a hard link).
  Chrome runs the worker it loaded until the extension is reloaded
  (or Chrome starts again), so a refreshed install reaches a running
  Chrome by a reload, which the worker does itself: a `hello` of
  another version is refused, and a worker so refused (close code
  4004) that finds another version on disk than the one Chrome loaded
  calls `chrome.runtime.reload()`; one that finds its own version
  there asks again three seconds later.  A worker from before that
  answer keeps running: the tool's error asks for one click on the
  extension's reload button on `chrome://extensions` (`Chrome loaded
  its copy of the ... Bridge extension before the one in <folder> was
  installed`).  Chrome runs an unpacked extension only in Developer
  mode: with the mode off, an extension that reloads (by itself or by
  that button) or a Chrome that starts shows it switched off until
  the mode is on again.  No worker can tell the mode, so the Settings
  help says to leave it on and both errors of the tool name it.  Next
  to them `bridge-config.json` (mode 600) names the live port and
  token; the extension re-reads it on every reconnect attempt, so a
  restarted daemon on a new port is found without touching Chrome,
  and `stop` removes the file only while it still holds this server's
  token.  The `chrome_bridge` key of `config.json` (default `true`;
  the settings panel's "Drive my Chrome" checkbox, whose "?" button
  unfolds the install steps under the box (a disclosure,
  `setConfigHelpOpen`) and names the folder to load: the
  `chrome_extension_dir` of the `configData` reply, so the folder of
  the daemon the sheet is for, wherever its `$KISS_HOME` is) makes the
  daemon own the bridge: `chrome_bridge.start_if_enabled()` runs at daemon
  start and after every settings save (`install_extension()` runs
  unconditionally at every start even when `chrome_bridge` is `false`,
  and `install.sh` also runs `install_extension()` on fresh installs
  and updates so an updated installation whose old daemon stays
  running still gets the folder; when enabled it
  starts the bridge with `takeover=True`, so its port and token
  replace whatever the file named; a start failure is logged and the
  first tool call retries lazily; switching the key off takes effect
  at the next daemon start) and
  `ChromeBridge.shutdown()` runs when the daemon stops.
  `start_if_enabled(True)` also runs at the start of a task whose chat
  is in a project that switches "Drive my Chrome" on
  (`TaskRunner._enter_project`); the bridge is the process's one, so
  it then serves every later task, and a project that switches the
  setting off does not stop a running bridge.  With the key
  off, or in a CLI run, the first `use_my_chrome` call starts the
  bridge itself and waits up to 5 s for the extension to find the new
  config; a lazy start that finds another process's bridge still
  answering on the file's port (recognised by the `challenge` frame it
  sends, so a reused port does not count) does not steal the
  extension but returns `Error starting the Chrome bridge: another
  KISS process already serves the Chrome bridge on port N ... run this
  task through that process`.  That probe, the start of the server
  thread and the write of `bridge-config.json` are one critical
  section under the file's lock (`_config_lock`, given up after
  `_CONFIG_LOCK_TIMEOUT_SECS`, 5 s), so two processes starting
  together cannot both find no live bridge and both publish
  (`ChromeBridge._publish`): the socket is bound after the probe, the
  file is written atomically next, and the serving thread starts
  last, still under the lock, so the next starter's probe (which
  needs the server's challenge frame) waits for the lock and finds
  the bridge answering, while an extension connection arriving
  between the write and the thread's start queues on the bound
  socket; a start that the probe, the lock, the write or the thread's
  start refuses is stopped (`stop()`: the bound socket closed, a file
  written by then removed) and publishes nothing.  `stop()` ends the
  serving loop by closing the listening socket, and may do so while
  the loop is still starting: a socket closed between the loop's
  lookup of its descriptor and the selector's registration of it made
  that registration fail (`EBADF`) and the thread die with a traceback
  on stderr, so the thread runs the loop through
  `chrome_bridge._serve_until_closed`, which takes an `OSError` over a
  socket that is closed by then as the loop's end (logged at debug
  level) and re-raises one over a socket still open, a loop that
  failed for another reason.  The bundled `/devtools` SEA
  (`devtools_sea.py`) packages this workflow — act, then verify the
  effect with `wait_for`, `list_console_messages`,
  `list_network_requests` and `evaluate_script` instead of re-reading
  the tree blindly, plus the two routes into the user's Chrome — as a
  system-prompt addendum and forces `use_web_tools` on; it replaced
  the former `browser-devtools` skill.  A browser the
  agent runs without a window is a headed Chromium on a private Xvfb
  display when one can be started (headless mode is the first thing
  bot-protection scripts detect); real headless mode is the fallback
  (macOS, Windows, Linux without Xvfb), and there the browser is
  given its own headed user agent through Chrome's `--user-agent`
  switch rather than a page script (which leaves `navigator.appVersion`
  disagreeing and failed every Cloudflare managed challenge): the
  first headless launch of a Chrome build in the process reads
  `navigator.userAgent`, turns `HeadlessChrome/<v>` into `Chrome/<v>`
  (`web_stealth.headed_user_agent`), remembers it per channel and
  relaunches with the switch; later launches get it up front, and a
  remembered string whose major version no longer matches the browser
  (Chrome updated under the daemon) is forgotten and relearned once
  (`WebUseTool._reconcile_headless_user_agent`).  `WebUseTool` also
  passes `ignore_default_args` with `web_stealth.DROPPED_DRIVER_SWITCHES`
  (`"--disable-field-trial-config"`), dropping the driver's default
  switch that otherwise alters Chromium's TLS and HTTP header
  fingerprint relative to stock Chrome.  A browser nobody
  watches through its own window (the agent's windowless one, and the
  Browser tab's wherever it runs, since that one is watched through
  its stream) is launched without WebAuthn
  (`web_stealth.disabled_blink_features`, `WebAuth` added to
  `--disable-blink-features`): a security-key, passkey or Touch ID
  request opens a native Chrome dialog that is in no frame of the
  stream, is invisible to the agent and takes every click from the
  page under it, so sign-in pages offer their other methods instead.
  On Linux such a browser also finds a stand-in `xdg-settings` first
  on its `PATH` (`web_stealth.external_app_guard`, written to
  `$KISS_HOME/browser-shims/`): it answers Chrome's `check
  default-url-scheme-handler` with `yes`, so Chrome drops a link to a
  desktop application (`slack://`, `zoommtg://`) instead of raising
  its "Open xdg-open?" dialog, which nobody could answer and which
  blocks the page; every other call goes to the machine's own
  `xdg-settings`.  A page that
  answers with a bot-protection interstitial is recognised by
  `web_stealth.challenge_vendor` (Cloudflare, Anubis, Akamai,
  Imperva, PerimeterX/HUMAN, Google's `/sorry/`, DuckDuckGo's picture
  puzzle — `DUCKDUCKGO_PUZZLE`, bare title `"DuckDuckGo"` with body
  text starting with `"Unfortunately, bots use DuckDuckGo too."`
  (after optional whitespace and an optional `"DuckDuckGo"` label) —
  and generic CAPTCHA
  pages, from the block page's own title and body wording; Anubis also
  from its solver script path
  `/.within.website/x/cmd/anubis/static/js/main.mjs`
  (`_has_anubis_solver`), so custom-branded or translated Anubis pages
  are recognised too; AWS WAF's blank token challenge and its "Human
  Verification" CAPTCHA puzzle also from the page's `*.awswaf.com`
  script URLs) and given
  `web_stealth.challenge_wait_secs(vendor)` to clear on its own: 12 s,
  45 s for Anubis's CPU-bound proof of work, 5 s for
  `CLOUDFLARE_BLOCK` (Cloudflare's HTTP 403 "Sorry, you have been
  blocked" page — matched by the `"Attention Required! | Cloudflare"`
  title alone, or in the body only when `"Sorry, you have been
  blocked"` leads the page text after optional whitespace alongside
  `Ray ID` or `Cloudflare`, so articles or conversations that merely
  quote the headline are not flagged — where
  `WebUseTool._reopen_cleared` checks
  `web_stealth.untried_clearance` and re-requests the page if its
  Precursor script sets a `cf_clearance` cookie not yet tried, bounded
  on total and repeated blocks, and `web_stealth.block_advice` reports
  a persistent block without telling the agent to complete an
  interactive check), 3 s for AWS WAF's puzzle
  (which only a person solves; its "Begin" button is never pressed),
  0 s for `DUCKDUCKGO_PUZZLE` and `REDDIT_BLOCK` (neither clears on its
  own), re-derived when one interstitial gives way to another's; a vendor with a widget
  gets it pressed like a person after a 1.2 s reaction time —
  Turnstile's box once, a 60-140 ms click; HUMAN's `#px-captcha`
  press-and-hold button (walmart, fiverr) with an 8-10 s hold under a
  drifting pointer (`press_hold_secs`, `hold_tremor`,
  `PRESS_AND_HOLD_BOX_JS`; the button itself is pressed when it has a
  usable box, found by its ARIA role in the widget's visible frame,
  `press_and_hold_box`, else the visible frame's own box, since
  fiverr's widget is a 600 px column with a 310 px button at its left
  edge and a hold at the widget's middle missed it; hidden honeypot
  copies of the frame have no usable box and are skipped) and, when
  the bar is still showing 5 s after release, a second hold
  (`widget_presses`); each press extends the wait by the vendor's
  allowance.  Since 2026-12-19 a read of the page that times out
  while it is checked again (a cleared challenge POSTs its form back
  and the site's answer can take longer than the read's 10 s, as on
  worldwide.espacenet.com) is not a failure: the check is simply
  repeated until the wait runs out.  A page still blocked is
  reported to the model as a `Note:` naming the host, the vendor and
  the seconds actually waited, with the advice to call
  `show_browser()` so the user can complete the check or to use
  another source (`WebUseTool._settle_challenge`; a Google search
  that got the `/sorry/` page, or a DuckDuckGo search
  (`duckduckgo.com`, `www.`, `html.` or `lite.` with an empty path or
  `/`, `/html`, `/html/`, `/lite` or `/lite/` and a nonempty `q`
  parameter in the URL)
  that hit `DUCKDUCKGO_PUZZLE`, is re-opened on Bing instead with a
  note saying so (`web_stealth.search_block_reason`,
  `web_stealth.search_fallback_url`), and a semanticscholar.org paper or search page kept
  behind AWS WAF's puzzle — the site's policy for this network's IP
  address, which an un-automated Chrome meets too — is looked up on
  Crossref's open works API, `web_stealth.content_fallback`, rendered
  as a page by `CROSSREF_RENDER_JS` with a note naming the terms and
  the count, unless the user can see the page and may be solving the
  puzzle; when Crossref gives no works list the puzzle is reopened
  and reported as before).  A Playwright driver
  that died under the tool is detected before every call
  (`web_use_tool._driver_is_dead`, `web_stealth.DRIVER_EXITED_MESSAGE`)
  and discarded instead of waited on (`WebUseTool._discard_dead_driver`):
  no graceful close goes to it, every reference is dropped and the
  driver stopped; a Chromium the tool launched itself is killed by its
  recorded pid and the next call launches a fresh driver and browser,
  while in the Browser tab, where the browser is the daemon's and no
  pid is recorded, only the dead driver's tab is closed through the
  daemon (a popup followed just before is found by the target id
  recorded at adoption, `BrowserTabService.tab_for_target`) and the
  next call starts a new driver that reconnects to the daemon's
  browser and opens a new tab (`_attach_live`).  On Windows, since
  12-26, a driver that the tool itself killed counts as dead from the
  kill on regardless of what its event loop has seen
  (`web_use_tool._KILLED_DRIVERS`, filled by `_kill_with_descendants`
  after ending the driver's descendants and read by
  `_driver_is_dead`), because the driver can answer the killed call
  with its browser's death before the loop sees the driver exit, so
  the next call used to launch its browser on the dying driver.  A
  driver that is
  alive but no longer answers is bounded the same way: the page reads
  whose `timeout` only the driver enforces (`wait_for_function`,
  `aria_snapshot`, `inner_text`) get the loop's own deadline a round
  trip (`_CDP_CALL_TIMEOUT_SECS`, 3 s) beyond the driver's
  (`web_use_tool._page_read`, failing with `Timeout <N>ms exceeded: the
  browser did not answer`); a call whose cancel the driver does not
  acknowledge either has the driver killed a round trip after its
  deadline (`_cdp_call`'s loop timer, `_kill_driver_unless_done`, left
  inert once the call ended), so the call fails at once and the next
  call relaunches; and a graceful close unanswered within its watchdog
  (`_CLOSE_WATCHDOG_SECS`, 15 s) plus a round trip, or a detach from an
  attached Chrome unanswered within a round trip, discards the driver
  whole (`_discard_dead_driver(why=...)`) instead of waiting on it.
  A new driver that has not answered its handshake within 30 s
  (`_DRIVER_START_SECS`) is killed, which fails the start instead of
  waiting for good, and a start that does not return, by that failure
  or by a Stop, which is held until the start has ended, ends the
  driver it spawned with the start's event loop
  (`WebUseTool._start_playwright`, `_end_start`).  The event loop of a
  driver ended by `_end_start` or whose `stop()` failed
  (`_stop_playwright` kills and reaps the driver and calls
  `_close_stopped_loop`) is closed by `web_use_tool._close_loop` only
  when it is neither running nor already closed (a running loop in
  `_end_start` goes to `_stop_playwright`, and `_close_stopped_loop`
  skips a running or closed loop instead of running
  `connection.cleanup()`, cancelling tasks and closing it).  It runs a
  plain `loop.close()` on macOS and Linux; on Windows, since 12-26,
  `_forget_finished_operations` first unregisters non-pending
  `_OverlappedFuture` operations of the loop's proactor and calls
  `proactor._poll(0)` (a Stop raised in `select` as
  `GetQueuedCompletionStatus` returned took the pipe read's completion
  report with it, and the completion port reports nothing twice, so
  `loop.close()` waited for good), and a loop that is neither the
  exact class `asyncio.SelectorEventLoop` (`type(loop) is`, not a
  subclass) nor a proactor loop with the expected private layout
  (`_proactor`, callable `_unregister`, `_cache`, `_OverlappedFuture`,
  `_poll`) is left open with a warning (`The event loop of a stopped
  Playwright driver is neither asyncio's selector loop nor a proactor
  loop laid out as expected: it is left open`) and a permanent
  reference (`Py_IncRef`) so its memory and handles stay until process
  exit rather than blocking.
  Every other request
  the tool waits on, the launch, a new tab, a navigation, a click, a
  screenshot, a pause, is ended on the tool's side a round trip after
  the timeout the driver was given with it (`WebUseTool._driver_call`):
  a driver that stalls is killed, the pending call fails with its
  usual error and the next call relaunches.
  A `click` presses a random point near the element's middle that the
  pointer glided onto, once a hover onto that point, bounded at 5 s,
  has shown it hittable; a point that is not (the gap between two
  lines of a wrapped link) falls back to the plain centre click
  (`WebUseTool._human_click`).  The click is issued once: the check
  used to be a `trial` click, whose press the driver carries out for
  real and withholds from the page, and one ended by its timeout in
  the middle of that press let the page take a click that the tool
  then issued again.  Before `click`, `press_key` and
  `type_text(..., press_enter=True)`, `WebUseTool._popups` queries
  CDP (`Target.getTargetInfo` and `Target.getTargets`, sharing
  `_POPUPS_TIMEOUT_SECS`, 12.0 s, across the attach and both calls)
  for child tabs whose `openerId` is the current page, and afterwards
  `WebUseTool._adopt_new_tab` waits up to `_LIVE_PAGE_TIMEOUT`
  (15.0 s) while `_popup_pending` shows the browser opened a child
  tab whose Playwright `page` event has not yet arrived, so
  slow-answering `target="_blank"` links still hand focus to the new
  tab.
  Raw input (`mouse.move`, `mouse.wheel`, a key press, typed text),
  which the Playwright protocol gives no timeout, runs behind a
  liveness probe of the page (`_require_responsive_renderer`) and
  under a watchdog (`WebUseTool._input_hang_watchdog`,
  `_INPUT_WATCHDOG_SECS`, 15 s, more for a `scroll` or a `type_text`
  whose legitimate duration grows with its size): a page whose handler
  never returns once the probe has passed costs a Chromium the tool
  launched its process, an attached Chrome only the tool's own driver,
  and a Browser-tab page its hung script, which the daemon stops (the
  tab is closed only when the page stays unresponsive after that).
  Each of those recoveries ends the pending call only through a
  driver that still reports it, so a second watchdog kills the driver
  15 s after the first one's deadline (`_INPUT_DRIVER_GRACE_SECS`); it
  is the only bound of a Browser-tab page whose tab id is unknown.
  Where no browser pid is known (its capture at launch timed out), the
  first watchdog kills the driver instead, and the Chromium it
  launched exits with it.
  The kill (`web_use_tool._terminate_pid_escalating`, SIGTERM then
  SIGKILL) re-checks the process's recorded identity before each
  signal and refuses a pid it cannot verify; on Linux the signals go
  through a pidfd opened before the first check, and on Windows a
  handle on the browser (`processes.pin_process`) keeps its pid from
  being reused; with a pinned handle, each attempted signal also sweeps
  the browser's descendants (`processes.end_pinned_descendants`:
  recursively sweeps every process recording a pinned parent's pid
  that started no earlier than that parent, requiring a known parent
  creation time, terminating each matched descendant and holding its
  handle open as a parent for further matches, repeating snapshots
  until none are added or `_DESCENDANT_SWEEP_SECONDS`, 5 s, elapses),
  even when the browser exited between the identity check and the
  signal (no sweep runs if the browser is already dead at `_pid_alive`
  or its identity is unavailable before the signal), since Windows
  ends no child with its parent and a killed Chromium used to leave
  its renderer, GPU and utility processes running.  A throwaway
  profile (sub-agents: a `kiss_web_profile_…` directory made in
  `self._tmp_dir`, by default the system temp dir, on the first
  launch) is deleted by `WebUseTool.close` (`_rmtree_logged`, logging
  a warning if removal fails or leaves the directory behind); on
  Windows, since 12-26, `web_use_tool._rmtree_when_free` retries any
  `OSError` other than `FileNotFoundError` every 0.05 s for up to 5 s
  (`_PROFILE_FREE_SECS`) while a killed browser's processes finish
  closing open files (Windows deletes no open file, so an ended
  browser used to leave the profile behind; on macOS and Linux one try
  runs), refusing removal if the initial `os.lstat` fails or returns
  no file id (`st_ino == 0`) and checking via `os.path.samestat`
  before each `shutil.rmtree` try that the path is still the original
  directory (stopping as gone if replaced, though a replacement
  between the check and `shutil.rmtree` is not seen).
  An iframe of another site, whose renderer is not the page's own, no
  longer costs the browser when its script never returns: each move
  of the pointer's curved path gets a round trip to be acknowledged
  (`_pointer_step`, `_CDP_CALL_TIMEOUT_SECS`), and one left
  unacknowledged while the page itself still answers ends the path
  there, the pointer going straight to the target the way
  Playwright's own click puts it (`_move_mouse_to`; a page that does
  not answer either was wedged by the move itself, which is then sent
  again without a deadline for the watchdog to end like any other hung
  input).  A `scroll` whose pointer landed on such a frame turns no
  wheel, which would be held as the pointer was: the page's script
  scrolls in the wheel's stead (`_SCROLL_AT_POINT_JS`), the
  nearest box around the point that scrolls that way and has room
  left, else the page, looked for through open shadow trees and the
  frames whose document the page's script can reach (same-origin
  ones, drawn at whatever scale), a box or document that hides its
  overflow (`overflow: hidden`) passed over and one that keeps its
  scrolling to itself (`overscroll-behavior`) ending the search.  It
  is a stand-in, not the wheel: the boxes are taken from the element
  tree, so content laid out against a box further out
  (`position: fixed` inside a box that scrolls) is still looked for
  in the boxes it is written in, and each box is scrolled by the
  delta in its own pixels, which is not what a wheel turns a zoomed
  one by.
  The raw-input watchdog and the one on the
  driver's stop are armed and cancelled by `web_use_tool._under_timer`
  (`try`/`finally` around the guarded call, not a `with` block), so a
  Stop landing as a timer starts cannot leave it armed to kill the
  browser or driver of whatever runs next.  A timer that has already
  fired, or a recovery it handed to the daemon's loop, signals nothing
  once its operation has ended either: every signal goes through
  `_Watchdog.act`, under the lock `_Watchdog.end` takes.
- **`auto_classify`** — per-run pre-run task classification.
  `None` falls back to the daemon's configured default (the settings
  panel's "Classify tasks before running" checkbox, persisted as
  `classify_tasks`; `task_classifier.classification_enabled`).
- **`use_memory`** — per-run persistent agent memory
  (`kiss.core.memoryfield`): the seven `memory_*` tools plus the
  memory protocol prompt block, and a recall the run makes for free
  before its first model call: the whole task text (its head and
  tail past 4,000 characters) is the search query, and the five best
  non-generated pages (`RECALL_PAGES`, 5) are appended to the task
  message under `RECALL_HEADING` (`# Memory pages relevant to this
  task`), one line each with name, title and optional summary, plus the
  verification date when available (only agent-written pages, including
  legacy pages without a `writer`, fall back to the update date;
  unverified job-written pages show no date), followed by up to three
  best generated knowledge pages (`RECALL_GENERATED_PAGES`, 3, under
  `RECALL_GENERATED_HEADING`, searched with `generated=True`, without
  a second sync or the reranker, skipping any page already listed
  above) so generated `writer: knowledge` pages never crowd out
  hand-written pages, for the model to `memory_read` / `memory_pull`
  as it needs (`MemoryTools.recall`; if the non-generated search fails,
  nothing is appended; if the generated search fails, recall keeps the
  first search's results).  Each memory directory's SQLite index
  (`<sanitized-model-code>.sqlite3`, for example
  `text-embedding-3-small.sqlite3`, `memoryfield.index.SCHEMA_VERSION`
  `"7"`) stores `pages`,
  `statements` and four derived tables (`memoryfield.derived`, all
  updated inside the page-row transaction): `chunks` (1-bit SimHash
  codes of page vectors in `codes.CHUNK_SLOTS`, 1,024-slot rows,
  reloaded incrementally by revision), contentless FTS5 `lexical`
  (`porter unicode61`, fed words cut by `memoryfield.lexical.folded`),
  per-page/per-statement `terms` and document frequencies `df`, plus
  partial indexes `pages_generated` and `pages_unsure` so
  `VectorIndex.search(..., generated=True/False)` filters candidates
  on both sides.  First-stage search is hybrid (`VectorIndex.search`,
  `memoryfield.codes`, `memoryfield.lexical`): with
  `keep = max(codes.SHORTLIST, k)` (`codes.SHORTLIST`, 384), the
  in-memory 1-bit SimHash codes (`codes.CodeTable.shortlist`) pass at
  most `keep` eligible slots through unchanged, and otherwise retain
  up to `max(codes.SCAN_KEEP, 8 * keep)` slots (`codes.SCAN_KEEP`,
  4,096) by Hamming distance before asymmetric float-vs-sign scoring
  selects `keep`. In either case `VectorIndex._candidates` then reads
  the exact float32 vectors of the shortlisted pages; on an index
  with statements, the candidate set is the union of up to
  `max(memoryfield.index.SHORTLIST_PAGES, k)` pages by cosine and the
  same number by BM25 (`SHORTLIST_PAGES`, 100; `lexical.plan`,
  bounded by `GATE_BUDGET` 20,000 and `SCORING_BUDGET` 1,000,000),
  ranked by
  `index._fused`, which mixes `PAGE_COSINE_SHARE` (0.25) page cosine
  and 0.75 best-statement cosine with z-scored page and
  best-statement BM25 (`PAGE_BM25_WEIGHT` 0.3,
  `STATEMENT_BM25_WEIGHT` 0.3) and projects the result back onto the
  similarity scale so scores compare across memories.  Statement
  embeddings (`index.serialize_statements`, `STATEMENT_FORMAT` `"1"`)
  are stored as `int8` codes (`"1b"`) whenever every statement stays
  within `INT8_TOLERANCE` (0.05) of its unit vector, falling back to
  `float16` (`"1"`) for sparse vectors; while any candidate lacks
  current statement vectors, the query falls back to page-embedding
  ranking alone, and when selected memories differ in that, all of
  them are searched again by page embedding, whose scores are lower
  than those made with a statement and do not compare with them.  A
  search (the recall's, `memory_search`'s or `memory_pull`'s) runs
  each selected memory on its own worker thread while the task thread
  waits in 0.1 s slices without joining the pool (`MemoryTools.search`,
  `tool_interrupt.result_interruptible`), so a Stop pressed during a
  search lands at once.  Before searching, `memoryfield.tools._sync_for_search`
  starts or joins a single shared per-index-file daemon thread
  (`_Sync`, tracked in `_SYNCS` by `index.path`, so concurrent
  searches embed each page once) and waits at most `SYNC_SECONDS`
  (10.0 s from that sync's start, while `index.embed_query` runs
  concurrently on a 1-worker pool); a search arriving when a sync is
  already `SYNC_SECONDS` old does not wait.  A longer sync continues
  in the background on that daemon thread (process exit does not wait
  for it; batches already written are kept) while the search queries
  what is indexed so far.  A Stop or worker failure while the search's workers are still
  running cancels the sync that search started, even after that sync's
  timed join has expired (while query embedding, stale-hit repair, or
  another memory's worker is still pending); once those workers finish
  cleanly, the background sync keeps running, and another uncancelled
  waiter starts its own sync if the one it waited on was cancelled; a sync error is
  re-raised to uncancelled
  waiters or, when none remain, logged via `user_context.log_failure`
  (without error text for a guest) so the next search syncs again.
  While any selected memory is still syncing (`_syncing`),
  `memory_search`, `memory_pull` and `recall` append `INDEXING_NOTE`
  naming those memories (`recall` still emits `RECALL_HEADING` plus
  that note when nothing matches yet, and `_no_hits` returns
  `"No matches."` instead of `"No memory pages yet."` while syncing).
  `VectorIndex.sync(cancel=)`
  walks the directory in blocks of `SYNC_BLOCK_PAGES` (20,000) pages
  (using `stat_key` with `RACY_WINDOW_NS`, 3 s, racy-clean hashing
  and CAS `revision`/`generation` tokens), starts no further
  embedding batch or directory block once cancelled (cancellation
  before a full listing finishes skips missing-row discovery, while
  already identified stale rows are still processed, and a cancelled
  scan is not recorded as a full pass), and skips the search itself
  once cancelled (`MemoryTools._search_one`).  When the last full pass
  spent more than `FULL_PASS_FREE_SECONDS` (0.05 s) listing the
  directory and reading index rows combined,
  `VectorIndex.full_pass_due` defers the next full listing for
  `FULL_PASS_INTERVAL` (100) times that measured duration after the
  pass finished; `memory_write` and `memory_delete` submit the touched
  page for indexing on a worker thread (`MemoryTools._index_page`) and
  wait up to `WRITE_INDEX_SECONDS` (10.0 s; slow or failed indexing
  does not undo the write or deletion), and `MemoryTools._search_one`
  checks returned hits against disk (`VectorIndex.stale`),
  re-indexing changed or deleted hits and repeating the search up to
  `STALE_ROUNDS` (3) times before dropping any still-stale hit.  The
  sync before a search starts no further batch of pages that are
  indexed and only lack statement vectors, all of them right after an
  upgrade, once it has run 5 s (`memoryfield.tools.BACKFILL_SECONDS`,
  per memory, counted from the sync's start, so the scan and the new
  and changed pages take from it, and a batch under way is finished):
  the rest waits for later searches or a `memory_refresh`.
  A search ranked with statements has a second stage, on by default
  (`memoryfield.rerank`, `memoryfield.tools.rerank_hits`): a
  cross-encoder hosted by OpenRouter (`rerank.RERANK_MODEL`,
  `mongodb/rerank-3`) reads the query beside each of the 30 best
  merged hits (`RERANK_POOL`), a hit shown by its page's title and
  the page's four statements nearest to the query, in one request,
  and those hits are reordered by their first-stage scores and the
  model's relevances together before the cut to `k`.  The stage needs
  an `OPENROUTER_API_KEY`: without one a search is the first stage
  alone.  The `memory_rerank` key of `config.json` (default `true`)
  switches it off, and a non-empty `KISS_MEMORY_RERANK` environment
  variable overrides the key for one process (`0`, `false`, `no` and
  `off` switch the stage off, anything else on;
  `rerank.default_reranker`).  A request that fails, takes more than
  4 s (`RERANK_TIMEOUT_SECONDS`) or does not return one finite
  relevance per hit leaves the hits in their first-stage order, with
  a warning in the log.  The request is not charged to the task's
  budget; on the development questions of four public benchmarks the
  stage cost $0.000336 and took 0.29 s per search (medians).  As for
  `use_memory` itself: `True` enables, `False` disables,
  `None` falls back to the "Use persistent memory" setting of the
  project the run's chat is in, when that project sets one, else to
  the daemon's configured default (the settings
  panel's "Use persistent memory" checkbox, persisted as
  `use_memory`, or the daemon process's `KISS_USE_MEMORY` environment
  variable).  The override is inherited by `run_agent` / `run_parallel`
  sub-tasks and never bypasses the memory safety gates: a run without the basic
  toolset, a tool profile that keeps no memory tool (`shell`,
  `assistant`, `bash`, ...; the tools would be dropped anyway, so the
  recall search and the protocol block are skipped too), a Docker
  run, or a caller-supplied
  `model_config["system_instruction"]` stays memory-free even with
  `True` (`sorcar_agent._memory_root_for_run`).  Pages live in the directory named by the `memory_dir`
  setting, or `$KISS_HOME/memories` when unset;
  a run whose work directory is inside a git repository also attaches
  that repository's domain memory, a sub-directory named after the
  repository's main checkout directory (linked worktrees resolve to it
  through `git rev-parse --git-common-dir`, so they share one domain),
  and outside any git work tree `_repo_memory_domains` falls back to
  `memoryfield.folders.folder_memory_domains`, attaching the domain
  memory of the nearest folder at or above the resolved working
  directory registered in `$KISS_HOME/knowledge/folders.json` by
  `/git_extract_knowledge`
  (`sorcar_agent._memory_settings`, `_repo_memory_domains`).
- **Worktrees are not a setting.**  A run starts in the user's
  checkout.  When `work_dir` is inside a git repository the agent
  calls the `create_worktree` tool before its first edit of a path
  inside the repository that is neither git-ignored nor a scratch file
  (`_guard_worktree`, `_is_scratch_path`; tracked or not),
  which moves the run into a fresh worktree on its own branch (the
  checkout's uncommitted, staged and untracked files are mirrored
  into it, `GitWorktreeOps.copy_dirty_state`, from `git status
  --porcelain -z`, whose NUL-delimited, unquoted output keeps a
  pathname with spaces at an end, a newline, a quote or non-UTF-8
  bytes exact and lists both sides of a rename, as the merge flow's
  changed-file and conflict lists do, `merge_flow._git_paths` and
  the shared `_porcelain_entries` parser; only a rename, `R`, vacates
  its old name in the worktree, a copy, `C`, leaves its source; a dirty
  tracked submodule refuses the snapshot, `cannot snapshot the dirty
  submodule '<path>' of <repo> into a worktree`, since its content
  mirrored into the worktree's uninitialized gitlink would be files
  git never sees there, so no worktree is made and the tool answers
  `No worktree could be created for <repo> (detached HEAD, no commits,
  or a git failure; see the log). Edit its files in place.`),
  and `commit_and_merge` when done, which commits the branch and
  squash-merges it into the original branch: the branch's net change
  since its baseline commit (the one that captured the checkout's
  dirty state when the worktree was made, `branch.<branch>.kiss-baseline`
  in the git config) is merged in one three-way merge with the
  baseline as its base, whatever the branch's history, so an
  intermediate edit the task later reverted cannot conflict and a
  merge commit on the branch cannot stop it.  The merge is computed
  apart from the checkout (`GitWorktreeOps._merged_tree`: `git
  merge-tree --write-tree --merge-base=<baseline>`, which writes a
  tree and touches no file of the user's; a git that cannot do that
  computes the same in a disposable detached worktree, by one `git
  cherry-pick --no-commit` of a synthetic commit holding the branch's
  tree with the baseline as parent, `_squashed_commit`, or by `git
  merge --squash` for a worktree without a baseline), and only then
  are the files it changed moved into the checkout
  (`_move_written_files`) and its index entries published
  (`_publish_index`), so what the user staged besides stays staged.
  The commit is made from an index of its own, and only while `HEAD`
  still names the commit and the branch the merge was computed onto
  (`_commit_merge`); one that still landed on another parent or
  branch, after a `git commit` or `git switch` of the user's, is taken
  off again where the ref's log shows it to be the merge's own
  (`_merge_commit_in_place`), and a checkout found on another branch
  than the original one takes no merge at all.  The manual command a
  failed merge's result tells the user
  to retry with, `git_worktree._manual_merge_cmd`, is one
  cherry-pick of that synthetic commit, created inline by `git
  commit-tree <branch>^{tree} -p <baseline>`, where replaying
  `baseline..branch` commit by commit would refuse a merge commit on
  the branch (`git merge --squash` without a baseline).  A conflicting merge is
  resolved by the bundled `/merge` SEA run as a sub-agent; one that is
  not completed is taken back, and nothing but it
  (`GitWorktreeOps.abort_conflicted_merge`): the paths it left
  unmerged go back to the commit it began on, a path it wrote without
  a conflict that was edited or staged since keeps what it holds
  (`_head_keeping_changes`), the branch is put back by its own name
  and the value it was read with, not by a reset of `HEAD`, and
  nothing is touched once the checkout has left the branch the merge
  began on.  A merge
  that would write over a file git ignores — one on disk at a path the
  branch starts tracking, or an ignored directory in the way of an
  incoming file (`GitWorktreeOps.ignored_collisions`, what `git
  ls-files --others` lists at or under the path) — is refused before
  anything is applied, since both `merge --squash` and `cherry-pick`
  silently replace such a file and no stash holds a copy: the result
  reads as a merge conflict, the branch is kept, and the log names the
  files to move away; the checkout of the original branch before a
  merge runs with `--no-overwrite-ignore` for the same reason, and as
  `git switch --no-guess` (`GitWorktreeOps.checkout`), which takes a
  local branch only: once the branch was deleted, `git checkout` took
  a tracked file of that name for a path to restore, a tag for a
  commit to detach `HEAD` on and a remote's branch for one to create,
  and reported success each time.  A
  repository nested inside the worktree (a clone with a `.git` of
  its own) is a checkout of its own that the enclosing worktree does
  not isolate (`sorcar_agent._in_checkout_of`): a tracked, non-ignored
  edit there needs its own `create_worktree(path)` first.  The commit
  message is generated from the diff and stamped with the user's
  prompt and the task's result (`kiss.agents.sorcar.commit_message`);
  the model call that writes it is billed to the task it commits for
  (`bill_to`), and when a worktree is retired after that task's row
  is already saved (a new task, a new chat, a tab disposal) the spend
  is added to the row and its finished ancestors with a persisted
  `usage_info` event (`_retire_after_task_saved`).  A Stop accepted on
  the `commit_and_merge` call while the `/merge` resolver runs inside
  it ends the resolver at its next safe point — before its next model
  request and once a step's tool results are in its trajectory
  (`KISSAgent._execute_step` calls `tool_interrupt.raise_if_interrupted`
  at both) — so the call ends as interrupted instead of the resolver
  requesting on, or returning a result, after the Stop.  A Stop during the
  merge takes back a half-applied squash when it safely can
  (`_undo_if_applied`, `_undo_merge`): the files the merge wrote go
  back to the commit it was computed onto by git's own per-file check
  (`_move_written_files`: `read-tree -m -u` in a private index for the
  files it changed or deleted, a non-forcing `checkout-index` for each
  one it has to create), so a file that is no longer what the merge
  wrote is not reset and one found where the move would create one is
  not written over, and the merge's index entries follow them, what
  the user staged besides staying staged; a move that refuses takes
  back the copies git is known to have made, where they still are the
  ones it made (by git's own stat check and by the device and inode
  read as the git that made each one returned: git compares no inode
  on Windows or under `core.checkStat=minimal`, where a file of the
  same size put in a copy's place within the same second can pass for
  git's, as one put there before that git returned still can;
  `git diff-files` may tell either by its contents), and
  when git then cannot publish the
  index the files are put back as the merge left them: either way the
  partial merge, conflicts included, stays in the tree and the index
  for the user to settle, with a warning in the log (an index that
  holds conflicts refuses the next merge).  This is git's check, not a
  transaction: an editor can still save a tracked file between git's
  look at it and its write, and a failing filter or an interrupted
  write can leave files applied, which is reported as a refusal with
  the branch kept, never as a merge.  The stash
  the merge made of the user's uncommitted changes
  (`GitWorktreeOps.stash_push` runs `git stash push` inside
  `tool_interrupt.call_without_injection`, so a Stop injected while it
  runs is raised only once the push finishes instead of leaving a
  half-finished stash or a stale `index.lock`) is then popped
  (when that pop fails, the task's result carries a warning telling
  the user to run `git stash pop`), and a `git status` that fails
  keeps the worktree instead of deleting it.  The worktree of a
  finished task is removed without force
  (`GitWorktreeOps.remove_clean`, under the repository lock): `git
  worktree remove` looks for a modified or untracked file itself right
  before it deletes, so one written after the task's own `git status`,
  by a Bash command or an editor, which take no lock, keeps the
  worktree; such a file is committed once more (`kiss: commit
  late-arriving changes`) and the removal tried again.  A clean
  worktree with submodules checked out, which git refuses to remove
  unforced, is moved aside, looked at once more there and only then
  deleted (`_remove_moved_aside`).  One git refuses for another
  reason, a locked worktree, is kept, and `commit_and_merge` answers
  `Cannot merge: '<branch>' is committed, but git refused to remove
  its worktree`, with the `git worktree remove` command to see why
  (`_WorktreeCleanupOutcome.PRESERVED_REMOVAL_REFUSED`).
  Both tools belong to the `edit` tool group; `WorkerSea.tools()`
  strips them, so a worker edits the caller's tree in place.  A
  worktree the agent created but never merged is presented to the
  user with the Merge / Discard bar (each button names the worktrees
  its bar was shown for, and a press that arrives once another task
  has left its own on the tab is refused, `stale: True`, with `These
  are not the changes this button was shown for`,
  `merge_flow._handle_worktree_action`); one with no changes against its
  base (no file its commits changed, no edits on disk or staged in
  its index, no untracked files) is discarded instead (announced
  after the task; silently for a stale resumed session; a discard
  that the repository's lock refuses leaves the worktree pending and
  is told either time as a failed `worktree_result` with the error's
  text, `merge_flow._present_pending_worktree`), with any
  git-ignored output in it, but only when git could list its
  changes (`merge_flow._changed_files_of` answers `None`, not an empty
  list, when the comparison fails: a missing object, an unreadable
  index, a base that no longer resolves, or a `git ls-files --others`
  of the untracked files that failed or timed out walking a huge or
  hung tree, which is unknown rather than "no new files"), since the branch may hold
  the only copy of the task's work — such a worktree is kept and
  presented, with a warning in the log.  `use_worktree` and `auto_commit`
  are removed settings: `sea_settings.REMOVED_SETTINGS` refuses them
  and `uv run sea lint` flags a docstring that still mentions their
  getters (`sea_lint.REMOVED_GETTERS`).
- **`tool_profile`** — the name of the tool profile the run's
  built-in toolset is cut down to: `"full"` (everything), `"review"`
  (the `shell` and `browser` groups, the four read-only memory tools
  `memory_search`, `memory_pull`, `memory_read` and `memory_list`,
  `decide`, `summary` and `talk`; no editing, memory writing or
  dispatch), `"assistant"`
  (the `shell` group plus `ask_user_question`, `talk`, `decide`,
  `summary`, `set_model`), `"bash"` (`Bash` only — the bundled `/sh`
  agent's choice), or a tool group: `"shell"` (`Bash`, `bash_job`,
  `Read`, `run_commands_parallel`), `"edit"` (`Edit`, `Write`,
  `create_worktree`, `commit_and_merge`, `checkpoint`, `rollback`),
  `"browser"` (the sixteen `WebUseTool` tools listed under
  `use_web_tools`, `sorcar_agent.BROWSER_TOOL_NAMES`; the group
  only names them, the setting still decides whether they are
  built), `"memory"`, `"agents"` (`run_agent`, `agent_job`,
  `run_parallel`, `number_of_cores`), `"mcp"` (the configured servers' tools and the
  sign-in pair), `"apps"` (`app_tool_search`, `app_tool_call`: the tools of
  every app the user is signed in to, looked up on demand),
  `"skills"`, `"user"` (`ask_user_question`, `talk`),
  `"decide"`, `"control"` (`summary`, `set_model`).  Join several with
  `+` to keep the union of their tools (`"shell+edit+memory"`);
  `finish` is always added.  `"none"` builds no built-in toolset at
  all: the run's tools are `finish` and whatever `tools([])`
  returns (the bundled `/ask` agent's choice, so its only tools are
  `task_context` and `finish`).  `""` keeps the daemon's usual choice.
  An unknown name fails the task when it starts.
- **`docker_image`** — the Docker image the run's shell and file
  tools (`Bash`, `run_commands_parallel`, `Read`, `Edit`, `Write`)
  execute in: an image name starts a fresh container that is removed
  when the task ends (the task's `work_dir` is bind-mounted at the
  same path and is the container's working directory; the container
  is created, then started, under a `kiss-<12 hex>` name chosen
  beforehand, so a Stop landing inside the create call leaves nothing
  unreachable: cleanup force-removes whatever was made by handle or by
  name, a stop that fails at `close()` falls back to the same force
  removal, and a removal that still fails keeps the name on the
  manager so a later `close()` retries by name instead of forgetting
  a running container and deleting the shared directory it mounts;
  that shared directory, a host temporary directory mounted at
  `/testbed`, is emptied from inside the container before the removal
  by a `find -delete` that spares every bind mount nested under it,
  `docker_manager._sweep_command`, so a work dir under `/testbed` is
  the caller's still (best effort: the sweep prints a line every 5 s
  while it gets somewhere and is waited for as long as its stream
  speaks, but given up after `_SWEEP_TIMEOUT_S`, 30 s, of silence, so
  a wedged daemon or a stuck `find` cannot hold `close()` for good;
  what it had not deleted stays root-owned on the host), and then
  deleted on the host, the `rmtree`
  retried for `_RMTREE_RETRY_S`, 2 s, since Docker Desktop on macOS
  releases the mount points of nested bind mounts a moment after the
  container's removal returns),
  `container:<name-or-id>` attaches to a container the caller already
  runs (commands run in its own working directory, nothing extra is
  mounted, it is left running afterwards; a timed-out command whose
  exec the daemon delayed is still killed when it eventually starts,
  since the reaper of each exec (`docker_manager._ExecRun.reap`)
  watches the exec's own container, which outlives the `close()` that
  drops the attached manager's handle; a kill sweep is an exec nobody
  attaches to, asked for its exit code until it has one,
  `DockerManager._kill_exec`, where one read to the end of its stream
  held the reaper for as long as the transport withheld that end, so
  an exec the daemon delayed past the sweep ran on; a sweep still
  running after `_KILL_SWEEP_S`, 10 s, is the one the reaper's next
  round waits for, no other being started beside it unless the exec
  was found started, or finished, since that sweep began),
  `exec:http://127.0.0.1:<port>`
  runs them on a remote environment that has no local container at
  all through a local HTTP exec bridge (`exec_bridge.ExecBridge`
  stands in for the Docker manager: `Bash` and
  `run_commands_parallel` POST `{command, timeout, token}` to
  `/exec` and get `{exit_code, output}` back, whole, not streamed; a
  Stop POSTs `/kill` for the token from a helper thread waited on
  for at most `docker_manager._KILL_WAIT_S` (2 s), also when it
  reaches the waiting thread
  as an injected `KeyboardInterrupt`, so the kill is on its way
  before the call returns (a bridge that stalls on it keeps the
  helper thread waiting, not the task; a `/kill` the bridge
  refuses is swallowed); the wait as a whole ends
  `exec_bridge._REPLY_MARGIN_S` (60 s) past the command's deadline —
  a bridge that has not delivered the reply by then, stalled or
  trickling a body that never completes, gets the same `/kill` and
  the command is reported as timed out (exit code `None`; the request
  itself ends at that deadline too, a timer shutting its socket down
  wherever the reply is, status line, headers or body, since the
  socket's idle timeout never fires on a peer that trickles a byte at
  a time, `exec_bridge._Expiry.shut_down`, which on Windows, where a
  shutdown fails every later read but leaves the one in progress
  waiting, for the bridge's next bytes or the socket's idle timeout,
  also cancels that read, the failure reading
  `the reply did not complete within the deadline`; a request that
  failed counts as that timeout when its own timer has fired
  (`_Expiry.expired`, asked since 12-15) or the waiting thread's
  clock is at the deadline: Windows ends a timed wait up to a clock
  tick early, so the timer can end the request before that clock
  reads the deadline, and the failure was raised as an error then; a
  wait given up before
  that deadline, by a Stop or by an error, ends the request the same
  way once the kill is posted; a request still waiting for its
  host's name or for its connect is ended first instead,
  `exec_bridge._Expiry.revoke`, so it is never sent and no `/kill`
  is posted for it), and a
  request that failed after the bridge may have started the command
  (the reply connection dropped; an HTTP status other than 200,
  reported as `Exec bridge <url> unreachable: HTTP status <code>`
  whatever its body holds; a reply that is no JSON object, reported
  as `Exec bridge <url> unreachable: returned an invalid reply of type
  <type>`, the reply's Python type name and never its text; an object
  whose `exit_code` is neither an integer nor `null`, a boolean
  included, or whose `output` is no string, reported as `Exec bridge
  <url> returned an invalid reply: <reply>`) posts the same
  kill before its error propagates; the run fails at its start when
  `/ping` does not answer; the file tools are the same `Bash`-backed
  `DockerTools` a container run uses), `""` runs the tools on the
  host.
  The output of a command run in a container (either form) is read
  frame by frame through the buffered reader of the exec's HTTP
  response (`docker_manager._exec_frames`), not from the raw socket
  underneath it as the Docker SDK's own stream reads it: output the
  daemon sent in the same read as the response header stays in that
  reader, and the SDK's stream ended without it, so a command that
  printed and exited at once came back empty with exit code 0 (8 to
  14 of 720 commands run on 24 threads).  The reader hands out what
  it holds before it reads the socket, whose timeout is lifted first
  (the SDK's reader waits for a silent command without one too), and
  a dropped connection ends the stream as it ends the SDK's; only a
  reader on a plain socket (a unix socket or TCP, where the loss was
  measured) is read this way, any other transport (a Windows named
  pipe, ssh) keeping the SDK's stream.
  `run_agent` / `run_parallel` sub-tasks share the task's container
  (`container:<id>`) or its bridge (`exec:<url>`), never the host;
  persistent memory is unavailable in a Docker or bridged run, while
  `bash_job` and `Bash(background=True)` work there through
  `container_jobs.ContainerJobs` (see "Background jobs" below).  The bundled `seas/coding/coding_sea.py`'s
  `ContainerHarness` is the reference user of both forms: its
  `settings()` returns `docker_image: "container:<id>"` for the trial
  container it is given, or the `exec:<url>` of the bridge a remote
  sandbox is served through, and the generated per-trial SEAs merge
  that dict into their own `settings()`.

### Call hooks (no `run()` parameter)

The class may also define three per-call hooks with no corresponding
`sorcar.run()` parameter or `settings()` key — a callable cannot be
JSON-serialized, so the hooks exist ONLY as SEA methods, called in
the daemon process (`sea_apply.apply_run` stages them on the command
fields below, together with `systemPromptHook` and `toolsHook`):

| Method                                 | Returns      | Staged command field |
|----------------------------------------|--------------|----------------------|
| `llm_call_hook(self, new_messages)`    | `list`       | `llmCallHook`        |
| `tool_call_hook(self, name, args)`     | `Verdict`    | `toolCallHook`       |
| `llm_response_hook(self, reply)`       | `Verdict`    | `llmResponseHook`    |

The hooks are passed to the underlying `KISSAgent.run()` of every
task-executor sub-session of the task's agent (internal helper
sessions, e.g. the tool-less summarizer that writes a failed
session's hand-off, are not hooked; a `run_agent` / `run_parallel` child gets the hooks of its own
layers — the `agent` the call names, or the hidden `sorcar` SEA when it
names none — not the parent's).
Per `KISSAgent.run()`'s contract:

- **`llm_call_hook(new_messages)`** — called before every LLM call
  with the list of new messages (those added to the conversation
  since the previous LLM call) about to be sent; its return value
  replaces those messages.  The `BaseSea` method returns them
  unchanged.
- **`tool_call_hook(name, args)`** — called before every tool call
  with the tool's name and arguments dict and returns a typed verdict
  (`kiss.core.tool_verdict.Verdict`, re-exported by `base_sea`):
  `ALLOW` lets the tool execute; `refuse(text)` suppresses the call
  and *text* is given to the model as the tool's result;
  `allow_with_note(text)` (also re-exported) lets the call run as
  asked and appends *text* to its result — for a rule the model
  should act on
  at its next step without losing this one (a blank *text* is a
  `ValueError`; `finish` carries no note).  The `BaseSea` method
  returns `ALLOW` for every call except, at every tenth step of a run
  that has the `summary` tool, a call other than `summary` or `finish`
  while the summary is owed, which gets
  `allow_with_note(SUMMARY_DUE_NOTE)` (see [Customizing every
  run](#customizing-every-run)).
  The model never reads a refusal bare: the executor hands it
  `kiss.core.tool_verdict.refusal_result(name, text)` — `REFUSED: the
  <name> call did NOT run and had no effect. <text>` — and the next
  allowed call of a *different* tool gets `REISSUE_REMINDER` appended
  to its result ("your earlier <name> call was REFUSED and never ran;
  re-issue it now if it is still needed"); a call of the refused tool
  itself settles the reminder silently and `finish` never carries
  one.  A literal `None`
  or string (the
  allow / refuse spellings of older hooks) is the `verdict` finding of
  `uv run sea lint`, and `--fix` rewrites it, unless the script binds
  `ALLOW` or `refuse` to something else where the hook reads the name
  (an assignment, a parameter, another import, a `global`, a star
  import after the `base_sea` one; `sea_lint._taken`): the finding then
  ends `the script binds '<name>' to something else: import it from
  kiss.agents.seas.base.base_sea under another name by hand`.
  `end_run(result, success=True)` is the third verdict: the call does
  not run, no later call of the same turn runs, and the run ends with
  *result* as its result (the `summary` of the `finish` YAML, with
  that `success`) — for a rule of the SEA's own that says the task is
  over (the report was accepted, the episode's turn budget is spent)
  instead of waiting for the model to call `finish`.  The implicit
  finish of a model that only talks probes the hook with
  `("finish", {})`, so an `end_run` there ends the run too.
- **`llm_response_hook(reply)`** — called after every model reply,
  before any tool call of the reply runs, with a
  `kiss.core.llm_reply.LLMReply` (re-exported by `base_sea`): the
  reply's `text`, its `tool_calls` (`{"name", "arguments"}` each),
  its `usage` (`input_tokens`, `output_tokens`, `cache_read`,
  `cache_write`, plus `cache_write_long` when above zero for
  long-lived cache writes — 1-hour on Claude and 12-hour on direct
  OpenAI GPT-5.6+, `cost`, `stop_reason`, and since 12-20 `provider`,
  the upstream provider OpenRouter served the call from, when the
  response names one), the `step`, the run's
  `budget_used` / `total_tokens_used` so far, and since 12-27 `model`,
  the name of the model that produced the reply (the agent's
  `model_name` at the call: the reply's tool calls are that model's,
  also when one of them is a `set_model`).  Returns `ALLOW` to act
  on the reply or `end_run(result)` to end the run (none of the
  reply's tool calls run); a `refuse(...)` here is a broken SEA.  The
  `BaseSea` method allows every reply and reads its `step` into
  `self.step` (the `Steps:` count of the tool-result footer), marking
  a summary due at every `SUMMARY_EVERY_STEPS`-th step of a run that
  has the `summary` tool; a step that does not grow is a continuation
  session restarting the count, and the previous session's debt is
  dropped with it.
  With `llm_call_hook` (rewrite the next request) this is every
  exchange with the model — what used to need a proxy between the
  agent and the model to count an episode's tokens or end it.  A tool
  Codex ran natively during the turn has run already, and an `end_run`
  the `tool_call_hook` gave on one of those calls is the run's result
  even if the hook here says `ALLOW` (the hook still sees the reply)
  and even if the turn fails after it.

A hook that returns the wrong type (a non-list, a non-`Verdict`)
gets a diagnostic error, like every wrong-typed value: it fails the
step, and the task at the third failed step in a row
([Error handling](#error-handling)), unless the hook is optional
under the rule of the next paragraph (`optional_hooks`).
In an inheritance chain the `llm_call_hook` results are threaded base
first, the first `tool_call_hook` refusal wins (an allowance carries
the notes of the allowing verdicts joined in chain order, and is
`ALLOW` itself when none has one; `sea_commands._first_refusal`), and
the first `llm_response_hook` `end_run` wins.

Since 12-20 a class can name the call hooks it defines that its run
can do without in `optional_hooks`, a tuple of hook names (empty in
`BaseSea`).  A hook named there only adds to the run (context for the
prompt, a correction of the answer) and guards nothing.  When it
raises or returns the wrong type, the failure is logged once with its
traceback (`<the SeaError message>: an optional hook, disabled for
the rest of the run`), the hook is not called again in that run, and
the run goes on without the hook's result (`sea_commands._hook`): the
hooks after it and the model get the messages from the hooks before
it, and the hook has no say in the verdict on a tool call or a reply.
What the hook changed in place before it failed is not undone: a
message it added to the list it was given, or rewrote there, and an
argument it rewrote stay visible to the hooks after it and can reach
the model or the tool.  A Stop
that lands in the hook is not such a failure: it is re-raised
unchanged (`sea_settings.is_stop`).  The next run asks the hook again
(`sea_commands._run_tools` drops the set of disabled hooks when a run
builds its toolset).  Every other hook is taken for a guard, which is
not passed over when it cannot answer: its failure is the step error
described under [Error handling](#error-handling), so a class does
not name a hook that refuses or rewrites what must not get through.
The tuple is read from the class that defines the hook
(`sea_commands._optional`), so a subclass that overrides a named hook
names its override itself or the override is a guard; a function that
several classes of the chain bind as the same hook is optional only
when each of them names the hook in its own `optional_hooks`.  A
`refuse(...)` from an `llm_response_hook` is a broken SEA whether the
hook is named or not.  `/eta` names its `llm_call_hook` and
`tool_call_hook`: without the first the agent calls `task_context`
itself, without the second its estimate stands uncorrected.

```python
# guarded_agent.py
from typing import Any

from kiss.agents.seas.base.base_sea import ALLOW, BaseSea, Verdict, refuse


class GuardedSea(BaseSea):
    def tool_call_hook(self, name: str, args: dict[str, Any]) -> Verdict:
        if name == "Bash" and "rm -rf" in str(args.get("command", "")):
            return refuse("Blocked: destructive command")
        return ALLOW
```

### Only `settings()` configures a run

The dispatcher and the task runner evaluate `settings()` alone when
they need a script's timeout, model or work directory before
the run exists (`sea_commands.base_settings` over the loaded script,
in `agent_dispatch.plan_run_agent` and `task_runner._picker_model`;
`sea_commands.sea_settings(path)` is the same for a caller that holds
only a path), so `settings()` must be
cheap and side-effect-free there.  `prompt(task)` runs inside
`apply_sea`, once per run; a bare `/xxx` runs it once before that, on
the empty task, to tell whether the SEA has a default task
(`task_runner._apply_sea`); `system_prompt()` and `tools()`
run once when the agent starts, the three call hooks on every LLM
call, reply and tool call.  A method named differently from the contract
(`def model(self)`, `def add_to_tools(self)`, ...) is an
ordinary method the daemon never calls; `uv run sea lint` does not
flag such a definition, only a docstring that still describes the
earlier contract's getters (`stale-docstring`), so check the method
names yourself.  A `settings()` that reads a key its bases lay
(`not settings["use_web_tools"]`) is fine in a run, where the bases
are folded first; `sea lint`, which also runs the script's own
`settings()` over `{}` for its `redundant-key` comparison
(`sea_commands.own_settings`), takes the failure there as "no own
dict to compare", not as a `broken` finding, and logs nothing for it;
for a compiled SEA (`.pyc` or native extension), `sea_lint.lint_sea`
skips source-only AST checks and runs runtime checks only, and
`sea_lint.fix_sea` returns `[]`.
`sea lint --fix` rewrites the fixable findings first
(`sea_lint.fix_sea`, each rewrite printed as `fixed <path>:<line>:
<note>`), replacing the file atomically (`sea_docs.publish_rewrite`,
which `sea docs` publishes a page through too, over
`utils.atomic_write_bytes`, so a
daemon loading the script meanwhile reads the old or the new text,
never a truncated one: the text is staged in a sibling file,
`.<name>-<32 hex digits>`, and moved over the script with
`os.replace`; the name part is cut so that the staging name fits the
255 bytes a file name may have and, on Windows, the 259 UTF-16 units
a path may have where long paths are not enabled, a folder too deep
for even the shortest staging name (35 units with its separator, so
one deeper than 224) getting the staging
path spelled in the extended-length form, `\\?\C:\...` or
`\\?\UNC\server\share\...`, where every write into it used to answer
`FileNotFoundError` (`utils._staging_prefix`, `_staging_path`,
`_past_max_path`); and the staging file's removal after a failed or
stopped write is the cleanup's first call, an `os.unlink` of a `str`,
since a Stop is raised only at a check point of the bytecode and
there is none between the start of an `except` or `finally` block
and its first call into C, where a cleanup that began with a
Python-level call (`Path.unlink`) let a Stop landing there skip the
removal and leave the staging file behind; in a process with a Python
audit hook (`sys.addaudithook`, which `filelock` registers when its first lock is created)
the `os.unlink` itself enters the hook before it removes anything and
a pending Stop is raised there, so an exception that comes out of the
removal is followed by a second removal before it goes on) and never saving a rewrite that no longer
parses: that is the codemod's own failure, printed as `not fixed
<path>: the rewrite no longer parses and was not saved: …`, and the
script is left as it was.  Nor is a script written over that was
saved, removed or replaced, or whose mode changed, since `--fix` read
it: the file is read again before the rewrite is staged and right
before the swap, under the lock every `sea` command that publishes a
rewrite takes (`$KISS_HOME/sea-publish.lock`, waited for 30 s,
`sea_docs.PUBLISH_LOCK_SECONDS`), and the fix ends with `not fixed
<path>: saved or removed while it was rewritten; run the fix again`
(`locked by another sea command` in place of `saved or removed` when
the lock was not had).  A script that already holds the rewrite is
left as it is, a link to the script is followed once, when it is
read, and an editor, which takes no such lock, can still save between
the last read and the swap and is replaced.  Two findings `--fix`
leaves to the author say so: a `renamed-key` whose dict sets the
current name too (`..., which the same dict sets too: keep one`;
Python would keep the later of the two values) and the `verdict` of a
script that binds `ALLOW` or `refuse` to something else (see [Call
hooks](#call-hooks-no-run-parameter)).


## Tools: `tools(tools)`

An SEA supplies tools to the LLM agent through one method,
`tools(self, tools)`, which receives the run's toolset so far (a copy
of the built-in toolset of the run's tool profile plus the tools
inherited from the calling task) and returns the **list of callables**
the run gets (a file path is not accepted).  There is no other way to
give the agent extra tools: `sorcar.run()` has no tools parameter,
because a callable cannot travel the wire.

- `return tools + [mine]` **adds** to the built-in toolset (`Bash`,
  `Read`, `Edit`, `Write`, browser tools, ...), or to the tool profile
  the SEA's `tool_profile` setting selects; the method may also drop
  or replace entries.
- With `"tool_profile": "none"` the method receives `[]` and what it
  returns plus `finish` is the agent's **entire** tool set; the
  built-in toolset is not built.  Pair it with a `system_prompt()`
  written for those tools.

The daemon calls `tools()` once, when the agent starts, and hands the
returned callables to the agent; whatever the list holds beyond the
built-ins is the run's extra toolset, which its own `run_agent`
sub-tasks inherit.  A single file provides both settings and tools.
An editable `.py` source file is re-executed from source on every run
(no `__pycache__`), so keep module-level side effects cheap or
idempotent; for compiled SEAs, `.pyc` bytecode is reloaded from a
validated snapshot via `_BytecodeLoader(SourcelessFileLoader)` on every
run, while a native extension (`.so`/`.pyd`) is loaded once per path
via `_load_extension` (requiring a daemon restart to pick up changes to
the library or to any of its imported bases) and C-level / Cython
methods are bound as instance methods so hooks work.  Executions of
one file are serialized per file, not globally (`sea_settings._executing`):
a thread that finds the file executing on another thread waits for it,
while a slow import of some other SEA stalls nobody; the wait is
re-entrant for a file that loads itself at import time, two files that
load each other at import time on two threads raise `SeaError` in the
thread that closes the cycle, and a claim left behind by a thread the
task's Stop or a per-tool Stop interrupted mid-execution (the thread
may be alive and carrying on with its task after a per-tool Stop) is
dropped by the next waiter, which re-checks once a second
(`_EXECUTING_RECHECK_SECONDS`) whether the owner's stack still holds
an `execute_python_file` call of that file (`_in_execution`).  At the
same re-check the waiter reads the file again: once the script is
edited it runs the new text instead of waiting for the import of the
old one, which may never end.

```python
# self_contained_agent.py
from typing import Any

from kiss.agents.seas.base.base_sea import BaseSea


def double(n: int) -> int:
    """Double a number.

    Args:
        n: The number to double.
    """
    return n * 2


class DoubleSea(BaseSea):
    def prompt(self, task: str) -> str:
        return "Double the number 21."

    def tools(self, tools: list[Any]) -> list[Any]:
        return tools + [double]  # built-in toolset + double
```

### Tool function requirements

Each tool function must:

1. Have a **name** — the function name becomes the tool name the LLM
   sees.  The run keeps one tool per name, the later entry of the list
   `tools()` returns winning, so a tool named like a built-in (`Bash`,
   `Read`) silently replaces it and two of your own with one name
   leave only the second; `finish` is added by the run itself, and a
   tool of yours named `finish` takes its place (the hidden `coding`
   SEA's adds an `evidence` argument).  Use distinct names unless
   replacing a built-in is the intent.
2. Have a **docstring** with a Google-style `Args:` section describing
   each parameter.
3. Use **type-annotated, keyword-bindable parameters** — the daemon
   builds the tool schema from the annotations.
4. Be **callable** — the daemon calls `callable(tool)` on each entry.

```python
def search_database(query: str, max_results: int = 10) -> str:
    """Search the internal database.

    Args:
        query: The search query string.
        max_results: Maximum number of results to return.
    """
    # implementation
    return results
```

The derived schema maps Python types to JSON-schema types and loses
what a schema can state beyond that — an enumeration of allowed
values, an array of objects with required fields.  A tool whose
arguments are constrained declares its own schema with
`@tool_schema` (re-exported by `base_sea`); the model then sees that
schema verbatim, whether the provider takes native tool definitions
or reads the text catalog of tools, and the function keeps its name,
signature and behaviour:

```python
from kiss.agents.seas.base.base_sea import tool_schema

@tool_schema(
    parameters={
        "type": "object",
        "properties": {
            "severity": {"type": "string", "enum": ["low", "high"]},
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"file": {"type": "string"}, "line": {"type": "integer"}},
                    "required": ["file", "line"],
                },
            },
        },
        "required": ["severity", "findings"],
    },
)
def report(severity: str, findings: list[dict[str, Any]]) -> str:
    """File the findings of the review."""
    ...
```


## The built-in toolset

By default — no `tool_profile` setting, with or without a `tools()`
method — the agent gets `finish` (always present) and the
built-in KISS Sorcar toolset — `Bash` (with
`background=True` for detached jobs), `bash_job` (wait for / tail /
kill a background job), `run_commands_parallel` (several shell
commands at once, no LLM sub-agents), `Read`, `Edit`, `Write`,
`create_worktree` and `commit_and_merge` (the last two not in a
Docker run, whose file tools work inside the container),
`checkpoint` and `rollback` (named snapshots of the git working tree,
see below; a top-level host run only — a sub-agent edits its caller's
tree in place, so a rollback of its own would undo the caller's and
its siblings' work, and a Docker run's file tools are
container-backed, so the pair is not registered there),
`ask_user_question` (each ask is broadcast as an `askUser` with a
fresh `questionId`, `task_runner._publish_ask`, and a `userAnswer`
naming that id is delivered only while that ask is the pending one,
`commands._cmd_user_answer`: every surface shows the same question, so
one surface's answer arriving after another's was taken, when the agent
may already be asking again, is dropped instead of answering the next
question; an answer naming only the `question` text is held to the
text, one naming neither, an older client, is delivered as before, and
a replay of a tab with a pending ask carries the id), `talk`,
`set_model`, `summary`, `run_agent`,
`agent_job`, `run_parallel` and `number_of_cores` (the last two only
when the run's `is_parallel` is on, the user's parallel-mode toggle),
the sixteen browser tools (when `use_web_tools`; listed under that
setting), `decide` (when
`OPENROUTER_API_KEY` is configured, the `classify_with_decisions`
key in `$KISS_HOME/config.json` is on (the default; it has no settings-panel toggle)
and the decisions model is in the catalog,
`decide_tool.decisions_tool_available`; `decide(state, questions)`
takes `questions` as a JSON string, a non-empty object `{name:
question}` where a question holds only `type` (`noul`, `choice` or
`score`), a non-blank `instructions` and `criteria` — a non-empty
`{option_id: description}` map or list of non-blank strings for
`choice`, at least two ordered non-blank rubric levels for `score` —
and is refused as `Error: ...` otherwise (`parse_questions`): the
error of JSON that does not decode says where decoding stopped and,
when the text ends before its JSON does, that a closing brace is
probably missing, and a field a question does not take is refused as
another question probably nested in it), the `memory_*` tools (when
memory is enabled), the deferred app tools `app_tool_search` and
`app_tool_call` (the `apps` tool group, from
`kiss.agents.third_party_agents.app_tools`, wired by the daemon's task
runner and dropped by `WorkerSea`), and any configured skill and
MCP-server tools — **plus** your extension tools.  A restricted tool profile (a reviewer
sub-agent dispatched with `run_parallel(..., tool_profile="review")`)
filters that built-in set, including the memory tools; extension tools
are still appended.  An MCP server's tools are named
`<server>_<tool>` and built last, after the profile filter: a
synthesized name that collides with a tool the run already has (the
built-ins actually built, the static built-in list
`mcp_servers._RESERVED_TOOL_NAMES` — every name above including
`checkpoint`/`rollback`, fifteen of the sixteen browser tools
(`open_in_user_browser`, added 12-15, is not on the list: it is
reserved only in a run that has it), the `memory_*`
tools, the MCP sign-in pair, `app_tool_search`, `app_tool_call`, and
`cron_job`, whether or not the run actually has them, so a profile change never un-reserves a name — the
tools passed to `run(tools=)`,
the tools inherited from the calling task and the MCP wrappers built
before it, passed as `make_mcp_tools(work_dir, taken_names)`) gets a
numeric suffix (`run_parallel_2`) instead of aborting the tool
registration; a name longer than the 64 characters the providers'
tool grammars accept (`mcp_servers._MAX_TOOL_NAME`) is cut and ends
in eight hex digits of the whole name's SHA-1, the collision suffix
kept within the bound (`_bounded_tool_name`), so two long names
sharing a prefix still differ; the `mcp_permissions` deny rules are judged on the
un-suffixed `<server>_<tool>` name, before the suffix is chosen, so a
denied tool never reserves a suffix.  A SEA's `tools()` hook runs after the MCP wrappers are
built and is not in that set: a tool it adds under an MCP wrapper's
name replaces the wrapper in the final name-keyed toolset.  A stdio
server configured in a project file (`<work_dir>/.mcp.json`,
`<work_dir>/.kiss/mcp.json`) is started with the run's absolute work dir as its working
directory (`load_mcp_servers`, `MCPServerConfig.cwd`); one from the
user's `$KISS_HOME/mcp.json` keeps its own.  An entry's `includeTools`
and `excludeTools` (lists of the server's tool names, Gemini CLI's
keys) say which of its tools the agent gets (`mcp_servers._offers`: an
excluded tool never, and with a non-empty `includeTools` only the
listed ones, each by its name or as `name(...)`; an absent or empty
one restricts nothing), before the `mcp_permissions` rules are
asked.  An extension or a
plugin the user installed (a Gemini CLI extension in
`$KISS_HOME/extensions/<name>/`, a Claude Code plugin in
`$KISS_HOME/plugins/<name>/`, both added from the Extensions and
Plugins apps after a security check;
`kiss.agents.sorcar.packages`) gives the run both kinds of tool: its
skills, commands and sub-agents are entries of the `skill` tool
named `<package>:<part>`, and an extension's context files (its
`contextFileName`, else `GEMINI.md`; a plugin has none) are the one
entry `<package>` (`package_skills`; a user or project skill of the
same name wins), and its MCP servers are loaded
under those of the three files, which win on a name clash
(`package_servers`).  A package's stdio server runs in the work dir
unless its definition names a `cwd`, and without the daemon's
environment, which holds the user's API keys: it gets the MCP SDK's
default variables (`HOME`, `PATH` and the like) and its own `env`
(`MCPServerConfig.inherit_env`).  A wrapper's parameter
schema is reduced from the tool's `inputSchema`
(`mcp_servers._declared_schema`): a node is read through itself, its
local `$ref` target and its `allOf` members, the first part to carry
a keyword giving it while `properties` and `required` are joined;
`type`, `description`, string `enum`, `items`, `anyOf`/`oneOf`
members are kept and every validation-only keyword (`title`,
`default`, `format`, `additionalProperties`, bounds) dropped; a
reference already on its own path (a cycle), or any reference once
the declaration has grown to `_MAX_DECLARED_NODES` (5,000), gives its
target's type only, and a node left without a type (a remote or
dangling reference) declares an object when it has properties, an
array when it has items, a string otherwise.  A call's result is the
text of its text blocks and embedded text resources joined by
newlines (`_result_text`); an image, audio, binary-resource or
resource-link block becomes `[<type> content omitted: <URI>]` (no
URI: `[<type> content omitted]`), `structuredContent` is rendered as
JSON only when the result has no content block at all, an empty
result reads `(empty result)`, and `isError` prefixes `Error: `.

Every MCP tool built this way is defined in every model request.  A
user can have servers deferred instead (`"alwaysLoad": false` in a
server's `mcp.json` entry, or an `mcp_upfront_tool_chars` budget in
`$KISS_HOME/config.json`; neither is set by default).  The split is made after the permission
rules dropped the denied tools (`mcp_tool_search.split_by_budget`):
a server whose entry says `"alwaysLoad": false` is deferred and one
whose entry says `true` loads upfront whatever the budget; the
unmarked servers all load upfront without a budget
(`upfront_tool_chars` reads the key as a non-negative integer and
ignores any other value), and with one they load from the smallest
up while their definitions together (characters of each tool's
name, description and JSON argument schema, `definition_chars`) fit
it, so the deferred servers are the largest and `0` defers every
unmarked one.  `make_mcp_tools` then leaves the deferred
servers' wrappers out and appends `mcp_tool_search` and
`mcp_tool_call` (`mcp_tool_search.make_deferred_tools`; numbered like
any synthesized name on a clash): the first lists the deferred tools'
names by server in its description and returns the definitions a
`query` asks for (exact names, any number of them split on spaces
and commas, in full; otherwise the tools sharing a stemmed word with
the query, scored per word by where it occurs — 3 in the name, 2 in
the description, 1 in an argument's name or description — times the
word's rarity among the deferred tools, the best `limit` (5) of them
with a `Showing N of M matches` line when more matched), the second
runs a deferred tool whose definition the calling
agent's model received in an earlier response (`arguments` a JSON
object or its text; a name that is no deferred tool is answered
with an `Error:` line naming up to the three closest, when any share a
stemmed word with it).  `KISSAgent._execute_tool`
stamps each call's `ToolCallToken.response` with the agent's id and
the step of the response the call came in, which is how
`DeferredTools` tells a definition returned by the same response (the
call was written without it and is not run) and one given to an
earlier session of the task (a new agent with a new conversation,
which gets the definition again) from one the model has read; a
definition returned by a search the tool panel's Stop was forced on
(`ToolCallToken.injected`) counts as not given either, since the
interruption replaced that call's result (`DeferredTools._given_to`).  A
model that runs its tools inside its own turn (Codex) has no step, so
there only the agent is checked.  It also appends one tool per
deferred tool under that tool's own name, declaring that tool's
schema and marked `unlisted` (`kiss.core.tool_schema`): no model
request and no text catalog of tools carries a definition of an
unlisted tool, and the agent still runs it when it is called, so a
model that calls a deferred tool by the name it read in the list is
answered as `mcp_tool_call` would answer (the declared schema types
the arguments of a call a CLI model wrote as text).  Codex answers a
native call to a name it was given no definition of by itself, so
there a deferred tool is reached through the two listed tools only.
The run's toolset is the same in every request, which keeps the
providers' prompt caches valid.  A search that matches nothing and a
call that names a tool which is not deferred (the agent's own
`finish`, say) are answered with a note that such a tool needs no
lookup and is called directly, under its own name: a small model was
seen looking up `finish` among the deferred tools and, told only to
try other keywords, calling server tools nobody had asked for.
Deferral costs accuracy on some models and did not improve reasoning
in the evaluation made for it; `reports/mcp-tool-deferral.html` has
the measurements.

### What the shell and file tools enforce

The host tools (`kiss.agents.sorcar.useful_tools.UsefulTools`, with
the guards of `shell_guards.py` and `edit_guards.py`) carry rules a
SEA's own `tool_call_hook` need not restate:

- **Secrets.**  A value of the key store (`$KISS_HOME/api_keys.env.kpq`,
  plus any plain lines in `$KISS_HOME/api_keys.env`)
  of at least 8 characters, whatever its variable is called, is
  shown as its variable's name in tool output before the output is
  stored or sent.  Two things are left alone: a shorter value, which
  ordinary output would hold by chance, and the region (`AWS_REGION`),
  because `us-east-1` is a public word of source files and an edit
  made from the replaced text would fail or write the name into the
  file.  The replacement happens in three places:
  `KISSAgent._execute_tool` replaces it in every tool result, a
  refusal of the tool-call hook included, before the `tool_result`
  event is printed and the result joins the conversation
  (`secret_redaction.redact_secrets`); the output shown while a
  command runs passes a `StreamRedactor`, which holds back an end
  that may open a secret of the run's own user until the next piece
  settles it (one per stream in a container, where stdout and stderr
  interleave; a secret of somebody else is replaced wherever it stands
  whole in one piece, without holding the end back); and a
  `Bash` result is redacted before it is cut to its budget, so a cut
  inside a key leaves no part of it.  Every call reads the store's
  files and works the secrets out again when one holds other bytes
  than before (`key_store.state`, which opens nothing sealed; the
  time, size and inode of a file would miss two saves of values as
  long as each other), so a key saved mid-run is covered from the next
  output on, and a value once read stays covered while the daemon
  runs: a key rotated or removed mid-run, or a store that goes
  missing or unreadable, does not uncover what a running command still
  prints.  A sealed file that does not open on this machine keeps
  back its own keys only: the plain lines beside it are learnt all
  the same (`key_store.readable`) and the next call tries again.
  The API keys of the Projects page are covered the same way, under
  the same two exceptions: they are stored in `history.db` (table
  `projects`), which a task can query, and are in the environment
  of the commands of a project's tasks, so every `SorcarAgent` run
  registers the keys of every stored project when it starts
  (`projects.register_secrets`, each project's keys as its creator's
  own, `secret_redaction.add_secrets(..., own=...)`) and `saveProject`
  registers a project's keys as the saver's own before it writes the
  row, which covers a task that is already running; a registered value
  stays covered while the process lives.
  Not covered: the spill files and job logs on disk
  (read back through a tool, they are redacted), a transformed copy
  of a value (base64, URL-encoding) and a value the model itself
  types into a tool call.
- **Output budgets.**  A `Bash` result keeps `max_output_chars`
  characters, head and tail around a marker; the default is the
  daemon's `tool_output_default_chars` (8,000, `KISS_TOOL_OUTPUT_DEFAULT_CHARS`)
  and a request is capped at `tool_output_max_chars` (50,000,
  `KISS_TOOL_OUTPUT_MAX_CHARS`).  Output over the budget is written in
  full to `<scratch dir>/tool-out/<tag>-<n>-bash.txt` (`<kiss-tmp>/tool-out/…`
  with no scratch dir, `useful_tools._tools_dir`) and
  the marker names the file (`UsefulTools._new_spill` names it and
  `_Capture` writes the output to it as it arrives, keeping only the
  first and last million characters in memory; the tag is per
  tools instance, so two tool instances never overwrite each
  other's spills; the path is shown in POSIX form on every OS,
  `useful_tools.SPILL_DIR`, since the model pastes it into `Bash`,
  which is bash on Windows too, and the file holds the output
  verbatim, written with `newline=""`; a sub-agent's spills — and
  its `run_commands_parallel` and `run_parallel` reports below — go
  to `tool-out/` of its private `kiss-sub-…` folder, so nothing of
  any spill is left in the work tree).  Only the output is cut to the budget: the
  `Error (exit code N):` line of a host result, the `[exit code: N]`
  line of a container or bridged one and the `Job <id>: <status>` line
  of a `bash_job` report stand whole whatever the budget
  (`useful_tools._format_bash_result`, `_format_job_report`), since
  cut with the output a small budget dropped the status and a failed
  command read as one that passed.  A host `run_commands_parallel`
  report longer than the ceiling (`tool_output_max_chars`) is written
  whole to `<scratch dir>/tool-out/<tag>-parallel.txt` (`useful_tools.spill_report`,
  the tag six random hex digits) and the result is its digest
  (`digest_parallel_report`): the tally line, one `[i/N] exit 0 in
  1.2s: <command>` line per command (the command cut to 160
  characters), then for each command that did not succeed the last
  `DIGEST_TAIL_CHARS` (1,200) characters of its output under a `###
  [i/N] ...` header naming the section of the file that has all of it;
  the container and bridged `run_commands_parallel` pass no `spill`
  and return the whole report.  A host `run_parallel` result over the same
  ceiling goes to `<scratch dir>/tool-out/<tag>-agents.txt` in the caller's
  scratch dir the same way (a caller whose tools run in a container or
  behind an exec bridge gets the whole result;
  `agent_dispatch.digest_agent_results`: `N sub-tasks; the whole
  result is in <path>, this is its digest:` and one `[i/N] ok|FAILED:
  <first 200 characters of the summary as text>` line per child, or
  `[i/N] running (job <id>)` for one still running and `[i/N] FAILED:
  <the error>` for one whose dispatch could not run).
  `memory_list(max_output_chars=...)` has the same
  default and ceiling, and a `Read` with no range keeps the default
  budget too, ending in a note that names the `start_line` to
  continue from.  A host `Bash` result of a command that only read
  (`grep`, `cat`, `ls`, `sed -n`, `head`, `tail`, `git log`/`status`/
  `diff`/`show`, `find` without an action, `wc`, no output
  redirection; `useful_tools._is_read_only`), took under 2 s and
  returned under 2,000 characters ends with the one-line
  `[hint: this turn made one short read-only call; ...]`
  (`BATCHING_HINT`), at most once per `BATCHING_HINT_EVERY` (20) `Bash`
  calls of the tools instance (`UsefulTools.batching_hint`).
- **`Read` windows.**  A `Read` of a file longer than
  `read_outline_lines` (2,000) with no range returns an outline of
  the file instead of its text when at least five definitions or
  headings are recognised in it (otherwise the first budgeted window,
  as above); a window whose text the model has already been
  shown — keyed by a hash of the window's lines, so the same text
  under another range or another path counts too — returns the
  one-line `Unchanged since your earlier Read at step N (lines a-b of
  <path>): the content is already in your context above. Pass
  force=True to re-read it.` unless `force=True` (`N` is the step
  count the model sees in its footers, `SorcarAgent._executor_step`,
  the `Read`'s ordinal without an agent; the container and bridged
  `Read`, `DockerTools.Read` (`_dedupe`), returns the bare `Unchanged since
  your earlier Read at step N (lines a-b of <path>)` without that
  suffix; the executor clears that
  bookkeeping, `UsefulTools.forget_reads` and the container tools'
  `DockerTools.reset_reads`, the run's `context_reset_hook`, when a
  compaction or a new session drops the earlier copy); `start_line`
  past EOF is an explicit error, not empty content, and does not count
  as a read of the file (it shows nothing of it).  A text `Read`
  covers the bytes the file held when it was opened and no more
  (`useful_tools._Start`): a log its job appends to faster than the
  lines are counted was otherwise read for as long as the job wrote,
  and no Stop reached the call, held back for the length of the read;
  a file the kernel generates (`/proc`: size 0 on a filesystem with no
  data blocks) is read to its end.  A `\r\n` is shown
  as `\n` and a lone `\r` stays in its line, which ends where `grep`
  and `sed` end it; the numbered regions an `Edit` result or refusal
  shows are cut the same way (`edit_guards.numbered_region`), so a
  line number is the same in all of them.  A `Read` of an image, PDF, audio or video file (a
  MIME type in `model.READ_TOOL_BINARY_MIME_TYPES`) of at most 20 MiB
  (`useful_tools._MAX_BINARY_READ_BYTES`) returns `Read binary file
  <path> as <mime> (<n> bytes); content attached below.` with the
  bytes attached, which a vision model sees as the file (one of those
  types over the limit is refused by its size, `Error: Binary file
  <path> is too large to embed inline …`, before the text attempt
  would read it whole); the
  container and bridged `Read` do the same, fetching the bytes with
  one exec that prints the file's size and its base64
  (`DockerManager.read_bytes`, `ExecBridge.read_bytes`,
  `docker_manager._FETCH_SCRIPT`: `head -c "$((size + 1))" < path |
  base64 | tr -d '\n'`, the line wrapping taken out with `tr`, so a
  BSD `base64` without GNU's `-w0` works too; the
  file is opened a second time for the payload and may be longer by
  then, a log that grows, so one byte more than the size printed is
  the most that is encoded; a
  fetch whose base64 does not decode to the announced size is an
  `OSError`, `cannot read <path>: fetched N of its M bytes`, since the
  pipeline's exit code is `tr`'s and would hide an encoder that died
  mid-file), so neither the text decoding nor
  the output cap of the container `Bash` touches them.
- **Read before modify.**  `Edit` and `Write` of an existing file the
  model has not been shown in this session are refused — except of a
  scratch file (`useful_tools._is_scratch_path`: in the agents' temp
  directory `<OS temp dir>/kiss-tmp/` when the work dir does not itself
  lie there, sub-agents' private `kiss-sub-…` folders included, or under
  `$KISS_HOME/cron/work`; a `tmp/` folder of the work dir is an ordinary
  folder),
  which `Write` overwrites and `Edit` edits unread, a note of an
  earlier session say, the `Edit` result showing the region changed —
  and a refused `Edit` returns the numbered
  region around `old_string`, after which the file counts as read, so
  the next `Edit` goes through without a separate `Read`.  A refused
  `Write` reads `Error: <path> has not been read in this session.
  Call Read on it before overwriting it.`, and a `Write` of an unread
  path that held no file when it was checked only creates one: the text
  gets its name with `os.link`, which replaces nothing (`os.O_EXCL`
  for a write in place), so a file another tool or another program
  made in between is left as it is and the call is refused in those
  words (`useful_tools._write_file(create=True)`).  A `Bash`
  (or `run_commands_parallel`) command whose last `cat`, `sed -n`,
  `grep -n`, `nl`, `head` or `tail` command names exactly one existing
  file by a literal operand (the command is read as bash reads it,
  `shell_scan.simple_commands`: quotes, comments, subshells and `cd`s
  are followed, and an operand holding an expansion or a glob does
  not count), exited 0 and printed a line of it counts as a read of
  that file (`edit_guards.shell_view_target`, `output_shows_file`,
  which reads only the first and last 4,000,000 bytes of a longer
  file, where a `head` or `tail` of it shows).  The
  bookkeeping is keyed by repository-relative path
  (`edit_guards.repo_read_key`), so a file read at the main checkout
  stays read at its `.kiss-worktrees/` path and vice versa.
- **`Edit`.**  `Edit(file_path, edits='[{"old_string": ..., "new_string": ...,
  "replace_all": false}, ...]')` applies several replacements in one
  call, in order and all or none (`old_string` / `new_string` are then
  ignored; a `replace_all` that is not a JSON boolean is refused,
  `Error: edit N: replace_all must be true or false`, since read by
  its truth the string `"false"` replaced every occurrence); every
  `Edit` result shows the numbered lines each replacement changed, with
  two lines of context, in the file as it is after the whole batch (of a
  `replace_all`, the first 20 occurrences, the rest counted in a line
  `... and N more occurrence(s), not shown`; an earlier
  edit's region is reported where a later edit moved it; the region
  stops at the file's last line, and a file the edit emptied says `The
  file is empty after the edit.`), so no
  verifying `Read` follows.  An `old_string` that is not in the file
  verbatim is matched ignoring whitespace (`edit_matching.tolerant_matches`:
  whole lines compared with every run of blanks collapsed to one and
  trailing whitespace dropped, so a copy whose spacing the model
  normalised, or indented by a different depth, still lands — an
  unindented copy of an indented line does not, its leading blank
  being part of the line): one such match is replaced in place, the
  replacement re-indented by the extra indentation the file's lines
  share (`reindent`); several are refused with
  `Error: String not found verbatim; ignoring whitespace it matches N
  places (not unique). Include more surrounding lines in old_string.`;
  none with `Error: String not found in file.` followed by the
  numbered lines of the closest region (`edit_matching.nearest_region`;
  in a long file only the windows sharing words with `old_string` are
  compared, within a budget of 200,000 characters,
  `edit_matching._BUDGET`, where comparing every window took minutes)
  and `Re-issue the Edit with the exact text of those lines as
  old_string.`  `replace_all` replaces the exact text only, and
  `Edit(..., exact=True)` matches every `old_string` verbatim, with
  neither the whitespace-tolerant retry nor the CRLF one (an LF
  `old_string` missing from a CRLF file is retried as CRLF, and the
  `new_string` of a one-line `old_string` found as it is takes the
  file's CRLF too)
  (`useful_tools._edit_locked`): the `Edit` a shell rewrite is applied
  as carries the flag (`useful_tools.edit_args`), so a `sed -i` or a
  python `.replace` that would have matched nothing in the file's text
  changes nothing when the call is made, and is remembered with its
  pairs until that `Edit` lands (`UsefulTools._pending_edit`; for the
  container and the bridge on the manager,
  `docker_manager.PendingEdit`, taken by `DockerTools._edit_as_rewrite`):
  the pairs are written only while they are still the ones the
  command stands for against the text the file holds then
  (`MechanicalEdit.edits_for`; the agent's hook runs in between, and
  a writer meanwhile may leave a line holding a `sed` pattern twice),
  else `Error: <file> changed since the <python heredoc | \`sed -i\`
  call> was read as this Edit, which the command no longer stands
  for: nothing was written. Re-issue the command.`; any other call
  forgets it.  The host
  `Write` replaces the file atomically (a sibling temporary file,
  `.<hex>.tmp` — a name that does not carry the file's, which near the
  file system's limit leaves no room for a longer sibling — moved
  over it with `os.replace`, its mode, owner, group, `user.*` extended
  attributes and POSIX ACL kept, `useful_tools._write_file` /
  `_copy_xattrs`; the temporary file of an existing file is created
  with mode `0600` until it has them),
  so a reader sees the old text or the new, never a half-written file;
  a file with other hard links, or one whose directory refuses the
  temporary file, is written in place instead (the rename would cut the
  file from its other names), without that guarantee; so is a file the
  user may not write (a read-only file is refused, as the shell's `>`
  refuses it), one the rename over is refused as busy (a mount point: a
  single file bound into a sandbox or a container) or whose owner,
  group or extended attributes the temporary file cannot be given (such
  as a differing `security.*` or `trusted.*` attribute, or a directory
  that takes none); any other
  failure (a full disk) leaves the old text.  `Write`
  refuses a path that exists and is not a regular file (`Error:
  <path> exists and is not a regular file (directory/FIFO/device/socket);
  refusing to write to it.`; `Edit` reports one as `Error: File not
  found: <path>`, and a `Read` of one returns `Error: <path> is
  not a regular file (FIFO/device/socket); reading it could block
  forever. Use Bash (which has a timeout) if you really need its
  contents.`), and every read, append and in-place write the host
  tools make checks the type again on the descriptor it opens,
  non-blocking (`useful_tools._open_regular`), so a path swapped for a
  FIFO between the check and the open is refused instead of blocking
  in `open` under the lock every `Write` and `Edit` of the daemon
  shares.  The container
  and bridged `Write` store the content in base64 pieces, one exec
  each, into a uniquely named staging file beside the file the target
  resolves to (`readlink -f`, so a symlink is written through and
  stays) and publish it with one `mv -fT`, the replaced file's mode,
  owner and group kept, a file with other hard links, a read-only one,
  one whose owner the staged file cannot be given or one the `mv` is
  refused over (a file mounted into the container, as Docker mounts
  `/etc/hosts`) getting the staged bytes copied into it instead, and a
  directory that takes no sibling staging the pieces under `/tmp`
  (`docker_tools._store_commands`; a target that exists and is not a
  regular file is refused in the host `Write`'s words); when more than
  one piece follows, the first exec notes the resolved path under
  `/tmp` (`<staging name>.note`) and the later ones read it there, so
  a link repointed between two execs cannot send the later pieces, the
  publication or the discard of a failed store to another file; the
  last of several execs publishes the staging file only while its
  `sha256sum` is the data's (`docker_tools._whole`: a staging file
  removed or cut between two pieces, whose next `>>` starts a new
  file, would otherwise be published as the data's tail under a
  report of the whole write; `Error: the staged pieces of this write
  were lost or changed before it was published; nothing was
  written.`), into a target that is still a regular file or none
  (`_REGULAR_OR_NEW`).  An appending store makes that check before
  its `>>` too, then opens the target as descriptor 9, read-write (an
  open that on Linux does not wait for a FIFO's reader; a file that
  takes no read-write open is opened for appending instead), refuses
  what it opened unless that is a regular file, in the same words
  (`_OPENED_REGULAR`: a FIFO put there between the check and the open
  held a plain `>>` until its reader came), and appends with
  `>> /dev/fd/9`, a second open that on Linux goes to the file that
  descriptor holds, without looking the name up again.  A
  store or an edit script that ended with anything but its success
  line (a traceback, a failed payload store) is reported as `Error:
  <that output>` (`docker_tools._failure`), so the rest of a compound
  command is not made after it.  The host
  `Edit`'s read-modify-write and
  the host `Write`'s overwrite or append run under one process-wide
  lock (`useful_tools._FILE_WRITE_LOCK`), so the tool instances of a
  task and its sub-agents — threads of one process editing the same
  tree — cannot undo each other's change, both reporting success,
  when one's write lands between another's read and write of the
  same file.  The
  Docker `Edit` accepts the same `edits` list but applies it
  pair by pair: the first failure stops the batch and the error names
  the edits already applied (a result that opens with `Error` is a
  failure whatever else it holds: the closest region a failed edit
  quotes is the file's text, which may hold a success line), and a
  task Stop ends it at once with the
  stopped edit's result; its whitespace-tolerant retry runs on the
  file's bytes fetched with `read_bytes` (a tools instance without a
  `read_bytes` stops at the exact match; the matched lines are then
  replaced at their byte offset in the file, so the same text inside a
  longer line is not the match; the offset is one of the fetched text
  only, so the script replaces there while the file's sha256 is still
  that text's and answers `Error: File changed since it was read`
  otherwise, on which the file is fetched and matched again, three
  attempts in all, the first included
  (`docker_tools._MATCH_ATTEMPTS`), then `Error: File
  changed since it was read, 3 times over: nothing was written.
  Re-issue the Edit.`; `exact=True`, the flag the
  `Edit` a shell rewrite is applied as carries, skips that retry and
  the CRLF retry of an LF `old_string` in the container as on the
  host; the replacement itself is a python script, or a perl one in a
  container without python, that publishes as the host `Write` does —
  a sibling renamed over the file with its mode, owner and group, in
  place for a hard-linked, read-only or mounted file), its messages `Error: String
  not found in file; ignoring runs of blanks and trailing whitespace
  it matches N places, so add surrounding lines to old_string to make
  it unique` and `Error: String not found in file. The closest region
  is lines A-B of <path>; pass its text verbatim as old_string:` with
  the region's text.
- **Shell rewrites applied as `Write` / `Edit`.**  A `Bash` command
  that is the shell's way of making one `Write` or `Edit` is made as
  that call instead of being refused, so the change is logged and
  reviewable and the model pays no turn to re-issue it
  (`UsefulTools._rewrite_instead`).  Recognised, when the
  conversion is exact (`edit_guards.heredoc_copy`, `mechanical_edit`):
  a `cat` (no option) or `tee` (`-a`/`--append`/`-i`/`--ignore-interrupts` at most)
  here-document copied into one literal file (`cat > f <<'EOF'`,
  `cat >> f <<EOF`, `tee -a f <<EOF`, a `~/x` target resolved with the
  home directory unless more than the tilde may expand in it, a
  variable, a pattern or braces; a target that can only name a
  directory, `f/`, `.` or `..`, is no copy and no edit below, the
  shell opens no file by it, `edit_guards._names_a_directory`; an
  unquoted tag only when the body holds no `$` or
  backtick), which stands for `Write(file_path, content=<the body>)`,
  the current text in front of the body for an append; a `python -` or
  `python3 -` heredoc that reads one file by a string literal (`open(p).read()`,
  `Path(p).read_text()`, a `with` block), applies `.replace(<str>,
  <str>)` one or more times and writes the text back to the same file
  (`edit_guards.python_edit`; `re.sub`, a loop, two files or an
  `encoding`/`newline` keyword that would change the bytes are not
  mechanical, nor is an import that rebinds a name the pattern reads,
  `import os as p`, `from gzip import open`, a `Path` that is not
  `pathlib`'s or a `*` import, nor any import but one of a module
  every python has and whose import does nothing, `os`, `sys`, `re`,
  `json`, `pathlib`, `shutil`, ... (`edit_guards._INERT_MODULES`), or
  `from pathlib import Path` — another module may be missing or act
  before the write — `_PythonRewrite.imports`, nor a
  program python itself would not run as far as its write: one that
  parses but does not compile, a relative import, `read_text` /
  `write_text` on a string rather than a `Path(...)`, a `Path` called
  before `from pathlib import Path`, or `open`/`Path` bound to
  something else in the program; and for a program that imports
  anything, the interpreter the command names is asked, run in the
  command's directory as the command runs it, whether one of those
  modules, or one they import in turn, would load from elsewhere than
  its own library — a `json.py` in that directory is what `import
  json` runs — `edit_guards.shadow_command`, on the host
  `useful_tools._host_shadows` with 10 s to answer,
  `_SHADOW_PROBE_SECONDS`, in the container and over the bridge one
  exec, `DockerManager._shadows`, `ExecBridge._shadows`; an answer
  nobody got counts as a shadow, and a shadow makes the rewrite not
  mechanical); and a `sed -i` (`-i` or `--in-place` exactly: a backup
  suffix, `-i.bak`, is an option the conversion does not take; on
  macOS, whose sed takes the suffix as a separate word, the literal
  empty word after `-i` in `sed -i '' s/a/b/ f` is read as that
  option's value, not as the script) with at
  most `-e`/`--expression`/`-z`/`--null-data` whose one script
  is `s<d>old<d>new<d>` or `s<d>old<d>new<d>g` with literal text on
  both sides and a one-byte delimiter (`edit_guards.sed_edit`; an
  escaped delimiter that is a BRE metacharacter, `s.a\.b.c.`, is no
  literal text, as sed unescapes it to the metacharacter, and an `-e`
  that ends the command has no script; `g` becomes `replace_all`, and a
  `sed` without `g`, which replaces the first match of every record
  (a line, or a NUL-separated record with `-z`), is converted only
  while no record holds the pattern twice —
  with several matching records the `Edit` gets `replace_all`,
  `MechanicalEdit.edits_for`, which judges the pairs in order, each
  against the text the earlier ones leave, as `Edit` applies them: a
  pair matching nothing is left out, as `str.replace` and sed leave
  the text where `Edit` would refuse the string it did not find, and
  when no pair matches the pairs stand as written, so the `Edit`
  reports the first as not found — unless that first pair, replacing
  one match, is found in the text whitespace aside, when nothing is
  converted, since `Edit` would retry it ignoring runs of blanks and
  trailing whitespace, `edit_matching.tolerant_matches`, and change
  what sed and `str.replace` leave alone; a file holding `\r` the python read would
  translate is not converted either, nor is a rewrite of a name the
  host does not take as written, which runs and fails as the shell
  fails it (`useful_tools._fails_as_written`: a `..` after what is no
  directory, `nosub/../f`, where `Path.resolve` would name `f`; a name
  too long, not encodable, or in a directory the user may not search),
  nor is a `sed -i` on a symlink or
  a hard-linked file, which GNU sed would replace with a new regular
  file where `Edit` writes through the link,
  `useful_tools._sed_replaces_link`, nor one on a file the
  user may not write, which sed replaces all the same where `Edit`,
  writing in place, is refused; the container and the bridge ask
  both questions with one exec, `docker_manager.probe_command(path,
  "link")`, and a probe that cannot answer counts the file as a link,
  so no `Edit` stands for a `sed` nobody checked; nor is a rewrite
  whose program bash does not find, which fails with status 127 and
  leaves the file alone (`useful_tools._host_runs`: a bare name on
  `PATH` — not when `PATH` holds a relative entry, which names another
  directory after the command's `cd` — or an absolute path; on
  Windows with Git Bash the bare name is asked of that bash itself,
  `command -v` on Git Bash's own `PATH` with the same refusal of a
  relative entry, `_GIT_BASH_FINDS`, 5 s to answer, and an answer
  nobody got counts the program as not found;
  `probe_command(path, "run")` in the container and over the bridge,
  where a probe that cannot answer counts the program as not
  found)).  The rewrite may be the whole
  command or the first step of `[cd DIR &&] <rewrite> [&& | ; |
  newline] <rest>` on one line with no subshell, substitution or
  backtick, at the top level (not in a subshell, group, pipe or
  background list, not negated by `!`, which inverts a status no
  `Edit` has) and with only the redirections a `Write`/`Edit`
  reproduces (`edit_guards._exact_redirections`: the here-document on
  standard input, standard output to a file through `>`, `>>`, `>|`,
  `>&` with a file operand, `&>` or `&>>`, `2>&1`, `2> /dev/null` and
  `< /dev/null`; an input file, `1>&2`, a standard-error file or a
  descriptor of the command's own leaves the command to run as
  written or to the guards below) (`edit_guards._rewrite_segment`): the rest then runs as a
  second `Bash` call, `cd DIR && <rest>`, with the original call's
  `description`, `timeout_seconds`, `max_output_chars`, `background`
  and `on_timeout` (`useful_tools.followup_call`), only once the
  `Write`/`Edit` went through, and a `cd` bash does not walk to the
  directory it names (`shell_scan.walks`: a `..` is dropped only after
  a directory) is refused up front (`useful_tools.cd_refusal`): one to
  a missing directory (`CD_VERDICT`), as bash would run nothing after
  it, and one bash enters only through a symbolic link
  (`CD_LINK_VERDICT`), where only the shell knows the directory.
  A rewrite the call would poll with `until=` is refused before any
  edit, since `until` re-runs a command as written and the call stands
  for a change made once (`UsefulTools._apply`: `Error: until= re-runs
  a command as written, but this one is applied as <call> instead of
  running: make that call, then poll <rest> with until= in a Bash call
  of its own.`, the `then poll` part only when a rest follows).
  Under an agent whose run has both `Write` and `Edit` to make
  (`UsefulTools.redirect`, set from the run's final toolset in
  `SorcarAgent`) the tool raises the call as a
  `tool_verdict.ToolRedirect` and the agent makes it through its own
  tool path (`KISSAgent._execute_redirected`), so the
  `tool_call_hook`, the guard and the `tool_call`/`tool_result` events
  see the `Write`/`Edit` exactly as if the model had
  issued it (only the original call counts in `tool_calls_made`; the
  redirected call is registered under the original call's interrupt
  token, `tool_interrupt.register_tool_call`, so a Stop on the `Bash`
  panel reaches whichever redirected call is running, and a nested
  call that starts under an already stopped one is not run); a
  profile without one of the two tools (`bash`, `shell`, `review`) or
  a SEA `tools()` that dropped it has the tool apply the `Write`/`Edit`
  itself, follow-up `Bash` included; the
  `Bash` result opens with `Applied as Write(file_path=..., content=...),
  whose result follows:` (`Appended through ...` for a `>>` copy;
  strings cut to 80 characters), then the call's result or its
  refusal, then `Then made Bash(command=...), whose result follows:`
  and the rest's result, or `Bash(...) was not made: the Write did not
  go through.` (`tool_verdict.followup_result`).  On the host the
  file must have been shown (or be a scratch file, `_is_scratch_path`,
  which `Write` overwrites unread): a copy into a file not shown is refused
  with the `Read` to make before the same command, or the `Write`; a
  mechanical edit of a file not shown is refused with the exact `Edit`
  call and the region around its first `old_string`, after which the
  file counts as read, so the same command or that `Edit` goes through
  next (a scratch file counts as shown: the edit is applied at once);
  a copy into a file that does not exist yet, or into `/dev/*`,
  runs as the shell command it is; a command that is no such rewrite,
  or whose conversion is not exact, falls to the rewrite and
  here-document guards below.  A foreground container or bridged
  `Bash` applies the same conversions (`docker_manager._rewrite_instead`: the
  current text of an appended file and the text a `sed`/python
  conversion depends on are fetched with `read_bytes`, the `cd` is
  checked with `test -d`), with no shown-file rule — the container
  tracks no reads — and a copy creating a new file redirected to
  `Write` too, but with no home of its own to resolve a `~` target
  (`heredoc_copy(..., home=None)`: the container's or the bridge
  environment's home is not this process's), so such a copy is refused
  by the here-document guard asking for the literal path
  (`HEREDOC_UNRESOLVED_VERDICT`) (the bundled coding SEA's trials run on that container
  `Bash`, so its ledger gate sees the edit).  A redirected `>>` copy
  is remembered on the manager as a `docker_manager.PendingAppend`
  (the path, the file's bytes when the redirect was raised, the
  appended body) for the one `Write` it stands for: when that `Write`
  lands with exactly the snapshot plus the body, `DockerTools.Write`
  appends the body through the shell's `>>`
  (`docker_tools._append_commands`) instead of storing the snapshot,
  so what another writer appended meanwhile is kept, as `cat >>`
  would have kept it; the next `DockerTools` `Read`, `Edit` or
  `Write`, or the next `Bash` of the manager (the ones that start
  and control a container background job included), takes or
  drops the pending append (only `run_commands_parallel` leaves it
  alone), so a redirect the
  agent's hook refused never turns a later `Write` into an append.
  `run_commands_parallel`
  (host, container or bridge) and a `Bash(..., machine=)` job apply no
  conversion: there the rewrite is refused as below.  A container or
  bridged `Bash` started as a job bypasses the foreground path:
  `ContainerJobs.start` embeds the command unchanged in a generated
  launch script, and that script, not the command, is what
  `_docker_bash` runs, so the command gets neither conversion nor
  rewrite guard.  `background=True` hands the command to
  `ContainerJobs.start` as written; `on_timeout="background"` first
  applies the sleep rule (`wait_instead_of_sleep`: a `sleep` longer
  than the deadline is refused, a leading plain foreground `sleep`
  confirmed by `sleep_probe` waits on the running job instead with its
  seconds rewritten `0`, and any other `sleep` or one with no job
  running stays as it is), then starts what is left as a job and
  waits for it through `bash_job`.
- **Refused shell commands.**  `Bash` itself returns the refusal as
  its result (these are tool-side guards, not `tool_call_hook`
  verdicts, so no re-issue reminder follows): a command that would
  delete the work dir, the home directory or `/`, or kill every process
  (`shell_guards.destructive_command_guard`, `REFUSED: the Bash call did NOT run: ...`,
  `DESTRUCTIVE_VERDICT`; `shell_guards._Guard` judges the words of
  every simple command bash would run, as
  `shell_scan.simple_commands` reads them after quote removal, and
  allows the call only when every text an `rm` operand, a `kill` pid
  or a `pkill` pattern may expand to is safe.  An `rm` is refused
  when an operand names one of the three directories, by its text or
  as the filesystem resolves it, a link back into the work dir
  included (`_Guard.takes`, `_Guard.physical`; a Windows work dir is
  compared in Git Bash's spelling, `shell_guards._slash_path`,
  `shell_scan.bash_path`), a directory above one (`<work dir>/..`),
  or every entry of one: `rm -rf *`, `./*` or `"$PWD"` where the call
  starts, which a `cd sub &&` before it moves elsewhere and a
  `cd sub;` does not, since the `rm` then runs whether or not the `cd`
  did.  A variable holds the values the commands before it may have
  assigned: an unset one expands to nothing, so `rm -rf $BUILD/*`
  deletes `/*` and is refused, while what a program printed or read
  (`d=$(mktemp -d)`, `read d`) is unknown and names nothing
  protected.  `kill -9 -1`, `pkill -f .` and `killall5` are kills of
  every process.  Read as commands too: the text of a shell's `-c`
  (`bash -c -e '...'`), of `eval` and of `trap`, what a
  here-document, a here-string or a pipe hands a shell
  (`echo 'rm -rf /' | sh`), a backquoted command, and what follows a
  program that runs its operands (`shell_guards._RUNNERS`: `sudo`,
  `env`, `timeout`, `setsid`, `find` and some fifty more, so
  `timeout -s kill 5 rm -rf /` is refused).  Not read: a script
  file, a remote shell (`ssh`), operands a program reads from its
  input (`xargs rm -rf < list`), and programs that delete by their
  own means (`find -delete`, `git clean`, `python -c`).  A command
  that nests deeper than the scanner reads is refused with the
  scanner's verdict (`shell_scan.TOO_DEEP_VERDICT`).  The coding SEA,
  which has only the command's text, asks the same guard without the
  filesystem (`shell_guards.destructive_text_guard`)); inside
  a worktree, a command naming the main checkout's path outside its
  `.venv` (`Error: command references the parent-repo path ...`, with
  the command rewritten against the worktree to copy as is) and a
  `uv sync`/`uv add`/`uv remove`, with or without global options
  before the subcommand (`uv --directory . run`, `uv -q sync`;
  `useful_tools.uv_in_worktree`,
  ``REFUSED: `uv run` did NOT run: the worktree '<path>' has no
  environment of its own and shares the main checkout's
  (<checkout>/.venv); ...``: a worktree has no environment
  of its own, so uv would build it one or, through `UV_PROJECT_ENVIRONMENT`
  or a `.venv` link, install the worktree as the main checkout's editable
  project; the refusal names the main checkout's environment binary to
  run with the worktree's `src/` and `projects/` first on `PYTHONPATH`).
  A `uv` the tool cannot read as one (`bash -c "uv run ..."`, a
  script, a Makefile) is stopped by uv itself: the worktree's `.venv`,
  and that of every directory with a tracked `pyproject.toml`,
  is a file (`GitWorktreeOps.block_own_environment`, written when the
  worktree is made and kept out of `git add -A` through
  `info/exclude`; where the repository un-ignores the name, a
  directory instead, which holds its own `.gitignore` of `*` and the
  text as a file named `bin`, so git stages nothing of it), which uv
  refuses as a project environment in every form and never replaces,
  so a worktree's code
  runs on one Python (on 2026-11-11 a full test run and 43 helpers ran
  on Python 3.14.7 beside the project's 3.13.5).  Where the main
  checkout has no `.venv` there is nothing to share: no file is
  written and `uv` is left alone in every form, so it builds the
  worktree's own environment.
  A `uv run <program> ...` there is not refused but rewritten to that
  binary and run, every `uv run` of the command, the result followed
  by `Note: the worktree has no environment of its own ... run it so
  yourself next time: <rewritten command>` (`useful_tools.UV_REWRITTEN_NOTE`,
  after the result and the batching hint, as every note a `Bash`
  result carries now is, so a reader of the result's head — `Error
  (exit code N):`, `Error: Command timed out`, a `bash_job` report —
  parses what it looks for; also in `run_commands_parallel`, after
  the command's output; not for a `Bash(..., machine=)` job, whose
  files this host cannot see; `uv run -m MODULE` / `--module` becomes
  the environment's `python -m MODULE`, a wrapper before `uv`, `timeout
  5 uv run x`, gets the `PYTHONPATH=` assignment through `env` so it
  stays an assignment there, and the paths are shell-quoted), unless
  the rewrite is ambiguous: a global option with a value, `--directory
  x`, `--with x`, before or after `run` would be dropped, a flag after
  which the next word is no program of the environment (`--script`,
  `-s`, `--gui-script`, `--help`, `--version`), or the
  environment lacks the program, which is refused as above; a shell rewrite of a
  file that the bullet above did not apply as a `Write`/`Edit`: a
  `sed` editing in place (`-i`, `-i.bak`, `-Ei`, `--in-place`) with
  `\n` in one of its words and a `python -` or `python3 -` heredoc that reads a
  file, `.replace(` / `re.sub(` on it and writes it back
  (`edit_guards.rewrite_guard`, ``REFUSED: the `sed -i` call did NOT
  run: ...`` / `REFUSED: the python heredoc did NOT run: ...`, naming
  the `Edit` call to make instead, with the file and the
  `old_string`/`new_string` pairs filled in when the command names
  them literally, each string cut to `edit_guards.PREVIEW_CHARS`, 80,
  `edit_guards.edit_call`; a `python3 - <<` that is only text of a
  here-document a `cat`/`tee` copies into named files and nowhere
  else — `cat > tmp/x.sh <<'EOF'`, `cat <<'EOF' | tee f > /dev/null`,
  a script being written, `_copies_to_files` — is data and not
  refused, while one whose copy also reaches a pipe, a shell, a
  `"$OUT"` or the command's own standard output keeps the refusal); a `cat` or `tee` here-document
  whose text reaches an existing file — through `>`, `>>`, a `tee`
  operand or `tee -a`, directly, down a pipe of `cat`/`tee` copies or
  into a group that copies it (`| { cat > f; }`)
  — (`edit_guards.heredoc_guard`, `REFUSED: the command did not run:
  it writes the existing file ...`, pointing at `Edit`/`Write`), and
  one whose target only the shell can name — an expansion such as
  `"$OUT"` or `~/x`, or a relative path after a `cd` the guard cannot
  resolve — since it may be an existing file (`HEREDOC_UNRESOLVED_VERDICT`);
  a here-document that creates a new file at a literal path, one aimed
  at `/dev/*`, and one fed to an interpreter (`python3 - <<EOF >
  out.json` writes the program's output, not the text) run.  On the
  host the three guards exempt scratch
  files (`useful_tools._is_scratch_path`: in the agents' temp directory
  `<OS temp dir>/kiss-tmp/` — sub-agents' private `kiss-sub-…` folders
  included — when the work dir does not itself lie there, or anywhere
  under `$KISS_HOME/cron/work`; a `tmp/` folder of the work dir is not
  scratch), as `Write`
  overwrites one unread: a multi-line `sed -i` whose file operands all
  resolve to scratch or missing files, a python heredoc every written
  path of which (`edit_guards.python_written_paths`: `open(p, "w")`,
  `p.write_text(...)`, a literal or a name bound exactly once in the
  program; a path built at run time keeps the refusal, as does an
  `os.chdir`/`os.fchdir` in the program, after which a relative path
  names a file the guard cannot place) resolves so,
  and a here-document into a scratch file run as written; the
  `guarded(path)` predicate the guards take
  (`useful_tools._host_guarded`) says which absolute paths are still
  refused.  A container or bridged `Bash` passes its plain `exists`
  (`docker_manager._refuse_or_lift`: no scratch exemption there, and
  the rewrite guard reads the command alone), as does the host
  `rewrite_guard` of a `Bash(..., machine=)` job, whose files this
  host cannot see.  The
  command is read by `shell_scan.simple_commands`, a quote-aware
  scanner that follows `cd`s, pipes, `&&`/`||`/`;` chains, groups
  and arithmetic commands (`((...))`, whose only commands are its
  command substitutions) the way bash does (where bash versions
  disagree on a `${...}` operand, as bash 3.2, the macOS system
  bash, reads it, so a substitution only that bash would run is
  still scanned; groups or expansions nested past `MAX_NESTING` (50)
  levels end the scan: for a guard with `TooDeepError`, so the `Bash`
  / `bash_job` / `run_commands_parallel` command is refused with
  `TOO_DEEP_VERDICT`, "REFUSED: the command did not run: it nests
  groups or expansions more than 50 levels deep, past what the shell
  guards read. Split it into simpler commands." — in a fan-out
  that one command's `exit -1` section, not the whole call's; from
  `Bash` the error leaves the tool, so the result reads `Failed to
  call Bash with …: REFUSED: …` — since a guard
  must not let a write it cannot read through; for the
  `optimistic` scan with the commands found so far; the scan ends the
  same way, with `UNREAD_VALUES_VERDICT`, once the values of the
  command's variables, counted each time one is expanded, come to more
  than 1,048,576 characters (`_MAX_READ`: a value costs its length in
  every word that expands it, and values built from one another
  double), and a directory that a chain of `cd` makes longer than
  4,096 characters (`_MAX_PATH`) is one only the shell knows), drops wrapper prefixes
  with their option values (`sudo -u root`, `doas`, `env`, `nice`, `timeout
  -s KILL 5`, `stdbuf`, `xargs -I {}`) and reads a Windows drive path (`C:/x`) as
  the absolute path Git Bash spells `/c/x`, so a redirect inside a
  quoted string or a heredoc body is not a write (the body a
  here-document hands on is kept on the command reading it,
  `SimpleCommand.heredoc_body`, as written after a quoted delimiter,
  after an unquoted one only when it holds no `$` or backtick:
  `handed_text`; in the body after an unquoted delimiter a line ending
  in a backslash is joined with the next before the delimiter is
  looked for, as the shell does; and the delimiter itself gets quote
  removal only, so a `$(...)` or backtick in it is text of the
  delimiter, not a command the scanner reads).  A redirection on a
  descriptor of two or more digits or on bash's `{name}` (`11>file`,
  `{fd}>file`) is read as both shells would: the redirection counts
  as the operator's default descriptor's, so the file is an output of
  the command (bash truncates it for the descriptor it opens, sh
  writes the standard output there), and the `11` or `{fd}` is kept as
  a word of the command, the argument sh would pass;
  `SimpleCommand.redirections` keeps the descriptor as written.  `pushd DIR` is followed as a `cd`; `pushd -n DIR`
  stays where it is, and a bare `pushd` or `pushd +N` goes to a
  directory only the shell knows.  A `cd` that may not run — after
  `||`, or in an `if`, a loop or a `case` — leaves the directory
  unknown, and so does one after `&&` once its and-list ends any other
  way (the rest of the list runs only when the `cd` ran; the
  `optimistic` scan keeps it, as for a variable, below), and so does
  an `eval` or `source`, whose text may change directory.  The literal
  text an `eval 'text'` or a child shell's `bash -c 'text'` (`sh`,
  `dash`, `zsh`, `ksh`; the shell's arguments read as bash reads them,
  `shell_scan.shell_script_index`: its long options first, `--norc`,
  `--rcfile file`, then letter clusters, `-lc`, `-ec`, `-co posix`,
  an `o` or `O` taking the next word, until `--` or `-` ends them or
  an operand starts, which is the text only when a `c` was among the
  letters — `bash -a file -c '...'` runs the file; `shell_scan.command_text`) runs
  is scanned for its commands, in the command's directory and with
  its redirections (`_Scanner.run_text`), so a write
  inside it is a write; `eval`'s commands know the variables this
  shell knows, a child shell's only the ones `export`ed for sure (an
  `export` after `||` or in an `if` exports nothing here, one after
  `&&` holds for the rest of its and-list, `unset` drops the export
  with the value) and the assignments before the command (`T=x bash
  -c`, `env T=x bash -c`; `_Scanner.environment`), read left to
  right with every variable known so far dropped at a wrapper that
  may reset the environment (any `env`, plain or `-i`/`-u T`, `sudo`,
  `doas`), so only the assignments after the last such wrapper reach
  the child; text the shell expands first is only the
  shell's to read.  A function definition (`f() { ...; }`, `function
  f ...`) runs nothing, and its body is scanned as commands that may
  not run; a comment after `&&`, `||` or `|` is skipped as bash skips
  it; a bare `exec > file` makes that file the output of every later
  command that does not redirect its own — the file as the `exec`
  opened it (a later `cd` does not move it), in the shell that ran it
  (a pipeline stage's or a backgrounded `exec` ends with its subshell),
  and after an `exec` that may not have run (after `&&` or `||`, in a
  compound command or a function body) the earlier output stays
  possible too.  A brace expansion
  (`{a,b}`, `{1..3}`), a `~` after the `=` or a `:` of an assignment,
  an unquoted variable once the command set `IFS`, and the operands
  of a program a wrapper runs in another directory (`env -C dir`,
  `sudo -D dir`; `_PREFIX_CHDIR_OPTIONS`) are, like a glob, not
  literal: the shell alone resolves them.  Each simple command records
  whether it follows `||` (`conditional`), follows `&&` (`after_and`),
  ends in `&` (`background`) or is negated by `!` (`negated`), for
  readers that need the command's exit status to mean something
  (the coding SEA's verifier reuse, `gate_readers.verifier_decides`).
  The scanner also
  follows a variable the command itself assigns a literal value
  (`T=tmp/x; cat > $T/f`, `export T=...`, `${T}`; `_Scanner.variables`;
  `$PWD` is the directory it knows the command runs in, unless the
  command assigned it)
  into the words after it, in the same scope, which is why such a
  target resolves to a literal path instead of being refused as one
  only the shell knows — not after `||`, after
  `&&` only to the rest of the same and-list (`cd d && T=tmp/x && cat
  > $T/f`), forgotten when the list ends any other way, as is one
  assigned in a brace group after `&&`, except under the
  `optimistic` scan of the coding SEA's change reader
  (`shell_changes.file_changes`), which takes every list to have run
  through (`simple_commands(..., optimistic=True)`: a `cd` or an
  assignment after `&&` or `||` holds for the rest of the command,
  since that reader records what the agent changed rather than
  keeping a write from a path that may not have been set);
  not in a compound command that may not run, not `T+=`, not an
  assignment before a special builtin or before a wrapper with no
  command after it (`T=x export Y`, `T=x exec >f`: sh keeps the
  variable, bash does not, so it is unknown; `_SPECIAL_BUILTINS`); a
  later assignment of one command's prefix sees what the earlier ones
  assigned to a variable the scan already knew (after `T=x`, `T=a
  V=$T` sets `V` to `a`, while a `T` first assigned in that prefix
  stays unknown to the assignments after it; `_Scanner.assigning`,
  `assign`) only
  where the host's bash is 4 or newer (`processes.bash_version`: the
  bash `find_bash` gives the shell tools, asked once per process for
  its `BASH_VERSINFO` with 5 s to answer, `(0, 0)` — the oldest —
  when none is found, starts, answers in 5 s or prints a version that
  parses as integer major and minor), since Bash 3 expands a
  command's whole prefix from the environment before it: there every
  variable known so far, `PWD`, `IFS` and `CDPATH` included, is
  unknown while such a word is read, so an assignment whose value
  expands one (`V=$T`) is unknown, a literal one (`V=a`) is still
  recorded as known, and a target spelled with an unknown is one only
  the shell knows;
  a subshell's,
  a pipeline stage's and a backgrounded list's assignments end with
  them (a brace group's included); after a brace group that may not
  have run, after `read` (`read T`, `read -aT`), `unset`, `declare`,
  `readonly`, `let`, `printf -v`, a loop over the variable, an
  arithmetic command or expansion assigning it (`((T=1))`, `$((i++))`)
  or an array assignment (`T[0]=x`, `T=(x y)`, `T+=(z)`; the
  substitutions in an array value run, so their commands are scanned)
  the variable is unknown (as are `REPLY` after any
  `read` or `select` and `MAPFILE` after any `mapfile`, the variables
  those fill when no operand names one, and `T` after an assigning
  expansion `${T=x}` / `${T:=x}`), and after `eval`, `source`, a
  `${!T=x}` or a name reference (`declare -n`) every variable is —
  as is every variable bash sets itself (`RANDOM`, `LINENO`, `_`,
  `PIPESTATUS`, ...; `_SHELL_SET`), the one a `coproc` names, whose
  command is read as a pipeline stage, and the one a `printf -v T` or
  `wait -p T` assigns; and after an `alias`, an `enable`, a `hash -p`,
  a `trap` that sets an action for anything but the shell's end
  (`EXIT` or `0`, `_LATE_TRAPS`; a `DEBUG`, `ERR` or `RETURN` trap,
  or one on a signal, which the text may send the shell itself with
  `kill -TERM $$`, runs between the commands that follow it, while a
  trap that prints, resets or ignores sets nothing to run,
  `_trap_operands`) or a `set`/`shopt` of an
  option other than those after which bash still runs the text as the
  scan reads it (`shell_scan._OPTIONS` and their letters: `errexit`,
  `nounset`, `pipefail`, `xtrace` and the like, `_followed`;
  `lastpipe`, `cdable_vars`, `-k`/`keyword`, `extglob`, `failglob` and
  `posix` are not among them), bash no longer
  runs the text as written, so no variable and no directory is known
  from there on, `_Scanner.unfollowed` — a child shell started with
  such an option (`bash -O lastpipe`, `-k`), or with `BASH_ENV`,
  `BASHOPTS`, `SHELLOPTS` or `PS4` among the variables it gets, is
  read the same way (`_SHELL_STARTUP`).
  And a foreground
  `sleep N` with N over 30 (`FOREGROUND_SLEEP_MAX_SECONDS`; N is the
  sum of the literal operands with GNU sleep's `s`/`m`/`h`/`d`
  suffixes, `inf`/`infinity` is forever, and an operand only the
  shell knows, `"$N"`, counts as nothing; `useful_tools.long_sleep`
  finds the first such sleep) that is also longer than the call's
  `timeout_seconds` (`useful_tools.wait_instead_of_sleep`,
  `sleep_refusal`: the wait belongs in `bash_job`, and the refusal
  names the running background job to wait on when there is one).  A
  long sleep within the deadline is spent on a background job of the
  task instead, when one is running: `Bash` waits on the job started
  last for the sleep's length, then runs the command with that sleep's
  seconds written `0` (`sleep 60; tail log` waits, then runs `sleep 0;
  tail log`), and the result ends with `Waited on job <id> for up to N
  s instead of sleeping (<status>).` (on its own line after the
  output, like every note of a `Bash` result, host or container), but
  only when the command begins with that plain unpiped, unredirected
  foreground sleep (`_LEADING_SLEEP`, with no `&` outside quotes when
  chained with `&&` or `||`, `_NO_BACKGROUND`), the shell runs no
  `BASH_ENV` / `ENV` startup text (`_runs_environment_text`), and
  `probe` (`SLEEP_PROBE`) confirms in the command's shell and
  environment that the invoked word resolves to the system's `sleep`
  (`_SYSTEM_SLEEPS`); any other sleep, or one with no running job,
  runs as written — with no
  running job the result then ends with `[note: the sleep of N s ran
  as written: no background job of this task is running. Wait in one
  call instead: Bash(command, until="<regex>", poll_seconds=N,
  timeout_seconds=M) ...]` (`useful_tools.sleep_alternative`), the
  polling call described under Background jobs.  The host
  `run_commands_parallel` refuses a sleep over 30 s in any of its
  commands outright (`sleep_guard`), since each is a foreground wait
  for the caller.  A `sleep N &` counts, since the child keeps the
  call's output pipe and the call blocks until it ends anyway — only
  a `sleep` inside a heredoc body the shell never runs (a quoted tag,
  `<<'EOF'`, with no `$(...)` or backtick in the body) is let
  through.  The
  destructive-command, rewrite and here-document guards also run on a
  container `Bash` (`docker_manager._refuse_or_lift`, which asks the
  container whether the target exists with `test -e`,
  `DockerManager._path_test`) and on an exec bridge
  (`ExecBridge._path_test` runs the same `test -e` through the bridge;
  a probe that times out or is stopped fails closed either way: it
  counts as existing, so the copy is refused rather than run on a
  target nobody checked, and as no directory, so a `cd` nobody checked
  authorizes no rewrite after it); the
  host tool checks with `os.path.lexists` against the directory the
  command runs in (`UsefulTools._resolve_cwd`: the work dir, or the
  main checkout when the task's worktree vanished mid-task; resolved
  before the guards run and that same value used to launch the
  command, so the guards and the launch see the same directory), and
  a `Bash(..., machine="<name>")` job, whose
  files this host cannot see, skips the here-document guard and the
  rewrite-to-`Write`/`Edit` step.  The container and bridged `Bash`
  apply the same sleep rule (`wait_instead_of_sleep` with
  `ContainerJobs.last_running`, `ContainerJobs.wait` and
  `DockerManager.sleep_probe` / `ExecBridge.sleep_probe`: in Docker
  `sleep_probe` checks `_runs_environment_text` on the container and
  exec environment and runs `sleep_probe_command` via `self._exec`,
  reading stdout's first line with `probed_sleep`, while on an exec
  bridge `sleep_probe` runs `sleep_probe_command` via `bridge_exec`
  without the startup-env check since the client cannot inspect the
  remote shell's environment); their `run_commands_parallel` does
  not (`docker_manager._refuse_or_lift` calls no `sleep_guard`), and
  the bundled coding SEA has no sleep rule of its own: its trials
  rely on the container `Bash`'s.  A
  package install or build (`apt`, `pip`, `uv`, `npm`, `cargo`,
  `make`, ...) gets at least `INSTALL_TIMEOUT_SECONDS` (900 s)
  whatever `timeout_seconds` asked, on every path.  A
  `run_commands_parallel` whose `commands` is not a JSON list of
  strings, or whose `max_workers` is negative, returns `Error: ...`
  without running anything (`useful_tools.run_commands_pool`, the
  one engine behind the host, container and bridge variants).  A
  Stop starts nothing more: a host `Bash` call the task's Stop
  precedes returns `Error (exit code -1):` followed by the line
  `Not started: the task was stopped.`
  (`useful_tools.NOT_STARTED`, `UsefulTools._not_started`, asked again
  after the wait a long sleep was turned into), and in a fan-out the
  queued commands are cancelled and a worker starts none it takes
  after the cancel (`useful_tools._run_in_context`), each reported
  with that line.  The
  host `Bash` runs its command with bash itself wherever one is found
  (`useful_tools._BASH`, from `processes.find_bash`: on Windows, the
  first `bash` that `shutil.which` finds if it is outside `System32`,
  otherwise a Git for Windows install path if one exists, so usually
  Git Bash; `_popen_kwargs`: `shell=True` would run
  `/bin/sh`, dash on Debian, which expands no braces and has no
  arrays); a host without bash gets the platform shell, or PowerShell
  on Windows.  On Windows the command reaches that bash in the
  environment variable `KISS_BASH_COMMAND` since 12-21 and no longer
  as the argument of `bash -c`, which Git Bash's MSYS runtime cut at
  8,186 characters (so bash ran the start of a longer command and
  dropped the rest) and stripped of one backslash out of every two:
  the script `bash -c` gets instead `eval`s an `unset` of the
  variable followed by its text (`_RUN_BASH_COMMAND_ENV`; no shell
  variable takes a copy, which a bash that inherits `allexport` would
  export), so the command and the programs it starts do not find the
  text in their environment.  A foreground command, a background job
  and the probe that reads what a `sleep` word means in the command's
  shell all start this way (`useful_tools._for_whoever`, the one
  place `UsefulTools._spawn`, `_spawn_job` and `_host_sleep_probe`
  take their arguments and environment from); the move into
  `KISS_BASH_COMMAND` happens in `useful_tools._with_env` (on Windows
  whenever the selected bash is used, `args[:2] == [_BASH, "-c"]`;
  otherwise, including Windows falling back to PowerShell when no
  bash is found, it only attaches the environment), which
  `_for_whoever` calls for the owner's command and, since 12-26,
  `cron_agent._run_command_job` also uses so scheduled command jobs
  on Windows reach the selected bash in `KISS_BASH_COMMAND` too when
  bash is found, keeping their backslashes and everything past 8,186
  characters.
- **Polling in one call.**  `Bash(command, until="<regex>",
  poll_seconds=5, timeout_seconds=N)` re-runs a cheap read-only
  command (`grep DONE build.log; tail -3 build.log`) every
  `poll_seconds` (at least 1) until the regular expression matches its
  combined output or the deadline passes, in this one call, so a wait
  for a file, a port or a log line costs one turn however long it
  takes (`UsefulTools._poll_until`; each run is a foreground run, so
  its output counts as the view of the file it shows).  The result is
  the last run's, ending in `[until '<pattern>' matched|did not match
  after N run(s) and S s]`, the latter followed by `: the call's
  deadline (timeout_seconds) passed` when it was, or `[until ...
  was not searched after ...: the output is too long to keep whole (N
  characters dropped); poll with a command that prints less (grep,
  tail)]` when a run's output outgrew the capture (a match across its
  gap would be wrong); the search runs in the same matcher child
  process as `bash_job`'s wait, ended at the deadline or a Stop, and
  its exit is seen as it happens (`useful_tools._run_log_matcher`
  waits on the child in 0.2 s slices, checking the deadline and the
  Stop between them), so no poll waits out a tick for its verdict.
  The poll also ends, with `; the poll ended early: every sub-agent
  job of this task has finished and the result of <ids> has not been
  read yet: agent_job('', 'wait_any') returns it` after `did not
  match`, once every sub-agent job of the task has finished with a
  result unread (`UsefulTools.idle_children`, as for a `bash_job`
  wait: a poll for what a child was to produce can then only time
  out; the 2026-11-08 sweep spent 2.4 hours in three such polls, each
  counting a folder of review reports after every reviewer had
  finished).
  `until` with `background=True` is refused (`Error: until= polls a
  foreground command; with background=True follow the job's log with
  bash_job(id, "wait", until=<regex>) instead.`), as is a pattern
  that does not compile (`Error: until is not a valid regular
  expression: ...`; the same refusal meets a pattern holding a NUL
  byte or a character UTF-8 cannot encode, such as a lone surrogate,
  a repeat count larger than the compiler holds and nesting deeper
  than its parser recurses into, `useful_tools._until_pattern`),
  both before anything runs.  The container and
  bridged `Bash` take the same two arguments (`docker_manager._run_until`,
  `until_refusal`, which also refuses a `poll_seconds` that is no
  number; the pattern is searched with `^`/`$` matching at line ends,
  as `grep` does), their verdict line `[until '<pattern>': matched on
  run N after S s]` or `[until '<pattern>': not matched after N runs
  and S s of the T s timeout_seconds]`; the container and bridged
  `Bash` of `SorcarAgent` refuses `until` with `background=True`
  itself, with its own line (`Error: until cannot be combined with
  background=True; start the job and wait on its log with
  bash_job(job_id, 'wait', until=...).`), and forwards both arguments
  otherwise.
- **Background jobs.**  `Bash(command, background=True)` starts the
  command detached (`nohup ... > <scratch dir>/bash_jobs/<id>.log 2>&1 &`,
  `<kiss-tmp>/bash_jobs/<id>.log` with no scratch dir, and in
  `bash_jobs/<id>.log` of a sub-agent's private `kiss-sub-…` folder,
  named in POSIX form by its absolute path, `useful_tools._tools_dir`) and
  returns a job id; `Bash(..., background=True, machine="<name>")`
  runs it over `ssh` on a machine registered with `/machine add` (an
  SSH one, not a URL one), its output streaming into the same local
  log; `Bash(..., on_timeout="background")` starts the command as a
  job up front, waits `timeout_seconds` for it and, instead of
  killing it at the deadline, leaves it running under its job id
  (`machine=` without `background=True` is an error, `Error: machine=
  applies to background=True only.`; a foreground host, container or
  bridged call with an `on_timeout` other than `"kill"` /
  `"background"` is an error too, `Error: on_timeout must be "kill"
  or "background", got ...`, while a `background=True` call ignores
  the value: the job starts before the check; and an `until` poll
  wins over `on_timeout="background"` on every path).  A plain foreground
  host call whose `timeout_seconds` is over the daemon's
  `bash_detach_seconds` (120, `KISS_BASH_DETACH_SECONDS`; 0 turns this
  off) runs as a job from the start and is followed for that grace
  (`UsefulTools._run_then_detach`): one that finishes within it reads
  like a foreground result (output, exit code, truncation, spill, the
  view it counts as) and leaves no job or log behind; one still
  running is left running under its job id, and the result says so
  (`Still running after 120s; left running as background job <id>
  (pid N). Log: ...`), names the `bash_job(<id>, action="wait",
  until=<regex>, timeout_seconds=<the rest of the deadline>)` to
  make and ends with the output so far.  A tool-panel Stop during the
  grace kills the command as it kills a foreground shell; during an
  `on_timeout="background"` wait it leaves the job running, as
  `bash_job` does.  A Stop raised while a job is launched, before a
  result names it, leaves nothing of the job: its shell is killed and
  neither its entry nor its log stays behind
  (`UsefulTools._drop_job`, `_drop_launched`), except an
  `on_timeout="background"` job already registered, which is left
  running with its entry and log, as during its wait.  `bash_job(job_id,
  action="wait", timeout_seconds=N, until="<regex>")` returns as
  soon as the log matches the pattern (scanned once a second,
  `_log_matches`: a log of at most `_LOG_SCAN_BYTES`, 8,000,000, is
  searched whole, a longer one only in its last 8,000,000 bytes from
  the first complete line in them; the search runs in a matcher child
  process, `_start_log_matcher`, that exits 0 on a match and is killed
  when the wait ends at its deadline or a Stop, so a pattern that
  backtracks for minutes cannot hold the task thread past either), so a
  long run is one turn to start and one to collect; `"tail"` and
  `"kill"` are the other actions.  The wait also ends early once
  every sub-agent job of the task has finished with a result its
  `agent_job` tool never returned (`UsefulTools.idle_children`, set by
  the agent to `agent_dispatch.unread_results_note`: what the wait is
  for can then only be something a child was to leave behind, and the
  child's result says what it did instead); the report then ends with
  `[wait ended early: every sub-agent job of this task has finished
  and the result of <ids> has not been read yet: agent_job('',
  'wait_any') returns it]`, and a sleep that became such a wait
  (`wait_instead_of_sleep`) carries the same note after the job's
  status.  Each unread result ends one wait: the note names a job
  once (`AgentJob.nudged`), so a later wait the agent starts without
  reading it runs its course.  A host job is owned by the daemon
  thread that spawned it (`useful_tools._spawn_owned`, `_own_child`,
  `_watch_job`), the only thread that signals or reaps the shell: on
  the task's Stop, or when `bash_job(action="kill")` sets the job's
  `kill` event, it kills the job's process group
  (`processes.kill_process_tree`), and it reaps the shell only once
  the watch is over, so every signal names the group of an unreaped
  shell and never a stranger's; the watch goes on after the shell
  exited while its group still has members (`_job_group_alive` lists
  `/proc` for another process whose group id is the exited shell's
  pid, or asks `ps` where there is no `/proc`,
  `processes._other_group_members`; the process table is read one poll
  after the exit, then after pauses doubling up to a minute), so the
  Stop reaches a `server &` the shell left behind.  A Docker or bridged run has the
  same `background=True`, `on_timeout="background"` and `bash_job`
  (`container_jobs.ContainerJobs`, one instance per agent, so a later
  prompt in the chat can still wait on the job), done entirely with
  shell commands in the container: the job runs under `setsid nohup`
  with the exec token removed from its environment (so the deadline
  sweep of a timed-out foreground command leaves it alone), and its
  state is `/tmp/kiss-jobs/<id>.log` (a sub-agent's job keeps its
  files in `kiss-jobs/` of the sub-agent's private `/tmp/kiss-tmp/kiss-sub-…`
  folder instead, `ContainerJobs._new_job_dir`, so they are deleted
  with the folder when the sub-agent ends), `<id>.pid` (the session leader,
  whose process group is the job), `<id>.exit` (written when the
  command ends; the shell opens it before it writes the exit code, so
  only a non-empty marker is a finished job; a started job whose
  shell is gone — no process, a zombie, or a stranger wearing the pid
  — with no live process left in its group gets `(no exit code:
  stopped from outside bash_job)` written there by the next `wait`,
  `tail` or running-jobs check, `container_jobs.LOST_STATUS`,
  `SETTLE_FN`, so a `pkill -f` of the job's command no longer leaves
  it counted as running for ever; a job with neither an exit code nor
  a pid file — its files cleared from the jobs dir — reports `status:
  unknown (the job files are gone; the process may still run)`,
  `container_jobs.GONE_STATUS`, which nothing waits on or counts as
  running)
  and `<id>.cmd`; the kill scripts signal a pid only while it is still
  the job's (`container_jobs.OWNED_FN`: the command line names the pid
  file, or the process is a zombie of it), so a recycled pid is never
  a stranger's death; a process a foreground command left running
  (`nohup server &`) can be adopted as a job, `ContainerJobs.adopt`,
  with the same files plus `<id>.owner` (the process's start time as
  adopted, field 22 of `/proc/<pid>/stat`, `container_jobs.IDENT_FN`,
  which with the pid identifies the process through any `exec` and
  tells a later process wearing the pid apart) and `<id>.group` when
  the adopted process leads its own process group (so once it has
  ended the group stays the job's and a child it left there is still
  killed) and `<id>.token` (the exec token of the process as adopted,
  which every process the command that left it running started
  carries in its environment: a kill of the job last ends whatever
  still carries that token, `container_jobs.TOKEN_FN`, so a child the
  adopted process started and left behind when it ended by itself,
  which no parent pid and no process group leads to any more, is
  ended too — unless another job has the same token, since of two
  processes one command left running the token does not say whose
  child an orphan was; a job file that cannot be written removes the
  ones written before it, so a half-registered job is no job), the log linked to
  the file its redirection named and
  a detached watcher writing `(exit code unknown: adopted process)` to
  the exit file once the pid no longer belongs to that start time (an
  `exec` is not an exit; the next `wait`, `tail` or running-jobs check
  writes the same line when it finds the pid with another start time,
  `container_jobs.ADOPTED_EXIT` in `SETTLE_FN`, so a watcher that never
  started or was killed does not leave the job counted as running for
  ever; and `adopt(..., start=<the start time the caller listed the
  process with>)` adopts no pid that another process wears by then,
  `Error: process <pid> is not running`); a kill of an adopted job,
  which leads no
  process group as a rule, signals the process and the descendants
  found by their parent pids in `/proc/*/stat` before the TERM and
  again before the KILL, each by pid and start time
  (`container_jobs.TREE_FN`), so a pid reused meanwhile is never
  signalled — the bundled coding SEA adopts every
  process a trial's shell leaves behind this way and lists it as `left
  running as job <id> (<command>, log <path>)`; a
  `wait` is one polling script run in the container (the deadline plus
  `WAIT_SLACK_SECONDS`, 15 s), `until` is a `grep -E` pattern checked
  before the wait (`Error: until is not a valid grep -E regex`; only a
  `wait` reads it, so a `tail` or `kill` given one checks nothing), and a
  job id this registry never saw is looked up by its `.cmd` file, so a
  job started by an earlier session of the task can still be followed.
  `machine=` has no container form.
- **`commit_and_merge`** removes each worktree with its git-ignored
  files (build output, caches): they are in no commit and nothing
  copies them into the main checkout (the task's scratch files and
  `<scratch dir>/PROGRESS.md` already live outside the worktree, in
  `<OS temp dir>/kiss-tmp/`).  The removal forces nothing: the
  worktree is found clean under the repository's lock and removed
  with a plain `git worktree remove`
  (`SorcarAgent._remove_if_clean`, `GitWorktreeOps.remove_clean`),
  which looks for modified and untracked files itself right before it
  deletes, so a file a command wrote after the check is committed
  (`kiss: commit late-arriving changes`) rather than deleted with the
  rest.  A clean worktree git refuses only for its checked-out
  submodules is moved aside, looked at once more there and deleted
  (`GitWorktreeOps._remove_moved_aside`); one git refuses for another
  reason with nothing left to commit,
  a locked one, is kept and the merge is not made
  (`_WorktreeCleanupOutcome.PRESERVED_REMOVAL_REFUSED`: `Cannot merge:
  '<branch>' is committed, but git refused to remove its worktree.
  The worktree is preserved at: <dir>`, with the `git worktree remove
  <dir>` to run to see why).  A merge the main
  checkout's uncommitted changes block (`git stash push` failed)
  returns the blocking files from `git status --porcelain` and leaves
  the committed worktree branch in place.
- **`checkpoint(name)` / `rollback(name)`** (`checkpoints.py`) are
  the task-local undo of a top-level host run (not offered to a
  sub-agent or a Docker run, see above).  `checkpoint` snapshots every
  non-ignored file under the top level of the git working tree that
  holds the work dir (the same directory `Bash` runs in,
  `_resolve_cwd`; git runs with the repo-scoping variables of the
  daemon's environment, `GIT_DIR`, `GIT_WORK_TREE`, `GIT_INDEX_FILE`
  and the like, dropped, as every git call of the worktree code drops
  them, `git_worktree._REPO_SCOPED_GIT_ENV`, so a daemon started with
  them set still snapshots and restores that tree and no other) as a
  git tree object, written through a
  private copy of the index (`_copy_with_mtime`, so the copy keeps the
  real index's mtime from the same open and git's "racy git" re-read
  still catches a same-size rewrite made in the second the index was
  written; git's stdin, stdout and stderr pass through temporary files
  so the wait can check Stops every 0.2 s without a pipe filling up,
  and since 12-26 a git command run with a private index creates those
  files beside that index in `_private_index`'s `kiss-index-…`
  directory — in the git directory, or in the temp dir when the git
  directory takes no new directory and the temp dir is outside the
  working tree (raising `CheckpointError` otherwise),
  `checkpoints._git` — because on Windows a temporary file has a name
  and with the temp dir inside the working tree a snapshot's `git add`
  recorded them so no rollback to it was confirmed) so
  `HEAD`, the branch, the real index and
  the stash are untouched: untracked files are included (`git add
  --all` on the private index), untracked ignored files are not,
  tracked files stay in even when an ignore pattern matches them,
  submodules and embedded repositories are gitlink entries whose
  contents are not captured (and whose changes a rollback skips, as it
  skips every file under such a path; an embedded repository with no
  commit checked out yet, a fresh `git init`, which fails the whole
  `git add`, is left out of the snapshot, `checkpoints._unborn_repositories`), and
  files flagged `assume-unchanged`/`skip-worktree` are read as they
  are on disk.  Names match `[A-Za-z0-9_-]{1,40}`; `before-rollback`
  is reserved — a `rollback` whose target differs from the current
  tree snapshots the current tree under that name before it changes
  the first file (a rollback refused because something no checkpoint
  holds is in the way keeps the previous one), so a rollback can
  itself be rolled back — and re-using a name replaces
  the earlier snapshot.  The result names the tree (`Saved checkpoint
  'x' of <root> (git tree 1a2b…; git show 1a2b…:<path> prints a file
  as it was)`); the name table lives in the tool object of the task
  (`Checkpoints.saved`, so a new task starts with none), and each
  snapshot is kept from `git gc` by a ref of its own under
  `refs/kiss-checkpoints/<task namespace>/<id>` in the repository's
  common git directory (`Checkpoints._keep`; a tree, not a commit, so
  `git log --all` meets nothing new): the ref is deleted when another
  snapshot takes the name (`_release`; a `before-rollback` ref only
  once the restore is done, since a rollback to `before-rollback`
  restores from the snapshot it replaces), and `Checkpoints.close()`
  deletes every ref of the task's namespace at the run's end
  (`UsefulTools.close`, called last of the run's cleanup from
  `SorcarAgent._release_run_hooks` with every hook already dropped, so
  a Stop landing in its git commands keeps no ref; a ref git cannot
  delete, its repository gone, stays behind without an error).
  `rollback` rewrites the files that differ
  (working tree only, the branch and the index are left alone; git
  writes them into a `kiss-rollback-…` directory of the git directory
  first; each old file is then deleted while it is still the version
  the plan noted for it, its mode and a digest of its content
  (`checkpoints._version`, `_take`: one `rename` first gives whatever
  is at the path a private `.kiss-rollback-<hex>` name beside it, so
  the file checked is the file deleted), and the staged file is given
  the name with `os.link`, which replaces nothing (`_link_in`), a
  Stop held back over the two (`_swap`), so the Stop finds the old
  file or the new one and what was put there since the plan, a
  directory or another program's file, is not replaced; a file that
  cannot be moved so — on native Windows, or where the git directory
  takes no new directory or is on another filesystem — has its old
  file deleted the same way and is written by git where nothing is,
  `checkpoints._replace`),
  deletes the non-ignored files added since along with the directories
  that leaves empty — never removing the work dir or, since 12-26, the
  temp dir (`tempfile.gettempdir()`, `checkpoints.apply_restore`,
  `_delete`), which can sit inside the working tree and is still where
  a git command without a private index makes its input/output files,
  starting with `rev-parse --absolute-git-dir` right after the
  deletions when files are to be rewritten, or the next ref update or
  checkpoint call otherwise (removing it failed a rewrite restore with
  its files untouched and broke every later checkpoint) — and
  lists both with counts, the first 10 paths
  each (`Rolled <root> back to checkpoint 'x': rewrote 2 files (a.py,
  b.py); deleted 1 file (c.py). The replaced state is checkpoint
  'before-rollback'`); it refuses an unknown name (listing the known
  ones), a
  snapshot of another working tree (one taken before `create_worktree`
  moved the work dir, for example), a no-op (`Nothing to roll back`)
  and an obstacle — an ignored file or the work dir itself standing
  where a restored file must go — in which case nothing is changed.
  A rollback removes only files a checkpoint holds, which is what
  makes it undoable: the plan ends with a second snapshot that must
  equal the first (`Error: rollback to 'x' failed: nothing was
  changed: files were written while the rollback was planned, which
  no checkpoint holds. Run the rollback again.`), and a file another
  program wrote between the plan and its deletion, an editor's save
  or a build's output, gets its name back and ends the restore
  (`cannot delete <path>: it was written after the rollback was
  planned and no checkpoint holds it. It is kept; run the rollback
  again.`, or `It is kept, as .kiss-rollback-<hex> beside the file now
  there` when a third file took the name meanwhile, `_written`).
  The agent's guard (`SorcarAgent._guard_rollback`) refuses a
  `rollback` while the work dir is in the user's own repository
  checkout rather than a worktree, since it would also undo what the
  user changed there meanwhile (`Error: rollback refused: ... Call
  create_worktree() first`; a repository whose worktree setup failed
  is edited in place and the rollback passes).  Every git command of
  a snapshot or restore is watched in 0.2 s slices, so the task's Stop
  or the tool panel's Stop ends it at once instead of after
  `GIT_TIMEOUT_SECONDS`: the task's Stop raises a `CheckpointError`
  naming the interrupted git step (`CheckpointError: git add was
  stopped`, `git write-tree was stopped`, ...), the tool panel's Stop
  terminates the git command and re-raises `ToolCallInterrupted`.
  Neither tool is a SEA setting: the coding SEA's container trials have
  their own `checkpoint`/`rollback` pair over the container's tree.

With `"tool_profile": "none"` the agent's **only** tools are `finish`
and the tools `tools([])` returned; the built-in toolset is not
built, so `use_web_tools` has nothing to act on,
and a `run_agent` caller's extra tools are not merged in either.
This is useful for building focused, restricted agents (`/ask`).  A
SEA that wants the built-in toolset plus its own tools leaves
`tool_profile` alone (or picks a narrower profile such as `"bash"`,
as `/remember` does).

When restricting tools, the full default system prompt (`SYSTEM.md`)
assumes the full toolset (its workflow rules name `Read`, `Edit`,
`Bash` and the browser tools).  Return a `system_prompt()` that
matches the tools you provide:

```python
class WeatherSea(WorkerSea):
    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        return settings | {"tool_profile": "none"}

    def tools(self, tools: list[Any]) -> list[Any]:
        return [get_weather]  # the whole tool set: get_weather + finish

    def system_prompt(self, system_prompt: str) -> str:
        return (
            "You are a weather assistant. Use the get_weather tool "
            "to look up weather, then call finish with the result."
        )
```


## Error handling

Errors fall into two categories depending on where they are caught:

**Client-side errors** (raised as `ValueError` before connecting to
the daemon):
- `prompt` is empty or blank
- `sea_path` is neither `None`/`""` nor a string
- The SEA path is not a supported SEA file (`.py`, `.pyc`, or compatible native extension in `sea_files.SEA_SUFFIXES`)
- Neither the named SEA file nor a matching `sea_files.installed_sea` build exists

**Daemon-side errors** (the task starts, then fails with
`result.success == False` and the diagnostic in `result.text`, which
prefixes the message below with `Task failed: SeaError: `):

| Condition | `SeaError` message |
|-----------|---------------|
| File deleted between client validation and daemon import | `SEA '...' is not an existing Python (.py) file, bytecode (.pyc) or compatible extension` |
| File raises at import time | `SEA '...' failed to import: ...` (a file that is not parsable Python — a syntax error, undecodable bytes or a NUL byte, nesting too deep for the parser; `sea_settings.PARSE_ERRORS` — is reported the same way, and `sea lint` reports it as a `broken` finding, `cannot parse: ...`) |
| The task's Stop, or a per-tool Stop (`ToolCallInterrupted`), lands while the file executes, the class is instantiated or a method runs | no `SeaError`: the Stop is re-raised unchanged (`sea_settings.is_stop`), so the run ends as stopped, not as a broken SEA |
| No or several `BaseSea` subclasses defined in the file | `SEA '...' must define exactly one subclass of BaseSea (kiss.agents.seas.base.base_sea); found none` / `...; found OneSea, TwoSea` |
| The class cannot be instantiated without arguments | `SEA '...': MySea() raised: ...` |
| `settings()` returns something other than a dict | `settings() of SEA '...' must return a dict, got ...` |
| unknown key | `SEA '...': settings() has an unknown key 'x'; known keys: work_dir, model, chat_id, ...` |
| renamed key | `SEA '...': settings() key 'classify_tasks' was renamed to 'auto_classify'; run `uv run sea lint --fix` to rewrite the script` |
| removed key (`kind`, `preset`, `channel`) | `SEA '...': settings() key 'kind' was removed: what a SEA is became its base class: derive from `WorkerSea` (a tool-bound run on the caller's tree) or `ChannelSea` (an external-service agent) instead of `BaseSea` ...; run `uv run sea lint --fix` to rewrite the script` |
| removed key (`allow_fan_out`, `is_parallel`) | `SEA '...': settings() key 'allow_fan_out' was removed: `run_parallel` is N `run_agent` calls, so there is nothing to allow or forbid separately; `tool_profile` chooses the toolset` |
| removed key (`inherit`, `add_to_prompt` / `append_to_prompt`, `add_to_system_prompt` / `append_to_system_prompt`, `append_basic_tools`, `extends`) | `SEA '...': settings() key 'inherit' was removed: a channel never inherits from the calling task and every other SEA always does; the caller's `inherit` option opts out of inheriting`, `... key 'add_to_prompt' was removed: a SEA shapes the task text in its `prompt(task)` method; `add_to_prompt` is a `run_agent` option, not a setting`, ... (`sea_settings.REMOVED_SETTINGS` holds every entry and its explanation) |
| wrong-typed value (`bool` for a number, `int` for a `str`, ...) | `SEA '...': settings()['max_budget'] must be int or float, got bool (in MySea.settings)` |
| wrong-typed value or unknown key written by one class of the chain, even when a later class overwrites it | `SEA '...': settings()['max_budget'] must be int or float, got str (in MySea.settings)` (`sea_commands.declared_settings` checks each class's return with `sea_settings.resolve_settings` and is the one place these key and value errors are raised, so every row of this table from `unknown key` to `locked` ends in ` (in <Class>.settings)`, naming the method that wrote the entry; `base_settings` only folds the channel locks on top of the checked record) |
| non-finite `max_budget` / `timeout` | `SEA '...': settings()['max_budget'] must return a finite number or None` |
| `timeout` of zero or less | `SEA '...': settings()['timeout'] must be a positive number of seconds, got 0` |
| `locked` naming something other than a run setting (`locked`, `hidden`, an unknown name) | `SEA '...': settings()['locked'] may only name settings keys (work_dir, model, chat_id, ...); got ['hidden']` |
| `description()` of a `/<name>` command returns an empty or blank string (a non-string is the `must return a string` row above) | `SEA '...': description() must return a non-empty string` (raised by `/<name> help`, `sea_commands.sea_description`; `/<name> check` reports it as its text) |
| `prompt()` returns an empty string | `prompt() of SEA '...' must return a non-empty string` |
| a contract method is not a plain Python function: declared `@staticmethod`, or the name bound to a class, a builtin (`tools = len`), a `functools.partial` or a non-callable (`description = "..."`) | `description of SEA '...' must be a method, got staticmethod` (`got builtin_function_or_method`, `got partial`, `got str`, ...; `sea_commands._bound` checks `inspect.isfunction` before the attribute is called, for `description`, `settings` and the hooks alike) |
| a method `X` raises | `X() of SEA '...' raised: ...` |
| a method returns the wrong type | `system_prompt() of SEA '...' must return a string, got ...`, `tools() of SEA '...' must return a list of tool callables (not a file path), got ...`, `llm_call_hook() of SEA '...' must return a list, got ...`, `tool_call_hook() of SEA '...' must return a Verdict (ALLOW, or refuse(text), from kiss.agents.seas.base.base_sea), got ...` |
| a value whose own methods raise (e.g. a `str` subclass with a raising `__str__`) | `prompt() of SEA '...' returned a broken value: ...`, `SEA '...': settings()['max_budget'] returned a broken value: ...` |
| a `sea_class(spec)` base that does not exist | `sea_class('x'): not a registered SEA command; known commands: ...`, `sea_class('x.py'): not an existing Python (.py) file or compiled module` (raised while the file executes, so reported as an import failure) |

Overrides are **atomic**: if loading the class, `settings()` or
`prompt()` fails, the command keeps all its original values (no
partial overrides).  `system_prompt()`, `tools()` and the three call
hooks run later, inside the agent (once at start, or per call): a
failure there raises the same `SeaError` message, which ends the
task as a failed result (`success == False`) after the overrides
have been applied.  The wrapper around the message depends on the
stage: the setup stage (`task_runner`) reports `Task failed:
SeaError: ...`; a `system_prompt()` or `tools()` failure at agent
start is reported as `Task failed: ...` with the bare message; and a
per-call hook failure is an ordinary step error to the executor
(`kiss_agent`): the step is retried unless the message reads as
non-retryable (an API-key, `unauthorized`, `permission denied` or
`is not available` phrase, which fails at once or switches to a
fallback model), and three consecutive failures
(`kiss_agent.MAX_CONSECUTIVE_ERRORS`) end the run with
the failed result `KISSError: KISS Error: Agent ... failed with 3
consecutive errors. Last error: llm_call_hook() of SEA '...' raised:
...` (no `Task failed:` prefix: the agent itself reports it).  A
call hook that its class names in `optional_hooks` causes no step
error when it raises an ordinary exception or returns the wrong
type, provided every class that binds that hook function names it:
the hook is left out for the rest of the run and the run goes on (see
[Call hooks](#call-hooks-no-run-parameter)); a Stop raised in it
propagates, and a `refuse(...)` from a named `llm_response_hook`
stays a step error.  A
stalled stream — the watchdog aborted a response that sent nothing
for `stream_stall_timeout` seconds (`stream_abort.stall_error`,
`is_stall_error`; the Anthropic adapter's message is prefixed with
`Anthropic model <name>: ` so the log line names the model asked) —
is a transport hiccup, not a model failure: it
is retried on its own counter, and only twelve of them
(`MAX_CONSECUTIVE_STALLS`) end the run (`... failed with 12
consecutive stalled streams`).  Both counters are reset by a
step that completes (a switch to the fallback model resets the error
count only), so a stall between two ordinary errors does not reset
the error count, nor an ordinary error the stall count.  A request
that could not connect to the provider — DNS, TCP or TLS failed:
httpx's or httpx2's `ConnectError`, which the Anthropic (2.x) and
OpenAI (3.x) SDKs wrap in their `APIConnectionError` and Gemini's
raises directly (`kiss_agent._could_not_connect`) — never
reached it, so the fault is the network's and a run outlasts an
outage instead of ending after three quick attempts.  The first such
failure counts as an ordinary error and has the model send every
request once from then on (`Model.send_once`: the SDKs' silent second
attempt and a caller's Gemini `retry_options` are switched off, so
that the error says what became of the only copy sent); each further
one is counted apart and followed by a wait that doubles from one
second up to `CONNECT_RETRY_MAX_SECONDS` (60 s), which a
`system_prompt` notice announces (`No connection to <model>
(<cause>); retrying in <n> s (attempt <k> of <limit>)`) and a Stop
ends at once (`_wait_to_reconnect`).  The limit on failures in a
row, the ordinary errors among them included, is
`MAX_CONNECT_FAILURES` (12, about five minutes of waits) once a model
has answered in the run, and `MAX_CONSECUTIVE_ERRORS` before that,
when the endpoint may simply be wrong.  At the limit the run goes on
with the model's fallback when it has one, the run has not switched
models before and the daemon does not pin its tasks' model (the
catalog's declared fallback, else the model's OpenRouter twin when
an `OPENROUTER_API_KEY` is configured, `get_fallback_model`; the
ordinary errors counted so far stay counted while the count of
failed connects starts again, and the fallback too sends once until
a step completes), and otherwise ends
with `... failed with <n> consecutive errors. Last error: <cause>`,
where the cause is the socket's or the TLS layer's own error rather
than the SDK's `Connection error.` (`_root_cause`: the first
`OSError` of the chain), followed, when a certificate failed
verification (`ssl.SSLCertVerificationError`), by a hint that a
router or a captive portal may have answered in the provider's place
through a DNS entry cached while the network was down, which flushing
the DNS cache removes (`_CERTIFICATE_HINT`).  A step that completes
resets this count as well and lets the SDKs retry again.  A
connection lost after the request was sent is no such failure: the
provider may have answered, and may bill, that copy, so it stays an
ordinary error.  A request a gateway refused for the key's in-flight
requests — OpenRouter's HTTP 402 `in_flight_budget_exhausted`
("Retry after in-flight requests settle"), answered while the
requests still running on the key, the task's own parallel sub-agents
among them, have reserved the key's credits
(`kiss_agent._is_in_flight_refusal`, which reads the error's text for
`_IN_FLIGHT_MARKERS`) — reached no model either, and the same request
succeeds once those have settled.  It is sent again as it is, with no
`Failed to get response from Model` message added, after the doubling
wait of a failed connection (one second up to
`CONNECT_RETRY_MAX_SECONDS`), which a `system_prompt` notice
announces (`<model>'s provider is waiting for in-flight requests to
settle; retrying in <n> s (attempt <k> of 12)`) and a Stop, a Force
or an interrupt of the tool call an inline agent runs in ends at once
(`_wait_for_provider`, `_back_off`; the wait after a failed
connection ends the same way).  These refusals have a counter of their
own, which a step that completes resets: twelve waits in a row
(`MAX_IN_FLIGHT_WAITS`, about seven minutes) are made, and the next
refusal ends the run with `... failed with 13 consecutive refusals
for in-flight requests. Last error: <the refusal>`.  Before
2026-12-13 such a refusal was an ordinary error, and the third in a
row, each retry sent at once, ended twenty tasks of the week before
it.  A rate-limit answer (HTTP 429, `kiss_agent._is_rate_limited`;
not OpenAI's `insufficient_quota`) shares the counter and the waits,
each at least as long as its `Retry-After` (at most
`RETRY_AFTER_MAX_SECONDS`), with the notice `<model>'s provider
rate-limits the requests; retrying in <n> s (attempt <k> of 12)` and
the final error `... consecutive rate-limit answers`; three such
answers in a row, counted as errors, ended 15 of 45 sub-agents of
2026-12-21.  A request
that a provider rejects because a reasoning block is "bound to a
different conversation" is counted on none of these counters while
the agent has reasoning to remove: it removes the
rejected reasoning from the conversation and the next step sends the
request again; with none left to remove, the rejection is handled,
and counted, like any other error (see "Context compaction" below).
A Chat Completions reply the provider cut short is an error
rather than a parsed result: a `finish_reason` of `length` (the
output-token budget; the error advises raising `max_tokens` or
lowering `reasoning_effort`), `content_filter` or `error` (a gateway
such as OpenRouter reporting a provider that failed mid-generation,
with the upstream error quoted when the choice or the response
carries one) raises `Chat Completions response was
truncated (finish_reason=...)`, as the Responses transport refuses
a `status` of `incomplete` or `failed`, since a tool call cut
mid-JSON would otherwise run with no arguments; the cut-short reply
was still billed.  None of the three is retried as a step error
(the consecutive-error count is for exceptions that are no
`KISSError` and for a cut stream, below); the error's type decides what the loop does with it
(`openai_compatible_model._terminal_error`): `length` is an
`OutputCapError` and `content_filter` a `ContentFilterError`, which
take the fail-over described below (a content filter to the refusal
fallback model of the settings first, an output cap, after its one
retry at low effort, to another model family), and `error` is a plain `KISSError`, which
ends the session (see [Refusals and session
hand-off](#refusals-and-session-hand-off) for the session that
follows it).  So does a Responses reply whose function call names a
`call_id` that another call of the reply or of the conversation
already has (a `KISSError`, `Responses API returned function_call with a
duplicate call_id: ...`, like one without a `call_id` or a name): it
is refused before the caller runs any of the calls, where the next
request's validation refused it after they had run.  A stream the
gateway closed cleanly (EOF or
`[DONE]`) before any choice carried a `finish_reason` is refused too: it raises
a `KISSError`, `Chat Completions stream ended without a finish_reason,
so its text and any tool-call arguments may be incomplete.`, as a
Responses stream without its `response.completed` event does,
rather than letting the partial text become the turn; the usage
already seen is kept for the agent's partial-usage drain
(`take_partial_usage_response`).  Since 2026-12-27 an OpenRouter
stream cut before usage arrives is billed from OpenRouter's generation
record: both OpenAI-compatible transports (`OpenAICompatibleModel` on
Chat Completions and `OpenAICompatibleModel2` on Responses, sharing
`_helper_ledger` via `delegate._helper_ledger = self._helper_ledger`
when Chat Completions delegates to Responses) save the generation id
on `_note_open_generation` as soon as a chunk or `response.created`
event carries one (when `model_name` starts with `openrouter/` or
`_base_url_is_openrouter()` is true), storing `(generation, ledger,
<base_url>/generation, api_key, model_name)`, and clear it on usage in
Chat Completions, or in Responses on every `response.completed` (even
without usage) and on a `response.failed`, `error` or
`response.incomplete` event carrying usage.  When a stream ends with an
open generation still saved (for instance EOF/`[DONE]`, Stop after an
id arrived, stall, transport error or a complete Chat Completions
answer whose trailing usage chunk was lost), `_bill_open_generation` —
called by `take_partial_usage_response` (including draining a Responses
delegate on error), at the end of a Chat Completions stream, before
opening a new Chat Completions stream or blocking request, and at the
start of consuming an already-open Responses stream before its first
event so an undrained cut stream is not overwritten — starts daemon
thread `openrouter-generation-record` (`_credit_generation_record`) so
neither Stop nor retries wait.  That thread queries `GET
<base_url>/generation?id=<generation>` (`Authorization: Bearer
<api_key>`, 10 s timeout) after each wait in `generation_record_waits`
`(2.0, 4.0, 8.0, 16.0, 32.0)` s, retrying on `httpx2.HTTPError`, HTTP
404 or status `>= 429` and stopping on any other non-200 status; on
200 it reads `data`, rejects a mismatched `id` when present, passes
`total_cost`,
`is_byok` and `upstream_inference_cost` through
`model.openrouter_reported_cost`, sums non-negative
`native_tokens_prompt` and `native_tokens_completion` (missing/null as
0) and credits the run's model name to the saved `_HelperLedger` under
key `generation` via `_credit_helper_usage` (logging `No record of
OpenRouter generation <id>: a stream that ended early is not billed`
when no usable record arrives).  The other transports refuse the
same cut: an Anthropic stream whose body ends before its
`message_stop` event raises a `KISSError`, `Anthropic stream ended
without a message_stop event, so its text and any tool-call
arguments may be incomplete.`, and a Gemini stream that delivered
chunks but none carrying the candidate's `finishReason` raises
one too, `Gemini stream ended without a finish reason, so its text
and any tool calls may be incomplete.` (a Gemini stream that
delivered nothing at all is an empty turn, not an error).  Such a
cut (`kiss_agent._is_cut_stream_error`: a plain `KISSError` whose
text names a "stream ended without" its terminal event, these four,
or a Responses "stream ended with" a `response.failed` or `error`
event, a lost connection among its causes) is trouble on the way, not
a property of the request: no tool ran on the reply, it counts toward
the three consecutive errors and the request is sent again, and the
third cut in a row ends the session as each did before 2026-12-13
(about 40 tasks of the week before named one, each with a hand-off
written from a digest, and two sub-agents failed on a cut at their
first step).  In a session a model has answered that is the adapter's
error, raised as it was, and the next session continues from a
summary; in one that got no answer the retries were its only steps,
so it ends on `Agent <name> failed with 3 consecutive errors`, raised
from the cut, and its task ends with a failed result, as it did on a
cut at a session's first step ("Session hand-off" below).  A failed
event that says what no retry cures
(`_is_retryable_error`: "This model is not available") or that
refuses the request for the key's in-flight requests is no cut, and
neither is a Responses stream that "ended incomplete" for a reason
the adapter does not type: each still ends the session at once (the
wait for in-flight requests above is made for the HTTP error, which
is no `KISSError`; sending a stream's refusal again at once is what
that wait is there to prevent).  Every
Anthropic request that carries tools asks for fine-grained tool
streaming (the `fine-grained-tool-streaming-2025-05-14` beta header,
added next to `interleaved-thinking-2025-05-14` when thinking is on),
so a large tool argument (a long `finish` summary, a `Write` of a big
file) streams as it is written instead of being buffered until the
model has finished it, which would trip the stall watchdog on every
retry; since the API then sends tool input unvalidated, the raw JSON
accumulated for each `tool_use` block (every one that is not blank) is
parsed strictly once the message ends, and a malformed one is the
retryable step error
`Anthropic model <name> streamed malformed JSON for a tool call's
arguments: ...` (the block a `max_tokens` stop cut off is skipped,
since it is dropped anyway).  A
non-streamed (callback-less) OpenAI-compatible request has no stall
clock, since a reasoning turn may legitimately send nothing for
minutes, but it is still stoppable: the SDK call runs on a worker
thread while the task's stop event is watched, and a Stop shuts the
pending socket and drops the client so the SDK does not re-send the
request (`OpenAICompatibleBase._blocking_request`; since 2026-12-27 it
first calls `_bill_open_generation` to schedule the background lookup
for any earlier undrained cut OpenRouter stream, crediting any
recovered charge to its own conversation without delaying the new
request; a reply that arrived anyway is billed as a rejected
response; the client's one
silent retry, `_MAX_RETRIES`, kept for a transient 429/5xx or
connect failure, also re-sends a request whose headers never came,
so a provider that never answers is reported after two header
timeouts).  A streamed OpenAI-compatible request's opening call is
bounded the same way (`_open_stream`): until the response headers
are complete there is no socket the stream watchdog could shut, so
the call runs on a worker thread as well (`_await_call`) and is given
up at the thread's Stop or at the request's deadline
(`_request_deadline`: the read timeout for every attempt the SDK may
make plus the backoff between them); the pool's sockets are then shut
down, the client is retired for the next turn
(`_abort_pending_request`) and the cut is reported as the Stop, or as
the stall the stream watchdog would have raised, instead of letting a
peer that trickles header bytes hold the turn past any Stop.  Neither
call sends a request it cannot bound or that was stopped before it
left: a Stop that landed while the request was being built sends
nothing, since the provider would bill a request the user had
stopped, and a deadline that is no finite time, a `model_config`
`timeout` or `stream_stall_timeout` of `nan` or infinity, is a plain
`KISSError`, `The request has no finite deadline, so nothing was sent:
model_config 'timeout' and 'stream_stall_timeout' must be finite
numbers of seconds.`  The shutdown
(`stream_abort.shutdown_pool_sockets`) reaches every httpcore or
httpcore2 pool the client may send through — the default transport's
and each proxy mount's (`HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` or
explicit `mounts`) — and a request still connecting or in its TLS
handshake: the pool of every model adapter's client (the
OpenAI-compatible, Bedrock OpenAI and Anthropic clients run on
`httpx2`/`httpcore2`, while `GeminiModel` — whose `_new_client` pins
`types.HttpOptions(httpx_client=pool, api_version="v1beta")` because
`google-genai` 3 defaults to `v1`, which omits preview models — and
the decisions client stay on `httpx`/`httpcore`; the audio-
transcription OpenAI clients in `model.py` and `dictation.py` use
`httpx2.Timeout` too) gets an
`AbortableNetworkBackend` when the client is built
(`make_pool_abortable`), which resolves the wrapped backend's own
package (`errors`, `httpcore` or `httpcore2`) so it raises and catches
the matching exception classes and keeps every socket it opens, the
one a TLS upgrade yields included (an upgrade whose stream exposes a
plain socket wraps it with the
handshake deferred and runs it under the abort's watch — a stream
without a socket, or one whose socket is already an `SSLSocket`
(TLS in TLS), goes through the wrapped stream's `start_tls`
unchanged; a
`truststore.SSLContext`, which checks the peer's certificates against
the OS trust store inside its own `wrap_socket` — before a deferred
handshake has received any, so macOS and Windows would refuse the
empty chain — is wrapped through its inner OpenSSL context instead,
`stream_abort._wrap_before_handshake`, and its check is run after the
handshake, `truststore._api._verify_peercerts`), and once aborted shuts them all down
before httpcore or httpcore2 writes the request on any of them, so the
provider never sees the stopped request; a TCP connection not yet up
at the abort — the wrapped backend connects on a thread of its own
(`_Connecting`), since the address lookup takes no timeout and
nothing else would end it — fails its request at the abort and is
closed when it comes up, and the aborted backend connects nothing
(`the request was aborted before its connection was up`), so the
SDK's retries of the cut request are refused, until the watchdog
that aborted it re-arms the backend once its request is over
(`AbortableNetworkBackend.rearm`), so a pool kept after an abort may
carry the next request.  Its
streams read in 0.5 s slices (`_READ_SLICE_SECONDS`), so a read that
was already waiting when the shutdown landed fails within the next
slice instead of waiting out the SDK's read timeout (30 minutes on
the OpenAI clients).  Both steps go through private httpx/httpcore
(or httpx2/httpcore2) attributes and are best-effort: a transport without a reachable
`_pool` (a custom or mock transport, the `None` a `NO_PROXY` pattern
maps to) is skipped and a failed backend swap is only logged, in
which case the shutdown reaches the connections already open and
nothing more.  A safety refusal
(`stop_reason="refusal"`, `ModelRefusalError`), a provider content
filter (`ContentFilterError`, a subclass: OpenAI's `incomplete_details.reason
== "content_filter"` or `finish_reason == "content_filter"`; also a
request the provider's classifier refused as a plain HTTP error naming
its content policy, OpenAI's 400 "This content was flagged for
possible cybersecurity risk" or Azure's "content management policy",
or as a failed response naming it, `Responses API stream ended with
response.failed: This content was flagged ...`
(`kiss_agent.is_content_policy_error`), which the loop types as a
`ContentFilterError(stop_reason="content_policy")` instead of counting
it toward the three consecutive-error retries; on Gemini, a blocked
prompt — `promptFeedback.blockReason`, raised as `Gemini blocked the
prompt (block_reason=<reason>); the same request will be blocked
again.` — or a candidate that stopped on one
of the filter `finishReason`s, `gemini_model._FILTER_FINISH_REASONS`:
`SAFETY`, `RECITATION`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII`,
`IMAGE_SAFETY`, `IMAGE_PROHIBITED_CONTENT`, `IMAGE_RECITATION`, with
that name as its `stop_reason`), an
output-token cap hit before a usable answer (`OutputCapError`:
Anthropic `stop_reason="max_tokens"` or Gemini
`finish_reason="MAX_TOKENS"` with no complete tool call on a
tool-bearing turn, Responses `max_output_tokens`, Chat Completions
`finish_reason == "length"`; the cut-off request is still billed,
and the error, like a `ContentFilterError`, has a `.text` attribute
for the text the response held, which the OpenAI-compatible
transports fill, `_terminal_error`, and the `/gepa` reflect tool
reads as a cut reply; the Anthropic and Gemini adapters, which raise
it only on a tool-bearing turn and hand a tool-less caller the cut
text as the reply, leave it empty)
or two consecutive empty responses (no text, no tool call) fail
over, once per run (`kiss_agent._try_switch_to_fallback`, called with
`other_family=True` and, when the error is a `ModelRefusalError` —
which a `ContentFilterError` is and an `OutputCapError` is not — with
`refusal=True`).  A refusal or a content filter goes first to the
**refusal fallback model** of the settings
(`model_families.refusal_fallback_model`, which reads
`Config.refusal_fallback_model`: the Settings sheet's "Fallback model
on a content-policy refusal", `config.json` key
`refusal_fallback_model`, or in a run of a project's chat the
project's own; `openrouter/minimax/minimax-m4`,
`config.DEFAULT_REFUSAL_FALLBACK_MODEL`, until another is picked, a
default that `KISS_REFUSAL_FALLBACK_MODEL` overrides; an empty value
names none).  That model is used only when it is not the refusing
model itself, by whatever route and at whatever effort, when its
catalog or registry entry does not say that it calls no tools, and
when it has an endpoint of its own (`model_families.own_endpoint`:
its `MY_MODELS.json` entry or the settings' custom endpoint) or a
provider with a credential.  It runs where a task started on it
would: the run's `model_config` loses what it says of the refusing
model's endpoint (`kiss_agent._REFUSED_ENDPOINT_KEYS`: `base_url`,
`api_key`, `extra_headers` and `use_responses_api`) and gains the
model's own endpoint, key and headers when it has them.  When no such
model can run, and after an output cap or empty responses, the
fail-over is to a model of *another family*
(`model_families.fallback_of_another_family`: the catalog's declared
fallback when it is of another family, else the strongest configured
model of another family among `SECOND_OPINION_MODELS` — whose last
entry, the bare `bedrock/`, stands for the registry's default Bedrock
model (`registered_bedrock_model`: a Bedrock id of
`claude-opus-5-6-high` when one is registered, else the entry of
the highest output price) and for the
strongest registered Bedrock model of the other family Bedrock
serves, ranked by list price, so that a caller of the default's
family is left one too (`model_families._strong_bedrock_models`) —
else that
`get_fallback_model` result anyway as the last resort — an explicit
catalog `fallback` or, with none, the configured OpenRouter twin, same
family or not — since a refusal, a filter or a cap stops a model's
OpenRouter twin too).  A non-agentic run (`_run_non_agentic`) has one
recovery only: a request refused on content policy (a typed refusal
or the provider's HTTP error) is made once more on the refusal
fallback model when it can run (`refusal=True` without
`other_family`), and the refusal is raised otherwise.  The switch
goes through `KISSAgent.switch_model`,
the path the `set_model` tool takes as well: the conversation is carried
over (`model.hand_off_conversation`, helper spend record and limit check
included, and the `llm_call_hook` boundary moved to where it lands,
so the switching step's tool results stay new to the hook), a
Gemini-to-Gemini switch keeps its thought signatures, the tool
schema is rebuilt for the new provider, and a `system_prompt`
warning names the old and the new model, the stop reason, and says
so when the new model is the refusal fallback model of the settings
(`; it is the refusal fallback model of the settings`) or when the
same family was the only choice (`; no other model family is
configured`).  An output cap is first
retried once at reasoning effort `low` (`kiss_agent.RETRY_EFFORT`,
`_retry_at_low_effort`) when the model takes an effort level and is
not already at `low` / `minimal` / `none`.  With no fallback, a
refusal is retried once with `kiss_agent.REFUSAL_RETRY_MSG` appended
as a user message (the task is the user's own authorized work in a
sandbox; do the legitimate parts and say in the summary which part
was declined), and a second refusal ends the run (a flag that came as
a failed response then ends a session a model has answered on the
adapter's own error, which the next session continues from a summary
as before 2026-12-13, and a session that got no answer on the
`ContentFilterError` raised from it, which ends the task as the HTTP
400 does); a non-retryable
provider error (no such model, no credit) still switches to
`get_fallback_model`'s choice whatever its family — the catalog's
explicit `fallback` when there is one, else the OpenRouter twin when
`OPENROUTER_API_KEY` is configured — and with neither the error is
raised.  A daemon that pins every task to its model
(`KISS_PIN_TASK_MODEL`, `model_families.task_model_pinned`, set by
the benchmark daemons) makes no switch at all: a refusal gets only
the one `REFUSAL_RETRY_MSG` retry, and a filter, a cap (after its low-effort retry), two empty
responses or a non-retryable error end the run, so a benchmark trial
is never finished by another model.  The `stop_reason` of every reply is in its `llm_call` event
(`kiss_agent.stop_reason_of`: Anthropic's `stop_reason`, a Chat
Completions `finish_reason`, the Responses `status` or
`incomplete_details.reason`, and a Gemini candidate's `finish_reason`
by its wire name, `STOP`, `MAX_TOKENS` — which the `/gepa` reflect
tool reads to recognise a reply cut at the output limit,
`gepa_sea.OUTPUT_LIMIT_STOPS`), so a session lost to a filter or a
cap is visible in the event log.  Since 12-20 the event also names
the upstream provider OpenRouter served the call from, `provider`,
when the response names one (`model.openrouter_provider`: a Chat
Completions reply names it itself, a Responses reply in the routing
metadata that a client asks for with the request header
`X-OpenRouter-Metadata: enabled`, the default of
`OpenAICompatibleBase._build_client` for an `openrouter/` model name
or an `openrouter.ai` endpoint, which an `extra_headers` entry of the
same spelling replaces), each provider having a prompt
cache of its own, and the event of a prompt-cache keep-alive ping has
`ping: true`: a billed call whose reply is discarded and never joins
the conversation.  Through OpenRouter the ping is its step's request
sent again, with the output capped at one token unless the thinking
budget follows the cap (`OpenAICompatibleModel2.keep_prompt_cache_warm`);
the Anthropic adapter's is the conversation so far plus a placeholder
`tool_result` for each running call that asks for the single word
`ok`, under a cap of 256 output tokens that is raised above a manual
thinking budget (`AnthropicModel.keep_prompt_cache_warm`).
A model that cannot see (`model_families.model_supports_images`: a
family outside `VISION_FAMILIES`, anthropic / openai / google / xai,
with no `vl`,
`vision`, `omni` or `image` segment in its name, or a model of such a
family whose name carries a `TEXT_ONLY_NAME_MARKS` fragment —
`gpt-oss`, `gemma-2-`, `gpt-audio`) does not get the
images and PDFs a tool returns as raw base64: `vision_bridge.describe_attachments`
has the first configured model of `VISION_MODELS` (`claude-sonnet-5-5`,
`gpt-6-luna`, `gemini-3.5-flash-lite`, then the OpenRouter twins of
the first and the third)
describe each image or PDF (`vision_bridge.describable`; an audio or
video clip stays an attachment, since a model that cannot see may
still hear) in one non-agentic call, the description
replaces the attachment in the tool message (a missing vision model
or a failed call becomes a line saying why there is no picture), and
the spend is credited to the run's model as *helper usage*
(`Model.helper_usage` — which since 2026-12-27 also receives a second
source, the OpenRouter `/generation` record fetched by
`OpenAICompatibleBase._credit_generation_record` for a stream cut
before its usage arrived, keyed by the generation id and credited to
the conversation's `_HelperLedger` under the run's model name,
including through `delegate._helper_ledger = self._helper_ledger` when
Chat Completions delegates to `OpenAICompatibleModel2` — a running
total credited once per call key,
of which the agent bills only the part above its mark, so an
interrupted call is neither billed twice nor lost; the total is kept
per conversation, `model._HelperLedger`, and a call credits the
record of the conversation it was started in, so a description that
ends after its run — a forced Stop abandoned it — lands neither on
the spend nor among the calls of the next run that reuses the model,
and one that ends once that run has replaced the record
(`Model.reset_conversation`) is logged as `Helper call <key>
($<cost>) ended after its run: billed to none` unless its own run
ended the record first and the record does not hold the call yet:
since 2026-12-14 a
Sorcar session ends its record at its last billing,
`KISSAgent._settle_helper_usage` with `Model.end_helper_usage`, and a
description that ends later is charged to the session's task through
the run's `late_helper_charge_hook`,
`SorcarAgent._charge_late_helper_call`, as a side call that returns
late is; a call the ended record already holds is one the run
billed, so a credit repeated for it (the bridge credits a call again
when a stop interrupts it) takes no late charge, and once the record
is replaced it is logged as billed to none all the same; a late
charge that cannot be stored is logged where it is made, as a late
side call's is (`side-channel spend of task <id> not charged` by the
daemon's late-charge bridge, `late spend of task <id> not charged`
by a CLI run), `Helper call <key> ($<cost>) ended after its run and
was not charged` being logged only when an exception escapes the
hook) and billed by the
agent before every limit
check (`KISSAgent._bill_helper_usage`), so the budget cap covers it;
the agent's limit check also runs before each description call
(`Model.limit_check`, handed to the bridge), so a batch of pictures
stops at the cap instead of paying for every one.

How the task runner labels a run that did not finish on its own
(`task_runner`): the `KeyboardInterrupt` injected into the task
thread — bare, or wrapped in the SEA loader's diagnostic error — is
the run's cancellation (`_is_cancellation`) and is reported as `Task
stopped by user` with a `task_stopped` event, or as `Task interrupted
by server restart/shutdown` with `task_interrupted` when the daemon's
own shutdown injected it (`AgentState.interrupted_by_shutdown`;
`_cancel_outcome`).  Either raise replaces whatever outcome the
sub-task finished before it had reached, so a run stopped or crashed
between sub-tasks is not persisted — and auto-merged — as a
completed success: any other exception escaping the setup or the
bookkeeping between sub-tasks is `Task failed: <ExceptionName>:
<message>` with a `task_error` event.

An install is made not to interrupt a run that way: on Windows, where
the files of a running program are locked, `install.sh` stops the
running app before it copies the new one (`stop_running_app`) and
ends there, the files of the installed app left as they are, while
tasks are running (`... is
running tasks, and Windows cannot update a running app. Run the
install again when they are done.`) or when the running `kiss-web`
does not stop (`kiss-web could not be stopped (the reason is above),
and Windows cannot update a running app. End the program that
listens on port <port> and run the install again.`); on macOS and Linux,
after installing the app, if `KISS_SKIP_LAUNCH` is non-empty it skips
the daemon-restart block altogether (neither probing tasks nor writing
a restart record), and when `KISS_SKIP_LAUNCH` is unset or empty it
takes the restart lock (`$KISS_HOME/.kiss-web.restart.lock`; while
another installer holds it, the restart is left to that one, though
`acquire_kiss_web_restart_lock` breaks a lock whose owner is dead,
one a live owner has held for more than 10 minutes and one that has
named no owner for more than 2), leaves
alone a daemon that already serves this runtime (the saved
`.kiss-web.fingerprint` is this install's, the endpoint file is there
and the port is open), and otherwise
asks the daemon for its tasks in flight
(`scripts/check-kiss-web-active-tasks.py`, run with
`KISS_ACTIVE_TASKS_STRICT=1`, which prints the
`restartPendingFile` a busy daemon names) and, when there are any, or
when it cannot tell (a daemon too old to answer the query, an answer
that does not come in time, a connection that closes before the
answer or fails other than by being refused, a probe that cannot
import `websockets`, or an answer whose `count` the probe rejects,
which is every value but a non-negative JSON integer, a JSON boolean
passing for 0 or 1: for none of them does the probe print such a
file, not even the one that a reply with a rejected `count` names;
the strict probe lets the restart go ahead only on an answer whose
`count` is 0, a refused connection, and an endpoint file that is
missing, unreadable or names no endpoint; the daemon is asked
wherever it may publish its endpoint, `kiss_web_is_idle_anywhere`,
and on Windows, where the app's own module names the `kiss-web` that
starts at logon, `python -m kiss.server.windows_install daemon-home`,
a failure of that command is a case of its own: no daemon is asked,
nothing is recorded and the restart is skipped under the warning
`kiss-web was not restarted: Windows did not tell which kiss-web
starts at logon (the reason is above), and that one may be running
tasks. Run the install again.`),
skips the restart, records the skipped restart in
that advertised file (typically `$KISS_HOME/.kiss-web.restart-pending`,
holding the installer's path, the state directory and the work dir to
serve) when supplied, this is not `--restart-only`, and recording
succeeds (otherwise deferring the restart and asking the user to rerun
once tasks finish, in the same `kiss-web has tasks in flight` line
whatever kept the probe from answering idle), and goes on with the
rest of the install with the daemon left running, the attempt to
open the web app included (`open_webapp`, which a `--deferred-update`
run skips as a non-empty `KISS_SKIP_LAUNCH` does, and which a
`--restart-only` run exits before: in passes with a 5 s sleep
between them, it looks for a `kiss-web` program until a pass has
found one, whose path it keeps, and, in a pass that has a path,
tests whether `remote-url.json` in the state directory,
`RESTART_HOME`, else `$KISS_HOME`, else the brand's home under
`$HOME`, is non-empty; in the first pass with a path and a non-empty
file, on a machine it takes for remote (`machine_is_remote`: one of
`SSH_CONNECTION`, `SSH_TTY` and `SSH_CLIENT` is non-empty, or the
system is Linux with `DISPLAY` and `WAYLAND_DISPLAY` both unset or
empty) it opens nothing and prints the file's tunnel URL or, when
the file names none, the `https` URLs of its `lan` list, which may
be none, and how to get a public one; elsewhere it runs
`kiss-app --url` on the file's `loopback` URL (from a file without
one, on its `local` URL with `localhost` made `127.0.0.1`) for a
window of the app's own and, with no `kiss-app` or when that fails,
has `open_in_browser` try the default browser with the URL, printing
`Could not open a browser; open the URL above yourself.` when that
helper fails, which on Linux it does only without `xdg-open`; when
a pass has no path or no non-empty file and the 5 s sleeps before it
add up to `KISS_WEBAPP_WAIT_SECS`, 120 s by default, or more, it
opens nothing and prints a command to try later, the `kiss-web` it
found, or the bare name, followed by `--url` and with no `KISS_HOME`
set for it: where there is such a program to run, it prints the
tunnel URL, else the local one, of the `remote-url.json` in its own
state directory (`$KISS_HOME`, else its brand's home), which need
not be the directory waited on, and exits 1 when it finds none
there; the installer calls the step as `open_webapp || true`, so no
failure in it ends the install).  That
probe is a barrier as well as a look: `kiss_web_is_idle` runs it with
`KISS_ACTIVE_TASKS_HOLD=15`, the `holdSeconds` of its query, and a
daemon that answers with no task in flight admits no new one for
15 s from that answer (`_cmd_run` refuses the `run` with `A restart
is under way; wait for the daemon to restart.`), the idle
verdict and the hold being taken under the one lock a run is
admitted under (`_active_tabs_holding_runs` in `web_server.py`).  The
hold is one deadline that each idle answer to a query with a
positive `holdSeconds` moves to that many seconds after the answer,
30 s at most (`_MAX_RESTART_HOLD_S`), and never ahead of where it
is; a query that asks for no hold and an
answer with a task in flight leave it as it is.  "Reset Server" of
the settings arms the same deadline, 30 s ahead, when the daemon
takes it (`_handle_server_reset`), which a shorter probe must not
end sooner.  Its page asks its user first while one of its own tabs
runs a task; with none it sends `serverReset` with `confirmed:
false`, and a daemon with a task in flight all the same (another
window's) answers that page `server_reset_confirm` instead of
restarting (`_ask_before_reset`): the page asks then, and sends
`confirmed: true`.  The hold lapses by itself
when no restart follows, and an older daemon, which does not read
`holdSeconds`, holds nothing: there a task that starts after an idle
answer and still runs when the service is stopped, at least a second
later, is interrupted by the restart.  An install the daemon starts
itself raises the run-admission barrier first, below.  The daemon's
`_deferred_restart_loop`
(`web_server.py`) looks
for that record every 5 s; with one there, no task in flight and no
installer of its own still running, it raises the run-admission
barrier so no new task starts, claims the record
(`kiss.server.deferred_restart.claim` validates and removes it, so a
broken record is not retried) and runs the recorded `install.sh
--restart-only`, which waits out an install still holding the update
lock (`$HOME/.kiss/.update.lock`, which a `--deferred-update` run waits
for as well, while any other `install.sh` started on its own beside
the one that holds it exits with status 1 and `another KISS update is
already running`; the install into a brand home that the holder
starts itself runs under `KISS_UPDATE_LOCK_HELD=1` and takes no
lock), restarts the daemon onto the app already on disk and, apart
from retiring a legacy app directory the new one has replaced, does
nothing else.  When an update moves `kiss-web` to another Python minor
version (`APP_PYTHON_RANGE`, such as 3.14 to 3.15), `install.sh` first
stages the new Python environment without touching the running install
(`stage_python_environment`).  On macOS and Linux, it proceeds locally
when no `kiss-web` daemon is running or when `--deferred-update`
matches the running daemon's PID (regardless of `KISS_SKIP_LAUNCH`);
otherwise, when a single compatible `kiss-web` daemon is running and
`KISS_SKIP_LAUNCH` is unset or empty, `leave_update_to_kiss_web`
writes a wrapper script at `.kiss-web.update-pending` in the
installer's state directory (`KISS_HOME_DIR`: custom `KISS_HOME` or
brand home, `~/.kiss` by default) and records it as the `installer`
in the running daemon's `.kiss-web.restart-pending`, so once idle (with the run-admission
barrier raised) the daemon runs the wrapper, which invokes `install.sh
--non-interactive --deferred-update="$PPID"` and logs progress to
`update.log` in the running daemon's state directory
(`$KISS_HOME/update.log` by default); if a running daemon is too old
or unresponsive, if multiple daemons are running, or if
`KISS_SKIP_LAUNCH` is non-empty for a different running daemon (or
recording the handoff fails), `install.sh` stops and asks the user to
stop `kiss-web` and rerun it (on Windows, after staging it stops an
idle running app, or ends as above if tasks are running or the app
does not stop).  So a SEA run may itself run `./install.sh`: the run
completes, and the daemon moves to the new build afterwards, taking
the brand's `$KISS_HOME/services.d/` helpers
(`kiss.server.services.Services`, started once the local endpoint
file is written and stopped by process group at shutdown) down and
up with it.  Install mode defaults to a **customer install**
(`./install.sh`), which compiles Python code, writes SEA
`.declarations.json` sidecars (`sea_settings.write_declarations`), and
removes source code (when `kiss-web`'s restart is deferred, the entire
source tree stays until that restart and is marked with
`$PROJECT_DIR/.remove-after-restart` for the restart to delete; and
`install.sh` warns and skips deleting any tree that holds required
install paths or unsaved work); `./install.sh --dev` makes a
**developer install** that keeps source code, writes
`$KISS_HOME/.dev-install`, installs developer launchers (`rsorcar`,
`sorcar-docker`), and keeps `/sync_history_and_memory` enabled in
`/kssync`; running `./install.sh` without `--dev` or `--customer` on a
machine that already has a developer install stops before installing or
deleting anything, whereas `./install.sh --customer` explicitly
switches to a customer install.  The web app's **Update** button
(`web_server._handle_run_update`, `_spawn_update_script`) passes
`KISS_DEV_INSTALL=1` when `kiss.core.config.dev_install()` is true (and
removes it otherwise); the root `install.sh` reads `KISS_DEV_INSTALL`
as `--dev`, while `scripts/install.sh` does not inspect it itself and
forwards its arguments and inherited environment on to the cloned root
`install.sh` so updates preserve the machine's install mode; when
the local clone's `install.sh` is missing (such as a customer install
whose clone was deleted), Update falls back to the public curl
bootstrap (`_bootstrap_install_url`), which re-clones and hands over to
`install.sh`.  Since 2026-12-27, that fallback is refused when
`_find_install_script` finds no `install.sh` in `$HOME/.kiss/kiss_ai`, the
app has the private package, and the bootstrap URL is the default one
(`web_server._public_update_only`; setting `$KISS_UPDATE_BOOTSTRAP_URL`
to another URL lifts the refusal): Update installs nothing because the
public release has no private package and its installer deletes the
installed one.  `_handle_run_update` answers `runUpdate` on the asking
connection with one `error` event carrying `done: true` and
`ENTERPRISE_UPDATE_REFUSED` (`This machine has the enterprise version
of KISS Sorcar. The public update would replace it with the free
version, without the enterprise apps and the sign-in with Google or
Okta, so nothing was installed. Updates come from whoever set this
machine up.`, where `KISS Sorcar` is `kiss.core.brand.PRODUCT_NAME`),
spawns no installer, writes no `update.log`, and lowers the update
barrier so new tasks are admitted again.  On such a machine the update
check does not offer an update either: `_broadcast_update_available`
sends `available: false` in its `update_available` event whatever
version PyPI reports, so the web app shows no update notice and no
badge on the Settings **Update** button; a machine with the private
package whose `$HOME/.kiss/kiss_ai` holds `install.sh`, or a machine
without the private package, updates as before.  A development
checkout's own `.venv` (`git clone`, then
`./install.sh --dev`) that is on a Python line outside `APP_PYTHON_RANGE`
is built anew in the same run, once the app's environment is built
(`rebuild_checkout_venv`; a checkout inside a state directory, a
`.venv` that is a link and the pass for another brand's home are left
alone): the old environment is moved aside as `.venv.replaced`, marked
with a `.moved-by-install` file, the new one is built from the lock
file as it is (`uv sync --frozen`), and the old one is then kept
inside it as `.venv/.replaced`, its packages linked on macOS and
Linux at the path they had, so a program still running from them
finds what it has not imported yet.  A failure there is a warning
and the app is installed all the same: the old environment is put
back in its place (`restore_checkout_venv`; also by the exit trap of
a run that is ended meanwhile, and by the next run after one that
was killed), with two exceptions.  One that cannot be moved back
stays in `.venv.replaced` for the next install to try again.  And
when both `.venv` and `.venv.replaced` carry the mark (a run was
ended while a file system that does not rename was copying the old
one aside), both are kept and the warning asks to keep the whole one
as `.venv`, delete the other and run the install again.  Before
restarting `kiss-web`, `install.sh` asks the account's service manager
which file `kiss-web` is registered from (`kiss_web_service_file` /
`kiss_web_service_is_anothers`: `launchctl print` `path =` on macOS,
`systemctl --user show --value -p FragmentPath kiss-web.service` after
`daemon-reload` on Linux); when that file is not this `$HOME`'s plist
or unit (checked with `=` and `-ef` for symlinked paths), it warns and
leaves the service alone so an install run under another `$HOME`
cannot stop the account's running daemon.  For developer installs
(`--dev`), `COMPILE_KEEP_SOURCE` retains
`src/kiss/agents/sorcar/db_files.py` alongside `sync_db.py`,
`chat_summary.py`, `history_columns.py` and `carry_over_tables.py` so
`kiss.scripts.sync_db` can ship all four helper modules' source to
remote peers, and since 2026-12-27 starts with the entries of
`CUSTOMER_KEEP_SOURCE`.  A customer install keeps as source only
`CUSTOMER_KEEP_SOURCE` (`keep_source`), which every install keeps:
`src/kiss/core/_version.py` (read as text by the web app's version
check and by hatchling) and, since 2026-12-27 where the app has the
private package, three files of that package (two programs it starts
by their `.py` path, and the check that the SDLC app writes into a
project's repository as text); there, every other `.py` file of the
private package is byte-compiled and deleted like the rest of the
library (`compile_app_library`).

### Refusals and session hand-off

What the executor (`kiss.core.kiss_agent.KISSAgent`, driven by
`kiss.agents.sorcar.relentless_agent.RelentlessAgent`) does around a
SEA's hooks, so a hook author knows what the model reads:

- **Refusals.**  A `refuse(text)` verdict from any `tool_call_hook`
  layer, or a refusal from the framework's own guard
  (`SorcarAgent._guard_tool_call`, the run's
  `KISSAgent.tool_call_guard`, which `KISSAgent._tool_call_verdict`
  asks once the hooks allow the call and which returns a refusal text
  or `None`; first reason wins: `finish` while
  a user message queued during the step is still undrained, every
  time; `finish` while `run_agent` jobs are still running, once per
  run, and `commit_and_merge` with such jobs, once per run as well
  (`_block_finish_with_live_jobs`: `Error: finish|commit_and_merge
  rejected — run_agent jobs are still running: <ids>. ...`, ending
  `finishing again kills every job still running.` or `merging again
  removes the worktree under every job still running and loses what
  it writes there afterwards.`, since a sub-task inherits its
  caller's worktrees; a second call passes; the daemon is asked
  first how a sub-task of its own ended that a lost connection or a
  Stop the daemon did not confirm left
  running (`agent_dispatch.settle_lost_jobs`: a job at most every
  5 s, never one that ran on another `machine=`), and one it reports
  over is no longer named); `finish` while a
  worktree is unmerged, once per run;
  `Write` / `Edit` of a non-git-ignored path inside a repository —
  when a worktree the work dir is not in already isolates that
  repository the refusal names the path to use inside it, otherwise
  it asks for `create_worktree` first; and `rollback` while the work
  dir is in a repository checkout rather than a worktree
  (`_guard_rollback`, see `checkpoint` / `rollback` above)), reaches
  the model as
  `tool_verdict.refusal_result(name, text)`: `REFUSED: the <name>
  call did NOT run and had no effect. <text>`.  The general agent's
  `finish` is refused for those three reasons only, a queued user
  message, live `run_agent` jobs and an unmerged worktree: only the
  hidden `coding` SEA gates its finish, on a verifier script and a
  review (see its entry in the SEA list under "Tips").  The executor
  remembers the refused tool; the next allowed call of a different
  tool gets `tool_verdict.REISSUE_REMINDER` appended to its result,
  a call of the refused tool itself clears the reminder silently, and
  `finish` never carries one.  The implicit finish of a second
  consecutive text-only turn (`kiss_agent.MAX_CONSECUTIVE_NO_TOOL_CALLS`,
  2) stands in for a `finish` call the model never made, so it faces
  the same hook and guard, consulted as `finish` with no arguments;
  a refusal there is the user message the model reads next (a
  one-shot veto such as the unmerged-worktree refusal is spent on it),
  and only an unrefused one ends the session with the model's last
  text as its result (`success=True`, through the registered `finish`
  contract).  `set_model` refuses itself, outside the guard, under a
  daemon that pins every task tree to its launch model
  (`KISS_PIN_TASK_MODEL`, set by the benchmark daemons so a score
  measures one model; `model_families.task_model_pinned`, re-exported
  with `PIN_TASK_MODEL_ENV` by `agent_dispatch`, which also
  refuses a `run_agent` naming another `model` or a `model_config`,
  one whose SEA's `settings()` names another `model` or a
  `model_config` (`pinned_model_conflict` checks the SEA's effective
  settings too, since the daemon applies a SEA's `model` when the
  call names none: "Call the plain sub-agent (agent='') or a SEA that
  names no model"), one that does not inherit from the caller
  (`inherit: false` or a channel, which would run on the daemon's
  defaults instead), and a sub-task starting with a slash command,
  whose SEA may pick its own model).
- **A step the user cuts short.**  The Force button of a message
  typed into the running task (`forceSteerMessage`) ends the step the
  agent is in so that the next one reads the message, and the model
  then reads up to three things.  The tool call that was running
  answers `User interrupted the tool call.`
  (`tool_interrupt.USER_INTERRUPTED_MESSAGE`), as when it is stopped
  from its panel.  Every call of the same reply that had not started
  is answered `kiss_agent.STEP_INTERRUPTED_NOTE` (`Not run: the user
  sent a message and asked for it to be read at once, so the rest of
  this step was skipped. The message follows; make this call again
  afterwards if it is still needed.`) and not run, a `finish` among
  them included; the `tool_call_hook` is not asked about a call
  skipped that way, except the one it was being asked about when the
  request arrived.  The waiting messages follow, each as `User says:
  <message>. Take the message into account and finish your task.`
  (`SorcarAgent._drain_pending_user_messages`).  A model call in
  flight is dropped instead (`step_interrupt.StepInterrupted`, which
  the agent loop catches): its usage so far is billed as for a
  stopped call, and the step counts as no error and no stall.
- **Side calls.**  A model call made for the run outside its agent
  loop — the commit message, a `talk` synthesis, a `decide` call — is
  charged to the run it was made for under a key of its own
  (`side_call_binding`, the run's ledger epoch and persisted row
  taken as the call starts, so a reply that lands after the task
  ended still charges the task it was made for, then
  `_attribute_side_call_usage` and
  `SorcarAgent._charge_side_call_usage`): a run with a row and a
  server printer is charged through the printer's late-charge bridge
  (`charge_task_usage`, `task_update.charge_side_channel_usage`) —
  banked on the live ledger while the row is unfinished, and once
  the row is finished added to the row and its finished ancestors
  with a persisted `usage_info`, rather than landing on the agent's
  next task — a run with a row but no such printer (a CLI run) gets
  the same row-or-ledger policy from `_charge_persisted_usage`, under
  `TASK_USAGE_LOCK` as the bridge is, a finished row then
  broadcasting `tasks_updated` so the history lists show its new
  total, and a run without a row goes to the ledger epoch directly;
  the ledger and the finished row count a key once
  (`persistence._add_keyed_task_usage`), so a retry or a stop neither
  bills the call twice nor loses it.  A side call emits no
  `llm_call`, so a row charge also records its model, spend and
  tokens under the row (`persistence._record_model_charge`, a
  `gate_stage` event of stage `charge`, unique by its `key` under the
  row: a second copy, queued again because the first still waited in
  the event journal where the recorder's lookup cannot see it, is
  dropped by the event writer inside the database's write lock,
  `_write_event_batch_locked`) for the Spend app's split by
  model.  A side call that paid two models (a generation without
  tools that its model refused on content policy and the refusal
  fallback model of the settings answered) is still one charge of its
  whole spend under one key, so a stop never leaves the task with one
  model's part; only the record is one per model that was billed
  (`KISSAgent.spend_by_model`, read from the one snapshot of the
  agent's totals), keyed `<key>:<index>` so a repeated charge records
  each part once.  A record that a stop or a failed write keeps back
  leaves its part under the task's own model in the split, as it does
  for a call of one model.  The classifier fold and the row's final usage save are each
  retried once when an exception, a Stop's injected interrupt above
  all, cuts them short (`_retried_cleanup_step`), the retry of a save
  that already committed writing nothing
  (`_save_final_usage(unless_finished=True)`, `persistence.task_end_ms`)
  so it does not overwrite a late charge on the finished row.
- **Context compaction.**  Before a model call, once the context has
  grown past `compaction_start_tokens` (100k tokens, then every
  `compaction_step_tokens`, 100k, of growth) or past the steady-state
  target (`compaction_target_fraction`, 0.3, of the model's window:
  150k of 500k, never below `compaction_start_tokens`,
  `compaction_target_tokens`; past it every step is a candidate),
  whichever comes first, old large tool outputs and the large
  arguments of old tool calls (the content of a `Write`, the strings
  of an `Edit`, a long shell command) are considered for replacement
  with stubs
  (`kiss.core.context_compaction`; the stub of an output says how to
  get the text back, the stub of a `Write` / `Edit` argument names the
  file it went to, which is one `Read` away since the compaction
  forgets the Read tool's dedupe), but never within
  `COMPACTION_MIN_STEP_GAP` (10) steps of the previous compaction:
  every compaction is a full prompt-cache miss, so two of them a few
  steps apart would pay twice for one batch of stale text.  The
  newest six results (with their calls' arguments), results and
  arguments of 500 characters or fewer, results of `Write` / `finish`
  (an old `Edit` result is stubbed like any other: its lines are
  superseded by later edits, and the stub keeps its first line, which
  names the file) and arguments of `finish` and of `summary` (an agent's
  own recap of the steps a compaction stubs) are never stubbed; a
  result is paired with the newest call of its id made before it,
  since a provider may give a call of a later turn the id of an
  earlier one, and a result whose id one message gave to two of its
  calls is no candidate, nor are those calls' arguments, rather than
  stubbed on a guess (`context_compaction._Call`, `_call_names`,
  `_result_slots`).  The
  compaction is skipped (re-planned on a later step) unless it drops
  at least 25% of the context (10% once past the target), at least
  the share the model's cache discount needs to pay the miss back
  within `PAYBACK_STEPS` (50; 28% on a 5% cache-read price, 15% on
  10%, `payback_floor`; with the `payback` lever on, the default, at
  most 35% once the context reaches half the hand-off limit), while the
  context is still under 80% of the hand-off limit.  A model whose API requires every earlier turn's
  reasoning back whenever tools are present
  (`Model.compacts_whole_turns`: the `deepseek` family,
  `model.REASONING_PASSBACK_FAMILIES` — DeepSeek answers 400
  otherwise, whatever route serves it) cannot have a text stubbed inside a turn,
  so at the same thresholds it loses whole old turns instead
  (`context_compaction.plan_turn_removal`): every model turn but the
  newest `KEEP_RECENT_TURNS` (10) goes entire — reasoning, text, tool
  calls, their results and the user notes between them; the messages
  before the first model turn, the task, stay — and one user message
  stands where they were (`TURN_REMOVAL_NOTE`: `[Harness: the first N
  turns of this session were removed from the context to keep it
  small. ...]`, an earlier removal's note absorbed so one note counts
  them all), the same payback test deciding whether the removal is
  worth its cache miss.  A Claude model on the Anthropic API (and, when the `stub` prompt-cache
  lever is enabled, Claude on Bedrock and through OpenRouter as well as
  GPT-5.6+ on OpenAI, OpenRouter, and Bedrock where the catalog prices a
  cache write above input; always requiring `context_edit_trigger_tokens`
  to be positive, `AnthropicModel.clears_tool_uses_in_bulk` /
  `OpenAICompatibleModel.clears_tool_uses_in_bulk`) is compacted
  by a rule of its own instead of these thresholds
  (`KISSAgent._maybe_clear_tool_uses`): nothing is edited until the
  context passes `context_edit_trigger_tokens` (250k); then the
  tool calls older than the newest `context_edit_keep_tool_uses`
  (20) go through the ordinary planner (`plan_compaction`), which
  stubs only their eligible large results and arguments (a value of
  at most `MIN_COMPACT_CHARS` (500) characters and a protected tool's
  stay), and the old thinking blocks are removed
  (`Model.drop_stale_reasoning`) in one edit made only when the
  stubbed text and the removed reasoning together reach
  `context_edit_clear_at_least` (50k) tokens and the share of the
  context that pays the cache write back within `PAYBACK_STEPS`
  (`payback_floor`: 44% on Claude Fable 5.1 and 5.2, 28% on Opus and
  Sonnet 5.5 and 5.6, 15% on the other Claude models), and at least
  `COMPACTION_MIN_STEP_GAP` (10) steps have passed since the previous
  compaction, so the provider's prompt cache is re-written only
  then.  A clear that would remove less is planned again on the
  next step, and a session in which none removes that share grows
  to its hand-off limit and restarts there.  The two settings hold for a
  model whose cache write costs fifty cache reads (Claude Fable 5.2
  and 5.1); `context_compaction.clear_thresholds` multiplies both by
  the square root of the model's own ratio over fifty
  (`model_info.get_cache_write_ratio`: 177k and 35k at 25 reads a
  write, Opus and Sonnet 5.5 and 5.6; 125k and 25k at 12.5, the other Claude
  models) and holds the trigger at 80% of the hand-off limit or
  less, which is 112k on a 200k window.  The minimum counts the
  reasoning with the stubbed text: a reply's reasoning is its output
  tokens less its visible text and tool calls
  (`context_compaction.reasoning_tokens`), since the provider returns
  a summary of it.  A text's tokens are estimated from its length,
  at 2.55 characters a token on a Claude model and 4 on the other
  families (`model_families.chars_per_token`; measured on the steps
  recorded from 2026-11-11 to 11-13: 2.52 on Claude Fable 5.2, 3.85
  on GPT-6), in a compaction's estimate of what it removes and in the
  usage footer's size of a step's tool output.  Claude 5.1 and later, which drop a thinking
  block sent back after an earlier message changed or (Fable 5.2)
  refuse the request, lose every thinking block at a clear; an
  earlier model keeps those of its newest reply, which the API
  requires before the pending tool results.
  Every compaction, a whole-turn removal included, also removes
  Claude's signed reasoning from a conversation that another adapter
  holds (the base `Model.drop_stale_reasoning`): the thinking blocks
  of a session that `set_model` or a fail-over handed from a Claude
  model to another adapter, which leaves them out of its requests
  while a hand-off back sends them again, and the `reasoning` items
  of a Claude model on the Responses API (those whose `format` starts
  with `anthropic`, as OpenRouter's do), which are sent back as they
  are.  One kept after an edited message is dropped or refused in the
  same way, whichever adapter made the edit.  When a provider still
  rejects a request because a reasoning block is "bound to a
  different conversation" (`kiss_agent._is_stale_reasoning_error`,
  checking both `str(e)` and, for OpenAI SDK 3.x errors that show only
  OpenRouter's gateway message, `e.body["metadata"]["raw"]` without
  logging the raw body),
  the agent removes the reasoning
  (`drop_stale_reasoning(rejected=True)`: on the Anthropic adapter
  every block from then on, the newest reply's too, whatever the
  model's name says) and sends the request again on the next step;
  the rejection does not count toward the three consecutive errors
  that end a session, and with no reasoning left to remove it is
  handled like any other error.
  Each compaction applied is a `compaction` event
  (`step`, `context_tokens`, `dropped_tokens`, `results`, `arguments`,
  `reasoning_blocks`, `target_tokens`; a whole-turn removal reports
  `turns` with zero `results` and `arguments`, and as
  `reasoning_blocks` the Claude reasoning it removed from the turns
  it kept), persisted with the task's
  events like the `gate_stage` records and the
  `context_edits` events (`step`, `edits`, `cleared_input_tokens`)
  an Anthropic model's server-side context editing reports when the
  provider cleared reasoning turns (`clear_thinking_20251015`, the
  one edit the agent asks for, with `reasoning_keep_turns`) or, for
  an edit a run's own `model_config` asked for, tool uses
  (`clear_tool_uses_20250919`), from the context before a call
  (`anthropic_model.context_edits`, `json_printer.RECORD_EVENT_TYPES`).
  Two switches, both of which must be on for a step to compact
  (`KISSAgent._maybe_compact_conversation`): the daemon's global
  **Compaction** setting (the Settings panel's checkbox, `compaction`
  in `config.json`, applied as `DEFAULT_CONFIG.tool_output_compaction`
  by `apply_config_to_env`; its default is seeded from
  `KISS_TOOL_OUTPUT_COMPACTION`, so `=0` in the environment opts out
  until the switch is saved from the panel), which off stops every run
  on the daemon; and the run's own `compaction` option (the `run()`
  keyword, the SEA setting — a headless `run_sea()` and the in-process
  Task Progress update read it from the SEA's settings the same way — and the
  `run_agent` option), which a run turns off for itself alone.
- **Prompt-cache levers (`KISS_CACHE_LEVERS`).**  Seven boolean levers in
  `kiss.core.config` (`_cache_lever`) control prompt-cache placement and
  lifetime across providers and the compaction floor; set `KISS_CACHE_LEVERS` to a comma-separated
  allowlist of enabled lever names (e.g. `order,prefix` to turn off
  `pings`), `all` (`1`/`on`/`true`/`yes`) to enable all seven, or `none`
  (or any word naming no lever) to turn all seven off (there is no
  `-name` negation syntax).  Four are on
  by default: `order` (`cache_prompt_order`: places `AGENTS.md` ahead of
  the continuation contract as a second cached shared system block and
  moves the editor-file path into `# Task Settings`), `prefix`
  (`cache_prefix_breakpoint`: adds cache-control breakpoints and
  `prompt_cache_key` routing across the `CacheRoute` table in
  `openai_compatible_model` covering OpenRouter Claude/GPT/keyed
  families, OpenAI GPT-5.6+, and Bedrock GPT), and `pings`
  (`cache_gateway_pings`: extends `prompt_cache_keepalive` 240 s warm-up
  pings to Claude served via OpenRouter as well as direct Anthropic,
  capped per tool call by `keep_alive_max_pings`, at most 60 pings,
  that is four hours of intervals; through
  OpenRouter a ping of a streamed step is itself streamed, because
  OpenRouter keeps the earlier turns' thinking blocks only in a request
  sent the way the step was,
  so an unstreamed ping read the cache only up to the first turn that
  thought and wrote the rest again; a ping whose reply reports a
  failure of its own, `PingFailedError`, is billed like the others and
  ends the pings of that tool call), and `payback`
  (`cache_capped_payback_floor`: once the context reaches half the
  hand-off limit, the share of the context that a compaction has to
  remove is capped at 35%, instead of the model's larger payback
  floor, so long sessions
  compact before they reach the hand-off).  Three are off by default: `ttl` (`cache_long_prefix`: long-lived shared-prefix
  caching — 1-hour on direct Anthropic Claude, Bedrock Claude 4.5+
  except Sonnet 4.5, and API-billed `cc/*` CLI runs via
  `CLAUDE_CODE_PROMPT_CACHE_TTL=1h` /
  `CLAUDE_CODE_MESSAGES_PROMPT_CACHE_TTL=5m`, plus 12-hour on direct
  OpenAI GPT-5.6+ when `prefix` is also enabled, billed as
  `cache_write_long` in reply usage and `llm_call` events), `stub`
  (`cache_bulk_stubbing`: extends bulk tool-use clearing to Bedrock
  Claude, OpenRouter Claude, and GPT-5.6+ where cache writes cost more
  than input), and `summary` (`cache_small_model_summaries`: delegates
  10-step progress summaries to a cheaper same-family small model via
  `StepSummaries` with a 20 s `stream_stall_timeout` and
  `max_tokens=1500` — removing the `summary` tool from the main agent
  only when `small_model_for` finds such a usable small model; since
  12-20 the small model of a GPT task on OpenRouter is
  `openrouter/openai/gpt-6-luna-medium`
  (`step_summaries.OPENROUTER_OPENAI_SMALL_MODEL`: the fast model of
  OpenRouter is a Claude model), a small model the catalog does not
  list is not used (`usable_small_model`), and the writer reads the
  newest 60,000 characters (`DIGEST_CHARS`, 24,000 before) of
  `handoff_digest.steps_digest`, the steps since the last summary
  with 400 characters of the model's own words per step, 600 of each
  call argument and the first 500 and the last 1,000 of each result;
  Gemini
  models and runs without a cheaper same-family small model keep the
  task model's `summary` tool, and Gemini never receives appended
  summary notes because they invalidate Gemini's prompt cache).
- **Routine turns.**  The turn after a refused call, a `summary`,
  `memory_search`, `memory_pull`, `memory_read`, `memory_list`,
  `memory_write` or `memory_refresh` call (`kiss_agent.ROUTINE_TOOLS`;
  not `memory_delete`), a `bash_job` / `agent_job` wait (or `agent_job`
  `wait_any`) that returned with the job still running, or an unchanged
  `Read` is a routine turn
  (`kiss_agent.is_routine_turn`).  The `routine_turn_effort` config
  key (`KISS_ROUTINE_TURN_EFFORT`, empty by default) names a lower
  reasoning effort (`low`, `medium`, ...) for such turns on a model
  that supports thinking; `cost_report` counts routine calls and
  their output tokens.  Empty changes nothing.
- **Session hand-off.**  When a session of a task ends before the
  task does — the executor's context reached its hand-off limit
  (`ContextWindowExceededError`), or it hit its step limit
  (`StepLimitExceededError`, a `KISSError` of its own so a caller can
  tell exhaustion from a failure at the last step) or another
  uncaused `KISSError` after the first step (a budget overrun instead
  ends the task: a sub-agent returns a partial result quoting what it
  did, a top-level task fails as budget-exceeded; three consecutive
  step errors, or any other exception, end it with a failed result)
  — the next session starts from a summary of the ended one.  A
  session the model ends itself with `finish(success=False,
  is_continue=True)` continues from the summary the model wrote; on
  the exception path the summary is written by
  a tool-less helper (`finish` only, at most `SUMMARIZER_MAX_STEPS`
  = 3 steps; it is the task's live session while it runs,
  `_current_executor`, so the task-wide budget check and the live
  usage readers see its spend, which is banked once on every exit,
  a Stop landing inside the bank included) from a scripted digest of
  the trajectory, `kiss.agents.sorcar.handoff_digest.handoff_digest`:
  the task text (3,000 characters), every progress summary of the
  session (from the model's `summary` tool calls or `StepSummaries`
  notes; whole from the newest back while they add up to 40,000
  characters, `SUMMARIES_CHARS`, the older ones cut to 1,500: a
  session writes a median of nine, and with the last three cut to
  1,500 the digest kept a quarter of their text, so a hand-off named
  a log `run1.…`), the files written with
  their top-level symbols (up to 40), the last five failing tool
  results and the last 40 tool calls with the first 400 characters of
  each argument (`HANDOFF_ARG_CHARS`: a command to run again) and the
  first 300 characters of each result (a tool call is read off the one-line `name(k=v, ...)`
  repr the trajectory records; a multi-line python block, one with
  positional arguments, or one whose text before the `(` is not a
  single whitespace-free name, such as `x = f(...)`, is a snippet
  the model wrote and is skipped, `handoff_digest._parse_call`).  The
  continuation's first message also carries a
  `# Current state` block (`SorcarAgent._continuation_state`): every
  active worktree, named as unmerged so `commit_and_merge` is still
  owed and edits go under the worktree path, and the files the task's
  `Write` / `Edit` tools wrote so far (up to 40 listed), so the resumed
  session neither opens with a refused main-checkout command nor
  re-reads what it wrote.  That message is built anew after every
  continuation, one whose summary was empty included, so the state
  (a worktree merged since, the files written since) and the
  continuation number it carries are the next session's own.  The
  SEA's call hooks are not applied to
  the helper (it makes no tool call but `finish`).


## Continuing chat sessions

Pass `chat_id` to continue an existing daemon chat session.  The tasks
of a chat form a tree rooted at its first task: each row records the
task it continues (`task_history.chat_parent_id`, written by
`persistence._add_task`).  A new task continues the task the user
loaded before running it — a CHATS click (`resumeSession` with
`taskId`, or the `continueTaskId` field the page adds to `run` and to
a `<task>` `appendUserMessage` when the click only scrolled the open
tab, `TaskRunner._take_continued_task`) — and otherwise the chat's
last top-level task (`persistence._next_task_parent_among`).  A `run()`
call with `chat_id` therefore continues the chat's last task.  The
agent receives the task/result pairs on the path from the root to
that parent as a prefix (`ChatSorcarAgent.build_chat_prompt`,
`persistence._load_task_lineage`), so tasks on other branches are left
out, and so are sub-agent rows unless the user loaded one.  A row that records no parent (one from
before the column) or names a deleted one continues the task that
dispatched it when it is a sub-agent's, else the top-level task just
before it in its chat.  A path longer than ten entries keeps the first
two and the latest eight, and with the default history digest older entries are shortened and only the
newest two task/result pairs stay whole while the prefix fits in 6,000
characters (an oversized history drops older entries first, then digests
the newest ones too, then hard-truncates).

```python
result1 = sorcar.run(
    "Analyze the codebase",
    sea_path="my_agent.py",
)

# Continue the same chat
result2 = sorcar.run(
    "Now fix the issues you found",
    chat_id=result1.chat_id,
    sea_path="my_agent.py",
)
```

An SEA can also force a specific chat via `settings()["chat_id"]`.

The daemon keeps one registry of tabs (`TabRegistry`,
`tabs.json`), whether a tab was opened from the machine
itself, with the remote password, or by a program (`sorcar.run()`,
the CLI, a channel, a scheduled job).  A page is sent the owner's tabs
(`tabs_state`) and the events of those tabs: one tab per chat, and at
most 512 tabs.


## Model configuration

Use the `model_config` setting to pass custom endpoint URLs, headers,
or sampling parameters.  A `base_url` routes every model call of the
run — in a chat tab, under `run_agent` and headless alike — to that
OpenAI-compatible endpoint, a local proxy the SEA starts included; the
`model` must still be a catalogued name so the calls are priced.
`"plain_io": True` leaves the framework's own additions out of what
the model reads: the system prompt on the wire is the SEA's
`system_prompt` return without Sorcar's framework trailers — no
`# Restricted tool profile` or `# Web tools are off` note, no
editor-file line, no `# MOST IMPORTANT INSTRUCTIONS` block (work dir,
PID), no `# Task Settings` section and no `AGENTS.md`; only the
memory protocol stays, and only while the run has the memory tools
(`use_memory: false` drops both), as does
the way the adapter offers the run's tools (a native tool schema in
the request, or the `## Available Tools` text catalog a CLI-backed
`cc/*` / `codex/*` model appends to its system instruction) — and no
usage line (`Steps: ..., Context: ..., Budget: ...`) follows a tool
result or a later user message (`KISSAgent` sets
`usage_info_for_messages` to the empty string).  The user prompt is
the SEA's `prompt` return plus what `SorcarAgent.run` appends in
every mode: the recalled-memory block when the memory tools are on
and their search of the task text finds any, and a `# Important`
attachment notice when files are attached, which also names the
paths the files were saved at in the task's scratch dir, and for a
file with an `Attachment.path` the file it is a copy of
(`SorcarAgent._save_attachments_note`).  So
the prompt and every observation read the same in every run mode (a
chat tab, a headless `scripts/run_sea.py` evaluation, a training
episode) and the SEA controls the system prompt; the printer and the
trajectory keep the usage.  A plain-I/O run that keeps the
default `SYSTEM.md` with a restricted `tool_profile` gets no note
reconciling that prompt's rules with its toolset, so such a run
supplies its own `system_prompt`.  A SEA's `model_config` replaces
the caller's whole, except that one holding framework flags alone
(`plain_io`; `core.models.model.FRAMEWORK_ONLY_CONFIG_KEYS`) is added
to the configuration that applies anyway, so a settings-panel
endpoint stays (`model.framework_flags_over`, applied by
`task_runner`).

```python
class LocalModelSea(BaseSea):
    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        return settings | {
            "model": "my-custom-model",
            "model_config": {
                "base_url": "http://localhost:8080/v1",
                "api_key": "sk-local-key",
            },
        }
```

When `model_config` contains a `base_url`, the model factory bypasses
its normal provider routing and creates an OpenAI-compatible model
pointing at that URL.  The daemon's model preflight then only asks
that `model` be a name the bundled catalog or `$KISS_HOME/MY_MODELS.json`
knows (`model_info.is_known_model`, so the run can be priced); the
provider's own API key or CLI executable is not required for such an
endpoint run.  Without a `base_url`, `model` must be in the daemon's
available model list (an API key for HTTP providers, the executable
on `PATH` for `cc/*` / `codex/*`), or be an unlisted effort alias
whose base model (`model_info._strip_thinking_alias`) is in it: either
the `-xhigh` alias of a `codex/*` model (`codex/gpt-6-astra-xhigh`;
the catalog lists no effort aliases for Codex) or any Claude effort
alias recognized by `model_info.claude_alias_level` (such as
`claude-opus-5-6-high`, across Anthropic, Bedrock, Claude Code, and
OpenRouter routes), sized and priced as the base — provided
`model_info.is_known_model(model)` holds, so an unlisted alias whose
base only exists in `MY_MODELS.json` without prices is refused before
any model call is sent.  So replace `my-custom-model` above
with a catalogued or `MY_MODELS.json` name; otherwise the task fails
with `No model available under the name "my-custom-model".  Pick another
model or configure its provider (API key or CLI).` (on a daemon with no
usable model at all: `No model available.  Set at least one API key in
the environment.`).

`reasoning_effort` in `model_config` is the framework-wide spelling
of a model's effort level (`low`, `medium`, `high`, `xhigh`, `max`,
as the vendor allows).  Without it the adapters send the catalog
entry's `thinking` level: a generated `-<level>` alias
(`claude-opus-5-5-medium`, `gpt-5.6-sol-high`, marked `alias_of` its
base) carries its own level and a base entry the level the catalog
runs it at (`claude-opus-5-5` and `gpt-5.6-sol` are `high`), so the
request matches the catalog's figures rather than the vendor's
default (Opus 5.5 and Haiku 5.5 run at `medium` when the field is
omitted).  The OpenAI-compatible adapters default `reasoning_effort`
on their copy of `model_config` unless it or a native
`reasoning.effort` is set (`openai_compatible_model._model_thinking_level`);
the Anthropic adapter sends it as `output_config.effort`
(`anthropic_model._effort_level_for`: an explicit `reasoning_effort`
wins, since it is the key the agent sets when it lowers the effort
for one turn, then a caller's own `output_config.effort`, then the
catalog level; an entry that rejects the parameter,
such as Haiku 4.5 or Sonnet 4.5, carries no `thinking` and gets
none).  `run_effort` in `model_config` is the effort of a whole run
(since 2026-12-17; a framework flag no adapter sends,
`model.FRAMEWORK_ONLY_CONFIG_KEYS`): `KISSAgent._turn_effort` sets
`reasoning_effort` to it for each turn of a model whose entry carries
a `thinking` level, except the turns that name an effort of their
own, the retry of a request the output-token cap cut short and a
routine turn under `routine_turn_effort`.  `run_speed: "fast"`,
such a flag too, asks for the provider's faster serving of the same
model: the Anthropic adapter adds `speed: "fast"` to the request
(`AnthropicModel._create_message_at_run_speed`; never on Bedrock, nor
where the caller's `extra_body` names a `speed`), sends that request
once and, when it fails before its answer begins, sends the request
as it is without the flag, so the flag never costs a run its answer,
and a model the API then served after a 4xx other than 429 is not
asked for the fast mode again by this process
(`anthropic_model._NO_FAST_MODE`: Haiku and Sonnet have none); the
OpenAI-compatible adapter sends `service_tier: "fast"` for a Claude
model on OpenRouter (a request whose model id starts with
`anthropic/` or `~anthropic/`,
`OpenAICompatibleModel._config_request_params`) unless the
configuration names a tier itself, and gives no other model a tier
(measured on 2026-12-17, that of the GPT and Gemini models costs up
to twice as much for a tenth to a third less time at best).
The Claude Code adapter resolves the level the same way
(`ClaudeCodeModel._effort_level`, which calls `_effort_level_for`)
and passes it to the `claude` CLI as `--effort`: a generated
`cc/claude-opus-5-5-xhigh` alias has its `-xhigh` stripped from the
`--model` argument (`_strip_thinking_alias`) and runs `--model
claude-opus-5-5 --effort xhigh`, a base `cc/claude-opus-5-5` runs at
the level the catalog lists for it (`high`), and the CLI's own short
names `cc/opus`, `cc/sonnet` and `cc/haiku` carry no `thinking` and
send no flag, so the CLI's default applies; the CLI runs a level the
model lacks at the highest one below it.  A turn that sends the flag
runs without `CLAUDE_CODE_EFFORT_LEVEL` in the CLI's environment
(`_EFFORT_ENV_VAR`), the one setting that outranks the flag in the
CLI's resolution order.  Because the CLI downgrades an unsupported
level instead of rejecting it, a `cc/claude-*` entry is never probed:
the updater mirrors the level and effort aliases of its direct
`claude-*` twin (`update_models._sync_claude_code_thinking`, resolved
like a Bedrock id's twin, the dated key first), and
`_thinking_scale_for` gives a `cc/claude-*` key the Anthropic ladder.
The Gemini adapter sends the level as `thinking_config.thinking_level`
(`gemini_model.thinking_fields`, which `GeminiModel._thinking_config`
calls since 12-20: a `reasoning_effort`, however it is cased,
replaces a configured level or budget, without one an explicitly
configured level is kept without top-level capping, and the level of
the model's entry, the one it was built with or else the one
registered for its name, applies when the caller set neither;
`types.ThinkingConfig` in `google-genai` 3.x validates known
`ThinkingLevel` values and serializes them on the wire in uppercase,
such as `thinkingLevel="XHIGH"` and `"HIGH"`, before any `extra_body`
override), with `reasoning_effort` values `xhigh` and `max` mapped to
the model's top
level (`model_info.gemini_top_thinking_level`): `xhigh` when the
catalog lists an `-xhigh` alias of the model, as it does for
`gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-helium` and
`gemini-helium` (since 12-20
an entry of that name found as every entry is, `_lookup_model_info`,
whose `thinking` is `xhigh`, so one added to `MY_MODELS.json` since
the start counts), else `high`,
since Google answers 400 to `xhigh` on a model that lacks it.  The
sub-agent dispatch check (`model_families._model_and_effort`) reads
since 12-20 what the adapter says its requests carry
(`gemini_model.sent_thinking_config`: those serialized wire fields,
then the `thinkingConfig` that the `extra_body` of the configuration's
`http_options` puts in the body), so `gemini-4-neon-xhigh`
and `gemini-4-neon-high` are two workers.  A tool turn of the
OpenAI-compatible adapter on Chat Completions goes out without the
adapter's own `reasoning_effort` argument to an endpoint known to
refuse `tools` and `reasoning_effort` together (declared so for its
vendor, or found so by an earlier turn) and with it to one of which
nothing is known, which gets the request once more without that
argument when it answers with a 400 whose `param` is
`reasoning_effort` or whose message names it
(`e.param == "reasoning_effort" or "reasoning_effort" in str(e)`),
the verdict kept in the process per endpoint and model
(`OpenAICompatibleModel._create_chat_completion_adaptive`;
`OpenAICompatibleModel` builds `httpx2.Timeout` requests and catches
`httpx2.TimeoutException` / `httpx2.HTTPError` while still accepting
legacy `httpx.Timeout` values in `model_config`); since
12-20 such a 400 that refuses the level sent and not the pair
(`_rejects_effort_value`: the error code `invalid_value` or
`unsupported_value`, or a message that says as much) is retried
without the argument whenever the request still carried it and the
turn was not stopped meanwhile, also to an endpoint known to
accept the pair, and leaves no verdict, so
one request runs the same way before and after the endpoint took
another level.  Only the argument is left out: a
`reasoning_effort` in the configuration's `extra_body` stays in the
body of every request, and is the effort the dispatch check reads;
a request whose only effort is that field is not retried.
`_model_thinking_level` uses the loaded entry for a model of the
bundled catalog and reads `$KISS_HOME/MY_MODELS.json` as it is now
for a custom one (a name only that file lists, whose loaded entry
carries `ModelInfo.registry_entry`), so an entry saved, edited or
deleted in the settings panel after the daemon started carries the
`thinking` level it will have after the next restart; a custom
endpoint whose name matches neither the loaded catalog nor the file
gets no effort parameter.  The OpenRouter Claude twins
(`openrouter/anthropic/claude-*`) carry the same ladder: OpenRouter
forwards `reasoning.effort` to Anthropic unchanged, so the catalog
updater (`update_models._thinking_scale_for`) gives such a slug, like
a `bedrock/` Claude id, the ladder of the Claude model behind it and
generates the same effort aliases as the direct twin, up to that
family's top level (`_anthropic_effort_scale`: Opus 4.5 stops at
`-high`, Opus 4.6 and Sonnet 4.6 at `-max` without `-xhigh`, Fable
5.1 and Opus 5.6 have the full ladder, including Bedrock Opus 5.6
catalog entries for every thinking level, so
`openrouter/anthropic/claude-fable-5.1-max` exists and is `alias_of`
its base).  Beyond catalogued aliases, `model_info.claude_alias_level`
treats any `-low`, `-medium`, `-high`, `-xhigh`, or `-max` suffix on
any Claude 5+ model name (direct `claude-*`, `cc/`,
`openrouter/anthropic/`, or `bedrock/`, unless registered as a model id
of its own) as that effort level on its base model via
`_strip_thinking_alias`, so new Claude 5+ models work at every thinking
level even before a catalog refresh.  Their level cannot be probed,
since OpenRouter answers 200 at every level for every Claude, so
`_sync_openrouter_claude_thinking` mirrors the direct twin's level (a
twin newly probed this run hands over its probed level, a twin
retested this run its new level, any other the maximum recorded on
disk) and a slug with no direct twin (`claude-opus-4.1`, the
`:thinking` variants) keeps none.  The `openrouter/google/gemini-*`
slugs mirror the level of their direct `gemini-*` twin the same way
(`_sync_openrouter_gemini_thinking`), since OpenRouter answers 200 at
`xhigh` for every Gemini, those Google refuses at that level
included.  OpenAI's own models (`gpt-*`, `o3`, …) and their
OpenRouter slugs (`openrouter/openai/*`, `openrouter/~openai/*`)
have a scale of five levels (`_OPENAI_THINKING_LEVELS`: `low` to
`xhigh`, then `max`, which GPT-5.6 and the GPT-6 family take), and
OpenAI takes `max` over `/v1/responses` alone:
`detect_thinking_level` asks a direct model for it only on that
route (on Chat Completions the probe starts at `xhigh`, and
`_probe_capabilities` asks a model measured at `xhigh` there again
when its entry is to be written for `/v1/responses`), and
`_write_entry_with_thinking_split` writes a direct OpenAI entry
without `use_responses_api` with `xhigh` at most, so a model that
loses the flag loses its `-max` alias.  The
OpenRouter OpenAI slugs are not probed, since OpenRouter answers 200
at every level and runs the highest the model takes:
`_sync_openrouter_listed_thinking` gives a slug that is new this run
or already has a ladder the highest level of its scale that the
listing names for it (`reasoning.supported_efforts`, kept as
`efforts` by `fetch_openrouter` when it is a list), so such a slug
has a `-max` alias when OpenRouter lists `max` for it, and no ladder
when the list names no level of its scale (an empty list included).
Where the listing carries no such list for the slug, a new slug gets
no ladder and an existing one keeps its level, `xhigh` at most.  An
existing slug without a ladder is given none whatever is listed, and
a slug missing from the listing is left as it is, a `-max` alias
included.  Three more OpenRouter-only families get their ladder from
the listing in the same way, each on its own scale
(`_OPENROUTER_LISTED_LADDERS`, 2026-12-27): DeepSeek V4.1 Flash
(`low`, `high`, `max`), Meta's Muse Ember (`low` to `max`) and
Tencent's Hy4.1 flash (`high` alone), so
`openrouter/deepseek/deepseek-v4.1-flash-1214-max`,
`openrouter/meta/muse-ember-1.1-max` and
`openrouter/tencent/hy4.1-flash-high` are catalog names; without a
listed ladder such a slug at `max` stops at the level of its scale
below it.  A GPT id on Bedrock keeps the four-level scale (`max`
is unverified there): beside a `gpt-*` twin at `max` it stays at
`xhigh` (`_level_on_scale`), and `bedrock/us.openai.gpt-6-astra-max`
is not taken for `gpt-6-astra-max`
(`model_info.bedrock_catalog_name`).  The updater also settles a
probed entry's `fc` and
`use_responses_api` flags (`update_models._probe_capabilities`): the
tool probe (`test_function_calling`) runs on the transport the stored
entry names (on Chat Completions when the Responses route refused the
generation probe), which for an OpenAI-compatible model that has no
entry yet is Chat Completions, where OpenAI refuses the function
tools of its reasoning models and points to `/v1/responses`.  A model
refused there whose entry does not name the Responses API, and which
is not one of the mirrored OpenRouter Claude, Gemini or
`_OPENROUTER_LISTED_PREFIXES` slugs (the OpenAI slugs and the three
`_OPENROUTER_LISTED_LADDERS` families above), is
probed on the Responses API (`test_responses_api`: generation, then
the tool round-trip; a model on a native adapter has no
OpenAI-compatible endpoint and so does not pass), and a pass writes
both flags as true; any other verdict on the tools stands
(`update_models._probe_error_status`, which
`update_responses_api_support._run_probe_with_retries` also calls via
`update_models_module` for 401/402/403 before checking
`_is_transient_error` and `update_models._is_inconclusive_probe_error`,
reads `status_code` or `code` and accepts 3-digit string codes, as
OpenAI SDK 3.x emits for gateway stream errors, when classifying
inconclusive probe failures).  The same twin
mapping is written into the catalog as `openrouter_fallback`
by `update_models.py` (`_normalize_openrouter_fallbacks`) for every direct
Anthropic, OpenAI and Gemini model that OpenRouter lists — matching dots
and dashes alike, pairing dated snapshots with their undated OpenRouter
slug when no dated slug exists, and keeping the effort level when
OpenRouter has the matching alias — and serves as the automatic fallback
(with `model_info.openrouter_twin` as the run-time fallback when the
entry has no such key or the catalog no longer holds the model it
names) when the direct provider rejects a request for a
billing or availability reason, provided an `OPENROUTER_API_KEY` is
configured and the entry declares no `fallback` of its own, which takes
precedence (`get_fallback_model`); the switch is one-shot per run.  A refusal or a content
filter goes first to the refusal fallback model of the settings when
it can run (`model_families.refusal_fallback_model`,
`openrouter/minimax/minimax-m4` unless another is picked); without
one, and after an output cap or empty responses, which the twin
shares with its direct model, the run fails over to another family
instead (`model_families.fallback_of_another_family`: the declared fallback
when it is of another family, else the strongest configured model of
another family, else the declared fallback or the twin as the last
resort, same family or not; see "Error handling").  The switch (the
fallback's or `set_model`'s; both go through `KISSAgent.switch_model`,
and `set_model` switches the live executor, `_current_executor`,
the session running at the time, and with no live executor only
records the name for the next session, `Model deferred-changed to
...`) hands the live
conversation over.  `set_model` copies the old adapter's
`model_config` onto the new one, minus the keys the target's
provider family cannot accept (`_sanitize_model_config_for_switch`)
and minus a `reasoning_effort` equal to the old model's own default
level (`_model_thinking_level`), so the new model gets its own
default while an effort that differs from that default is kept; a
switch to
a settings-panel custom model (a `MY_MODELS.json` entry with an
`endpoint`, `model_info.custom_model_config`) drops the run's
`base_url`, `api_key` and `extra_headers` and uses that entry's own,
as the task runner starts it, and a switch away from one drops them
and gives the new model its normal routing and credentials, so a
different model never inherits a custom entry's endpoint (nor does a
sub-agent, `agent_dispatch._parent_model_config`); otherwise a
custom `base_url` and its key carry over to the new
model (the `base_url` of a GPT model on Amazon Bedrock is none such:
it follows from the model's name and the AWS region, so the adapter
counts as the Bedrock route and no other model is sent to that URL,
`sorcar_agent._endpoint_url`), a standard provider endpoint carries over only when the new
model routes to the same provider default, and a Gemini-to-Gemini or
Claude-to-Claude switch (direct and Bedrock kept apart) keeps the
task's own key, so a per-task key is not silently replaced by the
process-global one.  The routing the switch computed is kept in the
agent's `model_config`, so the next session's executor (a
continuation, the summarizer; `_executor_model_config`) runs the
switched model with that endpoint, key and headers rather than
sending its name to the launch endpoint (the executor's per-session
`work_dir` and `system_instruction` are kept only when the launch
config set them); `ChatSorcarAgent.run` also stores the
run's model, endpoint flag and `model_config` under
`MODEL_SWITCH_LOCK` (`_store_model_switch`) before the task row
exists, and `RelentlessAgent._reset` sets `model_config` alongside
`model_name`, so side-channel reads (`agent_dispatch.model_snapshot`,
such as a task update) never pair the new task with a previous run's
model or endpoint.  The conversation handed over
(`model.hand_off_conversation`, which also moves
the `llm_call_hook` boundary, the helper spend record and the
agent's limit check) is kept verbatim when both models talk
to the same endpoint (`base_url`), so an OpenAI model keeps another
OpenAI model's reasoning items, and converted to plain chat messages
(`responses_items_to_chat_messages`, which every adapter reads) across
endpoints, since Responses API items belong to the endpoint that
produced them (a Chat Completions model taking over an Anthropic
conversation gets each `tool_result` block as a `role="tool"`
message, and the images or PDFs nested in those results — which a
tool message cannot carry — in one user message that follows them:
the media parts first, then the text `[attachments from previous
tool result(s)]` (`TOOL_RESULT_ATTACHMENT_NOTE`), then whatever else
that user message held); and a hop between two Responses endpoints (an
`openrouter/...` model back to an OpenAI model) strips from each
request, not from the conversation, what the other vendor issued —
a `reasoning` item without the endpoint's own id prefix is dropped
and any other such item loses its `id` — as the vendor's
`responses_item_id_prefixes` in `model_info` declare (`rs`, `fc`,
`msg` for OpenAI, which otherwise answers `Missing required
parameter: 'input[8].summary'`; the vendor is found by its host in
the base URL, compared without regard to case).  A hop into a Gemini
model sends each earlier function call the new model never signed —
another provider's, or an unsigned later call of a parallel batch —
with the documented dummy thought signature
(`gemini_model.FOREIGN_CALL_SIGNATURE`,
`skip_thought_signature_validator`), which Gemini 3 and 4 would
otherwise reject with a 400, while a Gemini-to-Gemini switch carries
the real signatures over; the media an earlier model was sent
(`gemini_model._media_block_to_part`: Anthropic `image` and
`document` blocks, OpenAI `image_url` and `file` data URLs, and
OpenAI `input_audio` parts, whose `format` name is mapped back to its
MIME type) become inline Gemini parts, and a block that cannot be
inlined, such as a remote URL, is dropped with a warning.  The usage line
appended to the messages carries over.  A `codex/*` turn reports one
usage sum for every request the turn made, so the context it leaves
is estimated between the per-request average and that sum from the
size of what the next turn sends, counted with GPT-5's tokenizer
(`CodexModel.context_tokens_from_response`; `tiktoken` over the
`o200k_base` ranks litellm ships, built once per process) rather than
a characters-per-token ratio that holds for neither prose nor JSON,
CJK or base64 — without the tokenizer the text's UTF-8 byte count,
an upper bound, stands in, with one warning in the log.  A `cc/*`
turn's context is the largest per-request token total of the turn's
`request_usages` (`ClaudeCodeModel.context_tokens_from_response`;
the largest request holds the latest state of the conversation), and
the turn's aggregate usage stands in when it lists no request
(`KISSAgent`: a `context_tokens_from_response` that returns no `int`
leaves the call's own token count as the context).

Long prompts are priced by one of two rules in
`model_info.calculate_cost`.  A catalog entry with `prompt_tiers`
(`openrouter/*` entries only: the Claude Haiku 5.5 twin,
Gemini 2.5 and 3.1 Pro, GPT-5.4 through GPT-6.3, Grok 4.x,
Qwen Plus, Flash and Coder Flash, Seed 2.0 Lite and
Mini, Sakana Fugu Ultra, and the rolling `~*-latest` aliases that
track one of them — `~openai/gpt-*-latest`,
`~anthropic/claude-haiku-latest`, `~x-ai/grok-latest`; no
direct or `bedrock/` entry carries any) is priced by those tiers
alone.  Each tier is an
integer `min_prompt_tokens` threshold plus any of the seven per-1M
prices (`PROMPT_TIER_PRICE_FIELDS`: input, output, cache read, cache
write, 1-hour cache write, audio input, audio output); a single request whose prompt (input,
cache read, cache write and audio input tokens together) is strictly
longer than the threshold takes the tier's prices in place of the
entry's own, a later tier wins per price when several apply (Qwen
3.7 Flash steps at 32K and again at 256K), a price a tier omits
keeps the base value, and a tier that sets its own input price gets,
derived from that price, the same cache prices the load-time rules
derive for the base (`_with_derived_tier_prices`).  The field
is parsed leniently (`_parse_prompt_tiers`: a non-list value, or a
tier with an unknown key, no price field at all, a missing,
non-integer or non-positive threshold, or a price that is neither
zero nor a finite number from `1e-12` through `1e12` (`_is_price`:
a figure near either end of the float range would overflow the
derived costs to `inf`), is skipped with a warning, since the
catalog is read at import time); the tiers are mirrored onto the
generated `-<level>` aliases of a base that `MY_MODELS.json`
overrides (`_ALIAS_MIRRORED_FIELDS`), copied into a new registry entry seeded
from such a model (`_seed_new_custom_entry`) and scaled with the
other prices by a Bedrock profile's premium (`_scaled_prices`).
`update_models.py` imports them from each OpenRouter listing's
`pricing.overrides` (`openrouter_prompt_tiers`): an override whose
only condition is `min_prompt_tokens` becomes a tier with its
`prompt`, `completion`, `input_cache_read`, `input_cache_write`,
`input_cache_write_1h`, `audio` and `audio_output` prices converted
to per-1M; one with any other
condition (the `utc_*` time-of-day windows, or a key the importer
does not know) is skipped, so the base price applies to it, and so
is one with a non-numeric or negative price; on a later run a
changed tier list replaces the stored one and a list OpenRouter no
longer publishes is dropped from the entry (`_prompt_tier_changes`,
`_REMOVABLE_PRICE_FIELDS`).

An entry without tiers falls back to the name-based rule
(`_long_context_uplift`), which bills the whole request at the
family's multiples of its own short-context rates: Claude Haiku 5.5
bills a single request whose prompt exceeds 100,000 tokens at 5x
every rate, GPT-5.4 through GPT-6.3 (every GPT-6 point
release; not the 5.4 mini and nano) one over 272,000 and Gemini 3.1
Pro one over 200,000 at 2x input and cache and 1.5x output (direct
`gemini-2.5-pro` no longer has a long-context uplift because Google
routes it to `gemini-3.8-flash` at flat rates).  In
`calculate_cost`, written cache tokens on a model with no separate `cache_write_price_per_1M` default to the
input rate (and 1-hour cache writes default to
`cache_write_price_per_1M`), rather than $0.  Neither long-prompt
rule applies
to summed multi-request counts (`single_request=False`), which bill
every token at the short-context rates, and the name-based rule is
not applied to a decisions-only entry (`dec` without `gen`, such as
`openrouter/openai/gpt-6-luna-decisions`), whose flat listed price
is not the generation model's tiered one.  The name-based rule is
keyed on the model name after the Bedrock id, provider prefix,
OpenRouter `anthropic/` prefix and effort alias are stripped and
matched by prefix, so `claude-haiku-5-5`, `claude-haiku-5.5`, their
dated ids and the `bedrock/` profiles all carry the Haiku 5.5 rule.
An effort alias is keyed by the `alias_of` marker of its resolved
billing entry (`_entry_base_name`) — normally the model a custom
endpoint is sent, unless billing fell back to a name-based entry; a
`bedrock/` alias routed to Bedrock itself is, since 12-26, keyed by
the profile its own name spells (`_sent_to_bedrock`), because Bedrock
is sent that profile regardless of any `alias_of` marker a renamed
`MY_MODELS.json` entry kept.
Claude Sonnet 4.5 has had no long-prompt rule since 2026-12-12:
OpenRouter's `anthropic/claude-sonnet-4.5` listing no longer
publishes the tier above 200,000 tokens that the rule copied ($6
input, $22.50 output), so the catalog entry holds no `prompt_tiers`,
and Amazon Bedrock, the one endpoint OpenRouter serves the model
from, rejects a prompt over 200,000 tokens.  Apart from Haiku 5.5,
every Claude model (Sonnet 4.5 and Sonnet 4.6 among them) bills long
prompts at its standard rates.

The catalog holds standard rates (for `bedrock/` names resolved from
a direct Claude or GPT entry, `_lookup_model_info` scales every
per-1M price by `bedrock_price_factor`: in commercial regions, 1.1x
(`_BEDROCK_GEO_PRICE_FACTOR`) for geographic or in-region profiles
of Claude 4.5+ or OpenAI GPT models and for every profile of GPT
models sold at one rate (`_BEDROCK_OPENAI_ONE_RATE`: `gpt-5.5`,
`gpt-5.4`); in AWS GovCloud (US) (`_bedrock_in_govcloud`: a
`us-gov.` profile, an `arn:aws-us-gov:` ARN, or an in-region id
called in a `us-gov-*` region), 1.2x for Claude
(`_BEDROCK_GOVCLOUD_CLAUDE_FACTOR`) and 1.32x for OpenAI GPT
(`_BEDROCK_GOVCLOUD_OPENAI_FACTOR`: the AWS price list's rate, 1.2x
the commercial in-region one; the model cards print 1.35x).  Both
Bedrock adapters call
`bedrock_rebill_for_region` when building or reusing their client so
a saved `AWS_REGION` change updates pricing for in-region ids, and
unlisted `bedrock/<id>-<level>` effort aliases resolve to their base
entry via `_unlisted_alias_base` — or, when the base profile is
registered in `MY_MODELS.json` (`_registered_profile`), bill and size
from that registered profile's `MY_MODELS.json` entry rather than the
catalog's list rate, provided an endpoint-bearing profile is also the
route `_strip_thinking_alias` sends the alias to; and, since 12-26, an
effort alias with no usable loaded entry of its own whose usable
`MY_MODELS.json` entry names an `endpoint` and resolves via
`_strip_thinking_alias` to another model but cannot be built on its own
(e.g. lacks prices) is billed and sized via `_priced_alias_target` by
that marked model's `MY_MODELS.json` entry when it is usable, valid
(including `context_length` and prices), and on the same endpoint
(dropping its `thinking` and `openrouter_fallback`) — otherwise, if the
marked entry is missing, unusable, on another endpoint or invalid, the
alias falls back to any matching name-based rate, or remains unknown
and raises `KISSError` on positive token usage or context-length
lookup).  When the response says the call
was served at another rate, the agent multiplies the `calculate_cost`
estimate by the adapter's `cost_multiplier_for_response`; a cost the
provider reports itself is taken as reported.  For OpenAI the factor
is the processing tier in the response's `service_tier` (Flex 0.5x;
Fast, which GPT-5.6 and earlier report as `priority`, 2x with
per-model exceptions, `_OPENAI_FAST_EXCEPTIONS`; Ultrafast 6x, 3x
for `gpt-6.2-*` until March 1, 2027) times the endpoint's uplift
(`openai_compatible_model._openai_endpoint_uplift`): a `base_url` on
one of OpenAI's ten regional data-residency hosts,
`<region>.api.openai.com` (`_OPENAI_REGIONAL_HOSTS`), bills GPT-5.4
and later 10% more, and its FedRAMP host `gov.api.openai.com` every
model 10% more, so a SEA whose `model_config` names such a
`base_url` is charged that rate.  For Anthropic, a refusal before
any output outside `BILLED_REFUSAL_CATEGORIES` (`bio`,
`frontier_llm`, `reasoning_extraction`) returns 0.0
(`anthropic_model.is_unbilled_refusal`, on both the API and Bedrock,
and shared per request by `claude_code_model`); any other direct API
response stacks fast mode (`usage.speed` `fast`, 2x) and US-only
inference (`usage.inference_geo` `us`, 1.1x on Claude 4.6 and
later), which never apply on Bedrock
(`anthropic_model.price_modifier_factor`).  For Gemini it is the
service tier that served the call (`gemini_model._served_tier`, which
checks the unary `x-gemini-service-tier` header, then the streamed
`x-kiss-gemini-stream-service-tier` header attached by
`_note_served_tier` from `_ServiceTierTap` reading
`usageMetadata.serviceTier` off SSE frames, and falls back to
`response.usage_metadata.service_tier` parsed by `google-genai`
3.12.0+, covering gzip streams the tap cannot read and unary bodies
without tier headers), or the `service_tier` the
`model_config` asked for when the response names none (Priority
1.8x, Flex 0.5x; cached input has its own factor on the models of
`gemini_model._TIER_CACHED_INPUT`, where Flex leaves it at the
standard price on the Gemini 2.5 and 3 models and on 3.1 Pro, and
`gemini-3.5-flash-lite` uses its explicit Flex/Priority cached-input
ratios; deprecated ids in `gemini_model._ROUTED_TO` —
`gemini-2.5-pro` -> `gemini-3.8-flash` and `gemini-2.5-flash` ->
`gemini-3.5-flash-lite` — follow their serving model's tier rules).

A `cc/*` entry's catalog price is zero, which is what a turn the
Claude subscription paid for is billed; a turn an API credential
paid for is priced by `ClaudeCodeModel.extract_cost_from_response`.
Who paid is read twice.  At launch (`_cli_env`) the turn is API
spend when the CLI's environment holds `ANTHROPIC_API_KEY` or
`ANTHROPIC_AUTH_TOKEN`, which `claude_code_use_subscription` leaves
out of it.  The credential the CLI then names in its `system` event
(`apiKeySource`, `_note_credential`) replaces that reading, because
Claude's own settings can supply a key the environment never held
(an `apiKeyHelper`, an `env` entry) or blank an inherited one: a
source other than `none` is API spend, with the subscription switch
on too, and `none`, a bearer credential, is the subscription unless
the launch environment held `ANTHROPIC_AUTH_TOKEN`; a stream without
the field keeps the launch reading.  An API-paid turn is priced from
the catalog under the API model the stream names (`cc/opus` is an
alias the CLI resolves; a dated snapshot id prices as its undated
entry), each request of the turn under the model that served it
(`_served_model`) with its own long-context tier and its own
fast-mode and US-inference factors (`request_usages`).  A result
whose `modelUsage` names several models (the CLI ran a helper model
beside the main one), or a model the catalog does not know, is
billed the CLI's own `total_cost_usd` when the result carries one.

A `cc/*` turn is laid out so that the prompt cache is read across
tasks and turns (`claude_code_model`).  The system instruction is
split at the last `SYSTEM_CACHE_BREAK` (`_shared_and_task_instruction`):
the parts every task shares (the base prompt, the `## Available Tools`
catalog `_system_with_tools`, and `AGENTS.md` plus the continuation
contract when the `order` lever is on) become the CLI's system prompt,
which the CLI caches as one block, and the per-task part (work dir,
PID, and `# Task Settings` — plus `AGENTS.md` when `order` is off)
opens the user message as a `<system-reminder>` block (`_cli_input`); an
instruction without the marker, or with nothing in front of it, is all
system prompt.  The transcript follows as one text block per turn of the
agent loop (`model._dialogue_blocks`: a block starts at each
assistant message and takes the tool results after it), the task of
a tool loop sent as its first block, `[User]: ...`, from the first
turn on.  A later turn sends the earlier blocks again and one more,
so the API reads them from the cache; a block that another follows
is sent without its trailing whitespace, which opens the next one,
since the API reads a prompt's last text block that way.  The CLI's
environment carries `-mid_conv_system` in front of whatever
`CLAUDE_CODE_MODEL_CAPABILITIES` already holds (`_cli_env`): without
that capability the CLI's one conversation cache breakpoint is on
the last transcript block instead of on a system message the CLI
appends after it, and an entry the user set in that variable, coming
later, takes precedence over it.

An `openrouter/*` entry holds the prices of the model's record in
OpenRouter's `/api/v1/models` listing, with two exceptions.  The
first is `update_models.prefer_standard_endpoint_prices`.  The
listing shows
the price of one of the model's endpoints, and for a closed-weight
model (a record whose `hugging_face_id` is null or empty; a `~` alias
through its `alias_target`) that can be a regional endpoint's
(`azure/us`, `amazon-bedrock/us-east-1`, `google-vertex/us`: the list
price plus a surcharge), which a request to `https://openrouter.ai` is
not routed to while a standard-priced endpoint exists.  So the updater
reads such a model's `/api/v1/models/<id>/endpoints` and, when the
headline is the price of its cheapest serving standard-tier endpoint
(`status` 0, a null `service_tier`, a prompt price above zero) plus a
premium of at most 50% (`_MAX_REGIONAL_SURCHARGE`), takes that
endpoint's whole price sheet instead: base, cache, image, audio and
long-prompt tiers.  An open-weight model, a free or per-request-priced
one and a `:variant` id keep the headline, and so does every model
from the first endpoint listing that cannot be read; a model whose
listing answers HTTP 404 keeps its headline alone, with a line saying
so, and the lookups go on.  The second
exception is a cap (`update_models._cap_cache_reads_at_input`): a
cache-read price that a price sheet, the headline's or an endpoint's,
puts above the input price it applies with is lowered to that input
price, in the base sheet and in every long-prompt tier, so a cache
hit never costs more than a fresh input token; a negative input
price (a router priced per request) is no price to cap at and is
left alone.  For an
`openrouter/*` call these catalog prices are what the model picker
shows and the estimate used when a response reports no cost; the cost
recorded for a call is the one OpenRouter reports for it
(`usage.cost`, plus `usage.cost_details.upstream_inference_cost` when
`usage.is_byok` is true: `model.openrouter_reported_cost`, the one
reading behind the chat adapter's `extract_cost_from_response`,
`DecisionsModel.extract_cost_from_response` for `decide` calls and,
since 2026-12-27, `OpenAICompatibleBase._credit_generation_record` for
cut OpenRouter streams, which maps `total_cost` to `usage.cost`,
`is_byok` to `usage.is_byok` and `upstream_inference_cost` to
`usage.cost_details.upstream_inference_cost`; each figure, and their
sum, counts only as a finite, non-negative number, `model._usd_amount`,
since a `NaN` would make every later budget comparison false and a
negative one refund the run).  In the catalog updater, since 2026-12-27
`update_models._add_bedrock_candidates` keeps both prices of an
existing `bedrock/` entry with a positive input price of its own (not a
`priced as` estimate) when its direct twin still has a nonpositive
input price, while still using that twin for context and flags;
`_bedrock_twin_entry` still returns that unpriced direct twin and falls
back to `_lookup_openrouter_pricing` only when no direct key exists.

`$KISS_HOME/MY_MODELS.json` is the custom-model registry the
settings panel's Add / Edit / Delete buttons maintain
(`model_info.save_custom_model`, `delete_custom_model`); an entry is
keyed by model name and holds the endpoint fields the panel edits
(`endpoint`, `api_key`, `headers`, each dropped when blank) plus the
loader-required `context_length`, `input_price_per_1M` and
`output_price_per_1M` (an entry missing one, or whose context length
or any price is not a finite, non-negative number — a string, a
boolean, a negative value, `NaN`, `1e309`, an integer beyond the
float range or a positive figure outside `1e-12` to `1e12`, which
would bill a negative or `NaN` cost or overflow
the cache-price derivation — is skipped with a warning at load,
`_require_number`; the panel never writes such a value, so this
guards hand-edited files).  A brand-new entry is seeded
(`_seed_new_custom_entry`) from the catalog model its name resolves
to — the exact name, a harbor-prefixed form such as
`openai/gpt-6.1-sol`, or a `bedrock/<id>` profile of a `claude-*` or
`gpt-*` entry, the one rule of `_lookup_model_info` — copying that model's
context length, its `thinking` level (without it the row would stop
requesting the model's reasoning effort after the next start), its
capability flags (`fc`, `emb`, `gen`, `dec`: a dropped flag would turn
a decisions-only or embedding model into a generation one), its
`use_responses_api` transport flag (dropped, the entry and, through
`_sync_alias_transport_flags`, its aliases would lose the Responses
transport), its `fallback` and `openrouter_fallback`, its `extended_thinking` and
`adaptive_thinking` overrides, and
every per-million price field
(`_PER_1M_PRICE_FIELDS`: input, output, cache read, cache write, 1-hour
cache write, audio input, audio output, image output) and its
`prompt_tiers`, if any (a Bedrock profile's prices, tiers included,
are scaled by `bedrock_price_factor`), so the entry
that replaces the catalog one at the next load bills every token
kind as the catalog did; a name no catalog model matches gets the
generic defaults (128,000 context, $0 prices,
`_CUSTOM_MODEL_DEFAULTS`).  An edit merges into the existing entry,
so hand-written keys such as `thinking` or real prices survive an
endpoint change; a name not yet in the loaded catalog is looked up
in the file as it is now, so a model saved in the panel is priced by
the running daemon without a restart.  A custom model loaded at
start is checked against the file as well (`_loaded_model_info`): it
is unknown again once the file drops its name, unless
`_lookup_model_info` still resolves the name another way (a prefixed
form of a known model, or an effort alias of one: a deleted
`<name>-xhigh` is the alias of `<name>` again) — the loaded table kept
a deleted model selectable until the next start, and a task then ran
it against the vendor its name routes to — and it is the file's
entry once that is no longer the one it was loaded from (an edit, or
a delete and a rename onto the name), where the loaded entry paired
the new model's endpoint with the old one's prices; a model object
already built keeps the entry it was built with, and a registry edit
of a bundled name still changes its catalog entry (prices, context
length, flags) at the next start only, while its endpoint, key and
headers are read from the file for each task
(`custom_model_config`).  The model picker shows the prices found by
that same rule since 12-20: `AgentServer._offered_models` fills the
`inp` and `out` of the row of a loaded name from
`model_info.get_model_prices`, as it did those of the custom
endpoints' rows, the base
input and output rates per 1M tokens of the entry `calculate_cost`
bills the name by ($0 for a name without pricing), where it read the
entry loaded at start until then, so the row of a custom model edited
since the start kept the prices it was loaded with while its runs
were billed at the new ones (a `cc/` or `codex/` row whose turns an
API key would pay for carries the prices of that API model instead,
or the label `API price` where the catalog does not hold it,
`_api_billed_cli_prices`).  `renderModelItem` in `media/main.js`
formats those per-1M rates with `fmtCost` (four decimals for positive
prices below `$0.005`, `<$0.0001` below `$0.00005`, two decimals from
half a cent up) rather than `toFixed(2)` so low-cost models do not
render as `$0.00 / $0.00`; for Claude Opus 5.6 and Sonnet 5.6,
`model_info.py` derives the 5%-of-input cache-read rate from
`input_price_per_1M` at runtime (`_ANTHROPIC_CACHE_READ_MULTIPLIERS`
and `_apply_cache_pricing`, matching 5.5) rather than storing it on
the direct entries in `MODEL_INFO.json`, while `MODEL_INFO.json`
prices `gemini-4-helium` and its effort variants at `$1.50` /
`$7.50` per 1M tokens.  An entry
named after a
generated effort alias (`gpt-5.6-sol-xhigh` given its own endpoint)
keeps the catalog's `alias_of` marker when it loads, since the panel
writes none, and the alias's `thinking` level unless the entry
carries its own, so its requests still go
out under the base id (`_strip_thinking_alias`) at the alias's effort
while its own context length and prices stay in force (a catalog
entry of that name which is not a mapping, a hand-edited list or
string, contributes nothing and does not stop the user entry from
loading); a `-xhigh` name that is an entry of its
own, with no marker (the file is read live, so a router model such as
`s10s-scout-xhigh` added after start-up counts), is kept whole, since
that is the name its endpoint expects, and one whose entry carries the
marker goes out as the base the marker names, as an alias of any other
level does (a custom alias renamed in the panel still names the model
its endpoint knows); `-xhigh` simply comes off only a name that has no
entry.  A custom
entry may keep a
harbor-style provider prefix in its name: the model factory strips a
redundant `openai/`, `anthropic/` or `google/` prefix only when the
bare name is a known model or the full name is not, so
`openai/gpt-5-custom` registered in `MY_MODELS.json` is routed and
priced under that full name rather than as an unknown
`gpt-5-custom`; and an entry registered under such a prefixed name
WITH an endpoint (`openai/gpt-6-astra` for a gateway that uses that
id) keeps its full name whenever the call routes to an endpoint,
even though the bare `gpt-6-astra` is a bundled model: the gateway
receives the id it was registered under and the entry's own prices
bill the call, hot-added or loaded (`_is_registered_endpoint_model`,
`_lookup_model_info`).  A generated `-{level}` thinking alias of a
registered endpoint model (`gpt-6-astra-high` when only
`gpt-6-astra` is registered) runs against the base's endpoint, key
and headers (`custom_model_config` resolves the alias to its base
unless the alias has an entry of its own), since the loader mirrors
the base's prices onto the alias.


## Complete working example

Below is a self-contained SEA that gives the LLM tools for
managing a SQLite task database.  Its `tools()` adds the database
tools to the built-in toolset, so the LLM can also use `Bash`, `Read`,
`Write`, etc. alongside them.

It defines no `prompt(task)` and its `settings()` names no `model`,
so the caller's prompt reaches the LLM and the caller's model (the
tab's pick, else the default model of the chat's project, else the
daemon's configured default) is used.

```python
# task_manager/task_manager_sea.py
"""SEA for managing a SQLite task database.

Gives the LLM three tools — add_task, list_tasks, complete_task — and
a system prompt explaining how to use them.  The agent runs with the
full KISS Sorcar toolset so it can also read files, run commands, etc.
"""

import contextlib
import json
import sqlite3
import threading
from collections.abc import Iterator
from typing import Any

from kiss.agents.seas.base.base_sea import BaseSea
from kiss.core.config import kiss_home


# --- Database setup ---
# Guarded with CREATE IF NOT EXISTS: the file is re-executed from
# source on every run.

_DB_PATH = kiss_home() / "task_manager.db"
_lock = threading.Lock()


@contextlib.contextmanager
def _get_db() -> Iterator[sqlite3.Connection]:
    """Yield a connection to the task database, creating it if needed.

    The block's changes are committed when it succeeds and rolled back
    when it raises (a locked database), and the connection is closed
    either way: a failed call leaves no write transaction open to lock
    out the next one.
    """
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(_DB_PATH)) as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                done INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)
        yield conn


# --- Tool functions ---

def add_task(title: str) -> str:
    """Add a new task to the database.

    Args:
        title: Short description of the task.
    """
    with _lock, _get_db() as conn:
        conn.execute("INSERT INTO tasks (title) VALUES (?)", (title,))
        task_id = conn.execute(
            "SELECT last_insert_rowid()"
        ).fetchone()[0]
    return json.dumps({"added": {"id": task_id, "title": title}})


def list_tasks(include_done: bool = False) -> str:
    """List tasks from the database.

    Args:
        include_done: If True, include completed tasks.
    """
    with _lock, _get_db() as conn:
        if include_done:
            rows = conn.execute(
                "SELECT id, title, done, created_at FROM tasks "
                "ORDER BY created_at"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, title, done, created_at FROM tasks "
                "WHERE done = 0 ORDER BY created_at"
            ).fetchall()
    tasks = [
        {"id": r[0], "title": r[1], "done": bool(r[2]),
         "created_at": r[3]}
        for r in rows
    ]
    return json.dumps({"tasks": tasks, "count": len(tasks)})


def complete_task(task_id: int) -> str:
    """Mark a task as completed.

    Args:
        task_id: The numeric ID of the task to complete.
    """
    with _lock, _get_db() as conn:
        cursor = conn.execute(
            "UPDATE tasks SET done = 1 WHERE id = ? AND done = 0",
            (task_id,),
        )
        updated = cursor.rowcount
    if updated:
        return json.dumps({"completed": task_id})
    return json.dumps({"error": f"Task {task_id} not found or already done"})


# --- The SEA ---
# No prompt(task) method — the caller's prompt is used as-is.
# No "model" key — the caller's model is used.

class TaskManagerSea(BaseSea):
    def description(self) -> str:
        """Return the one-sentence help text shown by ``/task_manager help``."""
        return (
            "Manages a personal SQLite task list (add, list, complete) through three "
            "tools; use it as `/task_manager <request>` or pass its path as "
            "sea_path."
        )

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        return settings | {"max_budget": 1.0}

    def system_prompt(self, system_prompt: str) -> str:
        return (
            "You manage a personal task list stored in a SQLite database.  "
            "Use the add_task, list_tasks, and complete_task tools to "
            "manipulate the database.  Always call list_tasks after "
            "modifications so the user sees the updated state.  "
            "You also have the standard KISS Sorcar tools (Bash, Read, "
            "Write, etc.) if you need them."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """The database tools, added to the built-in toolset."""
        return tools + [add_task, list_tasks, complete_task]
```

Launch it:

```python
from kiss.server import sorcar

# First run — add some tasks (the prompt reaches the LLM directly)
result = sorcar.run(
    "Add three tasks: buy groceries, review PR #42, write tests",
    sea_path="task_manager/task_manager_sea.py",
)
print(result.text)
print(f"Cost: ${result.cost:.4f}, Steps: {result.steps}")

# Follow-up in the same chat — the agent remembers context
result2 = sorcar.run(
    "Complete 'buy groceries' and show me remaining tasks",
    chat_id=result.chat_id,
    sea_path="task_manager/task_manager_sea.py",
)
print(result2.text)
```


## Reference: `sorcar.run()` signature

```text
def run(
    prompt: str,
    *,
    work_dir: str = "",
    scope_work_dir: str = "",
    parent_task_id: str = "",
    parent_tab_id: str = "",
    parent_reviewer: bool = False,
    side_channel: bool = False,
    cron_job: bool | None = None,
    user_initiated: bool = False,
    model: str = "",
    chat_id: str = "",
    system_prompt: str = "",
    sea_path: str = "",
    max_budget: float | None = None,
    model_config: dict[str, Any] | None = None,
    use_web_tools: bool | None = None,
    auto_classify: bool | None = None,
    use_memory: bool | None = None,
    compaction: bool | None = None,
    is_parallel: bool = True,
    add_to_system_prompt: str = "",
    add_to_prompt: str = "",
    tool_profile: str = "",
    docker_image: str = "",
    inherit_tools: bool = False,
    isolated_repos: dict[str, str] | None = None,
    workspace: str = "",
    provenance: dict[str, str] | None = None,
    timeout: float | None = 3600.0,
    stop_on_timeout: bool = False,
    record_timeout: float | None = None,
    endpoint_file: str | Path | None = None,
    cancel: threading.Event | None = None,
    running: threading.Event | None = None,
    machine: str = "",
    machine_id: str = "",
    sea_command: str = "",
    attachments: list[dict[str, str]] | None = None,
    budget_cap: float | None = None,
    model_owns_endpoint: bool | None = None,
    reconnect_seconds: float = 300.0,
) -> TaskResult
```

```python
@dataclass(frozen=True)
class TaskResult:
    text: str         # human-readable result summary
    success: bool     # whether the agent reported success
    cost: float       # budget consumed in USD
    tokens: int       # total LLM tokens consumed
    steps: int        # total agent steps taken
    chat_id: str = ""  # daemon chat session id (for continuation)
    task_id: str = ""  # persisted task_history row id
    settings: dict[str, Any] = field(default_factory=dict)  # the run's task_settings event payload
    reconnects: int = 0  # daemon connections lost mid-run and re-established
    tasks: tuple[TaskResult, ...] = ()  # the run's tasks one by one (several <task> blocks)
```

`settings` is the run's `task_settings` event (its effective model,
work directory, budget, SEA, kind, tool profile, timeout, inherited
and overridden values; `kiss.agents.sorcar.run_config`; the last one
when the task's budget was changed while it ran, `setTaskBudget`;
since 12-15 also `router`, the model-picker SEA the run's model named,
when it named one: `model` is then the real model the run started on),
empty when the run ended before the daemon emitted it.

`tasks` holds one `TaskResult` per task of the run whose spend the
daemon reported under its own row (the `<task>` blocks of a prompt run
one after the other, each with its own row, model and spend): that
task's `task_id`, `settings`, `cost`, `tokens` and `steps`. When
`tasks` is not empty, the result's own `cost`, `tokens` and `steps`
are the sum of its entries; the task the run was cut in before its
first report is listed too, with no spend. `tasks` is empty when no
report named a row: the result then carries the totals of the reports
that named none. `run_agent(machine=...)` records each entry for its
caller (the result itself when there is none), so a charge a remote
task receives after the run (an `/ask` answer, a task update) reaches
the caller once and the Spend app files each task's spend under its
own model.

`budget_cap` is the bound a `run_agent` dispatch puts on the run's
budget — the caller's unreserved remainder and no more than the job's
reservation (`agent_dispatch.budget_cap_of`; wire field `budgetCap`,
sent only when not `None`); the daemon lowers the effective
`maxBudget` to it after the SEA's settings apply.

`model_owns_endpoint` is a `run_agent` dispatch's record of whose
endpoint the inherited `model_config` names, the model's own
`MY_MODELS.json` one or the run's (wire field `modelOwnsEndpoint`,
sent only when not `None`); the daemon takes it for the configuration
as sent, and reads its own registry otherwise.

`machine_id` is the key, or the address, of the machine the caller
means by `machine` (wire field `machineId`, sent only when not
empty; `run_agent` fills it in, `agent_dispatch.plan_run_agent`).
A machine is named, and a name can be given to another machine
between the moment the caller read it and the moment the daemon
binds the run's tab to it: the daemon then refuses the run (`<name>
names another machine than when the task was sent`) rather than
start it on a machine the caller did not choose.

What `run()` raises (all in `kiss.agents.sorcar.daemon_client`):
`ValueError` for an empty prompt or a `sea_path` that is not a
supported SEA file (`.py`, `.pyc`, or compatible native extension in
`sea_files.SEA_SUFFIXES`) or has no existing file or
`sea_files.installed_sea` build; `ConnectionError` when no daemon answers at the
endpoint or the `run` cannot be sent (no task was started), and its
subclass `ConnectionLostError` when the daemon drops the connection
after the `run` went out and before the task started, or while a
stop awaits its confirmation, or when a connection lost mid-run is
not re-established within `reconnect_seconds` (or the daemon, once
back, reports the task neither running nor finished), when it loses
its own connection to the registered `machine` running the task (a
terminal status marked `lost`) or when a stop cannot be written on
the broken connection even after one reconnect — the task may still
be running and spending.  A connection the daemon drops while the
task runs (after its `status running=true`, no stop pending) is
re-established with backoff — at once, then 1 s, 2 s, 4 s, ... up to
30 s between attempts (`_RECONNECT_FIRST_BACKOFF_SECONDS`,
`_RECONNECT_MAX_BACKOFF_SECONDS`) — for the `reconnect_seconds`
window (300 s by default): the client re-attaches to its tab with a
`resumeSession` flagged `recovery: true` — a transport recovery, not
a user asking for the tab, so the daemon restores this connection's
subscription and transcript but a tab a client closed while the run
went on stays closed on every surface — naming the run by its task
id or, before the first stamped event gave it one, by the
client-minted run token the `run` carried as `taskId`
(`client_run_token`), so the daemon replays this run and not the
chat's latest row; the daemon replays the tab's events, so a
`result` or terminal status published meanwhile is still delivered
and the wait goes on (`TaskResult.reconnects` counts the reconnects;
the replayed transcript restarts the spend totals, so nothing is
counted twice).  The replay ends with a `replayDone` marker that
says whether the daemon attached the tab to the run, still running
(`attached`): a run it found over reported all it did in the
transcripts replayed, so the result and the totals go back to the
run's own report and the tab's live events since the reconnect count
for nothing, a status among them included (`_Inbox.absorb_live`,
`replay_done`) — they are those of a run another client started in
the tab meanwhile, whose result and spend would pass for this run's
and whose `running=true` would keep this client waiting for its end.  A web
app closing the run's `api-…` tab while the
task runs hides it (the tab leaves every surface) but does not end
it: the daemon keeps the task's subscription of the tab for the local
client that addressed it (`AgentServer._headless_client_task`,
`WebPrinter.local_client_addressed`), marked headless so its
copies reach no web app and the tab counts as no viewer, and the
client still receives the `result`; a recovery re-attach leaves that
tab closed as it was left.  The window opens at the first drop and closes once
the run is replayed; `timeout` keeps running through it: a timeout
that expires while the client is still trying ends the wait on time,
as it would on a live connection (the attempts stop; with
`stop_on_timeout` the stop is still sent after one reconnect of its
own, within the same window); a run the daemon has not named yet (no
chat or task id announced) is not resumed, and `reconnect_seconds=0`
raises `ConnectionLostError` at the first close as before;
`TimeoutError` when the task outlives
`timeout` (the client disconnects and the task keeps running; its
tab is closed, `closeTab`, which names the run by its token as the
`stop` does, so the daemon keeps the tab once a newer run was started
in it, only once the task is known to be over —
its terminal `status` arrived (the run returned or its stop was
confirmed; a `result` alone is no proof, since the daemon broadcasts
it before the task thread persists and cleans up, and a session
handoff's `finish(success=False, is_continue=True)` result is
answered by the executor with the next session while the task goes
on, so the client keeps waiting) or the run was refused
(`daemon_client._run_ended`) — so a task that may still run keeps
its tab on every surface until a client closes it, while a sub-agent
run's tab is closed on every exit since no surface shows it), or, with
`stop_on_timeout`, its subclasses `StoppedOnTimeoutError` (the daemon
confirmed the stop; `.result` carries the stopped task's spend) and
`StopUnconfirmedTimeoutError` (the stop was sent but never confirmed
within the 20 s grace, so the task may still be running; `.result`
carries what it reported so far); and `RunRefusedError` when the
daemon turns the `run` down with an `error` event of `code:
"prompt_refused"` (a self-update being installed is the case an API
client can hit, `An update is being installed; wait for the daemon
to restart.`, and `A restart is under way; wait for the daemon to
restart.` answers a run that reaches admission,
whenever it was sent, before the deadline up to which the daemon
admits no task for a restart that comes next
(`AgentServer._restart_hold_until`: a "Reset Server" sets it 30 s
ahead, and each idle answer to an
`activeTasksQuery` with a positive `holdSeconds`, 15 from
`install.sh`, moves it to that many seconds after the answer,
at most `web_server._MAX_RESTART_HOLD_S`, 30 s, and never ahead of
where it is); so is `Cannot start task: the tab limit is
reached.`, a run whose tab the tab registry would not register
because `tab_registry._MAX_TABS`, 512, of the owner's are open, the admitted task
unregistered again before it starts): nothing ran or was spent, so the wait ends at once
with the daemon's reason instead of lasting the whole `timeout`;
and `CancelledError` when the caller sets the `cancel` event: the
client sends the `stop` and waits for the task's terminal status
within the same 20 s grace, `.confirmed` tells whether it arrived
and `.result` carries the spend reported so far (no second `stop`
is cascaded for it, nor for the timeout and refusal errors above; a
`cancel` set while the client sleeps out a reconnect back-off ends
the pause at once, `_wait_interruptible`, and the stop goes through
the stop path's own reconnect).  Whatever the error, the sub-task's
`task_history` row id is recorded on the job as `AgentJob.task_id`
(`agent_dispatch._attribute_dispatch_usage`), so a stop the daemon
never confirmed or a lost connection still names the task that may
be running (a cron prompt job, which runs its prompt as a `run_agent`
job it drives itself — `plan_run_agent`, `new_agent_job`,
`launch_agent_job`, `join_agent_job`, not the tool's text, which
never carries the id of a run that ended with an error — with the
job's model and no budget of its own, so on the default budget of
Settings and, for a job that names no model, on the default model,
and on the system prompt the pre-run classifier chooses as for a
chat task, to which the job's SEA, `cron_prompt_sea.py`, only appends
the rules of a scheduled run (`CRON_RUN_RULES`; a prompt that is a
slash command, `/recommendations now` or a bare one whose SEA has a
default task, runs that command's SEA instead, with the settings and
the system prompt that SEA gives itself, as `/remember` its own
prompt and a $1 budget, a model the job names winning over the SEA's
unless the SEA locks another, which fails the run; an `in_chat` job
is no `run_agent` job: `_run_in_chat_job` submits its prompt as it is
to the daemon as a chat task, `daemon_client.run`, with the job's
model and no time limit), and which waits for that run without a
bound, stopping it
(`kill_agent_job`) only when the wait is interrupted, since a prompt
job has no time limit (the plan's `timeout` is set to `None`, so none
is recorded for the run), raises that id as
`cron_agent.UnresolvedRunError.task_id` for a stop never confirmed
and for a lost connection alike, keeps it on the stored job as
`running_task_id` even when the job was edited while it ran, and is
not launched again by a tick or a "run now" while that row is
unfinished, `_claimed_task_id`; a tick or a "run now" asked once the
scheduler's host has begun stopping, `_host_stopping`, until a daemon
host's event loop closes, is refused too — `job '<id>' is not started:
the scheduler's host is shutting down` — and a refused tick leaves the
occurrence due).
Every other abort of the wait — above all the `KeyboardInterrupt`
injected when the calling task is stopped inside a `run_agent`
dispatch — also sends the daemon a `stop` for the dispatched task's
tab, and the exception carries a `task_result` attribute with the
spend reported so far, so the caller can still charge it.

Every abort of the wait after the connection was made, these and the
errors above alike, also carries a `lost_run` attribute
(`daemon_client.LostRun`: the run's tab, what it had reported, the
sums charged for each of its tasks and the daemon's endpoint file),
by which `daemon_client.outcome_of(lost_run, timeout=10.0)` asks the
daemon later how the run ended: one recovery `resumeSession` on a
connection of its own, read up to its `replayDone` and closed.  It
returns the run's `TaskResult`, the totals of every row of the run,
a `<task>` block that ran after the wait ended included, when the
daemon attached the tab to no running task and the run has a result,
seen live before the wait ended or in the rows replayed;
and `None` while that is not known: the run is still going, no
result of it was seen live or is replayed (a daemon that knows
nothing of the run, or died in it, replays none), the replay could
not be read or no answer came within
`timeout`.  `run_agent` asks this way after a sub-task of this daemon
whose dispatch left it running (`agent_dispatch.settle_lost_jobs`: a
job at most every 5 s, `_SETTLE_PAUSE_SECONDS`, and it stays as it
was until the answer is a result; the question, the charge and the
record of the result run on a thread of their own,
`_ask_and_settle_on_a_thread`, so a Stop of the calling task ends
its wait for them, not the settling half-way; one that ran on
another `machine=` is not asked after).

`cost` is the exact
figure the daemon's final `result` event carries as `cost_usd` next
to its four-decimal `cost` display string (`kiss.core.printer.event_cost`;
a later `usage_info` event, say a side channel's spend or a side
call's that lands after the row was saved — a `decide` reply that
returns after the task ended is charged to the finished row of the
run it was made for, `SorcarAgent._charge_side_call_usage` —
updates the totals, and a delta the daemon
has already banked on a waiting ancestor, `ancestor_charged`, is not
folded in twice — a keyed charge's delta once per `charge_key`
(`daemon_client._net_totals`), since a keyed charge that a Stop cut
between its commit and its publication is published again by its
retry, which finds the row's receipt and charges nothing more but
re-sends the totals the rows' latest usage events still miss
(`persistence._unpublished_keyed_charge`); a remote sub-agent's late spend reported while the
caller's row ran but no live agent held it — a bridge-owned run is
unregistered before its final save, a run outside the daemon is never
registered — is banked on the caller's ledger at that final save,
`ChatSorcarAgent._bank_pending_remote_charges`, as the live path
`task_update._bank_remote_charge` banks one, each charge counted once
by its key, and the final totals are then persisted as the row's
latest `usage_info` event before the row is finished); the daemon persists the task's final cost unrounded
as well, so a parent row sums its children's exact spend.  The same
write records `model_costs`, the task's own `llm_call` events summed
per model as `{"model": [cost, tokens]}`
(`persistence._own_model_costs`; a model call made for the task
outside its agent loop — the commit
message, a `talk` synthesis, a `decide` call, a `/gepa` reflection or
a `/skillopt` analyst call (charged as a side call of the task like
`decide`, `side_call_binding` and `_attribute_side_call_usage`, filed
under the reflection or optimizer model and counted as no step), the pre-run classifier
(its `decide` call on the decisions model, or the LLM fallback on the
run's model: `ClassifierRun.charges`, filed per model when the fold
banks the spend, `SorcarAgent._file_classifier_charges`, idempotent
by key so a fold retried after a Stop records each once), a vision
bridge description made for a model that cannot see (billed into the
totals by `KISSAgent._bill_helper_usage` and filed under the vision
model through the run's `helper_charge_hook`,
`SorcarAgent._file_helper_charge`; one that ends after the session
billed for the last time, `KISSAgent._settle_helper_usage`, its
handler left behind by a forced Stop, is charged once per key as a
side call that returns late and filed under the vision model too,
the run's `late_helper_charge_hook`,
`SorcarAgent._charge_late_helper_call`) — emits no `llm_call`; since
2026-12-27, the recovered cost of a cut OpenRouter stream
(`OpenAICompatibleBase._credit_generation_record`, keyed by the
generation id and filed under the run's model through
`helper_charge_hook` or `late_helper_charge_hook`) likewise emits no
new `llm_call`, and the `gate_stage` record with `stage` `charge` that
each such charge leaves, `persistence._record_model_charge` with its
`model`, `cost_usd` and `tokens`, is summed under that model the same
way (a
record with a cost, and one that cost nothing but used tokens, as a
free `llm_call` counts; one with neither moves nothing); a
row already finished when the charge lands has its split refreshed
then, and a row the orphan sweep finishes for a process that died
mid-run, `persistence._backfill_orphan_progress`, gets the same
record from its persisted events, its `steps`/`tokens`/`cost` raised
(each column monotonically, never lowered) to the per-column maximum
over every parseable `usage_info` publication plus the remote charges
it does not hold: a text-less ledger publication (the
bank of a side channel, a side call or a sub-agent's fold, the
run's closing event, a late charge's), whose structured fields are
the task's totals after the bank, or a per-step one whose text
carries `Steps:` (`persistence._recovered_progress_from_events`
skips the live monitor's cross-task usage events, foreign-format and
malformed ones, and the unstamped totals a finished row republishes
after a late charge, told by their timestamp against the row's
`swept_tasks.finished_ts`, and taking the maximum across all
publications makes the result independent of event arrival order when
deferred journals replay behind newer rows; its end time is the newest
persisted event of any type, and the same rebuild runs again whenever
a journal replay brings more of the row's events,
`persistence._recover_usage`) — a bank publication, stamped `banked` with the ledger,
holds the remote charges banked up to that stamp,
`_charges_held_by_usage_event` (an unstamped one from the
intermediate, unreleased build before the stamp is read
conservatively from its totals and can lose a cost-only charge once,
which the recovery logs), the remaining remote charges added on top —
and its `cost`, `tokens` and `steps` then raised to at least what its
records show (`_floor_orphan_costs_at_records`): for the cost and the
tokens its own `llm_call` and charge records plus its sub-agents'
spend, a local sub-agent's row and a remote one's folded
`remote_subtasks` record, and for the steps its sub-agents' steps
plus the highest step number its own `llm_call` records carry (a
lower bound of its own steps: a keep-alive ping repeats its step's
number and a continuation session counts from one again), the rows
floored deepest first so a parent counts the floored totals of a
sub-agent recovered with it, the floor never lowering a column (it covers a
terminal `s10s -t` run that printed no usage event and the local
sub-agents that died with the process; a record replayed from the
event journal after the sweep floors the swept row and its swept
ancestors again, `_refloor_killed_chain`, tracked in `swept_tasks`
whatever result text they carry), so the Spend app
files a run that switched models with `set_model` under each model it
actually called rather than under its launch model
(`persistence._split_own_share`: spend no call accounts for stays
with the row's model, calls that add up to more than the row's own
share are scaled down to fit, and a row without the record is
credited to its model, as is one whose recorded amounts add up to no
finite number, the proportions of such a record being lost); the
launch model's provider prefix
(`anthropic/claude-sonnet-4-6`) is stripped there so its spend and
task count merge with the bare name the `llm_call` events carry.
The `cost`, `tokens` and `steps` of every row the report reads, a
sub-agent's row and a `remote_subtasks` record included, are taken
as numbers whatever the columns hold (`persistence._spend_rows`,
`_safe_float`, `_safe_int`): SQLite types its columns dynamically,
so a foreign tool can store text there, and a value that does not
convert to a number counts as 0 (the model is read as text the same
way, `_safe_str`: a BLOB is decoded and an empty one filed as
`unknown`, as empty text is), where one such row raised out of the
whole Spend report, and out of the usage a machine answers for a parent's
sub-agents (`getTaskUsage`, `_task_usage`, the same snapshot),
which the daemon then never answered.  The Spend app sums both
the live `history.db` and the 30-day archive `history.old.db`
(`persistence._from_archive`, caching unfiltered single-user archive
sums per `(history_archive.stamp(), db, PRAGMA main.data_version)`).

A reopened chat shows the row's totals where the task's persisted
events fall short of them (`json_printer.with_synthesized_events`,
which every replay and share reply goes through).  A stream with
neither a `usage_info` nor a `result` event gets a trailing
`usage_info` with the row's totals when the row holds a cost or
tokens.  A finished task whose stream ends on a lower cost, token
count or step count than its row (a killed task whose row the sweep
above raised, a late charge that left no event) gets one too
(`_row_totals_past_shown`): it carries, for each of the three, the
higher of the row's figure and the last one the stream shows, so the
header is raised wherever the row holds more, in tokens or steps
alone too, and is never lowered.  No such comparison is made for a
running task, whose events are still coming, nor for a stream no
event of which carries a cost.


## Tips

- The client-side `prompt` argument must be **non-empty** even when
  the SEA's `prompt(task)` rewrites it; the client validates before
  connecting.
- `settings()` **may name any subset** of the keys, or be left out
  altogether.  Only pin the ones whose defaults you want to change;
  `WorkerSea` covers the common bundle.
- Omit the `model` key to keep the caller's model (the tab's pick,
  else the default model of the chat's project, else the daemon's
  configured default: `TaskRunner._apply_project_defaults`) rather
  than hard-coding one.
- Extra tools come only from the `tools(tools)` method, returning a
  **list of callables**; `tools + [yours]` (the built-in toolset plus
  yours) is the most common pattern, `"tool_profile": "none"` gives
  an exact tool set.
- An editable `.py` source SEA is **re-imported from source** on every
  run (and a `.pyc` SEA reloads from a fresh snapshot), so source edits
  take effect immediately without restarting the daemon; a native
  extension (`.so`/`.pyd`) is cached per path and requires a daemon
  restart when it or one of its imported bases changes.
- `max_budget` and `timeout` must be **finite** numbers, and `timeout`
  **positive**.  `NaN`, `±inf`, an overflowing value, or a `timeout`
  of zero or less raises `SeaError`.
- The file must define **exactly one** subclass of `BaseSea` of its
  own; an imported base class (`from ...sh_sea import ShSea`) does not
  count, a second name for the class (`Main = Sea`) is not a second
  class (`load_sea` keys the candidates by identity), and helper
  classes that do not derive from `BaseSea` are free.  A method is applied only when the class (or a base) defines
  it, so leave out what you do not change rather than returning the
  argument unchanged; never call `super()` in a chained method
  (`settings`, `prompt`, `system_prompt`, `tools`, the three hooks), the
  launcher already ran the base's version (`description()`,
  `register_as_model()` and `on_picked_as_model()` are ordinary Python
  inheritance, where `super()` is fine).  Module-level constants
  (`SYSTEM_PROMPT`, `DISPATCH_TIMEOUT_SECONDS`) and functions are
  ordinary Python: the daemon reads only the class.
- The SEA and its tools run **in the daemon process**
  with the daemon user's privileges and environment.  Any libraries
  your code imports must be installed in the daemon's Python
  environment.  A tool that runs on the task's worker thread can call
  `kiss.server.agent_state.current_agent()` to get the running agent
  (its `work_dir`, model and usage counters); it returns `None` on any
  other thread.  Seven bundled SEAs call it themselves, among them
  `seas/gepa/gepa_sea.py`, `seas/skillopt/skillopt_sea.py`,
  `seas/timeline/timeline_sea.py` and
  `seas/vulnaudit/vulnaudit_sea.py`, and the two autorouters through
  the helper they share, `seas/tier_routing.py`.
- Put the SEA in a folder named after the command, `xxx/xxx_sea.py`
  (or a compiled `xxx_sea<ext>` matching `sea_files.SEA_SUFFIXES`,
  discovered by `sea_commands.sea_script_in` via
  `sea_files.installed_sea`),
  and list that folder's parent in `$KISS_HOME/SEAS.md` (one folder per
  line; blank lines and `#` comments are ignored) to expose it as the
  chat command `/xxx`; `/xxx some text` runs the SEA on "some text"
  directly in the tab's run, and `/xxx help` prints its
  `description()` without running it.  The same name also works as
  `run_agent(agent="xxx", ...)`.  The command is the folder name, so it must match
  `[A-Za-z0-9_-]+`; a loose `xxx_sea.py` placed directly in a listed
  folder is not a command.  Bundled
  `src/kiss/agents/third_party_agents/<name>/<name>_sea.py` scripts take
  precedence over `SEAS.md` folders, later `SEAS.md` lines beat
  earlier ones, the bundled Sorcar-extending SEAs in
  `src/kiss/agents/seas/` come next, so a `SEAS.md` folder can shadow
  them, and the built-in `cron` (`sea_commands.BUILTIN_COMMANDS`) has
  the lowest precedence of all.  The daemon rebuilds the registry
  every two seconds (`sea_commands._WATCHER_POLL_SECONDS`) and on a
  lookup miss (`get_command`), so a new folder is a command within
  two seconds.  The first rescan is the first step of the watcher's
  poller thread (`_watcher_loop`, thread `kiss-sea-registry-watcher`),
  not of `start_registry_watcher`, which scans nothing: the daemon
  calls it on its event loop once its listeners are up
  (`RemoteAccessServer._start_sea_command_watcher`), and a rescan
  parses every SEA script it finds, so made there it kept every
  client that had connected by then without an answer for as long as
  it took, seconds on a busy machine and more than a handshake waits.
  A lookup that comes before the first rescan is published fills the
  registry itself (`list_commands` and `registered_entries` rebuild
  an empty registry), and a poller's rescan that ends after the
  poller was stopped (`stop_registry_watcher`, which waits 5 s for it
  at most) is not published, since whoever stopped it may have gone
  on to another registry (`_swap_registry`).  A rescan reads the
  folders under no lock, so one stuck
  on a slow folder delays no other, and every rescan is numbered when
  it starts and published only if no later-started one was published
  first, so an older scan never replaces a newer registry
  (`_publish`; an unchanged list is not re-broadcast to the clients,
  except after a Stop interrupted a broadcast before every subscriber
  had it, when the next rescan broadcasts whatever it finds,
  `_forget_broadcast`).  Of the 37 bundled SEA folders (the
  `base/` folder of the base classes is never a command), 35 register
  a command and two (`coding`, `sorcar`) are hidden: `/sw2` (a
  `BaseSea` subclass whose `system_prompt()` returns `""` and whose
  `settings()` sets `model_config: {"plain_io": True}`, which drops
  the framework's own trailers, `use_memory: False`, which leaves out
  the memory tools and the memory protocol, and
  `auto_classify: False`, which skips a choice between two base
  prompts that would both be discarded; the other usual tools stay), `/ask` (answers a question about the current task
  in two or three sentences from one `task_context` call over its
  status, spend, sub-agent tasks and running sub-agent activity,
  progress log and digested persisted events — running sub-agent rows
  omit `steps`/`cost`, which are recorded only at finish, and
  `task_digest._activity_section` / `_running_tree` selects up to
  `_ACTIVE_SHOWN` (16) running non-side-channel sub-agents and their
  running nested sub-agents breadth-first (taking a parent's newest
  children when room runs out), then prints each worker's children
  indented immediately under it; each worker targets `_ACTIVE_CHARS`
  (14,000) divided across the selected workers and capped at
  `_ACTIVE_CHILD_CHARS` (1,600) (`_activity_lines` always keeps the
  newest action even past that target, and headings and indentation
  are extra): elapsed time, latest own-task `steps`/`cost` from
  step-counter `usage_info` events (`_own_usage`, excluding aggregate
  live spend), last event age and kind, task text, latest round plan,
  newest `SUMMARY`, and up to `_ACTIVE_ENTRIES` (5) newest actions
  clipped to `_ACTIVE_ENTRY_CHARS` (220), fetched per sub-agent by
  `_newest_events` in up to two SQLite queries (first finding the
  newest eligible event sequence number, stopping in one query if
  none exists, then packing a union of the last eligible event, up to
  `_NEWEST_EVENTS` (24) newest non-streamed events, the last `summary`
  tool call, and the last step-counter `usage_info` event within the
  `_SUMMARY_WINDOW` (5,000) sequence-number window ending at that
  sequence number); the log
  is rebuilt from the task's own persisted `Write` / `Edit` calls to
  its `PROGRESS.md` (`task_digest.progress_log_tail`; a call whose
  result was an error or that a Stop interrupted counts as having
  written nothing, and an `Edit` is replayed by `task_digest._replay`
  as an approximation of the tool: the old and new text first take
  CRLF line endings when the log has them, as the tool converts them
  (`_crlf_edit`; only for an old text that is not in the log or is a
  single line, never for an `exact=True` edit), then the first
  occurrence of the old text is replaced (every one with
  `replace_all`), else, for a single replacement that is not
  `exact=True`, a unique whitespace-tolerant match with the new text
  re-indented; when none of these finds a match, a nonempty new text
  is appended at the end instead, so the tool's refusals of an
  ambiguous or empty old text are not reproduced by the replay),
  not read from
  disk, since a work dir shared by several tasks may hold another
  task's text in the same file; its only
  tools are `task_context` and `finish`, so it never touches the task's
  files or shell; typed into a running task's
  tab it runs as a side channel that always dispatches the bundled
  `seas/ask/ask_sea.py`, even when a `SEAS.md` folder shadows the
  command, with the files attached to the question forwarded as the
  answering run's `attachments`; typed into a tab whose chat runs no
  task it is answered about the task a new task in the tab would
  continue, the one loaded there, else the chat's last top-level task
  (`commands._deliver_idle_ask`, `persistence._next_task_parent_among`),
  echoed and answered under that task in the same way and also shown
  in the asking tab while it shows the chat, and a chat that has no
  task yet refuses it (`There is no task in this chat to ask about
  yet.`, the text put back into the composer); its `ask_answer` is stamped with the
  task's persisted row id alone (`commands._broadcast_ask_answer`), so
  it reaches the tabs showing that task when it lands — the asking tab
  may have been closed and the task reopened in another meanwhile —
  and is filed under that row even when the task has finished and its
  agent is gone (`JsonPrinter._persistence_task_id` files an
  `ask_answer` under its own stamp), while an answer with no task row
  to file it under is stamped with the asking `tabId` instead and
  shown there once, never replayed), `/eta` (estimates the time a
  running task has left, `/eta <task id>`; the Task Info line's Task
  Progress update is its answer, run in-process by
  `kiss.server.task_update`, which runs the bundled script as the
  daemon loaded it when it started; a script that did not load then
  is read anew by each update until one loads, and that one is kept
  (`sea_commands.load_bundled_sea("eta")`; once a script has loaded,
  one that an install leaves on disk while tasks keep the daemon busy
  answers after the daemon's restart, with the modules of its own
  build): the prompt asks
  `eta_sea.QUESTION` ("What has this task done so far, and
  what are its partial results?", followed by the request to end the
  answer with one sentence of the form
  `Time left: <low>-<high> min, most likely <best> min.`, or
  `Time left: unknown.` when no estimate is possible, as when the
  task waits for the user) about the task and the instant it names
  (`<task id> as of <epoch seconds>`, to the millisecond:
  `eta_observations.instant`, `target_text`)
  on the parent's model (unless the
  script's `settings()` names a `model`) in the parent's work dir, and
  since 2026-12-17 in one model call: the SEA's `llm_call_hook`
  (`EtaSea.llm_call_hook`) appends to the first call's user message,
  under `eta_sea.CONTEXT_HEADING` (`TASK CONTEXT`), what the SEA's
  `task_context` returns for the target that message names last, the
  task as it stood at that
  instant (`task_digest.context(task_id, as_of_ms=...)`: the events
  dated by then, a sub-agent that had not ended as running, and for
  one that had ended the steps and cost its usage events dated by
  then state, so a charge that reached it later is not shown; a
  sub-agent row written before 2026-10-10, whose events state no
  totals, is shown as it is, and running sub-agent activity is dated
  at that instant too; `/eta`'s prompt instructs the agent to state
  what running sub-agents are doing and judge time left from the
  slowest waited-on sub-agent plus remaining parent work), so the
  agent calls `finish` at once
  instead of asking for the context first, a whole model round trip
  (the text is appended to a text content and, to a list of blocks,
  as a block of the type of its text blocks, `text` or the Responses
  API's `input_text`, and a hook that finds such a
  target starts or joins a shared history read
  (`eta_observations.reading(access.caller_rows_sql())`) on a single
  shared `eta-history` worker thread (`eta_observations._reader`,
  copying `contextvars`), coalescing simultaneous queued reads for the
  same database path and row filter (at most one read running and one
  queued per key, while reads for other keys queue on the same
  single-worker executor) so concurrent callers for the same key share
  work while the model answers; `corrected()` awaits that
  future (or starts/joins one then if the hook saw no target) with
  `tool_interrupt.result_interruptible` (leaving the
  shared read running if one caller is stopped) and passes shallow
  `dict` copies of `eta_observations.history(made, as_of)` to
  `calibrate()` so callers sharing a read cannot mutate each other's
  rows; once the context
  of a task the session's user
  may read has been returned, by the hook or by the tool, later calls
  are sent as they are, and until then the hook looks for a target in
  the user messages each call adds);
  `task_context` stays the SEA's one tool next to `finish`, for a
  prompt whose first message names no target (numbers stated for a
  task that was not read, there being no context in the prompt and no
  `task_context` call, or the task being one the session's user may
  not read, `access.caller_reads`, are refused once,
  `eta_sea.READ_FIRST`); the script's `settings()` set a
  `model_config` of framework flags alone, `run_effort` `low`
  (`eta_sea.EFFORT`), `run_speed` `fast` (`eta_sea.SPEED`) and
  `enable_cache` off (a run of one model call never reads the prompt
  cache it would pay to write), which the update lays over the
  parent's configuration when it runs the parent's model
  (`task_update._update_model_config`, `model.framework_flags_over`),
  as a `/eta` typed in the task's chat has it laid over the model's
  own; measured on 2026-12-17 by the judge's replay, a run took
  31.6 s on average with two model calls at the task's own effort,
  6.5 s with one call at `low` for half the cost and 3.5 to 3.8 s
  with the fast serving for what the two calls cost, the corrected
  estimates as far off each way (mean log error 0.793, 0.791 and
  0.768 on the judge's dev side); a run has a budget of
  `UPDATE_BUDGET_USD` ($1), ends once that is spent, and what it
  spent is charged to the task as
  side-channel usage; when the agent calls `finish`, the SEA's
  `tool_call_hook` corrects its estimate with the outcomes of the
  estimates made for the tasks that have finished by then
  (`EtaSea.calibrate`: a line in log space fitted on every scored
  estimate of `eta_observations.predictions` — `eta_observations._select`
  packs matching `task_history` rows in SQLite with
  `json_group_array(json_array(...))` under the read lock and decodes
  them in one `json.loads` call — which reads those whose
  history rows were created (`timestamp`) in the last `HISTORY_DAYS`,
  90, days (since 2026-12-17 the time-left sentence of an answer is
  read once and remembered, `eta_observations._read`, an `lru_cache`
  of 16,384 answers, since every update reads them all again), the
  recent ones counting
  most, then moved to where the real finishes of the estimates most
  like this one lay off it, `eta_sea._alike`: those of the same SEA,
  of a similar size, made as far into a run and in the same phase of
  it (with other machines' observations weighted at `OTHER_MACHINE` =
  0.1 for the most likely value when same-machine filtering is active,
  and observations without a `machine` field treated as this machine's;
  when the task reports its remaining rounds via `round_plan.py`
  (`Rounds left: N.` on tool descriptions or `summary(rounds_left=...)`),
  that plan is included in the task context), whose 10% and 90% give
  the range; so each task that ends
  successfully after the panel estimated its time left changes the
  next estimate) and writes
  the corrected numbers in the place of the agent's, which stay in the
  sentence in brackets (`time_left.restate`: `Time left: 9-41 min, most
  likely 19 min (uncorrected estimate 8-20 min, most likely 12 min).`);
  the run's history row is stamped `sea = 'eta_sea'`, by which
  `eta_observations` finds the estimates again (`_predictor_rows`:
  one the `/ask` agent answered before the SEA existed is found by
  how its prompt begins, `LEGACY_QUESTION`; a row is an estimate
  once its run has ended; an estimate of a task knows the earlier
  ones of that task that had been answered before it was asked,
  `_earlier`, and it counts for a later one once its task had ended
  and its own answer was there, `known_at`; every instant is a whole
  millisecond, made from the clock by `instant` and read from a
  prompt or a row by `millisecond`, which cuts and never rounds up,
  so nothing dated after an instant is shown for it) and
  `kiss.agents.sorcar.eta_judge` scores them against the moment each
  task really ended (`python -m kiss.agents.sorcar.eta_judge scorecard`,
  `backtest`, which loads the script anew for every estimate, hands
  it the history known then in copies, so a row a script changes in
  place is changed for no later estimate, and
  scores the numbers as the sentence states them, `time_left.stated` —
  both `scorecard` and `backtest` also report `eta_judge.panel`'s
  aged-display metrics, `panel_error`, `minute_error` and `off_10x`,
  scored once a minute from a task's first answer to its end (an
  estimate asked sooner after the kept one of its task than
  `PANEL_PACE`, 28/30, of the time that one stays fresh is left out,
  and `panel` is `{"tasks": 0}` alone when no estimate was shown) —
  and `replay`, which asks the script's agent again at moments of
  finished tasks: each a real `run_sea` under `REPLAY_BUDGET_USD`,
  $1, whatever budget the script sets itself, timed and kept with its
  answer (`seconds`, `answer`; the report states the seconds' median
  and 90th percentile, `seconds_median` and `seconds_p90`),
  and a kept replay named
  with `--against` is read and put through the report before any run
  is paid for; a replay that ends early, on Ctrl-C or a run that
  raised, is the Stop of the runs still going, which it waits for (a
  run is a thread of the process: a script whose own code never
  returns is not ended), and starts none of the queued ones
  (`_ask_on_worker`), and the file `--out` keeps the report in
  is replaced whole, so a later `--against` never reads it half
  written);
  `task_update._split_estimate` takes the
  sentence out of the answer (`time_left.split`), only when it is the
  answer's last sentence, and the `taskUpdate` reply carries the
  estimate as four epoch-millisecond timestamps, counted from the
  instant the prompt named: `etaAt` (the most likely finish),
  `etaLowAt` and `etaHighAt` (the corrected range, meant to hold four
  real finishes out of five) and `etaAskedAt` (that instant), all 0
  when there is no estimate ("unknown", numbers that are not low <=
  best <= high, or a time beyond 365 days); the page words them as
  the time left (`etaSpanText` formats spans under an hour in minutes,
  under a day in hours and minutes such as `1 h 20 min` or `2 h`, and
  from a day on in days and hours such as `4 d 14 h` or `2 d`;
  `etaRangeText` omits the bracketed range whenever its low and high
  ends format identically, and `etaClockText` adds the weekday when
  the finish falls on another day — e.g. "About 12 min left (8 to 20
  min), done around 10:50 AM"; task run times in the status label and
  Task Info Time row use `runTimeText` / `doneLabelFor` as `5s`,
  `2m 5s`, `3h 2m 5s`, and from a day on `4d 20h 12m`) and ages it
  between updates (`agedEta`: the line is
  rewritten every `META_ETA_TICK_MS`, 15 s, with the likely finish and
  the range among the finishes still possible now that the task has
  run on since `etaAskedAt`, the instant the estimate counts from,
  so the time left does not simply count the likely finish down: it
  falls at first, though the fall can be too brief to see when the
  range is wide, then levels off and eventually grows while the task
  keeps running (an estimate of 15 to 25 min, most likely 20, reads
  "About 2 min left" at 20 min, when the likely finish is due, and at
  26 min, "About 1 min left" at 27, is lowest just after 50 min, and
  reads "About 2 min left" at two hours; one of 2 to 60 min, most
  likely 5, reads "About 35 min left" at 26 min); it reads "Less than
  a minute
  left" while the aged likely finish is under a minute away; an
  estimate without an `etaAskedAt`, from a daemon of an earlier
  release, is counted down to its fixed finish and reads "Taking
  longer than estimated" once `etaHighAt` has passed); measured on
  2026-12-12 by the judge's backtest on 1,520 estimates of 334
  finished tasks, each corrected with the outcomes known when it was
  made only, the agent's own most likely value was off by a median
  factor of 2.30 and the corrected one by 1.71, and the corrected range
  held the real time left 80% of the time;
  it runs on its own schedule for every running top-level task,
  whether or not a page shows it: since 2026-12-18 the daemon polls
  for them itself (`RemoteAccessServer._task_eta_sweep_loop`, every
  `_TASK_ETA_SWEEP_S`, 30 s, calls `_sweep_task_estimates` off the
  event loop: each task this server admitted that is active, no
  sub-agent and no side channel, with its follow-up queue open and a
  history row of its own that has no end, is polled as the user it
  runs for, `_poll_task_update`; a sub-agent's task still gets a run
  only when a page polls for it), next to the polls of a page that
  wants the report (`taskUpdateWanted`, below: outside Compact mode
  while the Task Info line is open, in Compact mode while the Live
  card is in its transcript, or while a complex task awaits its first
  report to go into Compact mode), and both poll the daemon's one
  `TaskUpdateRunner`, `AgentServer.task_updates`
  (`TaskUpdateRunner.poll`), so a page's poll mostly fetches the
  report the daemon already has and a Task Info line opened late
  shows the latest report with its first poll — the
  first run with the task's first poll once its history row exists,
  the sweep's within about 30 s of a top-level task's start unless a
  page asks first
  (from the task's submit until its history row is allocated the reply
  already reads as that run in flight, `task_update.starting_update`,
  and the block shows "Preparing the first update…"; so it does
  between two `<task>` blocks of a prompt, whose finished block gets
  no further run; once the task's run is over no run starts any more
  and a poll is answered with the update the task has, if any,
  `TaskUpdateRunner.kept`), then whenever a poll, the sweep's or a
  page's, finds that the last run's answer is no longer fresh
  (`TaskUpdate.due_at`, the reply's `dueAt`): an answer stays fresh
  for as long as the task had run when it was asked for, 2 min at
  least (`eta_aging.fresh_for`), and no longer than
  `UPDATE_INTERVAL_S` (30 min), or
  `VISIBLE_UPDATE_INTERVAL_S` (5 min) while a page has the
  task's chat on its screen, so a task is asked about again about 2,
  5, 10, 19 and 39 min into it and every 30 min from then on, or
  every 5 min from its fifth minute on while somebody looks at it
  (a page somebody can see says so of the
  top-level chat it shows, `syncTaskSeen`, or of the chat its content
  tab stands for, also where that tab is shown in the chat's place,
  `chatTargetTabId`: a `getTaskUpdate` with
  `visible: true` once a minute, which `TaskUpdateRunner.seen` keeps
  for `VISIBLE_LEASE_S`, 150 s, and one with `visible: false` when the
  page turns to another chat or is hidden, also with the chat's tab
  closed while the task goes
  on; the word is kept per page, under the connection it came in on
  and, for a tab bound to a machine, under the `viewer` that
  `machine_task_update_reply` adds, so a page that leaves ends no word
  but its own, and its `visible: false` runs nothing and is answered
  with the interval that holds without it; `TaskUpdateRunner._interval`
  decides between the two; from 2026-12-18 to 2026-12-21 every answer
  stayed fresh for 30 min whatever the task's age, and until
  2026-12-18 the interval was 5 min, and a run
  that estimated the time left made the next one due after half of
  that time, 60 s at least and those 5 min at most, which no estimate
  does any more, `MIN_UPDATE_INTERVAL_S` being gone; these scheduled
  runs are served at the standard rate, `UNHURRIED_SPEED`, while a
  task's first run, a refresh and a switch to the chat keep the SEA's
  fast lane; a
  failed run waits the whole interval; a side channel such as an
  update's own run has no update, `task_update.is_side_channel`), or
  at once on the refresh button at
  the top right corner of Task Info's progress block (`#meta-info-refresh`, shown only while there is progress
  to show and Compact mode is off) or, in Compact mode, on the one in
  the head of the Live card (`.compact-live-refresh`, which turns while
  the report is written anew; both call `refreshTaskUpdate`), or at
  once when the user puts the chat of a running task on screen in the
  place of another chat (`setMetaInfoTarget`: the page's word about
  its screen then carries `refresh: true`) — and
  never twice at once; every run that ends, answered or failed, has
  the runner call `AgentServer._notify_history_changed` (its
  `on_update`), which broadcasts `tasks_updated` (a page with an active
  task-update poll timer, `metaInfoTimer`, then calls
  `requestTaskUpdate()` right away instead of waiting for the next 5 s
  poll), and the history rows the pages then ask for carry, for a
  running task whose update has ended a run, that update's `etaAt`,
  `etaLowAt`, `etaHighAt` and `etaAskedAt` (`_overlay_live_metrics`
  reads them with `TaskUpdateRunner.kept`, which starts no run; `0`
  where the update holds no estimate, omitted until the first run has
  ended), so a Chats panel that is open shows the time left whether or
  not the task's progress is on a screen (a page asks for its rows on
  a `tasks_updated` only while its Chats panel is open,
  `refreshHistory`): under
  the text of every task row, and under the title of every chat
  header for the chat's latest task (`updateHistoryGroupLastTask`),
  a second, smaller line (`.sidebar-item-sub`, `makeHistoryRowSubLine`
  in `media/main.js`) reads `<time> · <machine>` — the time of a
  running task `time left unknown` with an `etaAt` of `0`, else what
  is left in days, hours and
  minutes (`2d 3h 5m left`, `3h 5m left`, `5m left`: the minutes
  rounded up, the days left out where there are none and then the
  hours too, `daysHoursMinutesText`), of the estimate aged to the
  present as on the panel (`agedEta`, from the row's `etaAskedAt`),
  and `past estimate` once the time has passed for an estimate that
  came without an `etaAskedAt` (a daemon of an earlier release), a
  row that came without an `etaAt` (its update has
  ended no run yet, or its daemon is of an earlier release and sends
  none) using the estimate the page was last sent of that task
  (`taskUpdateCache`, below; aged with `agedEta` when it holds
  `etaAskedAt`, else counted down) and reading `running` while the
  page holds none, that of a finished task `done` or `failed` and how
  long ago it ended (`done 3 hours ago`, `taskLaunchedAgoText` of the
  row's `endTs`, the word alone for a row without one;
  `historyRowTime`), and the machine the label of the
  registered machine the row came from (`machineLabel`) or this
  daemon's machine name (`this machine` until the daemon has named
  it) — which one timer repaints every 30 s
  (`scheduleLaunchedAgoRefresh`, `paintHistoryRowSubLine`) and every
  `taskUpdate` reply that is news to the page repaints at once
  (`renderTaskUpdateEvent`, `paintHistoryRowSubLines`); the
  child runs under a stop event
  of its own that observes the task's (`task_update._ChildStopEvent`,
  re-checking the parent's every 0.1 s while blocked; the event is
  that of the run the poll found the task on, `_run_stop_event`, and
  a task that has left that run by the time the update starts,
  stopped, ended or gone on to its next `<task>` block, gets no child
  at all), so Stop on the
  task's tab ends the update together with the task, the progress
  block reporting "The task was stopped before this update finished.",
  while a Stop on the update's own nested tab ends only the update
  and the task and its other children keep running; the page polls
  for the update with `getTaskUpdate` every `META_INFO_POLL_MS` (5 s)
  while the page is visible, the visible tab's task runs and the
  update is wanted (`taskUpdateWanted` in `media/main.js`: it has a
  place in the page, `taskUpdateShown` — with Compact mode on, the
  Live card (`#compact-live`) is in the transcript (not under an open
  file in the narrow layout); outside Compact mode, the chat's Task
  Info line (`#task-info`) is in the transcript and open
  (`!taskInfoLine.classList.contains('collapsed')`) — or its first
  report is what takes the task into Compact mode, `compactSwitchDue`,
  below; Compact mode, the check line at
  the end of the `...` menu under the chat box, `#compact-btn`, is
  since 12-15 the mode a task starts in (`compactStart`) by default:
  always in the page's mobile layout, a window under 900px wide
  (`setCompactLayout`), and elsewhere until the menu line has turned
  it off, a choice
  kept per browser in `localStorage['kissCompactMode']` (`'off'` or
  `'on'`; anything but a stored `'off'` reads as on,
  `storedCompactMode`)
  and followed by the browser's other windows through the `storage`
  event (until 12-15 a task started with the mode off outside the
  mobile layout unless the menu line had turned it on; in a browser
  that cannot store the choice the mode starts on, and a choice holds
  for the page it was made on); a
  running task that reads without the mode and whose `task_settings`
  do not call it simple, the pre-run classifier's verdict, goes into
  it when its first progress report arrives (`compactOnReport`), and
  the menu line, which shows the mode of the task on screen, turns it
  off again for that task: the tab then has a mode of its own
  (`compactOwn`, set by the menu line or by that first report, which
  no later report overrides and the next task to start in the tab
  drops); with it on, the transcript of a running task reads, under the
  task's text (since 12-21 with the lines and Live card ahead of the
  Trajectory line and current event), as the Task Info line
  (`#task-info`,
  folded until a click or the keyboard opens it, `toggleTaskInfo`;
  stays in the chat after the task ends), the Timeline line
  (`.compact-timeline`, folded until a click or the keyboard opens it,
  `toggleCompactTimeline`: open, it shows the chart the `/timeline`
  agent draws of the task's sub-agents, one bar each, asked for with
  `getTaskTimeline`, below, when the line opens or, for a task that
  has no id yet, when it gets one, and while the task runs again every
  `COMPACT_TIMELINE_MS`, 30 s, while the line stands open,
  `syncCompactTimeline`, though never from a hidden page or while the
  daemon is unreachable, `requestCompactTimeline`; an answer newer
  than the chart on screen is shown whether or not the next request is
  out by then, so a chart that takes longer than the 30 s to draw is
  still seen, and one that a later answer overtook, or that was asked
  for before the line turned to another task, is dropped,
  `showCompactTimeline`; a task that has started no sub-agent gets a
  note in the chart's place; since 2026-12-19 it also stays after
  `#task-info` under a finished task's Trajectory panel, or under its
  Task panel where the transcript has no Trajectory panel
  (`taskInfoAnchor`), via
  `placeTaskLines` / `syncTaskInfo`, with Compact mode on or off,
  after a reload and when opened from history, stopping the 30 s poll
  once the daemon has answered without an error, with the chart or
  with that note, `compactTimelineFinal`, while
  folding and reopening asks once more and an error answer still
  retries every 30 s), the Artifacts line (`.compact-artifacts`, since
  12-18, away until a tool call of the task has shown a picture in the
  transcript, `taskPictures`: a
  `.tr-images > .tr-img-box > .tr-img` that is neither in a sent
  message's `.sent-files` nor in an `.adjacent-task`, or since
  2026-12-19 until a reloaded finished task's unloaded Trajectory
  stub carries `pictured`, `heldPictures`; folded until a
  click or the keyboard opens it, `toggleCompactArtifacts`, with its
  open state kept with the transcript in `compactArtifactsOpened` and
  reset by a new task: open, it holds a copy of each of those
  pictures, oldest first, `showArtifacts`, a picture a replay only
  named being fetched when its copy comes into view,
  `loadReplayImageWhenShown`, each over a caption of
  `<description or tool name> · <file name> · <time of the call>`,
  `artifactCaption`, and a click on a copy toggles it between the
  capped height and its full size, `toggleArtifactSize`; it is brought
  in line with the transcript when the lines are stood
  (`placeTaskLines`), when a tool
  result brings a picture, when a Trajectory panel comes without its
  pictures or the daemon answers for one, and when the line is opened
  or folded,
  `syncCompactArtifacts`; in Compact mode the content of a step folded
  behind the Trajectory line is dropped from the page while the daemon
  keeps it and sends it again when the reader opens the Trajectory
  line, turns the mode off, or saves the chat, except that a step whose
  tool result shows a picture stays on the page whole, folded and out
  of sight, so the Artifacts line can show every picture of the running
  task: on the page `compactEmpty` in `media/main.js` leaves a panel
  alone when `taskPictures(p)` finds a picture in it, and on the daemon
  in `kiss.server.lazy_replay`'s outline of a running task
  `_Layout.tool_result` marks a panel whose tool result has a picture
  as `_Panel.pictured` and `_Layout.fold_compact` sends it whole, its
  pictures still travelling as `lazy` handles whose bytes are fetched
  when a picture comes into view, so the line shows every picture of
  the running task also on a page that opened the task while it was
  running, on a reload, a switch to its tab, or another device; since
  2026-12-19 it also stays after `.compact-timeline` under a finished
  task's Trajectory panel whenever the task made at least one picture,
  with Compact mode on or off, after a reload and when opened from
  history: on a reloaded finished task whose Trajectory panel is still
  unloaded, `heldPictures()` stands the line folded without fetching,
  and opening it calls `getTaskEvents` once (`syncCompactArtifacts`,
  `lazyTrajectoryPanel`, `handleTaskEventsPiece`, `replayEventsInto`),
  showing `Loading…` or a read error via
  `.compact-artifacts-b[data-note]::before` while leaving the
  Trajectory panel folded, and folding and reopening after an error
  asks again), the
  newest answer to the user's
  `/ask`, read whole unless the reader folded it (`compactAnswerOf`,
  marked `compact-answer`, placed between the chat lines and the Live
  card via flex `order: 1` on the Live card and events in
  `media/main.css`; one the reader folded by its header is
  folded with the others, and no earlier answer takes its place; the
  answers before it are the Trajectory line's from the moment it
  arrives),
  the Live card, `#compact-live` (`paintCompactCard`: a refresh button,
  the time the task has run and, once an update has estimated it, the
  time left aged via `agedEta`, while the aged likely finish is
  ahead, and a 3% to 97% progress bar, while that finish is after the
  task's start, though an estimate that comes alone, with no report,
  no update running, no error and no first due time, is dropped,
  `renderTaskUpdate`,
  then the model, steps and cost against the budget, then the last
  update's progress report, which the Task Info line then hides
  together with its refresh button, `body.compact-mode-on` in
  `media/main.css`), and then the one line of its Trajectory panel
  (`Trajectory N events`; it is there once an event has been folded
  into it, and a click opens it on the folded events, which the page
  since 12-17 asks the daemon for, below) and the one line of the
  current event (and of a Thinking panel the model still writes into;
  a picture the current event shows stays in sight under its line until
  the task's next event arrives); a question that
  waits for its answer, a message that waits for the agent
  and a panel the user opened stay as they are,
  `compactKeeps`; and the mode keeps the event panels in their order
  and moves none into the Trajectory line, `compactSweep`
  marking the panels (`compact-folded` on those the Trajectory line
  stands for, `compact-line` on those it made one line) and
  `compactOff` taking the marks off, so with the mode turned off while
  a task is still running, the transcript reads as it does without it
  (the Timeline line, Artifacts line and Live card go away while the
  Task Info line stays), and once the task ends, since 2026-12-19 only
  the Live card goes away while the Task Info, Timeline and (when the
  task made at least one picture) Artifacts lines stay under the
  Trajectory panel (`placeTaskLines`, `syncTaskInfo`, `parkTaskInfo`),
  with Compact mode on or off, after a reload and when opened from
  history; lines the reader opened stay open when the task ends, a
  freshly loaded transcript starts with them folded, no Timeline or
  Artifacts line appears on the welcome page or while a content tab is
  shown in the chat's place, spliced `.adjacent-task` neighbours keep
  only their own Task Info line, and Save chat copies none of the lines
  (since 12-21 `placeCompactCard` stands Task Info, Timeline, Artifacts
  and the Live card ahead of the events — after `.task-panel`, or
  before the first event panel when no `.task-panel` is there yet — so
  new event panels append after the Live card without moving the lines,
  keeping keyboard focus, selection and open lists intact);
  since 12-17 the page does not hold what the Trajectory line stands
  for, so that a transcript stays as small as the mode shows it however
  long the task runs and a switch to a long running task is fast:
  while the line is folded and the task has its id, `compactEmpty`
  replaces each folded panel by a gone panel (`gonePanelOf`,
  `mkGonePanel`: an empty `.ev` with a `data-gone` of `fold` or `keep`
  that the style sheet never shows and that keeps the panel's place,
  so the line counts, a later `summary` call folds or moves and the
  end of the task gathers what they would with the panels there; a
  `summary` call that folds gone panels keeps none of its steps and
  reads them with `getTaskEvents`, below, when it is opened, known to
  the daemon by its place among the task's `summary` calls,
  `summariesBefore`; left as they are a session's result card and the
  panels an event still to come writes into, a tool call that runs,
  the last tool call, the Thinking panel opened for words still to
  come, a Prompt panel that waits for its text and a question no
  result has answered, and, for the Artifacts line, a panel that
  holds a picture of a tool result, above; nothing leaves the page
  while a share export
  is under way, `shareInFlight`, or from a task opened after it ended,
  whose Trajectory panel is the daemon's to fill), a running task
  replayed into a page in the mode comes that way from the daemon (the
  `compact` that `requestReplay` adds to its `resumeSession`, the
  `lazy_gone` events below, `appendGonePanels`), and what the gone
  panels held comes back from the daemon, which has it by the task's
  id: opening the line asks for the task again in a `scoped`, `lazy`
  `resumeSession` of the task without `compact`, which a running task
  answers with its outline, the panels the mode had left out included
  (the steps a `summary` call folded still load when their panel is
  opened), and one that has ended since with its first piece
  (`goneOnToggle`, `loadGonePanels`, `server._replay_events`; the
  line says "Loading…" until the replay is in, the reading place of
  a reader who had scrolled away from the end is kept, where the
  transcript held something and the replay is not one the page asked
  for to open a chat or a task, which lands afresh, `replayTaskEvents`,
  `replayAnswersRequest`, and every later replay of that task into
  the tab on screen opens the line again until the reader folds it,
  the tab's `goneOpen`, `takeGoneReload`, `openReplayedTrajectory`,
  while a replay that reaches the tab behind another folds it), and so
  does, once for a transcript (the tab's `goneAsked`), a running task
  that reads without the mode's view, where the mode was turned off
  or the replay a page in the mode asked for went to every page of
  the tab (`showGonePanels`), and a share export, which copies the
  screen and is held until that replay is in (`startShareExport`,
  `resumeHeldShare`: a click on the share button asks whatever was
  asked before it, an export that starts again asks once, and one
  whose replay reaches its tab behind another is dropped); when the
  daemon sends the transcript of the task on screen again (the
  reader opened the Trajectory line, turned Compact mode off or
  pressed Save chat, or the page reconnected), the Task Info,
  Timeline and Artifacts lines stay open or folded as the reader
  left them: `replayTaskEvents` in `media/main.js` keeps
  `compactTimelineOpened`, `compactArtifactsOpened` and
  `taskInfoOpened` when the replay is of the same task (`sameTask`),
  while the transcript of another task starts with all three
  folded), and
  stamps the poll `machine` for a tab
  bound to a machine, where the task runs under the same tab id: the
  daemon forwards it to the machine's daemon, which runs the update
  agent and holds the report (`sidebar_panels.machine_task_update_reply`,
  on the `panels` lane; a poll repeated for the same tab while its
  predecessor still waits on the machine is dropped, one that asks for
  a `refresh`, as the refresh button's does, or carries a `visible`
  field, true or false, never), and answers for a machine that cannot be
  asked with an `exists: false` `taskUpdate` carrying the `error`, on
  which the progress block hides; since 12-17 the page keeps the last
  update it was sent of each task, for the 50 tasks whose update came
  last (`taskUpdateCache`, `TASK_UPDATE_CACHE_MAX`,
  `rememberTaskUpdate`: a reply that carries a report or, since
  2026-12-18, an estimate takes the newest place, a kept one shown
  again does not, and an `exists: false` answer forgets the task's),
  and paints the kept one the
  moment the tab of a running task comes on screen, before the poll
  that brings the update back is answered (`showCachedTaskUpdate`:
  one kept in an earlier run of the tab does not count, with none
  kept another task's update leaves the block, and one kept for its
  estimate alone, with neither a report nor an error, leaves the
  block empty, `renderTaskUpdate`), so a switch to a
  running task whose report the page has kept shows how far it got
  at once, and since 2026-12-18 a
  running row of the Chats panel that came without an `etaAt` field
  uses the kept one, aged with `agedEta` when it holds
  `etaAskedAt`, while a row whose `etaAt` is 0 reads
  `time left unknown` whatever the page has kept (`historyRowTime`,
  above);
  since 2026-12-05 the progress is
  the top of Task Info's body above the task's properties (`#meta-info`,
  with `#meta-info-refresh` at its top right corner) rather than a
  Task Progress section of its own, and since 2026-12-18 Task Info
  moved out of the right sidebar into the chat as a folded line
  (`#task-info`, parked in `#task-info-home` when unused: placed by
  `placeCompactCard` after `.task-panel` or before the first event
  panel ahead of `.compact-timeline`, `.compact-artifacts` and
  `#compact-live` while a task runs in Compact mode, and by
  `placeTaskInfo` / `syncTaskInfo` after the task's Trajectory or Task
  panel otherwise, followed since 2026-12-19 by `.compact-timeline`
  and, when pictured, `.compact-artifacts` on finished tasks via
  `placeTaskLines`, or at
  the top of an empty chat's welcome page with no Timeline or
  Artifacts line, with `taskInfoOpened` surviving tab
  switches and Save chat; each `.adjacent-task` neighbour spliced into
  the thread by scrolling carries a folded line of its own, a
  `.chat-line.task-info` with no id that `addNeighbourInfo` adds and
  that opens to that task's rows, `neighbourInfoList`), and starting a
  task
  leaves the right sidebar's sections as they are
  (`showMetaSectionsForRun` removed) and folds the Task Info line of
  the task before it (`foldTaskInfo`), the new transcript's line
  coming folded),
  `/autorouter` (runs a task on the cheapest model tier
  that will finish it; its `settings()` fixes the routing session's model to
  `autorouter_sea.ROUTER_MODEL`, `openrouter/anthropic/claude-opus-5.5-medium`, with
  `auto_classify` off and `use_web_tools` and `use_memory` on; the
  candidates are one ordered list of `(model, note)` pairs,
  `autorouter_sea.MODELS`, all `openrouter/...` models so one OpenRouter
  key runs every tier, and a candidate's tier is its catalog cost band
  (`model_tier`, `tiers_by_cost` in `seas/tier_routing.py`, the one
  module of what the autorouters share: the tier bands, the five routing
  tools, the evidence reader and the ledger): the cost of a 200k-input,
  20k-output
  unit against `TIER_MAX_USD`, small up to $0.10, medium up to $1.00,
  frontier above, so a price change moves a model to another tier by
  itself; `pick_model` returns the first candidate of the asked tier
  whose provider key is configured, skipping the models named in its
  `exclude` argument; `observed_call_costs` reads `llm_call` events
  read-only via `db_files.connect_read_only` from `history.db` (with
  `events.db` attached) and then `history.old.db` (`archive_db_path`,
  moving nothing), opening both existing databases regardless of the
  window and applying the `timestamp >= cutoff` filter inside each
  query; it keeps the newest `OBSERVED_TASKS` (5,000) tasks of both
  databases together by launch time that recorded an `llm_call` (a
  task without one takes the place of none), whichever database holds
  each, reads a task present in both once, from the live database,
  and reads each database in one transaction (`_llm_call_events`); its
  `log_decision` tool appends every dispatch and outcome as one row of
  the installation-wide ledger `$KISS_HOME/MODEL_DECISIONS.md`, created
  whole once and appended under an exclusive file lock held for that
  one line (`sync_kiss_notes.lock_note`, polled every 50 ms for up to
  `LOCK_SECONDS` = 10 s — since 12-26 via `msvcrt.LK_NBLCK` on Windows
  as on POSIX `flock`, replacing `LK_LOCK`'s ten 1 s tries that had
  refused concurrent appends; timing out skips the row and returns
  `Error: cannot append to <path>: still locked by another process
  after 10 s`), so the sub-agents of one run cannot overwrite each
  other's rows, Windows's seek-then-write emulation of `O_APPEND`
  included),
  `/brautorouter` (the `/autorouter` on Amazon Bedrock's global
  cross-region inference profiles, so one set of AWS credentials runs
  every tier: `brautorouter_sea.ROUTER_MODEL` is
  `bedrock/global.anthropic.claude-opus-5-5-medium` and its `MODELS`
  fall into the same cost bands as small
  `bedrock/global.openai.gpt-6-luna-xhigh` and
  `bedrock/global.anthropic.claude-haiku-5-5-max`, medium
  `bedrock/global.openai.gpt-6.1-sol-xhigh` and
  `bedrock/global.anthropic.claude-sonnet-5-5-max`, and frontier
  `bedrock/global.openai.gpt-6.2-astra`,
  `bedrock/global.anthropic.claude-fable-5-1-max` and
  `bedrock/global.anthropic.claude-opus-5-5-max`; it shares the
  ledger `MODEL_DECISIONS.md` and the evidence file `AUTOROUTER.md`
  with `/autorouter`, and the code: its file holds its `ROUTER_MODEL`,
  its `MODELS` and its help text, its protocol is
  `autorouter_sea.SYSTEM_PROMPT` under its own name
  (`tier_routing.derived_prompt`, which also puts in the evidence file
  as it is when the SEA loads) and its tools are those of
  `tier_routing.TierRouter` over its own list, so the two routers
  cannot drift apart),
  `/bestrouter` (its
  `settings()` starts every task of the tab on `gpt-6.3-astra-medium`
  (`bestrouter_sea.SIMPLE_MODEL`), which answers simple questions and
  queries itself; its routing protocol (`SYSTEM_PROMPT`, shared with
  `/orbestrouter`, `/ccxbestrouter` and `/brbestrouter` below through
  `routing_prompt(router, simple, primary, review, writer, art, security)`)
  tells the agent to use
  `gemini-4-neon-high` (`WRITER_MODEL`) for the documents,
  papers, reports and results a human reads, the final summary included,
  `claude-fable-5-2-xhigh` (`PRIMARY_MODEL`, a `set_model` call away) for
  every other task, software development and analysis included, and to have
  `gpt-6.3-astra-xhigh` (`REVIEW_MODEL`) review the work of both read-only, dispatched
  with a non-blocking `run_agent(model=..., tool_profile="review",
  wait="false")` on at most 75% of the budget and collected with
  `agent_job`; two more rules (`ART_AND_REFUSAL_RULES`, whose two
  models `routing_prompt` renames apart from the other four, each part
  in one pass through `renamed`, so a derived router's model keeps its
  role where one name contains another or one model has two roles):
  `gpt-6.3-astra-high`
  (`ART_MODEL`) makes the art of a task (drawings, illustrations,
  diagrams, figures, images), and
  `openrouter/moonshotai/kimi-k3.2-flash-max`
  (`SECURITY_MODEL`) is used when any model refuses to answer, through
  `set_model` when the run's own model refuses and a second dispatch
  with `model=...` for a sub-agent's refused task; that is a rule of
  the prompt, apart from the `refusal_fallback_model` setting, which
  the agent loop applies itself when a provider reports a refusal),
  `/orbestrouter`
  (the bestrouter with every candidate taken from the OpenRouter vendor:
  it starts on
  `openrouter/anthropic/claude-opus-5.6-high`, works on
  `openrouter/anthropic/claude-fable-5.2-max`, writes on
  `openrouter/google/gemini-4-neon-xhigh` and is reviewed by
  `openrouter/openai/gpt-6.3-astra-max`, which is its `ART_MODEL` too;
  its `SECURITY_MODEL` is the bestrouter's
  `openrouter/moonshotai/kimi-k3.2-flash-max`), `/ccxbestrouter` (the
  bestrouter on
  the Claude Code and Codex CLIs, so a Claude subscription and a ChatGPT
  subscription run it without API tokens, but for its refusal model:
  `ccxbestrouter_sea.SIMPLE_MODEL`
  is `cc/claude-opus-5-5-medium`, `PRIMARY_MODEL` `cc/claude-fable-5-2-max`,
  `WRITER_MODEL` `cc/claude-opus-5-5-max`, `REVIEW_MODEL`
  `codex/gpt-6-astra-xhigh` and `ART_MODEL` `codex/gpt-6.3-astra-xhigh`,
  the highest effort Codex takes; its `SECURITY_MODEL` is still
  `openrouter/minimax/minimax-m4`, the bestrouter's until 2026-12-27,
  which neither CLI serves:
  the one model of this router that needs an OpenRouter key; its
  `SYSTEM_PROMPT` is the bestrouter's
  `routing_prompt(...)` with those names), `/brbestrouter`
  (the bestrouter on Amazon Bedrock, so one set of AWS credentials runs it,
  but for its refusal model:
  `brbestrouter_sea.SIMPLE_MODEL` is
  `bedrock/global.anthropic.claude-opus-5-5-medium`, `PRIMARY_MODEL`
  `bedrock/global.anthropic.claude-fable-5-2`, `WRITER_MODEL`
  `bedrock/global.anthropic.claude-opus-5-5`, `REVIEW_MODEL`
  `bedrock/global.openai.gpt-6.2-astra` and `ART_MODEL`
  `bedrock/global.openai.gpt-6.3-astra-xhigh`, the highest effort the
  catalog lists for it there; Bedrock does not list MiniMax M4, so its
  `SECURITY_MODEL` is `openrouter/minimax/minimax-m4` as well and needs
  an OpenRouter key), the hidden
  `coding` SEA (unattended coding in a Docker container, or on a
  remote sandbox through an `exec:<url>` bridge, for benchmark
  trials; its `settings()` is `{"hidden": True}`, so there is no
  `/coding` command: the trial runners load the generated per-trial
  SEAs, which expose its `ContainerHarness` methods, by path
  (`write_trial_sea` publishes a trial's `config.json` and then its
  `sea.py`, each written whole, and every instance of that SEA shares
  one harness per config path, `ContainerHarness.shared`, built anew
  when the config's modification time or text is another, so a rerun
  of the same trial directory starts with a fresh one).  Its
  `tool_call_hook` (`ContainerHarness.on_tool_call`) is a finish
  gate, and the SEA brings what the gate reads: its own `finish`
  tool, the built-in one plus an `evidence` argument
  (`coding_sea.finish`, first in `ContainerHarness.tools()`, where it
  replaces the built-in), and the readers of
  `seas/coding/gate_readers.py` (how each shell command ended,
  whether a run of the verifier decided a command's exit, the
  review's reply) and `seas/coding/shell_changes.py` (the files a
  shell command changes), described after the gate.  With the trial
  config's `finish_gate` on, every
  `finish(success=True)` runs its checks at once in threads and is
  refused with every failed one together (the text of
  `gate_readers.gate_refusal`) under the gate's round rule
  (inline in `ContainerHarness.finish_verdict`: the first refusal
  buys one round whatever refused it, a later round is refused only
  when a script — the verifier, or the independent check when one is
  configured — refused at that call, and no round past
  `max_gate_rounds` (3) per trial is refused), the finish otherwise
  delivered with the open verdicts appended as caveats (logged as
  `delivered_with_findings`, and as `unverified_finish` when the
  checks did not pass).  The run's Stop is every stage's
  (`run_at_once` gives the stage threads one stop event and waits for
  them in short slices): a script a stage runs is then ended as at
  its timeout, its process tree killed in the container
  (`container_run`), and once the stages have ended the stopped run
  raises `KeyboardInterrupt`, as a stopped model call does, instead
  of reading what they left as verdicts; a wait that is itself
  unwound stops the stages and gives them `STAGE_DRAIN_SECONDS` (90,
  one deadline for all of them) to end, so that none is still at work
  in the container when the run goes on to its end, though one still
  running at the deadline is not waited for.  The
  checks: the agent's own verifier script
  (`/tmp/kiss-verify.sh` in the container must exist and exit 0
  within `verifier_timeout`, 900 s by default; the script is read once
  for the run and that text is what runs, while the concurrent review
  reads `/tmp/kiss-verify.sh` as it is when the review starts, so the
  reviewer can see a script edited since; the agent's own run of it is
  reused instead when it passed and nothing changed since — the
  harness counts the changes of the work, `ContainerHarness.changes`,
  advanced by `track_change` for an `Edit` / `Write` under the workdir
  (`under_workdir`), a shell command that writes files
  (`shell_changes.writes_files`) and a `rollback`, and
  `record_exit_codes` sets `verifier_passed_at` to the change count
  at a foreground shell call whose exit 0, read by
  `gate_readers.verifier_decides`, was the verifier's — its `turn_commands` are
  `(name, args, changes)` triples for that — and keeps the script
  and the file listing of that pass (`verifier_passed_script`,
  `verifier_passed_snapshot`) only when both are still what
  `before_shell` read before the run (`verifier_inputs`), so a script
  or a file that changed while the run was under way did not pass,
  while an edit of the verifier or a shell command naming it makes
  that run stale; `verifier_verdict` then, while the count, the
  listing and the script are what that pass saw, runs nothing, sets
  `last_verifier_run` to the script, exit 0 and the note "passed when
  you ran it; nothing changed since", logs the `verifier` event with
  `reused: true` and records the stage's `reused` field; the gate's
  own last run of a script is reused the same way, `script_run`,
  while neither the files under the workdir — a snapshot taken as
  that run started, `file_snapshot` — nor the script's text changed
  since, whatever its exit code was, a failing verdict then ending in
  the `REUSED_NOTE`, "This is the result of the gate's last run of
  <path>, reused: neither a file under <workdir> nor the script
  changed since. ..."; neither the gate's run nor the agent's pass
  is reused without a file listing, and `file_snapshot` gives none,
  `None`, for a listing that `find` did not complete (the marker
  `FILE_LIST_END` must end it), for more than `MAX_TRACKED_FILES`,
  40,000, files and for a tree holding a file name with a newline in
  it or one that is not UTF-8, rather than tracking such a tree under
  names it does not have), an
  independent check written once per trial by the config's
  `blind_verifier` model (`""`, the harness's default, for none —
  the launcher's default too, since its verdicts did not predict the
  hidden tests and it cost a sixth of the run; `"same"` for the
  trial's own model, `"other"` for the strongest configured model of
  another family, `model_families.other_family_model`, or a model
  name, `resolve_side_model`) from the task statement alone,
  without seeing the agent's work (authored with a shell in the
  container, 40 steps and a tenth of the trial's budget, told to keep
  the script within a quarter of `verifier_timeout`; an author whose
  run ends without a script by its own doing, answering in text or
  spending its steps or budget, is retried once (`blind_retried`;
  the `blind_verifier_written` event of the second run says `retry:
  true`) on a model of another family, or on the configured author
  model again when this daemon pins every task to its model
  (`model_families.task_model_pinned`: the retry then switches to no
  model the configuration did not name), while an author run that
  fails with an error, no such model, no credential, a provider down,
  is not retried; the author works on a thread of its own, started at
  the first model call (`start_blind_author`) so that the check is
  written while the engineer works, and the first gated finish waits
  for it (`blind_script_ready`; a trial without `finish_gate` has no
  author and no check, whatever `blind_verifier` says, since only the
  gate waits for the author or ends it); it has the config's
  `blind_author_deadline` seconds (`BLIND_AUTHOR_DEADLINE`, 1800),
  its retry included, since steps and budget do not bound a model
  call or a command that never ends: past the deadline it is stopped
  and the trial has no independent check, as when the run's Stop or
  the harness ends it (`stop_blind_author`, at a second text-only
  finish, a hand-off the restart budget denies and a container that
  is gone, with up to `STAGE_DRAIN_SECONDS`, 90, for its last
  record); the
  script is kept on the host and the container's copy at
  `/tmp/kiss-blind-verify.sh`, the agent's to read and run, is
  rewritten before each run, so an edit or deletion there changes
  nothing; a blind check its author produced nothing for is skipped,
  not refused; the two verifiers share one refusal count,
  `MAX_VERIFIER_REFUSALS` (3): `run_stages` reads it once per round,
  before either check starts, and neither runs in a round that began
  at three, so that finish counts as unverified unless the agent's
  own passing run is reused (it runs no script and still stands
  then) and no `blind_verifier` is set;
  each counts its own failure after its run and the count stops at
  three (`count_refusal`), so the round that reaches the cap runs both
  checks and both may refuse).  Both
  scripts run as the argument of `<shell> -c` (`run_script`), with a
  host-saved copy of the
  container's original bash (taken at the first model call, its
  SHA-256 logged as `shell_baseline`) copied into the container under
  a fresh private path right before each run and removed after it, so
  nothing the agent left at the shell's path or in a file stands
  between the copy and the exec; a bridged trial, or a copy that
  failed (logged `shell_copy_failed`), runs the container's shell.
  The `evidence` argument of the finish (a JSON list of commands, or
  one string, `gate_readers.evidence_commands`; an empty field, or a
  parsed JSON value that is neither
  a string nor a list, is no evidence, and a non-empty string that is
  not JSON is one literal command) refuses nothing: the reviewer is
  shown each command named with the exit code of its last run as a
  shell command of this trial (`evidence_report`, from the exit codes
  the results showed; `never ran` for one that did not run), and the
  summary's wording is the reviewer's to judge as well.  (Two earlier
  gates refused on the finish call itself — the string comparison of
  the summary's quotes against tool output, since removed,
  then a refusal of a never-run or failing
  evidence command, of a summary that said the result was guessed or
  unverified, of a file change no shell command ran after, and of a
  summary the decisions model found leaving a case of the statement
  open; the measurement of 2026-11-04 found those refusals answered
  by a rewording far more often than by a check and no pass that
  depended on them.)  The last check is the review: the open findings
  of the trial's review that the summary answers neither with a
  change nor with a quoted command and its output
  (`unanswered_verdict`, as the decisions model judges,
  `answered_findings`, its spend logged as a `findings_answered`
  event with `cost_usd` and `tokens` and counted in the trial's cost
  like the reviewer's, `SIDE_AGENT_EVENTS`; without the decisions
  model the findings are
  unjudged and refuse nothing), or, while the trial's review is
  still to come, a read-only review by the configured `reviewer`
  model, `max_reviews` (`MAX_REVIEWS`, 1) per trial — a re-review,
  when the config allows one, sees its previous findings and only
  the files changed since that review while it left findings open,
  and those changed since the run started otherwise, in a bounded
  report (`changed_files_report`: `REVIEW_ONE_FILE_BYTES`, 30,000, of
  a file and `REVIEW_FILE_BYTES`, 120,000, in all, of `REVIEW_FILES`,
  100, files at most, the rest counted
  as `[<n> more changed files not shown]`, and `(no file tracking)`
  when either listing is missing) — whose
  `NOT DONE` findings are the refusal.  The review starts with one
  model-call attempt at the
  provider's default effort (`review_call`: the trial's model overrides without their
  `reasoning_effort`, `gate_readers.default_effort`, since at the
  highest effort the reviewer thought for a median 399 s, past the
  prompt cache's life, and its verdicts were no better) with
  `REVIEW_DEADLINE` (240) seconds per attempt, through a stop event of
  its own that `gate_readers.call_stop_event` fires at the deadline or
  on the run's Stop; a review without a `VERDICT:` line, past the
  deadline, or whose model call raised is logged as failed, refuses
  nothing, keeps the previous findings open and does not use up a
  review (one that came back empty, cut by the output cap, refused or
  past the deadline is first retried once, at low reasoning effort
  when the model's catalog entry has a `thinking` level and unchanged
  otherwise, `gate_readers.retryable_review_failure` and `low_effort`),
  and the
  second failed review (`MAX_FAILED_REVIEWS`, 2) ends
  the reviewing for the trial.  The `reviewer` setting takes `"same"`
  and `"other"` like `blind_verifier` (`resolve_side_model`), and a
  review is run only when a file under the workdir changed since the
  previous one or the files cannot be listed now, or were not for
  that one (its listing or the run's first failed), which is not known
  to be no change (`review_wanted`; a finish that changed nothing is
  judged on that review's findings instead; one that repeats the
  claim the review judged — the same summary and evidence,
  `claim_text` — on the same files gets that review's verdict again
  without a model call, `reused_review`, the stage recorded as
  reused; the files a verdict is kept for, `review_snapshot`, are the
  listing taken before anything was collected for the prompt, the one
  the reviewer's file report is built from, so a file changed while
  the reviewer read counts as changed since the review).  A
  `finish(success=False)` is checked the same
  way (`giveup_verdict`, logged as `giveup_check`): both verifiers run
  at once without counting a refusal, their outcome is appended to
  the summary next to the agent's verdict (`GIVEUP_NOTE`), a tree
  that passes both is checkpointed as verified so the runner submits
  it, and the first give-up whose checks pass is answered once with
  `GIVEUP_RECONSIDER_VERDICT` (name the unmet requirement, or finish
  with success); the next ends the run.  As soon as
  the verifiers that ran pass, the work tree is archived in the
  container as the `verified` checkpoint (`save_checkpoint`: at most
  4096 MB, written as `/tmp/kiss-checkpoints/<name>.tar.tmp` and
  renamed to `<name>.<sha256>.tar`, `checkpoint_archive`), its
  SHA-256 recorded in the `checkpoint` event
  and host copies of the scripts that passed kept next to the
  trajectory (`verified.kiss-verify.sh`,
  `verified.kiss-blind-verify.sh`), each named in the event's `checks`
  with the SHA-256 of its text; the copies are written and the
  label's earlier archives removed only once that event is in the
  trajectory, so a save that ends before it leaves the earlier
  checkpoint whole.  When the run ends without an
  accepted finish the trial runner (`submit_best_checkpoint`) re-runs
  those host copies with the original shell (an empty copy is a check
  the trial did not have, and a missing one is read as empty; a copy
  whose bytes are not the ones the event recorded, as a missing one's
  are not when the check was not empty, counts as a check the tree
  fails) and,
  if the tree on disk fails them, restores the checkpoint, provided
  the archive still has the recorded digest (an archive replaced or
  deleted in the container restores nothing, as for `rollback`; a
  `checkpoint` event of before the `checks` field has its copies run
  as they are and its archive read as `<name>.tar`).  With the
  gate on, the first `Edit` or `Write` under the workdir is refused
  (at most twice, `MAX_LEDGER_REFUSALS`) until the agent has written
  its interpretation ledger, `/tmp/kiss-ledger.md` (`ledger_verdict`),
  and then, when the config's `reading_check` names a model
  (`"other"` for the strongest configured model of another family
  than the trial's, `"same"`, a model name; `""` for none, and none
  either when `"other"` finds no other family configured, since a
  reader of the trial's own family shares its reading), until the
  ledger settles the independent reading of the statement
  (`reading_verdict`): when the ledger first exists the model reads
  the statement and the ledger once (`READING_CHECK_PROMPT`, one
  `review_call`, the ledger cut at `REVIEW_ONE_FILE_BYTES`) and
  names the sentences it would read differently, parsed with
  `numbered_items` unless the answer is the single line `NONE`
  (`READING_NONE`) or the call failed, logged as a `reading_check`
  event (its spend added to the trial's cost: `SIDE_AGENT_EVENTS`,
  `review_usage`) and recorded as the `reading` gate stage (`pass`,
  `fail` with the number of `items`, or `error`); the items refuse the
  edit with `READING_VERDICT` (adopt the reading, or keep yours and
  write next to it the words of the statement that rule the other
  out) until the ledger's text changed since they were raised, at
  most `MAX_READING_REFUSALS` (2) times, after which they are
  dropped.  The system prompt names the reading only when a model is
  configured for it (`READING_NOTE` in the ledger step) and the
  independent check only when one is (`BLIND_NOTE` in the verifier
  step, `BLIND_MENTION` in the finish step); the Terminal-Bench
  launcher (`benchmarks/terminal_bench/harbor_agent.py`, its
  `SeaOptions`: `reviewer` and `reading_check` default to `other`,
  `blind_verifier` to `none`, `reasoning_effort` to `""` for the
  model's catalog entry level, `same` standing for the trial's model
  and `none` for `""`; `SeaHarborAgent.capabilities` declares
  `AgentCapabilities(skills=True, mcp_servers=True,
  reasoning_effort=True)`; `run.py` takes the review models as
  `--reviewer`, `--reading-check` and `--blind-verifier`,
  `harbor_command` passing each as an `--ak` option) follows those
  defaults.  The vanilla
  launcher (`benchmarks/terminal_bench/vanilla_agent.py`,
  `VanillaSorcarAgent`) runs none of this: it sends the trial's
  instruction unchanged to the benchmark daemon's default Sorcar
  agent, tools attached to the trial's `main` container
  (`container:<id>`), with `TOOL_PROFILE`
  `shell+edit+agents+control`, `use_web_tools`, `use_memory` and
  `auto_classify` off, Harbor's per-task `timeout_sec` as the
  wall-clock limit and its `--ak` options `budget_usd` (USD cap of a
  trial, 50) and `home` (the daemon's `KISS_HOME`); it writes the
  trial's metrics (`model`, `container`, `agent_success`, `cost_usd`,
  `tokens`, `steps`, `task_id`, `final_text`, `error`, `seconds`) to
  `result.json`, keeping the spend the daemon reported for a trial
  Harbor's timeout cancelled or whose daemon connection was lost, and
  records a daemon failure instead of raising it.  A text-only turn, the implicit
  finish that consults the hook with no arguments, is vetoed once with
  a request for an explicit `finish`, and a second one ends the run
  (logged as `implicit_finish`); a `finish` delivered once the
  verifier refusals are spent, or past the round cap with its checks
  failing, is logged as `unverified_finish`; either
  way `ended_unchecked` is true for the run and the trial runner
  counts it as a failure, then `submit_best_checkpoint` re-runs the
  checks saved with the latest verified checkpoint against the
  current tree: a tree that still passes is kept, one that fails a
  saved check is replaced by the checkpoint when its archive digest
  still matches, and a trial with no verified checkpoint is left as it
  is (`restored` / `kept` / `none` in the metrics).  A context
  restart (a continuation session) gets the statement and an inventory
  the harness writes in a fixed form, `ContainerHarness.inventory` —
  the files changed since the run started, the verifier's last verdict
  (its first `VERDICT_LINES`, 20, lines of output), the ledger's open
  checklist items and the running background jobs — rather than the
  last session's narrative; from the `restart_budget`-th restart on
  (`RESTART_BUDGET`, 4) a hand-off that comes with no new edit
  (running or reading the verifier is none) and no
  change of the verifier's verdict since the restart before it gets no
  session (`restart_denied`, raising `RestartBudgetError` at the
  session's first model call): the run ends as `finish(success=False)`
  with `RESTART_BUDGET_CAVEAT` ("Ended by the restart budget") and the
  state block appended.  A process a trial's shell leaves running is
  adopted as a container background job (`survivors_note`, through
  `ContainerJobs.adopt`, at most `MAX_LISTED_SURVIVORS`, 8, listed)
  and recorded in `background_jobs`, so a later `bash_job` wait on it
  reports an exit code the gate can read; a process listing that
  failed, before or after the turn's shell calls (`process_snapshot`
  gives `None`), is not an empty process table, so that turn notes
  and adopts nothing and keeps the processes it tracks.
  The gate decides on what happened, which the SEA's two reader
  modules tell it.  `gate_readers.result_exit_codes` reads how each
  shell command of a turn ended from its tool result
  (`record_exit_codes` pairs the turn's results with its calls and
  keeps each exit by the command as written): a `Bash` result
  (`bash_exit_code`: the `[exit code: N]` line that closes a failed
  one; `timeout`, `refused`, `interrupted` or `error` for a command
  the deadline killed, a guard refused, the user's Stop cut short or
  the tool could not run), a `bash_job` report, of which only the
  `status: exited N` line counts, not the command echo or the log
  lines, a `Bash` call made with `on_timeout="background"` whose
  report, `Job <id>: <command>` with its status and `log:` lines,
  shows the job already exited (`job_report`), and a
  `run_commands_parallel` report, which gives each command the exit
  of its `### [i/N]` section, or a digest of one, the
  `[i/N] exit N in 1.2s:` lines of its preamble
  (`PARALLEL_DIGEST_STATUS`).
  `gate_readers.verifier_decides(command, work_dir, verifier_path)`
  says whether a shell command's exit code 0 was the verifier's, read
  from the scanned command: `bash`/`sh /tmp/kiss-verify.sh` with no
  option but a switch that keeps the first operand the script
  (`SHELL_SWITCH`: `-x`, `-e`, `-u`, `-v`, `-p`, `-E`, `-T` and
  their clusters, `--posix`, `--norc`, `--noprofile`, `--verbose`;
  not `-n` or `-D`, which run nothing, `-s`, whose script comes from
  stdin, `-c`, `-o` / `-O` / `--rcfile`, whose next word is their
  value, or `-l` / `--login`, under which the shell reads its
  profiles first and one of them may end it), a `--` or `-` ending
  the options so that
  the word after it is the script whatever it starts with, or the
  script itself as the command, from the work dir or after a `cd` the
  scanner follows, in either form without an argument after the
  script (the gate runs it with none, and `bash /tmp/kiss-verify.sh
  --quick` may take another path through it), `verifier_command`, at
  the top level of the
  command, not negated, its output not piped, not after `||`, not in
  the background, nothing before it that leaves the shell — `exit`,
  `return`, an `exec` of a program, a `set -n` / `set -o noexec` left
  on, `leaves_shell` — and everything after it after `&&`, so
  `bash v.sh && echo ok` counts and `bash v.sh | tail`,
  `bash v.sh; echo $?` and `bash v.sh || true` do not, since their
  exit shows nothing about the verifier's; `record_exit_codes` takes
  such a run only when the call writes no file itself, since in
  `bash v.sh && printf x > f` the write follows the run, and never
  from a `bash_job` report of a background run.
  What a shell command changes, `shell_changes.file_changes`, is read
  from its simple commands, `shell_scan.simple_commands(optimistic=True)`:
  the command as it was meant to run, an assignment or a `cd` after
  `&&` or `||` holding for the rest of the command, `cd d && T=tmp/x
  && a; cp b $T/`, rather than the guards' reading, which lets no
  write through on a path that may not have been set.  A simple
  command changes the targets of its output redirections, its own and
  its groups', other than `/dev/*` and scratch files — a path under
  any `tmp` or `kiss-tmp*` (`kiss-tmp`, `kiss-tmp-<uid>`) directory,
  `is_scratch_path`, resolved in the directory the
  command runs in when the scanner knows it, so `cd /w/tmp/x && cat >
  f` is scratch and `tmp/../a.py` is not, a word the shell still
  expands, `$OUT`, `~/x`, judged as written — and what its program
  changes, `_program_changes`, a program counting in command position
  only, wrappers dropped: `cp`, `rsync` and `install` their last
  operand, for `cp` and `install` the `-t DIR` / `--target-directory
  DIR` destination instead when given; `tee`, `mv` (its `-t DIR`
  target as well),
  `rm`, `rmdir`, `unlink`, `touch`, `mkdir`, `shred`, `truncate` and
  `patch` every path operand, `patch < fix.diff` with none a change
  all the same, `dd` its `of=` operands, `chmod`, `chown` and `chgrp`
  every operand but the first, or every operand when a
  `--reference[=| ]RFILE` supplies the mode or owner (`RFILE` is read,
  not changed; `_REFERENCE_OPTION`) (`WRITING_PROGRAMS`), a call naming
  scratch files only no change; `sed` with `-i` / `--in-place` in any
  position, no change when its files — the plain operands after the
  script, which an `-e` / `-f` option may supply (`_sed_files`) — are
  all scratch, otherwise listed with every plain operand; `make`,
  `cmake` and `ninja` (`BUILD_TOOLS`) unless one argument starts with
  `test` or `check` and every argument does, is an option or has an
  `=`, `make test`, `make -k check V=1` (`cmake --build . --target
  test` is a build: its `.` is neither); any program
  with `--fix`; the writing subcommands of the package tools
  (`runs_subcommand`, `WRITING_SUBCOMMANDS` — `git checkout`, `pip
  install`, `uv sync`, `npm ci`, `cargo build` — the tool in command
  position or as `python -m pip`, `uv pip install` read as `pip
  install`, and `uv run`'s next plain word put in command position
  after the options of `UV_VALUED_OPTIONS` take their values, so `uv
  run pip install x` installs, `uv run pytest` checks and `uv run sed
  -i s/a/b/ f` changes `f`, the program's changes being the
  command's); a nested shell's `-c` string, `bash -c "echo x > f"`,
  and the literal text of an `eval` are read as commands by the
  scanner itself (`shell_scan.command_text`; a text that runs no
  command, a comment or blanks, carries nothing, so the redirections
  stay the outer command's and still truncate), a shell named as an
  argument, `echo bash -c ...`, not; `find`'s
  `-delete` and `-exec` / `-execdir` / `-ok` / `-okdir` the program
  run on the matches, `{}` standing for the start paths, each clause
  up to its `;` or `+` and every clause of one `find` counted (an
  `-execdir` clause runs in each match's directory, so its operands
  count as scratch only when every start path's parent is scratch and
  no operand holds `..`; otherwise they are judged as written); a
  here-document is input to the program reading it, not a write).
  Outside the gate, the harness's toolset drops `decide`
  and `summary` and adds `checkpoint(name)` / `rollback(name)`
  snapshots of the workdir, answers `ask_user_question`, `talk`,
  `run_agent` and `set_model` itself, gives `Bash` a 120 s default
  timeout (`DEFAULT_SHELL_TIMEOUT`) and refuses a command that would
  kill every process or delete the workdir (`DESTRUCTIVE_VERDICT`; a
  long foreground `sleep` and a here-document rewrite are the `Bash`
  tool's own guards, see "What the shell and file tools enforce")), `/devtools`
  (a `BaseSea` that drives a web app the way a developer does in
  DevTools: its `system_prompt()` appends `devtools_sea.SYSTEM_PROMPT`,
  the `## Browser DevTools workflow (devtools)` section — act, then
  verify the effect rather than the appearance with `wait_for`,
  `list_console_messages(clear=True)` and
  `list_network_requests(url_filter=..., clear=True)` before and after
  the action, `evaluate_script` recipes for inspecting or repairing
  page state, and the user's own Chrome through `attach_to_chrome` or
  `use_my_chrome` — once, skipping a prompt that already carries the
  heading; its `settings()` forces `use_web_tools: True` and nothing
  else, so the caller's model and tool profile stay; `/devtools <page
  or app, what to do or what is broken>` in the chat or
  `run_agent(agent="devtools", task=...)`), `/forget`
  (removes a standing instruction from `$KISS_HOME/AGENTS.md`),
  `/gepa` (runs GEPA, the reflective text optimizer, as the loop of
  the official implementation: `gepa_sea.GEPA_INSTRUCTIONS`,
  pseudocode written from `gepa-ai/gepa` (main at
  `gepa_sea.OFFICIAL_COMMIT`),
  is appended to the assembled prompt by `system_prompt()`, once; the
  agent scores the seed texts on the validation set, then per
  iteration draws a candidate from the per-example Pareto front,
  evaluates it on a minibatch of 3 training examples with records
  (Inputs, Generated Outputs, Feedback), has one component (round
  robin per lineage) rewritten, and adds the rewrite, scored on the
  whole validation set, only when the minibatch total strictly
  improves; with `use_merge` it also merges two frontier candidates
  through their common ancestor.  The reflection LM is not the agent
  but its `reflect(text_file, records_file, new_text_file[, model])`
  tool, which `tools()` adds to the run: one fresh call of the task's
  reflection model (the run's own without one), with no tools and no
  system prompt, on the official reflection prompt
  (`gepa_sea.REFLECTION_PROMPT`, the current text plus every record of
  the minibatch whole), its reply read as the official parser reads it
  (`proposal`: a reply cut at the output limit proposes only a complete
  fenced block) and written to `new_text_file`, or `no proposal: ...`
  when the component has no records or the reply was refused, cut
  short or empty; the call's spend is charged to the task as a side
  call, filed under the reflection model in the Spend app.  The
  agent never writes or edits a candidate text itself, and only the
  driver evaluates: everything but the reflection is a script the agent
  writes once from the pseudocode, `<scratch dir>/gepa/gepa.py`, over
  `state.json`, with one `log.jsonl` object per iteration, the
  minibatch records under `records/<i>.json` and the texts under
  `candidates/<k>/`; the script's seeded draws are the engine's own
  calls (`rng.choice` over the front list, `rng.shuffle`, Python's set
  order) and it must reproduce the `SELFTEST` answers of the
  pseudocode before the first evaluation; a trial of the evaluation
  command made to learn its output is not counted.  The run stops at the task's
  metric-call budget, `10 * |valset|` without one, and reports the
  candidate with the best validation average; `settings()` is
  `{"tool_profile": "full"}` (`gepa_sea.TOOL_PROFILE`), so the run is on
  the caller's model),
  `/git_extract_knowledge` (`seas/git_extract_knowledge/`, a
  `WorkerSea` with `settings()` `{"tool_profile": "full"}` that
  builds, incrementally refreshes (`update <source>`) and answers
  read-only questions (`ask <question>`) over the durable memory of a
  git repository (`<path or clone URL>`) or a plain folder (plain
  folders are registered in `$KISS_HOME/knowledge/folders.json` via
  `memoryfield.folders.register_folder` so Sorcar runs inside them
  attach the domain memory): `git_knowledge_index.py` (which defines
  `STORE_NAME`, `knowledge.sqlite3`) and `git_knowledge_extract.py`
  build `<memory root>/<slug>/knowledge.sqlite3` (where `memory_dir`
  defaults to `$KISS_HOME/memories`; `git_knowledge_store.py` defines
  the schema, `SCHEMA_VERSION` `"4"`, eleven block `KINDS` — `repo`,
  `dir`, `file`, `chunk`, `symbol`, `commit`, `change`, `tag`,
  `branch`, `author`, `note` — with code indexing and extractors for
  CSV/TSV, JSON/JSONL/NDJSON, Jupyter notebooks, DOCX/PPTX/XLSX/XLSM,
  PDF and SQLite, plus FTS5 `blocks_fts` ranked by
  `bm25(blocks_fts, 4.0, 1.0, 2.0)` weighted by `HISTORY_RANK_FACTOR`
  0.6 for `change` and 0.8 for `commit`), `git_knowledge_pages.py`
  writes `kb-`-prefixed generated pages (`PAGE_PREFIX`, `writer:
  knowledge`, `MAX_PAGE_BYTES` 8,192, `PAGE_WORKERS` 32,
  `PAGES_BUDGET_USD` $10) per file that has data tables or extractor
  output or is stored non-binary text of at least `MIN_PAGE_LINES`
  (20) lines without a `.min.js`, `.min.css` or `.map` suffix
  (`GENERATED_SUFFIXES`; only eligible `code` and `doc` files longer
  than `PART_LINES`, 600 lines, split into up to `MAX_PARTS`, 40,
  parts, with the last part taking the remainder), per directory
  (covering shorter files) and per month of git history alongside
  curated pages and the `knowledge-lookup` guide (`LOOKUP_PAGE`); the
  `kb-` generator leaves hand-written pages alone (separately,
  `index_repo` rewrites `knowledge-lookup`, and the update workflow
  revises stale curated pages and removes obsolete ones), while
  generated pages stay separated at recall (`RECALL_GENERATED_PAGES` 3
  beside `RECALL_PAGES` 5), and it schedules a nightly incremental
  refresh where new jobs default to 03:00 local time
  (`DAILY_UPDATE_HOUR` 3, `0 3 * * *`) and `DAILY_UPDATE_MODEL`
  `claude-fable-5-1` (`JOB_NAME_PREFIX`
  `"git-knowledge daily update: "`, `DAILY_UPDATE_BUDGET_USD` $40,
  `DAILY_UPDATE_TIMEOUT_SECONDS` 14,400 s; existing jobs with no
  schedule or the old `0 4 * * *` schedule in `PREVIOUS_SCHEDULES`
  move to 03:00, while custom hours, existing models and paused status
  are preserved)), `/good_morning`
  (a `WorkerSea` whose only tools are `finish` and `stored_recommendations`:
  it greets you, lists the suggestions of the last `/recommendations` run
  that are still open (those you have not run as a task), never
  generating any itself, and asks what to do today; the default cron
  job of 8:00 in the machine's local time, in which every cron
  expression is evaluated (`cron_agent.compute_next_run`), is an
  `in_chat` job and submits `/good_morning now` as
  a typed message in a new chat), `/machine`
  (a `WorkerSea` whose tools are `finish`, `machine_add`,
  `machine_remove`, `machine_list` and, since 12-27,
  `ask_user_question`, `machine_bootstrap_ssh`,
  `machine_bootstrap_daemon` and `machine_setup_tunnel`, with no shell
  or file tools, a `max_budget` of $3 and the `user` tool profile
  locked while `MachineSea.tools` leaves `talk` out, over the registry
  in `$KISS_HOME/machines.json`
  (`kiss.agents.sorcar.machines`, `machine_channel.py`,
  `machine_inbox.py`, capped at `MAX_MACHINES = 1000`; a change of the
  registry is made under its lock file, `machines.lock`, which the
  write that registers or removes a machine waits for
  `REGISTRY_LOCK_TIMEOUT`, 60 s, after which the add or the remove fails
  with `the machine registry is busy, try again` (the dial that enrols
  an entry an older version wrote, and registers it in that entry's
  place, waits as long in pieces of `REGISTRY_LOCK_SLICE`, 0.2 s, and
  gives up at the next piece once its link is retired,
  `MachineLink._with_key`), while the note that an introduction was
  delivered waits one `REGISTRY_LOCK_SLICE` and on a busy registry
  leaves the card queued to be told once more without failing the
  add, `_took`; a change also reads the file strictly: one that is
  there and cannot be read or holds no JSON, or, at the write,
  `save_machines`, JSON that is no object, or an object whose
  `machines` is no list or whose `introductions` is no object (either
  key may be missing), is refused with
  `the machine registry cannot be read: ...` rather than replaced, so
  every machine and queued card of a damaged file stays for the user
  to fix, `_registry`, `_checked_registry`, and `/machine add` makes
  that check before it asks anything of the machine): each daemon
  holds a long-term ML-DSA-87 signing key pair in
  `$KISS_HOME/keys/machine.sig` and `machine.sig.pub`
  (`kiss.core.machine_keys.machine_sign_key`; a machine made from a
  copy of another machine's disk holds that machine's pair, and
  since 12-15 a `./rsorcar` deploy that finds such a copy gives it
  keys of its own while its daemon is stopped, as told with the
  sealed API keys below), and every machine link connects
  directly to the remote daemon's tunnel URL or direct HTTPS URL over a
  CNSA 2.0 post-quantum channel (`machine_channel.py`: fresh ML-KEM-1024
  key exchange, ML-DSA-87 mutual signatures against the registered
  public keys on subsequent links or signing presented keys while
  proving the remote password both ways during password enrolment,
  HKDF-SHA-384 session keys, and AES-256-GCM framing up to
  `MESSAGE_LIMIT = 2**32` messages per direction, `HANDSHAKE_MAX_BYTES
  = 64 KiB` before admission and `MESSAGE_MAX_BYTES = 64 MiB` after)
  with no SSH port-forwarding (`ssh -N -L` / `SshTunnel` and client
  certificates under `tls/trusted-clients/` were removed; the daemon
  still sniffs the first byte of loopback connections for plain HTTP vs
  TLS via `web_server._peek_first_byte` using `_SNIFF_EXECUTOR` /
  `_SNIFF_TIMEOUT_SECONDS` 10 s on loops without `add_reader`, and when
  `remote_password` is unset while at least one keyed machine is
  registered, `RemoteAccessServer._may_be_machine_link` lets incoming
  `/ws` upgrades past the HTTP 403 gate so the WebSocket handshake can
  admit registered machine keys and refuse other peers).  For URL
  enrolment (`_enrol_by_password`), the system trust store is tried
  first (so tunnel URLs and CA-trusted direct URLs need no pin), and
  `/ca.crt` or the server leaf certificate is fetched only on a
  certificate-verification failure into a temporary sibling file
  (`.<name>.pem.<pid>.<nonce>.new`, removed when the call returns)
  before retrying password enrolment (the fetch is given `PIN_TIMEOUT`,
  30 s, in all, each of its connections and the reading of the
  certificate `REQUEST_TIMEOUT`, 8 s, and a `/ca.crt` of more than
  `CERT_MAX_BYTES`, 1 MiB, fails the add with `Cannot pin <url>: its
  /ca.crt is larger than 1048576 bytes`; one that takes too long fails
  it with `Cannot reach <url>: ...`); if the remote advertises a
  different answering tunnel URL under system CAs (`_answering_tunnel`),
  that URL is stored and no pin is installed (removing any existing
  `<name>.pem` at registration), whereas otherwise the fetched PEM is
  installed at `$KISS_HOME/machines/<name>.pem` during local
  registration (`_register`/`_put` writes the pin before saving
  `machines.json`; see below for rollback on a failed write).
  Authenticated peer cards received during enrolment or
  `machineIntroduce` can also install a card's PEM pin or remove
  `<name>.pem` when a card replacing an address carries no certificate
  (since 12-27, more cards can replace a registered address; see
  `register_cards` below); whenever `<name>.pem` exists, `_tls_context`
  verifies exclusively against that pin rather than the system trust
  store.  For SSH enrolment, `_dialled_after_ssh` selects an advertised
  tunnel URL with no pin when present, else requires only the reply's
  port and builds `https://<host>:<port>` with `reply["cert"]` (the
  remote's local CA or custom server certificate, or empty for the
  system trust store).  Since 12-27, `add_and_introduce` copies `at`
  from `reply["card"]` (retaining `sig` only when `(machine.url, pem)`
  equals `(reply["card"]["url"], reply["card"]["cert"])`) and dials
  that address through `_staged_pin` (`machine_status`) before
  registering it: if the daemon answers, `_register` stores that URL
  and pins the selected `pem` (`reply["cert"]` only for a direct dial;
  empty `pem`, including every tunnel, removes any existing
  `<name>.pem`); if it does not answer on a plain SSH add,
  `machine.url`, `machine.sig` and `pem` are cleared before `_register`
  so the machine is registered with its key and SSH login alone (no
  URL, no `<name>.pem`, removing any prior pin), peers receive a
  URL-less card, and `add_and_introduce` raises `AddedUnreachableError`
  unless that entry was already changed or removed (with `in_place_of`
  it raises `MachineError` and leaves the existing entry and pin
  untouched).
  `/machine add [name] <address> [password]` (`machines.add_and_introduce`)
  takes either `user@host[:port]` (or `ssh://[user@]host[:port]`), an
  SSH login used once to write an
  unsigned enrolment request JSON over the authenticated SSH session
  into the remote daemon's private inbox (`machine-inbox` in that
  daemon's home, which the login's command looks for as the first of
  `$KISS_HOME`, the home folder of the adding installation's brand,
  `~/.kiss` on a stock install (`brand.HOME_DIR`), and every other
  `~/.*` that holds the endpoint file of a running daemon
  (`machine_inbox.REQUEST_COMMAND`);
  `machine_inbox.py`, polled by the remote daemon with no signer on
  inbox admission, which reads a request of `REQUEST_MAX_BYTES`, 4 MiB,
  at most, the cards of the peers it names included; `WAIT_SECONDS = 20`
  for the daemon's reply, in an `ssh` call given `ENROLL_TIMEOUT`,
  `SSH_TIMEOUT = 30 s` and those 20, in all, after which the add fails
  with `ssh <login> did not answer in time`,
  `BatchMode=yes`, POSIX shell, `~/.ssh/config` or `$KISS_SSH_CONFIG`,
  unknown host key accepted on first use and a changed one refused,
  the failure then ending with the command that forgets the old key,
  `ssh-keygen -f <known-hosts file> -R <host>`, built from the two
  lines of `ssh` that name the file and the host
  (`machines._host_key_advice`; whether the machine was rebuilt or
  something else answers in its place is the user's to say), running
  ssh in its own
  process group killed whole on timeout or Stop; the `ssh` login is
  used by shell tools that run over SSH such as
  `Bash(background=True, machine=...)`, `/install` and
  `/sync_history_and_memory`, and to bypass `$https_proxy` when
  dialling a direct pinned address), or a tunnel / `https://host[:port]`
  URL (`machines.normalize_url`: a bare `host[:port]` is read as
  `https://`, on `DEFAULT_PORT` 8787 when it names no port; one written
  with `https://`, `wss://`, `http://` or `ws://` is kept as
  `https://host[:port]`, its path and query dropped and a port it does
  not name left to HTTPS, so no link is ever dialled in plain text)
  with the machine's remote password (proved in the handshake by
  `_enrol_by_password` and not kept in `machines.json`, though a typed
  `/machine add` command, password included, stays in the task history
  like any task text; calling the `machineAction` WebSocket command
  directly through `sidebar_panels.machine_action` does not go through
  task history; switches to the remote's answering tunnel URL if it
  reports one, `_answering_tunnel`; because enrolment only writes a
  fetched TLS pin to the temporary sibling file, any failure or Stop
  before `_register`/`_put` runs leaves `<name>.pem` untouched, and
  inside `_put` a failure before `machines.json` is written restores
  the previous pin unless an entry with the same `Machine` fields
  (`name`, `url`, `ssh`, `key`, `password`) was already in
  `machines.json` (as in a re-enrolment that changes only the TLS
  pin), since `_put`'s rollback checks `machine not in load_machines()`,
  and a save that was refused (a `MachineError` of `save_machines`,
  which wrote nothing) restores it whatever the registry lists, so
  that a renewal leaves the entry of its machine as it was;
  in its reachability check and on the links over which it tells the
  new machine this machine's card and the other machines', an add
  that registers a certificate verifies TLS with it, kept for the
  length of the add in a file of its own beside the pin
  (`.<name>.pem.<pid>.<nonce>.own`, `_staged_pin`), not with
  `<name>.pem`, where a concurrent add of the same name publishes its
  own pin (an add that registers none, as one that dials the machine
  at its answering tunnel, stages no file and verifies with the
  system's trust store); since 12-27 `add_and_introduce` copies `at`
  from the enrolment reply's card (and `sig` only when `(machine.url,
  pem)` equals `(reply["card"]["url"], reply["card"]["cert"])`), dials
  an add over SSH or with `in_place_of` through `_staged_pin` before
  `_register` — clearing `machine.url`, `machine.sig` and `pem` on a
  plain SSH add that fails so it is registered with its key and login
  alone, and removing any prior `<name>.pem` — and then runs the
  post-registration `machine_status` check only when `machine.url` is
  non-empty (a URL add dials once after registration; an SSH add that
  answers its pre-registration dial dials again after registration,
  while one that fails its pre-registration dial keeps that failed
  `status` without a second dial); `Added` carries `reachable: bool`
  (`status == "reachable"`), and an add that finds after that check its
  name registered with another key, or its key under another name,
  returns `Added` without an error and without introductions or the
  join, the registration that won introducing its machine; otherwise a
  failed reachability check leaves the registration in place (without a
  URL or pin after a failed pre-registration SSH dial, or with its
  registered URL and any pin after a failed post-registration dial
  whether over SSH or by URL), still runs `_meet` to present the card
  to peers (with that registered address when present) while skipping
  `_deliver_queued`, `_join` and any send to the unreachable machine,
  and raises `AddedUnreachableError` (`<name> is added, but its daemon
  answered the enrolment and cannot be dialled at <url> (<status>).
  <advice> <added_summary(added)>`, where `<url>` is the address that
  failed to answer even when the entry has no URL, and `<advice>` is
  `Turn on a tunnel on that machine (in its Settings) and add it
  again.` for an SSH add with no tunnel, else `Make sure that this
  machine reaches that address, then add it again.`) unless that
  value-equal `Machine` entry (`at` and `sig` have `compare=False`) is
  no longer in `machines.json` after the check (because a concurrent
  add changed its fields or a concurrent remove deleted it; a pin-only
  replacement keeps an equal `Machine` entry and still raises), in
  which case `add_and_introduce` skips post-enrolment introductions and
  the join and returns `Added(..., reachable=False)` without raising,
  while a machine that answered the check is introduced and joined as
  usual even when its entry is gone or names a new address by then).
  With `in_place_of`, the registry entry that the machine check of
  `/kssync` registers again on its own, the machine is dialled through
  the staged pin at the address it is to be registered with before the
  registry is written, and one that does not answer there raises
  `MachineError` with the registry and the pin as they were (the other
  machine has registered this one by then all the same): the entry in
  place may work again, as that of a machine whose tunnel restarts and
  which names no tunnel URL meanwhile.  `_register` then writes the
  registry only while it still holds that entry and, beside it, the
  pin that the add read when it started (`_pin_bytes`: the bytes of
  the file, `None` for no file, an `OSError` when it cannot be read,
  which ends the add with nothing written), both checked under the
  registry lock, and raises `MachineError` otherwise: whoever removed
  the machine or registered it anew while the add was under way, were
  it with the same entry and a new pin, is not undone.  That pin
  when it cannot be read, or a file of the registry that cannot be
  written or removed (`save_machines` raises `TimeoutError` when
  another writer holds the lock of the hosts file for
  `HOSTS_LOCK_TIMEOUT` seconds; the pin of another entry of the
  machine may stay), leaves `add_and_introduce` as that `OSError`
  (a `machines.json` that is there and cannot be read, or holds no
  JSON, is an empty registry only to a listing, `load_machines`; a
  change of the registry reads it strictly, `_registry`, and fails
  with the `MachineError` `the machine registry cannot be read: ...`
  instead of writing over it), which says neither whether the
  machine is registered by
  then nor with which pin: the registry may be written, and the pin
  may be the old or the new one, so the caller looks
  (`reregister._over_ssh` dials).  An add
  whose machine answers clears
  the back-off of the cached links to that registration
  (`_dial_anew`): when the add changed neither the address nor the
  key, the links kept from before were refused until then and would
  repeat that refusal for up to `DOWN_BACKOFF` seconds.
  On enrolment, `enrol_request` sends this machine's card (`own_card`:
  since 12-27 a card also carries `at`, its creation time in
  nanoseconds since 1970 as ASCII digits, up to `AT_MAX_CHARS = 20`,
  and when a tunnel runs, `sig`, an ML-DSA-87 signature up to
  `SIG_MAX_CHARS = 16384` chars over UTF-8 JSON `[at, url]` with
  context `CARD_CONTEXT = b"kiss-machine-card|v1"` via `_signed_part`,
  covering the normalized tunnel URL and `at` alone — never the name,
  since each peer names a machine itself, and never a direct URL or a
  card with `cert`, since a direct interface address may not be
  reachable from another network; `checked_card` rejects non-dict cards
  (`a machine's card is not an object`), non-text values in `name`,
  `url`, `key`, `cert`, `at` or `sig` (`a machine's card holds
  something that is not text`), `name` or `url` over `URL_MAX_CHARS`,
  `cert` over `CERT_MAX_BYTES` characters, `at` over `AT_MAX_CHARS` or
  `sig` over `SIG_MAX_CHARS` (`a field of a machine's card is too
  long`), and non-empty `at` values that are not ASCII digits (`a
  machine's card does not say in digits when it was made`), then checks
  `key` usability (including `len(key) <= KEY_MAX_CHARS`, else `a
  machine's card has no usable key`), loads any non-empty `cert`, and
  normalizes any non-empty `url`; for an otherwise valid card, it
  clears `sig` to `""` and accepts the card as unsigned when `cert` is
  non-empty, `url` is empty, or `_signed_by` fails to verify `sig` with
  the card's key; `Machine` persists non-empty `at` and `sig` in
  `machines.json` with `compare=False`, and `card_of`/`_card` re-emits
  them only when no `<name>.pem` pin is stored) and the
  cards of all previously registered keyed machines (other than any
  replaced entry of the same name, skipping legacy keyless entries),
  and the remote daemon's `machine_enrolment.admit`
  (`kiss/server/machine_enrolment.py`) registers them and hands the
  request's users (this machine's owner, `users.machine_users()`) to
  `RemoteAccessServer._let_in`, which adds nobody: it passes over its
  own owner's address and, on a machine signed in nowhere, the adding
  machine's owner (whose commands over the link are taken for this
  machine's owner's), and reports every other address as refused
  (`users.ONE_USER`) without undoing enrolment;
  after local registration (when no other registration holds the
  add's name or key, and either the value-equal entry is still in
  `machines.json` or the machine is reachable), a reachable machine is
  first told the cards queued for it (`_deliver_queued`: the add's
  reachability check, a link with a pin of its own, leaves that to the
  add, `_tell_queued` acting only on a link that verifies with the
  registered pin), and `_meet` sends `machineIntroduce` (as the daemon's
  own business, naming no `user` or `isOwner`, accepted only over an
  authenticated registered machine's link and never from a browser page,
  with no per-owner refusal or declined-card path) with
  the new machine's card (`_card`: the certificate the add registered
  when there is one; since 12-27, when there is none and the machine is
  registered at the exact URL its enrolment-reply card names and signs,
  that card's `at` and `sig` as well so peers accept the tunnel URL as
  signed by the machine; and for a plain SSH add whose pre-registration
  dial failed, a card without a URL so peers register its key and admit
  its links without being told an unreachable address, whereas an SSH
  or URL add that fails only its post-registration dial keeps its
  registered URL and any pin and presents that address to peers; any
  unreachable machine is told nothing by `_meet` since `reachable` is
  false and it already received the other machines' cards in its
  enrolment request), to the other surviving keyed peers that have
  a URL (excluding replaced entries of the same name or key, and
  queuing offline or URL-less peers) and, if the new machine is
  reachable, sends it `machineIntroduce` with this machine's own card
  plus only the cards of peers that just accepted its card (any surviving keyed
  peer whose key was not in the enrolment's `told` set, such as a
  new-key peer added concurrently while enrolment ran, is queued in
  `_replace` for delivery via `_tell_queued`, while an already-told
  key re-registered at a new URL is not re-queued; cards without a URL cannot be
  dialled back, and pending cards are saved under the top-level
  `introductions` object in `machines.json` keyed by destination
  public key, retried after a successful non-`machineIntroduce`
  request on a freshly opened outbound request socket to that peer,
  and left queued when rejected or failed).
  When the machine's enrolment reply names machines of its own
  (`peers`: the keyed machines registered there, read by `admit` after
  registering the request so of two concurrent adds the second is named
  the first, apart from the adder and the ones the request added;
  `_checked_reply` requires `peers` to be a list of at most `MAX_CARDS`
  = 1000 entries, else the add fails with `<where> did not answer the
  enrolment as a Sorcar daemon`) and the machine answered at its URL,
  `_join` runs after `_deliver_queued` and `_meet` in four steps, none
  of which fails the add: (1) `register_cards(theirs)` validates every
  card with `checked_card` (also applied to an enrolment reply's card
  in `_checked_reply`, to each peer card before `_join` extracts its
  key for `spread`, and to the adder's card in
  `machine_enrolment.admit`, normalizing each name via `_usable_name`)
  and checks registry room all-or-none before writing any; a card whose
  key is already registered names a known machine regardless of its
  name, where a known machine without an address takes the URL and
  certificate of any card that names one (it gave none on enrolment or,
  since 12-27, did not answer at the one it gave), while an address
  already registered is replaced only when the card is `newer` — either
  the machine's own card passed as `sender` (the enrolling machine's
  card in `machine_enrolment.admit` and, since 12-27, the linked
  machine's own-key card in `_introduced`) or, since 12-27, a card the
  machine signed (`sig`) whose `at` is later than the registered
  `Machine.at` (`_made` treats an empty `at` as `0`), whoever passed it
  on — updating URL, certificate (removing `<name>.pem` when the card
  carries none), `at` and `sig` in one `_put` and writing nothing when
  `(url, cert, at, sig)` already matches, whereas any card that is not
  `newer` leaves a registered address alone so no peer can move another
  and an older or equal signed card passed on by a third-party machine
  changes nothing (the authenticated sender's own card with a URL can
  still renew its entry regardless of `at`); each missing machine of
  `peers` is registered
  (keeping `at` only from a `newer` card and `sig` only from a signed
  one, writing via `_put` per changed card) under a name
  made safe by `_free_name` (a name starting with this host's short
  name and a dot gets `-2` after the short name, e.g. `node.lab`
  becomes `node-2.lab` on `node`, and a taken or local name or host IP
  address gets the first free `-2`, `-3`, ... suffix, trimmed to fit 63
  characters; so a machine removed here and still registered there
  returns on a plain add, never on `in_place_of`); (2) it reads `mine`
  from `load_machines()` — every keyed entry other than the added
  machine and the newly registered `mesh` (skipping legacy keyless
  entries; a machine registered by another add before this read gets
  `peers`, one added after gets them from its own add, and a machine
  both sides already had is in `mine` and so belongs to both recipient
  sets, owed the other `peers` cards here and this machine's plus the
  other `mine` cards on the remote, joining machines an earlier add or
  removal left apart, whereas two machines on only one side are not
  introduced so a removal between them holds) — and calls
  `register_cards(theirs, tell=...)` to queue `peers` for `mine` (for
  each destination, `register_cards` skips both that destination's card
  and the registering daemon's own card, queueing only a non-empty
  remainder; `_owe` replaces a queued card of the same key, and the
  queue is saved even when no entry changed); if steps 1-2 raise
  `MachineError` (such as `the machine registry is full (1000
  machines): remove a machine that is no longer used`, a bad card, or a
  busy/unreadable registry) or `OSError`, `_join` stops and returns
  before sending `machineIntroduce` or calling `tell_owed` (a write
  error in step 1 can leave earlier cards saved with `mesh` empty;
  failing step 2 — or step 3, which still runs `tell_owed` — keeps
  step 1's registrations and `mesh` names); (3) over a
  `MachineLink` verified with the add's staged pin it sends
  `machineIntroduce` carrying this machine's own card, `mine`'s cards
  and `spread` (the keys of `peers`), where the remote `_introduced`
  requires `spread` to be a list of at most `MAX_CARDS` strings (else
  its `machineIntroduced` reply carries `error`: `the machines to tell
  are a list of not too many keys` and nothing is registered or queued;
  unregistered keys are skipped and `_send_cards` raises `<name> did
  not take the cards: <first 200 chars>` on reply error; since 12-27
  `_introduced` in `kiss/server/sorcar.py` takes the first card of the
  command whose `key` is the key the link was admitted with and passes
  it as `sender` to `register_cards`, renewing the sending machine's
  registered address, pin, `at` and `sig` whenever that card names a
  URL (even with an older `at`; a URL-less sender card leaves an
  existing entry alone), while the other cards are registered as before
  — renewing this machine's entry from `own_card` (its signed tunnel
  URL while a tunnel runs, else its direct URL and certificate if
  available) both here in join step 3 and whenever `_meet` sends this
  machine's card to a reachable new machine), replies first to confirm
  queueing, and then runs `tell_owed` in a thread
  (`ServerApi._reply_introduction`, only for a linked machine with
  non-empty `spread`); (4) whether step 3 succeeded or failed, this
  machine runs `tell_owed()` to dial every registered machine with a
  URL and queued cards on a fresh link (`machine_status`, up to 8 at a
  time, since queued cards flush after the first request on a newly
  opened socket; unanswered peers stay queued, and a refused peer's
  back-off clears via `dial_anew` once admitted). `_join` populates
  `Added.mesh` and `Added.mesh_error`; `added_summary` (returned by
  `machine_add` and shown as `info` in the Machines app on a normal
  return; on `AddedUnreachableError` it is appended to the error text
  so the Machines app gets it in `error` with no `info`, while
  `machine_add` returns that exception text verbatim versus `Not
  registered: <error>` for other `MachineError`s) opens since 12-27
  with
  `Added <name>: dialled at <url>, key <fingerprint>.` when
  `Added.reachable` is true, and otherwise with
  `Registered <name> at <url>, key <fingerprint>.` when `machine.url`
  is set or `Registered <name> without an address, key <fingerprint>.`
  when `machine.url` is empty (an add over SSH whose pre-registration
  dial failed), then appends
  `Also added the machines registered there: <names>.` (comma-separated,
  only when `Added.mesh` is non-empty) and independently, when
  `Added.mesh_error` is non-empty, `Its machines and the machines
  registered here were not all introduced to each other: <reason>. Add
  <name> again to finish.` (neither appears on `AddedUnreachableError`,
  which never joined; adding the machine again repeats what is left
  because `peers` is sent every time). A machine registered again in
  place of its entry (`in_place_of`) and a daemon older than this
  exchange at either end add the machine alone.
  Since 12-27, each time a daemon publishes a tunnel URL it requests a
  background announcement of that URL to the machines registered on it:
  `RemoteAccessServer._publish_tunnel_url` (called at start-up bind and
  at the end of `_restart_tunnel_url`, the watchdog's tunnel restart;
  via `_show_tunnel_url` it sets `_active_url`, rewrites
  `$KISS_HOME/remote-url.json` and broadcasts `remote_url` to connected
  clients, then calls `_post_url_if_changed` to try to post a changed
  public URL to ntfy — never the localhost fallback, and skipped when
  tunnelling is disabled, a switch is pending, the URL matches
  `_last_posted_url` (the URL last recorded as handled) or a recent
  matching ntfy message suppresses duplicates) calls
  `_announce_tunnel_url` only when the published URL is a tunnel URL.
  Publications without a tunnel URL request no announcement: no tunnel,
  a failed restart, the withdrawal after `remote_password` was cleared
  while a tunnel was live (`_publish_tunnel_url(None)`),
  `_switch_tunnel` (which calls `_show_tunnel_url(None)` to withdraw
  the replaced tunnel's URL before `_restart_tunnel_url` starts and
  publishes the new one, the path used when a Settings sheet or
  `machine_setup_tunnel` turns on or switches a tunnel), and a start-up
  whose tunnel came up after a Settings sheet asked for another one
  (`_tunnel_switch_wanted`).  The announcement runs in one background
  asyncio task (`_announce_tunnel_urls`, executing `machines.announce`
  on a worker thread) so publication does not wait for down machines;
  one round runs at a time for the URL published when it starts, any
  further tunnel-URL publication during a round sets `_announce_wanted`
  so one more round follows with the latest URL (a superseded URL can
  be skipped, while a withdrawal requests no round), and the task is
  cancelled when the server stops.  `machines.announce` sends
  `machineIntroduce` carrying only `own_card` (the tunnel URL with `at`
  and `sig`, no `spread`) to every registered machine with both a URL
  and a key, each on its own closed-afterwards `MachineLink`, up to 8
  at once (`_tell_all`), and returns the sorted names that accepted it;
  it dials nobody and returns `[]` when no such machine is registered
  or the card is unsigned (no tunnel runs: a direct URL is never
  announced because it would overwrite the address the other machine
  dialled this one at).  Each receiving daemon treats the card as the
  sender's own (`_introduced`), replacing the registered address with
  the tunnel URL, removing `<name>.pem`, and storing `at` and `sig`
  (receiving the announcement alone does not relay it; if that peer
  later introduces this machine to another, `card_of` includes `at` and
  `sig` so the other peer can learn the URL then); a daemon from before
  12-27 accepts the command and keeps its existing address.  An
  unanswered or refusing machine is skipped and logged at info level
  (`<name> was not told about a new machine: <reason>`), not queued and
  not retried by `announce`; the daemon logs `Told the tunnel URL to
  the machines <names>` when at least one took it and `The registered
  machines were not told the tunnel URL: <reason>` when `announce`
  raises `MachineError` or `OSError` (no usable key or invalid tunnel
  URL).
  For `add`, `remove` and `list`, `MachineSea` (`SYSTEM_PROMPT`) still
  makes one tool call and never retries a failed call, with one
  exception since 12-27: a `machine_add` of an SSH login whose reply
  names one of three obstacles, each paired with a tool called with
  that login as `address`: `Permission denied (publickey)` calls
  `machine_bootstrap_ssh`, `no Sorcar daemon is running on` or
  `did not answer: it is not running` calls `machine_bootstrap_daemon`,
  and `is added, but its daemon answered the enrolment and cannot be
  dialled` calls `machine_setup_tunnel`.  The prompt instructs the
  agent to: (a) call the tool without `confirm` first to inspect and
  report what it found and what to do next (the unconfirmed
  `machine_setup_tunnel` check never sets the tunnel mode, but can
  start a sign-in and download a missing client); (b) before each
  `confirm=True` call (which may change the remote machine, or leave it
  alone if nothing needs repair, such as a daemon already running),
  tell the user what will change on which machine and ask through
  `ask_user_question` whether to proceed, continuing only after clear
  agreement (asking is a prompt rule, not a check inside the tools);
  (c) pass any sign-in link or command the tool gives for the user into
  `ask_user_question` as plain text in full and continue once the user
  says it is done; and (d) call `machine_add` again with the original
  arguments when the tool says to, handling another obstacle the same
  way and stopping if the same obstacle repeats after the tool found
  nothing to do or reported it removed.  The prompt caps one request at
  two `confirm=True` calls per tool and four `machine_add` calls, and
  stops when the machine is added, when the user declines or cannot be
  asked, or at a limit; `finish` receives `success=true` only when the
  last `machine_add` added and dialled the machine, with a summary
  holding that last reply, what the tools found and did, and every link
  or command the user still needs in full plain text.  All three tools
  take `address` (normalized by `machines.normalize_ssh`) and
  `confirm: bool = False` (`machine_setup_tunnel` also takes
  `provider: str = "google"`), normally return one text while catching
  expected `MachineError` failures (an initial `MachineError` returns
  `Nothing done: <reason>`, while other failures use tool-specific
  replies such as `machine_bootstrap_ssh` searching hops after a
  refused direct login; unhandled errors like an unreadable
  `~/.ssh/id_*.pub` or malformed `tunnel-answer` JSON can still raise),
  open no `MachineLink` to a daemon (`machine_setup_tunnel` uses a
  local daemon client over SSH and probes a published `https://` URL
  from here), and do not edit `machines.json` (`machine_bootstrap_ssh`
  reads it to find SSH hops).  They share `machine_remote.run_script`,
  which starts one `machines.ssh_command` process per invocation
  (key-based, `BatchMode`, `$KISS_SSH_CONFIG` when set, requesting no
  port forward of its own, `ControlMaster=no`/`ControlPath=none` so the
  SSH session leaves no control master behind, though work started
  remotely such as a daemon or pending sign-in can outlive the login)
  running one POSIX shell script (`sh -c`) in its own process group;
  `run_script` defaults to `LOGIN_SECONDS = 30` s (`ssh` gives
  connecting 10 s),
  while hop probes pass `HOP_SECONDS = 45` s and both
  `machine_setup_tunnel` modes pass `TUNNEL_SECONDS = 480` s; a timeout
  kills the group and reports `ssh <login> did not answer in time (<n>
  s)` (work started remotely may go on), a launch failure reports `ssh
  <login> failed: <reason>`, and `machine_remote.reason` returns the
  last line of stripped stderr, or `exit status <n>` when empty.
  `FIND_DAEMON` checks `$KISS_HOME`, this installation's brand home and
  every other `~/.*` (`EACH_HOME`, matching
  `machine_inbox.REQUEST_COMMAND`) for the first endpoint file naming a
  live `pid` whose command line names `kiss` (where `ps` omits the
  command line, a live `pid` alone counts).
  `machine_bootstrap_ssh(address, confirm=False)` handles
  `Permission denied (publickey)`.  With or without `confirm`, it first
  tries a direct `true` login and returns immediately on success (`This
  machine can log in to <login>: there is nothing to repair. Call
  machine_add again.`) before reading any keys; otherwise it collects
  valid keys from `~/.ssh/id_*.pub` (`id_ed25519.pub`, `id_ecdsa.pub`,
  `id_rsa.pub` first in that order, then the rest by name, skipping
  files without a valid key line and replacing comment characters
  outside `[A-Za-z0-9@._+-]` with `_` or using `sorcar` when absent)
  and, if none qualifies, returns ``Nothing done: this machine has no
  public key (~/.ssh/id_*.pub). Ask the user to make one with
  `ssh-keygen -t ed25519 -N '' -f ~/.ssh/id_ed25519`, then call this
  tool again.`` (`NO_KEY`) before trying any hop.  Only then does it
  log in to the registered SSH machines (other than the target) one by
  one in registry order on the tool's thread (`HOP_SECONDS = 45` s per
  hop, so Stop ends the active login) until one can log in to the
  target using that hop's ssh config and keys (or its
  `$KISS_SSH_CONFIG`), `BatchMode=yes`, `ConnectTimeout=10`,
  `StrictHostKeyChecking=accept-new` and `UserKnownHostsFile=/dev/null
  $k` (prepending `/dev/null` to the hop's user known-hosts paths `$k`
  from `ssh -G`, checking those files without writing them); logins
  unsafe as a shell word are refused (`'<login>' is not a login that
  can be tried from another machine`).  After the hop search, it picks
  the first valid key (`keys[0]`) for the report and possible
  installation.  It reports
  `This machine cannot log in to <login>: <reason>`, `Its public keys:
  <files>. The one to install (<file>): <key line>`, `A registered
  machine that can log in to <login>: <name>` (or `none`) and
  `They cannot: <name> (<why>), ...` for tried failures; when none can,
  it returns `Nothing was changed: no registered machine can install
  the key.` with the manual command
  `umask 077; mkdir -p ~/.ssh && echo '<key>' >> ~/.ssh/authorized_keys`
  and notes that a Google Compute Engine VM takes the key in instance
  metadata instead; when one can and `confirm` is false, it says
  `Nothing was changed.` and tells the agent to ask whether to add the
  key through `<name>` and re-call with `confirm=True`.  With
  `confirm=True`, it feeds `INSTALL_KEY` through that hop to `sh` on
  the target (`umask 077`, `mkdir -p ~/.ssh`, a leading newline when
  the last line lacks one, `restorecon` if present): a key whose type
  and value already appear in a non-comment line is left alone
  (`The key is already in ~/.ssh/authorized_keys of <login>.`), else
  any existing file is copied to `authorized_keys.bak-<YYYYmmddHHMMSS>`
  and the key is appended in one write (`Added the key to
  ~/.ssh/authorized_keys of <login> through <name> ...`), followed by
  retrying this machine's own login (`This machine can now log in: call
  machine_add again.` or `This machine still cannot log in: <reason>`;
  failures return `Nothing was installed through <name>: <reason>`,
  timeouts `Not finished: <reason>`).  When the target's DMI product
  name says `Google Compute Engine`, `INSTALL_KEY` queries the metadata
  server and emits a `google|<name>|<zone>|<project>` marker (with raw,
  possibly empty fields); after the direct login recheck completes (not
  on a recheck timeout), `_install` parses that marker and appends
  `_google_note` (substituting `INSTANCE`, `ZONE`, `PROJECT` for
  missing or invalid fields, and `USER` when the login has no
  username), warning that the VM's metadata agent keeps
  `~/.ssh/authorized_keys` in step with instance and project `ssh-keys`
  metadata and can overwrite or delete it, so unless OS Login is used
  the user should also add `<user>:<key line>` with every existing
  `ssh-keys` line in `KEYS_FILE` via `gcloud compute instances
  add-metadata <name> --zone=<zone> --project=<project>
  --metadata-from-file ssh-keys=KEYS_FILE` (the tool runs no `gcloud`).
  `machine_bootstrap_daemon(address, confirm=False)` handles
  `no Sorcar daemon is running on <login>` and `did not answer: it is
  not running`.  Without `confirm`, one 30 s login (marking script
  lines with `sorcar:` so `_fields` skips login-shell output) separates
  three states: a running daemon (`FIND_DAEMON` -> `Sorcar's daemon is
  running on <login> (pid <pid>, home <home>): there is nothing to
  install or start. Call machine_add again.`), an installed Sorcar with
  a stopped daemon (on macOS, `launchd`
  `~/Library/LaunchAgents/com.kiss.web-server.plist` with an executable
  program, else `systemd`
  `~/.config/systemd/user/kiss-web.service` with an executable
  `ExecStart` where `systemctl --user` answers, else `direct`
  executable `<home>/<app>/.venv/bin/kiss-web`; a LaunchAgent or unit
  whose launcher is missing does not count -> asks whether to start
  through `its LaunchAgent com.kiss.web-server`, `its systemd user unit
  kiss-web.service`, or `its launcher <path>, which no service manager
  runs there`), or no Sorcar (asks whether to install with the public
  installer `INSTALL_URL`, `scripts/install.sh` on `main` of
  `ksenxx/kiss_ai` on `raw.githubusercontent.com` over HTTPS, ~1 GB and
  several minutes; when neither `curl` nor `wget` is present, with or
  without `confirm`, reports that and asks the user to install `curl`).
  With `confirm=True` and a stopped daemon (`START_SECONDS +
  LOGIN_SECONDS` = 120 s), it starts the daemon as registered without
  writing any unit or LaunchAgent (`launchctl enable
  gui/<uid>/com.kiss.web-server` and `launchctl bootstrap gui/<uid>
  ~/Library/LaunchAgents/com.kiss.web-server.plist` with stderr
  discarded, then `launchctl kickstart gui/<uid>/com.kiss.web-server`;
  `systemctl --user start kiss-web.service`; or detached `nohup`
  appending to `kiss-web-stdout.log` and `kiss-web-stderr.log`; status
  9 when `launchctl kickstart` or `systemctl --user start` fails,
  status 8 `There is nothing to start.` if the installation
  disappeared).  With `confirm=True` and no Sorcar
  (`INSTALL_TIMEOUT_SECONDS = 3600` s), it downloads `INSTALL_URL`
  whole (`curl -fsSL --connect-timeout 30 --max-time 300`, else
  `wget -qO- -t 1 -T 30`) before running `KISS_NONINTERACTIVE=1 bash`,
  so a cut download runs nothing.  Either path waits up to
  `START_SECONDS = 90` s (checking once a second, giving up early if a
  direct launcher exits) until the endpoint file names a live daemon:
  success returns `Started through <how>.` or `Installed.` plus
  `Sorcar's daemon is running on <login> (pid <pid>, home <home>). Call
  machine_add again.`; failure returns `No Sorcar daemon is running on
  <login> after that (exit status <n>). What the machine said last:`
  followed by `install_sea.output_tail` (last 15 non-blank
  ANSI-stripped lines of the login output with everything after
  `password:` redacted; only when `_WAIT` finds no daemon, exiting with
  status 7, does the script print up to the last 14 lines of
  `kiss-web-stderr.log` or `No daemon came up, and it left no log
  (kiss-web-stderr.log).`); a timeout returns
  `Not finished: <reason>. What was begun on <login> may still be
  running: call this tool again without confirm to see whether its
  daemon came up.`
  `machine_setup_tunnel(address, confirm=False, provider="google")`
  handles `<name> is added, but its daemon answered the enrolment and
  cannot be dialled at <url>` by driving the Settings sheet's tunnel
  commands (`getTunnelStatus`, `startTunnelLogin`, `setTunnelMode`,
  mode `kiss-relay`, documented in the Settings sheet below) as a local
  client of the remote daemon.  One SSH login (`TUNNEL_SECONDS = 480`
  s) locates the daemon (`FIND_DAEMON`), feeds `CLIENT` on stdin to the
  daemon's own Python (`-I` with `KISS_HOME` set to its home; exit 7
  returns `Nothing done: no Sorcar daemon is running on <login>. Use
  machine_bootstrap_daemon first.`, exit 8 reports that the daemon's
  command line does not name its Python so the tunnel must be turned on
  in its Settings page), connects via `local_endpoint.connect` (30 s
  per status or mode request, 240 s for `startTunnelLogin`), requests
  no port forward of its own, leaves no helper script behind, and
  prints a final `tunnel-answer ` JSON line (`status`, `login`,
  `password`, `back`).
  Any provider outside `google` and `okta` returns `Nothing done: the
  sign-in provider is google or okta, not '<provider>'.`; a daemon
  without `remote_password` only reports status and returns `Nothing
  was changed: the daemon of <login> has no remote password, and a
  daemon without one runs no tunnel. Its installer sets one, and so
  does the Settings page of that machine (Remote password).`  Without
  `confirm`, it never sends `setTunnelMode`, but while `signInRequired`
  is true (on a daemon with `remote_password`) it requests a sign-in
  (`startTunnelLogin`, which can download and install a missing
  `kiss-relay` client under `$KISS_HOME/bin/` and leave a sign-in
  waiting for approval; a pending login with a `browserUrl` is
  cancelled and replaced, whereas an identical pending `(provider,
  relay_url, name)` request without one — an in-progress download or a
  legacy device-code prompt — is shared).  On success it returns the
  link (`browserUrl`, else `completeUrl` or `url` with `(the page asks
  for the code <code>)`), noting that the sign-in changes nothing until
  approved, lapses after 15 minutes, and goes into `ask_user_question`
  so the user's answer confirming sign-in is done also gives consent
  for the follow-up `confirm=True` call (or returns `Nothing was
  changed: nobody is signed in to the tunnel server of <login>, and a
  sign-in could not be started: <error>` on failure).  Separately, when
  the daemon accepts and saves the approved sign-in, the signed-in
  account is the machine's owner (`users.owner`) and the daemon can
  start or restart the current tunneling mode.  With `confirm=True`: a
  sign-in already waiting (`signInRequired` and `login`) is polled via
  `wait_while` without starting a new one, checking the
  `SIGNED_IN_SECONDS = 30` s retry deadline before each 2 s sleep and
  30 s `getTunnelStatus` request (so the last sleep or request can run
  past 30 s), and if both `signInRequired` and `login` are still set
  after polling returns `Nothing was changed: nobody has signed in to
  the tunnel server of <login> yet, and the sign-in that was started
  still waits for its user. Ask the user to finish it with the link
  they were shown, or call this tool without confirm for a new link.`;
  if `signInRequired` with no waiting sign-in (initially or after
  polling), it requests one and returns the link (or failure message)
  without enabling the tunnel; if signed in (`account` set)
  with no URL or on `cloudflare` mode, it requests `setTunnelMode` to
  `kiss-relay` (skipping `setTunnelMode` if already `kiss-relay`) and
  polls via `wait_while` against the `URL_SECONDS = 120` s retry
  deadline (again checking before each 2 s sleep and 30 s request)
  until `url` or `error` appears — a refused switch leaves the prior
  mode in force with `error` set, and any `error` ends polling without
  rollback, whereas on timeout with neither `url` nor `error` it
  requests `setTunnelMode` back to the prior mode (`back`, ignoring any
  refusal) when it had switched from another mode.  After password and
  sign-in handling, `_report` checks the final `status` URL first: if
  present, `_silence` declines any non-`https://` address (`it is no
  https:// address and was not asked`) and otherwise probes it with
  `GET` (10 s timeout, checking the `ANSWER_SECONDS = 30` s retry
  deadline after each failure and sleeping 3 s before retrying, so a
  final sleep or request can run past 30 s) before returning `The
  daemon of <login> has a tunnel at <url> (<who>), and it answers this
  machine. Call machine_add again.` or `The daemon of <login> has a
  tunnel at <url> (<who>), which does not answer this machine:
  <reason>. Nothing more was changed.`  Only when the final status has
  no URL does `_report` report `error` or `locked` (`Nothing was
  changed: the daemon of <login> (<who>) says: <error or lock>`);
  otherwise without `confirm` it returns `The daemon of <login> runs no
  tunnel (<who>). Nothing was changed. Ask the user whether to turn its
  tunnel on (the KISS tunnel server, mode kiss-relay); after a yes call
  this tool again with confirm=True.`, and with `confirm=True` it
  returns `The tunnel of <login> (<who>) got no public address in 120
  s[: <loginError>].` plus (only when `back` is set) `Its mode was set
  back to <back>, as it was before. Call this tool again without
  confirm to see how that tunnel stands.`  (A failed daemon query
  returns `Nothing done: the daemon of <login> could not be asked:
  <reason>`.)  When the tunnel URL is published, the remote daemon
  separately requests a background announcement via `machines.announce`
  to registered peers that have a URL and a key; a follow-up
  `machine_add` over SSH registers that tunnel URL here if the new
  enrolment reply advertises it and the pre-registration `MachineLink`
  dial (`machine_status`) succeeds.
  The name, 1 to 63 letters, digits, `.`, `_` and `-` that start with
  a letter or a digit (`_NAME_RE`), defaults to the host
  (`default_name`: every run of other characters becomes a `-`, the
  `.`, `_` and `-` at either end are dropped and a host that leaves
  nothing is named `machine`; a host whose name so made is longer than
  63 characters needs a name typed for it);
  `/machine remove <name>`
  (`machines.remove_and_tell`) removes the entry here and makes at
  most one best-effort `machineForget` request (passing
  `FORGET_TIMEOUT = 3 s` to `MachineLink.request`, which budgets 3 s
  plus dial grace for connecting and a separate 3 s deadline for the
  exchange) when the removed entry has both a key and a URL asking the
  remote to drop this machine's key too (legacy keyless entries return
  without sending a request, keyed entries without a URL cannot be
  dialled, other machines keep their own links, and if confirmation
  does not arrive, `removed_summary` warns you to remove this machine
  there as well, since the peer may still hold this machine's key
  even though a lost reply can also happen after it deleted the
  entry);
  a registered machine keeps its name. The registry refuses to add
  the same key under another name (`machines._replace`);
  `/machine list` shows each machine's address, short key fingerprint
  (`key_fingerprint`, or `key none yet` for a legacy keyless entry)
  and reachability (a legacy keyless entry, one an older version wrote,
  enrols at its first use, this probe included, over its saved SSH
  login or with the remote password that version stored, sending no
  users, and is then rewritten with its key and without that password,
  `MachineLink._with_key`; since 12-27 a machine that an add over SSH
  registered without an address because its daemon answered the
  enrolment and not the dial is shown by `_where` with its login alone,
  `ssh user@host`, where a machine with both shows
  `ssh user@host (https://url)`, and in place of `reachable` shows the
  reason every dial of it gives in `MachineLink`,
  `<name> (ssh user@host) gave no address when it was added: it can
  link to this machine, and cannot be dialled from here`, while
  `/machine remove` skips dialling it in `_told_to_forget` with `<name>
  gave no address when it was added and cannot be dialled`; such an
  entry gets an address in one of three ways: the machine is added
  again once its address answers (for example after turning a tunnel on
  with `machine_setup_tunnel`), `/kssync` attempts
  `reregister._over_ssh` for an unreachable entry that still matches
  the dialled entry and has a saved SSH login (replacing the entry only
  when the pre-registration dial answers `reachable`), or a later card
  of that machine names one in `register_cards`, such as a signed
  tunnel card the peer can send via `machines.announce` if it holds
  this machine with a URL and a key), and what this machine
  and each reachable
  machine is made of, as `80 cores, 314 GiB RAM, 2 TiB disk`
  (`machine_specs.specs_text`: binary units, rounded down): the
  listing's `ping` carries `specs: true` (`machines.ping_machine`,
  with `asker` naming this machine's owner — `ping_machine` raises
  `ValueError` when `specs=True` is called without an asker that
  names its `user` — so the other daemon answers what that owner may
  know, and refuses if it does not let that owner in) and, while
  every `pong` carries `machine` and, since 12-19, `user` (the
  address of the user whose command the `ping` was taken for), the
  `pong` of such a `ping` carries `specs` for the machine's own owner
  alone — the machine's logical CPUs (`cores`), physical memory
  (`ram`) and the size of the disk under `/` (`disk`: on Linux the
  whole block device, read from `/sys/dev/block` as `lsblk` reads it,
  elsewhere and where no block device holds `/` the size of the file
  system), the two sizes in bytes and a part that could not be read 0
  (`machine_specs.specs`, read off the event loop) — so a machine
  whose owner is somebody else is listed with `specs untold (they are
  its owner's)`, while a daemon older than the question answers the
  `ping` it knows and is listed with `specs unknown (its daemon is
  older)`; once a
  machine is registered the Chats panel lists its tasks next to the
  local ones, de-duplicated by task id, in the same order as the local
  list (running first, then pinned live rows, then unpinned live rows,
  and finally archived search matches, each band newest first
  by finish time, or by launch time for a row with no finish time;
  sidebar search (placeholder "Search chat names and prompts") matches
  custom/generated chat names in `chat_summaries`, limited to chats the
  viewer may see via `access.visible_chat_names_sql`, as well as prompt
  text)
  and filterable by
  machine name (the merge, `machines.merged_history`, waits
  `HISTORY_FANOUT_WAIT` seconds (2) for the machines' pages, fetched on
  a shared pool with one fetch per registration and view at a time, a
  reply that arrives while one is under way joining it rather than
  starting another; a machine that refuses the user the page is for
  answers the `getHistory` (sent with `errors=True`) with an ordinary
  `error` frame, which `machines.fetch_history` takes at once for an
  empty `HistoryPage` even when earlier requests of the same fetch
  brought rows, logging `CHATS: <name> (<address>) lists nothing for
  <user>: <error>` at INFO (`a user signed in nowhere` for an empty
  user), so the refusal is not waited out, the machine's link is not
  backed off, and `_fetch_quietly` remembers that empty page as the
  view's last answer (replacing prior rows) only if that registration
  is still in the registry and `user` is empty or `_remembered_user`;
  an `error` frame with `code == "auth_failed"` is not treated this
  way — `MachineLink._exchange` still drops the link, backs off
  `DOWN_BACKOFF` (30 s), and fails the fetch with `<name> (<address>)
  no longer admits this machine: add it again`; a machine that has not
  answered by
  then contributes the page it last answered that view with, as one that
  fails does (`machines._last_page`, remembered per registration —
  name, URL, key and ssh login, `machines._registration` — and
  per view, the unfiltered one and the latest filtered one, a query
  or a tag, answered for that registration, so a filtered view whose
  fetch outlasts the wait still shows once it lands; an empty page for
  a view the machine as registered has never answered, hence for a
  name registered again at another address, key or login), and when
  the rows its fetch then brings differ from those served in its
  place, `AgentServer._notify_history_changed` (the `late` callback of
  the merge, and what a recorded task update calls too)
  broadcasts `tasks_updated` so every page whose Chats panel is open
  asks for its rows again (`refreshHistory`), and
  `_TaskRunnerMixin._run_task_as_sender` (inherited by `AgentServer`,
  calling `_run_task_inner` separately) likewise broadcasts `{"type":
  "tasks_updated", "tabId": ""}` in its `finally` cleanup after
  releasing run state whenever a non-null, non-subagent `end_event` is
  present (`end_event is not None and not end_event["subagent"]`) so
  connected browsers, including shared-chat users with no tab open on
  the task, refresh their Chats panel (`refreshHistory`; a page whose
  Chats panel is closed sends no request then, and one whose first
  page is still loading asks again once it lands; remote machines
  merely listing this daemon do not refresh from that push, since
  `machines.fetch_history` requests only a `history` reply and
  `MachineLink` drains buffered pushes and skips unrelated frames such
  as `tasks_updated`); in the
  merged history (`machines._history_order`), prompt-
  search matches returned from the 30-day archive (`archived: True`)
  sort in priority band `-1`, after all live matches (running `2`,
  pinned `1`, unpinned `0`); a task
  a `/sync_history_and_memory` run copied into this daemon's
  `history.db` is listed under the machine it ran on, not as a local
  one: `task_history.machine` holds the short host name of that
  machine (`''` for this database's own rows; `kiss.scripts.sync_db`
  stamps the source's rows with its host on extract, keeps a third
  machine's name, and clears the stamp on rows that ran on the
  target's own host), the page carries it as each row's `origin`, and
  `machines.label_synced_rows` turns an origin that is a registered
  machine into the row's `machine` and `machine_url`, as
  `fetch_history` stamps the rows it brings, so the panel shows and
  resumes it there (`machine_on_host` matches the host name the
  machine's daemon reported with its pings — kept across restarts in
  `$KISS_HOME/machine_hosts.json`, `note_host`, which rewrites the
  file under `machine_hosts.lock` from the names it holds plus the new one
  (`HOSTS_LOCK_TIMEOUT` 10 s), never from one process's whole
  mapping, since the fan-out workers, the Machines app's machine rows
  and a
  `/sync_history_and_memory` process note names at once, and a name
  whose save failed is kept in memory and saved at its next
  observation (as is one noted while the hosts file is no JSON object
  or the registry cannot be read: neither is taken for an empty one,
  so nothing is written over the names the file holds), and also
  noted by the
  sync's own ssh probe of each peer's host name, so a machine whose
  daemon never answered maps too — else the machine's name or a host
  of its address; a row of an unregistered host stays this daemon's);
  the local page of the Local filter, a `workDir`-scoped query, or a
  local `project` query (one without a registered `machine`) holds
  this machine's own rows only (`_load_history(own_only=True)`:
  unstamped rows), so two synced daemons
  never echo each other's copies through the fan-out; once per
  database a background thread started at daemon start
  (`persistence._backfill_task_machines`,
  marker file `task-machines-backfilled` next to `history.db`) stamps
  the rows a sync copied in before the column existed from their
  first events, the `task_settings` event's `host` or the system
  prompt's `Machine info:` line (`history_columns.task_origins`; the
  thread's own cached database connection, opened for the migration
  that adds the column, is closed when the backfill ends, done or
  failed, `_close_thread_db`, while a caller that already held one
  keeps it); the
  favourite star, pin and delete item of a remote machine's row, and
  the favourite star, pin, retyped title and delete item of a chat
  whose panel stands for that machine's copy (`historyGroupMachine`;
  items of the row's "…" menu), act on that machine's task database:
  `setFavorite`, `setChatSummary`, `setChatFavorite` (the chat's star,
  `chat_summaries.is_favorite`, which each history row carries as
  `chat_is_favorite` and the CHATS panel's Favorites filter honours
  beside the task's own star), `setPinned` and `setChatPinned` (the
  task's pin, `task_history.is_pinned`, and the chat's,
  `chat_summaries.is_pinned`, which each history row carries as
  `is_pinned` and `chat_is_pinned`), `deleteTask` and `deleteChat`
  stamped `machine`
  (`sidebar_panels.MACHINE_HISTORY_WRITES`, `machine_history_write`)
  are forwarded on the machine's default link lane, in the order
  clicked per connection and machine, and followed by a
  `tasks_updated` to every page (`ServerApi._forwarded_reply` with
  `refetch_history`).  Every one of the seven reports a refusal or an
  unreachable machine as a `notice` on the requesting tab (`Could not
  update the history on <name>: <text>`, or `<name>: <refused>`): a
  delete waits for the machine's `historyDeleted` reply (echoing
  the command's `generation`; its `refused` carries the machine's
  refusal, `Cannot delete <what>: its task is still running. Stop it
  first.`, which a daemon gives too for a task that another process
  on its database still runs, a `kiss` CLI run or a second daemon,
  `persistence._idle_owners`), and the five writes that have no reply
  of their own (`setFavorite`, `setChatSummary`, `setChatFavorite`,
  `setPinned`, `setChatPinned`) are sent through
  `MachineLink.request` with `taken=True`, which sends a `ping`, then
  the command, then a second `ping` (frames of other generations are
  ignored; the first `pong` opens the reply window, the second `pong`
  returns the first ordinary `error` frame received in that window, if
  any, as the refusal, while an `auth_failed` `error` frame instead
  drops the link and raises `MachineError`; since 12-26 the receiving
  daemon guarantees that order: after handling each command of a
  connection, `RemoteAccessServer._ws_handler` snapshots the sends
  still queued for that client (`WebPrinter.queued_sends`, stored in
  `conn_state["said"]`), and `ServerApi.ping` awaits them via
  `WebPrinter.sends_done` — a failed or dropped send counting as done,
  while sends queued later are not waited for — before sending the
  direct `pong` on the event loop, so any `error` frame queued from a
  handler thread reaches the wire ahead of the second `pong`); since
  12-16 a `deleteTask` that
  takes the last task of its chat deletes the chat with it, in the
  same transaction and as `deleteChat` deletes one
  (`persistence._delete_task_rows`, `_delete_chat_rows`: the chat's
  `chat_summaries` row goes, and the chat is recorded in
  `deleted_chats` as each task is in `deleted_tasks`, so that the
  deletion travels to the machines the database is synced with); the
  Task Info line's Tags row
  reads and edits the `tags` column of the row of the task it shows:
  `getTaskTags` (`taskId`) is answered to the sender alone with
  `taskTags` (`taskId`, `tags`, `allTags`, which is
  `task_metadata.ALL_TAGS`, the 22 names a task can carry, and
  `editable`: the row has tags
  and its task is over, `persistence._TAGS_EDITABLE`), and
  `setTaskTags` (`taskId`, `tags`, the whole new set) stores the names
  without repeats in the vocabulary's order and marks the row
  `tags_edited`, after which no derivation replaces them
  (`task_metadata.write_task_tags`, the `--refresh` of
  `kiss.scripts.backfill_task_metadata`), then sends the `taskTags`
  to every page and a `tasks_updated`; an empty set, a name outside
  the vocabulary, a row that does not exist, has no tags yet or
  belongs to a running task, and a history that cannot be written, is
  refused to the sender alone, the
  `taskTags` as stored carrying the reason as `error` (`A task keeps
  at least one tag.`, `There is no tag named <tag>.`, `This task has
  no tags to edit: it is still running or was deleted.`, `Could not
  save the task's tags: <error>.`); stamped
  `machine`, both are forwarded on the `panels` lane
  (`sidebar_panels.machine_task_tags_reply`; the read waits in the
  `tags` queue of `MACHINE_READ_QUEUES`, the write is queued with the
  history writes and followed by the same `tasks_updated`), and for a
  machine that cannot be asked the daemon answers a `taskTags` that
  lists no `tags` and carries the `error`, for which the page leaves
  its row as it is; the Task Info line's Max budget row changes what
  a running task may spend: `setTaskBudget` (`taskId`, `maxBudget`,
  USD, a finite number above zero) is for a task an agent runs in
  this process, a sub-agent's included, and is answered to the sender
  alone, always, with `taskBudget` (`taskId`, `maxBudget`, the budget
  the task runs under after the command, `null` for a task that does
  not run here and for a sender who is refused, and, when nothing
  changed, the reason as `error`: `The budget must be a number above
  zero.`, `This task is not running: its budget cannot be changed.`,
  `Could not save the task's budget: <error>.`, or the text of an
  access refusal, which names no budget — `access.budget_refusal`,
  and for the owner of a chat whose running task runs for somebody
  else, `Only its owner can do this.`); the agent takes the budget
  for every later limit check of
  the task, the running session's included
  (`ChatSorcarAgent.set_max_budget`; a session works its cap out from
  the task's budget at each check,
  `relentless_agent._SessionAgent._budget_cap`), stores it as the
  row's `max_budget` and publishes the task's `task_settings` again,
  whole, with the new budget and without `max_budget` among its
  `inherited`, `pinned` and `defaulted` marks
  (`run_config.without_budget_marks`), and what the job of a
  dispatching agent holds of its caller's budget for the sub-task
  follows (`agent_dispatch.set_reserved_budget`), the caller's own
  budget staying as it is; the daemon takes these commands one at a
  time (`commands._TASK_BUDGET_LOCK`), so that two pages' changes of
  one task end with the task's budget and that reservation both
  following the same change, the later one, and a page to which the
  task's `task_settings` were published after it sent a change (not
  those of a transcript it replays) keeps them over the change's
  answer (`takePublishedSettings`
  in `media/main.js`: the answer of a registered machine comes by a
  way of its own and may be older than the settings that another
  window's later change published); stamped `machine`, the command is
  forwarded on the `panels` lane
  (`sidebar_panels.machine_task_budget_reply`), in the order sent per
  connection and machine (`ServerApi.ordered_actions`), and for a
  machine that cannot be asked the daemon answers a `taskBudget`
  whose `maxBudget` is `null` and that carries the `error`; the
  link to each machine keeps its sockets alive with
  WebSocket pings, so an idle hour does not drop it, and a request
  whose previously kept socket has closed is sent once more over a
  fresh one; a request waits for its lane's lock no longer than its
  own timeout (`machines.REQUEST_TIMEOUT`, 8 s, unless the caller
  names another), and one that another request kept waiting that long
  is not sent and fails with `<name> (<address>) is busy: no <reply
  type> within <timeout>s` (since 12-20 `... is busy: <command type>
  not sent within <timeout>s` for a command that has no reply), which
  does not count the machine as down;
  every
  request is stamped with a fresh `generation` and a reply that
  echoes one must echo this one, so a frame still on its way for an
  earlier request is skipped rather than taken as the answer, and the
  daemon announces `echoesGeneration` in its `auth_ok` (its replies
  echo the stamp via `commands.request_generation` or the handler
  itself; a page stamps some of its own requests the same way, and for
  an unstamped command some handlers omit `generation` from the reply
  while others emit `generation: 0`;
  the stamp is echoed to the
  requester only, links and pages each counting from 0), after which a
  `models`, `history`, `myModelsData`, `machines`, `historyDeleted`
  or `taskTags` reply without a
  `generation` (`machines.CORRELATED_REPLIES`: a list the daemon
  pushed unasked for another client's edit or a
  registry change) is not read as the answer either — a daemon
  without the flag is read as before, the first frame of the type
  being the answer (that daemon still has to speak the channel: one
  that answers the hello with the `auth_ok` or `auth_required` of the
  former transport is refused with `its kiss-web is older than machine
  links over a tunnel: update it`, and nothing falls back to a
  password or a client certificate); its machine-link sockets disable
  WebSocket `permessage-deflate` (instead, `machine_channel.Channel`
  compresses text messages of at least 1024 bytes (`_DEFLATE_FROM`)
  before sealing, since the wire carries ciphertext — negotiating
  Zstandard (`"zstd": true`, `machine_channel.opens_zstd`) when both
  ends support it and falling back to deflate otherwise, and keeping
  the compressed form only when it is shorter; by contrast, the
  daemon's WebSocket server `_serve_wss` enables `_DEFLATE`,
  `ServerPerMessageDeflateFactory(client_max_window_bits=12,
  compress_settings={"level": 3})`, for browser connections over a
  network or tunnel while `_process_request` strips
  `Sec-WebSocket-Extensions` for pages on the same machine,
  `_on_this_machine`, to skip loopback compression; browser connections
  via `media/transport.js` also opt into `"slices": true` for
  incremental `local_endpoint.Transcript` delivery (backed by
  `event_text.SerialisedEvent` so megabyte replays serialize JSON once
  across sizing and framing) and `"bundle": true` for
  newline-delimited `local_endpoint.bundle_frame` batching via
  `WebPrinter._open_bundles` drained in `_SEND_SLICE_S` = 4 ms
  (`0.004` s) event-loop slices — separate from `_PART_ROOM_TICK`, the
  5 ms wait for part room; on the HTTP side, `http_speed.py`
  (`speed_up_response`, `GzipCache`, `StoredAnswers`, `warm`) applies
  gzip compression to unencoded HTTP 200 responses of compressible
  types of at least `MIN_BYTES` when the client accepts gzip (skipping
  `Accept-Ranges` byte-range files), serves versioned
  `/media/<file>?v=<hash>` assets with 1-year immutable caching, and
  caches in `StoredAnswers` (under an LRU byte cap) only `/media/`
  files whose query carries a verified 16-digit lowercase hex content
  hash for in-memory keep-alive replay via `_HeadAwareServerConnection`
  on connections up to `_STORED_ANSWER_SECONDS` old, while
  `web_server.warm_page` / `warm_page_soon` call `http_speed.warm` at
  startup to pre-compress the page and initial assets,
  paired with the service worker `media/sw.js` (`kiss-shell-<version>`)
  which serves `/media/*` cache-first and `"/"` network-first with a
  4 s `NAV_TIMEOUT_MS` fallback to `<meta name="kiss-offline-shell">`
  and a 30 s `NAV_ABORT_MS` background refresh; for large HTTP files
  such as the ~40 MB wake-word model archive behind slow proxies,
  `_serve_wss` sets `open_timeout=None` so
  `_HeadAwareServerConnection.handshake` enforces `_OPEN_TIMEOUT_SECONDS`
  (300 s) only until response writing starts, and `send_context` /
  `_drain_http` drain `_unsent_bytes(transport)` under `_SEND_TIMEOUT`
  with `close_timeout = None` before EOF/TLS shutdown so `websockets`'s
  10 s close timeout never truncates the body; and `heap_keeper.py`
  (`HeapKeeper`, `web_server.settle_heap`) freezes long-lived startup
  objects with `gc.freeze()` after startup and periodically sweeps
  frozen objects to keep GC pauses short) and ask for `parts`
  in their sealed finish frame (the cleartext `auth` frame carries
  only `type` and `machine`), so a large frame above
  `local_endpoint.PART_CHARS` (64 KiB) can come from the machine as
  `part` frames (`seq`-numbered, every one but the last flagged
  `more`) that `local_endpoint.FrameJoiner` joins (splitting is
  one-directional: outbound commands from `MachineLink` go as single
  JSON messages without `part` framing, so a command is bounded by
  the channel's `MESSAGE_MAX_BYTES`, 64 MiB of opened and inflated
  content per message, past which the receiving end ends the
  channel, while a reply is checked part by part); on the sending
  side, `WebPrinter._locked_send` uses `Transcript.slices` first for
  peers advertising both `slices` and `parts` (the webapp's
  `media/transport.js`, `daemon_client`, and
  `server/machine_stream.py`), falling back to `part` frames only as
  needed (and never for `ahead` replies) and sending whole frames to
  peers without `parts` (a later part is not written
  until the peer's unsent bytes are down to about one part,
  `_PART_ROOM_BYTES`, checked every `_PART_ROOM_TICK` = 5 ms by
  `_send_when_room`, since
  the loop's write buffer, the kernel's send queue and the peer's
  receive window hold many parts and a sender that wrote part after
  part ran megabytes ahead of the wire; a loopback `daemon_client`
  peer is not held), and between two parts lets through a sidebar
  panel's reply waiting for the connection — `URGENT_REPLY_TYPES`:
  `history`, `machines`, `cronJobs`, `appsStatus`, `spendReport`,
  `recommendations`, `skills`, `skillSearch`, `skillInstall`,
  `skillDelete`, `packages`, `packageSearch`, `packageInstall`,
  `packageDelete`, which
  `WebPrinter.broadcast` and
  `RemoteAccessServer._reply_direct` queue on the ahead lane of the
  endpoint's `FifoSendLock` (`acquire(ahead=True)`, served before the
  waiters in turn; the owner of the lock sees them in `ahead_waiting`
  and `let_ahead` hands them the lock and takes it back before the
  waiters in turn); an urgent reply bigger than a part to a peer
  that joins parts, a `history` page of fifty long rows, takes the
  ordinary lane instead and goes out in parts, since the parts of two
  frames must never interleave and a frame sent whole was minutes of
  silence to a slow peer's stale check — dropping a peer
  whose socket took nothing of a frame for `_SEND_TIMEOUT` (30 s; a
  `_DrainWatch` timer reads the peer's unsent bytes once a second,
  `_unsent_bytes`: the transport's write buffer plus, where it can be
  read, the kernel's send queue, `TIOCOUTQ` on Linux and other POSIX,
  `SO_NWRITE` on macOS, the write buffer alone on Windows; the 30 s are
  counted in looks, a tick each, never read off the clock, so a look the
  daemon's own long event-loop step or a suspended machine delayed is
  not charged to the peer) but never one that
  merely reads slowly; a stream socket's handshake (`MachineLink.open_connection`,
  a chat tab's or the machine's view stream) runs outside the link's
  lock, so it connects beside a request in flight on the shared socket
  and two streams opened together by a bind connect at the same time,
  while `retire` marks the link retired and hangs up its established
  request socket immediately, then acquires the request lock (`locked_call`) to
  drop it (waiting for any holder, such as an in-progress request
  handshake, to release the lock) and waits for any outstanding stream
  dials to finish (up to `ENROLL_TIMEOUT + REQUEST_TIMEOUT`) so a caller that
  fetched it just before cannot reopen a socket nothing closes any
  more (a stream socket already handed to its caller, a
  `machine_stream` stream's, is that caller's and is not closed by
  `retire`); every dial runs on a thread of its own
  (`local_endpoint.dial_off_thread`), so a Stop of the calling task
  ends the wait at once, and a dial that has not reported
  `machines.DIAL_GRACE` (5 s) past its handshake's deadline — the
  lookup of the machine's name takes no timeout — is given up on; a
  connection the dial reports after the caller unwound (the timeout,
  a Stop) is closed by the helper thread itself (`ws.close()`, since
  the caller never took it), and one a Stop lands on after the caller
  has received it is hung up by the caller (`local_endpoint.hang_up`,
  a socket shutdown that takes none of the socket's locks; since
  12-26 it also closes the socket on Windows, because Winsock's
  `shutdown` does not end a call another thread is waiting in on the
  socket and `close` does), so no socket is left with no owner; after a
  failure the link reports the machine down without
  dialling again for `machines.FIRST_BACKOFF` seconds (5), doubling with
  every failure in a row up to `DOWN_BACKOFF` (30), a refused key or
  password waiting the full 30 s from the first failure so the remote
  daemon's brute-force lockout is not tripped, and the ladder resets on
  the next successful handshake; `machines.forget_after_sleep`, run
  before a link uses a cached socket and from the daemon's watchdog,
  compares the wall and monotonic clocks and, once the host has slept
  `SLEEP_GAP` seconds (30) or more, shuts down every cached socket and
  clears the back-offs, so the first request after a wake dials afresh
  instead of hanging for its whole budget on a dead socket, and a
  request that shutdown catches on its socket fails with `<name>
  (<address>): the host slept while waiting for <reply type>; try
  again` (since 12-20 `while sending <command type>` for a command
  that has no reply) and starts no back-off (`MachineLink.abandon`,
  `_exchange`); the `getMachines` report is cached for
  `sidebar_panels.MACHINES_STATUS_TTL_SECONDS` (60), or
  `MACHINES_DOWN_TTL_SECONDS` (10) while any machine is unreachable,
  counted from the moment its pings began
  (`sidebar_panels.machines_report`), and the next `getMachines`
  request after that re-pings them, as does one whose `refresh` is
  truthy, however fresh the cache, unless a round of pings has begun
  since its call of `machines_report` was entered (the time is taken
  there, before the call waits for the lock a running round holds):
  one that came while a round ran has the machines pinged again
  rather than taking what that round heard before it, and one that
  was already waiting when that new round began reuses the cache
  unless it has expired or the list of registered machines has
  changed; after updating `_machines_cache`, `_log_lost_and_found`
  logs one `WARNING` line (`Machine <name> does not answer its ping:
  <error>`) when a machine stops answering and one `INFO` line
  (`Machine <name> answers its ping again`) when it recovers, once
  per transition; a
  change of `machines.json`, whichever process wrote it, is seen by
  the daemon's registry watch
  (`RemoteAccessServer._machines_registry_watch`, which takes the
  file's stamp when it starts and sleeps
  `MACHINES_REGISTRY_POLL_SECONDS`, 0.5, before each later look),
  which retires the cached links of the entries that changed or
  vanished and pushes the pinged list to the owner's pages; when the
  pings outlast `MACHINES_LISTING_GRACE_SECONDS` (1), the registry
  is pushed first as it is, without them
  (`ServerApi.broadcast_machine_listing`,
  `sidebar_panels.machines_listing`: a machine registered or changed
  since the last ping has the status `checking` and its host for
  `ip`, and since 12-19 one that answered the last ping by refusing
  this daemon's owner has no row) and the watch sleeps again while
  the pings go on, so the
  pings of a machine that does not answer hold a list back for that
  second at most, and an event made before a registry write is
  listed again before it is sent
  (`ServerApi._listed_event`)),
  and clicking one resumes that chat in a local tab bound to the machine,
  the transcript area saying `Loading the chat from <machine>…` under
  the task panel until the tab's first `status`, its transcript or an
  error arrives (`main.js` `showRemoteChatLoader`; the line is removed
  from a parked tab too; the bind publishes the tab in the tab
  registry with no chat or task of this daemon's, `RemoteTabs._publish`,
  dropping the local chat the tab showed before with its chat view, task
  pin and printer subscriptions, so a local task it was streaming is no
  longer fanned out to it and opening that chat in another tab displaces
  nothing, and an unbind from another connection, a `closeTab`,
  `newChat` or local-chat resume, lands wholly before or wholly after
  the publication, never half-way; a `closeTab` that a page sends
  again with the same `ack` on its new connection, the first not
  answered, takes its turn after the first delivery
  (`ServerApi._close_turn`, a turn per tab and `ack`) and, where that
  one decided the close (`TabRegistry.close_tab_once`) and the
  registry still remembers the decision (it keeps the last 4,096
  `ack` tokens of the opens and closes it decided,
  `tab_registry._MAX_DECIDED_ACKS`), is acknowledged and no more: a
  `tabs_state` echoes its `ack`, but it ends no binding that another
  surface made meanwhile, removes no tab opened again and marks none
  as closed; the `closeTab` the machine is told
  follows the task, resume or deferred replay the stream was still
  sending for the tab, and none of those is sent for it afterwards
  (`RemoteTab.navigation`, `RemoteTab.has`: one that finds the tab
  gone from the stream sends nothing, since it would open the tab on
  the machine again; the tab's other forwarded commands, a `stop` or
  a typed message, are not ordered against the close), and a click
  whose `resumeSession` a later `submit`, `run` or click of the tab
  followed before it was sent is not sent
  (`RemoteTab.titled_by`); a machine's chat shows in one tab,
  as a local chat does: a `resumeSession` of it into a second tab, or
  a bound tab's run whose first frame tells which chat the machine
  ran it in, displaces the tab that showed that chat
  (`RemoteTabs._displace_locked`, decided in the critical section that
  claims the chat, so two resumes racing each other leave exactly one
  tab), which ends its stream as an unbound one does and leaves the
  registry as a `closeTab` would, every surface closing it — unless
  something republished the tab meanwhile, in which case the close
  stands down; a stream carrying a sub-agent run of a local task has
  no chat tab and neither displaces nor is displaced)
  (its own web UI is never opened; a sub-agent tab that joins the
  task's stream, through `resumeSession` or a replayed
  `openSubagentTab`, has the binding announced to the surfaces
  (`tabMachine`) before its transcript, as the bound tab's is, so the
  drop-down shows the machine for the sub-agent tab as for its parent
  (the announcement is delivered under the stream's lock that made the
  tab one of its own, to every client that is sent the tab's frames,
  so no frame of the tab can overtake it; a sub-agent tab that leaves
  the stream for a chat, a
  `resumeSession` with a `chatId`, has the binding announced gone the
  same way, while a `scoped` resume of the task the sub-agent tab is
  named after is the tab's own fetch of its deferred transcript and is
  forwarded to the machine — the machine's replay of the parent offers
  it, with the sub-agent's chat, to a stream that never saw the
  sub-agent's `new_tab` when the chat was opened here while it ran —
  and a resume of any other task the stream never saw keeps it on the
  stream and is answered here with nothing running),
  and a surface's `ready` is told every binding, the bound tabs' and
  their sub-agent tabs', in one `tabMachines` frame before any
  transcript (the page drops a binding it holds that the frame does
  not name: it ended while the page was away), and then the
  transcript of the one bound tab the `ready` names as shown (its
  `tabId`), with the `openSubagentTab` of each running sub-agent under
  it and a `replay_deferred` offer in place of the sub-agent's transcript,
  which the surface fetches with a `scoped` `resumeSession` of that
  tab when the user opens it, as a local replay does since
  `server._open_persisted_subagent_tabs` stopped sending the
  children's `task_events` (a chat of ninety sub-agents held the loop
  for some twelve seconds per viewer): every other bound tab is
  deferred as a local tab is, the surface
  getting the `new_tab` or `openSubagentTab` announcement of each
  sub-agent still running under it (`RemoteTab.children`, the live
  announcements the stream relayed, without their replay stamps) with
  that sub-agent's last `status`, then the tab's own last `status`
  (`RemoteTab.last_status`) and a `replay_deferred` offer, and the
  page's `scoped` `resumeSession` of that chat, sent when the user
  opens the tab, is forwarded to the machine, which replays the chat
  to that connection alone while the tab stays bound
  (`RemoteTabs.replay_to` and `_resume`; replaying every bound tab
  used to send each connecting page every machine's transcripts,
  sub-agents included, ahead of its CHATS rows), the replays queued
  only once the CHATS page the surface asked for before its `ready`
  has been answered (`ServerApi.await_history_reply`,
  `HISTORY_FIRST_WAIT` 3 s, a second past the fan-out's own wait,
  after which the replays go out anyway; a connection with no CHATS
  request pending, a phone with its CHATS card off the screen, does
  not wait),
  so the rows are on the wire first; the top strip (`#top-strip`) then shows the
  machine and that machine's working directory (or, for a chat in a
  project on that machine that sets a `default_work_dir`, that
  project's folder, locked), with the directories
  picked there before in the drop-down, so an unlocked pick or the
  folder picker changes the machine's working directory, never this
  daemon's --
  `getMachineWorkDirs`, and `setWorkDir` with `machine`, which the
  daemon proxies to the machine and answers with the machine's
  `machineWorkDirs` (a pick's reply alone adds `set: true` and
  echoes the command's `token`; `sorcar._reply_machine_work_dirs`):
  a task
  sent meanwhile waits in the page for that answer, and goes to the
  folder the machine took, while a pick answered with an `error`, or
  with the folder the machine kept, leaves that task in the text box
  and the page shows why (the `error` of a read is not shown); since
  12-19 the refusal of a machine that does not take the command for
  its owner's, below, is such an `error`, which
  `sidebar_panels.machine_work_dirs` passes on at once where the
  request would have run into its timeout (these round trips, and
  `machineAction`'s
  add/remove with its handshakes to an unreachable host, run as
  background tasks serialised per machine by `ServerApi._machine_locks`,
  so a slow machine never holds up the connection's `submit`, `stop` or
  `ping`, nor another machine's requests; an app or panel poll, a `getModels`,
  a `getClaudeCodeUsage` or a CLI status probe repeated while its
  predecessor still waits on the machine is dropped,
  `ServerApi._spawn_panel_reply`, so the executor threads a slow
  machine holds stay bounded, the `getSkills` and `getPackages` lists
  excepted, which queue as described below, and a `getAppsStatus`
  with `refresh`, the Connectors refresh button's, which is the
  repeat of another such only, not of a poll the machine may answer
  from its cache); the Explorer and Source Control views
  show the machine's working directory and repository, and a file
  opened from them is read and saved there: every workspace command
  (`listDir`, `gitStatus`, `gitLog`, `gitShow`, `gitAction`,
  `fsAction`, `openFile`, `saveFile`, `checkPaths`; `listDir` carries the
  `sort` the folder's Explorer "Sort" submenu picked, one of
  `explorer.DIR_SORT_ORDERS` — `name`, `created` (birth time,
  `explorer.birth_time`: `st_birthtime`, or libc `statx` on Linux,
  read through a symbolic link as `os.stat` reads it; the inode
  change time stands in where no birth time is known) or
  `modified`, each `-asc` or `-desc`, folders still listed first and any
  other value read as `name-asc`) stamped `machine` is forwarded to
  the machine's daemon over the link and its reply, stamped `machine`,
  sent back -- `sidebar_panels.MACHINE_WORKSPACE_REPLIES` (a command
  carrying a `token` gets it echoed on every reply, success, binary or
  typed error, as does the local reply for a machine that is unknown or
  unreachable: `media/main.js` sends a tokened `openFile` for each
  `<img>` whose `src` is a file path in a result, answer, Markdown or
  task-update panel, resolved against the task's work dir, or in a
  previewed `.html`/`.md` file, resolved against the file's directory,
  shows the `fileContent` reply (`base64` bytes of a raster image, the
  UTF-8 `content` of an SVG) as a `data:` URI and, on an `error`, in a
  panel the alt text in a dashed box, in a preview the original `src`,
  the tokened reply settling the request without opening a tab; a
  transcript replayed into a tab, local or bound, leaves each picture
  embedded in a `tool_result`, or in the event that shows what a
  message was sent with (`attachments`, a steering `prompt` echo), out
  as a `lazy: {taskId, index}` handle
  (`server._lazy_replay_images`, *index* counting the transcript's
  pictures in event order, since base64 does not compress and the
  pictures were most of a replay's bytes), and `main.js` sends
  `getReplayImage` with the handle once the `<img>` comes within
  400 px of the viewport (an `IntersectionObserver` with a 400 px
  `rootMargin`; a browser without the observer fetches at once),
  stamped `machine` for a bound tab
  (`sidebar_panels.machine_replay_image_reply`, on the `panels` lane),
  the `replayImage` reply echoing the `token` with the `mime` and
  `b64`, or with an `error` for a picture the daemon no longer has);
  a replay asked for with `lazy: true` (`main.js` sends it on `ready`,
  `resumeSession` and `getAdjacentTask`) comes in pieces
  (`kiss.server.lazy_replay`): a finished task as its settings, the
  files it was sent with (its `attachments` event), a
  `trajectory` stub with the `count` of panels its Trajectory panel
  holds (and, since 2026-12-19, `LAYOUT = 5`, `pictured`: `Plan.pictured`,
  how many of those panels hold a tool-result picture, key present
  only when non-zero, read by `heldPictures` in `media/main.js` so the
  Artifacts line stands folded after a reload and opening it fetches
  the Trajectory's events once via `getTaskEvents` while leaving the
  Trajectory panel folded), its result and its final usage, a running
  task as its outline
  (the `summary` calls and every panel no summary hides; since 12-17
  a `resumeSession` that says `compact: true` too, sent by a page that
  shows the task in Compact mode, above, gets the outline without the
  panels that mode's Trajectory line stands for,
  `plan_transcript(lights, compact=True)`: `_Layout.fold_compact`
  makes every panel of the outline part of `FOLDED` but the current
  event and the one before it, the panels the stream still writes
  into, a Prompt or System Prompt panel that awaits its text, a
  Thinking panel a tool result ended, the newest `/ask` answer, the
  messages that wait for the agent and the questions no result has
  answered, a question that is sent going with the panel of its answer
  and the answer with its question, and since 12-18 every panel whose
  tool result shows a picture (`_Panel.pictured`, set by
  `_Layout.tool_result`), which the page folds and its Artifacts line
  copies the pictures of, above; a `lazy_gone` event
  stands where the left-out panels were made, panels made with
  nothing of the stream in between sharing one, its `kinds` a letter
  for each in the order made (`_Panel.letter`: `p` a panel the next
  `summary` call folds, `k` one it leaves out and moves below itself,
  `u` a typed message, `a` the answer to an `/ask` question, `q` the
  panel of an answered `ask_user_question` call, `s` the panel of a
  `summary` call, and `m`, `U`, `A` and `Q` a panel of each kind that
  a summary which is itself left out moved) and its `steers` what the
  event of each typed message among them has of `type`, `steer`,
  `text` and `promptIds` (`server._STEER_FIELDS`; nothing for a
  message whose row was deleted since), and the page puts a gone panel in
  the place of each, `appendGonePanels`), and the
  replay of a `resumeSession` that is not `scoped`, one frame for every
  page showing the tab, only when every other page connected loads
  transcripts that way too (`ServerApi._settle_lazy`,
  `WebPrinter.others_load_lazily`); the page fetches what a folded
  panel holds when the reader opens it, sending `getTaskEvents` with
  the handle the stub or the `summary` call carries (`taskId`, a
  summary's `seg`, `upto`) and a `token`, answered to the sender alone
  with `taskEventsPiece` (`taskId`, `seg`, `token` and the `events`, or
  an `error`, after which the reader can try again), and stamped
  `machine` for a bound tab, whose transcript the machine's daemon
  holds, the fetch is forwarded on an `events` lane of its own, so
  that it does not wait behind the app and panel polls
  (`sidebar_panels.machine_task_events_reply`, in the `events` queue
  of `MACHINE_READ_QUEUES`), a machine that cannot be asked being
  answered for with a `taskEventsPiece` that carries the `error`;
  the Timeline line (in compact mode while a task runs and, since
  2026-12-19, on finished tasks too) asks for the chart of the task on
  screen with `getTaskTimeline` (`taskId` and a `token`), answered
  to the sender alone with
  `taskTimeline` (`taskId`, `token` and the `svg`, the `/timeline`
  agent's chart drawn with no model by `timeline_sea.task_timeline`,
  which delegates to `timeline_sea.run_timeline` on the loaded run,
  and empty for a task with no sub-agent, or an `error`), and for a
  bound tab forwarded to the machine on the `panels` lane
  (`sidebar_panels.machine_task_timeline_reply`, in the `timeline`
  queue of `MACHINE_READ_QUEUES`);
  the welcome screen of a chat whose tasks run on a machine greets
  with the brand installed there: every `pong` names it (`brand`:
  `productName`, `tagline` — sent from `BRAND["tagline"]`, defaulting
  to `"When simplicity becomes your superpower"` with empty overrides
  ignored, though the welcome UI no longer displays it — and `logos`,
  a digest of the two welcome pictures, `machine_brand.brand_info`), `sidebar_panels._machine_row`
  passes it on in the machine's row of the `machines` reply, and the
  page fetches the pictures themselves, about a megabyte, the first
  time that welcome screen is on screen and only when the digest
  differs from its own daemon's, with a `getBrandLogos` stamped
  `machine` (`sidebar_panels.machine_brand_logos_reply`, on the
  `panels` lane) that is answered with `brandLogos` (`logo` and
  `logoDark` as `data:` URLs, `machine_brand.brand_logos`) or with an
  `error` and no picture, when the page keeps the pictures hidden;
  the share export of a bound tab asks that machine's history the
  same way (`shareChatTasks` stamped `machine`;
  `sidebar_panels.machine_share_tasks_reply` on the `panels` lane,
  answered in the background like a user's own action since the
  `share_tasks` reply may be megabytes of transcripts, and lists since
  12-17 a task that still runs with the events the printer has
  recorded of it, `JsonPrinter.peek_recording_for_task`, the events
  table being written behind the run, so that the page can fill from
  them the panels its screen has not loaded; a machine that
  is unknown or unreachable answers an empty reply carrying the
  `error`, and the page reports the share failed instead of exporting
  this daemon's history of the chat — it also refuses a reply whose
  `machine` stamp is not the tab's binding; the page itself is
  written by this daemon, `shareChat` is not forwarded, into
  `<workDir>/reports/chat-<title-slug>-<chatId>.html`
  (`chat-<chatId>.html` for a chat without a usable title;
  `_share_page_filename`), `web_server._build_share_page`, and carries,
  after the `#app` element and before the inlined share script, a
  `<footer id="share-version">` line, `Saved by <product> version
  <version>, commit <commit>`, the pair the Configuration header
  shows (`_read_version`, `_read_commit`): the version is `unknown`
  when `core/_version.py` cannot be read or holds no quoted
  `__version__` assignment; the commit is the stripped text of a
  readable `core/_commit.txt`, `unknown` when that text is empty, and
  only without the file the output of a successful `git rev-parse
  --short HEAD`, `unknown` when it fails, times out after 5 s or
  prints nothing; `shareChat` carries a `token` of the export that
  sent it and the `share_done` reply, sent to the requester alone
  with `ok` and the page's `path` or an `error`, echoes it, so the
  page tells the reply from the late one of an export it gave up
  on); a
  `submit` whose prompt is nothing but the path of an existing file,
  sent from a tab that is not running a task, starts no task on
  either daemon: the machine answers `promptOpened` and the file's
  `fileContent` (`web_server._open_path_only_prompt`), and
  `RemoteTabs` relays the content stamped `machine`, as the reply to a
  forwarded `openFile` is, so the editor tab saves and reloads the
  file on the machine, and gives the tab back the title the prompt
  displaced (`TabRegistry.retitle_if_generation`, keyed on the
  `promptId` the forwarded submit was stamped with and echoed on
  `promptOpened`, and on the registry generation, so a late answer
  never undoes a newer title); the "Open in Browser" button of an
  `.html` / `.htm` content tab (since 12-16 of an `.svg` one too: the
  page previews an SVG picture in the sandboxed frame it previews an
  HTML page in, its source an "Edit source" toggle away when the
  reply carries a `version`, which a file that is not valid UTF-8
  does not get) sends
  `openInBrowser` (`path`, `workDir`,
  `tabId`, `token`) only from a page on the daemon's machine whose
  `configData` said `opensBrowser` (the daemon is not headless,
  `browser_handoff.is_headless_environment`): the daemon resolves the
  path as `openFile` does, hands an existing HTML file's `file://`
  address to the default browser (`web_server._open_html_file`: a
  `.html` or `.htm` file and no other, so an `.svg` file is answered
  `opened` false) and answers the requester alone with
  `openInBrowserResult` (`opened`, `path`, the `token` echoed); a remote
  page, a headless daemon, a registered machine's file, or `opened`
  false instead uploads the document the preview shows, pictures
  inlined, with `stageHtmlView` (`token`, `html`, optional `name`; no
  reply) and opens `/view/<token>/<name>` in a new tab, which
  `html_views.HtmlViews` answers from memory (at most `MAX_DOCUMENTS` 8
  documents and `MAX_BYTES` 64 MiB, the oldest dropped first; a request
  that beats its upload waits up to `WAIT_SECONDS` 10 s, at most
  `MAX_WAITERS` 8 at a time) under a `sandbox` Content-Security-Policy
  without `allow-same-origin`, so the document's scripts cannot reach
  the chat page's storage, cookies or WebSocket; each document is kept
  in memory with the sender of the upload and answered only while the
  daemon still works for that sender and while their files are open (a
  request for one that is not is answered as an unknown token) (`configData` also
  carried `user`, the daemon's OS user shown at the left of the strip
  under the Chats list, until 12-18: the strip names nobody since, and
  the reply has no such field; since 12-20 that strip is `#meta-footer`,
  the last child of `#meta-panel`, which stays at the bottom of the
  right sidebar while the sections above it scroll, in the pane of a
  window 900 px wide or more and on the card of a narrower one alike:
  `#app-refresh-btn`, which reloads the page
  (`window.location.reload()`) and was `#chats-refresh-btn` at the top
  of the Chats list, at its left end and the five appearance buttons
  of `.strip-tools` (theme toggle, high contrast, auto light/dark mode
  and decrease/increase font size) at its right, all six a
  `.sidebar-tool-btn`: 32 px square (`--strip-btn`) around a 16 px SVG
  icon on desktop, 36 px on a phone or tablet (`body.remote-mobile`),
  in `var(--icon)`, their colours changing without a fade, and at 0.35
  opacity when disabled (a font button whose step would leave 10 to 20
  px, `applyFontSize`); the strip wraps when space allows, so a narrow
  panel gives the five a row of their own, while below 400 px viewport
  height (`@media (height < 400px)`) it stays on one row with
  shrinkable buttons (`min-width: 20px`); the Chats
  list has no strip under it and no expand button (and on a phone or
  tablet in a window under 900 px, no close button `#sidebar-close`
  either); since 12-16 a video or a sound file
  (a name `mimetypes` reads as `video/*` or `audio/*`,
  `web_server._stream_mime`, and a NUL byte in the first 8192 bytes:
  one without is text, a playlist say, and opens as text) is answered
  by `openFile` without its bytes, with `binary`, the `mime`, the
  `size` and a `url`, `/file/<token>/<name>` (and `noDownload: true`
  for a file over 64 MiB, which the link does not answer whole), which
  the page plays in a `<video>` or `<audio>` element;
  `file_links.FileLinks` keeps these links in memory only (at most
  `MAX_LINKS`, 256, the oldest dropped first; the token is 32 random
  bytes, and the name after it only labels the file), each with the
  file `openFile` resolved and a copy of the context of the command
  that asked, in which `web_server._file_link_response` opens the file
  again for every request, as `openFile` opens it: a request whose
  `Range` header is in the `bytes` unit gets that part as a 206, one
  range per request and at most `_FILE_LINK_CHUNK_BYTES` (8 MiB) of
  it, or a 416 with `Content-Range: bytes */<size>` when the range is
  malformed, names several parts or starts past the file's end; a
  request without such a header gets the whole file, uncompressed, or
  a 413 page for a file over `_FILE_LINK_WHOLE_MAX_BYTES` (64 MiB);
  `?download=1` makes the answer an attachment typed by
  `web_server._download_mime`; the 200, 206 and 416 answers carry
  `Content-Security-Policy: sandbox` and `X-Content-Type-Options:
  nosniff`, so no document the file holds runs in the page's origin;
  and a token no link has (the daemon was restarted, or the link was
  the oldest of more than 256) and a file that can no longer be read
  get a 404 page; a player whose parts stop coming asks for the file
  again as a reload of its tab, while the page is connected to the
  daemon and once until a player of the tab plays or the tab shows
  the reply of another request (a reload the user asked for), and goes
  on where it was, and one that gets no new link says so (`It stopped
  loading. Reload it to play it again.`), as does one whose file the
  browser
  cannot play (`This browser cannot play it.`), on the card described
  next; a file no tab can show, one that is neither
  a PDF nor an image (`web_server._INLINE_BINARY_MIMES`) nor such a
  video or sound file and holds a NUL byte in its first 8192 bytes, or
  one past its cap (the editor's `_OPEN_FILE_MAX_BYTES`, 2,000,000
  bytes, for text other than an `.html` / `.htm` page;
  `_OPEN_BINARY_MAX_BYTES`, 24 MiB, for a PDF or an image), is
  answered by `openFile` with `unsupported: true` beside its `error`
  (`Cannot display binary file: <path>`, or `File too large to
  display: <path>` with `tooLarge: true`), the resolved `path` and
  `name`, the `size`, the `mime` its name says (empty for none) and a
  `/file/` `url` of its own, with `noDownload` likewise; since 12-16
  the page gives such a reply a tab when it echoes an `open:` token (a
  clicked link, an Explorer row, "Open to the Side") or answers a
  reload of its tab, and otherwise (a path-only prompt, whose reply
  carries no token) shows its `error` as a notification, when the
  reply is for the chat on screen; the tab is a
  card with the file's name, its size and type, a sentence on why
  there is nothing to see (`Too large to show here.`, `There is no
  preview for this type of file.`) and a `Download` link to the `url`
  with `?download=1` (a `noDownload` file of the daemon's machine has
  none, and `It is also too large to download here.`; the card of a
  player that stopped loading, whose link is the dead one, has the
  `Download` button of a registered machine's file, described below,
  in its place, and likewise none for a `noDownload` file); a page on
  the daemon's machine whose
  `configData` said `opensBrowser`, for a file that is not a
  registered machine's, puts an `Open with Default App` button on the
  card, which sends
  `openWithDefaultApp` (the resolved `path`, `tabId`, a `token`), which
  is never forwarded: the daemon resolves the path as `openFile` does
  and hands the file to the platform's opener
  (`browser_handoff.open_with_default_app`: `open` on macOS,
  `os.startfile` on Windows, `xdg-open` elsewhere) unless it is a
  program (`_is_program`: an extension of `_PROGRAM_SUFFIXES`, on
  Windows of `%PATHEXT%` too, a native executable or `#!` script by
  its first bytes, `_PROGRAM_MAGICS`, on macOS a file without an
  extension that has an execute bit), and answers the requester alone
  with `openWithDefaultAppResult` (`opened`, `path`, the `token`
  echoed), `opened` false showing the `error` of the `openFile` reply,
  or `Could not open <name>` for a card whose reply had none (a
  player's, which the browser could not play or which stopped
  loading), as a
  notification while the file's tab is the content tab on screen; for
  a file of a registered machine, whose `/file/` links the page cannot
  reach, the card's `Download` is a button, whatever the file's size
  (a video or a sound file of
  one gets the card too, in place of a player: `Files of another
  machine cannot be streamed; download it to play it.`), that sends the
  `openFile` again with `download: true`, as a reload of the tab,
  answered for a file of at most
  `_OPEN_BINARY_MAX_BYTES` (24 MiB) with `binary`, `mime`
  (`web_server._download_mime`: the type its name says,
  `application/octet-stream` for none and for HTML, SVG and every
  other XML type), `size`, `base64` and `download: true`, which the
  card then offers as its `Download` link (`Ready to save.`), and for
  a larger one with `File too large to display: <path>`, a
  notification when the reply is for the chat on screen or the file's
  tab is the content tab on screen; the composer's Save button
  opens the folder dialog as "Save Prompt" (its `save` mode: a
  "File name" box under the folder list, `prompt.md` at first), on the
  machine and in the folder the Explorer shows, and saves the prompt
  as the composer held it when the button was pressed with two
  commands of the Explorer: `fsAction` with `newFile` in the folder
  picked (`workDir` that folder, `name` the file's, which may hold
  folders to create, a token `prompt:<n>`), which refuses a name that
  is taken (`exists`: the dialog then shows `<path> already exists.`
  with a Replace button), then `saveFile` (`path` the new file, or
  the one to replace, `content`, the same kind of token; for the new
  file the `version` of a file that holds nothing, so that one
  somebody wrote since it was created is a `conflict`, which the
  dialog asks about like a taken name, and `force: true` only for
  the one to replace; every `saveFile`, the editor's too, checks the
  version, unless it is forced or names none, and writes under the
  lock of the Explorer's actions,
  `fs_actions.MUTATION_LOCK`, so a rename, a paste onto the file or
  a delete runs before the check or after the write, never between
  the two); `fileSaved` closes the dialog with the notification
  `Prompt saved to <path>`, a refusal of either command stays in the
  dialog, and no save is started while the daemon is unreachable; a
  file of the viewer's computer dropped on a folder of the Explorer
  is uploaded into it with `fsAction` `upload` (`path` the folder,
  `name` the file's, which may hold the folders of a dropped folder,
  made when missing as for `newFile`, `data` its bytes in base64):
  at most `_UPLOAD_MAX_BYTES` (32 MiB) once decoded
  (`File too large to upload: <name> (the limit is 32 MB)`), decoded
  strictly (`upload failed: the data is not base64`), refused with
  `exists` when a file or a symbolic link has the name, which with
  `overwrite: true` is replaced by one rename inside the folder,
  a link itself and never written through; a folder of the name
  (also one made there while the file
  is staged), or a file where one
  of the name's folders goes, is refused without `exists`, for the
  page asks whether to replace on `exists` and neither is ever
  replaced; the file is staged and published in its folder as that was
  resolved (`fs_actions._pinned`), under
  `fs_actions.MUTATION_LOCK`.  Client-side drag and drop runs through
  `media/dragDrop.js` (`window.KissDrag`, custom MIME type
  `application/x-kiss-items`, `GONE_MS` 1,000 ms).  A mouse drags
  Explorer rows (the pressed row alone, or the whole selection when
  the pressed row is in it, a selected folder standing for the rows
  inside it), Source Control rows (not those of deleted files), file
  links, the tabs of open files, and the pictures of
  a transcript, of the Artifacts line and of the picture viewer (the
  drop handlers also accept held-file items — `{kind: 'file', name,
  type, size, get}` — from any drag source that supplies them, calling
  `get()` lazily on drop via `itemFile` for chat attachments and
  Explorer uploads, not moves or terminals); files
  and folders of the user's computer and the pictures and links of
  other pages are dragged in from outside.  `KissDrag.pasteChoice`
  also decides `'text'` vs `'files'` for pastes into a text box that
  accepts files (reading `files` and `items` of kind `'file'` via
  `carriedFiles`: `'text'` when no files are present, `'files'` when
  `text/plain` has no non-empty lines or any file is not `image/*`,
  `'text'` when parsed `text/html` via `DOMParser` (`shownBy`) has
  non-empty text so word-processor and spreadsheet copies paste as
  text rather than rendered images, `'files'` when every non-empty
  plain-text line names one of the files (`namesFile`) or the HTML
  holds one `<img>`, and `'text'` otherwise); the composer's `paste`
  listener skips attaching clipboard file items when `pasteChoice`
  returns `'text'`.  The
  chat takes a drop on its transcript and on its composer
  (`takeDrop`): a file or a picture becomes an attachment, and the
  path of a machine's folder or a plain link goes into the message at
  the caret (so does the path of an empty or too large file, and the
  address of a web picture the page may not fetch), while a folder of the user's computer only raises a
  notice, because a browser gives the page no path for it (the
  Explorer's menu has `"Add to Chat"` for whoever does not drag, as on
  a touch screen); what was dragged out of the transcript cannot be
  dropped back onto the transcript.  An Explorer folder moves in the
  entries dragged onto it from the Explorer, or copies them with Ctrl
  or Alt held; a file link or a tab dropped on it is not moved.  Files
  and folders of the user's computer and pictures of the page dropped
  on it are uploaded (at most `UPLOAD_MAX_FILES`, 200, files of at
  most `UPLOAD_MAX_BYTES`, 32 MiB, each — notice `'Too large (over 32 MiB): ...'` — asking before a file is
  replaced); the picture viewer's picture is a path item of its file,
  not an upload.  A terminal takes only path items of the machine its
  shell runs on and types their shell-quoted paths
  (`typeIntoTerminal`).  A folder of the Explorer that is listed again
  (the Explorer's refresh button, a file action of the page, the
  daemon's task news, after which a task may have written files)
  keeps the row of every entry that is still there, an open folder's
  with its contents (`handleDirListing`), and since 12-20 a kept row
  that is already in its place is not taken out of the document
  either: every kept row went through a `DocumentFragment` and back
  until then, which dropped a focused row's focus (given back
  afterwards) and, in Firefox, the drag the mouse had been pressed on
  a row for.  A drag that rests on a folded Explorer folder
  or on a tab that is not on show opens it after `DROP_OPEN_MS`
  (700 ms), the daemon's answer for a dropped file of a machine is
  awaited `DROPPED_FILE_TIMEOUT_MS` (60 s) at most, and pictures or
  links dragged out of sandboxed HTML or Markdown previews travel over
  a nonce-bootstrapped private `MessagePort` (`previewDragBridge`,
  acting only on `isTrusted` events): `repeatPreviewDrag` sends
  `dragover` again every `PREVIEW_DRAG_REPEAT_MS`, 250 ms, and gives
  the drag up on a run more than `PREVIEW_DRAG_LOOSE_MS`, 500 ms,
  after the pointer was seen with its button up, or once the bridge of
  a frame on show has stayed silent for more than
  `PREVIEW_DRAG_SILENT`, 6, of its runs in a row.
  `fs_actions.compare_files` passes `--git-dir` `os.devnull` to its
  `git diff --no-index`, so no surrounding repository's git filters or
  textconv run; the
  settings sheet opens for the machine too, so its commands
  (`getConfig`, `saveConfig`, `getMyModels`, `getClaudeCodeStatus`,
  `getCodexStatus` (whose `claudeCodeStatus` and `codexStatus`
  repeat the `generation` the read carried, so the sheet keeps the
  newest read's answer), `startCodexLogin`, `saveMyModel`, `deleteMyModel`
  (a refusal of either, like a `saveConfig` that could not be
  written, is an `error` event to
  the sender alone that names the `command` and repeats the
  `generation` its request carried, since two saves may await their
  answers at once, `_send_error_to_sender`; the `work_dir` or
  `default_model` a save refuses is a `notice`, below),
  the five of its "Access my machine from the Internet" subpanel:
  `getTunnelStatus`, `setTunnelMode` (`mode`, one of `cloudflare`,
  `cloudflare-named`, `tailscale` and `kiss-relay`; for the named
  Cloudflare tunnel also its `token` and `url`; `passwordOnly: true`,
  accepted for `cloudflare` alone and refused for any other mode,
  explicitly allows the free Cloudflare tunnel without a sign-in on
  the remote password alone, storing `tunnel_password_only: true` in
  `config.json`, while any other mode still requires a sign-in and
  clears it, and an optional `remotePassword` string with
  `passwordOnly: true` names the password shown in the Settings sheet
  (saved just before if it was edited) so the daemon refuses the
  choice if another password is stored instead — for instance after a
  failed save, a timed-out forwarded save to a registered machine, or
  a change made elsewhere — and the sheet then re-reads the machine's
  settings (`getConfig`) so the box shows what is actually stored; a connection's picks
  are stored one after another in the order picked, on this daemon
  and on a machine, `ServerApi._spawn_after` on `_pending_modes`, so
  of two picked in quick succession the second is the one kept) and
  `tunnelLogout` (which signs out the tunnel account and also backs
  the sheet's **Stop** button for a password-only free tunnel,
  clearing `tunnel_password_only`, taking its turn on both
  `_pending_logins` and `_pending_modes` per connection and machine so
  a **Stop** right after choosing the free tunnel runs after it and
  stays stopped), each answered with `tunnelStatus`
  (the `modes` on offer, the `mode` in force, `locked`, the tunnel's
  public `url`, the tunnel `server` and `name`, the sign-in
  `providers`, the `account` signed in and its `provider`, `login`,
  `loginError`, `signInRequired`, `passwordOnly` (true when nobody is
  signed in, `tunnel_password_only` is stored, and `cloudflare` is the
  mode in force — true even before a remote password is set, and
  false whenever an account is signed in: a sign-in clears the stored
  choice, and one stored afterwards by a `setTunnelMode` with
  `passwordOnly: true` is not reported while the account publishes the
  machine; the key's presence tells the page the daemon supports the
  choice; on the daemon, `tunnel_backends.may_publish(free)` — via
  `_tunnel_refusal(free)` in the watchdog and
  `RemoteAccessServer._may_start_first_tunnel` with `_runs_free_tunnel`
  at start-up — lets the free Cloudflare tunnel start and stay up
  without a sign-in while `remote_password` is set and
  `tunnel_password_only` is `true`, whereas every other mode still
  requires a signed-in account; in the Settings sheet `useFreeTunnel`
  refuses an empty password box with `Type a remote password first.`,
  saves edited fields via `saveSettingsEdits()` before sending
  `setTunnelMode`, and `tunnelSignedOutMachine` clears once
  `passwordOnly` is true so the subpanel folds normally), `tokenSet`
  (never the token), `tunnelUrl`
  and `isOwner` (always `true`), plus an `error` when the change was
  refused; every `tunnelStatus` repeats the `generation` of the
  command it answers, 0 for none: the sheet stamps the polls it sends
  while a tunnel starts or a sign-in waits and takes only the answer
  to one of them for the outcome, not a status that was on its way
  before), and `startTunnelLogin` (`provider`, `google` or `okta`,
  with an optional `server`, `name` and `generation`, the click's
  number), answered to the sender alone with `tunnelLogin` (a private
  one-use `browserUrl` to open directly, a legacy device prompt's
  `url`, `code` and `completeUrl`, or an `error`, echoing `generation`
  — 0 when the command carries none, as the replies of the other
  tunnel commands do, and put back from `request_generation(cmd)` on
  a forwarded reply, whose link stamped a number of its own, in
  `sidebar_panels.machine_settings_reply` — so a late reply from an
  earlier click cannot open a tab for another attempt;
  `showTunnelLogin` drops replies when no start is pending or when a
  truthy `ev.generation` does not match `tunnelLoginGeneration`).  On the daemon,
  `tunnel_backends.RelayLogin._run` launches `kiss-relay login` with
  `KISS_RELAY_BROWSER_LOGIN=1` in the subprocess environment (an env
  switch rather than a flag so older installed clients ignore it and
  fall back to a device prompt); when the client prints
  `kiss-relay: browser login: open <url>`, `RelayLogin._follow`
  validates the link with `tunnel_backends.browser_login_url(relay,
  address)` (must be an `https://` URL matching the configured relay's
  canonical origin via `_origin` — case-insensitive host, `:443`
  normalized to the implicit default port while other non-zero ports
  are preserved, no userinfo or port 0 — and
  `/v1/login/browser?ticket=<token>`,
  cancelling with `The tunnel server returned an invalid sign-in
  link.` otherwise).  One login runs at a time (`start_login`): an
  identical request (`provider`, `relay_url`, `name`) shares an
  in-flight client download or a waiting legacy device prompt
  (`"browserUrl" not in replaced.prompt`), whereas a waiting login that
  already holds a `browserUrl` is cancelled and replaced so each click
  gets a fresh single-use ticket; any other request replaces the
  waiting login unless refused, which leaves it waiting
  (`_login_refusal`: an unknown provider, or a server or name other
  than the one `KISS_RELAY_URL` or `KISS_RELAY_NAME` sets).  Every
  `RelayLogin` ends: one whose client names no page within
  `LOGIN_PROMPT_SECONDS`, 60 s, ends with `The tunnel server did not
  answer in time.`, and one still waiting after `LOGIN_SECONDS`,
  900 s, plus `LOGIN_GRACE_SECONDS`, 120 s, ends with `The sign-in was
  not approved in time.`.  On the page (`media/signInCard.js`,
  `window.SignInCard = {reserveTab, finishTab, build}`, and
  `media/main.js` `startTunnelLogin` / `finishTunnelStart`), a click
  outside the standalone app window reserves a blank tab during the
  user gesture (`SignInCard.reserveTab`: `window.open('about:blank',
  '_blank')` with `opener: null`) and `SignInCard.finishTab(tab,
  browserUrl)` navigates it with `tab.location.replace(browserUrl)`
  once `tunnelLogin` arrives (or closes the still-reserved blank tab
  on a failure or legacy device-code reply, or if the start is
  abandoned before a reply via sign-out, disconnect, switching
  machines or closing Settings; once `showTunnelLogin` consumes the
  start and navigates that tab, the card's Cancel removes the card
  and sends `cancelTunnelLogin` without closing the provider tab),
  while in the standalone app
  window (`inAppWindow()`) `finishTunnelStart` opens `browserUrl` via
  `openWebLink(browserUrl)` (the local daemon's `openExternal`, even
  for a remote machine's sign-in); `SignInCard.build` validates the
  reply (`validPrompt`: rejects errors, requires an `https://<host>/v1/login/browser?ticket=<token>`
  URL accepted by `new URL(...)` for `browserUrl`, or both `url` and
  `code` for a legacy device prompt), renders a `newTabLink` (`Open
  sign-in page`, marked `data-native-link` so the browser opens it
  outside the standalone app and iOS Safari follows the tap) as a
  fallback when popups are blocked alongside `Waiting for sign-in…`,
  an optional `Sign-in expires in …` timer (`expiresAt`) and `Cancel`,
  and for a legacy device prompt renders the two copyable steps
  (`addDeviceSteps`: `url` linked via `newTabLink` to `completeUrl ||
  url` when `https://`, plus the `Add it first` Google `AddSession`
  helper line when the link is `https://www.google.com/device`,
  `Waiting for your approval…`, optional `The code expires in …`, and
  `Cancel`).  `cancelTunnelLogin`, the card's Cancel, ends a sign-in
  that still waits (`tunnel_backends.cancel_login()`) and is answered
  with `tunnelStatus` (sent once: the page does not replay it after a
  reconnect; a `startTunnelLogin` sent after a cancel or a
  `tunnelLogout` starts once that is done, per connection and machine,
  `_pending_logins`, so the cancel never ends the sign-in that replaced
  the cancelled one, while a cancel is never held up behind a start) --
  and `getClaudeCodeUsage`, which the model picker's tooltip sends for
  a `cc/` model and `claude_code_usage.claude_usage` answers as
  `claudeCodeUsage` with the Claude plan's `plan`, `available`,
  `limits` and `credits`, or an `error` --
  `sidebar_panels.MACHINE_SETTINGS_REPLIES`) stamped
  `machine` are forwarded the same way, their replies stamped `machine`
  and `forwarded`, a machine's `error` frame coming back as the reply's
  `error`, and a `saveConfig` that changes or clears the machine's
  remote password leaves its registration here as it is, since the
  link is admitted by the two machines' keys and by no password (the
  password a machine was added with is proved once, during enrolment,
  and is not kept; a daemon
  answers a save, `remotePasswordChanged` then `configData`, before
  the `models` reply that follows it, and a save that names a
  `default_model` first asks the SEA of that name alone whether it is
  a model, so the answer waits for no listing of the models: it is
  waited for `_SAVE_CONFIG_REPLY_SECONDS`, 15 s, longer than the
  link's usual budget, the time of that one check; the machine lists
  its models on the connection the save came in on and reads that
  connection's next frame only afterwards, so the link drops its
  socket in the turn the answer arrives,
  `MachineLink.request(close_after=True)`, and its next request, the
  Machines app's ping included, opens a connection of its own
  instead of being reported as unanswered behind that listing; the
  sheet of a registered machine shows and saves that machine's Max
  budget per task, Default model and Default working directory, and
  since a daemon refuses a `work_dir` it cannot run tasks in or a
  `default_model` it does not offer with a `notice` frame the link
  skips, `sidebar_panels._refused_defaults` compares the asked
  `config` with the one the machine's `configData` reply kept and puts
  the refusal in the reply's `notice`, "<folder> cannot be used as the
  working directory; keeping <folder>." or "No model is available
  under the name "<model>"."); an open sheet
  whose drop-down machine changes (a tab switch, the daemon's binding,
  another surface's pick) takes an unsaved in-place custom-model
  edit out of the boxes and keeps what was typed for the machine it
  was made for, in the page's memory, until the sheet shows that
  machine again (`parkCustomModelEdit`), saves the edited settings
  fields to the machine they were made for, then loads the new
  machine's settings (`main.js` `syncSettingsMachine`); the chat
  input's model picker is that
  machine's picker too: `getModels` and `selectModel` stamped `machine`
  (`sidebar_panels.machine_models_reply`; a `getModels` travels on a
  `models` lane of its own and is waited for `_MODELS_REPLY_SECONDS`,
  15 s, longer than the usual budget, because a daemon's first listing
  imports every SEA script and a slow SEA is waited for, and a machine
  that is only slow to list must not be backed off as not answering;
  `selectModel` is no longer
  in `remote_tabs.FORWARDED_COMMANDS`, which holds the tab commands a
  bound tab sends to its machine instead of running here: `submit`,
  `run`, `stop`, `userAnswer`, `appendUserMessage`, `interruptTool`,
  `editSteerMessage`, `deleteSteerMessage` and `forceSteerMessage` (the
  Edit, Delete and Force buttons of a typed message the machine's task
  has not read yet),
  `worktreeAction`, the Merge/Discard bar of a bound tab acting on the
  worktree its task left on the machine, whose `worktree_result` comes
  back stamped with the tab and, like every `worktree_result`, with the
  `action` (merge or discard) it answers (the press names the
  `worktrees` its bar was shown for, the `branch` and `worktreeDir`
  of each as the `worktree_done` listed them, and one shown for other
  worktrees than those pending by then, a later task of the tab
  having left its own, is refused to the pressing connection alone
  (a bound tab's is its stream to the machine, which relays the
  refusal as it does the tab's other frames, not to the pressing
  page alone), `stale` and
  `retryable`, with "These are not the changes this button was shown
  for ...", `merge_flow._handle_worktree_action`) — a run's `clear`
  likewise
  carries its starting `workDir`, and `WebPrinter` logs both per tab
  (`_begin_tab_run`) so that a report a task wrote under `reports/` is
  asked for with `openFile` `report: true` and `since` (the `ts` of its
  `Write`) and served by `_resolve_report_file` only once
  `WebPrinter.worktree_merged` knows every worktree it may have been
  written in to be merged (a git-ignored file then is not, a file still
  inside a worktree never is), or that the run made none, and `getAdjacentTask`, the chat's task
  before or after the one on screen, which only the machine's history
  can answer) bring the machine's own model
  list (each entry carrying `uses` and `last` from that machine's
  `model_usage`) and default model, record the pick in that machine's
  `model_usage` and on the local tab (`pickedModel` and
  `pickedModelMachine` in `TabRegistry`) without changing either
  daemon's global `default_model`, while `RemoteTabs.route` attaches
  the tab's `pickedModel` for that machine to any forwarded `submit`
  or `run` that names none (and resuming a different remote chat in
  the tab clears its picks); a `run` that says which machine its
  sender meant, `machineId` (the machine's key, or its address, as
  `daemon_client.run(machine_id=...)` sends it for a sub-agent
  dispatched to a machine), is refused with
  `<name> names another machine than when the task was sent` when the
  name is registered for another machine by the time the tab is
  bound; the `models` reply echoes the command's
  `generation`, which the page no longer sends: a pick changes no
  default, so the `selected` of any reply is the machine's default and
  the chat's own pick stands over it (`main.js` keeps every
  machine's last list and default in `machineModels`, re-syncs the
  picker whenever the drop-down's machine changes, and shows a running
  agent's model override only on the machine its task runs on), and a `submit` to a
  registered machine carries no `useWebTools` override, so the machine
  applies its own setting; the `@` mention picker of a bound tab lists
  the machine's files, its `getFiles` (with the tab's browse folder as
  `workDir`; every successful `files` reply, local or forwarded, echoes
  the directory it was resolved for as `workDir`, the daemon-wide one
  for a request that named none (the empty `files` list built for a
  machine that is not registered or unreachable carries the `error`,
  `prefix` and `tabId` but no `workDir`,
  `sidebar_panels.machine_files_reply`), and the page drops a list for a
  directory the tab no longer browses, so a workspace pick on another
  surface that lands while a cold index builds leaves none of the old
  workspace's files in the picker, `autocomplete._emit_files`) and
  `recordFileUsage` stamped `machine`
  (`sidebar_panels.machine_files_reply`, `machine_file_usage`): a
  folder the machine has not indexed is answered `loading` at once, so
  the forwarder asks again at growing intervals (0.2 s doubling to
  2 s) for up to `FILES_INDEX_WAIT` (60 s), a list echoing another
  `prefix` or `tabId` (an earlier request's, sent after that one had
  returned `loading`) asked past as well, the replies produced in the
  background in the order asked per connection, tab and machine
  (`ServerApi._spawn_after`, `_pending_files`), and `recordFileUsage`
  has no reply (`MachineLink.request` with an empty reply type returns
  `{}` once the command is sent, or with `taken=True` waits through
  two `ping`s for an `error` frame from the remote before returning
  `{}`; a lost count is logged), nor has the
  Recommendations section's `recommendationClicked`, forwarded like
  it on the default link lane and recorded on the shown machine
  (`sidebar_panels.machine_recommendation_clicked`; that machine's
  `recommendation_clicked` takes a `position` — the 1-based index
  among currently listed non-`.recommendation-past` rows, or `shown`
  for a `.recommendation-past` task no longer listed — and a `shown`
  of up to `MAX_RECOMMENDATIONS`, 100, since 2026-12-19; a lost click
  is logged), nor has `recommendationSeen`, forwarded the same
  way (`sidebar_panels.machine_recommendation_seen`; calls
  `recommendations_sea.drop_recommendation` when automatic rotation's
  next active tick drops the outgoing suggestion from the previous
  automatic tick if that same-machine row is still listed and not back
  on show, logging a lost drop); the
  Schedule, Skills, Extensions, Plugins, Connectors (the
  `appsStatus` reply), and Spend apps (opened from the Apps panel) and
  the sidebar's Recommendations section show
  the machine too, their commands (`getCronJobs`, `cronAction`,
  `getMachines`, `machineAction`, `getAppsStatus`, `appAction`,
  `getSkills`,
  `searchSkills`, `installSkill`, `deleteSkill`, `getPackages`,
  `searchPackages`, `installPackage`, `deletePackage`,
  `getSpendReport`,
  `getRecommendations` -- 16 commands in `sidebar_panels.MACHINE_PANEL_REPLIES`)
  forwarded the same way on a link lane of their own
  (`machines.link_for(machine, "panels")`, so the up-to-45-second app
  probe holds up no submit, settings or Explorer request; a `machines`
  reply is waited for `SSH_TIMEOUT + ENROLL_TIMEOUT +
  DNS_TIMEOUT_SECONDS` longer than the link's usual budget, since the
  machine pings its own machines first and an `add` enrolls the new
  one; a `skillSearch` reply is waited for 30 s longer, a
  `packageSearch` reply 60 s longer (`package_registry.SEARCH_SECONDS`,
  the 45 s all the downloads of one search may take together, plus
  15 s) and a `skillInstall` or `packageInstall` reply 900 s longer,
  `_SKILL_REPLY_SECONDS`, each on
  a lane named like the reply, so that neither the other apps' and
  panels' polls nor a search during an install wait for it; each app entry of
  `appsStatus` carries `accounts: [{name, channel}]`, the accounts
  that are signed in (`default` first, then the named ones in name
  order, `auth_status.agent_accounts`; an account's `channel` is
  `{chats, error}` for its gateway jobs that are scheduled, the chats
  they serve and what the last tick of one said when it failed, and
  `null` when none is scheduled, `sidebar_panels._channel_view`; a
  gateway job is a cron command job that ticks the app's channel CLI
  on a chat (`cron_agent.gateway_target` reads the app and the chat
  off its command, so a gateway that was scheduled as a prompt job is
  no channel here and only the Schedule app lists it) and is the
  channel of the account its command's
  `--workspace` names, of `default` without one; the app's own
  `channel` is kept as `default`'s for older pages) and `oneAccount`
  (the sentence that says why a single-account connector, iMessage or
  WhatsApp, has one account, `""` otherwise:
  `BaseChannelAgent.one_account`, which such a connector's agent
  raises as a `ValueError` when it is built for any account but
  `default`); in the web app a click on a connector's tile
  opens the window of its accounts in the grid itself
  (`li.app-accounts` under the tile's row, `openAppWindow` in
  `media/main.js`): a row per connected account and per account that
  a task launched from the page is connecting, a connected one with
  **Stop channel** when it takes tasks from a chat, **Use for tasks**
  when it does not and the app has a gateway mode (a task in a new
  chat sets the gateway up, `appChannelPrompt`; while that task is
  awaited the row says "A task is setting this account up for
  tasks…" and has neither button) and a trash whose
  **Delete** / **Cancel** question disconnects it; **Add account**
  asks for the new account's name (`appAccountName` makes it lower-case
  letters, digits and `_`, a letter or a digit first, at most 32
  characters, as `channel_accounts.checked` accepts one; `default` is
  offered while that account is not connected) and launches the task
  that connects it in a new chat on the shown machine (`appAuthPrompt`,
  which for a named account has every `run_agent` of the app's agent
  pass the options `{"workspace": "<account>"}`), while for a
  single-account connector it connects `default` without asking and
  is hidden once that account is connected or a task is connecting it
  (a daemon from before accounts names none: its app shows `default`
  when it is connected and counts as a single-account one,
  `appWithAccounts`);
  an `appAction` (`stopChannel` or `disconnect`, with an optional
  `account`, `"default"` when the command has none, as an older page
  sends it: `sidebar_panels.action_account`) acts on one account of
  an app: it removes that account's gateway jobs, paused ones too,
  from the machine's cron store (read, picked and saved in one hold
  of the store's lock, a job counting by the gateway its command
  names then and not by its id; a store that cannot be read is the
  action's `error`, `the cron job store cannot be read: ...`, and
  nothing is disconnected, since its gateways may still be there)
  and, for `disconnect`, forgets the account's sign-in in a
  subprocess (`auth_status.disconnect` runs
  the module with `--disconnect <app> <account>`; `forget_account`
  signs `default` out with the app's `clear_*_auth` tool and deletes
  a named account with its sign-in, its folder and its vault entry,
  `delete_named_account`, a Slack workspace with Slack's own
  `_remove_workspace`) and probes the apps again, an account the
  probe still lists being the reply's `error`; an action that is
  neither of the two, or an `account` that is no account name and
  none the app's probe lists, is refused before anything is touched
  (`_action_refusal`), and
  an action on a named account is forwarded only to a machine whose
  `appsStatus` names accounts (`_unsent_app_action`: an older daemon
  would act on `default`);
  it is waited for two probe timeouts longer on the `appAction` lane,
  and its `appsStatus` reply repeats `action`, `app`, and `account`
  and carries `error`, `""` when it went through (the page tracks
  in-flight actions per `(app, account)` and shows the action as under
  way until that reply, so `sidebar_panels.app_action` returns one
  also after an action that raised: the `error` alone, without `apps`,
  as nothing was read); every `appsStatus` reply with apps names the
  `run` of the daemon that read them and its `serial`, the count of
  that run's replies in the order the apps were read in
  (`sidebar_panels.apps_reply`: the probe when one is due, the channel
  jobs and the number are taken under one hold of `_apps_lock`, which
  `app_action` holds from before the action to the end of its reading;
  a refresh's request is timed before it waits for the lock and is
  answered by a probe that began after it (since 12-20, when a probe
  came to be timed at its start; until then by one that had ended
  after it), so refreshes that wait for the lock together share one
  probe, while one asked during a probe has the apps probed again,
  as that probe may have read the sign-ins before the change the
  refresh is for, and an action's reading asks
  after the disconnect, so no probe begun before it answers it), and
  the page paints no apps of a reply of the run it shows with a lower
  serial than the one shown, since replies may arrive in another order
  than they were read in (a poll's and an action's are made by two
  background tasks and travel on two lanes): such a poll's reply is
  dropped whole, and such an action's reply still ends the action,
  tells its `error` and has the Schedule asked again
  (`handleAppsStatus` in `media/main.js`)), an unreachable
  or refusing machine answering with an empty
  reply of the expected type plus the `error` (a `cronAction`'s,
  `machineAction`'s, `searchSkills`'s or `searchPackages`'s reply,
  this daemon's own or a forwarded one, also
  echoes the command's `generation`, 0 when it had none: the Schedule
  app stamps each save of a row's in-place editor, an `update`,
  with one (`cronSaveGeneration`; the app headers no longer have
  add forms, and a row shows its run times in the viewer's own time
  zone, with the zone's name, `scheduleTimeText`, while the machine
  that runs the job evaluates a cron expression in its own local
  time; since 12-20 a row (`scheduleRow`) is the job's name, a
  `running` badge while the job runs, else a `paused` one while it is
  disabled, a fold button and a "…" button whose menu,
  the popover of a Chats row (`makeSidebarRowMenu`), holds edit, run
  now (disabled while the job runs), pause or resume, copy (the
  prompt or the command, verbatim) and
  delete, a `cronJobs` reply waiting while a row's menu is open
  (`showCronJobs`), but for the reply to the removal that menu
  confirmed (`panelRowMenuParks`); a row starts folded, with the
  prompt, or the command after `$ `, as its tooltip, and stays as the
  user set it until the page is reloaded (`scheduleUnfolded`, by job
  id); unfolded, the row
  shows that text, the next run and, for a job with an outcome, when
  the last run ended (`lastEndedAt`, the job's `last_finished_at`, which
  "run now" stamps too; its `last_run_at` for an outcome recorded
  before the store kept that time, `sidebar_panels.cron_jobs_report`),
  and folded or not its last line says `No finished run yet` before
  the job's first outcome, else whether the last run succeeded
  (`lastStatus` `ok`, or `silent` for a run with nothing to report)
  or failed (`error`, which `cron_agent` also records for a job that
  could not start and for one it disabled as malformed); the page
  words a `missed` status too (`Last run missed`,
  `SCHEDULE_LAST_RUN`), which `cron_agent` never records, and shows
  any other status as it is, with no mark; the line ends in a
  "Show chat" link when the row carries
  `lastChatId`: the chat of `lastTaskId`, the daemon task of that run
  that `cron_agent._execute_job` stores as the job's `last_task_id`,
  both empty where the run had no task (a command job, a run that
  ended before the daemon named its task, an `error` recorded for a
  job that did not start) and once the task has left the
  history, and the link opens that chat at that task in the chat
  pane as a row of the Chats list does), so it closes the editor only on the reply to its own
  save whatever the order two saves of a job are answered in, and the
  Skills, Extensions, and Plugins apps stamp each
  search with one and show the answer to their newest search only,
  since two searches may ask for the same text), so `getMachines` and
  `machineAction` can target a remote machine while the top strip's
  drop-down keeps listing this daemon's registry via an unstamped
  `getMachines` (the **Machines** app is on this daemon's registry
  too; since 12-18 Task Info moved out of the right sidebar into the
  chat as a folded line (`#task-info`), and since 2026-12-25 the right
  sidebar — named **Side panel** in the page (`PANE_LABELS`,
  `#meta-drawer-btn`, `#meta-close`; **Task info** until 12-18) — holds
  two sections whose bodies share the panel's
  remaining free height by `data-share` weights (`applyMetaSectionLayout`
  in `media/main.js`, 3:1 by default until resized or until
  Recommendations is collapsed, and while an unexpanded
  Recommendations body shows a card it has `min-height: auto`
  (`main.css`) so it is never shorter than `#meta-recommendations-list`
  — capped at `min(var(--meta-body-share, 33vh), 33vh)` — taking any
  shortfall from Apps above it, which scrolls;
  `resetMetaSectionsForVersion` compares the daemon's running version
  from `window.__TIPS__.version` / `tipsData` against
  `localStorage[META_SECTIONS_VERSION_KEY]` — `'kiss-meta-sections-version'`
  — and on a new version reopens the sections and clears saved
  heights): **Apps** (`#meta-launcher-section`, `data-share="3"`;
  since 12-26 it has no header and no chevron, so it never folds, and
  `setupMetaSections` ignores a collapsed flag an older page stored
  for it: its first row, `.meta-section-top`, holds the search box
  (`#meta-launcher-search`) or, while an app is open in the section,
  the back button (`#meta-app-back`, `← Apps`), followed at the right
  end by `#meta-collapse-btn` (since 12-27, a `_` button shown on the
  desktop layout, `>= 900px`: `setMetaCollapsed(true)` adds
  `meta-collapsed` to `<body>`,
  stores `'1'` in `localStorage` under `kiss-meta-collapsed`, drops
  `'meta'` from `shownPanes()`, so `#meta-panel`, its grip and
  `#meta-resizer` leave the grid, shows `#meta-apps-btn` at the right
  end of `#top-strip` (as large as the `_` and the strip's one
  button on a filled ground: on `--grad-brand`, in the ink
  `--on-brand` and with `--shadow-sm`, as `#new-chat-row` is, with
  `--glow-accent` under the pointer) and moves the focus to it; the
  press moves the
  panel's column and its handle's 5px and nothing else
  (`layoutPanes(true)`: every pane asks for the width it has on
  screen): the content pane has them (`metaLoan`), or the chat when
  no content tab is open, every other pane keeps its width in every
  pane order (the chat but for the shortfall below), and
  `#meta-apps-btn`, pressed next, ends at the widths before (the
  panel asks for the width it lends; panes widened meanwhile are
  fitted again, `fitPaneWidths`); a
  window resize, a content tab that opens or closes, a preference
  reset and a reload fit the panes from the stored widths as with the
  panel open, the panel at its place in `paneOrder`, and then lend
  its column; a width given to the content pane meanwhile is stored
  without that loan (`takePaneWidth`), so it may be under the pane's
  least width: the pane then stands at its least width beside the
  open panel and, collapsed, has only the part of the loan beyond
  that shortfall, the chat having the rest; while the panel is
  collapsed `pollScmBadge` asks for nothing and task news or another
  chat starts no reload of the Explorer or Source Control view
  (`appOnScreen` is false; task news marks them `explorerDirty` /
  `scmDirty` in `refreshSidebarDataViews`), the reply to a request
  already sent is handled without looking at the panel and sends
  what it owes (the folder listing queued as `refreshAfterLoad`, the
  tree `adoptAwaitedListing` builds or, for a chat that moved on,
  asks for afresh, the log that `handleGitStatus` asks again) and the
  30-second poll of the other panels (`requestSidebarPanels`) goes
  on;
  clicking `#meta-apps-btn` (`onMetaAppsClick`) ends a panel's fill of
  the window (not the content pane's: the panel stands beside that
  pane, see `#content-pane.kiss-expanded` below), brings `#meta-panel`
  back with the app it had open and brings an Explorer or Source
  Control view on show up to date (`refreshSidebarDataViews`); the
  stored choice has
  no effect below `900px`), the last thing in the row: since 12-27
  the section has no button that makes it fill the window) and
  **Recommendations** (`#meta-recommendations`, `data-share="1"`;
  since 12-27 it has no header strip either: its fold button
  (`.meta-section-toggle`, **Collapse the recommendation** / **Show
  the whole recommendation**) and, right of it, the fill-the-window
  button (**Expand Recommendations**) stand in the top right corner
  of the recommendation card (`.recommendation-tools`, both hidden
  when no card is on show; `onRecommendationsScroll` toggles
  `.over-text` on `.recommendation-tools` while
  `#meta-recommendations-list` is scrolled so the corner buttons keep
  a backing over scrolled card text); folded, the card is one line (its icon
  and the sentence cut with an ellipsis), **Apps** gets the room,
  and rotation rests;
  visible in `chat.html` rather than pinned at the bottom or
  initially hidden, `#meta-recommendations-list:empty { display: none; }`:
  with no task to show, `renderRecommendations` and
  `paintRecommendations` in `media/main.js` disable both step buttons
  (while both card buttons stay hidden) and show either the machine
  reply's `error` in
  `#meta-recommendations-status` (`meta-info-status is-error`,
  `aria-live="polite"`) or `#meta-recommendations-empty` with the
  6-hourly note and a `.meta-example-cmd` (`role="button"`) whose click,
  Enter or Space inserts `/recommendations now` into the message box;
  the 30 s timer (`RECOMMENDATIONS_CYCLE_MS`) is started by
  `restartRecommendationsCycle` only when `nextRecommendation()` is
  non-empty and the section is not expanded, while each
  `onRecommendationsCycle` tick is skipped while the page is hidden,
  the section is collapsed, the pointer hovers the body or focus is
  inside the body outside `.recommendation-tools` (focus on the card's
  fold or expand button does not pause rotation); on an active tick, it looks up the previous tick's
  outgoing task (`recommendationLeft`) among listed rows when it
  belongs to the current `recommendationsFrom` machine and more than
  one listed row remains, then records the current row's task and
  machine in `recommendationLeft`; if found and not the one on show,
  it removes that row and sends `recommendationSeen` (`{task}` plus
  `machine` when set, to drop it via `drop_recommendation`, keeping the
  last remaining listed task even when the reader stepped back from
  it); it then steps forward if `nextRecommendation()` is non-empty
  (returning without rechecking, so the interval can stay running until
  a later active tick if no next task remains) and otherwise repaints
  the step buttons and calls `restartRecommendationsCycle` to stop the
  interval; since 12-26 a card (`recommendationRow`) shows the icon,
  uppercase kind name and launch arrow (`.recommendation-go`,
  `RECOMMENDATION_GO_SVG`) — the kind is the first matching entry in
  `RECOMMENDATION_KINDS`, matched mostly by case-insensitive opening
  verb except `plan` also matches `calendar` anywhere and `idea` is
  the `/^/` fallback, with `data-kind` selecting one of 7
  `--recommendation-hue` CSS hues (default `--brand-a`) and a corner
  glow in `main.css`: `fix` / Bug fix (`--red`): fix, repair,
  resolve, debug, patch; `check` / Review (`--green`): check, verify,
  audit, review, confirm, validate, test, ensure; `research` /
  Research (`--accent`): find, look, search, locate, investigate,
  research, trace, diagnose, explain, identify, figure; `analysis` /
  Analysis (`--purple`): compare, measure, group, count,
  analyze/analyse, benchmark, profile, rank, track, estimate,
  calculate; `write` / Writing (`--yellow`): write, draft, document,
  prepare, outline, summarize/summarise, describe, record; `message` /
  Message (`--cyan`): post, send, reply, email, message, tell, share,
  notify, announce, ask; `plan` / Planning (`--purple`): block,
  schedule, plan, book, remind or `calendar` anywhere; `housekeeping`
  / Housekeeping (`--yellow`): put, move, collect, gather,
  organize/organise, sort, archive, remove, delete, clean, trim,
  prune, drop, simplify, refactor, tidy, merge, consolidate, rename;
  `ops` / Operations (`--green`): run, rerun, retry, deploy, release,
  ship, install, upgrade, update, restart, start, stop, migrate, sync,
  configure, rotate, renew; `build` / Build (`--accent`): make, add,
  build, create, implement, turn, show, support, let, give, extend,
  wire, teach, automate, allow, expose, hide, convert, generate,
  design, improve, speed, reduce, cache, store, keep, mask, use,
  replace, change, set; `idea` / Idea (`--brand-a`): fallback — over
  the sentence; `>` (`nextRecommendation`) steps through any forward
  `recommendationTrail` entries first, else to the next listed
  (non-`.recommendation-past`) row wrapping around, and `<` steps
  back through `recommendationTrail` (the last 50 shown tasks,
  `RECOMMENDATIONS_TRAIL_MAX`, dropping the oldest beyond 50, not the
  list's order and without wrapping; an unlisted trail task gets a
  temporary `.recommendation-past` row at the list's end, kept during
  stepping until the step after it leaves, whereas a changed reply
  rebuilds the listed rows, dropping any still-unlisted past row at
  once or stripping `.recommendation-past` if listed again, and when
  non-empty and not expanded starts on the first task), each button
  being disabled, which hides it and hands focus to the current row if
  the disabled button had focus, while there is no such task; a manual
  step restarts the timer, a reply whose shown task differs from
  `recommendationTrail[recommendationAt]` truncates the forward trail
  after `recommendationAt` before appending it, and
  `forgetRecommendationTrail` clears the trail on a machine switch or
  an empty task list; expanding `#meta-recommendations`
  (`onRecommendationsExpand`)
  unhides `.meta-section-top` (holding `#meta-recommendations-query` /
  `#meta-recommendations-query-clear` with **Expand Recommendations**
  at the end of the row), lists every stored suggestion whole
  (matching every whitespace-separated word), hides
  `.recommendation-tools` and the step buttons, and pauses rotation
  while expanded)).
  The nine views formerly in the right sidebar
  (**Explorer**, **Source Control**, **Machines**, **Skills**,
  **Extensions**, **Plugins**, **Connectors**, **Schedule**, and
  **Spend**; eight sat in tabbed sections while **Machines** had its
  own standalone section) now live as standalone apps under
  `src/kiss/apps/` (one folder each, listed in `src/kiss/apps/apps.json`,
  injected into `chat.html` via `{{APPS_STYLE_TAGS}}` and
  `{{APPS_SCRIPT_TAGS}}` by `web_server._page_subs` and served by bare
  filename through `helpers.media_dirs`); each app registers with
  `KissApps.define` in `src/kiss/apps/kit/appKit.js` (`kit/appKit.css`),
  which mounts its window hidden (`[hidden]`) inside `#meta-app-host`
  in `#meta-launcher-section` and appends its tile `#<id>-app-btn` to
  the Apps grid (`#meta-launcher`, `.launcher-grid`; since 12-26
  `arrange()` (`compareTiles`) sorts the grid's tiles: the free apps
  (`data-free`: the nine apps, `#terminal-btn` and `#browser-btn`)
  first, then the enterprise tiles, each group ordered by
  `.launcher-tile-name` (falling back to the tile's text) with
  `localeCompare(..., 'en', {sensitivity: 'base'})` (case- and
  accent-insensitive English), putting Browser, Connectors, Explorer,
  Extensions, Machines, Plugins, Schedule, Skills, Source Control,
  Spend and Terminal before the ten enterprise placeholder tiles
  sorted by their label; the Source Control
  change count shows as a badge on its tile, and the **Connectors** app
  header is titled **Connectors (legacy)**).  Since 12-27, clicking one
  of these nine tiles opens the app in `#meta-launcher-section` itself
  instead of in a content tab: `openApp(id)` in `media/main.js` calls
  `showInAppsPanel(id)`, which unhides that app's window,
  `#meta-app-host` and `#meta-app-back` and hides the search box
  (`#meta-launcher-search`), the line under it
  (`#meta-launcher-status`) and the grid (`#meta-launcher`), then
  loads the app's view (`refreshSidebarDataViews`) and moves the focus
  to `#meta-app-back`.  One app is open at a time, every window stays
  mounted in `#meta-app-host` and keeps what it shows while hidden, a
  reloaded page starts on the grid, and clicking `#meta-app-back`
  calls `closeApp()`, which brings the search box and the grid back
  and focuses the closed app's tile.  In a docked panel too narrow
  for the row (`.meta-section-top` wraps, `main.css`) what does not
  fit goes to a further line at the row's end: the back button is
  never narrower than a button (`appKit.css`), `_` stays whole
  inside a panel of `55px` and wider, `56px` under a finger (the
  narrowest widths the Apps-row test loads, as stored widths: it
  drags nothing; a drag can take a panel down to `--sidebar-min-w`,
  a `10px` sliver, which holds no button), and the search box has what
  is left of its line, down to nothing.  The grid that comes back is
  scrolled exactly as it was (`launcherScrollTop`) and the tile takes
  the keyboard where it stands (`focus({preventScroll: true})`); only
  a tile no part of which shows in the grid is scrolled into view.
  The rest of a
  double click that opened an app or brought the grid back is
  swallowed (`onAppsSectionPress`), so it is no press on what landed
  under the pointer.  In a window under `600px` tall, while an app is
  open, `#meta-recommendations` and the boundary over it are hidden
  and `#meta-app-host` takes the panel (`appKit.css`).  Since 12-27
  the section has no expand button (`panelExpand.js` leaves
  `#meta-launcher-section` out), so neither the grid nor an open app
  fills the window.  On the desktop layout `#meta-panel` (or `#meta-apps-btn`
  in `#top-strip` while it is collapsed) stands beside every content
  tab, also while the content pane fills the window, so a file picked
  in Explorer opens beside the app; below
  `900px` the panel is a drawer, which picking a file closes
  (`closeMetaDrawerForContent`), and the app is still the open one
  when the drawer opens again.  `appOnScreen(id)` is true while that
  app's window is not hidden and `metaPanelIsOpen()` holds (the panel
  is not collapsed on the desktop layout; the drawer is open below
  `900px`); `pollScmBadge` asks git for nothing unless the page is
  visible, the daemon connected, the panel on screen
  (`metaPanelIsOpen()`) and either no app open (the grid shows) or
  Source Control the open one: it looks at the open app, not at the
  tile with the badge, which a search of the grid can hide; and
  `workspaceViewShown(pane)` checks
  `appOnScreen(window.KissApps.appOf(pane).id)` so Explorer or Source
  Control views that are not on screen are marked dirty by task news
  and reload when next shown (`refreshSidebarDataViews`; `#app-dock`,
  `dockApp`, the old five-section tab strips, `selectMetaTab`, pinned
  section, and accordion are gone).  At the top of `#meta-launcher-section`, where
  its header was until 12-26, is an Apps search box
  (`#meta-launcher-query` with `#meta-launcher-query-clear`;
  `filterLauncherTiles` / `launcherTileMatches` in `media/main.js`
  matches the trimmed text case-insensitively against each tile's
  `.launcher-tile-name` (or `aria-label` without a leading `"Open "`)
  or its `data-suite` attribute (so searching `"office"` lists every
  tile carrying `data-suite="KISS Office"`),
  shows `"No apps found"` in `#meta-launcher-status` when nothing
  matches, opens the first visible tile on Enter, and clears non-empty
  text on Escape).  Alongside the nine app tiles, `#meta-launcher`
  holds `.launcher-tile` buttons (an icon over its name): `#terminal-btn`
  and `#browser-btn`, moved from `#meta-footer` on 12-15 with the same
  tooltips and click handlers, and ten enterprise
  placeholder tiles (`#documents-btn`, `#presentations-btn`,
  `#spreadsheets-btn`, `#drive-btn`, `#calendar-btn`, `#chat-btn`,
  `#meetings-btn`, `#connect-btn`, `#sdlc-btn` and `#simpleapp-btn`),
  each carrying a `data-enterprise` attribute naming an
  enterprise-only feature (KISS Documents, KISS Presentations, KISS
  Spreadsheets, KISS Drive, KISS Calendar, KISS Chat, KISS Meetings,
  KISS Connect, SDLC, Baby TV; the first seven also carry
  `data-suite="KISS Office"`)
  and at a click showing a sticky
  `info` notice (`id: 'enterprise-feature'`, naming
  `kisssorcar@gmail.com`, via `onEnterpriseTileClick`, without closing
  the drawer or messaging the daemon; `bindButton` binds no other
  handler to a `[data-enterprise]` tile); that strip was gone from 12-15, when
  its last two buttons, `#autocommit-btn` and `#create-pr-btn`,
  became the lines Git commit and Create pull request of the `...`
  menu under the chat box (`#more-menu`, between Attach files and
  iPhone Home Screen), and the sections filled the panel to its
  bottom, until 12-20, when `#meta-footer` came back under the
  sections as the strip of the refresh and appearance buttons
  (above); the Task Info line's Chat id, Task id and Parent task
  rows show since 12-15 the first 8 characters of an id
  (`metaIdText`), a known id being a button whose tooltip names the
  whole id and whose click, Enter or Space inserts the whole id
  into the message box at the caret (`armMetaId`,
  `insertIntoComposer`); since 12-12 the app's sheets and
  dialogs no longer open as windows over the page (the history's
  date picker and the notices in the window's corner still lie over
  it): the Settings sheet (`#settings-panel`, a
  `role="region"` at the top of the chat pane; since 12-15 it is opened,
  and closed by a second click, by `#settings-row`, the last of the
  three rows (`.sidebar-nav-row`: `#new-chat-row`, `#projects-row`,
  `#settings-row`) that begin the CHATS panel, over its search box
  (since 12-27 the panel has no expand button and no row for one;
  in the drawer of a narrow computer window its `#sidebar-close` is
  a right-aligned row of its own over the three, while a phone or
  tablet hides the button and has no such row), `#settings-btn` of the strip under the side panel
  being gone; `#new-chat-row` opens a new chat as `#new-chat-btn`
  does; on a phone or in a narrow window a click on `#new-chat-row`
  or on `#settings-row` first closes the CHATS panel
  (`closeSidebar`), which would cover what the row opens — under
  900px the remote page's four panes are four cards, in the panes'
  order from left to right the chats (`#sidebar`), the chat, the open
  file (a content tab shown in the chat's place) and the side panel
  (`#meta-panel`, which held Task Info until 12-18, above), with a
  fixed bottom screen switcher (`#phone-nav` in `chat.html`, synced by
  `syncPhoneNav` in `media/main.js`) offering four buttons — **Chats**,
  **Agent**, **Content**, and **Apps** — in a `--touch-min` (44 px) bar
  fixed `--nav-bottom` (`max(var(--safe-bottom), var(--phone-keyboard, 0px))`)
  above the bottom edge, while `--phone-nav-h`
  (`calc(var(--touch-min) + var(--nav-bottom))`) reserves the combined
  space on `#app:not(.kiss-expanded)` (hidden on the password view or
  when an expanded chat fills the window; on touch devices under
  `body.remote-mobile`, focusing a writable field sets `phone-editing`
  via `syncPhoneEditing`, hiding `#phone-nav` even with a hardware
  keyboard and moving an open `#sidebar` or `#meta-panel` card's bottom
  to `var(--nav-bottom)`, while only `phone-keyboard` shrinks
  `--phone-nav-h` on `#app:not(.kiss-expanded)` to `var(--nav-bottom)`
  when the software keyboard is up), with a sliding
  highlight pill (`#phone-nav-pill`) whose `--nav-pos` is set directly
  on the pill so WebKit repaints it on every press and drag: tapping a
  button switches cards just as a swipe does (tapping **Content** while
  no content tab is open shows a `'No file is open'` notice instead of
  turning), and under `@media (width < 900px)` in
  `media/remote-codex.css`, both `#sidebar` and `#meta-panel` start at
  `top: var(--top-room)` below `#top-strip` and end at
  `bottom: var(--phone-nav-h)` (or `var(--nav-bottom)` while open under
  `body.remote-mobile.phone-editing`; `#meta-panel` sets
  `--meta-top-gap: 0px` and `--space-4` top padding) (since 12-21 a
  phone or tablet, `body.remote-mobile`, hides `#meta-close` as it
  hides `#sidebar-close`, keeps no room for it in the first section's
  top row (`.meta-section-top` in `remote-codex.css`, which reserves
  `padding-right` only on a narrow computer window), and
  puts the focus on the card itself when the card opens via
  `setMetaDrawerOpen`, while a narrow window on a computer keeps the
  button and focuses it; and on a phone or tablet (`body.remote-mobile`),
  for `#meta-footer` in a non-expanded card under 900 px,
  `#app:not(.kiss-expanded)` resets `--safe-bottom` to
  `0px` because the bottom switcher already reserves the device inset,
  so `#meta-footer` has 12 px bottom padding, or 1.6 px below 400 px
  height, with no extra fifth of `safe-area-inset-bottom`, which
  applies only where `--safe-bottom` is not reset): a sideways
  swipe also turns one card along, the file
  skipped while no content tab is open (`onMobileSwipe`,
  `nextMobileScreen`, `turnCard`), and since 12-17 each card fills the
  screen, the chats and the side panel sliding over the chat as wide
  as the screen is, no longer drawers (the chats 90vw wide, the side
  panel `min(85vw, 360px)`) over a dimming backdrop (`#sidebar-overlay`
  and `#meta-overlay`, both gone), and the card a swipe would turn
  follows the finger, no
  further than the screen is wide: a touch that is a swipe (60 px or
  more sideways, 1.5 times its travel up or down at least, within
  1.5 s: `SWIPE_MIN_PX`, `SWIPE_AXIS_RATIO`, `SWIPE_MAX_MS`) turns it
  however short, and any other turns it when the finger lifts with it
  past the middle of the screen and lets it slide back otherwise
  (`onCardDrag`, `onCardDragEnd`: the `onDrag` and `onDragEnd` of
  `media/mobileSwipe.js`, which reports a drag from the second move
  that has the finger `DRAG_SLOP_PX`, 10 px, sideways of where it went
  down, clearly more sideways than up or down and with nothing under
  it left to scroll that way, as the travel past those 10 px; a drag on a
  page that is zoomed in, or one that began in an open sheet, in the
  sign-in window or on a streamed browser page, moves no card; a
  touch during which a row of tabs scrolled sideways turns none
  either, the boxes that scroll being looked for, since 12-18, from
  the element under the finger (`elementFromPoint`) and not from the
  touch's target, which Chromium makes a control within 10px of the
  finger, and on a phone or tablet (`body.remote-mobile`) the list of
  each row of tabs is `--tab-touch-h`, 44px, tall at least, so that a
  finger finds it: `#tab-list` from the window's top edge down, and
  `#content-tab-list` over the padding of its row; since 12-21
  `mobileSwipe.js` also listens for `touchmove`, `touchend` and
  `touchcancel` on the initial touch target (`onRemovedTarget`, ignored
  when the event already came through `root` and detached by `forget`),
  so a swipe finishes even if a redraw removes the touched element
  mid-gesture; a rendered `.md` or `.html`
  preview, a sandboxed iframe whose touches never reach the page,
  posts its drags as `{kissMobileDrag: dx}` and
  `{kissMobileDragEnd: lifted}` beside its `{kissMobileSwipe}`, which
  count from the iframe on show alone, `onPreviewSwipeMessage`); the
  chat and the file share one place in the page, so for a turn
  between them `#card-cover`, a card that wears the name of the one
  that comes, slides in over the one on view and gives way to it once
  it covers the screen (`coverTurn`, `finishCardTurn`); when a
  scrolled chat pins the current task's prompt at the top
  (`.sticky-task`), desktop shows a `Task` heading over up to 3 lines
  while since 12-21 a phone or tablet (`body.remote-chat.remote-mobile`)
  inlines `Task: ` into 2 lines (1 line when `.sticky-task-brief`) and,
  when clipped and not brief, adds a 36 px chevron toggle
  (`.sticky-task-toggle`) that opens the bubble on the whole text
  (`.sticky-task-open`), whose `.sticky-task-text` scrolls once it is
  taller than half the chat's height (`--sticky-task-cap`; the bubble
  itself is up to 10 px taller), staying pinned
  until its panel reappears or another task's region covers the top
  edge (`setStickyTaskOpen`); a tap on the text scrolls the chat to
  the task's own panel (`onStickyTaskClick`), only the toggle opens
  and folds the bubble (`onStickyTaskToggle`), and a wheel or a
  dragged finger over the bubble scrolls the transcript while it is
  folded and its text while it is open (`onStickyTaskWheel`,
  `onStickyTaskTouch`);
  the composer of a phone (`width < 900px`) in such a window, once
  folded away, leaves nothing along the bottom of the screen above
  `#phone-nav`: no box and no row of buttons, leaving floating over the
  lower right corner of the transcript `#input-drawer-btn` showing a
  chat bubble (`.chat-bubble` when `aria-expanded="false"`, switching
  to a downward `.collapse-chevron` when open) — plus, while the
  current chat's task runs (`body.task-running` when no content tab is
  open), `#drawer-stop-btn` floating beside it to invoke
  `stopShownTask` — with the transcript ending that 36 px button and
  its two gaps further up (`#input-area.drawer-collapsed` in
  `media/remote-codex.css` and `media/main.css`; on a tablet 900px
  wide or more, an automatic fold keeps the docked `#input-footer`
  button bar, whereas a user fold via `#input-drawer-btn` adds
  `.drawer-folded` and hides the bar too).  While a file or other
  content view is shown in the
  chat's place on mobile (`body.remote-mobile.content-tab-open`), the
  entire `#input-area` is hidden (`display: none`) and
  `#content-tab-area` keeps `margin-bottom: env(safe-area-inset-bottom,
  0)` clear of the home indicator, whereas a mouse-only window
  (`body.remote-chat:not(.remote-mobile).content-tab-open`) keeps the
  composer's button row padded above `safe-area-inset-bottom`.  On
  mobile (`isMobileRemote`), `inputDrawerCollapsed` starts `true` (a
  reload restores `bootState.inputDrawerCollapsed` and
  `bootState.inputDrawerUserSet` only when `bootState.drawersVersion >=
  DRAWERS_VERSION` (`3`) and `bootState.inputDrawerUserSet` is truthy,
  and on mobile only when `bootState.inputDrawerCollapsed` is also
  truthy — keeping a tablet's user fold `.drawer-folded` without
  reopening an expanded composer — whereas desktop restores either
  collapsed state under that version gate), and
  `collapseMobileInputDrawer()` folds it whenever a chat tab is
  activated (`restoreTab`), a history task is opened
  (`openHistoryTask`) or a task starts on the active tab (`justStarted
  && evTab.id === activeTabId`), leaving replay and completion alone;
  opening a new chat (`openNewChat` -> `activateFreshChat` +
  `showMobileNewChatComposer`), filling the prompt without submitting
  (a **Recommendations** suggestion), or inserting a **Suggested next**
  task, a transcript ID, or a **Machines** example via its **Use**
  button (`machinesPane.js` `insertPrompt` -> `main.js`
  `insertMachinePrompt`, which restores the chat on stacked layouts and
  clears the draft before calling `insertIntoComposer`) unfolds and
  focuses `#task-input`.  In every layout the composer's box
  stands as far from the sides of its pane as the transcript's column
  does where the pane is 640px wide or more, and `--space-2` from them
  in a narrower one (`--composer-inset`); on desktop its ordinary tool
  icon buttons are 28 px square while Send (`#send-btn`) and Stop
  (`#stop-btn`) are 34 px square, and under a finger
  (`body.remote-mobile`) the row's buttons are 36 px square (the model
  picker `#model-btn` is 28 px tall on desktop and 36 px tall on
  mobile, and the handle that folds an open composer is 44 by 20 px),
  and a Send that cannot be pressed is its icon alone at 0.35 opacity — and
  closing the sheet hands focus back when it would otherwise be
  stranded inside the sheet or on `<body>` (leaving focus already
  elsewhere alone) to `#settings-row` while `#sidebar` stays open
  (docked desktop and tablets), or via `drawerStandIn(menuBtn)` when
  `#sidebar` closed (`#sidebar:not(.open)`): to `#menu-btn` on
  desktop, and on a mobile remote (`isMobileRemote`) to the active
  tab (`#tab-list .chat-tab.active`) while `content-tab-open` is
  set, else to `#input-drawer-btn` (`focusSheetOpener`,
  `drawerStandIn`, which also uses `drawerStandIn(metaDrawerBtn)` for
  a sheet or folder dialog whose opener lies in
  `#meta-panel[inert]`); turning to the rest of the
  page saves what was edited there, as closing it does, but for the
  boxes of a custom-model edit that is open, which wait until that
  edit ends, `onSettingsLeft`, and closing the sheet over such an
  edit with changes first asks in a notice whether to discard them,
  `closeSettingsPanel`), the
  promptlets (`#tricks-panel`, in `#composer-panels` right above the
  composer), the sign-in panel, the tips (`media/tips.js`, a
  `kiss-tips-panel` under the Tips button's row in Settings, or a row
  of `#chat-panels` for the tips the daemon shows at load; on
  `beforeunload` or `pagehide`, either `assetLoadGuard.js` counter in
  `sessionStorage` (`sorcar-asset-reloads` or `sorcar-asset-stalls`)
  makes `giveVersionBack` set `givenUp`, and it clears
  `SEEN_VERSION_KEY` (`kissTipsSeenVersion`) only when `shownVersion`
  is non-null and matches the stored value, allowing the replacement
  document to auto-open those tips if otherwise eligible) and the
  folder dialog (`placeFolderPicker`: above the composer for Save
  Prompt, at the top of the chat pane in `#chat-panels` for a working
  directory, at the top of the Explorer for a folder added there,
  under its row for a Settings default) are panels in the flow of the
  page that cover nothing, Escape closing the sheet it is pressed in,
  else the one opened last (`onSheetEscape`; not while an input
  method takes the key or one of these is open, whichever opened
  first, `sheetHasInnerPopup`: a popover, the date picker, the model
  drop-down, the list of a drop-down of the top strip (`#top-strip`),
  the composer's autocomplete, a promptlet's editor, a
  question or the folder dialog unfolded in the sheet, or the folder
  dialog or the sign-in panel beside it with the keyboard in it; and
  while a panel fills
  the window, the sheet itself or one the sheet is not in, the key
  gives the window back first), the view that asks for
  the remote password (`#auth-modal`, `transport.js`) is the page
  while it is open, `<body>` wearing `auth-view-open` so that nothing
  else of `#app` is laid out, and an inline Delete / Cancel and the
  questions of a row of the Machines app are
  asked where they were raised; UI transitions use
  `window.KissPresence` for smooth show/hide fades without delaying DOM
  state (honoring `prefers-reduced-motion`), while a task runs on the
  visible chat `main.js` toggles `body.task-running` with the Stop
  button so the phone screen switcher shows a running dot on **Agent**
  and `#composer-comet` sweeps a revolving light around the composer
  ring once every 2.4 s (hidden under `prefers-reduced-motion` and
  `high-contrast`), the empty welcome view greets with "What would you
  like to accomplish?" (lede "From complex objectives to completed
  outcomes.", no tagline) and six starter prompt cards
  (`#welcome-chips`, `.welcome-chip` with `data-prompt`, filled into
  the composer without sending by `onWelcomeChipClick` so the user can
  edit before submitting; during welcome-page height transitions
  `welcomeRows` bumps positive plain-decimal computed
  `gridTemplateRows` pixel heights strictly below 10,000 px up by one
  unit in their sixth significant digit so Chromium's six-digit
  serialization and 1/64 px layout
  truncation do not shrink held rows by a step, and `restScrollHeight` temporarily
  detaches active `rowGlides` animations while reading `scrollHeight`
  in `scrollPanelToEnd` and `distanceFromBottom` so gliding rows do
  not skew auto-scroll or bottom-distance checks), assistant text
  renders streamed markdown
  incrementally as tokens arrive, and `appStart.html`, `appWindow.html`
  and `viz_trajectory`'s `/media/theme.js` share `media/theme.js`,
  which reads `theme` and `contrast` from the URL fragment or query
  first on first paint (`auto` is dark from 19:00 to 07:00 local time,
  and an unset or unrecognized theme follows `prefers-color-scheme`):
  only top-level windows fall back to `localStorage`
  (`kissRemoteTheme` and `kissRemoteContrast`) and listen for `storage`
  events, whereas framed windows take first paint from their URL
  parameters and later updates via accepted `postMessage` messages from
  `window.parent` (`appWindow.html` also applies `kissRemoteFontSize`); the Recommendations
  section of the sidebar, the chat
  view, the content pane, and those in-flow panels carry a button that
  makes the panel fill the window (`media/panelExpand.js`,
  `window.PanelExpand`, the app's panels listed in its `watch` call;
  since 12-27 the CHATS panel and the Apps section have none (`watch`
  gives neither a button, so neither fills the window: `expand` of an
  element with no button of its own goes to the nearest panel that
  holds it), and the button is as large while it closes its panel
  (`aria-expanded="true"`, its two arrows pointing inwards) as before
  the press: `--expand-btn-size`, with a 14 px drawing;
  since 12-20 a phone or tablet in a window under 900px,
  `body.remote-mobile`, whose cards fill the screen already, shows
  none on the chat view and the content pane:
  `media/remote-codex.css` hides the `.kiss-expand-btn` of
  `#app` and `#content-tab-bar` while its
  `aria-expanded` is `false`, so a panel that fills the window keeps
  the button that closes it, and the transcript keeps no room for a
  button over its corner, `--corner-room: 0px` in `media/main.css`,
  and `#app > .kiss-expand-btn` sits at `z-index: var(--z-float-top)`
  so floating transcript controls at `--z-float` cannot cover it):
  the panel is not moved in the document but wears `kiss-expanded`
  (`<body>` wears `kiss-panel-expanded`) and hears a bubbling
  `kiss-panel-expand` event with `detail.expanded`; one panel fills
  the window at a time, the chat view under the strip of its sub-agents'
  tabs (`#tab-bar`), and the content pane (`#content-pane`, which
  holds `#content-tab-bar` and `#content-tab-area` and, among the
  other panes, has no box of its own: `display: contents`; since
  2026-12-19 `#content-tab-bar` also holds `button.content-pane-close`,
  an "×" with tooltip and `aria-label` "Close contents", directly left
  of Expand contents and clear of every other button, sized via
  `--expand-btn-size` (24 px on desktop and 28 px as the general
  `body.remote-mobile` touch default, but overridden to `--touch-min`,
  44 px, on `.content-pane-close` below 900 px when
  `body.content-tab-open` is active; the expand button of a panel
  that fills the window keeps `--expand-btn-size`), with `#tab-bar`
  padded to clear both where a content tab is shown in the chat's place
  (`body.content-tab-open`), and padded for that 44 px "×" alone on a
  narrow touch device (`body.remote-mobile` below 900 px) since 12-20; a click calls `onContentPaneClose()` ->
  `closeContentTabsActiveLast()`, the same code as `Close All` of a
  content tab's menu, which takes the tabs of the pane in turn, the
  tab on screen last, and the pane closes when its last tab closes;
  a tab with unsaved changes asks first (`askToSaveBeforeClose`):
  `Don't save` closes it at once and `Save and close` when its save
  has succeeded, and either goes on with the next tab right away,
  while `Keep editing` or Escape stops there and leaves that tab, the
  tabs after it and the pane open) as its row
  of tabs, which lists every content tab on every layout meanwhile,
  over the view on show, until its last tab closes or a swipe turns
  the phone's screen (`turnCard`); since 12-27, on the desktop layout
  (`>= 900px`), `#content-pane.kiss-expanded` is an item of `#app`'s
  grid and not a box fixed over the window (`media/remote-codex.css`:
  every row under `#top-strip`, every column but the side panel's and
  its handle's), so it lies over the CHATS panel and the chat while
  `#meta-panel` stays beside it: `shownPanes()` puts `'meta'` at the
  window's end on its side of the content pane meanwhile (last, or
  first when `paneOrder` has it before `'content'`) and back at its
  place afterwards, `#meta-resizer` sizes the panel against the pane
  (`paneAcrossHandle('meta')` is `'content'`), every grip and every
  handle but `#meta-resizer` is hidden (the pane covers them, and
  the keyboard would still move or size a pane unseen), the pane
  keeps no `--safe-bottom` border (`#app` pads by it already),
  `#meta-collapse-btn` gives the pane the whole width,
  `#meta-apps-btn` brings the panel back while the pane keeps the
  window, `onPanelExpandChange` (the pane layout's listener for
  `kiss-panel-expand`) ends a handle or grip drag that is held and
  writes the grid again, and `inReach` counts the panel in reach, so
  what it asks is asked there; the same button,
  Escape or `PanelExpand.close()` gives the window back);
  the Skills, Extensions, and Plugins apps share eight commands; the
  four of the Skills app are `getSkills` (optional
  `workDir`, else the daemon's work dir), answered with `skills` (rows
  of `name`, `description`, `source`, `deletable` and `location`, the
  skill's folder with the home directory written `~`, sorted by name,
  the command's `workDir`, `""` for none, and `error`),
  `searchSkills` (`query`) with `skillSearch` (the `query`, at most 50
  `results`, `skill_registry.SEARCH_LIMIT`, the most installed first,
  each `id`, `name`, `source`, `installs`, `url` and `installed`, and
  `error`), `installSkill` (`id`, an `owner/repo/skill`; `review`,
  the `review` of the `skillInstall` that "Add anyway" answers, which
  adds the files that reply was about and checks any others first;
  the `force: true` the page sends beside it is what a daemon from
  before `review` reads) with `skillInstall` (`id`, a `status` of
  `installed`, `review`, `blocked` or `error`, `name`, `message`,
  `findings`, each `severity`, `rule`, `message`, `file` and `line`,
  and with the status `review` a `review` that names the files the
  reply is about and its findings),
  one with the status `installed` being followed by a fresh `skills`,
  and `deleteSkill` (`name`, `source`, optional `workDir`) with
  `skillDelete` (`name`, `source`, `ok`, `message`, and the command's
  `workDir` when it had one): the skill's folder is removed only when
  it sits directly inside one of the skills directories of the
  user or of the project (`skills.skill_dirs`: the sources
  `claude-user`, `agents-user`, `user`, `claude-project`,
  `agents-project` and `project`, the last of which a work dir that
  is the user's home directory does not have; a symbolic link is
  unlinked, never followed), and a skill that comes with Sorcar, an
  extension or a
  plugin is refused, as is a delete while another delete or an
  install is changing the skills
  (`skill_install.skills_reply`, `search_reply`, `install_reply`,
  `delete_reply`); the four of the Extensions and Plugins apps each
  name a `kind`, `extension` or `plugin` (`packages.KINDS`):
  `getPackages` is answered with `packages` (`kind`, rows of `name`,
  `description`, `version`, `source`, `url`, `summary` and `notes`,
  and `error`), `searchPackages` (optional `query`) with
  `packageSearch` (`kind`, `query`, at most 50 `results`,
  `package_registry.SEARCH_LIMIT`, each `id`, `name`, `description`,
  `source`, `url`, `stars`, `repo`, `ref`, `path` and `installed`, and
  an `error` that may come with rows when they are not all there may
  be), `installPackage` (the found row's `id`, `repo`, `ref`, `path`
  and `name`; `review` and `force` as for a skill) with
  `packageInstall` (`kind`, `id`, `status`, `name`, `message`, the
  `findings`, the 200 most severe, `_MAX_FINDINGS`, with a
  `more-findings` note when others follow, and `review` as for a
  skill) and `deletePackage` (`name`) with `packageDelete` (`kind`,
  `name`, `ok`, `message`; the package is first moved whole into a
  hidden `.deleting-*` folder made beside it, in the folder of its
  kind, and removed from there, and a delete that
  finds the lock of the kind's folder held, by another delete, by an
  install putting its package in place or by a task reading a
  plugin's servers, is refused, its `message`
  `The <kind> <name> could not be deleted (the <kind>s are being changed; try again).`,
  instead of waiting and taking a package installed under the name
  since, `package_install._take_out`)
  (`package_install.packages_reply`, `search_reply`, `install_reply`,
  `delete_reply`); no list follows a delete or the install of a
  package: the page asks for it; a
  search, an install and a delete are answered from background tasks, and
  forwarded they are the user's own action and never dropped, while
  the `getSkills` lists (here and forwarded) and the forwarded
  `getPackages` lists queue per
  `workDir` or `kind` (`ServerApi._spawn_after` on `_pending_reads`
  with `newest_only`: the list asked after an install or a delete is
  answered after the one on its way, with what the machine has by
  then, and of the lists waiting together only the last is asked); a
  forwarded reply names what `sidebar_panels._SKILL_PANEL_ECHOES`
  lists for its command (an install the `id`, a `packages` the
  `kind`), an install or a delete that failed
  on this daemon has the status `error` (`ok` false) and repeats the
  error as its
  `message`, and after a forwarded skill install (`status`
  `installed`) the
  daemon asks the machine's `getSkills` and sends the new `skills`
  list (`ServerApi._forwarded_reply`), as after an install here, in
  the folder's queue of lists (`ServerApi._skills_queue`), so a list
  asked while the install ran never lands after it;
  the Git commit line of the `...` menu under the chat box (until
  12-15 a button of the strip under the side panel;
  `autocommitAction` stamped `machine`,
  `sidebar_panels.machine_autocommit`) commits the machine's folder:
  its daemon stages, writes the message and commits there and sends the
  link its own copy of the tab's `autocommit_done` (`replyTo`), which
  this daemon re-broadcasts to its clients as the toast and the event
  that re-arms the line (the page disables it and names it for what
  runs, `paintStripRequest`, until that event or, failing it, for
  120 s; 300 s for a pull request), on a `commit` lane
  with a 900 s wait
  (`MACHINE_COMMIT_TIMEOUT`); the Create pull request line under it
  (`createPrAction` stamped `machine`,
  `sidebar_panels.machine_create_pr`) pushes the branch of the
  machine's folder and opens its pull request there (the commits its
  remote's default branch lacks, as the press read them: nothing is
  pushed from a checkout that moved since, or to a destination that
  did, the remote, where it points, or its default branch or that
  branch's tip as the checkout knows them, no fetch being made,
  `pr_flow`): its daemon answers
  the link with its own copy of the tab's `pr_done` (`success`,
  `created`, `url`, `message`, `tabId`, `workDir`), which this daemon
  re-broadcasts as the toast (one `notification` id per press,
  `create-pr:<tabId>`, as `manual-commit:<tabId>` for a commit) and the
  event that re-arms the line, on the same `commit` lane and 900 s
  wait, so a pull request asked while the machine still commits for
  this daemon waits for that commit; one press of a kind runs per tab,
  and a second one is answered on its own connection alone with a
  failed `autocommit_done` or `pr_done` (`A Git Commit of this tab is
  already running.`, `A pull request of this tab is already being
  created.`); a daemon's
  link is never a local client of the machine, whatever token it
  presents, so the machine answers these as it would a browser), the
  centered top strip's (`#top-strip`: `#top-strip-icon`,
  `#chat-machine`, `#chat-workdir`, `#chat-project`, plus
  `#meta-apps-btn` at the right end on the desktop layout while the
  side panel is collapsed (`meta-collapsed` on `<body>`), pinned along the
  top edge, staying visible while a panel fills the window — expanded
  panels start below it at `var(--top-room)` and an expanded chat
  retains its own strip — and hidden on the auth view) machine drop-down
  offers it (the drop-down lists every registered machine in the
  registry's order, one whose last ping failed marked `(not
  reachable)` and a tab's machine that is no longer registered
  `(removed)`, with the reason in the tooltip (`machineOptionLabel`,
  `chatMachineTooltip`); a machine registered by its address is shown
  by the host
  name its daemon reports with every ping; the drop-down, like the
  strip's other two, is a `.strip-select-btn` button that opens a
  searchable fixed list downward beneath it (`media/searchSelect.js`,
  keeping `data-action` entries such as `"Choose ..."` visible
  regardless of typed text), and the list asks the daemon for a fresh
  `machines` list as it opens (`onMachineListOpen`); `renderChatMachine`
  rebuilds its `<option>`s only when their values or labels differ
  from what is shown and sets its value only when it differs from the
  chosen machine, since an open list is painted again whenever its
  options change, so a reply that changes nothing must not touch them; a
  pick in it is one global setting, `setMachine`: persisted as
  `config.json` `last_machine`, which `configData` carries in its
  `config`, and broadcast as `machineChanged` to every client, a pick
  `config.json` could not record being answered to the sender alone
  with an `error` and a `machineChanged` naming the machine still in
  force; the page opens a new chat when the pick differs from the
  machine of the chat on screen),
  and `run_agent(machine=...)`
  can run a sub-task on it; URL enrolment always requires the remote
  daemon's password even on loopback, while SSH inbox enrolment
  (`user@host[:port]`) needs no remote password), `/memory_consolidate` (`seas/memory_consolidate/`, a
  `WorkerSea` with `tool_profile: "none"` locked, a $10 budget and a
  3,600 s timeout, whose only tools are `finish` and
  `consolidate_memory`, which takes no argument and reads its options
  from the user's own words of the task text (`seas/memory_jobs.py`,
  shared with `/memory_quiz`; `own_words` leaves out the run context
  of a scheduled run, which quotes the previous report), so neither
  the model nor an earlier report can make it write: it takes the
  near-duplicate families of every memory, connected groups of pages
  at cosine 0.9 or more from `kiss.core.memoryfield.consolidate.families`,
  that fit in one page together (`FIT_BYTES`, 8,192 less 700 bytes),
  hold no page a merge wrote, no generated knowledge page (`writer:
  knowledge`, `is_generated`) and none that is not UTF-8, hold no two
  pages of an undone merge and
  are not recorded as left alone with the same text, and examines up
  to 10 (`--limit N`), the most similar first, with up to four model
  calls each (`examine` stops at the first check that fails), every
  one a prompt of its own charged to the task as a side call: the
  task's model writes the replacing page or answers
  `SEPARATE`, then the judge, `--judge <model>` or else
  `other_family_model` or else the task's model, writes up to 5
  questions per page (20 in all) from the originals without seeing the
  merged page, says for each whether the merged page gives the
  answer, and last reads the originals beside the merged page and
  lists every fact it no longer finds (the questions only sample the
  facts); a family passes only when the merged page fits in a page,
  every verdict is `SUPPORTED` and that list is empty; without `--apply` in the task text the
  run is a dry run that reports each family with its proposed page and
  writes nothing; with it, `consolidate.commit` copies the members into
  `<memory>/.archive/<time>-<page>/` with a `merge.json` record, writes
  the merged page under the newest member's name with `writer:
  consolidation` and deletes the other members, each through
  `MemoryDir.write` / `MemoryDir.delete` with `expected=` the text the
  job read, so a page another task changed meanwhile is neither
  overwritten nor deleted (the delete itself moves the member into
  `removed/` of that archive folder, `moved_to=`, and those receipts
  are what a restore takes for the pages this merge deleted, so a
  Stop between a delete and its record loses none and a member
  another task deleted is not brought back), and a family left as it
  is for a lasting
  reason (separate records, too large, a verdict `DIFFERENT` or `ABSENT`, a fact found missing) goes to
  `.archive/left-alone.json` until one of its pages changes (a reply
  that could not be used is no such reason: that family is examined
  again by another run); `--list`
  prints the recorded merges, `--restore <merge>` writes the archived
  pages back with a fresh `updated` time, with or without `--apply`
  (the replaced page only while the merged page is still what the
  merge wrote, by the SHA-256 in `merge.json`; one deleted since the
  merge stays deleted; after a merge or restore, `settle` and
  `restore_merge` call `index.try_sync(...)` to attempt an immediate
  update of the affected rows between full directory passes, logging
  failures and leaving them for a later pass), and `--memory <name>` narrows the run to one
  memory, a `--restore` included: a merge of another memory is
  refused; one run at a time holds
  `<memory root>.consolidate.lock`, and no model call starts once 10%
  or less of the task's budget is left), `/memory_quiz`
  (`seas/memory_quiz/`, the same kind of `WorkerSea`, settings and
  option handling, with `quiz_memory` as its tool: it questions your
  own top-level tasks of the last 2 days (`--days N`) that ran on this
  machine with no SEA and no cron job and succeeded with a result of
  at least 2,000 characters (`persistence.reported_user_tasks`), skips
  those its log holds in full (`quizzed_tasks`: every line of a task
  says how many lines its run wrote for it, `of`, and a task with
  fewer, its run killed inside them, is asked again) and takes at
  most 20 (`--limit N`), or the
  one task `--task <id prefix>` names; for each the task's model writes
  up to 5 questions about durable knowledge in the report, each with
  the report sentence that states the answer (`grounded` drops a
  question whose sentence the report does not hold, `confirmed` one
  the judge finds `NOT_STATED` in the report; a question left without
  a verdict leaves the whole task for another run),
  memory is
  searched with `MemoryTools.search` over the memories a new task in
  that work dir gets, and the judge reads the first 5 results: a hit
  when they give the answer, a retrieval gap when the pages the task
  or its sub-tasks wrote (`persistence.task_tree_ids`) or the next 10
  results give it, a construction gap when nothing does; a task that
  is done is appended to `<memory root>/.quiz/log.jsonl`, one line per
  question with its outcome or a single `no questions` line for a
  report with nothing durable to ask about
  (a task whose questions could not be written or judged is not
  logged and is asked again; one run at a time holds
  `<memory root>.quiz.lock`),
  and nothing else is written unless the task text holds `--write`,
  when the facts of a task's construction gaps go into one new page
  `quiz-<first 12 characters of the task id>` (`writer: quiz`, no
  `verified` time, `review_after` 21 days ahead, each fact with the
  passage of the report it came from), written with `expected=""` so an existing page of
  that name is never overwritten, followed by `index.try_sync([name])`
  for best-effort immediate indexing; a failed attempt leaves the page
  on disk for a later pass), `/merge`
  (resolves git merge conflicts and stages the resolved files; commits
  only when asked), `/recommendations` (a `WorkerSea` whose tools are
  `finish`, `recent_tasks`, `connected_apps`, `recent_messages`,
  `clicked_recommendations`, read-only memory and
  `save_recommendations`: it reads your own top-level tasks
  (`persistence.user_tasks_since`; the last 24 hours and, further back
  within 30 days (`MAX_DAYS`), enough older tasks to review at least 20
  completed ones, 100 tasks at most; cron runs, its own runs and a
  failed or stopped attempt you made again in the same directory are
  dropped), asks the auth-status probe which third-party
  apps you are signed in to, reads the last 3 days of e-mails, chat
  messages and notifications from each signed-in channel that defines a
  read-only `recent_messages` reader (`third_party_agents/recent_messages.py`,
  each signed-in account of a channel, the default one and its named
  ones, as a section of its own, at most 25 messages per section; an
  account whose non-empty list of messages equals that of an earlier
  account of the channel is left out, and past the reader's deadline
  a channel reports the accounts read by then and the one still being
  read as `timed out`; never modifying read state or poller cursors),
  recalls from memory what you did in those apps, and reads the click
  record (`$KISS_HOME/recommendation_feedback.json`: which earlier
  suggestions you opened via `recommendationClicked` or ran without
  clicking, and, for each of the 12 newest lists, how many tasks you
  started while it was on show and which of its suggestions you left
  alone; what stood unopened in two or more lists you worked beside is
  not suggested again while those lists are recorded, unless a newer
  task or message gives it new grounds). The three listings are methods
  of one `Readers` object per run, so every age the model reads (of a
  task, a message, a click, a list) is measured from one instant and
  ages from different listings compare. It picks fifty
  concrete follow-ups, at least three combining the signed-in apps and
  at least five acting on waiting messages when that many exist (or
  fifty starter tasks for a new project when there are neither tasks
  nor messages), ordered by how likely you are to open each while
  keeping about three exploratory picks, and stores them in
  `$KISS_HOME/recommendations.json` (a list that could not be
  published leaves the click record again, `feedback.forget_list`: it
  was never on show). Since 2026-12-19 `add_recommendations(tasks) -> int`
  in `recommendations_sea.py` adds suggestions made between runs under
  `$KISS_HOME/recommendations.lock`, putting non-empty one-line
  sentences first in their given order (leaving out empty entries and
  case- and whitespace-insensitive duplicates within the same call): a
  suggestion the stored list already holds (matching up to case and
  spacing) is not skipped, but leaves its place and moves to the front
  with the new ones in the wording the list already has it in and
  counts as an `added` entry from then on, so the next run keeps it
  and a full list cannot push it off its end in the same call. It
  keeps at most `MAX_RECOMMENDATIONS` = 100 (`2 * RECOMMENDATION_COUNT`),
  keeps the run's `generatedAt` (or dates an undated store now),
  writes atomically (writing nothing only when neither the list nor
  its `added` changes), returns how many of the given suggestions were
  new to the list, and, when it wrote the list, updates the click
  record via
  `feedback.extend_list(tasks, most)` (`feedback.py`), which puts the
  suggestions at the start of the list recorded last (moving any that
  list already holds there too) and keeps `2 * most` rows (200 with
  `MAX_RECOMMENDATIONS` = 100): the list on show and as many rows that
  additions pushed off its end, so a click on a row that just gave way
  sent by a sidebar that has not read the list since is still recorded
  by `record_click` (`sidebar_panels.recommendation_clicked` accepts
  positions up to 100). `recommendations.json` stores the added
  entries under an optional third key `added` (written only when
  non-empty). Both `save_recommendations` (which refuses taken
  sentences as well as prompts over `MAX_SENTENCE_CHARS`, 160, naming
  each so the model never counts characters itself, and since
  2026-12-19 stores its fifty first while keeping `added` ones after
  them, excluding duplicates it also generated, up to 100 in all, while
  still recording only its own fifty in the click record because a
  kept added suggestion is already in the list it joined) and
  `open_recommendations` (used by `sidebar_panels.recommendations_report`
  for the sidebar's Recommendations section and by `/good_morning`;
  both `load_recommendations()` and `open_recommendations()` still
  return `{"generatedAt", "tasks"}`) exclude what you already ran as a
  task (running, completed, failed or stopped), and
  `open_recommendations` deletes such a suggestion from the file under
  `$KISS_HOME/recommendations.lock`, so it stays away when the task is
  deleted later (and `drop_recommendation(task)` deletes a suggestion
  from `recommendations.json` when the sidebar's automatic rotation
  reports it via `recommendationSeen` on the active tick after the one
  that rotated it off-screen — provided that same-machine row is still
  listed and not back on show, whereas a lone remaining card stays and
  manual stepping only resets the timer — keeping its click-history
  entry so the next run sees it was left alone; an added suggestion
  leaves when run, dropped by automatic rotation, or pushed off the end
  by newer ones); `/recommendations now` runs it
  once, and the 6-hourly default cron job keeps the file fresh; both
  default jobs come from `cron_agent.DEFAULT_JOBS`, seeded once per home
  by `seed_default_jobs` at daemon start so your edits and removals
  stand (a job already stored under a default's name, or a former
  name of it, paused or not, is left as it is: the check is made under
  the store lock in the same step as the create, so a job created
  meanwhile is never doubled, and a store that cannot be read seeds
  nothing); before the seeding, `cron_agent.adopt_previous_home_jobs`
  records the daemon's home in `~/.kiss-web-home` and, when that
  marker named a different brand home (a brand install or an
  `rsorcar` deploy moved the daemon between `~/.kiss` and
  `~/.<brand>`), copies every job of the old home's store
  (`load_jobs(home=...)`: the `cron` table of its `history.db` and
  a `cron/jobs.json` it has not imported yet) whose name this store
  lacks, with a clean failure streak, a fresh next run for a
  repeating job and the old deadline for a one-shot; a finished job
  stays finished, and a store that cannot be read or written is left
  alone while the marker still moves on), `/remember` (appends a standing instruction to
  `$KISS_HOME/AGENTS.md`), `/review_paper` (reviews a research paper for
  a venue, scoring seven dimensions from 1 to 10; its checks and rating
  caps are calibrated on the ICLR 2027 reviews of six submissions: the
  review first states the paper in one sentence and checks the causal
  evidence for the central claim, a controlled comparison, an ablation,
  spread, denominators and a human check of automated judgments, and a
  central claim with no controlled comparison, or a headline number
  behind an unvalidated automated judgment, caps Support for the
  claims at 3/10 or below and the venue rating at reject whatever the
  writing; it reads the
  appendix and the artifact, ends the Detailed review with at most five
  numbered questions for the authors, and its `check_review` tool lists
  the causal-evidence words the review uses (`baseline`, `ablation`,
  `seeds`, `spread`, `denominators`, `single run`, ...), `CHECK` rather
  than a failure when it uses none),
  `/review_patent` (reviews a patent
  application draft or a published patent like an examiner: prior-art search, eligibility,
  novelty, obviousness and definiteness claim by claim, scoring seven dimensions and the
  allowance likelihood, with `read_patent`, `check_patent`, `check_patent_claims` and
  `check_patent_review` tools; `check_patent_claims`, since 12-19, runs the claim gates
  of `check_patent` (`write_patent_sea.claim_gates`) on the numbered claims of a PDF,
  which it reads with `pdftotext -bbox-layout`, the left column of a two-column page
  first and never by OCR, or of a Markdown or text file, looking for them after a line
  or heading that reads `Claims`, or after a claiming preamble that ends in a colon,
  such as `What is claimed is:` (`_CLAIMS_START`): the second line of its report,
  `claims extracted: N`, says so when the numbers read are not 1 to N in order, a file
  in which it finds no such line or no numbered claim after it, such as a scan without
  a text layer, gets the one line `no numbered claims found: ...`, and a file it cannot
  read an `error: ...` line, which on a host without Poppler is, since 12-20, the
  `error: pdftotext not found: install poppler (brew install poppler)` that `read_paper`
  and `read_patent` answer there), `/revise_and_review_paper` (writes a paper with
  `/write_paper`, has `/review_paper` review it fresh, and repeats until
  strong accept or no further improvement; task text carries `Writing:`
  and `Review:` instructions; a weakness the allowed
  evidence rules out is stated in the paper as a limitation that
  narrows the claim, a missing control for the central claim cutting
  that claim to what the evidence tests rather than being confessed
  and left standing), `/sh`
  (runs the command with the `bash` tool profile), `/skillopt`
  (optimizes the prompt text of a skill or SEA against an eval set),
  `/sync` (commits the uncommitted changes of the tab's working
  directory on its current branch — `git add -A`, a commit whose
  message names their number and the host — then fetches `origin/main`,
  merges it into that branch and pushes, through its `git_sync` tool
  (`seas/sync/git_sync.py`: commit, fetch, merge, push, with the round
  retried when the remote moves during the push; a tree with unmerged
  paths left from an earlier merge is refused rather than committed,
  and so is a merge that would write over an ignored file of the
  checkout, which `git merge` replaces without a word
  (`Merging <ref> would overwrite <n> ignored file(s) of this checkout: ...`,
  with nothing merged); the commit and the merge each hold the locks
  the other writers of the repository take, a task's merge or an
  auto-commit, `_writing`, while the fetch and the push, which wait
  on the network, hold none; what is pushed is the commit the merge
  left the branch at, `<commit>:refs/heads/<branch>`, not whatever
  `HEAD` is by then, and nothing is merged into a checkout that was
  switched off that branch meanwhile; once the task or the tool call
  is stopped no git command starts and the one running is ended with
  what it started, on POSIX `SIGTERM` first, so that git removes its
  `index.lock` (Windows has no such signal: its Job Object is
  terminated), and `_git` also raises `GitSyncError` on `ValueError`
  such as a NUL byte in an argument);
  a merge that stops on
  conflicts is left in progress for the agent to resolve with the
  `shell+edit` tools and finish with a second `git_sync` call; its
  `prompt()` supplies a default task, so a bare `/sync` runs it, and
  `/sync <remote>/<branch>` merges another remote branch; when machines
  are registered the `prompt()` also lists them and the agent syncs
  each one in turn before this checkout — the repository's URL is the
  one the task names after the ref (`/sync origin/main of <url>`),
  else what its `remote_url` tool returns (the ref's remote URL
  without its credentials) — through `run_agent(agent="sync", machine=<name>,
  task="<ref> of <that URL> this machine only", max_budget="2")`, with
  no `work_dir` option, waiting for each before the next, then calls
  `git_sync` here, then syncs each machine once more in the same way,
  so every checkout ends up with what the others pushed (a machine
  whose second sync pushes commits of its own is noted in the summary,
  since this checkout gets them at the next `/sync`); the sub-task
  runs in the machine's own folder and its `git_sync(repo, ref, url)` syncs
  that folder (committing what is uncommitted there too) when it is a
  clone of the URL, else the clone among the
  directories the machine's daemon has opened (`config.json`'s
  `work_dir` and `recent_work_dirs`), since the checkout lives
  wherever that machine keeps it (forcing this machine's path on it
  used to fail with `Permission denied: '/Users'` on a Linux box);
  the words "this machine only" in a task
  (what the sub-task sent to a machine says, or `/sync this machine
  only` typed by the user) keep that run on its own checkout, so the
  machines registered there are not synced in turn; the budget is
  $2 per sync, one for this checkout and two per machine, since a
  sub-task's spend counts in the caller's),
  `/install` (`seas/install/`, a `WorkerSea` with `tool_profile:
  "none"` locked, `max_budget: 1.0` and a `timeout` of the one-hour
  install limit plus ten minutes, whose one tool
  `install_on_machines(machines="")` reaches every machine registered
  with `/machine add` by ssh concurrently, finds the clone of the
  private repository `https://github.com/ksenxx/kiss.git` in the
  login's home (`~/kiss` first, then any `~/<dir>` holding an
  `install.sh`, then the `kiss` subfolder in each such as `~/work/kiss`,
  matched by `origin` through `git_sync.repo_key`; `FIND_CHECKOUTS`
  runs the search loop under `sh -c` so zsh login shells and homes
  containing only hidden folders do not fail on unmatched globs) and
  runs `./install.sh --non-interactive --dev` there, reporting per machine
  ok or FAILED with the reason (no answer to the checkout search
  within `SEARCH_TIMEOUT_SECONDS`, 60 s; ssh that cannot connect; no
  clone of the repository with an `install.sh` in the home;
  `install.sh` running past `INSTALL_TIMEOUT_SECONDS`, 3600 s, or
  exiting non-zero) and the last 15 non-blank lines of output, uncoloured, the
  rest of any `password:` line redacted; a machine registered by URL
  is reported as skipped; `/install <name>[,<name>]` installs only
  those, and a name `/machine list` does not know fails the call
  before anything is installed; a Stop ends the run then, not once
  every machine is done (the workers are waited for in slices of
  `STOP_POLL_SECONDS`, 0.1 s): the local ssh of each machine is
  killed with its process group and no further one is started, while
  an `install.sh` an ssh had started may go on running on its
  machine (`InstallStopped`); its `system_prompt()` replaces
  `SYSTEM.md` and tells the agent to call the tool once (`machines`
  as the names the message gives, else `""`) and then `finish`, with
  `success=true` only when every machine reports ok, never retrying;
  its `prompt()` appends "Run ./install.sh in the private kiss
  checkout of every registered machine." to every task, so a bare
  `/install` runs on that text alone; it declares no `work_dir`, so
  it runs in the caller's directory),
  `/sync_history_and_memory` (`seas/sync_history_and_memory/`, a
  `WorkerSea` for developer installs only — machines whose `$KISS_HOME`
  holds `.dev-install` from `install.sh --dev`; customer installs skip
  the whole run and registered customer peers are skipped after the
  home probe — that brings the task database under `$KISS_HOME`
  (`history.db` for tasks and deletion records, `events.db` for events,
  plus the archive files `history.old.db` and `events.old.db`, working
  with either the split or single-file layout on either side with
  archived chats counted as present) and `$KISS_HOME/memories` of this
  machine and of
  every machine registered with `/machine add` by ssh (a machine
  registered by URL is reported as skipped) together in one run: a
  thin wrapper around its one deterministic tool
  `sync_history_and_memory(machines="", dry_run=False)`, which its
  `system_prompt()` — a replacement for `SYSTEM.md` — tells the agent
  to call exactly once (`machines` as a comma-separated subset only
  when the message names machines, `dry_run=True` only when it asks
  for a dry run or a preview, never ssh, sqlite3 or rsync itself)
  and then to `finish` with a short HTML summary repeating the tool's
  per-machine report; its `prompt()` appends "Sync the task history
  and the memory of this machine with every registered machine." to
  every task, so a bare `/sync_history_and_memory` runs on that text
  alone; `settings()` sets `tool_profile: "none"` and locks it, so
  the run's only tools are `finish` and the sync tool, and
  `max_budget: 1.0`; it declares no `work_dir` or `timeout`, so as a
  worker it runs in the caller's directory (the tab's for a slash
  command) with the default timeout.  The tool
  (`peer_sync.PeerSync`) reaches every machine at once over one
  multiplexed ssh connection each (`ssh_peer.SshPeer`) in three
  waves — connect, find each peer's KISS home and read its clock and
  memory fingerprints, pull everything from every peer into this
  machine, then push this machine's union to every peer — so one run
  converges every peer that completes all three waves (a peer that
  fails in any wave is left out of the later ones and its report says
  why it was skipped
  or left half-synced), apart from the held-back tasks and kept
  conflicts below; history rows travel through `kiss.scripts.sync_db` as
  a union of task rows by `task_history.id` and event rows by
  `(task_id, seq)`, with the `deleted_tasks` and `deleted_chats`
  records carried over and applied, so a deleted task stays deleted
  everywhere (the delta also says when each task whose events travel
  began, its `event_tasks` table, and events are not added to a row
  that holds another task under the same id, one that began at
  another moment, `sync_db._merge_events`; a row whose events arrive
  is marked `has_events`, the mark its replay is offered by; and
  neither database is created by the sync, `existing_db_uri`, so one
  moved away meanwhile does not come back as an empty file; the
  manifest also carries `totals` (`_copy_totals`) for live copies of
  remote-origin tasks not self-charged by the receiving daemon
  (`_not_self_charged`), deltas carry `task_totals` (`TOTALS_TABLE`,
  reading live before archive), and `_raise_copies` calls
  `carry_over_tables.raise_spend` to raise each matching live copy's
  `tokens`, `cost` and `steps` (the delta's `model_costs` replaces the
  copy's split only when non-empty and the delta is ahead on at least
  one of `tokens`, `cost` and `steps` and behind on none) without
  touching rows that ran on the target or are self-charged
  through `remote_subtasks`, while `remote_subtasks` and
  `remote_charges` themselves do not travel in deltas); memory
  pages by newest `updated` stamp with tombstones for deletions, and
  of a peer's pages only those whose content hash differs from this
  machine's (`memory_delta.differing`) or that another peer of the
  run holds in another version (`memory_delta.contested`: of two
  equal copies the peer's may be the later written, which decides
  against that third version); a symbolic link or a named pipe lying
  where a page belongs is refused, not followed or waited on
  (`merge_memory_pages.read_file`); two differing writes of one page
  whose stamps are
  no further apart than the measured clock spread
  (`merge_memory_pages.compare`, `<= tolerance`) are reported as a
  conflict and kept as they are on each side; a task whose row is in
  the outgoing delta and still running — the later of its newest
  event and its start younger than `RUNNING_WINDOW` (300 s) by its own
  machine's clock, or still carrying the web app's start placeholder
  with that time younger than `ABANDONED_AFTER` (24 h) — is held back
  on the side it runs on and travels once it finishes (events alone
  for a row the peer already has are never held); a machine that
  fails is reported with the reason and not retried, a machine named
  twice in `machines` is synced once, and after a Stop no worker
  that has not started starts anything, its peer reported as
  `stopped` (`PeerSync._guarded`).  A peer's home
  is not assumed to be `~/.kiss`: a stock install keeps its state
  there, a branded one in the directory its brand's `home_dir` names,
  and one machine may run several daemons, so wave one runs one
  remote shell (`peer_sync.home_probe`) that prints the home of the
  daemon the machine was registered with — the directory under the
  peer's `$HOME` whose `sorcar-local.json` endpoint file names the
  port of the machine's registered URL, looked for in this install's
  brand home and the stock `.kiss` (`HOME_CANDIDATES`, in that order)
  first and then in every other `~/.*` — and, when that daemon is not
  running (a stopped daemon removes its endpoint file) or the port is
  unknown, the first candidate holding a `history.db`, else the first
  that exists, else the first; the peer's report says `KISS home
  there: ~/<dir>`, and an answer that is empty, `.`, `..` or holds a
  `/` fails the peer in wave one; the standalone companion scripts
  handle the same split and archive layout: `scripts/sync-task-db.sh`
  normally syncs usable databases with `sync_db.py` deltas (which read
  archived source rows too), taking a whole live-only pair snapshot
  (`history.db` via `VACUUM INTO` plus the tables of `events.db`) as
  one self-contained file only when the local database is missing or a
  push falls back to replacing the remote database, while leaving
  `history.old.db` and `events.old.db` untouched on each machine,
  following a whole-DB download (`PULL_COMPLETE`) or fallback
  whole-DB push (`WHOLE_COPY_SENT`) in the same run with
  `merge_remote_archive` / `merge_local_archive` via `sync_db.py`
  whenever the origin holds `history.old.db`, using the generated
  `omit-live-tasks.py` helper (`$OMIT_LIVE_TASKS`) to remove
  `remote_subtasks` whose parent is held back or descends from a
  held-back task and `remote_charges` whose parent itself is held
  back, and renaming replaced
  live files aside as `*.replaced-<time>` (since 12-26 it treats a
  remote database as `unreadable` — and replaceable by a whole copy —
  only when SQLite raises `sqlite3.DatabaseError` itself, meaning not
  a database or malformed, and treats a `history.db` holding an
  `events` index whose companion `events.db` is missing as `cannot
  read <events.db>` rather than replaceable; a remote database that
  cannot be opened, is locked or sits behind a dangling link ends the
  run with nothing synced and the database left untouched, reporting
  `Could not read the task database on <target> (...)`, and a local
  `history.db` symlink that does not resolve to a regular file also
  aborts with `<path> is a link that leads to no file this machine can
  read. Nothing was synced.`; and when a read-only open or attach
  raises `sqlite3.OperationalError` on a WAL database with neither a
  `-wal` nor a `-journal` file (as on macOS's system `python3`
  SQLite), the script together with `db_fingerprint`, `running_tasks`,
  `legacy_task_db` and `carry_over_tables` retries it beside a
  temporary `?mode=rw` connection that only reads once),
  `kiss.scripts.legacy_task_db` detects or renames a legacy
  single-file `sorcar.db` alongside an integer-id leftover
  `history.db`, `kiss.scripts.db_fingerprint` prints a one-line
  digest across live `history.db` and `events.db`,
  `kiss.scripts.carry_over_tables` lists non-history tables carried
  across wholesale replacements (since 12-26 an old database that
  cannot be looked at or opened raises `cannot read <old>: ...`
  instead of returning nothing to carry over; `carry_over` also runs
  `note_self_charged` and `raise_spend` for matching non-self-charged
  tasks to take the larger value of each of `tokens`, `cost` and
  `steps` (copying the old non-empty `model_costs` only if the old row
  leads in at least one counter and trails in none), restores
  `remote_subtasks` only for whole accounts via
  `note_whole_accounts`, and inserts missing `remote_charges` for
  matching non-self-charged parents while leaving an existing entry
  with the same `parent_task_id` unchanged), `running_tasks` attaches
  `events.db`
  read-only as `evdb` standalone, and `cost_report`,
  `backfill_subtask_costs` and `backfill_task_metadata` open both the
  live pair (`db_files.connect`) and the archive
  (`db_files.archive_db_path`); `cost_report` and
  `backfill_subtask_costs` leave archive-named files beside a history
  that stays one file (`db_files.stays_single_file`) alone,
  `cost_report` drops an archived event whose `(task_id, seq)` the live
  `events.db` also holds, and `backfill_subtask_costs` ends with a line
  naming parents whose sub-tasks lie in the other database, to be
  rerun after the daemon's next archive pass),
  `/kssync` (`seas/kssync/`, a `WorkerSea` that syncs code, shares
  history and memory only between development installs, then reinstalls
  each machine in its existing mode. It starts with the tool
  `reregister.reregister_machines`, which dials every registered
  machine at its registered address (`machine_status`, sixteen at a
  time) and registers again, one after the other and those with an
  ssh login first, each one that does not answer: over its ssh login
  with `add_and_introduce(name, ssh, in_place_of=entry)`, which sends
  no user and writes the registry only once the machine answered at
  the address its daemon named, and only while the registry holds the
  entry and the pin that the add found when it started (the tool
  starts no add for an entry that changed since its dial), so a
  machine whose tunnel is restarting keeps the entry that works again
  and a machine that somebody removed, changed or registers anew
  during the add is left alone, while a
  machine whose entry has no ssh login is reported with the `/machine
  add` command (adding it by its URL takes its remote password) or,
  when another entry that has a key answers at its address, as what
  an older registration of that machine left behind, with `/machine
  remove` (`reregister._without_login`: a machine that was rebuilt
  has a new key, so the registry keeps both entries; a keyless entry
  of an older version is not dialled for this, since its dial enrols
  it at whatever address its daemon names; nothing is removed by the
  tool); the tool returns a count line and, per machine that did not
  answer, its status and an outcome that starts with `REGISTERED
  AGAIN` (naming the other entry of the machine that went with the
  registration, since the registry keeps one entry per key), `ANSWERS
  AGAIN` or `STILL UNREACHABLE` after an add that raised, or `NO
  LONGER REGISTERED AS IT WAS DIALLED` for an entry that went or
  changed by its turn; an add that raised (`MachineError`, or an
  `OSError` of a registry file) says why it stopped and not how it
  left the machine, so `reregister._over_ssh` dials the machine once
  more as the registry holds it and labels the line by that dial, the
  error text following (an `AddedUnreachableError` reads "is added,
  but ... cannot be dialled", a changed ssh host key ends with the
  `ssh-keygen` command); an `OSError` in the first dial is that one
  machine's status too (`reregister._dial`: the dial of a keyless
  entry that an older version wrote enrols it and writes the
  registry, with or without an answer, as every dial of it does);
  after dialling and reregistering, `reregister_machines` calls
  `reregister.mend_peers(answered)`, which asks every answered
  machine for a refreshed `getMachines` listing (`LISTING_SECONDS` =
  60 s, at most `DIALS_AT_ONCE` = 16 at a time), matches machines by
  key fingerprint, and whenever machine A lists machine B as
  `unreachable` while B's listing omits A, offers A's card to B via
  `machineIntroduce`, and once B newly registers A (`reply["added"]`
  non-empty), sends B's card back to A so A redials B immediately
  instead of waiting out its connection-refusal back-off.  Only
  `getMachines` (`_listing`) is sent in the
  owner's name (`user` the owner, `isOwner` true: a machine lists its
  registry to its own owner); both `machineIntroduce` offers in
  `_introduce` name no user, as the daemon's own business accepted only
  over a registered machine's link and never from a browser page (with
  no per-owner refusal or declined-card back-off); each machine A whose
  unreachable entry triggered an offer is queued to be listed once
  more, and
  every remaining unreachable peer at a non-empty address is reported
  (`<A> cannot reach its machine <B> (<address>): <error>`), which
  `/kssync` summarizes under its
  Machines heading alongside any `STILL UNREACHABLE` machines;
  its `system_prompt()` replaces `SYSTEM.md`. The `/sync` step is the
  tool `checkout_sync.CheckoutSync.sync_checkouts(repo, ref, url,
  this_machine_only)`, called with the work dir and the user's message
  (`origin/main` when it is empty; the message applies to `/sync`
  alone). `_sync(machines, task)` starts `/sync <ref> of <url> this
  machine only` on every registered machine with the run's own
  `run_agent(..., machine=<name>, max_budget="2", wait="false")` (each
  call returns once its sub-task has started), waits for the jobs with
  `agent_job(id, "wait")` until `ROUND_TIMEOUT_SECONDS` (an hour) have
  passed and collects each with `agent_job(id, "kill")`, all at once
  (`reinstall.at_once`), in a `finally`: a finished job answers with
  its result, one still running is told to stop (the kill waits half
  a minute for it and answers that it is still running when it has
  not ended), whether the round ends, times out or is stopped. A
  `run_agent` answer that names no job (`agent_dispatch.notice_job_id`)
  is not waited for and is returned as that machine's result without
  affecting the other machines of the round. This
  checkout is synced the same way after the first round
  (`_here`: `_sync([None], ...)`, a local job). From the second round
  on, `git_sync.remote_tips(repo, ref, url)` is read before and after
  the round: `git ls-remote`, in the checkout the sync uses, of the
  two branches a `/sync` of this checkout reads and writes, the one
  that is merged and the one the checkout is on (`git_sync` pushes
  the current branch to the remote branch of the same name). A round
  that moved one of them (a machine whose `/sync` could not run in
  the first round, or that has a new commit, pushed after this
  checkout and the other machines were synced) is followed by this
  checkout and by one more round, until a round moves neither or
  `MAX_ROUNDS` (4) have run, so the checkout a customer's machine is
  sent has what was pushed to those branches; a push to any other
  branch is not looked for. The report gets a `PUSHED` line per extra
  round, naming where the branches are, `LAST_PUSHED` (this checkout
  is synced once more; run `/kssync` again) when the last round moved
  one too, and `UNCHECKED` with git's error, after which nothing is
  synced again, when the remote did not answer or the checkout is on
  no branch. Two machines that push the same
  branch at once are settled by `git_sync`, which merges and pushes
  again (`PUSH_ATTEMPTS`). The URL is the one the message names, else
  `git_sync.remote_url(repo, ref)`; when that fails no `/sync` runs on
  the machines and the reason is reported. This checkout is synced all
  the same (`<ref> this machine only`, or `<ref> of <url> this machine
  only` when the message names a URL), and with `this_machine_only`
  `sync_checkouts` skips loading and probing remote targets and starts
  only the local `/sync`. A customer install usually
  keeps no source code: when the synced repository is the kiss repository
  (`repo_key`), `reinstall.find_install` probes the machines and one
  that is a customer install without a checkout is left out of every
  round and listed under `NOT_SYNCED`. The probe runs on all machines
  at once (`at_once`), and a machine it cannot read (no ssh login, an
  ssh or search error, an unexpected KISS home, or no answer within
  `SEARCH_TIMEOUT_SECONDS`, 60 s) stays in every round, as do
  development installs and customer installs that keep a checkout. The
  tool's result joins its non-empty sections in order: any `remote_url`
  failure notice, round 1 (`ROUND`: each machine's name with its
  indented result), this checkout (`HERE`), round 2 (`ROUND`), what
  an extra round adds (`PUSHED` or `LAST_PUSHED` and this checkout
  again, then the next `ROUND`; or `UNCHECKED`) and `NOT_SYNCED`; a machine whose `/sync` fails, is not started or is
  stopped at the deadline affects only its own entry, and every later
  round runs on the same list regardless of that. The prompt instructs the
  final summary to report, under `/sync`, what each round did on each
  machine and on this checkout plus the left-out customer machines, and
  under `/install` each machine's mode and outcome plus the commit sent
  to each customer machine without source code. When
  `kiss.core.config.dev_install()` is true here, a blocking `run_agent`
  call runs `/sync_history_and_memory` with "every registered
  machine"; the
  history tool checks each peer and skips customer installs. Otherwise
  the prompt gives the skip report instead of asking for the call.
  `tool_call_hook()` enforces the same rule and refuses every other
  sub-task: `/sync` (the tool runs it), remote or parallel ones and
  the development-only standalone `/install`.
  The `/install` step calls `reinstall.reinstall_machines()` instead.
  It searches for the private kiss checkout as `/install` does and
  runs `./install.sh --non-interactive` here and on registered ssh
  machines concurrently, adding `--dev` only for a development install.
  A registered customer install without a checkout has nothing to
  install from and no credentials for the private repository:
  `reinstall._install_payload` runs the synced checkout's own
  `scripts/customer-payload.sh` (`STAGE_PAYLOAD`, which sources
  `scripts/installer-payload.sh` with `PRIVATE_PACKAGE=1` and prints
  the commit it stamped into `_commit.txt`, so the commit being sent
  decides what goes into the payload rather than rules loaded in the
  running daemon before `/sync` pulled) and pipes
  the archive into one ssh session (`install_sea._ssh` with the
  archive as the command's stdin) that runs `INSTALL_PAYLOAD`: it
  takes the update lock, replaces `PAYLOAD_DIR`
  (`"$HOME"/.kiss/kiss_pkg`, where the Linux installer unpacks its
  own) and runs its `install.sh --non-interactive` with
  `KISS_UPDATE_LOCK_HELD=1`, as `scripts/linux-run/header.sh` does,
  so the installer that runs is the one just sent and never what an
  earlier install left there. The lock (`$HOME/.kiss/.update.lock`) is
  taken without waiting (`LOCK_EX | LOCK_NB`): while another install or
  update holds it the session prints `an install or update is running
  on the machine` and exits 1 with nothing unpacked, reported as
  `FAILED: unpack and install exited 1`. `install.sh` receives the
  peer's `KISS_HOME` and an empty `KISS_DEV_INSTALL`, as in the
  checkout case. The report line reads `<name> (<login>): ok (customer)
  in <folder>, sent commit <hash> of <checkout>` (where `<folder>` is
  that `kiss_pkg` folder written with `~` for the home, and `ok`
  is replaced by `FAILED: unpack and install exited <code>` on a
  non-zero ssh exit), followed by the last 15 non-blank lines
  of output; with no kiss clone on this machine it reports `FAILED: a
  customer install keeps no source code, and this machine has no clone
  of <url> to send it.`, a non-zero staging exit reports `FAILED: no
  payload could be made of <checkout>`, and an `OSError` or timeout
  (`STAGE_TIMEOUT_SECONDS`, 600 s, or the install timeout) reports
  `FAILED: <error>`. The installer deletes the payload when
  the app is installed. A development install is never sent one, and
  neither is this machine.
  It checks `dev_install()` here and uses the history sync's `home_probe`
  on each peer to identify that daemon's KISS home and `.dev-install`
  marker. A failure is reported without retrying or stopping the next
  step; a skipped history sync is not a failure. The task names the
  `run_agent` sub-tasks so the same-model fan-out guard lets them run.
  `settings()` locks `tool_profile` to `agents`, adds to
  `OWN_BUDGET_USD` ($1) the budget of every `/sync` the step can start
  (`MAX_BUDGET_USD` for this checkout alone when no machine is
  registered, else for this checkout and every machine once per round
  of `MAX_ROUNDS`) and the history sync's, and allows ten minutes
  plus two checkout searches, `MAX_ROUNDS` rounds with `/sync` here
  after each, the making of a payload (`STAGE_TIMEOUT_SECONDS`), the
  install timeout and the history sync's
  timeout (3,600 s when it sets none)),
  `/task_update` (reports what a running task has done so far; its
  `task_transcript` tool wraps `access.caller_reads` and
  `transcript_page` in `task_digest.where_task_is(task_id)`, so an
  archived chat's task is read in place from `history.old.db` and
  `events.old.db` via `history_archive.archive_view()` without
  restoring it),
  `/timeline` (a `WorkerSea` that draws the sub-agents of a task as an
  SVG Gantt chart and shows it in the result; `/timeline <task id>`
  takes a task id or its first six or more characters
  (`history.find_task`, over `persistence.tasks_matching`).
  `history.read_run` reads every fact of the chart from the history,
  in minutes after the task started: one bar per dispatched sub-agent
  in start order (a child with no `end_ts`, still running or killed,
  ends with the run and is drawn pale); a side-channel child is a task
  update or an `/ask` question and becomes a dashed line, except the
  merge-conflict resolver, whose task text starts with
  `merge_conflict_resolver.CONFLICT_TASK_OPENING` and which gets a bar
  in a role of its own; a `prompt` event with `steer` is a message the
  user sent to the running task, read as its last edit left it
  (`history._inputs`: a `steer_edited` event gives the waiting
  messages it is about their new text and a `steer_settled` event
  ends their wait; either is about a message, `_named`, when its
  `promptIds` list one of the message's ids once for each message
  that waits under that id), while a message whose `prompt` event
  itself, not a later `steer_edited`, reads as an `/ask` question,
  split as the daemon splits it, is the side query it started and no
  input, unless a `steer_settled` event names it (such
  a message waited in the agent's queue: it was typed before the task
  had a row, or edited then to read so); and a wait is a stretch of
  over 10
  minutes (`WAIT_MINUTES`) inside one returned tool call of the task
  during which no sub-agent ran (`_waits`: a `tool_result` closes the
  innermost open call, a stretch inside a wait already found is the
  same wait, and a `bash_job` call is described by the `Bash` call
  that started its job).  An event that holds no time (`_minute`
  returns `None` for it) is left out: such a call is no wait and
  such a message no input.  What each sub-agent was for is the one
  fact the history lacks, so two tools, which `tools()` adds, leave
  it to the model: `timeline_agents(task)` lists how the sub-agents'
  task texts open, every number written as `#` (`history.mask`; the
  letters beside it stay, as they tell `FIX2.md` from `REVIEW2.md`)
  so that sub-agents dispatched from one template list as one line,
  and `draw_timeline(task, roles, svg_file)` takes a JSON object of
  role to openings, gives each sub-agent the role of the longest
  opening its task text starts with, and refuses, writing nothing,
  roles that are malformed, that leave a sub-agent out (it lists
  their openings) or that number more than the 8 colours of
  `chart.PALETTE`.  `chart.render` then writes the SVG, by default
  `reports/timeline-<first 8 characters of the task id>.svg` in the
  caller's work dir (the file is replaced whole, `atomic_write_text`:
  two timelines of one task drawn at once leave one chart, not parts
  of both): over the chart a caption that names the task and
  shows its whole prompt as it is (`Run.prompt`), in as many lines as
  that takes, and a line that says what the rows are; under it
  numbered shaded bands for the waits and numbered
  lines for the user's messages, each label under every earlier one
  that reaches it (`_lanes`), so that no label hides another and no
  line crosses one, one note per number under the legend, and every
  text taken from the history escaped.  The chart cannot measure the
  viewer's font, so `_text`, which writes every `<text>`, binds each
  to the width the layout takes it to have (`textLength` with
  `lengthAdjust="spacingAndGlyphs"`, and `xml:space="preserve"`, by
  which a viewer draws every space the layout counted): `_width` sums
  the advance
  widths of Helvetica for printable ASCII (`_ASCII`, the values of
  Adobe's AFM, which Arial and Liberation Sans match) and states an
  em for a wide character (CJK, most emoji) and for the ellipsis a
  cut text ends with, the width of the space for a no-break space,
  nothing for a nonspacing or enclosing mark or a format character
  (a joiner, a mark of the writing direction)
  and the width of a lowercase letter for any other.  A browser then
  squeezes or stretches a text in another font or of unusual glyphs
  to that width, and stretches one in the named fonts by what they
  kern (about a pixel for a pair such as `AV` or `11`); no text ends
  right of `EDGE`, 4 px inside the SVG, and a viewer that ignores
  `textLength` (librsvg) draws the widths of its own font.  `_fit`
  cuts a note or a legend entry with an ellipsis where
  that width passes its line (about 165 characters of prose), and
  leaves out what does not print (but not a zero-width joiner or
  non-joiner that follows a shown character other than white space)
  and, of the nonspacing or enclosing marks in a row, all after the
  second (`_shown`, `MARKS`): fonts stack them, and
  nothing binds
  the height of a text, whose lines are 14 or 16 px apart for the
  11 px over and 3 px under the baseline that the named fonts take.
  The caption is wrapped instead (`_wrap`), with nothing cut: a line
  of the prompt keeps its indentation and the spaces between its
  words and goes on in the next line from the word that passes
  `WIDTH`, 900 px, a word wider than a line, and the first word of a
  line when its indentation leaves it too little room, from the
  character that does, never inside what is drawn as one unless that
  alone is wider than a line (`_pieces`, `_whole`); only the
  control characters (but the tab, drawn as the spaces up to its tab
  stop) and what XML cannot carry are left out (`_UNDRAWN`), as are
  the spaces a line of the caption ends with, an indentation wider
  than a line and a line that shows nothing, and every mark stays.
  The tool returns the `<img>` tag whose `src` is that path,
  percent-encoded, which the chat page loads through `openFile`, and
  the model puts it first in its result.  Its `system_prompt()`
  returns its own prompt, `prompt()` ends every task with
  `ADD_TO_PROMPT`, and `settings()` adds `{"tool_profile":
  "none", "max_budget": 2.0, "timeout": 600, "locked":
  ["tool_profile"]}` to the worker defaults, so the run is on the
  caller's model with `finish` and the two tools; the chart that
  compact mode's Timeline line shows is drawn with no model,
  `timeline_sea.task_timeline(task_id)` (which loads the task and
  delegates to `timeline_sea.run_timeline(run)`): a role there is how a task
  text opens (`_opening_role`, the first `LISTED_CHARS`, 60,
  characters of the opening, with an ellipsis after them when it is
  longer), and of more openings than the palette
  has colours the ones most sub-agents start with keep a role of
  their own and the rest share `OTHER`, `other`, as does a sub-agent
  with no task text; it returns `""` for a task the history does not
  hold and for one that has started no sub-agent),
  `/vulnaudit` (a read-only audit of the Python sources of the task's
  work directory for candidate security weaknesses,
  `seas/vulnaudit/vulnaudit_sea.py` with `source_tree.py`,
  `scanner.py` and `routing.py`; it is a job run by code:
  `settings()` adds `{"tool_profile": "none", "max_budget": 5.0,
  "timeout": 1800, "locked": ["tool_profile"]}` to the worker
  defaults, `system_prompt()` replaces the prompt with the one step
  of the job, and `tools()` returns the no-argument `audit_repository`
  alone, whatever profile or caller built the list; the run makes one
  model request (`llm_call_hook` notes the requesting task's agent,
  `current_agent()`, and raises `AuditStopped` for every later
  request, so a retry after a refusal or a provider error leaves no
  request), `tool_call_hook` ends the run at its first tool call, with
  the report when the call is `audit_repository` and with
  `NOT_STARTED` otherwise, and `llm_response_hook` ends it the same
  way when the reply calls no tool, so no tool runs on arguments a
  model chose and no text of the repository reaches the driving
  model; the options are words of the task text, read after a
  scheduled run's context block is cut off (`parse_options`):
  `--path <dir>`, `--max-files N`, which only lowers the limit, and
  `--review`, the one option that sends source text to a model and so
  counts only as a word of its own that no negation in its sentence
  or after it on its line takes back (`asks_for_review`);
  `source_tree.py` keeps the reading inside the work directory: the
  path must name a directory inside it with no link among its
  components, everything below is opened through its directory's
  descriptor with `O_NOFOLLOW` (a file also with `O_NONBLOCK`, and
  only a regular `.py` file is read), a platform without these flags
  gets an error instead of a weaker open, below the audited directory
  `SKIPPED_DIRS` (`.git`, `.hg`, `.svn`, `.venv`, `venv`,
  `node_modules`, `__pycache__`, `.tox`, `.mypy_cache`,
  `.pytest_cache`, `.ruff_cache`, `.kiss-worktrees`, `site-packages`)
  are not entered (the directory `--path` names is audited whatever
  its name), and `Limits`
  caps the audit at 2,000 files, 512 KiB a file, 32 MiB in all, 24
  directory levels and 100,000 directory entries; `scanner.py` parses
  each source with `ast.parse`, never importing or running it, and
  reports ten kinds of finding (`KINDS`: `command-injection` CWE-78,
  `code-injection` CWE-94, `sql-injection` CWE-89, `path-traversal`
  CWE-22, `ssrf` CWE-918, `unsafe-deserialization` CWE-502,
  `template-injection` CWE-1336, `tls-verification-disabled` CWE-295,
  `weak-password-hash` CWE-916, `insecure-temp-file` CWE-377), each a
  candidate nobody verified; `render` writes the HTML report, the more
  confident findings first and at most `MAX_REPORTED` (200) of them in
  a table of file and line, kind and CWE, confidence, status, the line
  reported, why, the fix and the review, then what was left out and
  the model calls of the review; with `--review` the first
  `MAX_REVIEWS` (20) findings are each put, with `EXCERPT_LINES` (6)
  lines on each side, to a call without tools that is charged to the
  task (`routing.ask`; `REVIEW_MODELS`: `/orbestrouter`'s
  `REVIEW_MODEL`, then `openrouter/z-ai/glm-5.4` and
  `openrouter/moonshotai/kimi-k3.1-pro`, the next asked only when a
  provider is out of quota or unavailable, while a refusal that
  reaches `ask` ends the review, as does the first finding without a
  verdict; the call is a non-agentic `KISSAgent.run`
  (`routing.call_model`), so a request that the provider refuses on
  content policy is made once more on the refusal fallback model of
  the settings when that model can run (`_run_non_agentic`, see "Error
  handling") and is a refusal for `ask` otherwise),
  and a verdict (`likely`, `unlikely`, `unclear`) is a note that never
  removes a finding or changes its status),
  `/write` (writes prose for a general audience in concise, professional
  American English that reads as human-written; it defines only
  `description()`, a `system_prompt()` that appends its style guide
  and a `settings()` of `{"timeout": 3600.0}`), `/write_paper` (writes
  or revises a research paper; it plans the contribution first, the
  research question, the central claim and the controlled comparison
  that tests it, narrows the claim to what the evidence tests rather
  than confessing an untested one in Limitations (when the sources
  hold no comparison that tests the claim, it tells the user before
  writing and narrows the claim), reruns baselines on the same model,
  budget and hardware for the headline comparison, ablates every
  claimed component, reports runs or seeds with their spread and the
  test used, the full pool and selection rule with denominators, and
  a human-labelled subset with its agreement number behind every
  automated judgment, compares directly to the 3 to 5 closest
  systems, places an overview figure before the component details and
  a results figure in the evaluation, and
  keeps engineering trivia out of the abstract and introduction; its
  `check_paper` tool fails on more than one concession in the
  abstract, on line counts, module counts, prompt word counts, file
  paths, dollar costs, `wall-clock` and `steering messages` in the
  abstract or introduction, and on a hedged, ironic or question heading
  (a `?`, `not`, `what it` or a comma that is no enumeration), and
  lists the concessions in the body for review; its `build_paper`
  tool lets one build at a time write into a document's folder,
  whichever task, process or KISS home asks, under a lock on the
  folder itself (its file `.kiss-build.lock` where folders cannot be
  locked, as on Windows; a folder it cannot open is not built) that
  a second build waits for
  `_BUILD_LOCK_SECONDS`, 600 s, and counts a LaTeX pass that runs
  past `_PASS_SECONDS`, 600 s, or prints more than
  `_PASS_OUTPUT_BYTES`, 16 MiB, as failed), `/write_patent` (writes
  or revises a utility patent
  application as a Markdown draft in the 37 CFR 1.77 layout, with `check_patent`,
  proofreader gates for sections, claims, antecedent basis, figures and prose, and
  `build_patent`, which renders the draft to DOCX, a specification PDF and a drawings
  PDF under the same build lock; since 12-19 the claim gates (`claim_gates`, with the
  definiteness findings of `write_patent/definiteness.py`) fail a claim worded as an
  earlier one (`claims repeating an earlier claim`), hold the antecedent gaps in two
  sections, `antecedent basis problems`, which fails on a term that has no antecedent in
  a dependent claim and that an earlier claim outside the dependency chain introduces
  (`definiteness.introducing_claims`) and when its scan stopped before the last claim
  (its work count past `definiteness.MAX_ANTECEDENT_WORK`, 2,000,000: the characters of
  each claim plus the number of phrases known from its parent and the characters of every
  claim above that parent, once for each parent of a multiple dependent claim; the scan
  and the other claim findings read each parent's chains apart, so a claim below a
  multiple dependent claim lacks a step that only one of its chains recites), and
  `antecedent basis to check`, which lists the others,
  and list `undefined terms in claims`, `claims of another class than their parent` and
  `acts recited in a system claim`; the
  `duplicated sentences` gate leaves the claims out; outside the claims the build keeps
  a paragraph whose every line starts with four spaces or a tab line by line and gives
  it no paragraph number (a `display` block of `blocks`); the PDF sets in math mode the
  Greek letters and mathematical signs of `_TEX_SYMBOLS` and, of the Unicode block
  Superscripts and Subscripts, the sub- and superscripts of ASCII digits, letters and
  signs (`_tex_scripts`), prints a Greek letter drawn like a Latin one, a capital alpha
  or an omicron, as that Latin letter, and leaves `¹`, `²` and `³` to the text font,
  while other sub- and superscripts are left to LaTeX, where one it cannot set, such as
  `ₔ` (U+2094, a schwa, in that block) or `ᵢ` (U+1D62, outside it), fails the run; and
  beside the draft the build leaves the `.tex`
  source of each PDF, no `.aux` or `.log`, and no PDF of a LaTeX run that failed, which
  it reports as `pdf: <path> not written FAIL`), and the plain sub-agent
  (`seas/sorcar/sorcar_sea.py`, a hidden SEA whose settings are
  `{"hidden": True}`, is what `run_agent` runs when its `agent` argument
  is empty or a generic label).  The other modules in that package
  (a SEA folder's files beside its `<name>_sea.py`, such as
  `coding/coding_test_context.py`,
  `git_extract_knowledge/git_knowledge_index.py`,
  `sync/git_sync.py` and `timeline/chart.py`, and the shared
  `agents_md.py`, `memory_jobs.py` and `tier_routing.py`) are helpers, not
  commands: only `<name>/<name>_sea.py` (or compiled `<name>_sea<ext>`,
  `sea_commands.sea_script_in` via `sea_files.installed_sea`) folders
  are registered.  Syntax,
  precedence and the dispatch flow are
  documented in
  [docs/sea-commands.md](https://kisssorcar.github.io/docs/sea-commands.md)
  (source: `website/kisssorcar.github.io/docs/sea-commands.md`).
- A `/xxx text` command has no outer relay run: the tab's run IS the
  SEA run (`seaPath` set to the SEA, `text` as the prompt), with the
  tab's model, budget, chat and settings as the caller's values and
  the SEA's `settings()` on top of them, exactly as for a `run_agent`
  dispatch (see [Precedence](#precedence)).  The SEA is loaded by the
  same `apply_sea` as any `seaPath` run, so a broken
  script fails the run with an `SeaError` before the agent
  starts.
- The machine's owner (`users.py`) is the Google or Okta account
  stored in `$KISS_HOME/relay/credentials.json` (lower-cased; empty
  when signed out); connections authenticated as `local`, `loopback`,
  or `remote` with `remote_password` act as the owner.  Every `remote`
  frame is checked against `remote_password`: changing
  `remote_password` drops every other password session at its next
  frame (the connection that saved the change is served the frames it
  sent with the old password until its first frame with the new one),
  whereas clearing `remote_password` disables all remote access but
  the link of a registered machine, which its key admits.
  Machine-wide state (`config.json`, `history.db`, `events.db`,
  `history.old.db`, `events.old.db`, `machines.json`,
  `tls/`, `relay/`, `cron/`, `MY_MODELS.json`, `SEAS.md`) lives under
  `kiss.core.config.machine_home()` (`$KISS_HOME`).  The API keys of
  a home are sealed
  (`kiss.core.key_store`): the text of `export KEY=value` lines is
  kept in `api_keys.env.kpq`, sealed with ML-KEM-1024 HPKE and
  AES-256-GCM and signed with the machine's ML-DSA-87 key.  They
  are sealed to the machine's key in `$KISS_HOME/keys/`, and
  `$KISS_HOME/api_keys.env` is then a two-line loader with no key in
  it, which has the shell that reads it evaluate what
  `$KISS_HOME/bin/kiss-keys export --sealed` prints (`kiss-keys
  export`, a console script too, prints the whole text).  Lines still
  in `api_keys.env` as plain text (an older release wrote them,
  `./rsorcar` ships them, one may be added by hand) are read as the
  store's last lines and sealed with the rest by the next save, or by
  the next daemon start (`user_config._seal_plain_store`).  A machine
  that cannot seal (a `cryptography` without ML-KEM, machine keys that
  are damaged or open to other accounts) keeps the keys as plain text
  and logs the reason when it tries, at daemon start and at each save
  (`key_store.SealError`).  An `api_keys.env` that is a link to a
  file kept elsewhere keeps them as plain text too: the sealing at
  daemon start passes such a store by without a log line
  (`key_store.seal_plain`), and a save logs the reason and writes the
  plain file, for its owner only to read.  Behind a link to the
  `api_keys.env` of another home that has sealed its store, the keys
  are read from that home's store and a save seals them there; the
  daemon start leaves that store to its home.  A sealed store that
  does not open on this machine is never overwritten: the save fails
  instead.  A read takes the store's files as one moment had them:
  it looks at them again after reading and reads again any that
  changed meanwhile, and a store that `_LOOKS`, 100, looks in a row
  found changed is given up with the error
  `The key store keeps changing` instead of being read on for as long
  as that lasts.
  A machine made from a copy of another machine's disk comes up with
  that machine's keys, and the machines linked with it know a machine
  by its key: the two are one machine to all of them (registering
  one takes the other out of the list), and a copy that is given
  keys by hand later is still dialled with the copied key and
  reported as `the daemon that answered is not the machine that was
  registered`.  Since 12-15 a `./rsorcar` deploy without `--customer`
  looks for this before it syncs anything (its step 1d,
  `src/kiss/scripts/machine_key_twin.py user@host`, run on the
  deploying machine with the standard library alone): `keys.host`
  in a KISS home names the host its keys belong to (the script reads
  the remote's, like the remote's key, in the `.kiss` folder
  directly under the remote login's home directory), and the
  script looks for the remote's key on a host of another name, the
  domain aside: the deploying machine, and the machines registered
  there with that key, of which one that has an ssh login other
  than the remote's is asked over ssh for its host name and the key
  it holds now, and one that does not answer counts as a holder on
  a host nobody knows.  It exits 0 when the keys are the remote's
  own as far as it can tell (the remote has no keys yet; its
  `keys.host` names no host and nobody else was found with its key;
  or its `keys.host` names the remote itself, whoever else holds
  the key: a holder whose host name is known is then the copy, and
  a line says so of the first), 4 when `keys.host` names another
  host and that host holds the keys (the remote is the copy, and
  the deploy renews its keys), 3 when the user has to say (the
  remote names no host and another holder was found: one of the two
  is a copy, which the line qualifies for a holder whose host name
  is not known, since the two may then be one host or the holder
  may have other keys by now; or the remote names another host that
  was not found with the keys: a copy of that host's disk, or that
  host under a new name) and 1 when it could not compare (the
  remote does not answer or does not say which host it is, or the
  deploying machine's registry cannot be read: a warning, and the
  deploy goes on).  On 3 the deploy stops with nothing synced,
  until it is run with `SORCAR_RENEW_KEYS=1` (new keys for the
  remote) or `SORCAR_RENEW_KEYS=0` (it keeps the ones it has); with
  either value the look is skipped, and a value other than those
  two and the empty one is refused.
  The renewal runs on the remote once its environment is built
  (`python -m kiss.scripts.renew_machine_keys [--running]
  [renew|keep]`), and only with the daemon stopped: new keys are
  staged in `$KISS_HOME/keys.renewed`, the home's sealed API keys
  are signed and sealed again with them (`key_store.renew`, which
  returns why a store that the old keys did not sign or open was
  left as it is), `keys` is renamed to `keys.replaced-<UTC time>`,
  `keys.renewed` becomes `keys`, and `keys.host` is written with the
  host's short name.  The script writes that file as well when no
  renewal is due and nothing says the keys are another host's: the
  home names this host or none, has no keys yet, or the deploy was
  told `keep`.  Told neither `renew` nor `keep` (as when the look
  could not compare), it leaves a home that has keys, names another
  host and has no renewal to finish as it is, with a warning.  A
  renewal that was cut short once the new keys were staged and
  before they took their place has left `keys.renewed`, and the
  next run of the script with the daemon stopped finishes it,
  whatever it is told; one cut short after that has the new keys in
  place and no `keys.host` (the file is removed between the two
  renames), which the next run of the script writes unless it is
  told `renew`: it then makes new keys once more before it writes
  the file, and puts both off while `kiss-web` is running; a
  renewal that fails ends the deploy as failed, with `kiss-web`
  started on the keys the host is left with; and while `kiss-web`
  is left running (a deploy that puts off the restart for running
  tasks, or whose stop did not stop it) nothing is renewed, and
  where a renewal is due a warning says to deploy again, the same
  way, when it can be restarted.  The report of a renewal gives the
  fingerprint of the new keys, that of the keys the host had and
  the folder they are kept in (or says that it had none), and what
  was not carried over, and says that a machine which has the host
  registered no longer reaches it until `/kssync` there registers
  it again (where its entry has an ssh login; `/machine add` and
  `/machine remove` otherwise).
  Since 12-27 `./rsorcar --customer user@host` installs this checkout
  on the host as on a customer's machine on a separate path that skips
  the developer-only steps.  One ssh command first refuses a host with
  a developer's install (`$HOME/.kiss/.dev-install`): `<host> has a
  developer's install, which --customer does not replace ('./rsorcar
  <host>' updates it).` (a developer's install made from the public
  repository before that mark existed is not recognised and is
  replaced).  The same command also refuses a host without that mark
  whose installed app (`$HOME/.kiss/kiss`) holds the private package
  together with SEAs that are Python scripts
  (`src/kiss/agents/seas/__init__.py`), as a developer's install from
  before the mark has them; a customer's install has its SEAs compiled,
  so a customer's install that an earlier `./rsorcar --customer` or
  `/kssync` made with the private package is not refused, and the deploy
  updates it.  The deploy then checks disk room for
  `SORCAR_DISK_HEADROOM_GB` alone (whole number of GiB, 3 by default;
  `SORCAR_SKIP_DISK_CHECK=1` skips the check), builds the Linux
  installer from the working tree with
  `scripts/build-linux-run.sh --enterprise` (`--enterprise` sets
  `PRIVATE_PACKAGE=1` for `scripts/installer-payload.sh` so the
  installer carries the private package of a checkout that has one,
  which no download carries and which brings the enterprise apps and
  the sign-in with Google or Okta; without `--enterprise` the script
  builds the public installer with no private package regardless of
  `PRIVATE_PACKAGE` in the environment, and an installer built with
  `--enterprise` must never be published),
  pipes it into one ssh session that runs it from the host's home
  directory with `--non-interactive` out of a temporary directory it
  removes afterwards, and reads the host's `$HOME/.kiss/remote-url.json`:
  a `tunnel` URL is checked from the deploying machine (up to 30
  tries, 2 s apart; a warning if none answers 200) and the deploy tries
  to open it locally unless `SORCAR_NO_BROWSER=1` (`open` on macOS or
  `xdg-open` when available on Linux); with a `loopback` URL only, the
  deploy prints `ssh -N -L <local port>:127.0.0.1:<remote port>
  <host>`, taking the first port from the remote's port up to 65535
  that nothing on 127.0.0.1 listens on (or `PORT` when none is free);
  with neither it fails.  Every ssh call in this mode passes `-a` so
  no agent is forwarded; no checkout, git identity, ssh key, API key,
  task history, memory, notes or GitHub credentials reach the host, no
  machine keys are looked for or renewed, and of the `SORCAR_*`
  settings only `SORCAR_NO_BROWSER`, `SORCAR_DISK_HEADROOM_GB` and
  `SORCAR_SKIP_DISK_CHECK` are read.  A host installed this way from
  a checkout with the private package gets its later versions from the
  machine that set it up, with `./rsorcar --customer` again or with
  `/kssync` on a machine that has it registered with an ssh login;
  while its running app has the private package, with no `install.sh`
  in `$HOME/.kiss/kiss_ai` and the default bootstrap URL, its own **Update**
  button is refused (the public release has no private package) and its
  web app offers no update (see `web_server._public_update_only` above).
  First-party HTTPS/WSS links enforce TLS 1.3
  (`tls_certs.apply_tls_policy`): on Python 3.15+, `apply_tls_policy`
  requires `TLS_AES_256_GCM_SHA384` and prefers
  `MLKEM1024:SecP384r1MLKEM1024`, then `X25519MLKEM768` (for
  browsers), then `secp384r1` (`TLS_GROUPS`); on an OpenSSL build
  without ML-KEM it falls back to `secp384r1` alone
  (`TLS_CLASSICAL_GROUPS`) with a warning rather than OpenSSL's
  defaults.  On every command,
  `ServerApi.dispatch` stamps `cmd["user"]` from the connection's
  authenticated user (daemon links keep a peer-stamped `user` when
  present; unattended cron and `noUser` runs stamp `""`) and
  `cmd["isOwner"]`, whether the command is this machine's owner's
  (`ServerApi._stamp_sender`).  Since 12-19 every command a daemon
  forwards to a registered machine names its `user`: the address the
  command was stamped with, for the `run` of a sub-task the one in its
  parent task's row, and for a command without one the address of
  the forwarding daemon's owner, `""` for a daemon that is signed in
  nowhere (`RemoteTab._frame`, the forwarded `run` of `RemoteTabs`,
  `sidebar_panels._machine_reply`), and the machine decides by it
  (`ServerApi._names_owner`): a machine that is signed in takes the
  command for its owner's only when the address is its own owner's,
  as it is when both daemons are signed in to one account, and a
  machine that is signed in nowhere takes it for its owner's unless
  the frame says `isOwner: false` or names a `tabUser`, the user of
  a tab that is not the forwarding daemon's owner's.  A command that is
  neither the owner's (`isOwner`) nor the peer daemon's own business
  (`daemonsOwn`, below) is refused with
  `Only the owner of this machine can change this.`
  (`users.OWNER_ONLY`, checked by `ServerApi._guest_refusal`): a prompt
  goes back to its composer with that
  reason, an app or sidebar panel's command gets that panel's reply,
  empty and carrying the reason, a `setTaskBudget` the `taskBudget` its
  row waits for, and any other command an `error` event
  (`ServerApi._turn_down`).  On an admitted machine link, a userless
  frame of the other daemon's own (the upkeep of its streams, a
  `machineIntroduce` card it introduces over a registered machine's
  link, never accepted from a browser page) is stamped `isOwner=False`
  by `ServerApi._stamp_sender` — never treated as the owner's — and
  marked `daemonsOwn=True` only when the command is flagged as a daemon
  command and carries no `tabId`, which `_guest_refusal` admits
  separately from `isOwner`.  `history.db`
  records that address in `task_history.user` (sub-agents inherit
  their parent task's `user`), and `events.db` records it in the `user`
  field of the stored `prompt` events (the task's prompt and, with
  `steer`, every message typed into the running task) and of the
  `tool_result` event of an answered question.  In the web
  app, the **Machines** app (`src/kiss/apps/machines/machinesPane.js`,
  `#meta-machines-pane`; until 2026-12-25 the right sidebar's
  **Machines** section) lists the machines
  of this daemon's `machines` events, this machine first, a line
  each: its name, its state (`this machine`, reachable, not reachable
  or, until the entry as it now stands has been pinged, checking;
  since 12-19 the list's ping names this daemon's owner,
  `sidebar_panels.ping_for`, `{"type": "ping", "user": <address>,
  "isOwner": true}`, and a registered machine that refuses it, above,
  has the status `refused` and no line, `_machine_row`,
  `machines_listing`: it stays registered and `/machine remove`
  takes it off), a
  fold button (the chevron of a chat in the Chats sidebar,
  `button.sidebar-item-collapse`, which says in `aria-expanded`
  whether the row is unfolded) and the Delete button.  The fold
  buttons stand in one column, also in a row that has no Delete
  button and while a row asks (its Delete button is off show in its
  place meanwhile).  The fold
  button shows the rest under the line: the machine's address, an
  error when there is one, its key fingerprint when one is known, its
  load and the Reboot button.  Under the list are the forms of
  `/machine`, each with a **Use** button that puts the
  example in the chat's text box.  The page shows the buttons once a
  `machines` event has listed this machine (`canManage`): **Reboot**
  and **Delete**, each confirmed in the row itself,
  and an **Add a machine** form in the pane (an SSH login, or a URL
  with the machine's password, and an optional name); this machine's
  own row has Reboot alone.  They send the owner-only `machineAction`
  (`name` and `action`: `add` with `address` and `machinePassword`,
  `remove`, or `reboot`), each stamped with a `generation` by which
  the pane tells its answers apart.  A `remove` or `reboot` also
  carries the `fingerprint` and the
  `address` its row lists: the daemon refuses it when another machine
  has the name by then (`machines.not_the_machine`: the two are one
  machine by the fingerprint, or by the address while either has no
  key), and the pane gives a machine that takes the name of a listed
  one a row of its own.  A `reboot` (`machine_reboot.py`,
  `ServerApi._reply_reboot`) restarts the operating system of the
  named machine; `""` and this machine's own name mean this one, and a
  name this machine shares with a registered one restarts neither
  (`TWO_MACHINES`).  This machine's name said with a fingerprint or an
  address is the registered machine's alone: when that one is gone by
  then, no machine restarts.  The daemon that reboots
  answers `machines` with `info: "<name> is rebooting."` and, when
  the asker is still connected once that answer is written (one who
  hangs up later stops nothing), waits `REBOOT_DELAY_SECONDS` (1.5)
  and runs the command line of `$KISS_REBOOT_COMMAND` (split by
  `shlex`, run without a shell) or the platform's commands
  (`reboot_commands`: `shutdown /r /t 5` on Windows, `sudo -n shutdown
  -r now` on macOS, elsewhere `sudo -n systemctl reboot` and then
  `systemctl reboot`), each given `REBOOT_COMMAND_TIMEOUT_SECONDS`
  (30): a command that fails is followed by the next, one that does
  not end in time by none (`run_commands`).  A second `machines`
  answer follows once the commands have ended; when none worked, its
  `error` is `The reboot command failed: ` and why: for each command
  that was run, what it wrote to its standard error (else to its
  output, else its exit code), that it could not be started or that
  it did not end in time, joined with `; `, or that the value of
  `$KISS_REBOOT_COMMAND` is not a command line.  A registered machine
  is asked over a connection of its own on the machine link
  (`reboot_registered_machine`, which sends that machine a
  `machineAction` `reboot` with the name `""` and the asker's `user`
  and `isOwner` stamps, and not for an asker who hung up during the
  dial — the machine restarts for its own owner and refuses anybody
  else, this machine's owner included, with `Only the owner of this
  machine can change this.`) and is listened to
  for `REBOOT_OUTCOME_SECONDS` (71.5) for a failure to pass on; a
  machine whose daemon answers `unknown action 'reboot'` is reported
  as running a version that cannot be rebooted from another machine
  (`TOO_OLD`).  The load in the unfolded row of a machine that
  answers is a graph of its last five minutes: a line each for the
  CPU, the memory and the disk I/O on a scale of 0 to 100 percent,
  and under it the latest figures.  The pane sends the owner-only
  `getMachineLoad` for every unfolded reachable machine (`canManage`
  and `status === 'reachable'`; the note under the graph shows the
  `error` of the last `machineLoad` when it has one, and `Measuring…`
  only when there is neither an error nor a sample; a `null` figure
  reads `n/a`) at once and then every
  3 s (`LOAD_POLL_MS`; not while the daemon is away, the page is
  hidden or the pane is out of sight: it has no box, or it is in an
  `inert` part of the page, as in the closed drawer of a narrow
  page, which keeps its box off screen), with `machine` for a
  registered one (the machine of the unfolded row, not the one the
  chat in view runs on; none for this machine's row), which
  `sidebar_panels.machine_load_reply` passes
  on to that machine on the `panels` link lane.  The answer is
  `machineLoad` (`machine_load.load_reply`): `samples`, oldest first
  and each `[time, cpu, memory, io]` (seconds since the epoch, then
  percents: the time of all cores that was not idle since the
  previous sample, the physical memory in use, and the time since
  the previous sample in which the busiest disk had work, `null` on
  a machine that lists no disk or does not count the work of its
  disks), `window` (300, the seconds the graph spans: the pane
  leaves out a sample that is more than `window` seconds older than
  the newest) and `error` (why there is no sample: none will come,
  or the sampler is not started yet, else empty).  Every daemon samples
  its own machine with `psutil` every `PERIOD` (3 s) from its start
  on (`machine_load.start`, called by `AgentServer.__init__`; the
  thread `machine-load`) and keeps the last 100 samples (as many as
  it takes in `WINDOW`, 300 s; they span a little more when a period
  took longer).  Whatever ends the sampling becomes the `error`, and
  the samples are dropped; a machine with no thread to give the
  sampler says so as the `error` and tries again at the next
  `getMachineLoad`.  For a
  machine that is not registered, does not answer or does not know
  the command this daemon makes the answer: an `error`, no sample and
  no `window`, and the row
  shows the error in place of the graph.  The answer for a registered
  machine also carries its `fingerprint` and `address`; the pane drops
  one whose machine is not the one its row lists by then (another
  machine took the name while the answer was on its way).
- The task database (`db_files.py`, `events_split.py`,
  `history_archive.py`, `archive_moves.py`, `persistence.py`,
  `web_server.py`) is split into a live pair and a 30-day archive
  pair in `$KISS_HOME`: `history.db` holds active task rows and
  metadata (`task_history`, `chat_summaries`, `projects`,
  `restored_tasks`, `deleted_tasks`, `deleted_chats`, `swept_tasks`,
  `cron`, and related tables; `archive_moves.HISTORY_TABLES`
  are the chat-scoped ones moved on archive), `events.db` (attached
  as schema `evdb`) holds `db_files.EVENT_TABLES` (`events`,
  `replayed_journals`, `stub_transcripts`), and `history.old.db` and
  `events.old.db` hold the matching archived tables for idle chats
  older than `LIVE_DAYS` (30 days).  On open
  (`persistence._ensure_events_split`, serialized by
  `<history.db>.split.lock`), a legacy single-file `history.db` is
  automatically split — copying event rows in one transaction when
  `max(events.id) <= COPY_MAX_EVENT_ID` (1,000,000) or doing a
  zero-copy split above that (`_zero_copy_split`: opening `history.db`
  with `timeout=0` so it defers immediately on contention while trying
  to leave WAL mode and prove exclusivity, then hard-linking
  `history.db` as `events.db`, atomically replacing `history.db` with
  a new file holding every non-event table, and keeping the old file,
  now `events.db`, locked for `SPLIT_GRACE_S` = 35 s after the
  replacement so an older process waiting on it fails rather than
  sharing the new file's WAL, while ordinary `_open` connections
  default to `_BUSY_TIMEOUT_S` = 60 s; if another process prevents
  exclusive access or hard links are unsupported, it stays
  single-file until the next start); a database carrying
  `db_files.SINGLE_FILE_MARKER_TABLE` (`vault_meta`) is never split
  (`db_files.stays_single_file`), and a caller that marks a split
  database with it calls `persistence._make_single_file()`
  (`history_archive.restore_everything`, waiting up to
  `_LOCK_WAIT_S` = 600 s, then `events_split.join_events`), with
  `_ensure_events_split` finishing the join on the next open
  (`_OPEN_WAIT_S` = 5 s, `events_split.join_events_file`) if the
  process exited mid-way.
  While serving, `RemoteAccessServer._history_archive_loop` waits
  `_HISTORY_ARCHIVE_FIRST_S` (120 s) after start and then checks
  every `_HISTORY_ARCHIVE_CHECK_S` (3,600 s) off the event loop via
  `asyncio.to_thread(history_archive.run, ...)`; a check on a split
  database that gets the non-blocking `<history.db>.archive.lock`
  (another archiving process makes it return at once) and finds an
  existing archive first tidies partial moves, synced copies and
  recorded deletions (`_tidy`) before checking whether
  `<history.db>.archive.lock` records a completed pass younger than
  `RUN_EVERY_S` (24 h), so that 24-hour guard skips moving newly due
  units rather than `_tidy` maintenance.  A due-unit pass moves
  complete idle units (grouped by `chat_id` and `parent_task_id`,
  skipping running, pinned or favourite chats and rows whose
  `restored_tasks` timestamp is younger than `LIVE_DAYS`) one unit at
  a time: it copies each task's events into the archive via whole-task
  `INSERT ... SELECT` (`archive_moves.copy_events_out`, without an
  event batch cap), deletes the live history rows, and then purges
  live events (`_purge_events`) in `_EVENT_BATCH` (20,000) event
  batches while sleeping `max(_PAUSE_S, txn_duration)` (at least
  0.01 s) after each full batch, stopping when free disk space drops
  below `_MIN_FREE_BYTES` (2 GiB) or when shutdown sets
  `_history_archive_stop`.  For command access checks,
  `commands.mode_of` bypasses database reads for a sole owner, routes
  chat IDs through `chat_reach`, and falls back to
  `_archived_task_mode` (`history_archive.archive_view`) only for task
  IDs without a live mode; separately, before running the handler,
  `AgentServer._handle_command` (`_bring_back_named` ->
  `persistence._bring_back` -> `history_archive.ensure_live`, up to
  `_RESTORE_ATTEMPTS` = 3 attempts) restores any named `chatId`,
  `taskId` or `continueTaskId` unit back into `history.db` and
  `events.db` and records its tasks in `restored_tasks` so the
  archiver leaves the unit live for another 30 days.
  `persistence._load_history` matches custom/generated chat names in
  `chat_summaries` (restricted to chats the viewer may see via
  `access.visible_chat_names_sql`) as well as prompt text, and queries
  `history.old.db` (`_archived_matches`, tagging rows `archived: True`)
  only when a search `query` is non-empty and live rows do not fill the
  page, appending archived matches after live ones; Spend always
  calls `persistence._from_archive` and adds whatever archived sums
  it can read (none when the archive cannot be read), read-only and
  without restoring anything (cached unfiltered sums can answer
  without reopening it), and reads the live and archived sums again,
  up to `_SPEND_READS` (3) times in all, while `_archive_state`
  shows that a commit landed between the two reads, so a chat moved
  in that moment is less likely to be missed or counted twice (the
  third pair is kept as it is); a late, side-channel or per-model
  charge (`_add_late_usage`, `_add_keyed_task_usage`,
  `_record_model_charge`) first calls `_bring_back` to try to restore
  the task's archived chat, so the charge can go to a live row; whereas
  `_history_date_range` defaults to live-only and reads the archive
  via `_from_archive` only when `archived=True` (`_get_history`
  enables it only for a non-empty prompt `query` and skips the local
  range altogether for remote-only
  views).
- To prevent CPU-heavy worker threads from starving the serving
  asyncio event loop of the GIL, `RemoteAccessServer.start`
  (`web_server.py`) unconditionally sets
  `sys.setswitchinterval(_SWITCH_INTERVAL)` (`0.0005` s / 0.5 ms on
  Linux/macOS, `0.001` s / 1 ms on Windows), logs `Thread switch
  interval: <new>ms (the interpreter's own: <old>ms)`, and restores
  `sys.setswitchinterval(switch_interval + 5e-7)` in `finally` (the
  half-microsecond offsets CPython truncating the stored interval to
  whole microseconds); `RemoteAccessServer.start_async` instead calls
  `_shorten_switch_interval`, which lowers the interval only when the
  current value is longer and does not log or restore it.  Alongside it,
  `stall_watchdog.start_loop_watchdog()` starts the `loop-watchdog`
  daemon thread (`LoopWatchdog`, `_LOOP_INTERVAL_SECS` = 1.0 s,
  `_LOOP_TIMEOUT_SECS` = 5.0 s), which waits `_LOOP_INTERVAL_SECS`,
  schedules a single `call_soon_threadsafe` probe onto the serving
  event loop, and waits on that same outstanding answer in 1 s
  increments (scheduling the next probe only after that answer and
  another 1 s interval, rather than enqueueing a new probe every
  second during a stall); when a probe goes unanswered for 5 s, it logs
  `The event loop has not answered for %.1fs; its thread is at:` with
  only the event loop thread's stack (`sys._current_frames()` and
  `traceback.format_stack`), once per stall, and logs `The event loop
  answers again: it took %.1fs` once the loop responds again —
  complementing `StallWatchdog` (default 60 s timeout / 5 s
  heartbeat), which arms `faulthandler` to dump all thread stacks to
  stderr if the whole interpreter freezes.
