# Third-Party Agents

This package contains KISS Sorcar's **channel agents**: 44 SEA folders, each
`<name>/<name>_sea.py` (`slack/slack_sea.py`, `gmail/gmail_sea.py`, ...) with its
helper modules and data files, plus the `govee.py` smart-light helper. Every one wraps
an external service — a messaging platform (Slack, Telegram, WhatsApp, ...), a service
API (GitHub, Notion, PostgreSQL, ...), or a piece of agent infrastructure (A2A,
OpenAI-compatible server) — and exposes it as a set of authenticated LLM tools. (The
`/ask` command that answers questions about a task, running or finished, from its own
event log wraps no service; it lives with the Sorcar-extending SEAs in
`src/kiss/agents/seas/ask/`, see [Task Q&A](#task-qa-the-ask-command).)

For ordinary service actions you do not run these agents directly. You **prompt KISS
Sorcar in plain language** on any of its UI surfaces, name the service you want acted
on, and Sorcar dispatches the work to the right channel agent. Every module also has a
console entry point (`kiss-slack`, `kiss-gmail`, ...; see `pyproject.toml`
`[project.scripts]`), used for one-off shell runs (`kiss-slack -t '<task>'`, or
`-f <file>` for a task kept in a file; `-m` names the model, `-b` the budget in USD
and `--workspace` the account; the CLI prints the run's time, cost and tokens, and
with no argument its usage line), gateway poll ticks, and
infrastructure setup; a shell run needs no `kiss-web` daemon of its own, since the
launcher (`_kiss_web_launcher.run_agent_via_kiss_web`) starts one in-process
daemon per process on a loopback port behind a private endpoint file and removes
that file's directory when the process exits (`atexit`), and the run's reported
summary is the task's text, or `Task failed` for a failed task without one (of a task
that ran in several sessions, the last session's summary under a line saying how many
there were: `agent_dispatch.result_summary`). This document explains what prompts you
can send, on which surfaces, and what each channel can do.

- [The surfaces: where prompts go](#the-surfaces-where-prompts-go)
- [How a prompt reaches a channel](#how-a-prompt-reaches-a-channel)
- [Using an app inside a task: the two app tools](#using-an-app-inside-a-task-the-two-app-tools)
- [How a channel agent works](#how-a-channel-agent-works)
- [Authenticate by chatting](#authenticate-by-chatting)
- [Credential isolation (Muse auth)](#credential-isolation-muse-auth)
- [Agent catalog](#agent-catalog)
  - [Messaging and device channels](#messaging-and-device-channels-32)
  - [Service APIs](#service-apis-10)
  - [Infrastructure: two extra surfaces](#infrastructure-two-extra-surfaces)
  - [Task Q&A: the `/ask` command](#task-qa-the-ask-command)
  - [Home lights (Govee)](#home-lights-govee)
- [Writing good prompts — tips from Meta Muse](#writing-good-prompts--tips-from-meta-muse)
- [Example prompts](#example-prompts)
- [Sources](#sources)

## The surfaces: where prompts go

Every KISS Sorcar surface turns what you send into a task of a kiss-web daemon on
your machine (the running one; a gateway tick uses the in-process daemon of its own
`kiss-<channel>` process, which works on the same KISS home: chats, history, settings
and sign-ins), so the **same plain-language prompts work everywhere**:

1. **Web / mobile app.** Open the chat page and type your prompt in the chat box
   (`@` completes the paths of files and folders; an image or a PDF you paste, drop or
   pick with **Attach files** in the "…" menu goes along with the prompt; the model
   picker sits next to the input, and the
   per-task budget is the Settings panel's "Max budget per task").  The same page is
   served over a remote tunnel configured in Settings -> **Access my machine from
   the Internet** (Cloudflare quick or named tunnel, Tailscale Funnel, or KISS
   tunnel, enabled once you sign in with Google or Okta and have a remote password)
   — copy the URL and password from that subpanel and open it on any phone, tablet,
   or browser.
2. **Voice.** Switch on **Voice trigger** in the "…" menu below the chat box (the
   page then listens locally for the wake word, and the setting survives reloads)
   and speak, prefixed with the wake word: *"Hey Sorcar, tell the eng Slack channel
   that the deploy is done."* A wake counts only when the page's two local
   recognizers both hear it
   within 2.5 s of each other: one knowing just the phrase (spelled as the speech
   model hears the name, "hey sore car", "hey sir car", "hey sar car"), one with
   the full vocabulary, which settles for the word "hey" or a last few words
   spelling something close to "heysorcar". The daemon then re-checks that the
   name starts at one of the first eight words of the transcript — "sorcar", a
   spelling it is heard as ("sorkar", "sarkar", "soccer", "sir car", ...) or any
   single word one edit away from it — and cuts everything up to and including
   it before running the rest; a transcript without the name is dropped, so
   background talk and sound-alikes go nowhere. The exception is speech
   identified as a language other than English: its transcript may leave the
   name out or spell it in that language's script ("हे सरकार"), which the check
   does not read, so it runs as written on the word of the two recognizers.
   When no `voice_languages` are listed (the default), a wake the first
   transcript confirms (with words after it) is also dropped if a concurrent
   second transcript requested without telling the model to expect a wake word
   is available when the first transcript confirms the wake or arrives within
   the next 3 s as English words that do not begin with the wake phrase
   (catching transcripts where the model added a wake word nobody said;
   if the second transcript fails, times out, or returns another language or no
   words, the first transcript stands).
   Every task spoken after the wake word runs in one dedicated voice chat, whichever
   chat is on screen (its id is `voice_chat_id` in `~/.kiss/config.json`, drawn on
   first use and shared by every surface of the daemon). Words spoken while that
   chat's task is still running reach it as a message, so you can steer it by voice.
   The exception is a chat on screen that is waiting for your answer to a question:
   what you say after the wake word then answers it. With **Auto submit spoken task**
   set to No (Settings -> **Voice and Speech**), a spoken task is typed at the cursor
   of the chat box for you to edit and send instead of being sent at once; an answer
   to a pending question is always sent. Sorcar replies aloud in the
   language you spoke. The mic button below the chat box is something else: dictation
   without a wake word, which types what you say at the cursor, in the language you
   say it in.
3. **Your existing messaging apps.** Once a channel gateway is running (see
   [Always-on gateways](#always-on-gateways) below), any message you send to the bot
   in Telegram, Slack, Discord, email, WhatsApp, ... *is* a prompt: it becomes a
   Sorcar task and the answer comes back in the same chat or thread. Follow-up
   messages in the same thread continue the same conversation. A gateway given an
   allow list or pairing answers only the senders it admits; without either it
   answers everyone who can write to the bot.
4. **Any OpenAI-compatible client.** Open WebUI, LibreChat, or an `openai` SDK script
   pointed at the daemon's OpenAI-compatible server — every user message you type
   there is a prompt to the daemon (see
   [Infrastructure: two extra surfaces](#infrastructure-two-extra-surfaces)).
5. **Other agents.** A peer agent speaking the A2A protocol can send prompts to your
   daemon machine-to-machine (same section).

Unlike a fire-and-forget script, the chat surfaces show you the task's live progress
and its final summary, and you can answer the agent's questions mid-task — which is
exactly what interactive authentication and write-approval flows need.

## How a prompt reaches a channel

Name the service in your prompt and Sorcar routes it. Internally the session calls its
`run_agent` tool with the channel name and your request (`run_agent(agent="slack",
task=...)`); your request goes through verbatim as the sub-session's task. The channel's
SEA class derives from `ChannelSea`, so the sub-session runs in
the shared `~/.kiss/channel_work` directory with no worktree tools, classifier,
web tools or memory, inherits nothing from the calling task (model and budget
are the daemon defaults unless the caller passes them; the one thing handed down is a
scheduled prompt job's rule never to ask questions, appended to the task, see
[Schedules and always-on gateways](#schedules-and-always-on-gateways)), and carries that channel's
authenticated tools; the daemon appends the channel preamble to its system prompt,
which tells it to use those tools directly, without exploring source code. The `agent`
argument is optional: omitting it (or passing it blank, or a generic label such as
`"general"` or `"assistant"`) runs the bundled `src/kiss/agents/seas/sorcar/sorcar_sea.py`,
a plain Sorcar sub-session with the standard toolset, on the task in the caller's work
directory (`"reviewer"` is refused with a pointer to `tool_profile="review"`: a reviewer
is a plain sub-agent with the read-only toolset, not an agent of its own). The same
argument also takes `"cron"`, a path to a SEA, or the name of a registered
slash command; the call waits for the SEA's `timeout` setting, else 3600 s, unless
`timeout` is passed, and when the wait expires the sub-task keeps running as an
`agent_job` whose id the call returns.

> Send "dinner at 7" to Telegram chat 123456789.

> Post "deploy done" to the #eng channel on Slack.

> Turn off all kitchen lights with Home Assistant.

Channel names are matched forgivingly — case, spaces, hyphens, and underscores are
ignored, so "Home Assistant", "home-assistant", and "HOMEASSISTANT" all resolve to the
`homeassistant` channel. To use an account of a connector other than its `default` one
(see [example 22](#multi-account-budgets-and-guardrails)), name it in the prompt
("using the acme Slack account, ...") and Sorcar passes it as the `workspace` option of
`run_agent`; you can likewise ask for a specific model or budget for the sub-task. Two
modules are not channels (`agent_dispatch.available_channels` lists only
the SEAs that derive from `ChannelSea` and do not declare `hidden`): the infrastructure
modules (`a2a`, `oai`) are surfaces, not services you ask Sorcar to act on. Their SEAs
derive from plain `BaseSea`; `a2a` is a session SEA whose tools call peer agents and
stays reachable as `/a2a` or `run_agent(agent="a2a", ...)`, while `oai` declares
`hidden: True` and is set up from a terminal only.

Prompts that span several services also work in a single message: the top-level
session orchestrates, dispatching one channel at a time and passing results between
them. Each dispatched channel session's system prompt tells it to handle only its own service
and never call `run_agent` (the tool stays in its toolset, so this is a prompt rule, not
a tool restriction), so let the session you are chatting with do the coordination — which
it does by default.

A file you attach to the prompt (the web app takes images and PDFs) can be forwarded as
well. The model sees an attachment
inline, but a channel tool takes a file path, so Sorcar writes every attachment to a
file of its own under `attachments/` in the task's scratch directory
(`attachment-<random><ext>`, the extension taken from the MIME type, `.bin` when it has
none) and names the saved paths in the prompt, for the files of the first message and
for those added to a running task alike (`sorcar_agent.save_attachments`). When a file
is dragged in from the Explorer and the task runs on the file's machine (the page then
sends the file's original path with it), its saved path in that note is followed by
`(a copy of <path>)` and the note tells the model that a request about a file marked as
a copy is about the original file at the path it names, not about the copy. Signal's and
iMessage's `send_attachment`, Telegram's `send_photo` and `send_document` and WhatsApp's
`send_whatsapp_file` take such a path:

> Send the attached screenshot to +15551234567 on Signal with the text "new dashboard".

When you want a specific channel with no routing guesswork, start the prompt with its
slash command: `/slack post "deploy done" to #eng`. Every SEA folder `xxx/xxx_sea.py`
in this package is registered as `/xxx` (the command is the folder name; `oai`, whose
settings declare `hidden: True`, is the one exception), the chat box
autocompletes the names, and the daemon runs that file directly in the tab with the rest
of the prompt as the task: no relay turn by the chat agent and no nested sub-agent tab,
the channel's settings, system prompt and tools apply to that very run, and the tab
keeps showing `/xxx ...` as you typed it. Two sub-tasks are reserved
(`sea_commands.RESERVED_SUBCOMMANDS`) and run nothing: `/xxx help` prints the module's
`description()`, one sentence saying what the agent does and how to use it, and
`/xxx check` loads the SEA and reports its effective settings, model, tools and a
sample prompt — or the first error. Folders of your own SEAs
listed in `~/.kiss/SEAS.md` are registered the same way; the file syntax and the
dispatch flow are in
[docs/sea-commands.md](https://kisssorcar.github.io/docs/sea-commands.md).

## Using an app inside a task: the two app tools

Dispatching a channel agent starts a sub-session of its own, which suits a job handed
over whole ("post this to #eng"). A task that needs an app's data in the middle of its
own work (the mail that states the requirement, the open issues it is about to fix, a
calendar it has to check) reaches the app directly instead. Every task the daemon runs
with the full toolset holds two tools for that, whatever the number of apps:

- `app_tool_search(query, limit=5)` returns the definitions (name, description,
  argument schema) of the app tools a query names or describes, best match first:
  `"gmail unread messages"`, `"slack post message"`, or exact tool names. An empty
  query, or one that nothing matches, lists the connected apps with their accounts and
  tool names, and names the apps that are not connected.
- `app_tool_call(name, arguments)` runs one of them and returns its result.

The apps are the ones the Connectors app shows as connected, read by the same status probe
(`auth_status.probe_statuses`). They are looked at when the task first calls one of the
two tools, so a task that touches no app sends two tool definitions and nothing else. A
search that would find nothing looks again first, so an app you sign in to while the
task runs is found. Only the connected accounts are built, each the way a run of the
app's own agent builds its tools: a tool works on its account.

A tool of the `default` account is named `<app>__<tool>` (`gmail__list_messages`), a
tool of a named account `<app>_<account>__<tool>` (`slack_work__post_message`). A Slack
workspace whose name is no account name (`Work Team`) is spelled as its vault service
is, the name in lowercase with `-` for every other character and a digest of the name
(`slack_work-team-9016fbe507113f99__post_message`); the list of the connected apps shows
each account beside its tool names. A tool runs only once its definition was returned to the
agent that calls it. A call written without it is not run: it gets the definition back,
or, when a search of the same model response is returning it, a line that says so. The
sign-in tools are not among the app tools: sign in to an app in the **Connectors**
app (opened from **Apps** in the right sidebar, then the connector's tile) or by
asking for it in a prompt (see [Authenticate by chatting](#authenticate-by-chatting)).

The two tools form the `apps` tool group (`sorcar_agent.TOOL_GROUPS`). A run with the
full toolset has them; `review` and `assistant` runs do not, unless the profile names
the group (`"review+apps"`). A channel agent and every other `WorkerSea` run never hold
them (`WorkerSea.tools` drops them): a channel agent may be answering a message a third
party wrote, and works on its own service only. The daemon's task runner hands a run the
builder of the pair (`app_tools.make_app_tools`), so a run outside the daemon (the
one-shot `sorcar` command, `headless.run_sea`) has no app tools. The code is
`app_tools.py`; searching and calling are the deferred-tool engine of the MCP servers
(`src/kiss/agents/sorcar/mcp_tool_search.py`).

## How a channel agent works

A channel agent is **not** an executable agent itself. Every prompt is submitted to
the kiss-web daemon, and the daemon builds a full chat agent with the standard tools
(bash, file reading and editing; the browser tools are among what `ChannelSea` turns
off, see below). The channel agent instance is the *carrier*
of channel identity (see `BaseChannelAgent` in `_channel_agent_utils.py`):

- Every channel module (all but the two infrastructure modules, see above) defines
  one SEA class deriving from
  `kiss.agents.seas.base.base_sea.ChannelSea` (`class SlackSea(ChannelSea)`,
  `GmailSea`, ...) with `description(self)`, the one-sentence summary `/xxx help`
  prints; `tools(self, tools)`; and, when its agent class sets
  `channel_system_prompt`, `system_prompt(self, system_prompt)` returning
  `system_prompt + "\n\n" +` that text. The base class is the whole channel
  configuration, so the module defines no `settings()`: `ChannelSea` lays the worker
  defaults (classifier, web tools and memory off; the `create_worktree`,
  `commit_and_merge`, `app_tool_search` and `app_tool_call` tools dropped) under a run in
  `$KISS_HOME/channel_work` that inherits nothing from the calling task and locks
  `work_dir` and the worker keys; the loader
  recognizes a channel by `isinstance(sea, ChannelSea)` and the command registry by
  the base-class name in the source, so the class must derive from `ChannelSea` by
  name (every behaviour is listed in `sea_settings.CHANNEL_BEHAVIOURS`).
  The daemon calls `tools()` with the standard toolset and the method appends the
  channel's tool list: the agent's **auth tools** (always present, e.g. `check_slack_auth`,
  `authenticate_slack`) plus, once authenticated, every public method of the module's
  `*ChannelBackend` class (e.g. `post_message`, `read_messages`, `search_messages`)
  that is not a channel-protocol or infrastructure method (`connect`, `poll_messages`,
  `send_message`, `recent_messages`, `chat_conversations`, `chat_messages`, `chat_send`,
  ...: `_channel_agent_utils._NON_TOOL_METHODS`).
  A channel that is not signed in holds `use_my_chrome` in place of the backend tools,
  to complete the sign-in page itself (see
  [Authenticate by chatting](#authenticate-by-chatting)); a signed-in one never does.
  The daemon appends the channel preamble (`sea_apply.CHANNEL_PREAMBLE`: use the
  channel tools directly, never call `run_agent`, never edit source or run tests) to
  the run's **system** prompt before `system_prompt()` adds the channel guidance; the
  task text itself is not modified (the `kiss-<channel>` CLI launcher no longer appends
  `channel_system_prompt` to the prompt either).
- Config lives under `~/.kiss/third_party_agents/<service>/`
  (`$KISS_HOME` overrides `~/.kiss`; a white-label build uses the `home_dir` of its
  `brand.json` instead, so a Seamless Loop install keeps all of this under `~/.s10s/`,
  and every `~/.kiss` path in this document moves with it). A named account of a
  connector keeps its files in `accounts/<account>/` of that directory
  (`channel_accounts.path`; Slack keeps one folder per workspace,
  `slack/<workspace>/`). On Linux, outbound API secrets for the 24
  Muse-covered services (see below) migrate out of those files into the
  `~/.kiss/muse_auth/vault` credential vault on first use; non-secret settings and
  inbound-verification secrets (LINE's `channel_secret`, Zalo's `oa_secret_key`) stay
  in the service directory, and the Google Workspace agents store their token pair
  straight into the vault when they sign in (see *Google sign-in* below). Because auth
  tools are always
  available, a not-yet-configured agent can walk you through authentication *in chat* —
  you never
  have to hand-edit `config.json` first.
- The account a connector works on is the one the calling code is bound to. Wherever a
  connector builds a config path or a vault service name (`channel_accounts.path`,
  `channel_accounts.service`) it asks `channel_workspace.current_workspace()` for that
  account, which is `default` outside every binding (Slack keys its own folders and
  vault entries by the workspace its agent was built for). A channel's run on the
  daemon enters the account of its `workspace` option (`default` when it names none)
  before its SEA builds the tools; the agent built there keeps that account
  (`BaseChannelAgent.workspace`), and each of the connector's own tools (its sign-in tools
  and, once it is signed in, its backend's) binds it again on every call
  (`_account_tool`), on whatever thread the run calls it. A `kiss-<channel>` CLI binds
  its `--workspace` for the whole process, and the Connectors probe and the
  recent-messages reader bind each account they look at in turn. iMessage and WhatsApp
  set `one_account` on their agent class, a sentence that says why they have a single
  account: building the agent for any account but `default` raises it, and their CLI
  refuses a `--workspace` other than `default` with it.
- A `<name>_sea.py` module whose platform has an inbound message stream also
  defines a module-level `_make_backend()` factory returning its backend, which
  enables **gateway mode** (the channel itself becomes a
  prompt surface) and **scheduled delivery** (a cron job's result lands in the
  channel). API-only services (GitHub, Notion, Gmail, Google Calendar, Docs, Drive and
  Sheets, ...) are outbound-only: they can be acted on, but cannot carry prompts in or
  receive deliveries. Google Chat is the exception among the Google agents: it defines
  `_make_backend()`, so it is a gateway-capable channel.
- The gateway drives that backend through the channel protocol (`connect`,
  `poll_messages`, `send_message`, and `find_channel`, `join_channel`, `is_from_bot`,
  `strip_bot_mention`, `send_typing` and `disconnect`, for which `ToolMethodBackend`
  has defaults) and five optional hooks.
  `poll_thread_messages(channel_id, thread_ts, oldest, limit)` returns the oldest
  replies of a thread from `oldest` on and the cursor past them; the gateway reads
  thread follow-ups through it and skips them where the backend has none (only Slack
  defines it). `ack_message(channel_id, msg)` marks a
  handled message consumed where the poll alone would serve it again (IMAP e-mail
  marks the mail read). `reply_route(channel_id, thread_ts, stored)` returns where a
  reply goes; the gateway keeps the route with the reply until it is sent and hands it
  back to the process that sends it again (e-mail, whose polled mail may be gone by
  then). `bind_channel_state(state)` gives the backend the gateway's state before the
  poll: messages that a poll handed out once and no tick has settled are parked there,
  and the backend returns them first (Signal, and the adapters built on
  `_account_inbox.InboxBackend`: DingTalk, LINE, QQ, SimpleX, Synology Chat, Webhook,
  Weixin and Zalo). `poll_saved()` is called on the same adapters right after the
  first save of
  the state that follows the poll, the one that parks the batch it just polled: what
  the poll took from the account's `inbox.json` is still in that file until then, the
  backend takes it out there, and a True result has the gateway save the state again,
  without the record of what was taken. A tick that dies between the poll and that
  save leaves those messages in the inbox, for a later poll; one that dies after that
  save and before the backend has taken them out has them parked in the state, and
  the gateway's next poll that succeeds removes them from the inbox before it takes
  anything from it. An adapter whose
  source hands a message over only once (a callback it has
  answered, a websocket event, a `signal-cli receive`) keeps what the tick's one poll
  did not return in its account's `inbox.json` for a later poll, unless the inbox's
  cap refuses or drops it or a poll discards it as another chat's message (Signal
  parks its own chat's messages beyond the poll's limit in the gateway's state
  instead, and they leave the inbox with the batch), through
  `_account_inbox`: `account_inbox`, a read and write-back of the
  file under its lock, and on top of it `keep_message`, which returns False for an
  event that was not kept and so must not be acknowledged to its sender, and
  `trim_inbox`, for a source that cannot be made to wait (Telegram's update stream, a
  `signal-cli receive`, SimpleX's websocket): at the cap it drops the oldest messages
  of chats no gateway watches before any message of a watched chat (the caveats
  under [example 19](#always-on-gateways) say what each adapter does).
- A channel backend may also define `recent_messages(since, limit)` to return recent
  e-mails, chat messages or notifications since an epoch timestamp. A reader changes
  nothing at the service and none of the channel's message state (read marks, poller
  cursor, sync token); signing in may refresh or migrate the stored credential, and
  Muse-auth logs each request, as with any use of the channel. `recent_messages.py`
  runs each signed-in channel's reader in one subprocess for `/recommendations`
  (currently Slack, GitHub, Gmail, IMAP e-mail, WhatsApp, Discord, Matrix, Mattermost,
  Google Chat and MS Teams). Every signed-in account of a channel is read, one after the
  other, as a section of its own: the `default` account under the plain label, any other
  as `Slack (learningsystems)`. A channel module that keeps its accounts itself defines
  `accounts() -> list[str]`, the names of the accounts that hold a credential (Slack:
  its workspaces), and each is read with `agent_cls(account)`; when `accounts()` names
  none, the module is read once with `agent_cls()`. A module without `accounts()` is
  read with `agent_cls()` once for its `default` account and once for each of its named
  accounts (`channel_accounts.py`), each read bound to its account.
  An account that returns the same messages as an earlier one (one sign-in stored under
  two names) is left out, so no message is listed twice. At the deadline (60 seconds for
  all channels, `READ_TIMEOUT_SECONDS`), the accounts read so far are kept and the one
  still being read is reported as timed out under its own label.

## Authenticate by chatting

Auth tools are always present, so a fresh, unconfigured channel sets itself up in
conversation:

> Check my GitHub auth; if it's missing, sign me in and store the credential.

You do not have to type such a prompt yourself. The **Connectors** app
(opened inline in the right sidebar from **Apps**, under a **← Apps** back button;
window title **Connectors (legacy)**)
shows a grid of logo tiles, one per channel agent (a service that has no logo shows its
initials), under a status line that reads "N of M connected": connected services come
first, in their brand's colour; the others are greyed out, with a warning dot when the
state could not be checked; and the status line names the tile under the pointer or with
keyboard focus ("Slack: not connected. Click to add an account", "Slack: connected.
Click to manage its accounts", or "Slack: 2 accounts connected. Click to manage its
accounts"). The daemon probes the channels in a
short-lived subprocess (`python -m kiss.agents.third_party_agents.auth_status`; the
result is cached for 30 seconds).
Inside that subprocess every channel is probed concurrently with a 20-second deadline: a
channel still running when it expires is reported as unknown ("status check timed out"),
as is one whose agent cannot be built. Each entry carries `accounts: list[str]` listing
every connected account (`default` first when present, then named accounts in sorted
order). The subprocess itself has 45 seconds; if it fails or overruns, the daemon gets
no list at all and serves the last good result; with none yet, the app says "Could not
check the connectors. Press refresh to try again." An account enrolled in the Muse vault
counts as connected; a Google account also needs its sign-in record (`oauth.json` in
that account's folder), because a vault entry alone may be the leftover of an older
install. The probe makes no network call, so it does not ask Google whether the sign-in
is still accepted; `check_<service>_auth` does. Google Chat also counts as connected
when its local `service_account.json` loads, with or without a Google sign-in.

Clicking (or tapping) any tile — connected, unconnected, or unknown — opens an inline
accounts window (titled "Slack accounts" for Slack) in the Connectors grid under the
tile's row (Escape, its close button, or a second click on the tile closes it; only a
mouse names a tile on the status line by hovering, and a finger or a pen opens the
window with its first tap). The window lists a row for each connected account, followed
by any account a task launched from this page is currently connecting; with none yet,
it shows "No account is connected yet." (or "The accounts could not be checked (…).",
with the reason).

- **Add account**: opens an inline name field (`default` is filled in while the default
  account is not connected; the typed name is normalized to 1 to 32 lowercase letters,
  digits, and `_`, starting with a letter or digit) and starts a new chat that runs the
  connection task for that account (`workspace` passed for named accounts). While that
  task runs (up to 30 minutes or until the account appears connected), the tile pulses
  and the window shows "A task is connecting this account…". For a single-account
  connector (iMessage, WhatsApp, or any connector on an older daemon whose reply lists
  no accounts), **Add account** connects `default` right away without asking for a name,
  hides once `default` is connected, and shows a note explaining why only one account is
  supported.
- **Use for tasks / Stop channel**: for a gateway-capable service,
  each account without a gateway offers **Use for tasks**, which opens a new chat to set
  up an [always-on gateway](#schedules-and-always-on-gateways) on one of that account's
  chats: the agent asks which chat takes tasks and who may send them (only you unless
  you say otherwise; when the service cannot tell senders apart it says so and waits for
  your agreement), schedules the gateway every minute, and runs it once. From then on,
  the row says "takes tasks from …", the tile carries a small badge (green, or in the
  error colour if any account's last check failed, with the failure text shown on that
  account's row), and **Stop channel** removes that account's gateway job while keeping
  its sign-in.
- **Delete account**: each connected account row has a trash button that opens an inline
  **Delete** / **Cancel** confirmation. **Delete** removes that account's gateway jobs,
  then forgets its sign-in stored on this machine. The jobs removed, here and by
  **Stop channel**, are those whose command is at that moment a gateway tick of this
  connector and account; when the schedule store cannot be read, the action fails with
  that error and nothing is disconnected. The account at the
  service is not deleted; Matrix and Nextcloud Talk also try to revoke at the server what
  a browser sign-in obtained (an OAuth session, a Login Flow app password). For `default`
  the sign-in is forgotten by the connector's `clear_<service>_auth` tool, and the
  connector's folder stays. A named account is
  deleted whole: the tool clears its sign-in, then its folder goes with everything in it
  (the state of its gateways included), then its vault entry. A Slack workspace,
  `default` included, is removed by Slack's own `_remove_workspace` (its folder, its
  vault entry and the state of its gateways). When the tool refuses (WhatsApp's while a
  bridge it did not start is running, while its own bridge cannot be inspected or is
  still running 10 seconds after it was asked to stop, or when it cannot delete the
  bridge's store; Signal's when it cannot delete a named account's signal-cli store),
  the account is
  kept and the tool's answer is the error shown. While an action is running on an
  account, its buttons are disabled, the status line reports it (for example,
  "Disconnecting Slack (work)…"), and the refresh button turns; if it fails, the error is
  kept until the account is acted on again or a later reply finds it changed or gone, and
  the status line shows it in the error colour whenever it is not naming a tile (the one
  under the mouse or with the keyboard focus). If the connection to the daemon drops
  while an action is under way, the action is over for the page and the first reply
  after the reconnect repaints the window; an action whose button was pressed just as
  the connection was closing is sent once it is back.

Each channel's `check_<service>_auth` returns setup instructions when unconfigured,
and several channels go further with a guided sign-in. Three styles exist, and in
every one your secrets stay in your hands — the agent never types or asks for
your password or 2FA code. Everything else the agent does itself where it can.

The sign-in page or developer portal opens in **your own browser**, the one you are
signed in to everything with (`kiss.core.browser_handoff.open_for_user`). Each place is
tried in this order and the first that works is used:

1. **Your Chrome**, when the *KISS Sorcar Bridge* extension is connected there: you
   load it once, unpacked, from `~/kiss_chrome_extension`, and "Drive my Chrome" in
   Settings, on by default, has the daemon start its side of the bridge at boot. The
   agent then completes the page itself with
   `use_my_chrome`, a tool it holds only while the service is not signed in: it picks
   the account, presses Continue / Allow / Authorize, creates the API key in a
   developer portal and reads it back. It asks you for a secret that is yours
   alone (a password, a passkey, a one-time or 2FA code, a CAPTCHA), which you type on
   the page, which account or workspace to use when that is ambiguous, to press a
   control yourself when the same click had no effect twice, and before a step that
   costs money or changes your account beyond this connection. If you are signed in
   already, a connection is made without a question.
   The Chrome tab it works in is also shown as a Browser tab on every KISS surface, so
   you can follow it from another device (`kiss.agents.sorcar.chrome_mirror`). When
   Chrome detaches the extension's debugger with reason `target_closed` (which Chrome
   sends both when the tab closes and when it navigates to a browser-owned page no
   extension can debug), `chrome_mirror` wraps the reason in `tab_mirror.Taken`, so the
   mirror service keeps the Browser tab open and, while a surface shows it, tries to
   re-attach instead of closing it at once, closing the tab only if re-attaching finds
   it gone (`TabGoneError`). When Chrome refuses to attach because the tab holds a
   frame of another extension (`Cannot access a chrome-extension:// URL of different
   extension`, such as a password manager's pop-up), `chrome_mirror._in_plain_words`
   prepends a plain-language notice explaining that there is no live picture until that
   frame is gone, before Chrome's own message.
2. **A link in the chat**, when the daemon is watched only from a device that runs no
   daemon of its own (a phone, or a laptop on the web app through the tunnel) and the
   page is a web page whose sign-in does not end on a redirect to
   `http://localhost:PORT`. The daemon's default browser would open where nobody
   looks, so nothing is opened: the agent shows you the link with
   `ask_user_question`, you open it in the browser you are looking from, where you are
   signed in, and the agent polls for the result
   (`kiss.server.user_browser.UserBrowser.open`).
3. **Your default browser**, when somebody watches the daemon from its own machine,
   or nobody watches it. The agent cannot act there, so it
   tells you what to press and polls for the result. `$BROWSER` picks the browser; the
   step is skipped in Docker, on Linux without a display and with `KISS_HEADLESS=1`
   (`KISS_HEADLESS=0` keeps it in Docker and without a display).
4. The **Browser tab**, the browser the daemon streams to the web app, for what is
   left: a sign-in that does end on such a redirect, which only a browser on the
   daemon's machine can follow, or a local file such as a QR-code page, while the
   daemon is watched only from such a device; and any page when the default browser
   was skipped or could not be opened. The agent completes the page
   there as well, in front of you, with its own browser tools: its `go_to_url` of the
   page's URL puts it on that very tab (no second tab; the handoff itself reuses
   the loaded page without reloading it, though normal post-navigation handling
   may reopen the address if a Cloudflare block page persists and a new clearance
   arrives), it presses what it can and asks you only to type a secret into the tab, and
   it closes the tab with `show_browser(visible=False)` when the page confirms. No
   cookie moves between that browser and the agent's own, in either direction.
   Nobody sits at that browser's own window, so it starts without the two things
   that would raise a native dialog nobody could answer: WebAuthn is off
   (`web_stealth.disabled_blink_features`), so a page that wants a passkey or a
   security key offers its other sign-in methods, and on Linux a stand-in
   `xdg-settings` in `~/.kiss/browser-shims/` makes Chrome drop a link to a desktop
   app such as `slack://` instead of asking "Open xdg-open?"
   (`web_stealth.external_app_guard`). That question is tied to the tab and takes
   every click and key from the page until it is answered, which is what kept a Slack
   sign-in from completing there.

Code that calls a connector's sign-in tool with nobody there to sign in (a sync in the
background) runs it under `kiss.core.browser_handoff.no_pages()`. Inside that block
`open_for_user` answers `NOT_OPENED` (an empty string) without opening or recording the
page, so the same page opens as usual for whoever signs in next. The block covers the
calling context only: the calling thread and what runs with a copy of its context.

A page that no connector opens goes the same way. With the browser tools on, the agent
calls `open_in_user_browser(url)` for any other sign-in, consent or authorization page a
task comes upon (an OAuth consent page, a device-code page, the link that `gh auth login`
or `gcloud auth login` prints, a developer console where a token or API key is made)
rather than only handing you the link, and the tool answers as a connector's sign-in
does: where the page is and who completes it. The "Sign-in pages" rule of
`src/kiss/SYSTEM.md` has the agent give you the link as text only when that answer says
no browser could be opened; the answer itself also has the agent show the link after
opening the page in your default browser, in case no window appeared, and give it when
you say you cannot see the Browser tab. The tool takes an `http(s)` URL only.

"Your" browser is the one of the machine you sit at. When the chat tab is bound to a
registered machine (added with `/machine add`, picked in the top strip's machine
drop-down), the task runs there, and that machine's
daemon asks the daemon on your machine to open the page and to run the `use_my_chrome`
calls (`kiss.server.user_browser`); a sign-in that ends with a redirect to
`http://localhost:PORT` is forwarded back to the machine that waits for it. Without
a daemon (a command-line run) the page opens in the default browser of that machine
and the URL (plus the short code, where the provider uses one) is shown in the chat,
so you can finish by hand when no window appeared.

- **Connect-style browser sign-in** (GitHub, Microsoft Teams, Slack, Discord, Twitch,
  Nextcloud Talk, Matrix, Signal). `authenticate_<service>` starts the sign-in, opens
  the page as described above, and returns it together with instructions that say who
  completes it (the agent in your Chrome or in the Browser tab, else you) — for Signal, a
  QR code to scan like Signal Desktop, also opened as a black-on-white page, which you
  scan from your phone — while the agent polls in the
  background; `finish_<service>_auth` collects the credential (answering `pending`
  until the approval lands). One sign-in is pending per service and account:
  starting another for the same account cancels the earlier one. Sign-ins of two
  accounts of one service wait side by side on the loopback redirect port, each
  receiving the redirect that carries its `state` (`_device_auth.py`).
  WhatsApp has its own variant of this: `authenticate_whatsapp` clones and builds the
  whatsapp-mcp bridge (`rebuild=True` upgrades and rebuilds one whose log reports
  "Client outdated"), then
  `start_whatsapp_bridge` + `get_whatsapp_qr_code` open a pairing QR page that you
  scan from the phone, and `wait_for_whatsapp_pairing` waits for the scan. The
  bridge is set up, started, stopped and unpaired one step at a time under one lock
  (`_bridge_lifecycle`), across agents and processes, so of two starts the second
  finds the bridge of the first; a set-up that names another clone or port than the
  stored one is refused while the stored one's bridge runs (stop it first); a QR code
  is taken from the bridge's log only while that bridge still runs (otherwise the
  tool says to start the bridge again).
  GitHub, Microsoft Teams, Slack and Discord sign in through *public* OAuth apps
  (device flow for GitHub and Teams, PKCE with the fixed loopback redirect
  `http://localhost:53682/callback` for Slack and Discord): no client secret exists,
  you sign in and click Allow. `_oauth_apps.py` is where the KISS-owned apps' client
  IDs are embedded; in this checkout those entries are still empty, so
  `authenticate_<service>` answers with the `KISS_<PROVIDER>_CLIENT_ID` variable to
  set; that variable overrides an embedded ID as well, for example with an app you
  registered yourself (the module docstring lists the settings such an app needs). Microsoft Teams additionally requires
  Muse-auth: its delegated token pair must live in the vault for the daemon to
  refresh it, so with `KISS_MUSE_AUTH=0` the Teams sign-in refuses. A
  Slack or Discord sign-in yields a *user* token: Slack acts as you (its posts appear
  under your name, and in channel mode it answers other people, not messages you
  wrote yourself), and Discord can list your servers and post to the one channel you
  pick at sign-in (its message reading and channel mode still need a bot token, which
  Discord issues only to the app owner). A Discord sign-in that finishes after the
  account was cleared or signed in again meanwhile is not stored
  (`finish_discord_auth` reports "the Discord sign-in was cleared or replaced
  meanwhile"), and a bot token is checked with Discord before it replaces the stored
  sign-in, so a rejected one changes nothing. Twitch still needs an OAuth app of your
  own; calling `authenticate_twitch` with an empty client ID opens its
  app-registration page.
- **MCP servers with OAuth** (Notion, Linear, Asana, Zoom and any remote MCP server).
  Sorcar's `connect_mcp_server(name)` tool (or `python -m kiss.agents.sorcar.mcp_oauth
  <name>`) runs the MCP authorization flow directly against the server: the client
  registers itself (CIMD or dynamic registration), the page opens as described above
  (the agent clicks Allow in your Chrome or in the Browser tab, else you sign in and
  click it), and the tokens land in `~/.kiss/mcp_auth/<server>.<digest>.json`
  (one file per server name and URL, the file naming its URL), where later runs refresh
  them. The command-line form says where the page went: `Sign in and click Allow in the
  Browser tab that just opened.`, or that the page has opened in your browser, with the
  URL to open if no window appeared, and it asks you to open the URL yourself only when
  no browser could be opened. The flow
  waits up to ten minutes for you to click Allow (`_LOGIN_TIMEOUT`; the whole
  flow, handshake included, is bounded by that plus the minute of
  `CONNECT_TIMEOUT`) and then fails with `sign-in was not completed`; a flow that
  times out, is cancelled or fails closes its loopback callback server at once, so
  a browser connection still hanging on the port cannot hold the result back until
  its own socket timeout runs out.
  Zoom's authorization server accepts only pre-registered apps: set
  `KISS_MCP_ZOOM_CLIENT_ID` / `KISS_MCP_ZOOM_CLIENT_SECRET` from an app that lists
  `http://localhost:53683/callback` as redirect URI.
- **Google sign-in** (Gmail, Google Calendar, Docs, Drive, Sheets and Chat).
  The six Google agents sign in to Google directly and call Google's API hosts from
  your machine; no broker holds a token or sees a request (`_google_oauth.py`).
  Google issues tokens only to an OAuth client of a Google Cloud project, and KISS
  ships no verified Google app, so one free client of type "Desktop app" that you own
  serves all six agents. With none configured, `authenticate_<service>` answers
  `client_required` with the steps and opens
  https://console.cloud.google.com/auth/overview/personal, Google's one-page setup
  for a single-account app (no "unverified app" screen and no seven-day token expiry,
  but the client works only for the Google account that created it): in your Chrome
  or in the Browser tab the agent creates the client there, enables the six APIs and
  reads the client ID and secret back; elsewhere you do, and paste the two values. They are
  passed once as `authenticate_<service>(client_id=..., client_secret=...)` and saved
  in `google/oauth_client.json` (0600); `KISS_GOOGLE_CLIENT_ID` and
  `KISS_GOOGLE_CLIENT_SECRET` supply a client from the environment when none is saved. (Google's
  token endpoint demands a Desktop client's secret even with PKCE, and Google does
  not treat it as confidential.) A "Desktop app" client downloaded for an earlier
  KISS version (`credentials.json` in a Google agent's folder or in `google/`) is
  saved as that client on the first `authenticate_<service>` that is given no client,
  or `clear_<service>_auth` of the `default` account, when no other is configured, so
  nobody creates a second one.
  With a client in place, `authenticate_<service>` starts the authorization-code flow
  with PKCE on the loopback redirect `http://localhost:53682/callback`, asks only for
  the scopes that service's tools need, and opens Google's consent page as described
  above; the account is picked and Allow is clicked there (by the agent in your Chrome
  or in the Browser tab, else by you), and `finish_<service>_auth` stores the token
  pair (answering `pending`
  until the approval lands, and refusing a grant with a permission unticked). Each
  service has its own pair: in the Muse vault when Muse-auth is on, where the daemon
  refreshes it and the agent process holds only a surrogate, otherwise in
  `<service>/oauth.json` (0600), refreshed by the agent. A pair stored in the file
  moves into the vault the first time the service is used with Muse-auth on; after
  switching Muse-auth off, sign in again. A named account of a service has a pair of
  its own (`<service>/accounts/<account>/oauth.json`, vault entry
  `<service>-<account>`); the OAuth client is one for every account.
  `clear_<service>_auth` forgets that one service on this machine (the state and lock
  file of a named account's gateway stay in its folder until the account is deleted)
  and revokes nothing at Google, where one revocation would cancel that Google
  account's whole grant to the client's Cloud project (its sign-ins to the other five
  services and on your other machines too, though no other Google account's); you
  remove the access itself at https://myaccount.google.com/permissions.
  Once a sign-in is stored, `check_<service>_auth` asks whether Google still accepts
  it (`_google_oauth.connection_status`; an access token good for at least another
  minute answers without a round trip): `ACTIVE` answers "connected", and so does a check that could
  not be made (`UNKNOWN`); `EXPIRED` (Google refused the refresh token) instead tells
  the agent to run `authenticate_<service>` and `finish_<service>_auth` again before
  touching any other tool, so an expired sign-in is not worked against for several
  steps. The same status is exposed as a module-level `connection_status()` in each of
  the six `*_sea.py` modules, which the cron scheduler calls before a scheduled prompt
  job that names the service (see [Schedules](#schedules-and-always-on-gateways)).
  Google Chat has two conditions of Google's own: the Chat API serves Google Workspace
  accounts only, and sending or changing anything needs a Chat app (name, avatar URL,
  description) configured in the client's Cloud project; reading does not. A
  `post_message`, `update_message`, `delete_message` or `create_space` that Chat
  refuses because that app is missing (`Google Chat app not found`) opens the app's
  configuration page,
  https://console.cloud.google.com/apis/api/chat.googleapis.com/hangouts-chat, as
  described above, and its answer carries `instructions` beside the error: configure
  the app there, then repeat the call. Google Chat
  can instead act as a Chat bot via
  `authenticate_googlechat_service_account(service_account_json_path="")`, which reads a
  service-account JSON key file (copying it to `service_account.json` in the account's
  `googlechat/` folder, or using the key stored there when the path is empty).
- **Portal hand-off with token paste-back** (the API-key channels such as Brave,
  Notion's REST agent, Firecrawl, Twilio, LINE, Feishu, QQ, Weixin, Zalo, Telegram;
  Overleaf, which has no OAuth or public API, is the same flow with the
  `overleaf_session2` browser cookie pasted back instead of a token).
  `check_<service>_auth` of a service that is not configured opens the provider's
  developer portal as described above (for Telegram the @BotFather chat, for Overleaf
  its login page). In your Chrome or in the Browser tab the agent creates the key there and
  reads it back; elsewhere it tells you the steps, and you create the key and paste
  it back. The agent never drives the portal in its own headless
  browser, where you are signed in to nothing. Overleaf's Git bridge needs a token of
  its own: an `overleaf_git_clone` or `overleaf_git_sync` called without one answers
  `git_token not configured` and opens https://www.overleaf.com/user/settings the same
  way, where the Git authentication token is created (Git integration section, a
  premium feature) and then passed to
  `authenticate_overleaf(session_cookie=..., git_token=...)`.
  `OverleafChannelBackend._git` passes that token through `GIT_CONFIG_*` environment
  variables (never `.git/config`, the remote URL, or process arguments) in its own
  process group with a 300 s timeout.

Do interactive auth from a chat surface — the agent may need to ask you questions,
and the chat panel is where you answer them.

One caveat: backend tools are snapshotted when a session starts, so a session that
started signed out and stores a fresh token cannot call the backend tools itself. Send the real work as
your **next** prompt:

> List my open pull requests and write them to ./prs.md.

## Credential isolation (Muse auth)

On Linux, credentials for the 24 Muse-supported services are isolated by default behind
a Meta-Muse-style security boundary implemented in the `muse_auth/` package: legacy
tokens auto-migrate into a vault owned by a local auth daemon on first use (a one-time
hand-off of the real credential through the agent process), after which ordinary
boundary-routed requests carry only opaque surrogate tokens that the daemon swaps for
the real ones at the network edge, and every boundary-routed request is checked against
the service's host allowlist (one deliberate exception: bodyless GET/HEAD redirect hops
are followed after stripping credentials, even off-allowlist), classified read vs.
write, and checked against an allow/deny/ask policy. Reads are allowed by default;
writes ask for a grant. Slack's `users.conversations` counts as a read, so the recent-messages reader works on a
workspace that has no write grant. Every account has a vault entry of its own: the
`default` account's service is `<service>`, a named account's is `<service>-<account>`
(`telegram-work`; `channel_accounts.service`, through which the vault client maps each
call to the account in use), and a named Slack workspace's is `slack-<slug>-<hash>`
(its `default` keeps `slack`). Such a
name takes the hosts, token endpoints and read/write rules of its `<service>`
(`service_root`). Protocol v13 (`PROTOCOL_VERSION = 13` in `muse_auth/_common.py`; a
running daemon of an older protocol is restarted) adds pinned grants:
`client.grant(..., pinned=True)` issues a grant tied to its ID (for `once` grants, an
optional positive `ttl` also expires the grant while it waits), `client.approving(grant_id,
action)` attaches `grant_id` and `grant_action` to thread-local `http_request` calls so
only requests carrying that ID consume the pinned grant (unpinned requests ignore pinned
grants), and `client.revoke(service, action="", grant_id=...)` removes a single grant
without disturbing other grants of the service. Protocol v12 added the `deadline` of a
request, after which the daemon sends nothing for it and shuts down the connections it
has open to the service for the request, whatever they are in the middle of (TLS setup,
the response head, a redirect's body), so a server that sends its answer a byte at a time
cannot hold the request past it (`muse_auth/bounded_http.py`). Protocol v11 added the
optional `generation`
argument of `clear_credentials`: given one, the entry is removed only while it is still
of that generation. Disconnecting a `default` account whose tool left the entry
(Muse-auth off) passes the generation read before the tool ran, so the vault entry of a
sign-in saved since is not removed (the files the tool deletes are not protected this
way); deleting a named account passes none and removes whatever entry is there.
The audit log records the Sentinel's allow/deny/ask decisions —
not whether the network call afterwards succeeded.

Covered services: `slack`, `github`, `notion`, `discord`, `homeassistant`, `firecrawl`, `brave_search`, `ntfy`, `govee`,
`line`, `mattermost`, `msteams`, `nextcloud`, `synology`, `telegram`, `twitch`, `zalo`,
`bluebubbles`, and the six Google services (`gmail`, `google_calendar`, `google_drive`,
`google_docs`, `google_sheets`, `googlechat`): the 24 entries of `SERVICE_HOSTS` in
`muse_auth/_common.py`. Other channels keep their legacy direct-credential path. A named
account of a covered service keeps its vault entry under `<service>-<account>`, a named
Slack workspace under `slack-<slug>-<hash>` (the `default` account keeps `<service>`).
A Google vault entry counts only together
with the sign-in record its agent wrote (`oauth.json` in that account's folder): an
entry an older version left without one is ignored by the agent and the Connectors app
and signs no request. A Google agent's `clear_<service>_auth` removes that account's
vault entry whether Muse-auth is on or off in the process that clears. The other
connectors' tools remove it only with Muse-auth on, and the Connectors app's
**Delete** then removes the entry the tool left.

The boundary is managed with `python -m kiss.agents.third_party_agents.muse_auth`
(verbs: `status`, `import SERVICE`, `grant SERVICE read|write`,
`revoke SERVICE`, `export SERVICE`, `clear SERVICE`, `audit`, `daemon`, `stop`) —
you can run it yourself or simply ask Sorcar to do it (`audit` prints the last 20
records, `--tail N` another number; `stop` waits up to 10 seconds for the daemon to
be gone and otherwise exits 1 with "the daemon did not stop"):

> Show me the recent Muse auth audit records.

> Grant the github service a single-use write permission.

Every covered service enrolls itself when its legacy credential auto-migrates on first use — and the
Connect-style browser sign-ins for GitHub, Twitch, Microsoft Teams, Slack, Discord and
the six Google agents store their grant straight into the vault while Muse-auth is
enabled (with `KISS_MUSE_AUTH=0`, GitHub, Slack, Discord and the Google agents fall
back to their credential files and Teams refuses to sign in): as a refresh-token
credential the daemon renews itself when the grant includes a refresh token (Teams
and the Google agents reject a grant without one; GitHub OAuth apps issue one only with expiring tokens enabled), otherwise as a
plain bearer token (a Discord bot token is stored as the `Authorization: Bot …`
header). A token or password you paste (a Discord bot token, LINE, Mattermost,
Zalo, BlueBubbles, Nextcloud) is checked with one direct read against the service
before anything is stored (`probe_credential`, a strict `/room` read for Nextcloud; a
rejected one leaves the previous
enrollment, `config.json` and the live client untouched), and the accepted credential
is then stored together with its non-secret `config.json` metadata (server URL,
login, client id, `auth_mode`) as one enrollment under the connector's config lock
(`enroll_credential`, also used by the GitHub, Microsoft Teams, Twitch and Discord
sign-ins, by the keys and tokens pasted for Brave, Notion, Home Assistant, ntfy and
Synology Chat, and by
`authenticate_firecrawl`, which enrolls the pasted API key together with its
self-hosted `base_url` so the key and the host it is bound to never disagree): a failed
metadata write leaves the vault untouched, and a store that did not land puts the
previous file back — the daemon's `generation` op (protocol v8; every store issues a
new nonce, a token refresh keeps it) tells whether it landed even when the reply
was lost (a daemon that cannot be asked counts as not landed) — so the metadata and
the credential never disagree. A clear is the same step with nothing to store
(`clear_enrollment`): `config.json` and the vault entry go under one hold of that
lock, a clear that fails at either step leaves the sign-in whole, and the daemon is
told the generation the clear read, so a sign-in stored after it stays. A token
refresh waits for the provider without holding the vault, one refresh per entry at
a time, and its result is stored only while the entry is still the one that was
refreshed: a sign-in or clear that came meanwhile is not overwritten. Each lookup of
a token (one `resolve_token` call in `muse_auth/vault.py`) has a budget of 60 seconds
(`REFRESH_SECONDS`) for the wait for a refresh that is under way and its own exchange
with the token endpoint together, however slowly the endpoint answers. A request
looks its token up before it is sent and again for each redirect hop that is
authorized to carry the credential, with a new budget every time. When the budget of
the first lookup runs out, the request fails with "credential resolution failed: the
'<service>' token was not refreshed within 60s" or a timeout of the token exchange. A
lookup that fails on a redirect hop, a timeout included, is reported as a denial
instead: "the '<service>' credential changed mid-request; re-connect the agent
backend and retry". If the request's own timeout (120 seconds when its caller names
none) has run out by the end of that lookup, the daemon reports a timeout instead of
the denial ("network boundary request failed: ...").
The daemon starts on demand, and only for a request: a channel agent wires
its vault-backed client on the first request it serves (under a per-agent lock, so
concurrent first requests share one client), not when it is built for its tool list,
and the enrollment probes (`vault_has_credentials`, which an agent calls to decide
whether to expose its backend tools, and `enrolled_services`, behind `auth_status`
and the Connectors app) read the vault directory on disk, so `sea lint`,
a tool-list build or a status probe never launches a daemon; agents that find none
serialize the start behind `~/.kiss/muse_auth/spawn.lock`, so concurrent agents
never race to launch two, and a running daemon exits on its own as soon as its
`~/.kiss/muse_auth` state directory is deleted (a temporary home torn down), so it
never re-creates a removed directory from its periodic sweep of stale pending files.
`grant SERVICE write` defaults to a single-use grant (`--scope once`); use `--scope ttl --ttl 3600`,
`--scope session`, or `--scope perpetual` for a standing one. Opt out with a line `KISS_MUSE_AUTH=0` added to `~/.kiss/api_keys.env`, which the daemon reads with the sealed keys and seals with them at its next start.

## Agent catalog

The **Name in prompts** column is the canonical channel name; say it (or any spacing /
casing variant) in your prompt to target the channel. Config paths are relative to
`~/.kiss/third_party_agents/` (override the root with `$KISS_HOME`, resolved on every
call). Each path in the table is for the `default` account; named accounts live under
`<connector>/accounts/<account>/` with the same filenames (Slack keeps its layout
`slack/<workspace>/token.json`). iMessage, WhatsApp, and the Govee CLI support only the
`default` account. Token locations name the legacy
(non-Muse) files: on Linux with Muse enabled, the secret moves into the vault on first
use and is removed from the legacy file, which keeps its other settings (a server URL,
a mode marker) and is deleted when it held nothing else. A secret that only verifies
inbound events never leaves the machine and stays in the file (LINE's channel secret,
Zalo's OA secret key), and Discord's webhook URL, which embeds a token of its own, is
kept in `discord/webhook/config.json`. "Gateway" marks the modules with `_make_backend()`
— they can carry inbound prompts and receive scheduled deliveries. Tool names are the
exact callables the dispatched session sees, i.e. what your prompts can make the
channel do; every agent also gets its auth tools (`check_<service>_auth`,
`authenticate_<service>`, `clear_<service>_auth`, plus the service-specific sign-in
helpers noted below, such as `finish_<service>_auth` and the browser-setup tools).

A tool that returns its result through `dump_bounded` (`_channel_agent_utils.py`; 27
of the 44 agents use it, for listings, searches and message histories above all)
returns one complete JSON document of at most 8,000 characters (16,000 for
`firecrawl_scrape` and `firecrawl_get_crawl_status`). A longer result is shortened
value by value, never in the middle of a token (the longest string or list first; the
`id` of a record is never cut), and says `"truncated": true`; one that is still too
long with all of that cut (an `id` or a continuation takes the room) is the error
`The result does not fit in <limit> characters.` instead. A page that lost items comes
back without its continuation (`next_page_token`, `page_token`, `next_cursor`), which
would skip them: ask for that page again with a smaller limit. Google Calendar's event
listing and Google Drive's file search do so themselves, fetching a page that would
not fit again with as many items as fit, so it keeps its continuation (`fitting`). The
tools of the other 17 agents do not pass through it: iMessage's `list_messages`, for
one, returns every message text whole.

### Messaging and device channels (32)

| Agent | Name in prompts | Gateway | Auth / config | Backend tools |
| --- | --- | --- | --- | --- |
| BlueBubbles (iMessage via a Mac server) | `bluebubbles` | yes | server URL + password, `bluebubbles/config.json` | `list_chats`, `get_chat`, `get_chat_messages`, `post_message`, `get_server_info`, `mark_chat_read` |
| DingTalk group robots | `dingtalk` | yes | robot webhook (+ optional `secret`, `outgoing_token`), `dingtalk/config.json` | `post_message`, `post_markdown` |
| Discord | `discord` | yes | click-Allow sign-in through the KISS Discord app (`authenticate_discord`, `finish_discord_auth`; user token + one webhook channel), or `authenticate_discord(bot_token=...)` for bot-only features, `discord/config.json` | `list_guilds`, `list_channels`, `get_channel`, `get_channel_messages`, `post_message`, `edit_message`, `delete_message`, `add_reaction`, `create_thread`, `list_guild_members`, `create_invite` |
| Email (any IMAP/SMTP mailbox) | `email` | yes | IMAP host + SMTP host + address + app-password, `email/config.json` | `send_email`, `list_unread_emails`, `read_email`, `mark_email_read` |
| Feishu / Lark | `feishu` | yes | `app_id` + `app_secret`, `feishu/config.json` | `send_text_message`, `reply_message`, `delete_message`, `list_messages`, `list_chats`, `get_chat`, `get_user_info` |
| Gmail | `gmail` | no | Google sign-in (`authenticate_gmail`, `finish_gmail_auth`), sign-in record in `gmail/` | `get_profile`, `list_messages`, `get_message` (`format="raw"` returns the RFC 2822 source as text under `raw`), `send_email`, `reply_to_message` (`draft_only=True` saves the reply as an in-thread draft instead of sending it), `create_draft` (given a `thread_id` it becomes an in-thread reply draft, with the recipient, subject and `In-Reply-To`/`References` headers resolved from the thread's newest message when omitted), `trash_message`, `untrash_message`, `modify_labels`, `list_labels`, `create_label`, `get_attachment` (the whole attachment as base64url data, or an error when it is larger than 5,925 bytes), `get_thread` |
| Google Chat | `googlechat` | yes | service account (`authenticate_googlechat_service_account`) or Google sign-in with a Workspace account (`authenticate_googlechat`, `finish_googlechat_auth`), `googlechat/` | `list_spaces`, `get_space`, `list_members`, `list_messages`, `get_message`, `post_message`, `update_message`, `delete_message`, `create_space` |
| Home Assistant | `homeassistant` | no | `base_url` + long-lived token, `homeassistant/config.json` | `ha_get_states`, `ha_call_service`, `ha_list_services`, `ha_get_history`, `ha_render_template`, `ha_fire_event` |
| iMessage (macOS AppleScript) | `imessage` | no | local Messages app, `imessage/config.json` | `send_imessage`, `send_attachment`, `list_conversations`, `list_messages` |
| IRC | `irc` | yes | server/nick (+ NickServ), `irc/config.json` | `connect_irc`, `join_irc_channel`, `leave_channel`, `post_message`, `send_notice`, `set_topic`, `kick_user`, `identify_nickserv` |
| LINE | `line` | yes | channel access token, plus the channel secret for the gateway (webhook events are verified with it; without one the gateway does not start), `line/config.json` | `push_text_message`, `reply_message`, `get_profile`, `get_quota`, `leave_group`, `push_image_message` |
| Matrix | `matrix` | yes | browser sign-in via the homeserver's OAuth 2.0 device grant (`authenticate_matrix(homeserver_url)`, `finish_matrix_auth`; matrix.org and other MAS-backed servers; the agent renews the short-lived token itself) or a hand-supplied access token (matrix-nio), `matrix/config.json` | `list_rooms`, `join_room`, `leave_room`, `send_text_message`, `send_notice`, `get_room_members`, `invite_user`, `kick_user`, `create_room`, `get_profile`, `refresh_if_needed` (renews an OAuth-issued token) |
| Mattermost | `mattermost` | yes | server URL + personal access token, `mattermost/config.json` | `list_teams`, `list_channels`, `get_channel`, `list_channel_posts`, `create_post`, `delete_post`, `get_user`, `list_users`, `create_direct_message_channel`, `add_reaction` |
| Microsoft Teams | `msteams` | yes | browser sign-in via the Entra device code flow through the KISS multi-tenant app (`authenticate_msteams()`, optional `tenant_id`; `finish_msteams_auth`; delegated token refreshed by the Muse daemon, so Muse-auth must be enabled), `msteams/config.json` | `list_teams`, `get_team`, `list_channels`, `list_channel_messages`, `post_channel_message`, `reply_to_message`, `list_chats`, `post_chat_message`, `list_team_members` |
| Nextcloud Talk | `nextcloud` | yes | browser sign-in via Login Flow v2 (`authenticate_nextcloud(url)`, `finish_nextcloud_auth`; app password issued by the server) or username + app password, `nextcloud/config.json` | `list_rooms`, `get_room`, `create_room`, `list_participants`, `list_messages`, `post_message`, `set_room_name`, `delete_message`, `revoke_app_password` |
| Nostr | `nostr` | no | private key, optional relays (default `wss://relay.damus.io`; an explicitly empty relay list is refused, and publishing with none configured fails; pynostr), `nostr/config.json` | `publish_note`, `publish_reply`, `send_dm`, `get_profile`, `set_profile`, `list_relays`, `add_relay`, `remove_relay` |
| ntfy pub-sub | `ntfy` | yes | `topic` (+ optional `server`, `token`), `ntfy/config.json` | `publish_notification`, `poll_topic` |
| Phone control (Android companion app) | `phone` | yes | device IP + optional port/API key of the companion REST app, `phone/config.json` | `send_sms`, `make_call`, `end_call`, `list_sms_conversations`, `get_sms_messages`, `get_call_log`, `get_device_info`, `list_notifications`, `dismiss_notification`, `send_notification_reply` |
| QQ bot platform | `qq` | yes | app id/secret (Ed25519 webhook), `qq/config.json` | `send_group_message`, `send_c2c_message` |
| Signal (signal-cli) | `signal` | yes | link like Signal Desktop: `authenticate_signal()` runs `signal-cli link` and shows a QR code to scan from the phone, `finish_signal_auth` records the account; or an already registered signal-cli number, `signal/config.json` | `send_signal_message`, `receive_messages` (signal-cli prints straight into a file under `signal/received/`, one message per line, so what it printed is kept when it is stopped at the deadline or by a Stop of the call, when a byte is not UTF-8 and when a line is not JSON; every result with a message names that file and shows as many of its lines as fit in one result; the tool never deletes a file that holds a message, so delete the files in `signal/received/` that are no longer needed), `send_attachment`, `list_contacts` (each contact's `number`, saved `name`, `profile_name` and `username`), `update_contact` (saves or renames a contact, so it can be messaged by that name), `list_groups`, `create_group` (a group with the account's owner in it; returns its `group_id`). A recipient (and a gateway's `--channel`) may be a phone number, a group id (sent with `-g`) or the account's own number (Note to Self); since the gateway runs on a device linked to the owner's account, the owner's own messages from their phone in that group or Note to Self count as the owner's (allow-list `--allow-users` with the owner's number). A gateway's `receive` prints into a file `signal/received/gateway-*.jsonl` as well, read once signal-cli has ended or has been stopped at its 30 s deadline, so a stop loses no message that signal-cli had printed; the file is deleted, when it can be, once all its lines have been handed to the gateway as printed and the messages the gateway keeps are written to the account's `inbox.json` (a poll with no chat or no gateway state deletes it as it returns its messages); one that is still there is never read again. It may hold what was not handed on as printed (a line that is not JSON or not UTF-8, a tick that was interrupted or killed before its messages were in the inbox), but its presence alone does not show that: a file that could not be deleted, or a tick interrupted after the inbox was written and before the file was deleted, leaves one whose messages were all handed on |
| SimpleX Chat | `simplex` | yes | local `simplex-chat -p 5225` WebSocket, `simplex/config.json` | `send_simplex_message`, `list_simplex_contacts`, `get_simplex_address` |
| Slack | `slack` | yes | click-Allow sign-in through the KISS Slack app with PKCE (`authenticate_slack`, `finish_slack_auth`; rotating user token, refreshed by the Muse daemon or, with Muse off, by the agent itself); one credential set per workspace | `list_channels`, `read_messages`, `read_thread`, `post_message`, `update_message`, `delete_message`, `list_users`, `get_user_info`, `create_channel`, `invite_to_channel`, `add_reaction`, `search_messages`, `set_channel_topic`, `upload_file`, `get_channel_info` |
| SMS / voice (Twilio) | `sms` | yes | account SID + auth token + from number, `sms/config.json` | `send_sms`, `send_mms`, `list_messages` (at most 1,000 a page; `page_token` takes the `next_page_token` of the previous result), `get_message`, `list_phone_numbers`, `get_account_info`, `send_whatsapp_message`, `create_call`, `list_calls`, `get_call`, `cancel_message` |
| Synology Chat | `synology` | yes | incoming/outgoing webhooks, `synology/config.json` | `post_message`, `send_file_message` |
| Telegram | `telegram` | yes | @BotFather bot token, `telegram/config.json` | `send_text`, `send_photo`, `send_document`, `edit_message_text`, `delete_message`, `pin_message`, `unpin_message`, `get_chat`, `get_chat_members_count`, `get_chat_member`, `ban_chat_member`, `unban_chat_member`, `get_updates`, `send_poll`, `forward_message` |
| Tlon / Urbit | `tlon` | no | Eyre HTTP server + code, `tlon/config.json` | `list_groups`, `list_channels`, `get_messages`, `post_message`, `get_profile`, `poke`, `scry` |
| Twitch | `twitch` | no | browser sign-in via the device code grant (`authenticate_twitch(client_id)`, `finish_twitch_auth`; rotating refresh token kept by the Muse daemon) or client ID + OAuth access token (all calls, chat included, via Helix), `twitch/config.json` | `get_stream_info`, `get_channel_info`, `get_user_info`, `get_chatters`, `send_chat_message`, `ban_user`, `search_channels`, `get_clips`, `create_clip` |
| Webhook routes (inbound HMAC webhooks) | `webhook` | yes | listener `port` (routes added via `add_webhook_route`), `webhook/config.json` | `add_webhook_route`, `remove_webhook_route`, `list_webhook_routes` |
| WeCom group robots | `wecom` | no | robot webhook, `wecom/config.json` | `post_message`, `post_markdown` |
| Weixin / WeChat Official Accounts | `weixin` | yes | app id/secret, optional callback token (enables callback verification), `weixin/config.json` | `send_text_message`, `get_user_info` |
| WhatsApp (personal, QR-paired bridge) | `whatsapp` | yes | whatsapp-mcp Go bridge (auth tools also: `start_whatsapp_bridge`, `get_whatsapp_qr_code`, `wait_for_whatsapp_pairing`, `stop_whatsapp_bridge`), `whatsapp/` | `search_whatsapp_contacts`, `list_whatsapp_chats`, `get_whatsapp_chat`, `get_whatsapp_direct_chat_by_contact`, `get_whatsapp_contact_chats`, `get_whatsapp_last_interaction`, `list_whatsapp_messages`, `get_whatsapp_message_context`, `send_whatsapp_message`, `send_whatsapp_file`, `send_whatsapp_audio_message`, `download_whatsapp_media` |
| Zalo Official Account | `zalo` | yes | OA access token, plus the OA secret key for the gateway (webhook events are verified with it; without one the gateway does not start), `zalo/config.json` | `send_text_message`, `send_image_message`, `get_follower_profile`, `get_followers`, `get_oa_info`, `get_recent_messages`, `get_conversation`, `upload_image` |

Platform notes: BlueBubbles and iMessage are macOS-only (BlueBubbles needs a Mac running
the BlueBubbles server; iMessage sends through the local Messages app via `osascript`
and reads history, which the app's AppleScript dictionary does not expose, from
`~/Library/Messages/chat.db`, opened read-only: `list_conversations` and
`list_messages(chat_id, since, limit)` need Full Disk Access for the app that runs the
agent, and a failed read of the database says where to grant it;
`imessage/chat_db.py`). The
email agent drops automated mail (no-reply senders, `Auto-Submitted`, `Precedence:
bulk/junk/list`, `List-Id` mailing-list mail) from the gateway loop so it only answers
real people. The webhook
agent verifies GitHub (`X-Hub-Signature-256`) or generic timestamped HMAC signatures,
caps bodies at 1 MB, suppresses duplicate deliveries, rate-limits to 60 events per
route per minute, and can either queue events as agent tasks or push them straight
through another channel's backend (`deliver_module` routes). A queued route answers
200 once the event is in the account's inbox and 503 when it could not be kept; a
`deliver_module` route answers 202 once the other backend has taken the event and 502
when it has not. A delivery ID (`X-GitHub-Delivery` or `X-Kiss-Delivery`) counts as
seen only once its event was handled, so the retry of a failed delivery is taken
again, and a retry that arrives while the first attempt is still being handled waits
up to 30 seconds for its outcome (200 when it succeeded, 503 otherwise). The seen IDs
are the last 256, held in the memory of the running listener: a repeat of a handled
delivery is answered 200 and dropped there, while one sent to a later tick's
listener, or after 256 newer deliveries, is handled as a new event. Synology Chat's webhook
token moves from the webhook URL into the Muse vault on first use and is scrubbed from
`synology/config.json`, which keeps a `muse` marker; a marked config whose vault entry
has since gone (after `muse_auth clear synology`) does not fall back to sending without
the token: the first request fails with "Synology webhook token missing from the Muse
vault; reauthentication required (authenticate_synology with the webhook URL including
its token)." until you run `authenticate_synology` again with the full webhook URL.
Microsoft Teams' `list_*` tools report a Graph error as `{"ok": false, "error": ...}`
instead of an empty list, and `poll_messages` skips Graph system events
(`messageType != "message"`) and tolerates null `from`/`user` fields on app-posted
messages. The LINE and Zalo gateways verify every webhook request before they take an
event from it: LINE's `X-Line-Signature` must be the Base64 HMAC-SHA256 of the raw body
under the `channel_secret`, and Zalo's `X-ZEvent-Signature` must be the hex SHA-256 of
the event's `app_id`, the raw body, the event's `timestamp` and the `oa_secret_key`,
with or without Zalo's `mac=` prefix. The secret is read from `config.json` for each
request, a request without a valid signature is answered `401` and none of its events
is queued, and `connect()` refuses to start a gateway that has no stored secret.
`authenticate_zalo(access_token, oa_id="", oa_secret_key="", app_id="")` keeps the
stored `oa_id` and `app_id` where one is left empty, and keeps the stored
`oa_secret_key` for an empty one only while the OA ID and the app ID are unchanged:
changing either ID without a new key blocks incoming webhook events until a key is
given. Every embedded listener (the eight callback adapters and the OpenAI-compatible
server below) drops a connection whose peer stays silent for 60 seconds in a read or
a write, and LINE, QQ and the OpenAI-compatible server give a sender 30 seconds in
all to send one request. None of them handles a body that ends before the length it
announced: a request that got as far as its body is answered 400 (a wrong bearer
token or an unknown route is refused before that). A valid `Content-Length` is one
to ten decimal digits for all of them. Synology Chat's listener answers a call
without one 400 and a call above 1 MiB 413, before it reads any of the body. A
listener that is being stopped (a gateway tick that is ending, the OpenAI-compatible
server shutting down) is marked stopped, and every handler looks at the mark when
its read of a request's body ends: a request read before the mark is served to its
end, one read after it is not handled and is answered 503, for the sender to send it
again. On Linux and macOS the stop ends at once the reads of the connections whose
handlers had registered them by then; a connection whose handler had only just
started, and every connection on Windows, is read on within its usual timeouts and
answered 503 once the body is in.

### Service APIs (10)

| Agent | Name in prompts | Auth / config | Backend tools |
| --- | --- | --- | --- |
| Brave Search | `brave` | subscription token, `brave_search/config.json` | `brave_web_search`, `brave_news_search`, `brave_image_search`, `brave_video_search` |
| Firecrawl (scraping/crawling) | `firecrawl` | API key (+ optional self-hosted `base_url`), `firecrawl/config.json` | `firecrawl_scrape`, `firecrawl_map`, `firecrawl_search`, `firecrawl_start_crawl`, `firecrawl_get_crawl_status`, `firecrawl_cancel_crawl` |
| GitHub | `github` | browser sign-in via the OAuth device flow through the KISS GitHub app (`authenticate_github(read_only=...)`, finish with `finish_github_auth`; `$KISS_GITHUB_CLIENT_ID` substitutes another app), `github/config.json` | `gh_get_me`, `gh_search_repositories`, `gh_get_repository`, `gh_list_issues`, `gh_get_issue`, `gh_list_issue_comments`, `gh_search_issues`, `gh_search_code`, `gh_list_pull_requests`, `gh_get_pull_request`, `gh_get_pull_request_diff`, `gh_get_file_contents`, `gh_list_commits`, `gh_list_branches`, `gh_create_issue`, `gh_comment_on_issue`, `gh_update_issue`, `gh_create_pull_request`, `gh_merge_pull_request` |
| Google Calendar | `gcal` | Google sign-in quartet (`check_google_calendar_auth`, `authenticate_google_calendar`, `clear_google_calendar_auth`, `finish_google_calendar_auth`), `google_calendar/` | `gcal_list_calendars`, `gcal_list_events`, `gcal_get_event`, `gcal_create_event`, `gcal_update_event`, `gcal_delete_event`, `gcal_quick_add` |
| Google Docs | `gdocs` | Google sign-in quartet (as above, for `google_docs`), `google_docs/` | `gdocs_create_document`, `gdocs_read_document`, `gdocs_append_text`, `gdocs_replace_text`, `gdocs_insert_text`, `gdocs_batch_update`, `gdocs_list_documents` |
| Google Drive | `gdrive` | Google sign-in quartet (for `google_drive`), `google_drive/` | `gdrive_search_files`, `gdrive_get_file`, `gdrive_read_file`, `gdrive_download_file`, `gdrive_upload_file`, `gdrive_create_folder`, `gdrive_share_file`, `gdrive_move_file`, `gdrive_trash_file` |
| Google Sheets | `gsheets` | Google sign-in quartet (for `google_sheets`), `google_sheets/` | `gsheets_create_spreadsheet`, `gsheets_get_info`, `gsheets_get_values`, `gsheets_update_values`, `gsheets_append_values`, `gsheets_clear_values`, `gsheets_add_sheet`, `gsheets_batch_update`, `gsheets_list_spreadsheets` |
| Notion | `notion` | internal-integration token, `notion/config.json` | `notion_search`, `notion_get_page`, `notion_get_block_children`, `notion_append_paragraph`, `notion_append_blocks`, `notion_create_page`, `notion_update_page`, `notion_get_database`, `notion_query_database`, `notion_list_users`, `notion_create_comment`, `notion_get_comments` |
| Overleaf | `overleaf` | `overleaf_session2` browser session cookie (no OAuth or public API; sign in in your own browser and paste the cookie) + optional Git bridge token and Server Pro `host`, `overleaf/config.json` | `overleaf_whoami`, `overleaf_list_projects`, `overleaf_create_project`, `overleaf_upload_project_zip`, `overleaf_rename_project`, `overleaf_clone_project`, `overleaf_set_project_state`, `overleaf_update_project_settings`, `overleaf_download_project_zip`, `overleaf_list_files`, `overleaf_read_file`, `overleaf_download_file`, `overleaf_write_file`, `overleaf_upload_file`, `overleaf_create_folder`, `overleaf_rename_entity`, `overleaf_move_entity`, `overleaf_delete_entity`, `overleaf_compile`, `overleaf_download_pdf`, `overleaf_word_count`, `overleaf_clear_compile_cache`, `overleaf_list_members`, `overleaf_invite_collaborator`, `overleaf_set_collaborator_privileges`, `overleaf_remove_collaborator`, `overleaf_revoke_invite`, `overleaf_get_sharing_links`, `overleaf_leave_project`, `overleaf_transfer_ownership`, `overleaf_get_chat_messages`, `overleaf_send_chat_message`, `overleaf_list_tags`, `overleaf_create_tag`, `overleaf_edit_tag`, `overleaf_delete_tag`, `overleaf_tag_project`, `overleaf_get_history`, `overleaf_list_labels`, `overleaf_create_label`, `overleaf_delete_label`, `overleaf_get_diff`, `overleaf_download_version_zip`, `overleaf_restore_file`, `overleaf_revert_project`, `overleaf_list_notifications`, `overleaf_git_clone`, `overleaf_git_sync` |
| PostgreSQL | `postgres` | `postgresql://` URI, `postgres/config.json` | `pg_query`, `pg_execute`, `pg_list_schemas`, `pg_list_tables`, `pg_describe_table`, `pg_list_indexes`, `pg_explain` |

All ten are outbound-only (no gateway mode). PostgreSQL defaults to **read-only
enforced server-side**: connections open with `default_transaction_read_only=on` and
`pg_query` uses the extended query protocol so multi-statement strings are rejected;
read paths run under a 60 s server-side `statement_timeout` while `pg_execute` (write
mode only) has none. Every connection waits at most 60 s for a lock (`lock_timeout`),
so a statement that another session's open transaction blocks fails instead of
waiting for ever, and stopping the task cancels the statement that is running.
`pg_query` reads a `SELECT` or `VALUES` through a server-side cursor in both modes, so
the server sends at most `max_rows + 1` rows. In read-only mode the query ends there:
the server produces no further row. In read-write mode, where a query may write
through a function it calls, the server runs the query to its end, and that rest of
the run gets what the first rows left of the 60 s limit (at least 1 ms, so the whole
run is not cut at exactly 60 s) rather than 60 s of its own: a query that needs
longer fails with a statement timeout even though its first rows came in time. A
statement the server refuses as a cursor's query
(`SHOW`, `EXPLAIN`, and in read-write mode a write with `RETURNING`) runs directly,
and its whole result is received before it is cut.
`pg_query` always returns one complete JSON document: at most
`max_rows` rows, each text cell (strings, and the `str` rendering of values JSON has no
type for: bytes, decimals, timestamps, UUIDs) cut at 2,000 characters while `NULL`,
booleans, numbers, arrays and JSON/record cells pass through uncut (a `NaN` or
infinite float, for which JSON has no number, as the string `"NaN"`, `"Infinity"` or
`"-Infinity"`), and `truncated` is
true when either limit cut something (results are no longer clipped at 8,000
characters, so the JSON never ends mid-row; the `pg_list_*`, `pg_describe_table` and
`pg_explain` results are not clipped either). GitHub's `read_only: "true"` config key
blocks every mutating `gh_*` tool.

### Infrastructure: two extra surfaces

Neither of these two modules is listed as a channel (their SEAs derive from `BaseSea`,
not `ChannelSea`, and `oai` is `hidden`) — they are not services you ask Sorcar to act
on, but ways for *other software* to send prompts to your daemon (A2A also works the
other way: its tools let a session call a remote agent).

- **OpenAI-compatible server** (`oai/oai_sea.py`). Turns kiss-web into an
  OpenAI-style backend: unauthenticated `GET /v1/models` and `POST
  /v1/chat/completions` (requires Bearer `api_key`). Point Open WebUI, LibreChat, or
  any `openai` SDK script at it and the last user message of each request becomes a
  daemon task; the request's `system` and `developer` messages become the task's
  system prompt, and a hash of the message
  prefix maps each conversation back to the same persistent daemon chat across
  requests (`chat_map.json`, next to the account's `openai_compat/config.json`). A
  request must announce its length: one without a valid `Content-Length` is answered
  400, a body above 5 MiB 413, and a body that ends early 400. A one-time
  configure-and-serve setup from a terminal is required
  (`kiss-oai -t 'configure the OpenAI-compatible API server'`, then `kiss-oai --serve`,
  with `--workspace <account>` for the server of a named account; it listens on
  `127.0.0.1:18092` unless configured otherwise); after that the connected client is
  just another chat surface.
- **A2A (Agent-to-Agent protocol)** (`a2a/a2a_sea.py`). Inbound, it embeds an HTTP
  server publishing this agent's card at `/.well-known/agent-card.json` (and at the
  legacy path `/.well-known/agent.json`) and queues
  peer messages as prompts for the channel runner; outbound, its tools
  (`a2a_discover`, `a2a_call`, `a2a_get_task`) let a session talk to a remote peer.
  Peer input is treated as untrusted text (queued, never executed); a bearer
  `token` gates inbound JSON-RPC POSTs (the agent card `GET` is public), optional on a
  loopback `bind_host` and required on any other: `authenticate_a2a` refuses such an
  address without a token, and the server does not start on one; a
  20-messages-per-`contextId`-per-hour cap (per backend instance) stops ping-pong
  loops; inbound JSON-RPC requests land in `a2a_audit.jsonl`. A POST that passes the
  token check must announce its length: one without a valid `Content-Length` is
  answered 400, a body above 1 MiB 413, and a body that ends early 400 (`incomplete
  request body`) instead of being read as a request; each of the three is audited
  with `"ok": false`. The audit is best effort: when the log cannot be written, a
  warning is logged instead and the request is answered all the same. Config:
  `a2a/config.json` (`bind_host`, default `127.0.0.1`, and `port`, default
  `18091`, set by `authenticate_a2a`; a `port` of `0` binds an OS-assigned port,
  and the card's `url` then advertises the port actually bound).

### Task Q&A: the `/ask` command

`/ask` wraps no external service, so its SEA is not in this package: it is
`src/kiss/agents/seas/ask/ask_sea.py`, next to the other Sorcar-extending SEAs, and is
described here because it is used from the same chat surfaces. In the web app,
`/ask <question>` typed into a chat that has a task starts no task of its own: the
daemon answers it through a background side channel. While a task runs in the tab, the
question is about that task, and the running agent is not interrupted. When none runs,
it is about the task a new task in that tab would continue (the task you opened from
the history, else the chat's last task; `commands._deliver_idle_ask`); a chat with no
such task refuses the message with "There is no task in this chat to ask about yet."
and puts it back in the composer. Either way
the answering session shows as a nested sub-agent tab under the tab you typed into only
while it works (the tab closes when it finishes and does not reappear on reload), and the
reply lands in that task's transcript as a persisted "Answer" panel that quotes the
question, in whichever tab shows that task when the answer arrives (the tab you typed
into may have been closed and the task reopened in another), and it is kept with the
task even when the answer lands after the task has finished. In a tab that has run
nothing yet, `/ask <question>` is a slash command like any other and runs the SEA as the
tab's task, which has no parent task and so nothing to describe.

The SEA's `prompt(task)` method appends to your question an instruction naming the task
you are asking about (`{task_id}`, filled in by the daemon from the run's parent task
id, which for a side-channel run is the task asked about) and telling the agent to call
`task_context` on it. The answering session has exactly two tools: `task_context(task_id)`
and `finish`. `task_context` (over `kiss.agents.sorcar.task_digest.context`) returns the
whole context in one call: the task's status, model, spend, the sub-agents it
dispatched (running rows omit `steps`/`cost`, which are recorded only at finish), what
running sub-agents and their nested running sub-agents are doing (up to 16 selected
breadth-first and printed with each worker's children indented under it, targeting
14,000 characters shared across them and capped at 1,600 characters each, keeping the
newest action even past that target with headings and indentation extra: elapsed time,
latest own-task `steps`/`cost` from step-counter `usage_info` events, last event age
and kind, task text, latest round plan, newest `SUMMARY`, and up to 5 newest actions), the newest
8k characters of the task's progress log (`<scratch dir>/PROGRESS.md`,
rebuilt from its persisted `Write` and `Edit` calls to a `PROGRESS.md` or `PROGRESS_LOG.md`
file, and from the here-document copies into one that the exit status of a `Bash` call
proves were made, rather than read from disk, newest write wins), and its digested
transcript entries oldest first, targeting 60,000 characters by dropping the oldest
transcript entries (the full header, including the sub-agent activity section and
progress log, and the newest transcript entry are always kept even when they exceed that
target). The class's `system_prompt()` swaps the system prompt for the compact SYSTEM_LITE prompt (the
bundled `seas/ask/_ask_system_lite.md`, a copy of the ablation prompt with the brand
identity as a `{{IDENTITY}}` placeholder) followed by a no-internet, answer-quickly
directive and a playbook asking for two or three plain sentences drawn only from the
context, and its `tools()` supplies the single `task_context` tool under
`"tool_profile": "none"`, so no built-in tool (no shell, no
file access) is offered; its `WorkerSea` base turns off web tools and memory, so there
are no browser tools and no memory tools either; it cannot touch the task's
working tree. Files attached to a `/ask` message that the side channel answers travel
with the question to the
answering run (the side channel passes them as the `attachments` of its
`daemon_client.run` call), and the answering session's spend is charged to the task you
asked about. The chat's **Task Info** progress update (`src/kiss/server/task_update.py`)
is not this agent's answer: it is that of the bundled `/eta` agent
(`src/kiss/agents/seas/eta/eta_sea.py`), a session with the same two tools that normally
needs one model call where `/ask` needs two: the SEA's `llm_call_hook` appends what
`task_context` returns for the task (including its latest reported round-count plan:
`Rounds left: N.` in a tool description or reply, or `rounds_left` on `summary`
calls; `0` for none, `-1` if unknown) to the first call's user message, so the agent calls
`finish` at once, and the `task_context` tool is left for a prompt that came without that
text, at the cost of a second call. Its `model_config` asks for low reasoning effort from
a model that has levels of it (`run_effort`), for the provider's faster serving of the
same model where there is one (`run_speed`: the Anthropic API's fast mode, and
OpenRouter's fast tier for Claude models) and for no prompt cache of the session's own
(`enable_cache: False`). The answer says what the task has done and ends with the time
left, a range and a most likely value that the SEA corrects with how earlier finished tasks'
estimates turned out (`EtaSea.corrected` awaits a shared single-thread history read
(requested in `llm_call_hook` before the model call when the prompt named a target so it
can run while the model answers, or started on demand in `corrected` otherwise) via
`eta_observations.reading(access.caller_rows_sql())`, passes shallow `dict` copies to `EtaSea.calibrate`, fits an age-weighted regression across finished tasks, and
then favors similar tasks of the same SEA alongside a machine-neutral `KIND_WEIGHT`
background; in that same-SEA similarity term, other machines count at `0.1`
(`OTHER_MACHINE`, counting older records without a machine as the local machine) for the
most likely value, with no machine preference for the range spread; or `Time left: unknown.`
when no estimate is possible, as while the task waits for the user); `/eta <task id>` typed
into a chat gives the same answer. The daemon runs it for every running top-level task whether or not any page shows
it, sweeping every 30 s (`_TASK_ETA_SWEEP_S` in `src/kiss/server/web_server.py`,
`RemoteAccessServer._sweep_task_estimates`) and polling `TaskUpdateRunner.poll` on
`AgentServer.task_updates`: a top-level task's first run starts with the first sweep or
page poll that finds the task active under its own history row (a poll that comes earlier
is answered with a placeholder, `starting_update`), the next run is due once the last
answer is no longer fresh (`TaskUpdate.due_at`): as long after the last run ended as the
task had run when it was asked for, 2 minutes at least (`eta_aging.fresh_for`), and no
longer than 30 minutes (`UPDATE_INTERVAL_S`), or 5 minutes (`VISIBLE_UPDATE_INTERVAL_S`)
while a page has the task's chat on its screen (the page says so once a minute with
`visible: true` while visible, honoured for a viewer who may drive the task; each
viewer's lease lasts 150 s, `VISIBLE_LEASE_S`, and leaving the screen sends
`visible: false` without starting a run); a failed run waits that longest time; such a
scheduled run is served at the standard rate (`UNHURRIED_SPEED`), and the
refresh button at the top right of the Task Info line's progress block or, with the web
app's Compact mode on, of the transcript's Live card starts one at once unless one is in
flight, as does putting the chat of a running task on screen in the place of another chat
(`refresh: true`, also honoured only for a viewer who may drive the task).
The sweep skips
sub-agents' tasks and side channels, so a sub-agent's task still gets a run only when a
page polls for it. Each run has a $1 budget (`UPDATE_BUDGET_USD`; it ends once that is
spent) and what it spent is charged to the task,
only one run per task is in flight at a time, and none starts for a task that has ended or
was stopped. A page polls the daemon for the report (`getTaskUpdate`, every 5 s) only
while the Task Info line is open outside Compact mode, while the transcript's Live card is
on screen in Compact mode, or while a complex desktop task awaits its first report to
switch into Compact mode; its poll mostly fetches the report the daemon already has, so a
Task Info line opened late shows the latest report with its first poll. The once-a-minute
`visible: true` message is a `getTaskUpdate` as well, sent whether or not the line is
open, and the page paints and keeps its answer like a poll's. When the update
carries an estimate, the Task Info line and the Live card show the time left and keep it
current between updates: the finishes the task has already passed are ruled out, so the
time left falls at first, then levels off and eventually grows while the task keeps
running. The Task Info line begins with
`Less than a minute left` (followed by what is left of the range, such as `(up to 2 min)`)
while under a minute is the most likely time left; only an un-ageable estimate from an
older daemon without `etaAskedAt` can still read `Taking longer than estimated`, once the
latest finish of its range has passed, or `past estimate` in the Chats panel, from its
most likely finish on.
No configuration or credentials are involved.

> /ask Which files has this task modified so far, and why did the last test run fail?

### Home lights (Govee)

`govee.py` is a small helper for Govee smart lights (the Developer API), not a channel
agent — but it is Muse-auth covered. No command is registered for it and no system
prompt names it, so a session uses it when told to: name the script in the prompt, or
store a standing instruction once, for example
`/remember Use /path/to/govee.py to act on home lights` (it becomes a line of
`~/.kiss/AGENTS.md`, which goes into the system prompt of every ordinary Sorcar task).
With that in place, plain prompts on any surface work:

> Turn off the living room lamp.

> Set the living room lamp to 40% brightness and a warm 2700K white.

> List all my Govee devices and their current state.

It can list devices, query state, switch on/off, set brightness (1–100), set an RGB
color, and set a color temperature in kelvin. A device is named by its exact name or
MAC address, or by a part of its name that only one device has (a part that several
have is an error that lists them); devices named "Permanent outdoor lights" or
"String lights" are left out of the list and cannot be addressed (`EXCLUDED_NAMES`). A
subcommand with a missing or malformed word (a brightness that is no number, a color
that is no hex RGB) prints its usage, such as
`usage: govee.py brightness <device> <percent>`, and exits before any request is made.
An account flag of the channel CLIs (`--workspace`, `--list-workspaces`,
`--delete-workspace`) is refused too: Govee has one account on a machine. The key
comes from `$GOVEE_API_KEY`
(exported in your shell, or kept in the API key store of the KISS home, which the CLI
loads into its environment first). With Muse-auth on, a `govee` credential already in
the vault wins and the variable is not needed; otherwise the key is enrolled into the
vault on first use. With Muse-auth off the key is sent straight from the environment.
Under Muse-auth, device-state queries classify as reads and `/device/control` calls
follow the write policy.

## Writing good prompts — tips from Meta Muse

Meta's Muse personal agent (launched September 8, 2026) popularized a set of habits for
delegating work to an agent that acts on your behalf. KISS's channel agents follow the
same trust architecture Muse does — a credential vault held by a separate daemon
(day-to-day API calls see only surrogate tokens), a Sentinel policy that by default
allows reads and asks before writes, and an audit log — so Muse's prompt-writing guidance transfers
directly:

1. **Define the result *and* the stopping point.** Muse's documentation and every
   launch guide converge on this: a good prompt states the outcome and where the agent
   must stop. "Draft replies to unanswered client emails — do not send anything" beats
   "handle my email."
2. **Give a specific, bounded job.** State the outcome, the constraints, the criteria,
   and what you want to approve. "Find three options under $200 and compare them" is
   better than "find me something good."
3. **Start read-only, then widen.** Muse's suggested first prompt pattern is
   deliberately read-only ("Review my calendar for next week and suggest three
   45-minute blocks... Don't create or move any events yet"). Judge the agent's work on
   something reversible before granting write access.
4. **Least privilege.** Ask "what is the minimum access this exact task needs?", not
   "how much access can the agent have?" In KISS terms: keep GitHub's
   `read_only: "true"` and Postgres's default read-only mode on until a task actually
   needs writes, and grant Muse-auth write access per service, not globally.
5. **Draft before send, compare before buy, plan before book.** Let the agent do the
   reversible preparation; keep yourself at the decision point before anything sends,
   spends, books, submits, or deletes. On a chat surface this is natural: ask for a
   draft, read it in the chat panel, then send a follow-up prompt to transmit it. The
   KISS Sentinel enforces exactly this split by default — reads proceed silently,
   writes ask —
   which also keeps approvals meaningful instead of becoming a button you tap without
   reading.
6. **Anchor schedules in plain language with exact times, and name them.** Muse's
   reminder help center uses "Remind me to call the dentist tomorrow at 10am" and
   "Every Monday at 9am, remind me to submit my timesheet", then cancels by name
   ("Cancel my dentist reminder"). Phrase scheduled prompts to Sorcar the same way: a
   name, an exact schedule, a bounded prompt, a delivery target. Cron expressions and
   timestamps without a UTC offset are read in the local time of the machine that runs
   the kiss-web daemon, not UTC; a timestamp with an offset keeps its instant, and
   intervals are zone-free. Say "9am Eastern" and the cron agent converts it to that
   machine's local time before storing the job.
7. **Meet people in the channel they already use.** Muse's biggest distribution bet is
   living inside WhatsApp rather than a new app. The KISS equivalent: have scheduled
   results delivered where the audience already is (a Telegram chat, `#eng` on Slack,
   an ntfy topic), and run gateways on existing channels instead of inventing new
   inboxes.
8. **Verify in the real service, then review the trail.** Check the actual Slack
   channel / calendar / repository after the task, and ask Sorcar to show the recent
   Muse-auth audit records to see which API calls the Sentinel allowed, denied, or
   asked about (it records decisions, not network outcomes).

## Example prompts

Everything below is a prompt you can type — or speak, with the wake word "Hey Sorcar, …" —
into any Sorcar chat surface (web/mobile app, a channel gateway, an
OpenAI-compatible client).

### Getting started

**1. One-shot message.** The smallest useful prompt — one channel, one action, an
explicit target:

> Post "deploy of v2.3 finished, all green" to the Slack channel #eng.

**2. Authenticate in chat, not in config files** (or click the service's greyed tile in
the **Connectors** app (opened from **Apps** in the right sidebar), press **Add account** in the window that opens and
confirm the account's name with **Add** or Enter, which submits an equivalent prompt for
you in a new chat):

> Check my GitHub auth; if it's missing, sign me in and store the credential.

Then, as a second prompt (the session that stores a fresh token cannot use the new
backend tools itself — they are snapshotted at session start):

> List my open pull requests in the chat.

**3. Probe read-only before you trust writes** (Muse tip 3). First prompt against a
new Postgres config:

> List the schemas and tables in my Postgres database, describe the orders table, and
> show me the ten most recent orders. Do not modify the database.

The default read-only mode makes the "do not modify" clause server-enforced, not a
polite request.

**4. Push a notification to yourself:**

> Notify me on ntfy that the benchmark finished: 42.3 seconds, 0 failures.

**5. Speak it.** With **Voice trigger** switched on in the "…" menu below the chat box,
say (the mic button is dictation, which would only type these words):

> Hey Sorcar, send "dinner at 7" to my family Telegram chat.

### Cross-service pipelines

The most powerful pattern: one prompt that names two or three services. The session
you are chatting with orchestrates, dispatching each channel in turn and passing
results between them.

**6. GitHub → Slack standup digest:**

> Summarize the pull requests merged into acme/api in the last 24 hours (title,
> author, one-line summary each), then post the digest to the Slack channel #standup.

**7. Postgres → Google Sheets weekly report:**

> Query the orders table for the last 7 days: one row per day with order count and
> revenue (read-only). Then append the rows to the "Weekly KPIs" Google Sheets
> spreadsheet, one row per day.

**8. Firecrawl → Notion research capture:**

> Use Firecrawl to scrape https://example.com/pricing and its /docs subpages (map the
> site first, then scrape the top 5 relevant pages). Then create a Notion page
> "Competitor pricing — example.com" under my Research page with a structured summary
> and the source URLs.

**9. Brave Search → Email newsletter, with a human checkpoint.** `send_email`
transmits immediately, so split draft and send (Muse tip 5) into two prompts and
review the draft in the chat panel between them:

> Find the 5 most significant news stories about RISC-V from the past week with Brave
> News search and show me a plain-text digest with links. Do not send anything.

After you have read the digest:

> Looks good — email that digest to team@acme.dev with the subject "RISC-V weekly".

**10. Gmail → Google Calendar.** Read one service, write another, keep the stop point
explicit (Muse tips 1 and 5):

> Find emails from the last 3 days that propose meetings. For each, extract the
> proposed time and attendees, create a Google Calendar event, and then read the
> created events back to me so I can verify them.

Then check the new events in Google Calendar itself (Muse tip 8).

**11. Home Assistant + Govee evening scene.** Two device backends, one instruction:

> Set the living room to movie mode: turn off the ceiling lights via Home Assistant,
> then dim the Govee living room lamp to 15% at 2700K.

(The Muse write policy still gates Govee's `/device/control` calls, and the session
has to know of `govee.py`: see [Home lights (Govee)](#home-lights-govee).)

**12. Twitch → Discord stream announcement:**

> Get the stream info for the Twitch channel "mychannel". If it is live, post "We are
> live: {stream title} — https://twitch.tv/mychannel" to the #announcements Discord
> channel; if it is offline, do nothing.

(`get_stream_info` returns title and viewer data but no URL — the prompt builds the
link from the channel login.)

**13. Google Drive file shared to Mattermost:**

> Find "q3-summary.pdf" in the "Team Reports" folder on Google Drive, share it
> read-only with team-lead@acme.dev, then post the file link to the town-square
> Mattermost channel.

**14. Slack thread → Google Docs minutes:**

> Read the full Slack thread in #planning at ts 1726300000.000100, then create a
> Google Doc "Planning sync 2026-09-14" with the decisions, action items (owner + due
> date), and open questions.

**15. Phone → Email SMS triage:**

> List the SMS conversations on my phone with unread messages from today, summarize
> each in one line, and email the triage list to me@example.com. Do not reply to any
> SMS.

### Schedules and always-on gateways

The built-in cron agent understands plain-language schedules (wall-clock times are the
local time of the machine the daemon runs on, unless a timestamp carries its own
offset; the job listing shows next-run times in that zone too, and the **Schedule** app (opened inline in the right sidebar from **Apps**, under a **← Apps** back button)
shows them in the zone of whoever is looking, with the zone's name); the
kiss-web daemon ticks the scheduler automatically, and a job's result can be delivered to any
gateway-capable channel (25 of the 32 messaging channels; a `[SILENT]` or `NO_REPLY`
result of a prompt job's run that succeeded suppresses delivery, while a run that
failed with such a result, or with none, is delivered as the error `Task failed`; a
command job that exits 0 delivers its standard output, without the white space
around it and without its standard error, and is silent only when that output is
empty; a nonzero exit is the error `command exited <code>: <its output>`, the
standard output followed by the standard error). A delivery builds the channel's backend from
the stored sign-in and sends one message; LINE is made ready for sending alone, so a
delivery there needs no channel secret and opens no webhook listener. Jobs due at the
same time run concurrently, each in its
own scratch directory (`~/.kiss/cron/runs/<job_id>-<random>`, removed when the run
ends, whatever the outcome, except for a prompt job whose task may still be running —
the connection to the daemon was lost while the task ran, or the run was interrupted
and the daemon never confirmed the stop — where the directory is kept, since the task may still
use it, and the recorded error names it); the daemon's scheduler tick never waits for a
long job, and a job whose previous run is still in progress in that scheduler is not
started again until it finishes. A stored job whose schedule or `next_run_at` the tick
cannot read (a `next_run_at` that is no finite number included), or whose id is not
text, is disabled and skipped (`cron_agent._disable_malformed`: `last_status`
`error`, the parse error in `last_summary`) and the other due jobs still run.
Like cron, the scheduler never catches up on occurrences that passed while no daemon
was running (stopped, restarted by an install, or the machine asleep): a repeating job
found more than ten minutes overdue (`cron_agent.MISSED_RUN_GRACE_SECONDS`) is
rescheduled from now without running, so a daemon back after a day does not fire every
daily job at once; a one-shot job is exempt and runs late rather than never. A
job that must work inside a specific project ("run the tests in ~/proj every night and
fix them") names that directory instead; a prompt job in a Git repository isolates
its changes in a worktree and merges them back with its own `create_worktree` /
`commit_and_merge` tools, like a chat task. A prompt job has no time limit and no
budget of its own: it runs until it finishes, on the default budget of Settings, and on
the default model of Settings unless the job names a model. (A job whose prompt is a
slash command runs that command with the command's own budget and system prompt, and
on the command's own model when the job names none; a bare `/command` whose SEA has
no default task is an ordinary prompt.) A command is stopped
once it exceeds the job's timeout (ten minutes by default); a `timeout` given when a
command job is created (`cron_agent._parse_timeout`) must be a finite number of at
least zero, empty or zero meaning the default, anything else refuses the job, and so
does a `timeout` above zero given for a prompt job; a stored timeout that no create
accepts (a job record edited by hand) fails the run with that error instead of
running the command without a limit. A poll that should stop once it
has fired ("tell me *when* X happens") is
stored with `until_delivered` (`--until-delivered` on the CLI): the job disables itself
after its first successfully delivered non-silent result, also when `run_now` triggered
it, instead of repeating the same news every tick; `run_now` on a job whose run is
still in progress is refused, in the same `kiss-cron` process (the running-job
registry) and in another one over the same store: every run holds the job's run
lock, the file `~/.kiss/cron/locks/<job_id>.lock` (`cron_agent._job_run_lock`),
taken under the store lock at the launch and held until the run's outcome is
recorded, so a `kiss-cron --tick` or `--run` in another process leaves the job
alone while that run lasts (`cron_agent._running_elsewhere` probes the lock). The
lock is the open file's, so it ends with the process holding it, however that
process dies, and nothing stale is left on the job; the lock files themselves stay,
like the output logs. A prompt job's unfinished daemon task is remembered on the job
(`running_task_id`, `cron_agent._claimed_task_id`), so the job is not launched
again while that task runs. A run whose thread could not start is recorded on the
job (`last_status` `error`, `last_summary` `could not start: <error>`) rather than
left as a silent gap in the log. An outcome recorded on the job is stored with the
time it was recorded (`last_finished_at`) and with the daemon task of a prompt job's
run (`last_task_id`, empty for a command job and for a run that ended before the
daemon named a task). A run whose job's prompt, command or schedule was edited
meanwhile is not recorded on the edited job, which keeps the outcome it had: the
result is delivered and logged like any other. `last_run_at` is the time a tick
claimed the job's last scheduled occurrence, just before the launch (also one whose
thread then could not start); a `run_now` leaves it alone. An unfolded row of the
**Schedule** app shows the time of the job's outcome as `Last run: <time>`:
`last_finished_at` or, for an outcome recorded before jobs had that field,
`last_run_at` (no line when that is unset too, as on a job only ever run with
`run_now`). Every row's last line (`Last run succeeded` or `Last run failed`;
`No finished run yet` while the job has no outcome) offers **Show chat** when
`last_task_id` is set and the history still has that task. A command job
runs in its own process group with an empty stdin (nobody answers an unattended
command) and a marker variable
`KISS_CRON_RUN_<hex>=1` in its environment that no other process has: when the run
times out or is stopped, the descendants that left the process group and the parent
chain (a
`setsid` child of a shell that has exited) are found by that mark and killed too
(`cron_agent._kill_command_tree`, through `kill_env_marked` of
`kiss/core/processes.py`: the mark is read from `/proc` on Linux and from `ps` on macOS
and BSD, where macOS hides the environment of its own programs; Windows has no such
sweep). When the scheduler's host itself is exiting, only the command's own process
group is killed (`cron_agent._kill_command_group`): what moved to a session of its own,
such as an installer that restarts the daemon, is left running. The command runs under
the same shell as the agent's `Bash` tool (`useful_tools._popen_kwargs` and `_with_env`):
`bash` where one is found (`processes.find_bash()`, which on Windows locates Git Bash
and skips `System32\bash.exe`), otherwise the platform shell (`shell=True`) on POSIX and
PowerShell (`pwsh` or `powershell`, with `-NoProfile -Command`) on Windows. On Windows with Git
Bash, the command text is passed in the `KISS_BASH_COMMAND` environment variable and run
via `eval "unset KISS_BASH_COMMAND;" "$KISS_BASH_COMMAND"` (so the variable is removed
before the command starts and child processes never see it), avoiding MSYS argument
handling that drops one backslash of every two and cuts an argument at 8,186 characters.
The job's `PATH` is the
scheduler's own
followed by the scripts folder of the scheduler's interpreter
(`cron_agent._command_path`), so the `kiss-<channel>` launcher of a gateway tick is
found also when the daemon was started by its full path, and a program the scheduler's
`PATH` already finds is still the one that runs. The command does not inherit
`KISS_CHANNEL_WORKSPACE`, the account a channel task of the scheduler's process may
hold at that moment: a channel CLI is told its account with `--workspace`. Its
environment also carries
`KISS_CRON_JOB=1`, marking runs started by the command as scheduled jobs. In addition,
any top-level task started programmatically through `sorcar.run()` without
`user_initiated=True` — including scheduled scripts, scripts run by hand via
`sorcar.run()`, and gateway ticks (`ChannelRunner` passes `cron_job=False` so replies to
messages are not flagged as scheduled jobs, while leaving `user_initiated=False`) — is
recorded as an automatic run (`is_cron`) and hidden in the Chats list unless the Cron
tasks row of its Filter and group menu is set to Shown. Interactive prompts from the web
app or a CLI launcher that passes `user_initiated=True` (such as `kiss-<channel>`) stay
listed in Chats by default.
Ctrl-C in a `kiss-cron --tick`
or `--daemon` stops the runs in progress rather than abandoning them
(`cron_agent._stop_runs`): each run thread gets a `KeyboardInterrupt`, on which a
command job's process tree (in its own process group, out of the terminal's SIGINT)
is killed and reaped and a prompt job's task is sent Stop, and the process waits up
to 40 seconds (`_STOP_RUNS_GRACE_SECONDS`) for them before exiting. Creating a job
whose prompt or command, directory, schedule, and delivery targets match a scheduled
or paused one is refused with a pointer to the existing job (a job that has finished
for good — a one-shot that ran or an `until_delivered` poll that fired — is not a
duplicate, so it can be scheduled again). Resuming a paused job that has no next run
recomputes one from its schedule; a one-shot that already ran (`one-shot job '<id>'
already ran; create a new job instead`) and a schedule with no run left (`schedule
'<schedule>' never fires (in the past?)`) are refused, as is a new job with such a
schedule. Prompt jobs are unattended: every `run_agent` or `run_parallel` child they
start inherits the rule never to ask questions or wait for approval; when blocked, the
child reports the blocker in its summary and finishes. (The exception is a job
created with `in_chat`, such as the seeded `/good_morning` job: its prompt is
submitted as it is, as a message typed in a new chat that every surface opens and in
which you answer; that chat works in the directory the job names or, when it names
none (the seeded job), in `$KISS_HOME/cron/chats/<job_id>`.) The daemon
decides that a run is
unattended from the task text as submitted (the cron preamble at its start, or the
child preamble at its end) and stamps the verdict on the agent before any SEA
`prompt()` rewrites the text, so a scheduled slash command whose SEA replaces its task
(`/recommendations`) still refuses `ask_user_question` (`cron_agent.is_unattended`).

What a prompt job's run is given, and what the scheduler does around it
(`cron_agent.py`, `cron_prompt_sea.py`):

- *Run context.* The prompt the run sees is the unattended preamble, then a
  `# Run context` block, then your text. The block states the current time (in the
  local time of the machine, with the UTC time in
  parentheses), the schedule, the **window start** the run is expected
  to cover, the previous attempt's time and status, the tail (last 1,500 characters)
  of the previous result as the store kept it (its first 4,000 characters), and that
  the runner itself appends the final summary to
  `$KISS_HOME/cron/output/<job-id>.md` ("do not write a log"). A slash-command prompt
  job (`Every morning run /slack ...`) gets the same block in front of its argument.
  An `in_chat` job gets neither the preamble nor the block.
- *Window start and the `covered_until` watermark.* Each job stores `covered_until`,
  the moment up to which its runs have covered: set to the job's creation time when it
  is created and moved to the run's start time after every run that succeeded and ended
  silent (`[SILENT]`, `NO_REPLY` or an empty result) or whose result every delivery
  target received (a run that failed covers nothing however quiet its result, which is
  recorded as the error `Task failed`, and neither does a run that ended ok but
  whose delivery to a target failed, so the retry reports the same
  news again rather than only what is newer). The window start is that watermark, so
  a run after a failed, missed or undelivered one covers everything since the last
  successful one, not just one interval; a job
  stored before the watermark existed falls back to one schedule interval back (the
  gap between its last and next run times; when that is unknown the block says "not
  set"). A plain prompt job runs the bundled `cron_prompt_sea.py`, which appends the
  cron run rules to the system prompt the run would get as a chat task: the pre-run
  classifier picks the short `SYSTEM_LITE` base for a simple task and the full
  `SYSTEM.md` otherwise.
- *Connector pre-flight.* Before dispatching a prompt job whose text names a
  Google service (gmail, google calendar/gcal, google docs/gdocs,
  google drive/gdrive, google sheets/gsheets, google chat/googlechat), the scheduler
  calls that SEA's `connection_status()`; unless the sign-in is `ACTIVE` (or Google
  could not be asked), the run is skipped and a fixed message naming the state and
  asking you to reconnect is delivered instead, so the job does not burn budget on a
  dead connector. The check is skipped for `in_chat` jobs (ones that run as a message
  in a new chat, where a person can finish an OAuth flow) and for prompts that are
  themselves about signing in or reconnecting, except when such a job's own previous
  run failed with a text naming that service (by its display name, its command or its
  service id): that run is checked like any other prompt job (a success or an
  unrelated failure restores the exemption for the next one), so a job that
  says "stop instead of trying to authenticate" does not start a full agent every
  hour only to report the same sign-out. Command jobs are not checked. For
  Google Chat a stored service-account key
  (`$KISS_HOME/third_party_agents/googlechat/service_account.json`, the Chat-bot
  path) that parses as a service-account key wins, as it does when the agent loads
  its credentials (`_service_account_credentials`, no network call):
  `connection_status()` answers `ACTIVE` without asking Google, so a
  bot-authenticated job is never skipped as "not connected". A missing or
  corrupt key file is ignored and the status of the user's sign-in decides.
- *A repeated failure is delivered once.* A run that fails with the same first
  non-blank line (whitespace-trimmed, compared within the first 4,000 characters the
  store keeps of a result, `MAX_STORED_SUMMARY_CHARS`) as the previous failed run (a
  job's run ends `ok`, `silent` or `error`; a command's timeout is an `error` too) is
  a repeat: it is not delivered again and the job's `failure_streak` grows. A previous
  failure that a delivery target did not get is no repeat, so the same failure is
  delivered again (`cron_agent._same_failure`). The job
  keeps its schedule: a failing job runs again at its next scheduled time, however
  often it has failed. A different failure, or a success, resets the streak and the
  delivery. Command jobs get the same treatment.
- *The jobs live in the history database.* Each job is one row of the table `cron`
  of `$KISS_HOME/history.db` (its `id`, and the whole job record as JSON in `job`). A
  save replaces the rows in one transaction, the database is kept at mode `0600`,
  and every change is made under the lock file `$KISS_HOME/cron/jobs.lock`, which the
  scheduler ticks and tool calls of every process share. The jobs are the machine's
  own: no sync copies the table, a database snapshot that leaves the machine is
  emptied of it, and a machine whose database is replaced gets its jobs back from
  the copy the replacement kept (`scripts/sync-task-db.sh`, `carry_over_tables.py`).
- *The job file of an earlier release is imported once.* Releases before the table
  kept the jobs in `$KISS_HOME/cron/jobs.json`. The first change of the store (a
  scheduler tick, a tool call, a finished run: whichever process comes first, the
  others wait on the lock) inserts every job of the file that the table lacks, by
  id, and then moves the file to `jobs.json.imported-<UTC time>` beside it, where it
  is kept and never read again. Until then a listing shows the file's jobs too. Two
  jobs under one id (a job file edited by hand) are both kept: the later one is
  listed as `<id>-2` (`<id>-3`, ...: the first such id no job of the store has) and
  is stored under that id by the next save, so each can be run, paused and removed
  on its own.
- *A damaged job store is never overwritten.* If that job file cannot be read or is
  not a JSON list, it is left exactly as it is and nothing of it is imported:
  listings show no job, the scheduler runs nothing, and creating or editing a job
  returns an error that names the file, until you repair it (it is then imported) or
  move it away (the jobs already in the database are used). A database that cannot
  be read gives the same error, and so does a row of the `cron` table that does not
  hold JSON; beside such a row the job file is not imported either.
  A run that ends while the store is damaged still delivers its result and appends it
  to the job's output file; only the outcome (status, summary, watermark, failure
  streak) is not recorded: the scheduler logs a warning and leaves the store as it is.
- *Jobs follow the daemon across brand homes.* Each home keeps its own store
  (the `cron` table of `~/.kiss/history.db`, of `~/.s10s/history.db`, ...; the
  `cron/jobs.json` of a home no release with the table has run from) and only the running
  daemon's store ticks, so a brand install or an `rsorcar` deploy that moves the daemon
  to another home would silently stop every job scheduled in the old one. On startup
  (before the default jobs are seeded; `kiss-cron --daemon` does the same) the daemon
  records its home in `~/.kiss-web-home` and, when that marker named a different home,
  copies every job of that home's store whose name this store lacks
  (`cron_agent.adopt_previous_home_jobs`): paused jobs included, with a clean failure
  streak; a repeating job gets a fresh next run, a one-shot keeps its deadline, and a
  job that has finished for good stays finished. A job already present under the same
  name is left as it is, a store that cannot be read or written is left alone, and the
  marker moves on either way, so a later start does not adopt what you removed in
  between. A `KISS_HOME` that is not directly under your home directory (tests, ad-hoc
  runs) is nobody's brand home and takes part in no hand-over.

**16. Scheduled brief delivered where you already read** (Muse tips 6 and 7):

> Every weekday at 9am, summarize today's HN front page in 10 bullets and deliver it
> to my Telegram chat 123456789.

**17. Silent health check — alert only on failure:**

> Every 15 minutes, fetch https://api.acme.dev/health with curl. If it returns HTTP
> 200, reply [SILENT]; otherwise describe the failure. Deliver the result to ntfy and
> name the job "api healthcheck".

**18. Manage schedules by name**, exactly as you created them:

> List my scheduled jobs. Pause "api healthcheck" and cancel the morning brief.

<a id="always-on-gateways"></a>
**19. Always-on gateway: make a messaging channel itself a prompt surface.** A
gateway is a recurring poll tick of a channel: each tick fetches pending messages,
runs a daemon task per pending top-level message (pending follow-ups in the same
thread are batched into one continuation task), and replies in-channel. Since a tick
is just a shell command, you set one up as a scheduled command job:

> Every 2 minutes, run the command `kiss-telegram --channel=-1001234567890 --pairing`.

You do not have to write that command or know the numeric chat ID yourself. Ask for
the gateway in plain language and let the chat session do the plumbing: it looks up
the chat identifier through the channel agent and hands the request to the cron
agent, whose `gateway_command` tool converts channel + chat into the tick command
(`kiss-telegram --channel=-1001234567890 --pairing --quiet`; with `--quiet` a tick
prints nothing unless it served a message, so an idle tick is silent and only
activity and failures are logged; its `allow_users` argument adds
`--allow-users=<ids>`, the senders to serve, and its `workspace` argument adds
`--workspace=<account>` for a chat of a named account; left empty, the tick serves the
`default` account), which is then scheduled as a command job. A
gateway is best scheduled as a command job: a command tick that finds no messages
starts no LLM session and costs no tokens, whereas a prompt job starts a paid
session on every tick and may post status chatter such as "tick-OK" into the chat. The
cron agent schedules a gateway as a prompt job only when you ask for a prompt job
explicitly. A command job it recognizes as a gateway tick (a `kiss-<channel>` launcher
with `--channel`; the launcher may be bare, prefixed by a path, or looked up as
`$(command -v kiss-slack)`, and it must be the program of the simple command the job
starts with: a program whose name only begins like a launcher's (`kiss-slack-export`),
a launcher mentioned as data (`printf 'kiss-slack --channel=X'`) and the `--channel`
of a later command make no gateway tick, `cron_agent._gateway_tick`; the Connectors
panel finds an app's task channel among the stored jobs the same way,
`cron_agent.gateway_target`) never posts its result into a chat: when its delivery
names a messaging-channel target, the whole delivery is stored as `none`
(`local,telegram:123` becomes `none`; a delivery of `local` alone stays), with a note
saying why; gateway jobs created before this rule existed are normalized the same
way when the store is loaded. Ticks that served messages or failed are still logged under
`~/.kiss/cron/output/<job_id>.md`.

> Find the chat ID of my Telegram group "Sen family" from the bot's recent updates,
> then schedule a gateway tick of that chat with pairing every 2 minutes.

(Send any message in the bot's group first so a recent update exists to read the ID
from.) On the four adapters whose `find_channel` resolves names through the platform
API, even that lookup is unnecessary — the tick's `--channel` value can be the name
itself, so nothing in the setup ever mentions a number: Slack takes the name (without
the `#`) of any public or private channel the bot can see — or a conversation ID
(`C…`, `G…`, or `D…`), verified with `conversations.info`; a `D…` ID is how you address
a DM —
Discord a channel name (searched across the bot's guilds; a sign-in with a user token
resolves no names and needs the numeric channel ID), Matrix a `#room:server` alias,
and Google Chat a space display name (or the space's resource name, `spaces/<ID>`,
which is used as it is):

> Every 2 minutes, run a gateway tick on the Slack channel eng, with pairing.

From then on, anything anyone types to the bot in the gatewayed chat is a prompt to
Sorcar, and Sorcar answers in the same chat. With pairing enabled, unknown senders receive
a one-time approval code in-channel; you approve them from a terminal with
`kiss-<channel> --channel=<chat> --approve CODE` and can review the queue with
`--list-pending` (a sender allowlist, `--allow-users user1,user2`, is the stricter
alternative: without `--pairing` only the listed senders are served, also when others
were approved while the chat's gateway had pairing on; each value is resolved through
the adapter's `find_user`, so on Slack a
username, real name, or an already-resolved `U…`/`W…` user ID all work); on adapters that implement thread polling (Slack), follow-ups in the same thread
resume the same daemon chat. Gateway state — per-thread chat continuity, an
at-least-once delivery ledger with `(recovered reply)` redelivery, and a circuit
breaker that pauses the channel after repeated tick crashes (only errors that escape a
tick count) — persists next to the adapter's config (or under
`~/.kiss/third_party_agents/channel_state/`; a named account's state is in that
account's folder and goes when the account is deleted, while Slack keeps the state of
every workspace in the `channel_state` directory), and overlapping ticks exit
immediately thanks to a non-blocking per-channel lock. The poll cursor is part of that
state and moves only once every message and thread follow-up of the tick has been
handled, so a tick that fails midway polls from the same point again. A tick whose
account is deleted while it runs notices at its next poll, task launch or send and
ends there: it serves nothing further and saves no state.

Two caveats. Adapters that receive messages through an **embedded callback server**
(A2A, DingTalk, LINE, QQ, Synology Chat, Webhook, Weixin, Zalo) only receive events
*while a tick is running*, so schedule their ticks accordingly; polling-based adapters
(Slack, Telegram, email, ...) fetch history from the platform, so scheduled ticks
catch up on anything sent in between. IRC has no history to fetch: a tick serves only
what the server sends between its connect and its one poll. All the callback adapters
except A2A (whose queue is in memory) keep every event they have accepted for the
gateway in the account's `inbox.json`, at most 1,000 waiting, until a poll takes it
(the event of a webhook `deliver_module` route is forwarded at once and never
stored). A poll for one chat returns only that chat's messages (on LINE the chat of a
message sent in a group or room is that group or room, not its sender). DingTalk,
LINE, QQ, Synology Chat, Webhook, Weixin and Zalo take such a message out of the
inbox only once the gateway has saved the state that parks it, so a tick that stops
before it has settled a message leaves it to the next tick. The messages of other
chats stay in the inbox for the gateways of
their chats on LINE and Synology Chat; on DingTalk, QQ, Webhook, Weixin and Zalo the
poll discards them. A tick polls once and takes at most 50 messages of its chat, so a
message of that chat that arrives after that poll, or beyond the 50, stays in the inbox for a
later tick, unless on those five adapters a poll for another chat discards it first;
an event that cannot be kept
(the inbox is full or cannot be read or written, or the sign-in was cleared or
replaced meanwhile) is answered 503 for the sender to retry, and an `inbox.json`
that is damaged is left as it is rather than overwritten. A request whose body is
read only after the tick has marked its listener stopped is not handled either and
is answered 503: at once on Linux and macOS, where the stop ends the read of a
connection whose handler had registered it, and otherwise (a handler that had only
just started, every connection on Windows) once the rest of its body has arrived.
Clearing a sign-in removes
its inbox (also Signal's, SimpleX's and Telegram's), and so does replacing it with
another bot, number or endpoint (DingTalk, QQ, Signal, SimpleX, Synology Chat,
Telegram, Weixin, Zalo): what was received for the old sign-in is never handed on as
the new one's. And Discord's first tick
on a channel has no cursor yet and looks back only about one second; the point it
started from is stored as the cursor even when that tick found nothing, so the
following ticks continue from there and serve what arrived in between.

How the individual adapters keep their place between ticks:

- **Slack** reads a backlog in order: from a stored cursor a poll reads the history
  down to that cursor and hands on the oldest batch first, so a burst larger than
  the per-tick limit is served across ticks instead of skipped. A backlog of more
  than 100 pages is read on by the following polls (the cursor then also holds how
  far the reading got). The replies of a thread are read page by page as well.
- **BlueBubbles, Mattermost, Microsoft Teams, Nextcloud Talk and SMS (Twilio)** read
  on from their cursor in the same way: a poll hands on the oldest messages after it,
  so a backlog longer than the per-tick limit is served over the following ticks, and
  only a first poll, which has no cursor, starts at the newest messages. Messages
  created at the same instant as the last one of a batch come with it
  (BlueBubbles, Mattermost, Teams). Mattermost and Teams read the channel back page
  by page until they reach the cursor, for at most 500 pages and 300 seconds; a poll
  that does not reach it serves nothing and leaves the cursor where it was. Twilio's
  list is cut at 5,000 messages; a longer backlog is then read in parts, oldest first.
- **Telegram** gives a bot one stream of updates, and asking for it from an offset
  drops every earlier update for good. A gateway that watches one chat therefore
  keeps the messages of the bot's other chats in the account's `inbox.json` (at most
  1,000) before its cursor passes them, and the gateway of each of those chats takes
  its messages from there. At the cap the oldest messages of chats no gateway watches
  are dropped first, and those of a watched chat only when the watched chats alone
  hold more than the cap. A chat counts as watched once a gateway for it has saved
  its state, which its first tick does. Each trim logs one warning with the number of
  messages it dropped and how many of them were of watched chats.
- **Signal**'s `signal-cli receive` consumes what it returns in the same way: the
  envelopes of other chats that a gateway's poll has just received, the bot's own
  messages excepted, go to the account's `inbox.json`, where the gateway of their
  chat finds them at its next poll that succeeds. That needs a chat and a gateway
  state: a poll with a chat and no state drops them with a warning. A `receive` that
  could not be started or ended, or whose output could not be read, hands on nothing;
  the exit status of `signal-cli` is not looked at, so what it printed is handled even
  when it ended with an error. A poll keeps at most 500 envelopes of chats other than
  its own there and drops by the same rule at the cap. SimpleX keeps the messages of
  its other chats in the account's inbox likewise (at most 1,000 messages in all, the
  same rule).
- **Matrix** polls with the homeserver's `/sync` token as its cursor: only a token
  the homeserver refuses (HTTP 400 other than a rate limit) is dropped, for one full
  sync, while a sync that fails for any other reason (a 429, a proxy's 408, a
  401/403, a 5xx) keeps the token and serves nothing that tick. When a sync returns
  only the newest part of what a room received (a *limited* timeline), the gap back
  to the previous sync is read from the room's history (100 events a page; at most
  500 pages and 300 seconds) before the cursor moves, and a gap that cannot be read
  to its end keeps the old cursor, so the next tick reads it again. A reply the
  homeserver refuses, a 429 included (matrix-nio's own retrying is turned off, so a
  rate-limited send fails at once instead of blocking the tick), or attempted before
  the client is connected, stays in the ledger for redelivery.
- **Google Chat** uses the creation time of the last message it returned as its
  cursor and, while Chat has a further page, the token of that page too, so messages
  created at the same instant as the last one of a page are not left behind; a page
  token Chat no longer accepts (HTTP 400) restarts the listing after the last
  message returned. Messages the connector itself posted (gateway replies and tool
  posts, known by the ID it gave them) start no task.
- **Email** polls unread mail without marking it read; a mail is marked read once
  its task has been handled. Each polled mail is named by the mailbox's
  `UIDVALIDITY`, its UID and the polling account, so its reply, its acknowledgement
  and its follow-ups all refer to that one mail, and a poll starts after the last
  mail it returned and goes round to the oldest unread one, so unread mail that is
  never acknowledged (an unapproved sender's) cannot keep later mail out of the
  batch forever.
- **WhatsApp** polls the bridge's message store with the `timestamp|id` pair of the
  last row it delivered as its cursor and, once it has one, reads the rows past it
  oldest-first, so messages that share one timestamp are not skipped and a burst
  larger than the per-tick limit is delivered across ticks rather than dropped. The
  first, uncursored poll seeds from the newest rows instead (the newest rows by
  `timestamp DESC, id`, up to the limit, delivered in `timestamp, id` order) and
  leaves the cursor on the last row it delivered, so of the rows that share the
  newest timestamp the next poll delivers only the larger ids the first limit had
  excluded, each once.
- **ntfy** polls with the id of the last message it served as its `since` cursor, so
  a gateway tick runs each message once; a cursor an older version left, the unix
  time of the newest message it had seen, makes ntfy serve that second's messages
  again, which are left out before the tick goes on from the id of the last message
  served.

The sources of LINE, Signal, QQ, SimpleX, Synology Chat, Webhook, Weixin and Zalo hand
over each message once. The batch a poll of theirs returned therefore stays parked in the
gateway's state until each of its messages is settled, and what a tick that was
stopped or died midway left unsettled is returned again by a later poll: the next
one that succeeds, which need not be the next tick's (a Signal poll whose `receive`
could not be started or ended, or whose output could not be read, returns nothing,
the parked messages included). What the poll took from the account's inbox leaves it
only after the state that parks it has been saved, so a tick that dies between its
poll and that save leaves those messages in the inbox, where its chat's next poll that
succeeds takes them again unless one of the caps above has dropped them meanwhile or,
on QQ, Webhook, Weixin and Zalo, a poll for another chat has discarded them (of these
adapters only LINE, Signal, SimpleX and Synology Chat keep the messages of other chats);
Signal writes this chat's envelopes to the inbox as well, before it deletes the file
`signal-cli` printed them into. Messages parked for a sign-in that was replaced since
are dropped with a warning instead of being answered through the new sign-in.

**20. What you can send *into* a gateway.** Once the gateway runs, the channel is a
full chat surface: any prompt in this document works there, replies land in the same
chat or thread, and thread follow-ups continue the same conversation. The email
gateway additionally drops mail that marks itself as automated (a no-reply or
mailer-daemon sender address, an `Auto-Submitted` header other than `no`, a
`Precedence` of bulk, junk or list, a `List-Id` header) before the agent sees it, so
an email autoresponder does not answer newsletters and other robots. Per-channel
defaults for gateway tasks
(`channel_model_name`, `channel_max_budget` in the adapter's `config.json`) let
routine chatter run on an inexpensive model — supported on all gateway adapters except
Slack (token-only store) and Google Chat (credential-only store).

**21. GitHub push → ntfy via a webhook route.** The webhook agent verifies inbound
HMAC-signed events and can push them straight through another channel's backend:

> Add a webhook route named "gh-push" with the github signature scheme, secret
> "rotate-me-7f3a", prompt template "Repo {repository.full_name}:
> {head_commit.message}", and deliver_module
> "kiss.agents.third_party_agents.ntfy.ntfy_sea".

Include the (required, nonempty) secret in the prompt, then point GitHub's webhook at
`http://<host>:<port>/hook/gh-push`. `deliver_module` must be the full module path;
deliver-only routes push through that module's backend and answer 202 once it has
taken the event, or 502 on delivery failure. GitHub does not redeliver a failed
delivery by itself: redeliver it by hand or with a script. A failed attempt does not
use up the delivery ID, which a redelivery repeats, so the redelivery is delivered. A
repeat of a delivery that succeeded is answered 200 and delivered no second time only
by the listener that handled it, which remembers the last 256 handled deliveries in
memory; sent to a later tick's listener, it is delivered again. The embedded-server
caveat above applies: the listener accepts events only while a webhook gateway tick is
running.

### Multi-account, budgets, and guardrails

**22. Multiple accounts on any connector, cleanly separated.** Every channel agent
except iMessage (which uses the Mac's Messages app) and WhatsApp (whose bridge is one
program on one local port paired with one phone) supports multiple named accounts — as
well as the default account `default`. (The Govee CLI is single-account too.) Account
names are 1 to 32 lowercase letters, digits, and `_`, starting with a letter or digit
(`channel_accounts.py`; a Slack workspace is named by its folder under `slack/` and is
not held to this rule). The `default` account keeps the connector's existing folder and
vault service; each named account keeps its files under
`<connector>/accounts/<account>/` (Slack keeps `slack/<workspace>/`) and its Muse vault
entry under `<service>-<account>` (`telegram-work`; a named Slack workspace's is
`slack-<slug>-<hash>`). No step from the connector's folder down to a named account's
file (`accounts`, the account's folder, a folder in it, the file itself) may be a
symbolic link: the account is refused instead ("the account 'work' cannot be used: ...
is a link"); Slack's workspace folders are not checked this way. Pick an
account in a prompt, pass
`options='{"workspace": "<account>"}'` to `run_agent` (its `options` argument is a
JSON object written as a string), or use the CLI flags
`--workspace <account>`, `--list-workspaces` (prints the connected accounts, `default`
first; `kiss-slack` prints its workspaces as a table with the status of each token, in
folder-name order after a `default` that has a vault entry and no folder) and
`--delete-workspace <account>` (forgets that account's sign-in on this machine as the
Connectors app's **Delete** does, but leaves its gateway jobs scheduled):

> Using the acme Slack account, post the release notes to #general. Then send the
> summary from my work Gmail account.

Channel runs that use different account names are serialized, whether they are on one
connector or on two, so one account's credentials never leak into another's session.
Every channel run holds an account name for as long as it runs
(`default` when none is given) and the daemon publishes the active one process-wide: a
run whose workspace differs from the one a running channel task holds waits for it (up
to 15 minutes, `channel_workspace.WORKSPACE_WAIT_TIMEOUT_SECONDS`), then fails with
"workspace ... could not be activated ... retry when it finishes" rather than running
against the wrong account. Runs on the same account name overlap freely.

**23. Cheap model for chatter, big model on demand.** Gateway ticks use the
per-channel defaults from example 20; for a task that matters, pick the model in the
chat surface's model picker and the budget in its Settings panel — or say so in the
prompt:

> Using claude-fable-5 with a $2 budget, analyze the last 200 messages in #incidents
> and post a post-mortem outline back to #incidents.

**24. Guardrails are config, not prompts** (Muse tip 4). Prefer the enforced switch
over an instruction: set `"read_only": "true"` in `github/config.json` for a
triage-only bot, keep Postgres in its default read-only mode, and grant Muse-auth
writes per service only when a workflow actually needs them:

> Grant the github service a single-use Muse write permission, then show me the recent
> audit records.

### Other surfaces

**25. Any OpenAI client as a Sorcar frontend.** After the one-time server setup (see
[Infrastructure](#infrastructure-two-extra-surfaces)), point Open WebUI, LibreChat, or
the `openai` SDK (with `base_url`) at the daemon and simply chat: the last user
message of each request becomes a daemon task, the request's `system` and `developer`
messages become the task's system prompt, and the conversation-prefix hash maps each
chat back to the same persistent daemon chat across requests.

**26. Prompts from another agent over A2A.** A peer that fetches your agent card can
send your daemon a message such as "What does your project do?" via JSON-RPC
`message/send`; it queues as a prompt for the gateway runner (embedded-server caveat
above) and the peer polls for the reply. JSON-RPC POSTs require your bearer token when
one is configured (and one must be configured before the server listens on anything
but a loopback address), peer input is never executed, and the per-instance
20-turns-per-`contextId`-per-hour cap prevents two agents from ping-ponging forever.

### Sources

- Meta Muse product page: https://ai.meta.com/muse/
- Meta launch announcement: https://about.fb.com/news/2026/09/introducing-muse-personal-ai-agent/
- Meta Help Center, reminders and scheduled tasks with Muse: https://www.meta.com/help/artificial-intelligence/1484325780075655/
- The Neuron, "How to get started with Meta Muse": https://www.theneuron.ai/explainer-articles/how-to-get-started-with-meta-muse/
- Designs24hr, "How to Use Meta Muse AI for Everyday Tasks": https://www.designs24hr.com/how-to-use-meta-muse-ai/
- AI Agents Library, "Meta Muse AI: How to Use It": https://www.aiagentslibrary.com/blog/meta-muse-ai/
