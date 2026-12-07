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
`[project.scripts]`), used for one-off shell runs, gateway poll ticks, and
infrastructure setup; a shell run needs no `kiss-web` daemon of its own, since the
launcher (`_kiss_web_launcher.run_agent_via_kiss_web`) starts one in-process
daemon per process on a loopback port behind a private endpoint file and removes
that file's directory when the process exits (`atexit`), and the run's reported
summary is the task's text, or `Task failed` for a failed task without one. This
document explains what prompts you can send, on which
surfaces, and what each channel can do.

- [The surfaces: where prompts go](#the-surfaces-where-prompts-go)
- [How a prompt reaches a channel](#how-a-prompt-reaches-a-channel)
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

Every KISS Sorcar surface feeds the same local kiss-web daemon, so the **same
plain-language prompts work everywhere**:

1. **Web / mobile app.** Open the chat page and type your prompt in the chat box
   (`@` completes the paths of files and folders; an image or a PDF you paste, drop or
   pick with **Attach files** in the "…" menu goes along with the prompt; the model
   picker sits next to the input, and the
   per-task budget is the Settings panel's "Max budget per task").  The same page is
   served over a remote tunnel configured in Settings -> **Access my machine from
   the Internet** (Cloudflare quick or named tunnel, Tailscale Funnel, or KISS
   tunnel, enabled once you sign in with Google or Okta and have a remote password)
   — copy the URL and password from that subpanel, or sign in with the same Google
   or Okta account on any phone, tablet, or browser.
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
   it before running the rest, so background talk and sound-alikes are dropped.
   Every task spoken after the wake word runs in one dedicated voice chat, whichever
   chat is on screen (its id is `voice_chat_id` in `~/.kiss/config.json`, drawn on
   first use and shared by every surface of the daemon). Words spoken while that
   chat's task is still running reach it as a message, so you can steer it by voice.
   The exception is a chat on screen that is waiting for your answer to a question:
   what you say after the wake word then answers it. Sorcar replies aloud in the
   language you spoke. The mic button below the chat box is something else: dictation
   without a wake word, which types what you say at the cursor, in English.
3. **Your existing messaging apps.** Once a channel gateway is running (see
   [Always-on gateways](#always-on-gateways) below), any message you send to the bot
   in Telegram, Slack, Discord, email, WhatsApp, ... *is* a prompt: it becomes a
   Sorcar task and the answer comes back in the same chat or thread. Follow-up
   messages in the same thread continue the same conversation.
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
are the daemon defaults unless the caller passes them), and carries that channel's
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
`homeassistant` channel. For multi-account
channels, name the workspace in the prompt ("using the acme Slack workspace, ...") and
Sorcar passes it through; you can likewise ask for a specific model or budget for the
sub-task. Two modules are not channels (`agent_dispatch.available_channels` lists only
the SEAs that derive from `ChannelSea` and do not declare `hidden`): the infrastructure
modules (`a2a`, `oai`) are surfaces, not services you ask Sorcar to act on. Their SEAs
derive from plain `BaseSea`; `a2a` is a session SEA whose tools call peer agents and
stays reachable as `/a2a` or `run_agent(agent="a2a", ...)`, while `oai` declares
`hidden: True` and is set up from a terminal only.

Prompts that span several services also work in a single message: the top-level
session orchestrates, dispatching one channel at a time and passing results between
them. Each dispatched channel session's system prompt tells it to handle only its own service
and never call `run_agent` (it keeps the standard toolset, so this is a prompt rule, not
a tool restriction), so let the session you are chatting with do the coordination — which
it does by default.

A file you attach to the prompt (the web app takes images and PDFs) can be forwarded as
well. The model sees an attachment
inline, but a channel tool takes a file path, so Sorcar writes every attachment to a
file of its own under `attachments/` in the task's scratch directory
(`attachment-<random><ext>`, the extension taken from the MIME type, `.bin` when it has
none) and names the saved paths in the prompt, for the files of the first message and
for those added to a running task alike (`sorcar_agent.save_attachments`). Signal's and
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

## How a channel agent works

A channel agent is **not** an executable agent itself. Every prompt is submitted to
the kiss-web daemon, and the daemon builds a full chat agent with the standard tools
(bash, file editing, browser automation). The channel agent instance is the *carrier*
of channel identity (see `BaseChannelAgent` in `_channel_agent_utils.py`):

- Every channel module (all but the two infrastructure modules, see above) defines
  one SEA class deriving from
  `kiss.agents.seas.base.base_sea.ChannelSea` (`class SlackSea(ChannelSea)`,
  `GmailSea`, ...) with `description(self)`, the one-sentence summary `/xxx help`
  prints; `tools(self, tools)`; and, when its agent class sets
  `channel_system_prompt`, `system_prompt(self, system_prompt)` returning
  `system_prompt + "\n\n" +` that text. The base class is the whole channel
  configuration, so the module defines no `settings()`: `ChannelSea` lays the worker
  defaults (classifier, web tools and memory off; the `create_worktree` and
  `commit_and_merge` tools dropped) under a run in
  `$KISS_HOME/channel_work` that inherits nothing from the calling task and locks
  `work_dir` and the worker keys; the loader
  recognizes a channel by `isinstance(sea, ChannelSea)` and the command registry by
  the base-class name in the source, so the class must derive from `ChannelSea` by
  name (every behaviour is listed in `sea_settings.CHANNEL_BEHAVIOURS`).
  The daemon calls `tools()` with the standard toolset and the method appends the
  channel's tool list: the agent's **auth tools** (always present, e.g. `check_slack_auth`,
  `authenticate_slack`) plus, once authenticated, every public method of the module's
  `*ChannelBackend` class (e.g. `post_message`, `read_messages`, `search_messages`).
  The daemon appends the channel preamble (`sea_apply.CHANNEL_PREAMBLE`: use the
  channel tools directly, never call `run_agent`, never edit source or run tests) to
  the run's **system** prompt before `system_prompt()` adds the channel guidance; the
  task text itself is not modified (the `kiss-<channel>` CLI launcher no longer appends
  `channel_system_prompt` to the prompt either).
- Config lives under `~/.kiss/third_party_agents/<service>/` for the machine owner
  (`$KISS_HOME` overrides `~/.kiss`; a white-label build uses the `home_dir` of its
  `brand.json` instead, so a Seamless Loop install keeps all of this under `~/.s10s/`,
  and every `~/.kiss` path in this document moves with it). For an allowed guest, the
  same per-service directories live under that guest's own store
  (`~/.kiss/users/<slug>/store/third_party_agents/<service>/`, sealed on disk when
  idle), and each channel's config and token paths resolve dynamically per user on
  every call. On Linux for the machine owner, outbound API secrets for the 24
  Muse-covered services (see below) migrate out of those files into the
  `~/.kiss/muse_auth/vault` credential vault on first use; non-secret settings and
  inbound-verification secrets (LINE's `channel_secret`, Zalo's `oa_secret_key`) stay
  in the service directory, and the Google Workspace agents store their token pair
  straight into the vault when they sign in (see *Google sign-in* below). For allowed
  guests, Muse-auth is always off (the vault belongs to the machine owner), so guest
  credentials stay in each guest's private store instead. Because auth tools are always
  available, a not-yet-configured agent can walk you through authentication *in chat* —
  you never
  have to hand-edit `config.json` first.
- A `<name>_sea.py` module whose platform has an inbound message stream also
  defines a module-level `_make_backend()` factory returning its backend, which
  enables **gateway mode** (the channel itself becomes a
  prompt surface) and **scheduled delivery** (a cron job's result lands in the
  channel). API-only services (GitHub, Notion, Gmail, Google Calendar, Docs, Drive and
  Sheets, ...) are outbound-only: they can be acted on, but cannot carry prompts in or
  receive deliveries. Google Chat is the exception among the Google agents: it defines
  `_make_backend()`, so it is a gateway-capable channel.

## Authenticate by chatting

Auth tools are always present, so a fresh, unconfigured channel sets itself up in
conversation:

> Check my GitHub auth; if it's missing, sign me in and store the credential.

You do not have to type such a prompt yourself. The right sidebar's **Connectors** panel
shows a grid of logo tiles, one per channel agent (a service that has no logo shows its
initials), under a status line that reads "N of M connected": connected services come
first, in their brand's colour; the others are
greyed out, with a warning dot when the state could not be checked; and the status line
names the tile under the pointer or with the keyboard focus instead ("Slack: not
connected. Click to connect in a new task"). The daemon probes each user's channels
separately in a short-lived subprocess
(`python -m kiss.agents.third_party_agents.auth_status`; cached per user for 30
seconds, opening an allowed guest's sealed store only for the probe). Inside that subprocess every channel is probed concurrently with a 20-second
deadline: a channel still running when it expires is reported as unknown ("status check
timed out"), as is one whose agent cannot be built. The subprocess itself has 45
seconds; if it fails or overruns, the daemon gets no list at all and serves the last
good result; with none yet, the panel says "Could not check the connectors. Press refresh to
try again." A service enrolled in the Muse
vault counts as connected; a Google service also needs its sign-in record
(`<service>/oauth.json`), because a vault entry alone may be the leftover of an older
install. The probe makes no network call, so it does not ask Google whether the
sign-in is still accepted; `check_<service>_auth` does. Google Chat also counts as
connected when its local `service_account.json` loads, with or without a Google
sign-in. Clicking a greyed tile
opens a new chat that runs a "Connect my *X* app" task
through `run_agent`, which drives the same auth tools described below; the tile then
pulses and cannot be clicked again until the service is reported connected, or for 30
minutes. A finger or a pen cannot hover, so its first tap names the tile and its second
one connects it.

Clicking (or tapping) a connected tile asks what to do with it in an inline question box
that opens in the Connectors grid under the tile's row (not in a notification; Escape
or **Cancel** closes it). For the machine owner, a service with a gateway
mode offers **Use for tasks**, **Disconnect** and **Cancel**; any other connected service
offers **Disconnect** and **Cancel**. **Use for tasks** opens a new chat that sets up an
[always-on gateway](#schedules-and-always-on-gateways) on one of the service's chats: the
agent asks which chat takes the tasks and who may send them (only you unless you say
otherwise; when the service cannot tell senders apart it says so and waits for your
agreement), has the cron agent schedule the gateway, checked every minute, and runs it
once. From then on a message sent in that chat runs as a task on this machine and the
result is posted back there. The tile then carries a small badge, green, or in the error
colour when the last check failed (the status line then says that the channel is failing).
Clicking a badged tile asks whether to **Stop channel**, which removes the gateway's
scheduled job; of a failing channel the question also quotes what the last check
reported. **Disconnect** stops the channel too, then runs the service's
`clear_<service>_auth` tool: the sign-in stored on this machine is forgotten and the
account at the service is left alone. Always-on gateway jobs belong to the machine owner
only; for an allowed guest, connected tiles show no gateway badges and offer only
**Disconnect** (which clears only that guest's own credential) and **Cancel**. While a **Stop channel** or a **Disconnect** is
under way the status line says so ("Disconnecting Slack…") and the refresh button turns,
whatever the panel's regular checks repaint meanwhile, and a click on a connected tile
asks nothing until it is done. If it fails, the line says why, in the error colour, until
a later check brings news (a tile changed, or the check itself failed) or you start
another action; pointing at a tile, or moving the keyboard focus to one, shows that
tile's line instead.

Each channel's `check_<service>_auth` returns setup instructions when unconfigured,
and several channels go further with a guided sign-in. Three styles exist, and in
every one your secrets stay in your hands — the agent never types or asks for
your password or 2FA code. Everything else the agent does itself where it can.

For the machine owner, the sign-in page or developer portal opens in **your own
browser**, the one you are signed in to everything with
(`kiss.core.browser_handoff.open_for_user`). For an allowed guest, `open_for_user`
never opens the owner's Chrome, default browser, or streamed Browser tab: it returns
`NOT_OPENED` (the empty string), so the caller hands the sign-in URL to the guest in
chat to complete on their own device (and paste back any loopback callback URL or token
needed). For the owner, each place is tried in this order and the first that works is
used:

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
   you can follow it from another device (`kiss.agents.sorcar.chrome_mirror`).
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
   step is skipped in Docker, on Linux without a display and with `KISS_HEADLESS=1`.
4. The **Browser tab**, the browser the daemon streams to the web app, for what is
   left: a sign-in that does end on such a redirect, which only a browser on the
   daemon's machine can follow, or a local file such as a QR-code page, while the
   daemon is watched only from such a device; and any page when the default browser
   was skipped or could not be opened. The agent completes the page
   there as well, in front of you, with its own browser tools: its `go_to_url` of the
   page's URL puts it on that very tab (no second tab, and the page is not loaded
   again), it presses what it can and asks you only to type a secret into the tab, and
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

"Your" browser is the one of the machine you sit at. When the chat tab is bound to a
registered machine (added with `/machine add`, picked in the chat header's machine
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
  until the approval lands). WhatsApp has its own variant of this:
  `start_whatsapp_bridge` + `get_whatsapp_qr_code` open a pairing QR page that you
  scan from the phone, and `wait_for_whatsapp_pairing` waits for the scan.
  GitHub, Microsoft Teams, Slack and Discord sign in through *public* OAuth apps
  (device flow for GitHub and Teams, PKCE with the fixed loopback redirect
  `http://localhost:53682/callback` for Slack and Discord): no client secret exists,
  you sign in and click Allow. `_oauth_apps.py` is where the KISS-owned apps' client
  IDs are embedded; in this checkout those entries are still empty, so
  `authenticate_<service>` answers with the `KISS_<PROVIDER>_CLIENT_ID` variable to
  set; that variable overrides an embedded ID as well, for example with an app you
  registered yourself (the module docstring lists the settings such an app needs). Microsoft Teams additionally requires
  Muse-auth: its delegated token pair must live in the vault for the daemon to
  refresh it, so with `KISS_MUSE_AUTH=0` — and for allowed guests, since the Muse
  vault belongs to the machine owner — the Teams sign-in refuses. A
  Slack or Discord sign-in yields a *user* token: Slack acts as you (its posts appear
  under your name, and in channel mode it answers other people, not messages you
  wrote yourself), and Discord can list your servers and post to the one channel you
  pick at sign-in (its message reading and channel mode still need a bot token, which
  Discord issues only to the app owner). Twitch still needs an OAuth app of your own; calling
  `authenticate_twitch` without the client ID opens its app-registration page.
- **MCP servers with OAuth** (Notion, Linear, Asana, Zoom and any remote MCP server).
  Sorcar's `connect_mcp_server(name)` tool (or `python -m kiss.agents.sorcar.mcp_oauth
  <name>`) runs the MCP authorization flow directly against the server: the client
  registers itself (CIMD or dynamic registration), the page opens as described above
  (the agent clicks Allow in your Chrome or in the Browser tab, else you sign in and
  click it), and the tokens land in `~/.kiss/mcp_auth/<server>.<digest>.json` for the
  owner, or `mcp_auth/<server>.<digest>.json` inside an allowed guest's private store
  (one file per server name and URL, the file naming its URL), where later runs refresh
  them. For an allowed guest, the OAuth flow starts no loopback listener and opens no
  owner browser: the agent prints the sign-in URL so the guest approves access on their
  own device, copies the complete `http://localhost:...` callback address (carrying
  `code=` and `state=`) from their browser, and pastes it into chat for
  `finish_mcp_server_connect(name, callback_url=...)`. Allowed guests can only connect
  servers at public addresses (via the guard proxy). The flow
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
  saved as that client on the first `authenticate_<service>` or `clear_<service>_auth`
  when no other is configured, so nobody creates a second one.
  With a client in place, `authenticate_<service>` starts the authorization-code flow
  with PKCE on the loopback redirect `http://localhost:53682/callback`, asks only for
  the scopes that service's tools need, and opens Google's consent page as described
  above; the account is picked and Allow is clicked there (by the agent in your Chrome
  or in the Browser tab, else by you), and `finish_<service>_auth` stores the token
  pair (answering `pending`
  until the approval lands, and refusing a grant with a permission unticked). For an
  allowed guest (or any PKCE loopback sign-in — Slack, Discord, or Google — where no
  loopback listener is started), the guest opens the consent link on their own device,
  copies the full `http://localhost:53682/callback?...` URL after clicking Allow, and
  pastes it into chat; the agent then passes that URL to
  `sign_in_callback(callback_url)` and calls `finish_<service>_auth()` (with no
  arguments) to exchange the code and store the token in the guest's private store. Each
  service has its own pair: in the Muse vault when Muse-auth is on, where the daemon
  refreshes it and the agent process holds only a surrogate, otherwise in
  `<service>/oauth.json` (0600), refreshed by the agent. A pair stored in the file
  moves into the vault the first time the service is used with Muse-auth on; after
  switching Muse-auth off, sign in again.
  `clear_<service>_auth` forgets that one service on this machine and revokes nothing
  at Google, where one revocation would cancel the grant of all six; you remove the
  access itself at https://myaccount.google.com/permissions.
  Once a sign-in is stored, `check_<service>_auth` asks whether Google still accepts
  it (`_google_oauth.connection_status`; an access token that has not expired answers
  without a round trip): `ACTIVE` answers "connected", and so does a check that could
  not be made (`UNKNOWN`); `EXPIRED` (Google refused the refresh token) instead tells
  the agent to run `authenticate_<service>` and `finish_<service>_auth` again before
  touching any other tool, so an expired sign-in is not worked against for several
  steps. The same status is exposed as a module-level `connection_status()` in each of
  the six `*_sea.py` modules, which the cron scheduler calls before a scheduled prompt
  job that names the service (see [Schedules](#schedules-and-always-on-gateways)).
  Google Chat has two conditions of Google's own: the Chat API serves Google Workspace
  accounts only, and sending or changing anything needs a Chat app (name, avatar URL,
  description) configured in the client's Cloud project; reading does not. Google Chat
  can instead act as a Chat bot via
  `authenticate_googlechat_service_account(service_account_json_path="")`, which reads a
  service-account JSON key file (copying it into the user's Google Chat store, or using
  the stored key when empty; allowed guests may supply any readable key file inside their
  allowed directories).
- **Portal hand-off with token paste-back** (the API-key channels such as Brave,
  Notion's REST agent, Firecrawl, Twilio, LINE, Feishu, QQ, Weixin, Zalo, Telegram;
  Overleaf, which has no OAuth or public API, is the same flow with the
  `overleaf_session2` browser cookie pasted back instead of a token).
  `check_<service>_auth` opens the provider's developer portal as described
  above. In your Chrome or in the Browser tab the agent creates the key there and
  reads it back; elsewhere it tells you the steps, and you create the key and paste
  it back. The agent never drives the portal in its own headless
  browser, where you are signed in to nothing.

Do interactive auth from a chat surface — the agent may need to ask you questions,
and the chat panel is where you answer them.

One caveat: backend tools are snapshotted when a session starts, so the session that
stores a fresh token cannot call the new backend tools itself. Send the real work as
your **next** prompt:

> List my open pull requests and write them to ./prs.md.

## Credential isolation (Muse auth)

For the machine owner on Linux, credentials for the 24 Muse-supported services are
isolated by default behind a Meta-Muse-style security boundary implemented in the
`muse_auth/` package (Muse-auth is always disabled for allowed guests regardless of
`KISS_MUSE_AUTH`; guest tokens live in each guest's private sealed store instead): legacy
tokens auto-migrate into a vault owned by a local auth daemon on first use (a one-time
hand-off of the real credential through the agent process), after which ordinary
boundary-routed requests carry only opaque surrogate tokens that the daemon swaps for
the real ones at the network edge, and every boundary-routed request is checked against
the service's host allowlist (one deliberate exception: bodyless GET/HEAD redirect hops
are followed after stripping credentials, even off-allowlist), classified read vs.
write, and checked against an allow/deny/ask policy. Reads are allowed by default;
writes ask for a grant. The audit log records the Sentinel's allow/deny/ask decisions —
not whether the network call afterwards succeeded.

Covered services: `slack`, `github`, `notion`, `discord`, `homeassistant`, `firecrawl`, `brave_search`, `ntfy`, `govee`,
`line`, `mattermost`, `msteams`, `nextcloud`, `synology`, `telegram`, `twitch`, `zalo`,
`bluebubbles`, and the six Google services (`gmail`, `google_calendar`, `google_drive`,
`google_docs`, `google_sheets`, `googlechat`): the 24 entries of `SERVICE_HOSTS` in
`muse_auth/_common.py`. Other channels keep their legacy direct-credential path. A
Google vault entry counts only together with the sign-in record its agent wrote
(`<service>/oauth.json`): an entry an older version left without one is ignored by
the agent and the Connectors panel and signs no request. `clear_<service>_auth`
removes the service's vault entry whether Muse-auth is on or off in the process
that clears.

The boundary is managed with `python -m kiss.agents.third_party_agents.muse_auth`
(verbs: `status`, `import SERVICE`, `grant SERVICE read|write`,
`revoke SERVICE`, `export SERVICE`, `clear SERVICE`, `audit`, `daemon`, `stop`) —
you can run it yourself or simply ask Sorcar to do it:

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
(`enroll_credential`, also used by the Twitch and Discord user sign-ins, and by
`authenticate_firecrawl`, which enrolls the pasted API key together with its
self-hosted `base_url` so the key and the host it is bound to never disagree): a failed
metadata write leaves the vault untouched, and a store that did not land puts the
previous file back — the daemon's `generation` op (protocol v8; every store issues a
new nonce, a token refresh keeps it) tells whether it landed even when the reply
was lost — so the metadata and the credential never disagree.
The daemon starts on demand, and only for a request: a channel agent wires
its vault-backed client on the first request it serves (under a per-agent lock, so
concurrent first requests share one client), not when it is built for its tool list,
and the enrollment probes (`vault_has_credentials`, which an agent calls to decide
whether to expose its backend tools, and `enrolled_services`, behind `auth_status`
and the Connectors panel) read the vault directory on disk, so `sea lint`,
a tool-list build or a status probe never launches a daemon; agents that find none
serialize the start behind `~/.kiss/muse_auth/spawn.lock`, so concurrent agents
never race to launch two, and a running daemon exits on its own as soon as its
`~/.kiss/muse_auth` state directory is deleted (a temporary home torn down), so it
never re-creates a removed directory from its periodic sweep of stale pending files.
`grant SERVICE write` defaults to a single-use grant (`--scope once`); use `--scope ttl --ttl 3600`,
`--scope session`, or `--scope perpetual` for a standing one. Opt out with `KISS_MUSE_AUTH=0` in `~/.kiss/api_keys.env` (for allowed guests,
Muse-auth is always off and the owner's vault is never consulted).

## Agent catalog

The **Name in prompts** column is the canonical channel name; say it (or any spacing /
casing variant) in your prompt to target the channel. Config paths are relative to
`~/.kiss/third_party_agents/` (override the root with `$KISS_HOME`; Slack's
per-workspace token store, `slack/<workspace>/token.json`, follows the same root,
resolved on every call). Token locations name the legacy
(non-Muse) files: on Linux with Muse enabled, the secret moves into the vault on first
use and the legacy file is removed. "Gateway" marks the modules with `_make_backend()`
— they can carry inbound prompts and receive scheduled deliveries. Tool names are the
exact callables the dispatched session sees, i.e. what your prompts can make the
channel do; every agent also gets its auth tools (`check_<service>_auth`,
`authenticate_<service>`, `clear_<service>_auth`, plus the service-specific sign-in
helpers noted below, such as `finish_<service>_auth` and the browser-setup tools).

### Messaging and device channels (32)

| Agent | Name in prompts | Gateway | Auth / config | Backend tools |
| --- | --- | --- | --- | --- |
| BlueBubbles (iMessage via a Mac server) | `bluebubbles` | yes | server URL + password, `bluebubbles/config.json` | `list_chats`, `get_chat`, `get_chat_messages`, `post_message`, `get_server_info`, `mark_chat_read` |
| DingTalk group robots | `dingtalk` | yes | robot webhook (+ optional `secret`, `outgoing_token`), `dingtalk/config.json` | `post_message`, `post_markdown` |
| Discord | `discord` | yes | click-Allow sign-in through the KISS Discord app (`authenticate_discord`, `finish_discord_auth`; user token + one webhook channel), or `authenticate_discord(bot_token=...)` for bot-only features, `discord/config.json` | `list_guilds`, `list_channels`, `get_channel`, `get_channel_messages`, `post_message`, `edit_message`, `delete_message`, `add_reaction`, `create_thread`, `list_guild_members`, `create_invite` |
| Email (any IMAP/SMTP mailbox) | `email` | yes | IMAP host + SMTP host + address + app-password, `email/config.json` | `send_email`, `list_unread_emails`, `read_email`, `mark_email_read` |
| Feishu / Lark | `feishu` | yes | `app_id` + `app_secret`, `feishu/config.json` | `send_text_message`, `reply_message`, `delete_message`, `list_messages`, `list_chats`, `get_chat`, `get_user_info` |
| Gmail | `gmail` | no | Google sign-in (`authenticate_gmail`, `finish_gmail_auth`), sign-in record in `gmail/` | `get_profile`, `list_messages`, `get_message`, `send_email`, `reply_to_message` (`draft_only=True` saves the reply as an in-thread draft instead of sending it), `create_draft` (given a `thread_id` it becomes an in-thread reply draft, with the recipient, subject and `In-Reply-To`/`References` headers resolved from the thread's newest message when omitted), `trash_message`, `untrash_message`, `modify_labels`, `list_labels`, `create_label`, `get_attachment`, `get_thread` |
| Google Chat | `googlechat` | yes | service account (`authenticate_googlechat_service_account`) or Google sign-in with a Workspace account (`authenticate_googlechat`, `finish_googlechat_auth`), `googlechat/` | `list_spaces`, `get_space`, `list_members`, `list_messages`, `get_message`, `post_message`, `update_message`, `delete_message`, `create_space` |
| Home Assistant | `homeassistant` | no | `base_url` + long-lived token, `homeassistant/config.json` | `ha_get_states`, `ha_call_service`, `ha_list_services`, `ha_get_history`, `ha_render_template`, `ha_fire_event` |
| iMessage (macOS AppleScript) | `imessage` | no | local Messages app, `imessage/config.json` | `send_imessage`, `send_attachment`, `list_conversations`, `list_messages` |
| IRC | `irc` | yes | server/nick (+ NickServ), `irc/config.json` | `connect_irc`, `join_irc_channel`, `leave_channel`, `post_message`, `send_notice`, `get_topic`, `set_topic`, `kick_user`, `whois`, `identify_nickserv` |
| LINE | `line` | yes | channel access token, plus the channel secret for the gateway (webhook events are verified with it; without one the gateway does not start), `line/config.json` | `push_text_message`, `reply_message`, `get_profile`, `get_quota`, `leave_group`, `push_image_message` |
| Matrix | `matrix` | yes | browser sign-in via the homeserver's OAuth 2.0 device grant (`authenticate_matrix(homeserver_url)`, `finish_matrix_auth`; matrix.org and other MAS-backed servers; the agent renews the short-lived token itself) or a hand-supplied access token (matrix-nio), `matrix/config.json` | `list_rooms`, `join_room`, `leave_room`, `send_text_message`, `send_notice`, `get_room_members`, `invite_user`, `kick_user`, `create_room`, `get_profile`, `refresh_if_needed` (renews an OAuth-issued token) |
| Mattermost | `mattermost` | yes | server URL + personal access token, `mattermost/config.json` | `list_teams`, `list_channels`, `get_channel`, `list_channel_posts`, `create_post`, `delete_post`, `get_user`, `list_users`, `create_direct_message_channel`, `add_reaction` |
| Microsoft Teams | `msteams` | yes | browser sign-in via the Entra device code flow through the KISS multi-tenant app (`authenticate_msteams()`, optional `tenant_id`; `finish_msteams_auth`; delegated token refreshed by the Muse daemon, so Muse-auth must be enabled), `msteams/config.json` | `list_teams`, `get_team`, `list_channels`, `list_channel_messages`, `post_channel_message`, `reply_to_message`, `list_chats`, `post_chat_message`, `list_team_members` |
| Nextcloud Talk | `nextcloud` | yes | browser sign-in via Login Flow v2 (`authenticate_nextcloud(url)`, `finish_nextcloud_auth`; app password issued by the server) or username + app password, `nextcloud/config.json` | `list_rooms`, `get_room`, `create_room`, `list_participants`, `list_messages`, `post_message`, `set_room_name`, `delete_message`, `revoke_app_password` |
| Nostr | `nostr` | no | private key, optional relays (default `wss://relay.damus.io`; an explicitly empty relay list is refused, and publishing with none configured fails; pynostr), `nostr/config.json` | `publish_note`, `publish_reply`, `send_dm`, `get_profile`, `set_profile`, `list_relays`, `add_relay`, `remove_relay` |
| ntfy pub-sub | `ntfy` | yes | `topic` (+ optional `server`, `token`), `ntfy/config.json` | `publish_notification`, `poll_topic` |
| Phone control (Android companion app) | `phone` | yes | device IP + optional port/API key of the companion REST app, `phone/config.json` | `send_sms`, `make_call`, `end_call`, `list_sms_conversations`, `get_sms_messages`, `get_call_log`, `get_device_info`, `list_notifications`, `dismiss_notification`, `send_notification_reply` |
| QQ bot platform | `qq` | yes | app id/secret (Ed25519 webhook), `qq/config.json` | `send_group_message`, `send_c2c_message` |
| Signal (signal-cli) | `signal` | yes | link like Signal Desktop: `authenticate_signal()` runs `signal-cli link` and shows a QR code to scan from the phone, `finish_signal_auth` records the account; or an already registered signal-cli number, `signal/config.json` (owner-only connector SEA; not in `GUEST_CONNECTORS`) | `send_signal_message`, `receive_messages` (signal-cli prints straight into a file under `signal/received/`, one message per line, so what it printed is kept when it is stopped at the deadline or by a Stop of the call, when a byte is not UTF-8 and when a line is not JSON; every result with a message names that file and shows as many of its lines as fit in one result; the tool never deletes a file that holds a message, so delete the files in `signal/received/` that are no longer needed), `send_attachment`, `list_contacts` (each contact's `number`, saved `name`, `profile_name` and `username`), `update_contact` (saves or renames a contact, so it can be messaged by that name), `list_groups`, `create_group` (a group with the account's owner in it; returns its `group_id`). A recipient (and a gateway's `--channel`) may be a phone number, a group id (sent with `-g`) or the account's own number (Note to Self); since the gateway runs on a device linked to the owner's account, the owner's own messages from their phone in that group or Note to Self count as the owner's (allow-list `--allow-users` with the owner's number). A gateway's `receive` prints into a file `signal/received/gateway-*.jsonl` as well, read once signal-cli has ended or has been stopped at its 30 s deadline, so a stop loses no message that signal-cli had printed; the file is deleted, when it can be, as soon as all its lines have been handed to the gateway as printed; one that is still there is never read again and, unless it merely could not be deleted, holds what was not handed on as printed (a line that is not JSON or not UTF-8, a tick that was interrupted or killed) |
| SimpleX Chat | `simplex` | yes | local `simplex-chat -p 5225` WebSocket, `simplex/config.json` | `send_simplex_message`, `list_simplex_contacts`, `get_simplex_address` |
| Slack | `slack` | yes | click-Allow sign-in through the KISS Slack app with PKCE (`authenticate_slack`, `finish_slack_auth`; rotating user token refreshed by the Muse daemon); one credential set per workspace | `list_channels`, `read_messages`, `read_thread`, `post_message`, `update_message`, `delete_message`, `list_users`, `get_user_info`, `create_channel`, `invite_to_channel`, `add_reaction`, `search_messages`, `set_channel_topic`, `upload_file`, `get_channel_info` |
| SMS / voice (Twilio) | `sms` | yes | account SID + auth token + from number, `sms/config.json` | `send_sms`, `send_mms`, `list_messages`, `get_message`, `list_phone_numbers`, `get_account_info`, `send_whatsapp_message`, `create_call`, `list_calls`, `get_call`, `cancel_message` |
| Synology Chat | `synology` | yes | incoming/outgoing webhooks, `synology/config.json` | `post_message`, `send_file_message` |
| Telegram | `telegram` | yes | @BotFather bot token, `telegram/config.json` | `send_text`, `send_photo`, `send_document`, `edit_message_text`, `delete_message`, `pin_message`, `unpin_message`, `get_chat`, `get_chat_members_count`, `get_chat_member`, `ban_chat_member`, `unban_chat_member`, `get_updates`, `send_poll`, `forward_message` |
| Tlon / Urbit | `tlon` | no | Eyre HTTP server + code, `tlon/config.json` | `list_groups`, `list_channels`, `get_messages`, `post_message`, `get_profile`, `poke`, `scry` |
| Twitch | `twitch` | no | browser sign-in via the device code grant (`authenticate_twitch(client_id)`, `finish_twitch_auth`; rotating refresh token kept by the Muse daemon) or client ID + OAuth access token (all calls, chat included, via Helix), `twitch/config.json` | `get_stream_info`, `get_channel_info`, `get_user_info`, `get_chatters`, `send_chat_message`, `ban_user`, `search_channels`, `get_clips`, `create_clip` |
| Webhook routes (inbound HMAC webhooks) | `webhook` | yes | listener `port` (routes added via `add_webhook_route`), `webhook/config.json` | `add_webhook_route`, `remove_webhook_route`, `list_webhook_routes` |
| WeCom group robots | `wecom` | no | robot webhook, `wecom/config.json` | `post_message`, `post_markdown` |
| Weixin / WeChat Official Accounts | `weixin` | yes | app id/secret, optional callback token (enables callback verification), `weixin/config.json` | `send_text_message`, `get_user_info` |
| WhatsApp (personal, QR-paired bridge) | `whatsapp` | yes | whatsapp-mcp Go bridge (auth tools also: `start_whatsapp_bridge`, `get_whatsapp_qr_code`, `wait_for_whatsapp_pairing`, `stop_whatsapp_bridge`), `whatsapp/` (owner-only; refused for allowed guests) | `search_whatsapp_contacts`, `list_whatsapp_chats`, `get_whatsapp_chat`, `get_whatsapp_direct_chat_by_contact`, `get_whatsapp_contact_chats`, `get_whatsapp_last_interaction`, `list_whatsapp_messages`, `get_whatsapp_message_context`, `send_whatsapp_message`, `send_whatsapp_file`, `send_whatsapp_audio_message`, `download_whatsapp_media` |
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
through another channel's backend (`deliver_module` routes). Synology Chat's webhook
token moves from the webhook URL into the Muse vault on first use and is scrubbed from
`synology/config.json`, which keeps a `muse` marker; a marked config whose vault entry
has since gone (after `muse_auth clear synology`) does not fall back to sending without
the token: the first request fails with "Synology webhook token missing from the Muse
vault; reauthentication required (authenticate_synology with the webhook URL including
its token)." until you run `authenticate_synology` again with the full webhook URL.
Microsoft Teams' `list_*` tools report a Graph error as `{"ok": false, "error": ...}`
instead of an empty list, and `poll_messages` skips Graph system events
(`messageType != "message"`) and tolerates null `from`/`user` fields on app-posted
messages.

**Allowed-guest channel limits**: Guest tasks may load only the 28 connectors listed
in `sea_commands.GUEST_CONNECTORS` (Python socket-based services whose shared
HTTP/network helpers keep guest traffic to public addresses). Connectors that read an
OS-account store (`imessage`, `whatsapp`, `overleaf`), spawn external helper programs
(`signal`, `muse_auth`), or listen on a port / use C libraries or unguarded protocols
(`postgres`, `email`, `irc`, `webhook`, `a2a`, `oai`, `synology`, `dingtalk`, `line`,
`qq`, `weixin`, `zalo`) are refused for allowed guests before instantiation, and
Microsoft Teams refuses guest sign-in because it requires the owner's Muse vault.
`simplex` is in `GUEST_CONNECTORS`: a guest cannot reach the owner's default loopback
`simplex-chat` server, but can configure a reachable public WebSocket URL. Across
allowed connectors, guest outbound HTTP/network connections remain restricted to public
addresses (never relaxed by `guest_tcp_ports`, which applies to direct sandbox TCP
access), and file arguments (attachments, downloads, uploads, Google Drive reads/writes,
Google Chat service-account key files) are confined to the guest's allowed folders.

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
mode only) has none. `pg_query` always returns one complete JSON document: at most
`max_rows` rows, each text cell (strings, and the `str` rendering of values JSON has no
type for: bytes, decimals, timestamps, UUIDs) cut at 2,000 characters while `NULL`,
booleans, numbers, arrays and JSON/record cells pass through uncut, and `truncated` is
true when either limit cut something (results are no longer clipped at 8,000
characters, so the JSON never ends mid-row; the `pg_list_*`, `pg_describe_table` and
`pg_explain` results are not clipped either). GitHub's `read_only: "true"` config key
blocks every mutating `gh_*` tool.

### Infrastructure: two extra surfaces

Neither of these two modules is listed as a channel (their SEAs derive from `BaseSea`,
not `ChannelSea`, and `oai` is `hidden`) — they are not services you ask Sorcar to act
on, but ways for *other software* to send prompts to your daemon. Both are restricted
to the machine owner; allowed guests cannot configure or use `oai` or `a2a`.

- **OpenAI-compatible server** (`oai/oai_sea.py`). Turns kiss-web into an
  OpenAI-style backend: unauthenticated `GET /v1/models` and `POST
  /v1/chat/completions` (requires Bearer `api_key`). Point Open WebUI, LibreChat, or
  any `openai` SDK script at it and every user message typed there becomes a daemon
  task; system messages become the task's system prompt, and a hash of the message
  prefix maps each conversation back to the same persistent daemon chat across
  requests (`chat_map.json`). A one-time configure-and-serve setup from a terminal is
  required (see the module docstring); after that the connected client is just another
  chat surface.
- **A2A (Agent-to-Agent protocol)** (`a2a/a2a_sea.py`). Inbound, it embeds an HTTP
  server publishing this agent's card at `/.well-known/agent-card.json` and queues
  peer messages as prompts for the channel runner; outbound, its tools
  (`a2a_discover`, `a2a_call`, `a2a_get_task`) let a session talk to a remote peer.
  Peer input is treated as untrusted text (queued, never executed); an optional bearer
  `token` gates inbound JSON-RPC POSTs (the agent card `GET` is public); a
  20-messages-per-`contextId`-per-hour cap (per backend instance) stops ping-pong
  loops; inbound JSON-RPC requests land in `a2a_audit.jsonl`. Config:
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
whole context in one call: the task's status, model, spend and the sub-agents it
dispatched, the newest 8k characters of the task's progress log (`<scratch dir>/PROGRESS.md`,
rebuilt from its persisted `Write` and `Edit` calls to a `PROGRESS.md` or `PROGRESS_LOG.md`
file rather than read from disk, newest write wins), and its digested
transcript entries oldest first, the whole text capped at 60k characters by dropping the
oldest entries. The class's `system_prompt()` swaps the system prompt for the compact SYSTEM_LITE prompt (the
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
asked about. The task-info panel's Task Progress update (`src/kiss/server/task_update.py`)
is the same agent answering a fixed question, on a schedule while the panel is on screen
and at once on its refresh button; each run is charged to the task. The question also
asks for an estimate of the time left, which the panel shows and counts down.
No configuration or credentials are involved.

> /ask Which files has this task modified so far, and why did the last test run fail?

### Home lights (Govee)

`govee.py` is a small helper for Govee smart lights (the Developer API), not a channel
agent — but it is Muse-auth covered and it is the preferred way to act on home lights.
This repository's `AGENTS.md` tells every session to use it for light actions, so
plain prompts on any surface just work:

> Turn off the living room lamp.

> Set the living room lamp to 40% brightness and a warm 2700K white.

> List all my Govee devices and their current state.

It can list devices, query state, switch on/off, set brightness (1–100), set an RGB
color, and set a color temperature in kelvin. The key comes from `$GOVEE_API_KEY` and
is enrolled into the Muse vault on first use; device-state queries classify as reads,
`/device/control` calls follow the write policy.

## Writing good prompts — tips from Meta Muse

Meta's Muse personal agent (launched September 8, 2026) popularized a set of habits for
delegating work to an agent that acts on your behalf. KISS's channel agents follow the
same trust architecture Muse does — a credential vault held by a separate daemon
(day-to-day API calls see only surrogate tokens), a Sentinel policy that allows reads
and asks before writes, and an audit log — so Muse's prompt-writing guidance transfers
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
   KISS Sentinel enforces exactly this split — reads proceed silently, writes ask —
   which also keeps approvals meaningful instead of becoming a button you tap without
   reading.
6. **Anchor schedules in plain language with exact times, and name them.** Muse's
   reminder help center uses "Remind me to call the dentist tomorrow at 10am" and
   "Every Monday at 9am, remind me to submit my timesheet", then cancels by name
   ("Cancel my dentist reminder"). Phrase scheduled prompts to Sorcar the same way: a
   name, an exact schedule, a bounded prompt, a delivery target. Cron expressions and
   timestamps without a UTC offset are read as Pacific time (`America/Los_Angeles`,
   PDT or PST), not UTC; a timestamp with an offset keeps its instant, and intervals
   are zone-free. Say "9am Eastern" and the cron agent converts it to Pacific before
   storing the job.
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
the sidebar's Connectors panel, which submits an equivalent prompt for you in a new chat):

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

(The Muse write policy still gates Govee's `/device/control` calls; run this from a
workspace whose `AGENTS.md` points at `govee.py`, as this repository's does.)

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

The built-in cron agent understands plain-language schedules (wall-clock times are
Pacific, `America/Los_Angeles`, unless a timestamp carries its own offset; the job
listing shows next-run times in Pacific too); the
kiss-web daemon ticks the scheduler automatically, and a job's result can be delivered to any
gateway-capable channel (25 of the 32 messaging channels; a `[SILENT]` or `NO_REPLY`
result of a run that succeeded suppresses delivery, while a run that failed with such a
result, or with none, is delivered as the error `Task failed`). Jobs due at the same time run concurrently, each in its
own scratch directory (`~/.kiss/cron/runs/<job_id>-<random>`, removed when the run
ends, whatever the outcome, except for a prompt job whose task may still be running —
the connection to the daemon was lost while the task ran, or the run timed out and the
daemon never confirmed the stop — where the directory is kept, since the task may still
use it, and the recorded error names it); the daemon's scheduler tick never waits for a
long job, and a job whose previous run is still in progress in that scheduler is not
started again until it finishes. A stored job whose schedule or `next_run_at` the tick
cannot read is disabled and skipped (`cron_agent._disable_malformed`: `last_status`
`error`, the parse error in `last_summary`) and the other due jobs still run.
Like cron, the scheduler never catches up on occurrences that passed while no daemon
was running (stopped, restarted by an install, or the machine asleep): a repeating job
found more than ten minutes overdue (`cron_agent.MISSED_RUN_GRACE_SECONDS`) is
rescheduled from now without running, so a daemon back after a day does not fire every
daily job at once; a one-shot job is exempt and runs late rather than never. A
job that must work inside a specific project ("run the tests in ~/proj every night and
fix them") names that directory instead; a prompt job in a Git repository isolates
its changes in a worktree and merges them back with its own `create_worktree` /
`commit_and_merge` tools, like a chat task. A run is stopped
once it exceeds the job's timeout (default one hour for a prompt job, ten minutes for a
command); a `max_budget` or `timeout` given when a job is created
(`cron_agent._parse_amount`) must be a finite number of at least zero, empty or zero
meaning the default, and anything else refuses the job. A poll that should stop once it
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
left as a silent gap in the log. A command job runs in its own process group with an
empty stdin (nobody answers an unattended command) and a marker variable
`KISS_CRON_RUN_<hex>=1` in its environment that no other process has: when the run
is killed, the descendants that left the process group and the parent chain (a
`setsid` child of a shell that has exited) are found by that mark in `/proc` and
killed too (`cron_agent._kill_marked`, Linux only). Its `PATH` is the scheduler's own
followed by the scripts folder of the scheduler's interpreter
(`cron_agent._command_path`), so the `kiss-<channel>` launcher of a gateway tick is
found also when the daemon was started by its full path, and a program the scheduler's
`PATH` already finds is still the one that runs. Its environment also carries
`KISS_CRON_JOB=1`: a task the command starts through `sorcar.run()` (a scheduled
script) is recorded as a cron run, which the CHATS list hides unless the Cron tasks
row of its Filter and group menu is set to Shown, while the same script run by hand
gets an ordinary row. The tasks of a
gateway tick are the exception: they answer a person's message and stay listed.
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
child reports the blocker in its summary and finishes. The daemon decides that a run is
unattended from the task text as submitted (the cron preamble at its start, or the
child preamble at its end) and stamps the verdict on the agent before any SEA
`prompt()` rewrites the text, so a scheduled slash command whose SEA replaces its task
(`/recommendations`) still refuses `ask_user_question` (`cron_agent.is_unattended`).

What a prompt job's run is given, and what the scheduler does around it
(`cron_agent.py`, `cron_prompt_sea.py`):

- *Run context.* The prompt the run sees is the unattended preamble, then a
  `# Run context` block, then your text. The block states the current time (in the
  schedule zone, Pacific `America/Los_Angeles` (`SCHEDULE_TZ`), with the UTC time in
  parentheses), the schedule, the **window start** the run is expected
  to cover, the previous attempt's time and status, the tail (last 1,500 characters)
  of the previous result, and that the runner itself appends the final summary to
  `$KISS_HOME/cron/output/<job-id>.md` ("do not write a log"). A slash-command prompt
  job (`Every morning run /slack ...`) gets the same block in front of its argument.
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
  set"). A plain prompt job runs the bundled `cron_prompt_sea.py`, whose
  system prompt is the short `SYSTEM_LITE` base plus the cron run rules rather than
  the full `SYSTEM.md`.
- *Connector pre-flight.* Before dispatching a prompt job whose text names a
  Google service (gmail, google calendar/gcal, google docs/gdocs,
  google drive/gdrive, google sheets/gsheets, google chat/googlechat), the scheduler
  calls that SEA's `connection_status()`; unless the sign-in is `ACTIVE` (or Google
  could not be asked), the run is skipped and a fixed message naming the state and
  asking you to reconnect is delivered instead, so the job does not burn budget on a
  dead connector. The check is skipped for `in_chat` jobs (ones that run as a message
  in a new chat, where a person can finish an OAuth flow) and for prompts that are
  themselves about signing in or reconnecting. Command jobs are not checked. For
  Google Chat a stored service-account key
  (`$KISS_HOME/third_party_agents/googlechat/service_account.json`, the Chat-bot
  path) that parses as a service-account key wins, as it does when the agent loads
  its credentials (`_service_account_credentials`, no network call):
  `connection_status()` answers `ACTIVE` without asking Google, so a
  bot-authenticated job is never skipped as "not connected". A missing or
  corrupt key file is ignored and the status of the user's sign-in decides.
- *Repeated-failure back-off.* A run that fails with the same first non-blank line
  (whitespace-trimmed, compared within the first 4,000 characters the store keeps of
  a result, `MAX_STORED_SUMMARY_CHARS`) as the previous failed run (a job's run ends
  `ok`, `silent` or `error`; a timeout is an `error` too) is a repeat: it is not
  delivered again, the job's `failure_streak` grows, and an enabled job's next run is
  pushed to at least 1 h × 2^(streak − 1) from now, capped at 24 h
  (`failure_backoff_seconds`). The
  back-off is a lower bound, not a new schedule: `next_run_at` becomes the later of
  its current value and now + back-off, so a run already scheduled further out stays
  put, and a broken job pages you once and then retries no more often than hourly,
  two-hourly, ... daily. A different failure, or a success, resets the streak and the
  delivery. Command jobs get the same treatment.
- *A damaged job store is never overwritten.* If `$KISS_HOME/cron/jobs.json` cannot be
  parsed, creating or editing a job returns an error instead of replacing the file.
  A run that ends while the store is damaged still delivers its result and appends it
  to the job's output file; only the outcome (status, summary, watermark, back-off) is
  not recorded: the scheduler logs a warning and leaves the store as it is.
- *Jobs follow the daemon across brand homes.* Each home keeps its own store
  (`~/.kiss/cron/jobs.json`, `~/.s10s/cron/jobs.json`, ...) and only the running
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
`--allow-users=<ids>`, the senders to serve), which is then scheduled as a command job. A
gateway is never scheduled as a prompt job: a command tick that finds no messages
starts no LLM session and costs no tokens, whereas a prompt job would start a paid
session on every tick and post status chatter such as "tick-OK" into the chat. The
cron agent enforces this: it refuses a prompt job whose text describes a gateway
tick, and a command job it recognizes as a gateway tick (a `kiss-<channel>` launcher
with `--channel`; the launcher may be bare, prefixed by a path, or looked up as
`$(command -v kiss-slack)`, and it must be the program of the simple command the job
starts with: a program whose name only begins like a launcher's (`kiss-slack-export`),
a launcher mentioned as data (`printf 'kiss-slack --channel=X'`) and the `--channel`
of a later command make no gateway tick, `cron_agent._gateway_tick`; the Connectors
panel finds an app's task channel among the stored jobs the same way,
`cron_agent.gateway_target`) is stored with its messaging-channel delivery targets
replaced by `none` (a `local` delivery stays), with a note saying why; gateway jobs
created before this rule existed are normalized the same way when the store is
loaded. Ticks that served messages or failed are still logged under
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
Discord a channel name (searched across your guilds), Matrix a `#room:server` alias,
and Google Chat a space display name:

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
`~/.kiss/third_party_agents/channel_state/`), and overlapping ticks exit
immediately thanks to a non-blocking per-channel lock.

Two caveats. Adapters that receive messages through an **embedded callback server**
(A2A, DingTalk, LINE, QQ, Synology Chat, Webhook, Weixin, Zalo) only receive events
*while a tick is running*, so schedule their ticks accordingly; polling-based adapters
(Slack, Telegram, email, ...) fetch history from the platform, so scheduled ticks
catch up on anything sent in between. And Discord is a partial exception: until a
first message has been captured, each tick looks back only about one second, so
messages that arrive between ticks in a quiet channel can be missed. Matrix polls
with the homeserver's `/sync` token as its cursor: only a token the homeserver
refuses (HTTP 400 other than a rate limit) is dropped, for one full sync, while a
sync that fails for any other reason (a 429, a proxy's 408, a 401/403, a 5xx) keeps
the token and serves nothing that tick; a reply the homeserver refuses, a 429 included
(matrix-nio's own retrying is turned off, so a rate-limited send fails at once
instead of blocking the tick), or attempted before the client is connected, stays in
the ledger for redelivery. WhatsApp polls the bridge's message store with the
`timestamp|id` pair of the last row it delivered as its cursor and, once it has one,
reads the rows past it oldest-first, so messages that share one timestamp are not
skipped and a burst larger than the per-tick limit is delivered across ticks rather
than dropped. The first, uncursored poll seeds from the newest rows instead
(`ORDER BY timestamp DESC, id LIMIT ...`, then reversed): among the equal-timestamp
rows of that limited batch it delivers the selected ids highest-first and leaves the
cursor on the smallest selected id, so the next poll redelivers the already-seen
larger ids of that batch and delivers for the first time any larger ids the first
limit had excluded. ntfy polls with the id of the last message it served as its
`since` cursor, so a gateway tick runs each message once; a cursor an older version
left, the unix time of the newest message it had seen, makes ntfy serve that second's
messages again, which are left out before the tick goes on from the id of the last
message served.

**20. What you can send *into* a gateway.** Once the gateway runs, the channel is a
full chat surface: any prompt in this document works there, replies land in the same
chat or thread, and thread follow-ups continue the same conversation. The email
gateway additionally drops no-reply and bulk/list mail before the agent sees it, so an
email autoresponder only answers real people. Per-channel defaults for gateway tasks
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
deliver-only routes push through that module's backend and return 502 on delivery
failure so GitHub retries. The embedded-server caveat above applies: the listener
accepts events only while a webhook gateway tick is running.

### Multi-account, budgets, and guardrails

**22. Two Slack workspaces, cleanly separated.** Each workspace keeps its own
credential set under `slack/<workspace>/` (legacy file `token.json`; vaulted
per-workspace under Muse). Name the workspace in the prompt:

> Using the acme Slack workspace, post the release notes to #general. Then do the same
> in the sideproj workspace.

Concurrent dispatches with different workspaces are serialized so one account's
credentials never leak into the other's session: a run whose workspace differs from
the one a running task holds waits for it (up to 15 minutes,
`channel_workspace.WORKSPACE_WAIT_TIMEOUT_SECONDS`), then fails with "workspace ...
could not be activated ... retry when it finishes" rather than running against the
wrong account.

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
message becomes a daemon task, system messages become the task's system prompt, and
the conversation-prefix hash maps each chat back to the same persistent daemon chat
across requests.

**26. Prompts from another agent over A2A.** A peer that fetches your agent card can
send your daemon a message such as "What does your project do?" via JSON-RPC
`message/send`; it queues as a prompt for the gateway runner (embedded-server caveat
above) and the peer polls for the reply. JSON-RPC POSTs require your bearer token when
one is configured, peer input is never executed, and the per-instance
20-turns-per-`contextId`-per-hour cap prevents two agents from ping-ponging forever.

### Sources

- Meta Muse product page: https://ai.meta.com/muse/
- Meta launch announcement: https://about.fb.com/news/2026/09/introducing-muse-personal-ai-agent/
- Meta Help Center, reminders and scheduled tasks with Muse: https://www.meta.com/help/artificial-intelligence/1484325780075655/
- The Neuron, "How to get started with Meta Muse": https://www.theneuron.ai/explainer-articles/how-to-get-started-with-meta-muse/
- Designs24hr, "How to Use Meta Muse AI for Everyday Tasks": https://www.designs24hr.com/how-to-use-meta-muse-ai/
- AI Agents Library, "Meta Muse AI: How to Use It": https://www.aiagentslibrary.com/blog/meta-muse-ai/
