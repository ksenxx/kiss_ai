<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ksenxx/kiss_ai/main/assets/KISS-Sorcar-Logo-Dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ksenxx/kiss_ai/main/assets/KISS-Sorcar-Logo.png">
  <img alt="KISS Sorcar" src="https://raw.githubusercontent.com/ksenxx/kiss_ai/main/assets/KISS-Sorcar-Logo.png">
</picture>

<p>
  <a href="https://github.com/ksenxx/kiss_ai/raw/main/installers/KISS-Sorcar.pkg"><img alt="Download KISS Sorcar for Mac" src="https://raw.githubusercontent.com/ksenxx/kiss_ai/main/assets/download-for-mac.png" width="300"></a>
  <br>
  System Settings → Privacy &amp; Security,
  <br>
  click Open Anyway.
  <br>
  <sub>macOS 14 or later &middot; Apple silicon and Intel<br><a href="#mac-installer-package">how to open it</a></sub>
</p>
<p>
  <a href="https://github.com/ksenxx/kiss_ai/raw/main/installers/KISS-Sorcar-Setup.exe"><img alt="Download KISS Sorcar for Windows" src="https://raw.githubusercontent.com/ksenxx/kiss_ai/main/assets/download-for-windows.png" width="267"></a>
  <br>
  Click More info, then Run anyway.
  <br>
  <sub>Windows 10 or 11, 64-bit &middot; <a href="#windows-setup-program">how to run it</a></sub>
</p>
<p>
  <a href="https://github.com/ksenxx/kiss_ai/raw/main/installers/KISS-Sorcar-Linux.run"><img alt="Download KISS Sorcar for Linux" src="https://raw.githubusercontent.com/ksenxx/kiss_ai/main/assets/download-for-linux.png" width="346"></a>
  <br>
  Open a terminal and run
  <br>
  <code>bash ~/Downloads/KISS-Sorcar-Linux.run</code>
  <br>
  <sub>64-bit Linux &middot; x86-64 and ARM64 &middot; <a href="#linux-installer">how to install it</a></sub>
</p>

[![Version](https://img.shields.io/badge/version-2026.12.5-blue?style=flat-square)](https://pypi.org/project/kiss-agent-framework/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.15-blue?style=flat-square)](https://www.python.org/)
[![Website](https://img.shields.io/badge/website-kisssorcar.github.io-1976d2?style=flat-square)](https://kisssorcar.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2604.23822-b31b1b?style=flat-square)](https://arxiv.org/abs/2604.23822)

*"Everything should be made as simple as possible, but not simpler." — Albert Einstein*

</div>

# KISS Sorcar

### Open-source general-purpose AI agent for long-horizon tasks and AI discovery and optimization

**KISS Sorcar is a free, simple, local-first, bring-your-own-key AI agent framework.** It runs as a browser/mobile web app served by a local daemon, and offers a Python client API for scripting tasks. Your prompts and code go directly to the model provider or local endpoint you configure, never through our servers. Multi-model workflows take a paragraph of prompt, not a pipeline: complex AI systems and techniques can be replaced with a paragraph of prompt in KISS Sorcar.

```bash
curl -fsSL https://raw.githubusercontent.com/ksenxx/kiss_ai/main/scripts/install.sh | bash
```

This README is the quick start. The detailed references are:

- [FEATURES.md](FEATURES.md): the complete feature inventory, checked against the source tree.
- [src/kiss/server/README.md](src/kiss/server/README.md): every `sorcar.run()` option, tools, hooks, and the Sorcar Extension Agent authoring guide.
- [src/kiss/agents/third_party_agents/README.md](src/kiss/agents/third_party_agents/README.md): the messaging and service agents, sign-in, and worked examples.
- [MODELS.md](MODELS.md): the full per-provider model list.
- [kisssorcar.github.io/docs](https://kisssorcar.github.io/docs/index.md): installation, CLI, API, and messaging guides.

______________________________________________________________________

<details>
<summary><strong>Table of Contents</strong></summary>

- [Terminal-Bench 2.0](#terminal-bench-20-kiss-sorcar-vs-pi-codex-cli-and-claude-code)
- [What is in the Name](#what-is-in-the-name)
- [Installation](#installation)
  - [Install](#install)
  - [Docker](#docker)
  - [Python package install](#python-package-install)
  - [Configure model access](#configure-model-access)
- [Using KISS Sorcar](#using-kiss-sorcar)
  - [Web and mobile app](#web-and-mobile-app)
  - [Python client API](#python-client-api)
  - [Sorcar Extension Agents (SEAs)](#sorcar-extension-agents-seas)
  - [Skills, MCP servers, and customization](#skills-mcp-servers-and-customization)
- [Messaging & Third-Party Agents](#messaging--third-party-agents)
- [Models Supported](#models-supported)
- [Contributing](#contributing)
- [License](#license)
- [Citation](#citation)

</details>

<div align="center">
  <img src="assets/KISS-Sorcar-tour.gif" alt="Animated tour of KISS Sorcar: asking a task, three sub-agents working in parallel, the built-in browser, fixing a bug and opening a pull request, the editor and terminal, scheduled jobs and connectors, light and dark themes" width="100%">
</div>

## Terminal-Bench 2.0: KISS Sorcar vs Pi, Codex CLI, and Claude Code

The [HarnessTax](https://harnesstax.github.io/) study (Pan, Yang, Arabzadeh, Chiang, Stoica, Zaharia; UC Berkeley and Arena Intelligence) holds the model fixed, swaps the harness between Claude Code, Codex CLI, and Pi, and finds that the harness moves cost far more than it moves what gets solved. We added KISS Sorcar to their Terminal-Bench 2.0 table on the same tasks, models, attempts, and verifier (the run settings that differ are listed below the table):

- **Tasks and attempts**: The same 30 sampled tasks across the same seven models, with three attempts per task, graded by the official Terminal-Bench 2.0 verifier.
- **System prompt**: Cut to 727 words of coding rules.
- **Overall solve rate**: Averaged over the seven models, KISS Sorcar solved 75.6% of attempts, compared to Pi at 70.0%, Codex CLI at 65.7%, and Claude Code at 65.1%, with the best point estimate on every model.

| Model | KISS Sorcar solved | $/att. | Pi solved | $/att. | Codex CLI solved | $/att. | Claude Code solved | $/att. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Claude Fable 5 | **80.0** | 1.50 | 71.1 | 1.08 | 72.2 | 0.98 | 75.6 | 1.55 |
| Claude Opus 4.8 | **74.4** | 1.21 | 72.2 | 0.76 | 72.2 | 0.85 | 68.9 | 0.90 |
| Claude Sonnet 4.6 | **76.7** | 2.23 | 65.6 | 0.61 | 63.3 | 0.55 | 62.2 | 0.67 |
| Claude Haiku 4.5 | **51.1** | 0.39 | 47.8 | 0.25 | 31.1 | 0.21 | 41.1 | 0.26 |
| GPT-5.6 Sol | **85.6** | 0.69 | 83.3 | 0.42 | 78.9 | 0.76 | 71.1 | 1.35 |
| GPT-5.6 Luna | **78.9** | 0.05 | 76.7 | 0.05 | 72.2 | 0.06 | 70.0 | 0.10 |
| Kimi K3 | **82.2** | 1.14 | 73.3 | 0.38 | 70.0 | 0.45 | 66.7 | 0.52 |
| **Mean of 7 models** | **75.6** | 1.03 | 70.0 | 0.51 | 65.7 | 0.55 | 65.1 | 0.77 |

- **Metrics**: Percentage of attempts solved and cost per attempt in USD on the study's 30-task Terminal-Bench 2.0 sample (three attempts per task). Bold marks the best point estimate per row.
- **KISS Sorcar configuration**: 630 attempts run on 25 September 2026, no turn cap, $50 budget per attempt, and providers' default request parameters.
- **Baseline columns**: Published numbers from the HarnessTax study (100-turn cap, high reasoning effort, priced on a 1 September list).

<div align="center">
  <img src="assets/tb2-success-by-model.png" alt="Percentage of Terminal-Bench 2.0 attempts solved per model under KISS Sorcar, Pi, Codex CLI, and Claude Code" width="100%">
</div>

### Paired Rerun Against Pi

Thirty tasks is a small sample (the pooled 95% interval, 63.8 to 85.9, contains all three published means), so we reran Pi ourselves in a paired comparison on Claude Fable 5 with no turn cap and the same price table:

- **Study's 30 sampled tasks**: KISS Sorcar solved 80.0% of attempts vs. Pi's 68.9%, a gap of +11.1 points (95% interval +3.3 to +20.0) for five cents more per attempt.
- **57 unsampled tasks**: KISS Sorcar solved 82.5% of attempts vs. Pi's 71.9%, a gap of +10.5 points (95% interval +2.9 to +18.7) for 63 cents more per attempt. Two of the 59 unsampled tasks (`qemu-alpine-ssh` and `qemu-startup`) are left out because their verifier failed for KISS Sorcar before running any test while it worked for Pi; with them kept, the gap is +6.8 points (95% interval -2.3 to +15.8).

## What is in the Name

- **KISS Agent Framework**: A deliberately small agent runtime organized around the [KISS principle](https://en.wikipedia.org/wiki/KISS_principle) ("Keep it Simple, Stupid").
- **Sorcar**: Pays homage to [P. C. Sorcar](https://en.wikipedia.org/wiki/P._C._Sorcar), the legendary Bengali magician, evoking the idea of an agent that performs feats that appear magical yet are grounded in disciplined engineering. Sorcar also means government in Bengali.

## Installation

### Install

```bash
curl -fsSL https://raw.githubusercontent.com/ksenxx/kiss_ai/main/scripts/install.sh | bash
```

- **One-liner workflow**:
  1. Clones or updates `~/.kiss/kiss_ai`.
  2. Runs `install.sh` to build the app in `~/.kiss/kiss` and start the `kiss-web` daemon.
  3. On a first installation, sets the default working directory to your home directory (shown selected in the chat header drop-down and changeable in **Settings**).

From a local checkout, run the equivalent command:

```bash
git clone https://github.com/ksenxx/kiss_ai.git && cd kiss_ai && ./install.sh
```

- **What it needs**: `install.sh` asks no question and needs no administrator password, no compiler and no Homebrew. It downloads what is missing (uv, Python 3.15, Chromium, cloudflared) into your home directory, and skips any installed `uv` that is too old to provide Python 3.15 or to read `uv.lock`.
- **Updating across Python versions**: When an update moves to a newer Python minor version (such as 3.14 to 3.15), `install.sh` stages the new Python environment first without touching the running install. On macOS and Linux, if no `kiss-web` daemon is running or if `--deferred-update` matches the running daemon's PID, `install.sh` installs the update directly regardless of `KISS_SKIP_LAUNCH`; otherwise, if a single compatible `kiss-web` daemon is running and `KISS_SKIP_LAUNCH` is unset or empty, `install.sh` hands the update to that daemon, which installs it once no task is running and admits no new task while it runs (progress goes to `update.log` in the running daemon's state directory, `~/.kiss/update.log` by default). If a running daemon is too old or does not answer, if multiple daemons are running, or if `KISS_SKIP_LAUNCH` is non-empty for a different running daemon (or recording the handoff fails), `install.sh` stops and asks you to stop `kiss-web` and run the install again.
- **Development checkout environment**: When you run `./install.sh` from a development checkout whose own `.venv` uses an older Python minor version (such as 3.14 after moving to 3.15), it rebuilds that `.venv` on Python 3.15 from `uv.lock` without rewriting the lock file. Programs still running from the old `.venv` keep working because the old environment is kept in `.venv/.replaced` until you delete that folder. If the rebuild fails, the old `.venv` is restored and the install finishes with a warning; if `.python-version` still pins the old version, the install warns you to update or remove it. Checkouts without a `.venv`, symlinked `.venv` folders, and the bootstrap clone `~/.kiss/kiss_ai` are left alone.
- **Windows**: The one-line command above is for macOS and Linux. On Windows, use the [Windows setup program](#windows-setup-program), or open Git Bash in a checkout and run `./install.sh` there. Either way, the install is refused when the path of your home folder or of the checkout holds an apostrophe.

### Mac installer package

[Download KISS-Sorcar.pkg](https://github.com/ksenxx/kiss_ai/raw/main/installers/KISS-Sorcar.pkg) and open it. It runs the same `install.sh` for the logged-in user on macOS 14 or later (Apple silicon and Intel) and needs no Homebrew, no git and none of Apple's developer tools. The Mac must be online: the installer downloads Python, the libraries and Chromium, about 1 GB.

- **First open**: The package is not signed with an Apple Developer ID, so macOS blocks it when you double-click it. Open **System Settings > Privacy & Security**, click **Open Anyway** next to the message about the package, and confirm with an administrator password. Or install it from Terminal, which is not blocked:

  ```bash
  installer -pkg ~/Downloads/KISS-Sorcar.pkg -target CurrentUserHomeDirectory
  ```

- **After the install**: KISS Sorcar opens in its own window. Enter the API key of a model provider in **Settings** before your first task.
- **Building it**: `scripts/build-macos-pkg.sh` builds the package from a checkout. `scripts/release.sh` builds `installers/KISS-Sorcar.pkg` for every release and commits it with the version bump; with `KISS_PKG_SIGN_IDENTITY` (a "Developer ID Installer" certificate) and `KISS_PKG_NOTARIZE_PROFILE` set, the released package is signed and notarized, and macOS opens it without the extra step.
- **Checking it**: `scripts/check-macos-pkg-vm.sh <tart image> ANTHROPIC_API_KEY` installs the package on a clean virtual Mac of another macOS version and runs a task there; `scripts/check-macos-install.sh` runs the same check on a Mac that has KISS Sorcar installed.

### Windows setup program

[Download KISS-Sorcar-Setup.exe](https://github.com/ksenxx/kiss_ai/raw/main/installers/KISS-Sorcar-Setup.exe) and open it. It runs the same `install.sh` for the user who opens it on 64-bit Windows 10 and Windows 11 (ARM PCs run it through Windows' built-in emulation; x64 parts of the install, such as `cloudflared`, need Windows 11 there) and needs no administrator rights, no git, no Python and no bash on the PC. The PC must be online: the installer downloads Python, the libraries and Chromium, about 1 GB, which takes a few minutes.

- **First open**: The program is not signed, so Windows SmartScreen shows "Windows protected your PC" for a downloaded copy. Click **More info**, then **Run anyway**. To install without a window, run it from a terminal with `/S`:

  ```
  KISS-Sorcar-Setup.exe /S
  ```

- **What it does**: It unpacks a copy of the sources into `%USERPROFILE%\.kiss\kiss_pkg` and runs `install.sh` through Git Bash. A PC without Git for Windows first gets the portable Git for Windows in `%LOCALAPPDATA%\Programs\Git`. `install.sh` builds the app in `%USERPROFILE%\.kiss\kiss` and starts the `kiss-web` daemon, which also starts at every logon of that user (a per-user "Run" registry entry, without a console window). It adds a **KISS Sorcar** shortcut to the Start Menu, puts the `sorcar` command (`sorcar.cmd`) in `%USERPROFILE%\.local\bin` and adds that folder to the user's PATH.
- **After the install**: KISS Sorcar opens in its own window. Enter the API key of a model provider in **Settings** before your first task.
- **Updating**: Windows cannot replace the files of a running program, so on Windows the installer stops `kiss-web` before it updates the app and starts it again afterwards (on macOS and Linux the daemon keeps running during an ordinary update, or installs a Python-version upgrade itself once idle). It refuses to update while tasks are running, and when `kiss-web` cannot be stopped it says why, leaves the files of the installed app as they are, and asks you to end the program that listens on the daemon's port (8787 by default) and run the install again. Close every other program that runs from the installed app first, a `sorcar` in a terminal for one: a file such a program holds open cannot be replaced, and when the update fails with `uv sync failed` the installer asks you to close those programs and run the install again.
- **Uninstalling**: Open **Settings > Apps > Installed apps** (**Apps & features** on Windows 10), find **KISS Sorcar** and click **Uninstall**. This removes the app, the Start Menu shortcut, the logon start and the `sorcar` command. Your settings, API keys and history stay in `%USERPROFILE%\.kiss`. When `kiss-web` cannot be stopped, the uninstaller shows the reason and asks whether to remove KISS Sorcar anyway, since the files of a program that still runs would stay behind: **No** keeps it installed, so that you can end `kiss-web` in the Task Manager, or sign out and in again, and uninstall once more. A silent uninstall (`/S`) answers **No**.
- **Building it**: `scripts/build-windows-exe.sh` builds the program from a checkout with NSIS (`makensis`: `brew install makensis` on macOS, `apt install nsis` on Linux). `scripts/release.sh` builds `installers/KISS-Sorcar-Setup.exe` for every release and commits it with the version bump.

### Linux installer

[Download KISS-Sorcar-Linux.run](https://github.com/ksenxx/kiss_ai/raw/main/installers/KISS-Sorcar-Linux.run), open a terminal and run it:

```bash
bash ~/Downloads/KISS-Sorcar-Linux.run
```

It runs the same `install.sh` for the user who runs it on 64-bit Linux (x86-64 and ARM64) and needs no root, no git, no Python and no curl: `wget` is enough, which is what an Ubuntu desktop ships. The machine must be online: the installer downloads Python, the libraries and Chromium, about 1 GB.

- **What it does**: It unpacks a copy of the sources into `~/.kiss/kiss_pkg` and runs `install.sh`, which builds the app in `~/.kiss/kiss`, puts the `sorcar` command in `~/.local/bin` and starts the `kiss-web` daemon as a systemd user service, which also starts whenever the machine starts. On a first installation, the default working directory is your home directory (changeable in **Settings**).
- **After the install**: KISS Sorcar opens in its own window; on a machine without a display (a server reached over ssh) the installer prints the remote-access password and the address to open from another device: the public tunnel URL when the daemon runs a tunnel, and otherwise (nobody has signed in yet, as on a first install) the machine's LAN addresses, with a note that signing in under **Settings > Access my machine from the Internet** opens the tunnel and that `kiss-web --url` then prints the public URL. Enter the API key of a model provider in **Settings** before your first task.
- **Tested on**: Ubuntu 24.04 LTS, 26.04 LTS and 26.10, Debian 13, Fedora 44 and 45, openSUSE Tumbleweed and Arch Linux, on x86-64 and ARM64 (Arch Linux on x86-64 only).
- **Chromium's libraries**: A desktop install has the system libraries the agent's browser needs. A minimal system (a server, a container) may lack them; the installer installs them when it runs as root or `sudo` asks no password, and otherwise prints the command that does: `sudo ~/.kiss/kiss/.venv/bin/python -m playwright install-deps chromium`.
- **Building it**: `scripts/build-linux-run.sh` builds the installer from a checkout; it needs only `tar` and `gzip`. `scripts/release.sh` builds `installers/KISS-Sorcar-Linux.run` for every release and commits it with the version bump.
- **Checking it**: `scripts/check-linux-run.sh <image> ANTHROPIC_API_KEY` installs it in a clean container of a distribution (`ubuntu:26.04`, `fedora:45`) and runs two tasks there; `scripts/check-linux-vm.sh <template> ANTHROPIC_API_KEY` does the same in a virtual machine ([lima](https://lima-vm.io) templates such as `ubuntu-26.04` and `fedora-45`), where it also restarts the machine and opens the app's window on a display; `scripts/check-linux-install.sh` runs the same check on a Linux machine that has KISS Sorcar installed.

### Docker

```bash
./sorcar-docker [PORT] [--rebuild]
```


### Python package install

Install only the Python package if you just need these components:

- The `kiss-web` daemon
- The Python client API
- The messaging-agent entry points

```bash
pipx install kiss-agent-framework
# or
uv tool install kiss-agent-framework
```

- **Python client API**: `pipx` and `uv tool install` keep the package in an isolated environment and expose only its commands. To import `kiss.server.sorcar` from your own code, install the package into that code's environment with `pip install kiss-agent-framework` or `uv add kiss-agent-framework`.
- **Python version**: KISS Sorcar requires Python 3.15+.

### Configure model access

Provide at least one model backend. You can set provider credentials with environment variables such as:

```bash
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...
export GEMINI_API_KEY=...
export OPENROUTER_API_KEY=...
```

#### Default and fast model order

The default and fast models follow the first provider with a configured credential, in the priority order below, so an installation with a key for a single provider never starts with "No model":

1. **Anthropic**: `claude-opus-5-5-medium` (default) and `claude-haiku-5-5` (fast).
2. **OpenAI**: `gpt-6.2-sol-medium` (default) and `gpt-6-luna-medium` (fast).
3. **Gemini**: `gemini-4-neon-medium` (default) and `gemini-4-hydrogen-medium` (fast).
4. **OpenRouter**: `openrouter/anthropic/claude-opus-5.5-medium` (default) and `openrouter/anthropic/claude-haiku-5.5-medium` (fast).
5. **Bedrock**: The cheapest registered `bedrock/` ID of that Anthropic model, or else the dearest (default) or cheapest (fast) registered `bedrock/` model by output price (see Amazon Bedrock below).
6. **Claude Code CLI**: `cc/opus` (default) and `cc/haiku` (fast).
7. **Codex CLI**: `codex/default` (default) and `codex/gpt-6-luna` (fast).

#### Amazon Bedrock

Claude and OpenAI GPT models can also run through Amazon Bedrock:

- **Model IDs**:
  - The catalog lists Bedrock-served Claude and OpenAI GPT IDs as `bedrock/<Bedrock model or inference-profile id>` (for example, `bedrock/global.anthropic.claude-opus-5-5`, `bedrock/us.anthropic.claude-opus-4-6-v1`, or `bedrock/us.openai.gpt-6-astra`), including the effort suffixes of the model behind the ID (`-high` and `-max` for Claude, `-high` and `-xhigh` for GPT).
  - A GPT ID is an inference profile (`us.openai.*` or `global.openai.*`) and runs over the OpenAI Responses API that Bedrock serves, with the same AWS credentials and region as a Claude ID.
  - Any other ID served by the configured region runs directly by name from the terminal (`sorcar -m bedrock/<id>`), or when a running agent switches to it with its `set_model` tool.
  - A task started through the daemon (the web app or the Python client API) accepts only the models the daemon lists, so add an ID missing from the catalog under Settings -> Custom Models first (name only, no endpoint); the daemon lists it, and the model picker shows it, from the next daemon start.
  - When Bedrock is the only configured provider, the default and fast models are the `global.` profiles of the Anthropic default and fast models.
- **Explicit credentials**: Set either a Bedrock API key or an AWS access key pair, plus the AWS region:

```bash
export AWS_BEARER_TOKEN_BEDROCK=...   # Bedrock API key (bearer token), or:
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
export AWS_SESSION_TOKEN=...          # temporary credentials only
export AWS_REGION=us-east-1           # default when unset
```

- **Ambient credentials**: With neither set, requests are signed with what boto3's default credential chain finds, so a profile in `~/.aws` (an SSO profile, or an `aws login` session of AWS CLI 2.32 or later), a web-identity token, or ECS container credentials configures Bedrock too. Credentials that come only from EC2 instance metadata are not detected.

#### Settings: API keys

The machine owner can configure API keys, a custom model endpoint, and custom HTTP headers in the Settings panel of the web app. Browser-local preferences remain per browser.

- **Where keys are kept**: Saved keys are sealed on disk in `api_keys.env.kpq` (ML-KEM-1024, AES-256-GCM, ML-DSA-87) instead of being kept as plain text. The file is `~/.kiss/api_keys.env.kpq`, sealed to the machine's key in `~/.kiss/keys/` (here and below, `~/.kiss` is `$KISS_HOME` when that is set). A copy of the file alone (a backup, a synced folder) reveals nothing. Sealing does not protect the keys from someone who has the daemon's OS account or the whole disk.
- **Keys in a shell**: Once the keys are sealed, `~/.kiss/api_keys.env` is a two-line loader with no secret in it. A shell that sources it (`. ~/.kiss/api_keys.env`) still gets the keys: the loader runs `~/.kiss/bin/kiss-keys export --sealed`. From a checkout, `uv run kiss-keys export` prints the stored `export KEY=value` lines.
- **Plain-text keys**: Plain `export KEY=value` lines left in `api_keys.env` by an older release or written by hand are sealed when the daemon starts or when a key is next saved. If a store cannot be sealed (the installed `cryptography` library has no ML-KEM, the machine's keys are damaged or readable by other accounts, or `api_keys.env` is a symlink to a file kept elsewhere, unless that file is the `api_keys.env` of another KISS home whose store is already sealed, where a save seals the keys into that home's store), the keys stay in the plain file and keep working: a failed attempt is logged with its reason, a save rewrites the plain file so that only its owner can read it, and the sealing at daemon start skips a store behind any symlink. A sealed store that does not open on this machine is never overwritten; saving a key fails instead.

#### Settings: Custom Models

For the machine owner, the Custom Models section of the Settings panel registers custom models (such as a local vLLM or Ollama endpoint, or a provider model absent from the bundled catalog).

#### Settings: Bedrock, Claude Code, and Codex

- **Bedrock section**: Appears after Custom Models and holds the Bedrock API key, AWS access key pair, session token, and region.
- **Claude Code section (`cc/*` models)**: Configures models that run the `claude` CLI:
  - **Auth status**: Shows whether the `claude` CLI is logged in and how it will bill (`claude auth status`).
  - **Bill my Claude subscription for cc/ models**: Enabled by default.
    - When on, the CLI runs without `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN`, so a `claude auth login` session on a Pro or Max plan pays for the turn instead of API tokens.
    - When off, the CLI inherits the daemon's environment and an API key bills per token.
  - **Subscription token**: Accepts an optional token from `claude setup-token` (`CLAUDE_CODE_OAUTH_TOKEN`) for machines where nobody ran `claude auth login`.
- **Codex section (`codex/*` models)**: Configures models that run the `codex` CLI:
  - **Login status**: Shows whether the `codex` CLI is logged in and how it will bill (`codex login status`).
  - **Bill my ChatGPT subscription for codex/ models**: Enabled by default.
    - When on, the CLI runs without `OPENAI_API_KEY` or `CODEX_API_KEY` so it bills the logged-in ChatGPT plan; turns are refused if the CLI's saved login is an API key from `codex login --with-api-key`, which would bill per token anyway.
    - When off, `OPENAI_API_KEY` bills per token.
  - **Sign in with ChatGPT**: Starts `codex login --device-auth` on the daemon's machine and displays the URL and one-time code to enter in any browser (used to sign a headless machine in to a Plus or Pro plan).
  - **Codex access token**: Accepts `CODEX_ACCESS_TOKEN` (ChatGPT Business or Enterprise) for machines where nobody ran `codex login`.

#### How CLI models run (`cc/*` and `codex/*`)

Both CLIs are driven as plain models with their built-in tools, MCP servers, hooks, and project instructions turned off, operating with Sorcar's system prompt and tools like every other model.


#### Router agents

The model picker lists six bundled router agents under the `Router` group. These are Sorcar Extension Agents (see below), not standalone models:

- **`autorouter`**:
  - Runs its routing session on `openrouter/anthropic/claude-opus-5.5-medium` (with pre-run classification off, and web tools and memory on).
  - Splits a task into units with a mechanical acceptance check and dispatches them to the cheapest model tier that passes the check, escalating on failure.
  - Keeps all candidates in one ordered list (`MODELS`) of `openrouter/...` models, so a single OpenRouter key runs every tier, and derives a model's tier from its catalog cost for a 200k-input, 20k-output unit, selecting the first candidate of the tier the installation can run:
    1. **Small tier** (up to $0.10): Opens with `openrouter/~openai/gpt-luna-latest-xhigh`, `openrouter/~deepseek/deepseek-flash-latest`, `openrouter/xiaomi/mimo-v2.6-flash`.
    2. **Medium tier** (up to $1): Opens with `openrouter/minimax/minimax-m4`, `openrouter/z-ai/glm-5.4`, `openrouter/google/gemini-4-neon-xhigh`.
    3. **Frontier tier** (above $1): Opens with `openrouter/qwen/qwen3.8-max-prime`, `openrouter/openai/gpt-6.2-astra-xhigh`, `openrouter/anthropic/claude-fable-5.2-max`.
  - Keeps work that has no mechanical check in its own loop (plan and final acceptance on the frontier model, execution on the medium pick), and never routes guarded work, final acceptance of the whole task, root-cause analysis after two failed fixes, or prose sent on the user's behalf to the small or medium tier.
  - Switches its own model only at phase boundaries.
- **`brautorouter`**:
  - The `autorouter` on Amazon Bedrock's global cross-region inference profiles (the same protocol and tools over its own candidate list), so one set of AWS credentials runs every tier; its routing session runs on `bedrock/global.anthropic.claude-opus-5-5-medium`.
  - **Small tier**: `bedrock/global.openai.gpt-6-luna-xhigh`, `bedrock/global.anthropic.claude-haiku-5-5-max`.
  - **Medium tier**: `bedrock/global.openai.gpt-6.1-sol-xhigh`, `bedrock/global.anthropic.claude-sonnet-5-5-max`.
  - **Frontier tier**: `bedrock/global.openai.gpt-6.2-astra`, `bedrock/global.anthropic.claude-fable-5-1-max`, `bedrock/global.anthropic.claude-opus-5-5-max`.
  - Shares the decision ledger (`~/.kiss/MODEL_DECISIONS.md`) and the observed evidence (`~/.kiss/AUTOROUTER.md`) with `autorouter`. The tiers and the routing tools of both routers are one copy, in `src/kiss/agents/seas/tier_routing.py`; a router's own file holds its candidate list, the model its routing session runs on, its help text and its SEA class.
- **`bestrouter`**:
  - Starts every task on `claude-opus-5-5-medium`, which answers simple questions and queries directly.
  - Switches to `gemini-4-neon-high` to write human-facing documents, papers, reports, and results (including the final summary).
  - Switches to `claude-fable-5-2-xhigh` for all other work, including software development and analysis; a task that mainly dispatches sub-agents may dispatch, wait, and log on `claude-opus-5-5-medium`, while judgment steps (such as triaging a failed test run or acting on a sub-agent's failure) run on `claude-fable-5-2-xhigh`.
  - Runs `gpt-6.3-astra-high` to review the work of both models read-only through a non-blocking `run_agent` call on at most 75% of the budget.
- **`orbestrouter`**:
  - Restricts `bestrouter` to the OpenRouter vendor so a single OpenRouter key runs it.
  - Starts on `openrouter/anthropic/claude-opus-5.5-high`, works on `openrouter/anthropic/claude-fable-5.2-max`, writes on `openrouter/google/gemini-4-neon-xhigh`, and reviews with `openrouter/openai/gpt-6.3-astra-max`.
- **`ccxbestrouter`**:
  - Runs `bestrouter` on the Claude Code and Codex CLIs so a Claude subscription and a ChatGPT subscription run it without API tokens.
  - Starts on `cc/claude-opus-5-5-medium`, works on `cc/claude-fable-5-2-max`, writes on `cc/claude-opus-5-5-max`, and reviews with `codex/gpt-6-astra-xhigh` (`codex/gpt-6-astra` at `xhigh` reasoning effort).
- **`brbestrouter`**:
  - Runs `bestrouter` on Amazon Bedrock's global cross-region inference profiles so one set of AWS credentials runs it.
  - Starts on `bedrock/global.anthropic.claude-opus-5-5-medium`, works on `bedrock/global.anthropic.claude-fable-5-2`, writes on `bedrock/global.anthropic.claude-opus-5-5`, and reviews with `bedrock/global.openai.gpt-6.2-astra`.

## Using KISS Sorcar

KISS Sorcar provides three client interfaces:

- **Daemon-served interfaces** (both served by one local daemon):
  - **Web/mobile app**
  - **Python client API**
- **`sorcar` terminal command**: Runs a SorcarAgent directly in the current directory without the daemon:
  - `sorcar -t "Summarize README.md"` runs an inline task.
  - `sorcar -f task.txt` runs the file's content as the task.
  - Exactly one of `-t` or `-f` is required.
  - Run `sorcar --help` for the model, budget, and work-dir flags.

### Web and mobile app

Open the web app in a browser and type or speak your task. The chat interface provides:

- **`@` file and folder mentions**: Provides ranked completion from a persistent index of your working directory and home directory.
- **Prompt autocomplete**: While typing, suggests completions from prompt history, promptlets, the active editor, and words and symbols used across your past tasks (**From your tasks**). The **Turn off autocomplete** button in the prompt box, left of Save, switches the suggestions off and on again for this browser; the `@` file list and the `/` command list stay available either way.
- **Autocomplete in other text boxes**: Every other box that takes free text (a search, a name, a description) continues what you type with a grey suggestion drawn from the same tasks, promptlets, and words, once the text has two characters other than white space and the caret is at its end. Tab, or a swipe to the right on a touch screen, takes the suggestion; Escape or any other key drops it. While such a box has the keyboard, a **Turn off autocomplete** button over its right end (Ctrl+Space in the box does the same) switches its suggestions off and on again; the choice is kept in the browser for each kind of box, so a search can stay quiet while names are still completed. A box that takes a password, token, key, URL, address, login, path, number, or model name is offered nothing, nor is a box inside a pop-up or dialog.
- **Save a prompt to a file**: The Save button in the prompt box opens a **Save Prompt** panel right above the prompt box, on the machine and folder the Explorer shows; pick a folder and a file name (`prompt.md` at first) and the prompt is written there. A name that is already taken is refused until you confirm **Replace**.
- **Images and PDFs**: Attach images and PDF files to a task, or to a message for the running agent, with **Attach files** in the "…" menu, by pasting them into the prompt box, or by dropping them on it. The panel of the sent task or message shows them under its text, images as thumbnails and other files as name chips (an image of more than 2 MB, or one past what a message or a task keeps as previews, is a name chip too; the transcript entry that records them holds about four million characters, a message's text included, and a file whose name no longer fits in it is left out), and shows the same after a reload.
- **Links and suggested next steps**: The page makes the web addresses it recognises in the text of a task's result or of an `/ask` answer into links you can click (the URL of a pull request, for one): an address must be written out with `http://` or `https://`, and is read within one run of plain text up to the next white space or the next of the characters `"` `'` `“` `”` `‘` `’` `«` `»` `<` `>` and the backtick, less the sentence punctuation at its end (`.`, `,`, `;`, `:`, `!`, `?`, `…`, and a `)`, `]`, or `}` while what is left of the address holds more of that closing bracket than of its opening one), so an address that holds `'`, say, or that formatting breaks up (a part of it in bold), is linked up to there at most; inside a `<pre>` block (a code block, say), a `<textarea>`, a `<button>`, or a `<select>` the page looks for none. A click on a **Suggested next** bar puts the suggested prompt into the prompt box at the cursor and leaves what you have typed in place.
- **Reading a long chat**: While you read a task's transcript below the task's own panel, the task's text stays at the top of the chat, cut to three lines (one in a short chat, and none when even one line would take more than a third of the chat's height), and gives way to the next task's text as that task scrolls in; a click on it scrolls back to the task's own panel. When something arrives below while the chat is held where you are reading, a **New output ↓** button appears (it reads **New input ↓** when the newest arrival is what a user entered: a task, a message to the running task, or an answer to the agent's question); a click on it jumps to the end of the chat.
- **Git worktree isolation**: Managed automatically by the agent inside a git checkout, with no setting to toggle.
- **Checkpoints and rollbacks**: Top-level tasks in a git checkout provide **`checkpoint(name)`** and **`rollback(name)`**.
- **Model picker**: Lists the available models for the machine shown in the chat header's drop-down, headed by up to three **Recently Used** models and then **Frequently Used** models before the vendor groups. For `cc/*` and `codex/*` models, the row shows `$0.00 / $0.00` when the subscription pays (switch on, or switch off with no API key the launch would use); with the subscription switch off and an API key that the launch uses (one in the environment or, for `codex/*`, a login saved by `codex login --with-api-key` when no `CODEX_ACCESS_TOKEN` overrides it), it shows the per-1M prices of the API model the turn is billed under (for example `cc/claude-opus-5-5` $4.00 / $20.00, `codex/gpt-6-astra` $10.00 / $50.00), or `API price` when the API model is not known before the CLI runs (`cc/opus`, `cc/sonnet`, `cc/haiku`, `codex/default`, `codex/codex-auto-review`). The list is recomputed on every request for it and after a Settings save. Picking a model in a chat overrides the project and global defaults for that chat's tasks. When a `cc/` model is selected, hovering over or focusing the model pill shows the Claude plan's session, weekly, per-model, and usage-credit limits along with how long until each window resets.
- **Working directory and model defaults**: Global **Default working directory** and **Default model** pickers live in **Settings** (a first install sets the default working directory to your home directory and shows it selected at the top of the chat). Both are buttons that open the same searchable list; the folder list holds the folders selected so far on this machine, then **Choose ...** and **New folder ...**, which open the folder picker (the latter with its New Folder row open). Under them, **Fallback model on a content-policy refusal** is the same button with the model list (routers left out): the model a task continues on when its own model refuses a request (see [Provider errors and fallback](#provider-errors-and-fallback)). **Projects** can set their own overrides in the same way, and a project's panel writes out the model, fallback model and folder in force, its own or the global ones. In a chat outside a project, the working directory picked in the chat header and the model picked in the composer override the global defaults for tasks run in that chat, and a task for a registered machine runs in the folder the header shows for that machine. A task in a project runs in the project's default working directory (its own, else the global one), whatever folder was picked at the top of the chat: for a project's chat on this machine the header's folder drop-down is locked on that folder, which is changed in the project's settings, and only the model picked in the chat still overrides the project's.
- **Per-task budget caps**: Sets maximum spend limits for individual tasks.
- **Chat history**: Organizes chats and tasks with tags, editable summaries, sorting, filtering, and live metrics.
  - The Chats panel lists the chats of a project under the project's panel (**Group by** in its **Filter and group** menu: **Project**, the default, **Chat**, or **None**). While the list groups by project, dragging a chat of this machine by its header onto a project's panel moves the chat into that project, and dropping a chat that is in a project on the rest of the list, or on the **Remove from project** bar that shows under the list during the drag, takes it out. On a touch screen a half-second press on the header lifts the chat, and the **Move to project** line of the chat's menu moves it without a drag.
  - The task on screen is highlighted in the list, with its chat and its project; while it runs, the panels of that chat and project are unfolded so that its row is in sight, until you fold them.
- **Wake-word voice chat**
  - Speak "Hey Sorcar, …" via **Voice trigger** in the "…" menu to talk to Sorcar.
  - Every task spoken after the wake word runs in one dedicated voice chat, whichever chat is on screen. Words spoken while that chat's task is still running reach it as a message, and words spoken while the chat on screen waits for an answer are that answer.
- **Voice dictation**: Click the mic button below the composer (where **Inject promptlet** used to be) to have what you say typed at the cursor, in English, without a wake word. OpenAI's `gpt-transcribe` writes the text (`gpt-audio` translates speech in another language), the words made out so far appear dimmed while you speak, and nothing is submitted for you. Dictation and the voice trigger never listen at the same time.
- **Voice and Speech settings**: The **Voice and Speech** section of Settings holds **Auto submit spoken task**, the wake phrase's sensitivity, the **Microphone** that the voice trigger and dictation listen on, the **Speaker** that sounds and spoken replies play on, and a **Mute sounds and speech** button. All of them are kept per browser. A browser names its devices only once the page may use the microphone; **List devices** asks for it.
- **Progress summaries**: Every agent sums up its work in the chat after every 10 steps. Untick **Show/hide summaries** in Settings (on by default; a project can set its own) to turn them off: tasks started from then on are offered no `summary` tool and spend no token on a summary.
- **Compact mode**: Tick **Compact mode**, the last line of the "…" menu under the chat box, to toggle a short view of a running task (mobile layouts always start in compact mode; on desktop, complex tasks switch into it automatically when their first progress report arrives, and manual choices are kept in the browser and followed by its other windows).
  - Under the task's text, the transcript reads as one **Trajectory** line holding the folded events (`Trajectory N events`; earlier events fold into it as newer ones arrive, and a click opens them), a one-line row for the current event (keeping any image it shows visible until the next event arrives) plus one for a Thinking panel the model is still writing into, a **Timeline** line that a click opens to a chart of the task's sub-agents like the one `/timeline` draws (one bar each over time; drawn without a model call, with the sub-agents whose task texts open alike in one colour, and redrawn every 30 seconds while the line is open; before the task has started a sub-agent the open line says so instead), the full answer to the latest `/ask` question (which folds under `Trajectory N events` when the next answer arrives), and a **Live** card with a Refresh button at its top, elapsed time, remaining-time estimate and progress bar, model, steps, cost against budget, and latest progress report.
  - A question waiting for your answer, a message waiting for the agent, and any panel you manually opened stay expanded.
  - While compact mode is on, the Task Info section hides its progress report and refresh button; the Live card shows the report instead, refreshes it on schedule while visible, and provides its own top refresh button.
  - The mode changes the view only: turned off, or once the task ends, the transcript reads as it does without it.
- **Live steering**
  - Inject a message into your running agent or switch its model mid-run.
  - Until the agent has read an injected message, its panel offers **Edit**, which turns the message's text into an editor in place (**Save** or Enter stores the new text, Shift+Enter breaks the line, **Cancel** or Escape before saving leaves the message as it was; an empty text is refused, and so is an edit of a message the agent has read meanwhile), **Force**, which interrupts the tool call or model call in progress so the agent reads the message in its next step, and **Delete**, which takes the message out of the queue.
  - Wrap the message in `<task>…</task>` to queue it as the next task instead (after a click on an earlier task in the Chats panel, it continues that task).
  - A queued `<task>/command …</task>` runs as that slash command, through its SEA, in a run of its own once the current run has finished.
- **Agent questions**
  - When an agent asks a question, the connected surfaces bring its tab forward and turn the composer into the answer box. The question stands in a **Question** panel of the transcript; one that a tool other than `ask_user_question` asks gets such a panel too, for as long as it is open.
- **Chat sounds**
  - A soft tone plays when you send a message, and a soft chime when a task finishes or the agent asks a question (sub-agents and scheduled runs finish silently). When the browser blocks sound on a page you have not clicked or typed in yet, the finish or question chime waits for your next click or key press there, while a blocked send tone is dropped.
  - Each has its own row in the **Sounds** subpanel of Settings, on by default and kept per browser: untick **Message sent** to mute the first, **Chat finished** to mute the second (the question's chime too). A row also lists the sounds to choose from (five for each of the two), with a button that plays the one listed. The subpanel's **Volume** slider sets how loud KISS Sorcar's own sounds are and nothing else (not speech or a file that is played), **Output device** is the **Speaker** of **Voice and Speech**, where speech plays too, and **Test** plays the **Chat finished** sound at that volume on that device. A project's **Play message sent sound** and **Play chat finished sound** settings override the browser's for that sound in that project's chats. A browser in which the former single sound checkbox was unticked keeps both sounds off until you change them, and a project's former single override counts for both sounds (saving the project replaces it with the two settings, each kept only where it differs from this browser's).
  - **Mute sounds and speech** (Settings, **Voice and Speech**) silences them together with the spoken replies, whatever the checkboxes or a project say.
- **Browser tab**
  - Streams a real browser running alongside the daemon to the owner's connected surfaces, selecting the browser executable in fallback order: `KISS_BROWSER` when set, the machine's default browser when it is Chromium-based, the first installed Chromium-family browser, then Playwright's bundled Chromium.
  - Streams a tab the agent drives in your own Chrome (`attach_to_chrome`, `use_my_chrome`) as a Browser tab too. The tab stays yours: it is shown as it is, only what a viewer does in the Browser tab reaches it, and closing the Browser tab leaves the Chrome tab open.
  - **Drive my Chrome** in Settings (on by default) runs the bridge that `use_my_chrome` connects through from daemon start; cleared, an agent's first use of your Chrome starts it. Set it up once: in Chrome on the computer that runs KISS Sorcar, open `chrome://extensions`, turn on Developer mode and leave it on, click "Load unpacked", and select `~/kiss_chrome_extension`; Chrome then lists the extension as "KISS Sorcar Bridge".
- **Right sidebar**
  - Holds six collapsible sections: **Task Info**, **Machines**, **Explorer · Source Control**, **Skills · Extensions · Plugins**, **Connectors · Schedule · Spend**, and, pinned at the bottom while there are suggestions, **Recommendations**.
  - **Task Info** lists the properties of the task on screen (its tokens, cost, steps, time, machine, work directory, budget, model, ids, and tags) and, over them while the task runs, the task's progress: a report of what the task has done so far and a time-left line such as `About 12 min left (8 to 20 min), done around 09:14`, which counts down between reports and reads `Taking longer than estimated` once the latest finish of its range has passed. The report is the answer of the `/eta` agent (see [Bundled commands](#bundled-commands)), run on the task's model with a $1 cap per run: the first run starts as soon as the running task's progress is on screen, the next 5 minutes after the last one ended (sooner when that one estimated under 10 minutes left: after half of the estimated time, but not under a minute), and the refresh button in the section's header starts one at once. In compact mode the progress and its refresh button sit in the transcript's Live card instead. A report is run only while the right sidebar is open (even with Task Info folded) or, in compact mode, while the Live card is on the page, or for the first report that takes a complex task into compact mode.
  - The three sections named with a `·` are tabbed: a tab strip under the header switches between their views, the browser remembers the tab picked in each, and the left and right arrow keys, Home, and End move along the strip. News from a task marks an Explorer or Source Control view that is out of sight (its section collapsed, the other tab picked, or the sidebar hidden) for a reload when it next shows, instead of reloading it at once.
  - **Machines** shows this machine and every registered one (the machines of the chat header's machine drop-down), each with its address and, under **Key**, the fingerprint of its key where one is known, and a registered one with its state (`reachable`, `not reachable` with the reason, or `checking…`). You change them in place: **Add a machine** opens a form that takes an SSH login, or the machine's URL and password, and an optional name; a registered machine has **Rename** and **Delete**, and every machine, this one included, has **Reboot**; **Delete** and **Reboot** ask first. Each of the three acts on the machine its row lists: when another machine has taken that name since the list was shown, nothing is done to it and the panel says so. **Reboot** restarts the machine's operating system, which interrupts the tasks running there: the machine's daemon runs `shutdown /r /t 5` on Windows, `sudo -n shutdown -r now` on macOS, and `sudo -n systemctl reboot` on Linux, followed by `systemctl reboot` only when the first cannot be started or exits with an error, not when it is still running after 30 seconds (`sudo -n` never asks for a password, so it fails where one is needed), or instead the command line in its `KISS_REBOOT_COMMAND` environment variable when that is set; when no command succeeds, the machine's row says why. Under the list, each form of `/machine` has a **Use** button that puts it into the prompt box.
- **Expanding, in-place, and folding panels**
  - A button in the top right corner of a panel makes that panel fill the whole window: each section of the right sidebar (there it is one of the small icon buttons of the section's header, which keeps its height; elsewhere it is a big button), the Chats panel, the chat, Settings, the promptlets, a folder picker, the sign-in panel, and the tips. The button then becomes the big close button of that corner; it or Escape puts the panel back, and one panel fills the window at a time.
  - These open in the flow of the page, next to what asked for them, instead of over it: Settings (its button opens and closes it; its **×** and Escape close it too), the sign-in panel, and the folder picker of the chat's working directory under the chat header, where they push the transcript down; the promptlets and **Save Prompt** right above the prompt box; the folder picker of **Default working directory** under its row in Settings; and the one that adds a folder to the Explorer at the top of the Explorer.
  - A small handle centred on the top edge of the prompt box (**Collapse input panel**) hides the prompt box and the row of buttons under it. All that stays is that button, at the left end of where the row was (**Expand input panel**), and a press on it brings them back; the fold survives a reload.
- **Desktop app and phone layout**
  - At the end of an install on your own computer, once the daemon is up, the installer tries to register the web app as a desktop app under the product's name and icon (a baby's face, which also heads the chat header), an application in `~/Applications` on macOS, a menu entry on Linux, and a Start Menu shortcut on Windows, and then to open it in a window of its own, without an address bar or tabs. The window is a Chromium-family browser in app mode under a profile of its own (`webapp-profile` in the KISS home, `~/.kiss/webapp-profile` by default), separate from your everyday browser, started by `kiss-app` (next to `kiss-web` in the app's `.venv`). On macOS, a click on the app's icon brings the open window to the front, and after the window is closed the daemon quits the app when it finds no window of it left, so that the next click opens it again. A registration that fails leaves a warning with the command that starts the app, and the window is tried all the same. When the window does not open (no Chromium-family browser, say), the installer prints the URL and tries your default browser instead; where it can tell that this failed too (Linux without `xdg-open`, for one), it asks you to open the URL yourself. Over SSH, or on Linux without a display, it opens nothing and prints the tunnel URL, or the machine's LAN URLs when it has no tunnel yet; when the daemon is not up in time it prints the command that shows the URL later; and an install run with `KISS_SKIP_LAUNCH` set, like the update the daemon installs itself, opens nothing.
  - In a window narrower than 900px the panels become drawers and the chat header's drop-downs (the machine, the working directory, and the project when the header shows one) head the chat, with a row of tabs under them once the chat has sub-agent tabs to switch to; an open file takes the screen under its own row of tabs, without the drop-downs. In that narrow layout a phone or tablet moves between the chats, the chat, the open file, and Task Info with sideways swipes.
  - **iPhone Home Screen** in the "…" menu downloads a signed profile that puts a full-screen icon for the web app, named "Sorcar", on an iPhone or iPad Home Screen: open the menu in Safari on the phone, allow the download, then install the profile under **Settings > Profile Downloaded**. The icon opens the address the profile was made with, the machine's tunnel URL at that moment or its first LAN address when no tunnel was up; a machine that publishes neither answers with a page that says so instead of the profile. A page added with Safari's own **Add to Home Screen** is offered the same name.
- **Scheduled automations**
  - For the machine owner, ask in plain language ("every weekday at 9am, summarize my unread Slack messages") and the built-in cron agent creates, lists, pauses, resumes, or removes the schedule; the **Schedule** tab under **Connectors · Schedule · Spend** lists the jobs, each with buttons to edit it, run it now, disable or enable it, and delete it (a new job is created by asking in chat). Jobs belong to the machine and run as its owner.
  - A prompt job runs as a fresh task with no time limit, on the default model (unless the job names its own) and the **Max budget per task** of Settings; the same pre-run classifier as for a chat task picks its system prompt. A prompt that is a slash command (`/recommendations now`) runs that command instead, on the budget the command sets for itself, if any; a model the job names wins over the command's, and if the command locks its model, the run fails when the job names a different one. A command job runs a shell command with no LLM, for at most 10 minutes unless it sets its own timeout. Cron expressions and timestamps without an offset are read in the machine's local time, and the **Schedule** tab shows run times in the viewer's time zone.

#### Remote access

- **Settings -> Access my machine from the Internet**:
  - Opening a tunnel requires two things: signing in with Google or Okta in this subpanel (which registers the account and generates a remote password if none is set) and having a non-empty remote password. Pressing the Google or Okta button puts a card under the buttons with the address of the page to open (a link when it is an `https://` address) and the one-time code to enter there, each with a copy button; while the card waits for your approval the sign-in buttons are disabled, and its **Cancel** abandons the sign-in, so the code shown signs nobody in any more. Signing out or clearing the password closes any running tunnel. Once an account is signed in, the Google and Okta buttons are hidden in every tunneling mode and the subpanel shows the account with its **Sign out** button instead; to change the tunnel server or the machine's name there, edit the fields and press **Use this server and name**, which signs in again with the provider the account signed in with.
  - Four tunneling modes are supported (`cloudflare`, `cloudflare-named`, `tailscale`, and `kiss-relay`, also selectable via `KISS_TUNNEL_PROVIDER`), listed here under the names the subpanel's drop-down gives them:
    - **Free Cloudflare tunnel** (`cloudflare`, the default): runs `cloudflared` on a random `trycloudflare.com` URL that changes on restart.
    - **Cloudflare tunnel** (`cloudflare-named`): runs `cloudflared` as a named tunnel of your own domain, with your Zero Trust tunnel token and public hostname (`CLOUDFLARE_TUNNEL_TOKEN`, `CLOUDFLARE_TUNNEL_URL`).
    - **Tailscale Funnel** (`tailscale`): exposes the daemon at `https://<machine>.<tailnet>.ts.net` through the signed-in `tailscaled` daemon.
    - **KISS tunnel server** (`kiss-relay`): publishes the machine at a stable URL (`https://<name>.<relay-host>`) through the KISS tunnel server (`KISS_RELAY_URL`, `KISS_RELAY_NAME`, `KISS_RELAY_MODE`).
  - Copy the URL and remote password from this subpanel. Changing the remote password to another one ends the other sessions that signed in with the old one (the page that changed it stays connected; pages opened at the machine's own local address, linked machines, and local-token clients are not password sessions). Clearing it turns remote access off: a running tunnel is stopped and every password session ends, that of the page that cleared it included. Pages at the local address and local-token clients stay connected, and no registered machine's key is revoked: a machine that reaches this one directly stays linked, while a link that came in through the tunnel ends with it.
  - First-party HTTPS/WSS connections require TLS 1.3 and normally prefer ML-KEM-1024 groups first (`MLKEM1024` and `SecP384r1MLKEM1024`), then `X25519MLKEM768` (for browsers), then P-384: Python TLS contexts (`apply_tls_policy`) enforce `TLS_AES_256_GCM_SHA384` and fall back to P-384 alone with a warning if OpenSSL rejects the ML-KEM list.
  - Each browser tab is titled `KISS Sorcar: <machine name>` so multiple servers are easy to tell apart.
- **Per-machine ntfy.sh notifications**:
  - The daemon posts each new public tunnel URL (in any tunneling mode), followed by the machine name in parentheses, to a private per-machine ntfy.sh topic.
  - The subpanel links that topic while a `cloudflared` tunnel is up, since a quick tunnel's address changes with every start; for Tailscale Funnel and the KISS tunnel, whose address stays the same, it shows the address itself.
  - A phone subscribed to topics from multiple machines can distinguish their URLs after a restart.

### Python client API

Any Python process can run a task on the daemon with `kiss.server.sorcar.run` and block until it finishes (up to `timeout`, one hour by default):

- **Web app tab behavior**: The task shows up as a tab in the web app while it runs. Closing that tab hides the task without ending it, and the Python caller still receives its result.
- **Automatic reconnection**: If the daemon drops a connection mid-run, the client reconnects for up to five minutes while `timeout` continues running. The daemon replays missed events, identifying the run by its task ID or, before it has one, by a token the client minted.
- **Session handoffs**: A session handoff (`finish(success=False, is_continue=True)`) does not end the run; the caller continues waiting for the next session.

```python
from kiss.server import sorcar

result = sorcar.run("Summarize README.md", work_dir="/path/to/repo")
print(result.text, result.success, result.cost, result.tokens, result.steps)

# Continue the same chat (the agent sees the prior task as context):
follow_up = sorcar.run("Now fix the typos you found", chat_id=result.chat_id)
```

`run()` accepts keyword options documented in [src/kiss/server/README.md](src/kiss/server/README.md):

- **Chat interface options**: `model`, `work_dir`, `chat_id`, `max_budget`, `model_config`, `use_web_tools`, `use_memory`, `compaction`, `auto_classify`, `tool_profile`, `docker_image`, `timeout`, and more.
- **Agent customization options**:
  - `system_prompt`
  - `add_to_system_prompt`
  - `add_to_prompt`
  - `sea_path`: Runs a Sorcar Extension Agent, a Python file imported and executed in the daemon process whose `settings()` configures the run and whose `tools()` supplies extra tool functions.

### Sorcar Extension Agents (SEAs)

A **Sorcar Extension Agent (SEA)** is a Python file at `<name>/<name>_sea.py` that defines one class deriving from one of the three base classes in `kiss.agents.seas.base.base_sea`.

- Pass the file's path as `sea_path` to `sorcar.run()`, or as the `agent` of the `run_agent` tool (which also takes the name of a registered command).
- On every run, the daemon executes the file, instantiates the class, and calls the methods it defines.
- A SEA builds on another SEA through Python inheritance (`class MySea(ShSea)`, or `sea_class("sh")` from `kiss.agents.sorcar.sea_commands`):
  - The launcher applies base class methods first, so SEA methods never call `super()`.
  - When the model picker checks which SEAs register as models (`register_as_model()`), a base class imported the ordinary way (`from parent_sea import Parent`) is re-executed from its file once that file changes and the derived SEA is loaded again, so editing a base class updates the verdict without a restart.

#### Base classes

A SEA's behavior starts from its base class:

- `BaseSea`: Runs an ordinary Sorcar session with the caller's or user's settings. Every method on `BaseSea` passes its input through unchanged. Its one built-in rule enforces the `summary` cadence: a run that has the `summary` tool must call it at every tenth step of the `Steps:` footer count, and until it does, every other tool call except `finish` runs with `base_sea.SUMMARY_DUE_NOTE` appended to its result asking for `summary(description=...)` as the next call.
- `WorkerSea`: Runs a focused, tool-bound task on the caller's tree:
  - Places `WORKER_DEFAULTS` beneath the subclass's settings (no classifier, no browser, no memory).
  - Drops `create_worktree` and `commit_and_merge` in `tools()`, so a worker edits the caller's tree in place.
- `ChannelSea`: Runs a worker that serves an external service (every behavior is listed in `sea_settings.CHANNEL_BEHAVIOURS`):
  - Runs from `$KISS_HOME/channel_work` unless its own `work_dir` specifies otherwise (as `/cron` does with `cron/work`).
  - Holds its channel workspace and receives the channel preamble.
  - Never inherits settings from a calling task, and locks `work_dir` along with the worker keys.

#### Settings

`settings(self, settings)` receives the dict built by the base classes and returns the dict to use (`settings | {...}`):

- **Per-run `run()` parameters**: `model`, `max_budget`, `tool_profile`, `work_dir`, `chat_id`, `use_web_tools`, `use_memory`, `compaction`, `auto_classify`, `model_config`, and `docker_image`. A relative `work_dir`, whether set in a SEA or in a call option, resolves under the calling task's directory.
- `timeout`: Seconds a `run_agent` call waits for the script before handing back a job ID (3600 by default).
- `locked`: Keys that an explicit `run_agent` argument may not change.
- `hidden`: Setting `True` keeps the SEA out of the command list, so it is neither a `/command` nor a `run_agent` agent name. It remains loadable by path and usable as a base class, and the hidden `sorcar` SEA is what an empty `agent` runs.
- **Removed keys**: Former keys (`kind`, `preset`, `channel`, `allow_fan_out`, `is_parallel`, `inherit`, `extends`, `append_basic_tools`, `use_worktree`, `auto_commit`, and `append_to_*` or `add_to_*` prompt keys) are refused with an error message explaining what replaced them (`sea_settings.REMOVED_SETTINGS`).

Settings resolve in the following precedence order (lowest to highest):

1. **Caller or daemon defaults**: Parameters omitted by the SEA keep the calling task's values, or use the daemon's defaults for a channel (which inherits nothing from the calling task) or when the call passes `inherit: false`.
2. **Base class defaults**: Base class `settings()` values apply first.
3. **Subclass settings**: Keys returned by a subclass override its base class defaults.
4. **Explicit call arguments**: An explicit `run_agent` argument or option overrides the SEA's value unless the SEA lists that key in `locked`.

#### Methods and hooks

While `settings()` supplies data, text, tools, and execution hooks come from the remaining methods:

- `description()`: Returns one sentence summarizing the SEA, defined on every command SEA and printed by `/<name> help`.
- `prompt(self, task)`: Receives the task text and returns the prompt body (`{task_id}` in the returned string becomes the calling task's ID).
- `system_prompt(self, system_prompt)`: Receives the assembled system prompt and returns the prompt to use (return custom text to replace it, or `system_prompt + "\n\n" + more` to append).
- `tools(self, tools)`: Receives the run's toolset and returns the final tool list:
  - `tools + [mine]` adds custom tool callables to the built-in toolset.
  - Setting `"tool_profile": "none"` drops the built-in toolset so the returned callables plus `finish` form the agent's entire tool set.
- **Executor hooks**: Three hook methods run in the task's executor sessions (internal helper sessions are not hooked, and a `run_agent` or `run_parallel` child uses the hooks of its own layers rather than the parent's):
  - `llm_call_hook(self, new_messages)`: Runs before each model call.
  - `llm_response_hook(self, reply)`: Runs after each model reply and before any of the reply's pending tool calls execute (a tool that a CLI-backed model such as Codex ran natively during its turn has already executed). `reply` is an `LLMReply` containing the text, tool calls, call usage with `stop_reason`, step number, and the run's cost and token totals so far.
  - `tool_call_hook(self, name, args)`: Runs before each tool call.
- **`Verdict` return values** (imported from `base_sea` and returned by the response and tool hooks):
  - `ALLOW`: Lets the reply or tool call proceed.
  - `refuse(text)` (tool hook only): Suppresses the call and returns *text* to the model.
  - `allow_with_note(text)` (tool hook only): Lets the call run and appends *text* to its result (`finish` carries no note).
  - `end_run(result, success=True)`: Ends the run with *result* without running the call or any other still-pending call from that reply.

#### Tooling

- `/<name> check`: Loads the SEA class in chat and prints its inheritance chain, effective settings, model, tools, defined methods, and the sample prompt a run would use, or reports the first error.
- `sea lint [paths] [--fix] [--registered]`: Checks SEA files from the shell against the SEA contract:
  - Validates every bundled SEA by default; `--registered` adds the SEAs listed in your `SEAS.md`.
  - `--fix` atomically rewrites renamed and removed keys, old base classes, and verdicts. It reports `not fixed <path>: <why>` and saves nothing for a rewrite that would no longer parse, and for a script that was saved or removed while it was being rewritten.
- `sea docs [--check] [pages...]`: Regenerates the settings, base-class, channel, precedence, option, and command tables between `<!-- sea-docs: … -->` markers in documentation files:
  - Updates existing bundled pages by default.
  - `--check` only reports stale blocks without modifying files.
  - Reports `missing: <path>` when a page named on the command line does not exist.
  - Reports `error: <path>: <why>` and leaves the page as it is when a block has no closing marker. Without `--check`, a page with stale blocks that was saved or removed while its tables were rendered is reported the same way and left as it is (run it again).

One file is a complete custom agent:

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

class WeatherSea(WorkerSea):
    def description(self) -> str:
        return "Reports the current weather in a city (San Francisco when none is given) from wttr.in."

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """A worker run whose only tools are get_weather and finish."""
        return settings | {
            "max_budget": 0.50,
            "tool_profile": "none",
        }

    def prompt(self, task: str) -> str:
        return f"Look up the current weather in {task or 'San Francisco'} and report it."

    def system_prompt(self, system_prompt: str) -> str:
        return ("You are a weather assistant. Use the get_weather tool "
                "to look up weather, then call finish with the result.")

    def tools(self, tools: list[Any]) -> list[Any]:
        """With tool_profile "none" above, get_weather and finish are the whole tool set."""
        return tools + [get_weather]
```

```python
from kiss.server import sorcar

result = sorcar.run("Paris", sea_path="weather/weather_sea.py")
```

#### Slash commands

Every SEA folder in a scanned directory whose settings do not mark it `hidden` is registered as a chat slash command and sub-agent:

- **Direct execution**: `/xxx some text` runs `xxx/xxx_sea.py` directly in the active tab with "some text" as the task and the SEA's settings, system prompt, and tools applied to that run (with no relay turn by the chat agent and no nested sub-agent tab).
- **Help**: `/xxx help` prints the SEA's `description()` without making a model call.
- **Sub-task dispatch**: Any task can invoke the same SEA as a sub-task via `run_agent(agent="xxx", task=...)`.
- **Inline command descriptions**: If a task you type names a slash command elsewhere in its text, or an earlier task in the same chat does (such as `... You must use /xxx ...` followed by `continue`), each named command's `description()` is appended after the task under `# Slash commands the user named` so the agent knows what the command does before calling it with `run_agent`. A task that itself runs a slash command gets no such block, and neither does a sub-agent's task.
- **Composer completion popup**: Typing `/` at the start of any word in the composer opens a completion popup (a `/` inside a path such as `src/` or `@docs/` does not). Accepting a command replaces the whole command word, including any part after the cursor, while preserving the text before and after it. Because ranking is derived from task history, every surface shows commands in the same order:
  1. The three commands run most recently.
  2. Commands run at least twice, ordered from most-run to least-run.
  3. All remaining commands.

#### Bundled commands

Channel agents (`/slack`, `/gmail`, and others) register as slash commands, along with 34 of the 36 bundled SEAs in `src/kiss/agents/seas/` (the hidden `coding` and `sorcar` SEAs register no command, and the `base` folder holds the base classes rather than a SEA):

- `/ask`: Answers a question about the current task from its persisted events. In a chat with no running task, it answers about the task a new task there would continue (the task you loaded from history, else the chat's last task).
- `/sh`: Runs a shell command.
- `/sync`: Commits uncommitted changes in the checkout on the current branch, fetches `origin/main`, merges it into that branch, and pushes.
  - When remote machines are registered, `/sync` runs in three phases so every checkout ends up with what the others pushed:
    1. Runs `run_agent(agent="sync", machine=<name>)` one machine at a time on each machine's checkout of the same repository (located by remote URL regardless of directory path).
    2. Syncs the local checkout on the current machine.
    3. Runs the sync across every registered machine once more.
  - A merge that would overwrite git-ignored files of the checkout is refused with a message that gives their number and names up to 20 of them, and nothing is merged until they are moved away or deleted. Stopping the task ends the git command that is running.
  - Usage variants:
    - `/sync`: Runs with the SEA's built-in task text.
    - `/sync <remote>/<branch>`: Merges another remote branch instead of `origin/main`.
    - `/sync this machine only`: Skips remote machines (also passed to each remote sub-task so it does not fan out again).
- `/sync_history_and_memory`: Merges `history.db` and `memories/` across the local machine and every SSH-registered machine in one `sync_history_and_memory` tool call with no other tools and a $1 budget.
  - **Three-wave execution**: Connects to every SSH machine concurrently, over one multiplexed SSH connection per machine (machines registered by URL rather than SSH are reported as skipped; a machine that fails in one wave is omitted from later waves and reported as skipped or half-synced):
    1. Finds the Sorcar home directory of the daemon each machine was registered with (`~/.kiss` on a stock install or a branded install's own home directory, allowing stock and branded installs to sync with each other).
    2. Pulls each machine's database rows and memories into the local machine.
    3. Pushes the combined union back to each machine so a single run converges every machine that finishes all three waves.
  - **History merge (`src/kiss/scripts/sync_db.py`)**:
    - Unions tasks by ID and events by `(task_id, seq)`, carrying deletions across unless a row is younger than its deletion (since a reused ID is a new task); a key deleted again after reappearing travels with its newer deletion timestamp.
    - Stamps a task row leaving its home database with that machine's short host name in its `machine` column, keeps the existing name on rows originating from a third machine, and clears the stamp when a row returns to the machine it ran on. The Chats panel on every machine then lists synced tasks under the registered machine that ran them, while rows from unregistered hosts remain listed as local.
    - Holds back still-running tasks whose latest activity (the later of start time and newest event) is younger than 300 s on their home machine (or 24 h for rows still holding the web app's start placeholder) so they travel once finished without data loss.
  - **Memory merge**:
    - A memory page travels in either direction when its content hash differs between the two machines. A pull also takes a page that is the same on both when another machine of the run holds it in another version (other content, or its deletion), so that the latest write wins whichever machine is merged first.
    - Holds, on each side during the merge, the same memory lock an agent takes to write or delete a page, ensuring concurrent writes land cleanly before or after the merge.
    - The page with the newer `updated` timestamp wins; two writes no further apart than the measured spread of the machines' clocks are reported as a conflict instead, and each side keeps its own version.
  - **Usage variants**:
    - `/sync_history_and_memory`: Syncs every registered SSH machine.
    - `/sync_history_and_memory <machine>`: Syncs a single machine.
    - `/sync_history_and_memory dry run`: Reports what would travel without making changes.
- `/install`: Runs `./install.sh --non-interactive` concurrently across every SSH-registered machine via one `install_on_machines` tool call with a $1 budget.
  - Executes inside the private kiss checkout (the clone of `https://github.com/ksenxx/kiss.git` in each login's home directory).
  - Reports each machine as ok or failed with the trailing lines of its output and the remote-access password redacted.
  - Stopping the task ends the local `ssh` commands and starts no further one; an `install.sh` already started on a machine may still run there.
  - `/install <machine>[,<machine>]` installs only on the named machines.
- `/kssync`: Runs `/sync`, then `/sync_history_and_memory`, then `/install`, each as a blocking `run_agent` sub-task of its own, and reports what each did.
  - Before the three steps it dials every registered machine and registers again, over its ssh login, each one that no longer answers (its relay address changed, it was rebuilt, or it no longer has this machine registered), so `/sync` is not stopped by a stale registry entry.
    - An entry is replaced only when the machine answers at its new address. An entry that somebody removed or changed after it was dialled is left alone, and so is a machine that somebody registers again while the repair is under way.
    - Each machine that did not answer gets one outcome: `REGISTERED AGAIN`, `ANSWERS AGAIN` (the registration ended with an error, and the machine answers all the same), `STILL UNREACHABLE` with the reason, or `NO LONGER REGISTERED AS IT WAS DIALLED`.
    - Two repairs are left to you, and for these the `STILL UNREACHABLE` line gives the command to type. A machine whose entry has no ssh login needs `/machine add` (adding it by its URL takes its remote password), or `/machine remove` when another entry answers at its address: the entry is then what an older registration of that machine left behind. A machine whose ssh host key changed, as after a rebuild, is refused by ssh until you forget the old key with the `ssh-keygen -f <known-hosts file> -R <host>` command the report gives.
    - The one exception is an entry written by an older version, which has no key yet: dialling it enrols it, here as everywhere else (see `/machine` below).
  - A step that fails is reported and the next one still runs.
  - The text after the command (`/kssync this machine only`, `/kssync <remote>/<branch>`) goes to `/sync` alone; the other two steps cover every registered machine.
- `/good_morning`: Generates the morning greeting shown in the web app.
- `/recommendations`: Generates the stored next-task suggestions shown in the web app from your recent tasks, the last 3 days of messages in your connected apps, and what you clicked before: fifty per run, leaving out tasks you have already run. A suggestion you run is removed from the list.
- `/machine`: Registers, renames (`/machine rename <name> <new name>`, which changes only the name this machine calls it by), forgets, or lists remote Sorcar machines (each keyed machine listed with its short key fingerprint, or `key none yet` for a legacy keyless entry, one written by an older version: connecting to it, which listing does too, first tries to enrol it over its saved SSH login or stored remote password and to save it with its key and without the password; when that fails the entry is left as it was and the connection fails with the reason).
  - **Adding a machine**:
    - The name may hold 1 to 63 ASCII letters, digits, `.`, `_`, and `-`, starting with a letter or a digit. Left out, it is the address's host name, with every run of other characters turned into one `-` and the `.`, `_`, and `-` at its ends dropped (`machine` when nothing is left); a host name still too long that way needs a name typed for it.
    - `/machine add [name] user@host[:port]` (or `ssh://[user@]host[:port]`): Enrols once over SSH through the remote daemon's private inbox (`machine-inbox` in that daemon's home, `~/.kiss` by default), then connects directly to the remote machine's tunnel URL (or `https://<host>:<port>` if it has no tunnel, pinning the certificate returned in the reply when one is provided and otherwise verifying with the system trust store). No SSH port-forwarding is used; the saved SSH login is used by commands that run shell tools over SSH (`Bash(background=True, machine=...)`, `/install`, `/sync_history_and_memory`) and to bypass `$https_proxy` when dialling a direct pinned address. A host key seen for the first time is accepted and remembered; one that changed is refused, and the error ends with the `ssh-keygen -f <known-hosts file> -R <host>` command that forgets the old key, to run when the machine was rebuilt.
    - `/machine add [name] <https://...> <password>`: Enrols over the remote daemon's tunnel or HTTPS URL using its remote password, switching to the machine's tunnel URL if it reports an answering one. A bare `host[:port]` is read as `https://host:port`, on port 8787 when none is given; a URL written with its scheme and no port is dialled on HTTPS's port, 443. The password is proved in the handshake and is not kept in `machines.json`, but the typed `/machine add` command (password included) stays in the task history like any task text.
    - Every machine link runs over a CNSA 2.0 post-quantum channel (ML-KEM-1024 key exchange, ML-DSA-87 machine identity keys, AES-256-GCM frame encryption, and SHA-384). Subsequent links verify each side's signature against its registered public key; a password-enrolment handshake signs the presented keys and proves the remote password in both directions before recording the new key.
  - **Full mesh**:
    - Adding a machine sends it the other existing keyed machines during enrolment (excluding any replaced entry of the same name and skipping legacy keyless entries) and introduces it to the other surviving keyed peers (contacting those with a URL and queuing peers that are offline or have no URL) so reachable peers whose cards include a URL can connect directly (cards without a URL cannot be dialled back; if the newly enrolled machine cannot be reached at its URL and that entry is still in `machines.json`, not concurrently changed or removed during the check, it stays registered and reports an unreachable error). Queued introductions for offline peers are retried after a successful non-`machineIntroduce` request on a freshly opened outbound request socket to that peer, and rejected or failed batches stay queued.
  - **Removing a machine**:
    - `/machine remove <name>` removes the machine locally and, when the registered entry has both a key and a URL, makes one best-effort request asking it to forget this machine as well so neither side trusts the other once it confirms (other machines in the mesh keep their own links; legacy keyless entries need no remote request, and if a keyed machine has no URL or does not confirm removal, it may still keep this machine's key so remove this machine there too).
  - **Remote chats and task routing**:
    - Merges every registered machine's tasks alongside local tasks in the Chats panel, ordered with running tasks first, then pinned ones, then the rest, each newest first.
    - Keeps displaying the page an unresponsive machine last answered with rather than dropping it, both for the unfiltered list and for the latest search or tag view it answered; for any other filtered view, when the machine has never answered, or after its registration changes, it contributes nothing until it answers again.
    - Exposes the machine in the chat header's machine drop-down to run chat tasks remotely, and supports `run_agent(machine=<name>, ...)` to run sub-tasks there using that machine's tools, files, and models (nesting its tab under the caller's on every surface). The drop-down lists this machine and then every registered one, follows the registry without a reload (a machine added, renamed, or removed, in the **Machines** section of the right sidebar or by `/machine`, shows there within moments), and marks a machine that does not answer `(not reachable)`. **New chat** opens on the machine the active chat header shows, not on the machine picked last.
    - With a registered machine shown in the chat header, Settings shows and saves that machine's **Max budget per task**, **Default model** and **Fallback model on a content-policy refusal** (among its models), and **Default working directory** (among its folders); a folder or model the machine refuses is named in a notice, and the rest is saved.
- `/merge`: Resolves a conflicted git merge.
- `/task_update`: Generates a progress report on a task.
- `/eta`: Estimates how long a running task still needs (`/eta <task id>`). The answer says what the task has done so far and ends with a sentence of the form `Time left: 9-41 min, most likely 19 min (uncorrected estimate 8-20 min, most likely 12 min).`, or `Time left: unknown.` when the agent cannot tell. The numbers in brackets are the agent's own estimate; the ones before them are that estimate corrected by code, with no further model call, from how the earlier estimates of tasks that have since finished turned out (the task history holds each estimate next to the time its task really ended). The agent has one tool that reads the task's history and no other but `finish`. The progress report of a running task in the **Task Info** section is this agent's answer.
- `/autorouter`: Routes tasks across models automatically (see [Router agents](#router-agents) above).
- `/brautorouter`: Runs the `/autorouter` protocol on Amazon Bedrock models (Claude and OpenAI GPT).
- `/bestrouter`: Runs the multi-model router protocol (see [Router agents](#router-agents) above).
- `/orbestrouter`: Model router variant (see [Router agents](#router-agents) above).
- `/ccxbestrouter`: Runs the `/bestrouter` protocol on Claude Code and Codex models.
- `/brbestrouter`: Runs the `/bestrouter` protocol on Amazon Bedrock models (Claude and OpenAI GPT).
- `/skillopt`: Optimizes a skill or prompt constant against an evaluation set.
- `/write_paper`: Writes a research paper.
- `/review_paper`: Reviews a research paper.
- `/revise_and_review_paper`: Iterates on revising and reviewing a research paper.
- `/write_patent`: Drafts a utility patent application in the 37 CFR 1.77 layout with proofreader gates and a DOCX/PDF build.
- `/review_patent`: Reviews a draft or published patent like an examiner, claim by claim: prior-art search, eligibility, novelty, obviousness, and definiteness.
- `/git_extract_knowledge`: Builds and maintains a repository's durable memory.
- `/memory_consolidate`: Merges near-duplicate memory pages without losing a fact.
  - Takes up to 10 groups of pages at similarity 0.9 or more that fit in one page together (`--limit N` changes the number), the most similar first. The task's model writes the page that would replace each group; a model of another family where one is configured (`--judge <model>` names it) writes questions from the original pages, checks that the new page answers every one, and reads both sides for a fact that went missing.
  - A dry run by default: it reports what it would merge and writes nothing. With `--apply` in the task text it merges the groups that pass, keeps the originals in `<memory>/.archive/` and records the groups it left alone for a lasting reason (separate records, a merged page too large, a fact not kept) so the next run moves on to others. A group whose check ended in a reply that could not be used is not recorded and is examined again.
  - `--list` shows past merges, `--restore <merge>` undoes one (without needing `--apply`), and `--memory <name>` narrows the job to one memory (a `--restore` of a merge of another memory is then refused).
- `/memory_quiz`: Checks that what your finished tasks learned can be found in memory.
  - For each task of yours from the last 2 days (`--days N`; at most 20 per run, `--limit N`) that ran on this machine and ended in a report, the quiz run's model writes up to 5 questions about the durable knowledge in the report, and the checking model (chosen as for `/memory_consolidate`) confirms that the report states each answer. Memory is then searched as a new task in that directory would search it, and the checking model reads the first 5 results.
  - Each question ends as a hit (found), a retrieval gap (stored, but the search did not bring it up) or a construction gap (never stored). `--task <id prefix>` questions one task.
  - Writes only its log, `<memory root>/.quiz/log.jsonl`, unless the task text holds `--write`; then the facts of a task's construction gaps go into one new page marked `writer: quiz`, each with the report sentence it came from.
- `/write`: Writes prose for a general audience.
- `/devtools`: Drives a web app like a developer in DevTools (`/devtools <page or app, what to do or what is broken>`):
  - Verifies every click with `evaluate_script`, `list_console_messages`, `list_network_requests`, and `wait_for` rather than re-reading the accessibility tree.
  - Switches browser tools on automatically and reaches your own Chrome via `attach_to_chrome` or `use_my_chrome`.
- `/gepa`: Runs GEPA, the reflective text optimizer, from pseudocode adapted from the official `gepa-ai/gepa` implementation and appended to the SEA's system prompt (`/gepa <the texts to optimize, the train and validation data, the evaluation command or metric with its feedback, and the budget>`):
  - **Optimization iterations**:
    1. Scores the system's seed texts (prompts, instructions, code, configuration) on the validation set.
    2. Draws a candidate from the per-example Pareto front on each iteration and runs it on a minibatch of 3 training examples.
    3. Passes the full outputs and feedback to the SEA's `reflect` tool, which makes one fresh call to the reflection model (the run's model unless the task names another) on the official reflection prompt with no tools and no memory of the run to rewrite a single component. The agent never writes or edits candidate texts itself.
    4. Keeps the rewrite only when the minibatch total improves, then scores it across the whole validation set (running the official merge of two frontier candidates when the task requests it).
    5. Stops at the task's metric-call budget (10 validation passes when none is given).
  - **Engine script and saved state**:
    - The agent writes `gepa.py` once from the pseudocode to handle bookkeeping (Pareto fronts, seeded draws, and budget), and `gepa.py` alone runs the evaluation command so the metric-call count matches the official engine.
    - Stores `state.json`, `log.jsonl`, `candidates/`, and `records/` in `<scratch dir>/gepa`, allowing a continued run to resume.
- `/remember`: Adds a standing instruction in `~/.kiss/AGENTS.md`.
- `/forget`: Removes a standing instruction from `~/.kiss/AGENTS.md`.
- `/timeline`: Draws the sub-agents of a task as an SVG Gantt chart from the task history and shows it in the result (`/timeline <task id or its first six or more characters>`):
  - A caption over the chart names the task (`Task <first 8 characters of its id>:`) and shows the task's whole prompt as it was written, wrapped over as many lines as it takes, then a line with the number of sub-agents.
  - One thin bar per sub-agent in the order they started, coloured by role. The model reads how the sub-agents' task texts open (the `timeline_agents` tool) and names the roles; the `draw_timeline` tool draws everything else from the history and refuses roles that leave a sub-agent out.
  - Dashed lines mark task updates and `/ask` questions, numbered lines the messages you sent to the running task (a message you edited while it waited reads as its last edit), and numbered shaded bands every stretch of over 10 minutes that the task spent in one tool call while no sub-agent ran; a note under the chart says what the task was waiting on.
  - A sub-agent with no recorded end (still running, or killed) is drawn pale, up to the end of the run.
  - Writes `reports/timeline-<first 8 characters of the task id>.svg` in the work dir unless the task names another path.
- `/vulnaudit`: Audits the Python sources of the task's work directory for candidate security weaknesses, read-only (`/vulnaudit [--path <dir>] [--max-files N] [--review]`):
  - The audit is a job run by code, not by the model. The model's one request starts the single no-argument tool `audit_repository`, whose report ends the run, so no tool runs on arguments a model chose and no source text reaches the model that drives the run. Its settings give the run a $5 budget and, when it is dispatched with `run_agent`, a 30-minute wait.
  - Files are parsed (`ast.parse`), never imported or run, so every finding is an unverified candidate for a person to check.
  - The reading stays inside the work directory: `--path` must name a directory inside it with no symbolic link among its components, no link is followed below it, and below the audited directory, version-control, environment, and cache folders (`.git`, `.venv`, `node_modules`, `__pycache__`, `site-packages`, and the like) are not entered. Bounds: 2,000 files (`--max-files N` lowers it), 512 KiB per file, 32 MiB in all, 24 directory levels, and 100,000 directory entries. The report says when a limit ended the reading early and what was left out.
  - Ten kinds of finding, each with its file and line, CWE, confidence, the reason it was reported, and a fix: command injection (CWE-78), code injection (CWE-94), SQL injection (CWE-89), path traversal (CWE-22), SSRF (CWE-918), unsafe deserialization (CWE-502), template injection (CWE-1336), disabled TLS verification (CWE-295), weak password hashes (CWE-916), and insecure temporary files (CWE-377). The HTML report lists at most 200 of them, the more confident first.
  - `--review` has a model comment on the first 20 findings (`likely`, `unlikely`, or `unclear`, with a reason) from an excerpt of six lines on each side of the reported line. It is the one option that sends source text to a model, so it counts only where the task asks for it as a word of its own and does not say otherwise. The review is a call without tools, charged to the task, to `openrouter/openai/gpt-6.3-astra-max`, then `openrouter/z-ai/glm-5.4`, then `openrouter/moonshotai/kimi-k3.1-pro`: the next reviewer is asked only when the one before is out of quota or unavailable. A refusal that reaches the audit ends the review, as does the first finding without a verdict. Like any single generation without tools, a request that the provider refuses on content policy is made once more on the refusal fallback model when that model can run (see [Provider errors and fallback](#provider-errors-and-fallback)); otherwise the refusal reaches the audit. A verdict is a note: it never removes a finding or changes its status.

Additional bundled SEA rules and registration:

- **No pinned models**: Routers aside, none of these commands pins a model in its settings: each runs on the caller's model.
- **Hidden bundled SEAs** (`"hidden": True` in `settings()`, so neither registers a slash command):
  - `sorcar`: The plain sub-agent `run_agent` uses when `agent` is empty.
  - `coding`: The unattended benchmark harness whose generated per-trial SEAs are loaded by path.
- **Custom SEA registration and docs**:
  - List custom SEA folders, one per line, in `~/.kiss/SEAS.md`; changes are picked up within two seconds.
  - Full documentation for the `settings()` contract, type checking, hooks, and dispatch flow is in [src/kiss/server/README.md](src/kiss/server/README.md) and [docs/sea-commands.md](https://kisssorcar.github.io/docs/sea-commands.md).

### Skills, MCP servers, and customization

#### Agent Skills, Extensions, and Plugins

- **Skills** are loaded from:
  - `~/.kiss/skills` and `<project>/.kiss/skills`
  - Installed extensions (`~/.kiss/extensions/<name>/`) and installed plugins (`~/.kiss/plugins/<name>/`)
  - Claude skill directories (`~/.claude/skills`, `<project>/.claude/skills`)
  - `.agents/skills` (user and project)
  - The git-ignored `src/kiss/agents/claude_skills/` folder of the checkout, where Claude Code plugins can be dropped (`<plugin>/skills/<name>/SKILL.md`, loaded as `<plugin>:<name>`).
- A `SKILL.md` file whose YAML frontmatter does not parse still loads without metadata, using its first paragraph as the description.
- No skills ship with the repository itself.
- For the machine owner, the web app's **Skills · Extensions · Plugins** panel has three tabs. Each lists what is added, searches, adds a found item after a security check, and deletes an added one with the trash button of its row. These installations are machine-wide. When the check finds something for you to look at, the row shows the findings with **Add anyway** and **Cancel**. **Add anyway** adds what that review was about: an item that changed since, or in which a later check found something else, is checked again first.
- The **Skills** tab adds a skill from the [skills.sh](https://skills.sh) registry to `~/.kiss/skills`:
  - Only a skill kept in a GitHub repository can be added, and one whose name the agent already has is refused.
  - A skill may hold at most 500 files, 5 MiB in one file, and 20 MiB in all, in folders at most 32 deep, and nothing but plain files (no links, no sparse files).
  - The skill is taken from the default branch of its repository. The repository archive may be at most 256 MiB, with 100,000 entries and 2 GiB unpacked, and a download may take 5 minutes.
  - A file name with a backslash, a colon, a control or invisible character, or bytes that are not UTF-8 is refused.
  - The model that reads the skill is the default model of the first configured provider. If it declines, a model of another family is asked and the skill needs your review. A request that the provider itself refuses on content policy is made once more on the refusal fallback model when that model can run (see [Provider errors and fallback](#provider-errors-and-fallback)), and a review that this brings back is no decline. `KISS_SKILL_JUDGE_MODEL` names the models to ask instead, separated by commas.
  - `KISS_SKILLS_REGISTRY_URL` and `KISS_SKILLS_ARCHIVE_URL` replace the addresses the registry (`https://skills.sh`) and the repository archives (`https://codeload.github.com`) are read from.
  - A skill of yours or of the project can be deleted; a skill that comes with Sorcar, an extension or a plugin cannot.
- The **Extensions** tab adds a Gemini CLI extension (a repository with a `gemini-extension.json`) to `~/.kiss/extensions/<name>/`, and the **Plugins** tab a Claude Code plugin to `~/.kiss/plugins/<name>/`:
  - Extensions are searched in the [gallery of Gemini CLI extensions](https://geminicli.com/extensions/), plugins in Anthropic's marketplaces on GitHub (`anthropics/claude-plugins-official`, `anthropics/claude-plugins-community`, `anthropics/knowledge-work-plugins`). A query that names a repository (`owner/repo`) is also asked of that repository.
  - The agent uses an added one's skills, commands, sub-agents and context file through the `skill` tool, and its MCP servers. Hooks, themes and language servers are not used; the row says so.
  - An MCP server of an extension or plugin does not see your API keys: it is started with `HOME`, `PATH` and the like, the variables in the `.env` file of its folder, and the variables its definition names. The row says which variables are still to be set there.
  - One with an MCP server is added only after you have seen what the server runs and pressed **Add anyway**. One the check blocks is never added.
  - It may hold at most 10,000 files and 100 MiB. Checking a large one takes minutes.
  - `KISS_EXTENSIONS_CATALOG_URL`, `KISS_PLUGIN_MARKETPLACES` (repositories separated by spaces or commas), `KISS_GITHUB_RAW_URL` and `KISS_GITHUB_API_URL` replace the catalogue, the marketplaces and GitHub's addresses.

#### MCP servers

- **Discovery**:
  - For the machine owner, discovers server configurations from installed extensions (`~/.kiss/extensions/`), installed plugins (`~/.kiss/plugins/`), `~/.kiss/mcp.json`, `<project>/.mcp.json`, and `<project>/.kiss/mcp.json` (later sources override earlier ones).
  - A server entry's `includeTools` and `excludeTools` (lists of the server's tool names, as in Gemini CLI) select which of its tools the agent gets: an excluded tool is not offered, and a non-empty `includeTools` offers only the tools listed there (an omitted or empty list leaves every tool that is not excluded on offer).
- **Authentication**:
  - Signs into remote servers that follow the MCP authorization spec (Notion, Linear, Asana, or any URL) directly from chat via the `connect_mcp_server` tool (`zoom` is also supported using a pre-registered app named by `KISS_MCP_ZOOM_CLIENT_ID`).
  - Stores tokens under `~/.kiss/mcp_auth/`, one file per server name and URL, so a server with the same name at another URL is never handed another server's token.
- **Config locking and runtime behavior**:
  - Holds a single lock at `~/.kiss/mcp.lock` across every config edit (such as saving a signed-in server or removing one) instead of leaving a `.lock` file next to a checked-in `.mcp.json`.
  - Refuses to overwrite any file that is not valid `{"mcpServers": {...}}` JSON, preserving existing servers if a hand-edited file contains a syntax error.
  - Reads each server's tool list page by page using `tools/list` cursors.
  - Cancels an active MCP tool call immediately on the session loop when stopped by the user instead of waiting it out.
- **Input schema normalization** (reduces each MCP tool's input schema to the subset every model provider accepts):
  - Retains `type`, `description`, string `enum`, `properties` with `required`, and `items`.
  - Normalizes `anyOf`, `oneOf`, or a list-valued `type` into `anyOf`, the single union keyword supported by Gemini's declaration schema.
  - Replaces local `$ref` pointers (`#/$defs/Name`, emitted by Pydantic and FastMCP for nested models) with their targets and expands `allOf` into its members: sibling keywords override inlined ones while `properties` and `required` are merged across all members, and chained alias references are followed in turn.
  - Stops recursive expansion at the target's type when hitting a reference already being resolved (a self-referencing model or cycle of aliases) or once the declaration grows to 5,000 nodes.
  - Omits remote or dangling `$ref` pointers, `additionalProperties`, `format`, bounds, and similar keywords.
  - Declares any node without an explicit type as an object when it has `properties`, an array when it has `items`, or a string otherwise.
- **Deferred tool loading**:
  - Includes every configured server's tool definitions in every model request by default.
  - Defers servers when configured (off by default: set `"alwaysLoad": false` in a server entry, or set an `mcp_upfront_tool_chars` budget in `config.json`), exposing their tools on demand through `mcp_tool_search` and `mcp_tool_call`.
  - Deferring saves tokens at the cost of some accuracy and, in the evaluation run for it, did not improve reasoning.

#### Tricks

- Loads "Tricks" (inject-instruction snippets) from `~/.kiss/MY_INJECTION.md` and the bundled `src/kiss/INJECTIONS.md`; editing promptlets changes only the first file.
- The Inject panel, opened by **Inject promptlet** in the composer's `...` menu, lists, inserts, edits, and deletes promptlets.
- A promptlet added or edited there must not be empty and cannot contain a line that is a bare `##` or starts with `## ` (the delimiter used to split sections in the file; `###` headings are allowed).

## Messaging & Third-Party Agents

KISS Sorcar includes 44 third-party agents that act on messaging services, mailboxes, devices, and web services on your behalf (see [src/kiss/agents/third_party_agents/README.md](src/kiss/agents/third_party_agents/README.md) for the complete catalog, credentials, and 26 worked examples).

### Channel agents

32 of the 44 agents are messaging-channel agents:

- BlueBubbles
- DingTalk
- Discord
- Email (IMAP/SMTP)
- Feishu
- Gmail
- Google Chat
- Home Assistant
- iMessage
- IRC
- LINE
- Matrix
- Mattermost
- Microsoft Teams
- Nextcloud Talk
- Nostr
- ntfy
- Phone Control
- QQ
- Signal
- SimpleX
- Slack
- SMS
- Synology Chat
- Telegram
- Tlon
- Twitch
- Webhook
- WeCom
- WeiXin
- WhatsApp
- Zalo

### Service agents

10 agents are service agents that provide authenticated API tools for productivity and data services:

- Brave Search (`kiss-brave`)
- Firecrawl (`kiss-firecrawl`)
- GitHub (`kiss-github`)
- Google Calendar (`kiss-gcal`)
- Google Docs (`kiss-gdocs`)
- Google Drive (`kiss-gdrive`)
- Google Sheets (`kiss-gsheets`)
- Notion (`kiss-notion`)
- Overleaf (`kiss-overleaf`)
- PostgreSQL (`kiss-postgres`)

### Infrastructure agents

2 infrastructure agents complete the set of 44:

- **A2A agent** (`kiss-a2a`), exposing Sorcar over the agent-to-agent protocol.
- **OpenAI-compatible server** (`kiss-oai`).

### Dispatch, CLI, and inbound gateways

- **Chat dispatch**:
  1. State what you want in a chat task (for example, "send 'running late' to Alice on WhatsApp" or "list my open GitHub PRs").
  2. Sorcar dispatches the matching agent through its `run_agent` tool (`run_agent(agent="whatsapp", task=...)`).
  3. The channel SEA (a class deriving from `ChannelSea`) runs in `$KISS_HOME/channel_work`:
     - Inherits nothing from the calling task.
     - Runs with the channel's authenticated tools and its own system-prompt preamble.
- **CLI entry points**: Each agent provides its own CLI entry point (`kiss-slack`, `kiss-gmail`, `kiss-whatsapp`, and others).
- **Multiple accounts**: Every connector supports multiple named accounts except iMessage (which uses the Mac's Messages app), WhatsApp (one bridge per machine paired with one phone), and the Govee smart-light helper `govee.py` (one API key). The default account is `default` (kept in the connector's usual folder); named accounts use 1 to 32 lowercase letters, digits, and `_` starting with a letter or digit, stored under `$KISS_HOME/third_party_agents/<connector>/accounts/<account>/` (Slack keeps `slack/<workspace>/`, and its workspace names are not held to that rule). Pick an account with `options={"workspace": "<account>"}` in `run_agent` or `--workspace <account>` on the CLI; `--list-workspaces` lists the connected accounts (Slack lists the workspaces that have a token file or a vault entry, each with the state of its token) and `--delete-workspace <account>` forgets that account's sign-in on this machine and leaves the account at the service in place (`default` is signed out and keeps its folder; a named account's folder and vault entry are deleted too, as are those of any Slack workspace, `default` included). Matrix and Nextcloud Talk also try to revoke at the server what a browser sign-in obtained (an OAuth session, a Login Flow app password).
- **Inbound gateways**: Gateway-capable channels also operate **inbound**:
  - Requesting a gateway in chat (for example, "an always-on Telegram gateway") sets up a recurring poll tick. It is scheduled as a command job that runs the channel's CLI (every 2 minutes by default), so a tick that finds no new message costs no tokens; a gateway becomes a prompt job only when you explicitly ask for one.
  - Each poll tick runs every new message as a Sorcar task with thread continuity, sender allow-lists, and an optional pairing handshake.

### Sign-in

- **On-demand connection**:
  - Every service agent carries `check_<service>_auth` and `authenticate_<service>` tools so a task can connect a service on the spot.
  - Clicking any service tile in the **Connectors** tab of the web app's right sidebar opens an inline accounts window under that tile's row showing its connected accounts (Escape, its close button, or a second click on the tile closes it). **Add account** opens a name field (`default` is filled in while the default account is not connected) and starts a new chat to connect that account; for single-account connectors (iMessage, WhatsApp, or any connector on an older daemon), **Add account** connects `default` right away and the window explains why.
  - Each connected account has its own row. For the machine owner, **Use for tasks** (on a gateway-capable service) sets up an always-on gateway on one of that account's chats so messages sent there run as tasks on this machine and replies go back there; the row then shows "takes tasks from" that chat, the tile carries a badge, and **Stop channel** removes that account's gateway job while keeping its sign-in. The trash button asks **Delete** or **Cancel**: **Delete** stops that account's gateway jobs too and forgets its sign-in stored on this machine without touching the remote account.
- **OAuth flows**:
  - Gmail, Google Calendar, Docs, Drive, Sheets, and Chat sign in to Google directly (authorization code with PKCE and a loopback redirect) and call Google's APIs from your machine, with no broker in between. Each agent asks only for the scopes its tools need and keeps its own token: in the Muse vault on Linux (else in a file only you can read).
  - Google issues tokens only to an OAuth client of a Google Cloud project, and KISS ships no verified Google app, so the first Google sign-in needs a free client of type "Desktop app" that you own. With none configured, `authenticate_<service>()` opens Google's one-page client setup, where the agent creates the client and reads its ID and secret back in your Chrome or in the Browser tab, or you copy them. One client serves all six agents; `KISS_GOOGLE_CLIENT_ID` and `KISS_GOOGLE_CLIENT_SECRET` supply one from the environment when none is saved. A "Desktop app" client you downloaded for an earlier KISS version (`credentials.json` in a Google agent's folder) is taken over, so you are not asked to create another.
  - Google Chat, the sixth Google agent, has two conditions of Google's own: the Chat API serves Google Workspace accounts only, and sending or changing anything needs a Chat app configured in the client's Cloud project (reading does not). The agent can instead act as a Chat bot from a service-account key kept locally at `$KISS_HOME/third_party_agents/googlechat/service_account.json`.
  - GitHub, Microsoft Teams, Slack, and Discord use public OAuth apps with device-code or PKCE flows and no client secret. No KISS-owned app is registered for them yet, so the sign-in asks for the client ID of an app you registered, set in `KISS_<PROVIDER>_CLIENT_ID`.
- **Browser completion**:
  - A browser sign-in (OAuth or a QR code) opens in your own browser, where you are signed in already: your Chrome when the KISS Sorcar Bridge extension is connected there ("Drive my Chrome" in Settings), else your default browser, on the machine you sit at even when the task runs on a registered machine. In your Chrome the agent completes the page itself (it picks the account and presses Allow) and asks you only to enter a password or a code on the page; in your default browser it tells you what to press. When you watch KISS only from another device (a phone or a laptop through the tunnel), the agent gives you the link to open in that device's browser; a sign-in that has to end on the daemon's machine (a `localhost` redirect, a QR code file) is shown in the streamed Browser tab instead. In the Browser tab the agent completes the page in front of you, as it does in your Chrome: it takes over the tab the page opened in, asks you only to enter a password or a code in that tab, and closes the tab when the sign-in is done (a QR code stays yours to scan). That browser gets none of the agent's cookies, and the agent's own browser gets none of the session you signed in to. The agent never asks for your password in these flows, and no sign-in tool takes a 2FA code.
  - The other connectors take a credential as a tool argument: API-key services (Brave, Notion, Telegram, and others) open the provider's developer portal, where the agent creates the token and reads it back in your Chrome or in the Browser tab, or you copy it; Email and BlueBubbles take a password, IRC an optional server password, Nextcloud Talk an app password in place of its browser sign-in, and PostgreSQL a connection URI that carries one.
- **Linux credential isolation**:
  - For the machine owner on Linux, credentials for the 24 Muse-covered connectors (the six Google agents among them) are isolated by default behind a local auth daemon that starts on demand (managed with `python -m kiss.agents.third_party_agents.muse_auth status|grant|revoke|audit|stop`). Named accounts keep separate vault entries (`<service>-<account>`, such as `telegram-work`; a named Slack workspace's is `slack-<slug>-<hash>`, both parts made from its name) that inherit the connector's host allow-list and read/write policy.
  - The daemon swaps opaque surrogate tokens for real tokens at the network edge and enforces an allow/deny/ask policy with an audit log.
  - Set `KISS_MUSE_AUTH=0` to opt out.

## Models Supported

KISS Sorcar ships a catalog of **1183 models** across **7 provider categories**:

- **Catalog metadata**:
  - **Built-in prices**: Standard token rates, plus `image_output_price_per_1M` for generated image tokens on image-generation models (Gemini image models bill generated image tokens well above their text output rate; models without `image_output_price_per_1M` bill image tokens at their text output rate).
  - **Context lengths**.
  - **Capability flags**:
    - `fc`: function calling
    - `gen`: generation
    - `emb`: embedding
    - `dec`: typed decisions via OpenRouter's `/api/alpha/decisions`
- **Catalog files and provider grouping**:
  - Source of truth: [src/kiss/core/models/MODEL_INFO.json](src/kiss/core/models/MODEL_INFO.json).
  - Per-provider counts and full model list: [MODELS.md](MODELS.md).
  - Models are grouped by the provider that routes them:
    - `cc/*` (Claude Code CLI) and `codex/*` (Codex CLI) are categories of their own.

### Effort aliases

- **Vendor effort ladders**: Any model whose reasoning effort the updater could set is listed once per accepted level on the vendor's ladder (every level up to the highest accepted by the probe):
  - OpenAI family: `-low`, `-medium`, `-high`, `-xhigh`, and `-max` on the models that accept it (GPT-5.6 and the GPT-6 family, on OpenAI's API and as `openrouter/openai/*` and `openrouter/~openai/*` entries). OpenAI accepts `max` over its Responses API only, so a direct model has a `-max` alias only while the catalog runs it over that API. The OpenRouter OpenAI entries are not probed: their levels are read from OpenRouter's model listing. Bedrock GPT IDs stop at `-xhigh`.
  - Claude and Moonshot/Kimi models: up to `-max`
  - Gemini (`gemini-*`, including the Gemini flash and `gemini-4-argon` families): `-low`, `-medium`, `-high`, and `-xhigh` on the models that accept it (`gemini-4-neon` and `gemini-4-hydrogen`)
- **Alias behavior**:
  - Each alias sets `alias_of` to its base model, keeps the same prices and context length, and pins a `thinking` level.
  - The level suffix is stripped before calling the provider.
- **Claude Code CLI (`cc/*`) entries**:
  - `cc/claude-*` entries are never probed because the `claude` CLI runs an unsupported level at the highest level below it instead of rejecting it; each `cc/claude-*` entry mirrors the level and aliases of its direct `claude-*` twin.
  - `cc/opus`, `cc/sonnet`, and `cc/haiku` name no fixed model and carry no effort aliases.
- **Gemini (`gemini-*`) thinking configuration**:
  - Direct `gemini-*` models are probed on Gemini's `low`/`medium`/`high`/`xhigh` scale and send the level via `thinking_config.thinking_level`.
  - `openrouter/google/gemini-*` entries are never probed, because OpenRouter accepts `xhigh` even for the Gemini models that Google rejects at that level; an entry mirrors the level and aliases of its direct `gemini-*` twin, and one with no direct twin in the catalog carries no level and no effort aliases.
  - Requesting `xhigh` or `max` through `reasoning_effort` maps to the model's top level: `xhigh` when the catalog lists an `-xhigh` alias for the model, else `high`.
  - When `model_config` specifies neither a level nor a budget, the entry's catalog `thinking` level is sent (so `gemini-4-argon-high` runs at high).
  - `include_thoughts` remains enabled unless `model_config` sets it to false, so thinking output appears in the UI.
  - If a reply is cut short by the output cap, the low-effort retry is skipped when the configured level is already low.

### Cost and budget tracking

A request or turn is billed in one of two ways: a call whose model adapter returns a cost (the charge an `openrouter/*` or OpenRouter decisions response reports — including upstream inference cost on BYOK requests — and the price of a `cc/*` or `codex/*` turn an API key paid for) is billed that amount, and every other call is priced from the catalog and scaled by the tier its response reports (including Bedrock regional/GovCloud multipliers, unbilled Anthropic refusals, and provider-routed deprecations such as `gemini-2.5-pro` and `gemini-2.5-flash`).

- **Prompt-cache levers (`KISS_CACHE_LEVERS`)**: Six named levers control prompt-cache placement, keep-alive pings, lifetime, bulk stubbing, and summary generation (comma-separated allowlist of enabled lever names; `all`/`1`/`on`/`true`/`yes` enables every lever; `none` disables all of them to restore pre-lever requests). By default, `order` (keeps per-task prompt fields after shared system blocks and moves `AGENTS.md` into its own cached shared block), `prefix` (sends explicit prefix breakpoints for Claude via OpenRouter and GPT-5.6+ on OpenAI/OpenRouter/Bedrock, and `prompt_cache_key` for DeepSeek/Grok/Kimi/GLM via OpenRouter), and `pings` (sends keep-alive pings every 240 seconds during long tool calls to refresh the 5-minute TTL for Claude via OpenRouter, matching the Anthropic route) are **on**; `ttl` (long-lived shared-prefix cache: 1 h for Claude on the Anthropic API, Bedrock Claude 4.5+ excluding Sonnet 4.5, and API-billed Claude Code CLI, or 12 h for GPT-5.6+ on `api.openai.com` when `prefix` is also enabled, reported as `cache_write_long`), `stub` (bulk tool-output clearing on Bedrock/OpenRouter Claude and GPT-5.6+), and `summary` (writes the 10-step progress summary via a cheaper same-family small model from a step digest instead of a task-model turn; Gemini runs and models without a cheaper same-family small model keep their own `summary` tool) are **off** by default. See [src/kiss/server/README.md](src/kiss/server/README.md) for the exact route and configuration details.

### Provider errors and fallback

- **Fallback model**: A run fails over to another model at most once, with a warning in the chat that names both models. After a non-retryable provider error (an invalid API key, an unavailable model, a credit balance that is too low), it switches to the fallback the catalog declares for the model or, with an OpenRouter key configured, to the same model on OpenRouter when the catalog lists it there; with neither, there is no switch. After an output-cap cut-off or repeated empty turns, it prefers a configured model of another family.
- **Content-policy refusals**: When a model refuses a request on content policy (a safety refusal, a content-filter stop, or a request the provider rejects as flagged, with an error or as a failed response), the run continues on the model named by **Fallback model on a content-policy refusal** in **Settings**, `openrouter/minimax/minimax-m4` unless you pick another (`refusal_fallback_model` in `config.json`; `KISS_REFUSAL_FALLBACK_MODEL` sets the default, and an empty value turns it off). A project can name its own in its panel, which its chats then use. The fallback model runs at its own provider with that provider's key (a custom model on its own endpoint), never on the endpoint of the model that refused. It is skipped when it is the model that refused (by whatever route), when it cannot call tools, or when its provider has no key on the machine; the run then prefers a configured model of another family, then the fallback the catalog declares for the model or its OpenRouter twin, and when no switch is possible it retries the refusal once with the task's context restated. A single generation without tools (a non-agentic run) is made once more on the fallback model, except after a refusal that arrived as a failed response, and has no other recovery.
- **Network outages**: A request that could not connect to the provider (DNS, TCP, or TLS failed) is retried, with waits that double from one second up to a minute. The retries end after 12 failures in a row (about five minutes) once a model has answered in the run, and after 3 before that; the run then continues on the fallback model when there is one.
- **Cut-off replies**: A reply whose stream ends before it is complete (the connection was cut on the way, or the provider reported the response as failed) is requested again. The third such failure in a row ends the session: when a model has answered in it, the task goes on in a new session that starts from a summary; otherwise the task ends with the error. A failed response that reports an error no retry cures (an invalid API key, an unavailable model, a credit balance that is too low) or credits held by running requests ends the session at once instead, and one flagged on content policy is handled as a refusal (see above).
- **Credits held by running requests**: OpenRouter refuses a request (HTTP 402, `in_flight_budget_exhausted`) while the requests still running on the key, the task's own parallel sub-agents included, hold its credits in reserve. Such a request is sent again after a wait that doubles from one second up to a minute, up to 12 times in a row (about seven minutes).

## Contributing

Contributions in the form of issues are welcome, and KISS Sorcar can help implement and review them.

## License

Apache-2.0. See [LICENSE](LICENSE).

## Citation

If you use KISS Sorcar in your research, please cite:

```bibtex
@misc{sen2026kisssorcar,
  title         = {KISS Sorcar: A Stupidly-Simple General-Purpose and Software Engineering AI Assistant},
  author        = {Sen, Koushik},
  year          = {2026},
  eprint        = {2604.23822},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  url           = {https://arxiv.org/abs/2604.23822}
}
```

