<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ksenxx/kiss_ai/main/assets/KISS-Sorcar-Logo-Dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ksenxx/kiss_ai/main/assets/KISS-Sorcar-Logo.png">
  <img alt="KISS Sorcar" src="https://raw.githubusercontent.com/ksenxx/kiss_ai/main/assets/KISS-Sorcar-Logo.png">
</picture>

<div align="center">
  <img src="assets/KISS-Sorcar-tour.gif" alt="Animated tour of KISS Sorcar: asking a task, three sub-agents working in parallel, a progress report and a budget raised mid-run, the built-in browser full window, fixing a bug and opening a pull request, the editor and terminal, scheduled jobs, a Slack channel that takes tasks, one prompt sent to a cloud machine that builds a back-office app over nearly five days with 69 sub-agents, light and dark themes" width="100%">
</div>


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

[![Version](https://img.shields.io/badge/version-2026.12.14-blue?style=flat-square)](https://pypi.org/project/kiss-agent-framework/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.15-blue?style=flat-square)](https://www.python.org/)
[![Website](https://img.shields.io/badge/website-kisssorcar.github.io-1976d2?style=flat-square)](https://kisssorcar.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2604.23822-b31b1b?style=flat-square)](https://arxiv.org/abs/2604.23822)

*"Everything should be made as simple as possible, but not simpler." — Albert Einstein*

</div>

# KISS Sorcar

### Open-source general-purpose AI agent for long-horizon tasks

**KISS Sorcar is a free, simple, local-first, bring-your-own-key AI agent framework.** It runs as a browser/mobile web app served by a local daemon, and offers a Python client API for scripting tasks. Your prompts and code go directly to the model provider or local endpoint you configure, never through our servers. Multi-model workflows take a paragraph of prompt, not a pipeline: complex AI systems and techniques can be replaced with a paragraph of prompt in KISS Sorcar.

```bash
curl -fsSL https://raw.githubusercontent.com/ksenxx/kiss_ai/main/scripts/install.sh | bash
```

This README is the quick start. The detailed references are:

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

From a local checkout, run:

```bash
git clone https://github.com/ksenxx/kiss_ai.git && cd kiss_ai && ./install.sh
```

Running `./install.sh` without flags (as well as the one-line installer and the Mac, Windows, and Linux installers below) performs a **customer install**: every Python module of the app is byte-compiled (the public installer leaves only `src/kiss/core/_version.py` as Python source) and the source code is deleted once installation finishes, or deferred via a `.remove-after-restart` marker until the daemon restarts if the restart cannot happen yet (keeping any untracked files of your own, and leaving a checkout intact with a warning if it holds uncommitted, stashed, or unpushed work, or if the tree contains a directory the install needs). To install in **developer mode** and keep all source code on the machine, pass `--dev`:

```bash
./install.sh --dev
# or through the one-line installer:
curl -fsSL https://raw.githubusercontent.com/ksenxx/kiss_ai/main/scripts/install.sh | bash -s -- --dev
```

A machine that already has a developer install is not turned into a customer install by accident: `./install.sh` without flags stops there before it installs or deletes anything and asks you to pass either `--dev` or `--customer`. Updating from the web app's **Update** notice keeps the machine's existing mode (developer or customer).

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


### Linux installer

[Download KISS-Sorcar-Linux.run](https://github.com/ksenxx/kiss_ai/raw/main/installers/KISS-Sorcar-Linux.run), open a terminal and run it:

```bash
bash ~/Downloads/KISS-Sorcar-Linux.run
```

It runs the same `install.sh` for the user who runs it on 64-bit Linux (x86-64 and ARM64) and needs no root, no git, no Python and no curl: `wget` is enough, which is what an Ubuntu desktop ships. The machine must be online: the installer downloads Python, the libraries and Chromium, about 1 GB.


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

1. **Anthropic**: `claude-opus-5-6-high` (default) and `claude-haiku-5-5` (fast).
2. **OpenAI**: `gpt-6.3-astra-medium` (default) and `gpt-6-luna-medium` (fast).
3. **Gemini**: `gemini-4-neon-high` (default) and `gemini-4-hydrogen-medium` (fast).
4. **OpenRouter**: `openrouter/anthropic/claude-opus-5.6-high` (default) and `openrouter/anthropic/claude-haiku-5.5-medium` (fast).
5. **Bedrock**: The cheapest registered `bedrock/` ID of that Anthropic model, or else the dearest (default) or cheapest (fast) registered `bedrock/` model by output price (see Amazon Bedrock below).
6. **Claude Code CLI**: `cc/opus` (default) and `cc/haiku` (fast).
7. **Codex CLI**: `codex/default` (default) and `codex/gpt-6-luna` (fast).

#### Amazon Bedrock

Claude and OpenAI GPT models can also run through Amazon Bedrock:

- **Model IDs**:
  - The catalog lists Bedrock-served Claude and OpenAI GPT IDs as `bedrock/<Bedrock model or inference-profile id>` (for example, `bedrock/global.anthropic.claude-opus-5-6`, `bedrock/us.anthropic.claude-opus-4-6-v1`, or `bedrock/us.openai.gpt-6-astra`), including the effort suffixes of the model behind the ID (`-low` through `-max` for Claude, `-low` through `-xhigh` for GPT).
  - A GPT ID is an inference profile (`us.openai.*` or `global.openai.*`) and runs over the OpenAI Responses API that Bedrock serves, with the same AWS credentials and region as a Claude ID.
  - Any other ID served by the configured region runs directly by name from the terminal (`sorcar -m bedrock/<id>`), or when a running agent switches to it with its `set_model` tool.
  - A task started through the daemon (the web app or the Python client API) admits models the daemon lists, unlisted Claude 5+ (including Bedrock) or `codex/` effort aliases whose stripped base is listed and for which usable pricing can be resolved, and models given an explicit endpoint when usable pricing can be resolved. Add any base ID missing from the catalog under Settings -> Custom Models first (name only, no endpoint); the daemon lists it, and the model picker shows it, from the next daemon start. An unlisted effort alias of a registered Bedrock profile with no `MY_MODELS.json` entry of its own inherits that profile's prices and context length (when the profile uses a custom endpoint, only suffixes routed to that endpoint use its entry); a listed alias retains its catalog data, and an explicit priced alias entry in `MY_MODELS.json` takes precedence. For an effort alias not listed in the catalog, an unpriced `MY_MODELS.json` entry that names both an `endpoint` and `alias_of` takes the prices and context length of that target's priced `MY_MODELS.json` entry on the same endpoint (without its `thinking` level or `openrouter_fallback`); any other unpriced `MY_MODELS.json` alias entry does not inherit the profile's prices and instead falls back to any matching catalog rate (with Bedrock's regional multiplier), and any unlisted alias for which no usable pricing can be resolved is refused before any call is sent.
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
  - Starts every task on `gpt-6.3-astra-medium`, which answers simple questions and queries directly.
  - Switches to `gemini-4-neon-high` to write human-facing documents, papers, reports, and results (including the final summary).
  - Switches to `gpt-6.3-astra-high` for art: drawings, illustrations, diagrams, figures, and images.
  - Switches to `claude-fable-5-2-xhigh` for all other work, including software development and analysis; a task that mainly dispatches sub-agents may dispatch, wait, and log on `gpt-6.3-astra-medium`, while judgment steps (such as triaging a failed test run or acting on a sub-agent's failure) run on `claude-fable-5-2-xhigh`.
  - Runs `gpt-6.3-astra-xhigh` to review the work of both models read-only through a non-blocking `run_agent` call on at most 75% of the budget.
  - Uses `openrouter/moonshotai/kimi-k3.2-flash-max` when any model refuses to answer: the agent switches to it when its own model refuses, and dispatches a sub-agent's refused task again on it. This model runs through OpenRouter only, so it needs `OPENROUTER_API_KEY`.
  - The three routers derived from it below follow the same art and refusal rules, each with models of its own.
- **`orbestrouter`**:
  - Restricts `bestrouter` to the OpenRouter vendor so a single OpenRouter key runs it.
  - Starts on `openrouter/anthropic/claude-opus-5.6-high`, works on `openrouter/anthropic/claude-fable-5.2-max`, writes on `openrouter/google/gemini-4-neon-xhigh`, and reviews with `openrouter/openai/gpt-6.3-astra-max`.
  - Makes art on `openrouter/openai/gpt-6.3-astra-max` and uses `openrouter/moonshotai/kimi-k3.2-flash-max` when any model refuses to answer.
- **`ccxbestrouter`**:
  - Runs `bestrouter` on the Claude Code and Codex CLIs so a Claude subscription and a ChatGPT subscription run it without API tokens, except for the refusal rule below.
  - Starts on `cc/claude-opus-5-5-medium`, works on `cc/claude-fable-5-2-max`, writes on `cc/claude-opus-5-5-max`, and reviews with `codex/gpt-6-astra-xhigh` (`codex/gpt-6-astra` at `xhigh` reasoning effort).
  - Makes art on `codex/gpt-6.3-astra-xhigh` (`codex/gpt-6.3-astra` at `xhigh` reasoning effort, the highest Codex takes).
  - Uses `openrouter/minimax/minimax-m4` when any model refuses to answer. Neither CLI serves that model, so this one rule needs `OPENROUTER_API_KEY`.
- **`brbestrouter`**:
  - Runs `bestrouter` on Amazon Bedrock's global cross-region inference profiles so one set of AWS credentials runs it, except for the refusal rule below.
  - Starts on `bedrock/global.anthropic.claude-opus-5-5-medium`, works on `bedrock/global.anthropic.claude-fable-5-2`, writes on `bedrock/global.anthropic.claude-opus-5-5`, and reviews with `bedrock/global.openai.gpt-6.2-astra`.
  - Makes art on `bedrock/global.openai.gpt-6.3-astra-xhigh` (`xhigh` is the highest effort the catalog lists for it on Bedrock).
  - Uses `openrouter/minimax/minimax-m4` when any model refuses to answer. Bedrock does not list that model, so this one rule needs `OPENROUTER_API_KEY`.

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

- **Welcome starter cards**: An empty chat's welcome page asks "What would you like to accomplish?" and offers six example tasks to delegate (**Build a product**, **Automate a workflow**, **Research and solve a complex problem**, **Deliver a project**, **Optimize a software**, **Train an AI model**); clicking one puts an editable example task into the prompt box without sending.
- **`@` file and folder mentions**: Provides ranked completion from a persistent index of your working directory and home directory.
- **Prompt autocomplete**: While typing, suggests completions from prompt history, promptlets, the active editor, and words and symbols used across your past tasks (**From your tasks**). The **Turn off autocomplete** button in the prompt box, left of Save, switches the suggestions off and on again for this browser; the `@` file list and the `/` command list stay available either way.
- **Autocomplete in other text boxes**: Every other box that takes free text (a search, a name, a description) continues what you type with a grey suggestion drawn from the same tasks, promptlets, and words, once the text has two characters other than white space and the caret is at its end. Tab, or a swipe to the right on a touch screen, takes the suggestion; Escape or any other key drops it. While such a box has the keyboard, a **Turn off autocomplete** button over its right end (Ctrl+Space in the box does the same) switches its suggestions off and on again; the choice is kept in the browser for each kind of box, so a search can stay quiet while names are still completed. A box that takes a password, token, key, URL, address, login, path, number, or model name is offered nothing, nor is a box inside a pop-up or dialog.
- **Save a prompt to a file**: The Save button in the prompt box opens a **Save Prompt** panel right above the prompt box, on the machine and folder the Explorer shows; pick a folder and a file name (`prompt.md` at first) and the prompt is written there. A name that is already taken is refused until you confirm **Replace**.
- **Images and PDFs**: Attach images and PDF files to a task, or to a message for the running agent, with **Attach files** in the "…" menu, by pasting them into the prompt box, or by dropping them on it. Text copied from a word processor or spreadsheet that puts a rendered image on the clipboard alongside the text pastes as plain text rather than attaching the image; screenshots, copied images, and PDFs or image files copied in a file manager still attach as files. The panel of the sent task or message shows them under its text, images as thumbnails and other files as name chips (an image of more than 2 MB, or one past what a message or a task keeps as previews, is a name chip too; the transcript entry that records them holds about four million characters, a message's text included, and a file whose name no longer fits in it is left out), and shows the same after a reload.
- **Drag and drop**: The chat takes what a mouse drags onto it, on the prompt box or anywhere on the transcript: files of your computer, a file of the **Explorer** or of **Source Control**, a file link of a transcript, the tab of an open file, a picture of a transcript, of the **Artifacts** line, of the picture viewer or of the preview of an `.html` or `.md` file, and a picture or a link dragged from another web page. Each file becomes an attachment (a file of the machine is sent with its path, and the agent is told that a request about it is about the original); a folder of the Explorer puts its absolute path into the prompt box at the cursor, quoted when it holds a space, and so does a file of the machine that is too large to attach or is empty (an empty file of your computer is refused: it has nothing to send); a link goes in as its address. While something is dragged, the prompt box says what a drop does ("Drop to attach", "Drop to insert the folder path"). A browser tells a page nothing of where a folder of your own computer is, so such a folder is dragged from the Explorer instead. A folder of the Explorer takes drops too: Explorer entries move into it, or are copied while Ctrl or Alt is held, and files and folders of your computer and pictures of a transcript or of the **Artifacts** line are uploaded into it (at most 200 files a drop, 32 MiB each; a file of the same name is replaced only after you confirm; an empty folder is not created). A picture shown in the picture viewer is a file of the machine already: it attaches to the chat with its path and is not uploaded. A terminal types the paths of the files and folders dropped on it into its shell, and a folded Explorer folder or a tab that is not on show opens under a drag that rests on it for 0.7 seconds, so the drop reaches what is behind it. A playing video or sound is dragged by its tab or its Explorer row; one inside a preview cannot be dragged. On a touch screen, where a finger scrolls instead of dragging, **Add to Chat** in the Explorer's menu does what the drop does. A file let go where nothing takes it does nothing, so it never replaces the app in the window.
- **Links and suggested next steps**: The page makes the web addresses it recognises in the text of a task's result or of an `/ask` answer into links you can click (the URL of a pull request, for one): an address must be written out with `http://` or `https://`, and is read within one run of plain text up to the next white space or the next of the characters `"` `'` `“` `”` `‘` `’` `«` `»` `<` `>` and the backtick, less the sentence punctuation at its end (`.`, `,`, `;`, `:`, `!`, `?`, `…`, and a `)`, `]`, or `}` while what is left of the address holds more of that closing bracket than of its opening one), so an address that holds `'`, say, or that formatting breaks up (a part of it in bold), is linked up to there at most; inside a `<pre>` block (a code block, say), a `<textarea>`, a `<button>`, or a `<select>` the page looks for none. A click on a **Suggested next** bar puts the suggested prompt into the prompt box at the cursor and leaves what you have typed in place.
- **Files in tabs**: A file link in a transcript and a file picked in the Explorer open in a tab of their own. A text file of up to 2,000,000 bytes opens in an editor, and a Markdown, HTML, or SVG file among them as its preview, with **Edit source** to get to its text (a longer HTML page is previewed without it, and text that is not valid UTF-8 is shown read-only). A PDF or a PNG, JPEG, GIF, WebP, BMP, ICO, or AVIF image of up to 24 MiB opens in a viewer, and a video or a sound file plays in a player that fetches it from the daemon part by part. A file no tab can show (binary content of any other kind, a file past those limits, a video the browser cannot play) opens as a card with its name, size, and type and a **Download** link (a file over 64 MiB has none). For a file of the daemon's own machine, a page that runs on that machine also puts **Open with Default App** on the card unless the machine is headless; it hands the file to the application the machine opens its type with, and starts no program. The files of a registered machine are not streamed: a video or a sound file there opens as the card, and the card of such a machine's file has no **Open with Default App** and a **Download** that fetches a file of up to 24 MiB through the daemon.
- **Reading a long chat**: While you read a task's transcript below the task's own panel, the task's text stays at the top of the chat, cut to three lines (one in a short chat, and none when even one line would take more than a third of the chat's height), and gives way to the next task's text as that task scrolls in; a click on it scrolls back to the task's own panel. On a phone or tablet it is cut to two lines that start with **Task:**, and a button beside a text that is cut shows the whole text, which scrolls there past half of the chat's height, until the button is pressed again or another task's text takes its place. When something arrives below while the chat is held where you are reading, a **New output ↓** button appears (it reads **New input ↓** when the newest arrival is what a user entered: a task, a message to the running task, or an answer to the agent's question); a click on it jumps to the end of the chat.
- **Git worktree isolation**: Managed automatically by the agent inside a git checkout, with no setting to toggle.
- **Checkpoints and rollbacks**: Top-level tasks in a git checkout provide **`checkpoint(name)`** and **`rollback(name)`**.
- **Model picker**: Lists the available models for the machine shown in the machine drop-down of the strip at the top of the window, headed by up to three **Recently Used** models and then **Frequently Used** models before the vendor groups. For `cc/*` and `codex/*` models, the row shows `$0.00 / $0.00` when the subscription pays (switch on, or switch off with no API key the launch would use); with the subscription switch off and an API key that the launch uses (one in the environment or, for `codex/*`, a login saved by `codex login --with-api-key` when no `CODEX_ACCESS_TOKEN` overrides it), it shows the per-1M prices of the API model the turn is billed under (for example `cc/claude-opus-5-5` $4.00 / $20.00, `codex/gpt-6-astra` $10.00 / $50.00), or `API price` when the API model is not known before the CLI runs (`cc/opus`, `cc/sonnet`, `cc/haiku`, `codex/default`, `codex/codex-auto-review`). The list is recomputed on every request for it and after a Settings save. Picking a model in a chat overrides the project and global defaults for that chat's tasks. When a `cc/` model is selected, hovering over or focusing the model pill shows the Claude plan's session, weekly, per-model, and usage-credit limits along with how long until each window resets.
- **Working directory and model defaults**: Global **Default working directory** and **Default model** pickers live in **Settings** (a first install sets the default working directory to your home directory and shows it selected in the strip at the top of the window). Both are buttons that open the same searchable list; the folder list holds the folders selected so far on the selected machine, then **Choose ...** and **New folder ...**, which open the folder picker (the latter with its New Folder row open). Under them, **Fallback model on a content-policy refusal** is the same button with the model list (routers left out): the model a task continues on when its own model refuses a request (see [Provider errors and fallback](#provider-errors-and-fallback)). **Projects** live on one machine (this machine or a registered one) and can set their own overrides over that machine's global settings in the same way; a project's panel lists its machine's models and folders and writes out the model, fallback model and folder in force, its own or that machine's global ones. In a chat outside a project, the working directory picked in the top strip (each of the strip's drop-downs opens a list with a search box) and the model picked in the composer override the global defaults for tasks run in that chat, and a task for a registered machine runs in the folder the strip shows for that machine. A task in a project runs in the project's default working directory (its own, else its machine's global one), whatever folder was picked in the strip, while the model picked in the chat still overrides the project's. For a project's chat on this machine, the strip's folder drop-down is locked on that folder, which is changed in the project's settings. For a project's chat on a registered machine that sets a default working directory, the strip shows that folder and is locked on it (its tooltip names the folder and the machine), and the chat's tasks, Explorer, Source Control, Task Info, terminals opened from the chat, and transcript file links use that folder; when a registered machine's project sets no folder of its own, the strip shows that machine's own folder, unlocked (a pick changes that machine's folder), and the task runs there.
- **Per-task budget caps**: Sets maximum spend limits for individual tasks. The **Max budget** value in the chat's **Task Info** line (including on an empty chat's welcome page) is a control as well: click it, type an amount of dollars above zero, and press Enter (Escape leaves the budget as it was). From then on every task that chat tab starts runs under that amount, whatever the Settings sheet, the project, the machine, or a SEA says about the budget, and the page remembers it across reloads; an emptied box takes the tab back to those defaults. While the tab's task is running, the amount also becomes the running task's budget, the task of a sub-agent in its own tab included; a task that is just starting gets it once the daemon has it under way. Earlier or later tasks loaded into the thread by scrolling carry their own **Task Info** lines, where the budget is plain text.
- **Chat history**: Organizes chats and tasks with tags, editable summaries, sorting, filtering, and live metrics.
  - Over the search box of the Chats panel stand three rows: **+ New** shows a new chat (one that is already open and has had no task yet, when there is one), **Projects** opens the Projects page as a tab (a **New project** button that creates a project on the machine selected in the top strip, pre-filled with that machine's global settings, and, under it, a settings panel for each project, naming its machine over its title once a machine is registered), and **Settings** opens Settings or, when it is open, closes it.
  - The Chats panel lists the chats of each project under the project's panel (**Group by** in its **Filter and group** menu: **Project**, the default, **Chat**, or **None**). A project of a registered machine shows that machine's name on a second line under its own name, as a task row or chat header that ran on a registered machine does; a project of this machine shows no second line (just as this machine's tasks and chats omit the machine name on theirs), and every project's **…** menu ends with its machine's name. Filtering by **Machine** narrows the projects shown to that machine, and clicking a project's header starts a new chat in that project on that machine. While the list groups by project, dragging a chat by its header onto a project's panel on the same machine moves the chat into that project (a project on another machine does not take the drop), and dropping a chat that is in a project onto the rest of the list, or onto the **Remove from project** bar that shows under the list during the drag, takes it out of its project. On a touch screen a half-second press on the header lifts the chat, and the **Move to project** line of the chat's menu lists that machine's projects (and **Remove from project**) to move it without a drag. A chat held by two machines (for example when a `history.db` was copied from one to the other) appears as one panel: it stands for this machine's copy when the list holds a task of it that ran here or a listed project of this machine has the chat, and otherwise for the copy on the machine where its newest task ran; the panel sits under the project that copy's machine has the chat in, with the other copy's tasks, its header opens that copy, and moving it (by drag or **Move to project**) acts on that copy.
  - Top-level tasks started by the scheduler, an agent (`run_agent`), or another program (such as `kiss.server.sorcar.run()` without `user_initiated=True`, or a channel gateway poll) are marked as automatic (`is_cron`) and hidden in the Chats panel by default; tasks started directly by a user stay visible. Switch **Cron tasks** from **Hidden** to **Shown** in **Filter and group** to include automatic tasks.
  - The task on screen is highlighted in the list, with its chat and its project (selecting a sub-agent tab keeps its main task highlighted, clicking a task in the list keeps that task highlighted until you scroll away even when a running task jumps to the bottom of the transcript, and scrolling a chat to the end highlights its last task even if it is too short to fill the viewport); while it runs, the panels of that chat and project are unfolded so that its row is in sight, until you fold them. The list keeps its place when its rows are refreshed, and starts at its top for a new search, a **Tag**, **Machine**, or **Work dir** filter, or another **Group by**. After that, and when the task on screen changes or starts to run, it scrolls to that row, or to the header of its chat or project while that panel is folded (a row that a filter hides is scrolled to when it shows again), but not while you are at the list (your last key, press, wheel turn, or touch was in it).
  - Under the text of each task's row and of each chat's header stands a second, smaller line with a time and the machine the task ran on, as in `2h 5m left · ksen-vm-80`. For a running task the time is what the task has left by the estimate of its progress report (see **Task Info** below), aged the same way between reports and shown in days, hours, and minutes (`past estimate` only for an estimate from an older daemon that cannot be aged, from its most likely finish on, and `time left unknown` when the last report gave no estimate). The daemon sends the estimate with the row once a report of the task has ended; a row that came without one uses the estimate the page last got for that task, and reads `running` while the page has none. For a finished task the line reads `done` or `failed` and, where the task's end time is known, how long ago it ended (`done 3 hours ago`). A chat's header carries the line of the chat's newest task.
  - The menu of a task's row and of a chat's header ends with a delete entry, which asks **Delete** or **Cancel** in place. A running task has none, and a chat one of whose tasks is running is not deleted (`Cannot delete the chat: its task is still running. Stop it first.`). Deleting the last task of a chat deletes the chat with it, and the Chats panel of every open page drops what was deleted.
  - The task database in `~/.kiss` uses two active SQLite files (`history.db` for tasks, chats, projects, and the other small tables, and `events.db` for the `events` table — the step-by-step transcript of every task — and two small helper tables, `replayed_journals` and `stub_transcripts`) plus two archive files (`history.old.db` and `events.old.db`, created with the same tables on the first archive pass that finds a chat to move). Normal reads and writes use `history.db` and `events.db` only, keeping chats where a task started or finished in the last 30 days (viewing a live chat does not restart its 30 days), pinned or favorite chats and tasks, chats restored from the archive within the last 30 days, and chats with a running task; older chats (along with their sub-agent tasks) move to the archive files automatically in the background, starting a new pass only 24 hours after the last completed pass began (the daemon checks shortly after startup and hourly after that, stops moving chats whenever free disk space is below 2 GiB, and retries on later hourly checks if a pass stopped early). A single-file `history.db` from an earlier release converts automatically when opened if possible; if another process prevents exclusive access to a large database or its folder does not support hard links (or conversion fails), it stays a single file for that run and retries on a later start.
  - Search in the Chats panel (matching task prompt text or chat name, the name shown in a chat's header, for chats the viewer can see) continues into the archive when matches in the active files do not fill the page (appending archived matches after all live ones, and extending the automatic date filter across the archive while searching; a date range you choose yourself stays in place and hides matches outside it). Opening, continuing, pinning, or favoriting an archived chat or one of its tasks, moving an archived chat to a project, or tagging one of its tasks brings the whole chat (and its sub-agent tasks) back to the active files for another 30 days; deleting an archived chat or one of its tasks brings it back first so the deletion removes it cleanly (leaving any remaining tasks of that chat active for 30 days). The **Spend** app includes archived tasks in its all-time totals, daily cost heatmap, and per-model breakdown without unarchiving them. Tools opening a split database directly should query `~/.kiss/events.db` for `events` (and `history.old.db` / `events.old.db` for archived chats), while an unsplit single-file `history.db` still holds `events` itself; in Python, `kiss.agents.sorcar.db_files.connect(path)` attaches the matching events file (`events.db` or `events.old.db`) as `evdb` only when the history file does not hold `events` itself, so unqualified `events` queries work on both layouts.
- **Wake-word voice chat**
  - Speak "Hey Sorcar, …" via **Voice trigger** in the "…" menu to talk to Sorcar.
  - When `voice_languages` is empty (the default), a wake-word utterance whose first transcript confirms the wake phrase with words after it is checked against a concurrent second transcript requested without telling the model to expect a wake word (waiting up to 3 seconds once the first arrives, with at most 4 in flight): if that second transcript returns English words that do not start with the wake phrase, the utterance is dropped as a false wake (when the second transcript fails, times out, or returns another language or no words, the first transcript stands).
  - Every task spoken after the wake word runs in one dedicated voice chat, whichever chat is on screen. Words spoken while that chat's task is still running reach it as a message, and words spoken while the chat on screen waits for an answer are that answer.
- **Voice dictation**: Click the mic button below the composer (where **Inject promptlet** used to be) to have what you say typed at the cursor without a wake word, in the language and the script you say it in (Hindi stays Hindi, Bengali stays Bengali; nothing is translated). Dictation also tries `gpt-transcribe`, whatever languages you list below, to screen out noise: when it reports no words in time, nothing is typed. The words made out so far appear dimmed while you speak (unless text follows the cursor), and nothing is submitted for you. Dictation and the voice trigger never listen at the same time.
- **Languages you speak**: Set `voice_languages` in `config.json` (or `KISS_VOICE_LANGUAGES`) to the languages you speak, as comma-separated tags such as `en,hi,bn`. Reported languages are then limited to your list (an utterance can remain unidentified): when more than one language is listed, `gemini-3.8-flash-low` picks which (a single tag is used directly without a model call), and `gemini-4-hydrogen-low` (with `gpt-audio` as its fallback) writes the words down as they were said. With `en` itself on the list (`en-US` does not count), `gpt-transcribe` listens to wake-word speech too: a command written in Latin letters, or in four or more Latin words that are most of it, is labelled English (its words stay as written) when `gpt-transcribe` heard English alone and wrote it likewise, in four or more words after the wake phrase or in the very words of the transcript ignoring case and punctuation (only if it has answered by the time the main transcription returns). Empty, the default, means any language. On 490 fresh clips of English, Hindi and Bengali (2026-12-18), wrong language labels after the wake word dropped from 86 to 16.
- **Voice and Speech settings**: The **Voice and Speech** section of Settings holds **Auto submit spoken task**, the wake phrase's sensitivity, the **Microphone** that the voice trigger and dictation listen on, the **Speaker** that sounds and spoken replies play on, and a **Mute sounds and speech** button. All of them are kept per browser. A browser names its devices only once the page may use the microphone; **List devices** asks for it.
- **Progress summaries**: Every agent sums up its work in the chat after every 10 steps. Untick **Show/hide summaries** in Settings (on by default; a project can set its own) to turn them off: tasks started from then on are offered no `summary` tool and spend no token on a summary.
- **Task Info**: Each task carries a folded **Task Info** line inside the chat itself (after its Trajectory panel, or after the task's text when there is no Trajectory, and at the top of an empty chat's welcome page for what the next task would run under), and it stays in the chat after the task ends. Opened, it lists the task's properties (tokens, cost, steps, time, machine, work directory, budget, model, ids, and tags; clicking an id inserts the full id into the prompt box; run times in the **Time** row and status label show seconds under a minute, minutes and seconds under an hour, hours, minutes, and seconds from an hour on, and days, hours, and minutes from a day on) and, while a task runs outside compact mode, its progress above them: a report of what the task has done so far and a time-left line such as `About 12 min left (8 to 20 min), done around 09:14` (shown in minutes under an hour, hours and minutes under a day, and days and hours from a day on, omitting the bracketed range whenever its ends read alike or match the likely span), which ages between reports by ruling out finishes already passed (so the time left falls at first, then levels off, and eventually grows while the task keeps running; it begins with `Less than a minute left` while under a minute is most likely, and reads `Taking longer than estimated` only for an estimate from an older daemon that cannot be aged, once the latest finish of its range has passed), with a refresh button at the top right of the progress block. The report is the answer of the `/eta` agent (see [Bundled commands](#bundled-commands)), run on the task's model with a $1 budget per run, charged to the task. The daemon runs the agent whether or not a page shows the task, for every running task that is not a sub-agent's, so that the Chats panel shows the same estimate: it looks at its running tasks every 30 seconds, and once a task has its entry in the history, its first run starts at the next look, or at a page's request when that comes first. The next run is due once the last answer is no longer fresh: as long after the last run ended as the task had run when it was asked for (at least 2 minutes), and no longer than 5 minutes while a page has the task's chat on its screen (the page says so once a minute, also with the **Task Info** line folded; a page in a background browser tab or app does not count, and leaves the screen when switched away or after a 150-second lease expires) or 30 minutes otherwise (a failed run waits that longest time). Such a scheduled follow-up run is served at standard speed instead of the provider's faster tier, while the refresh button starts one at once unless one is running, as does switching from another chat to the chat of a running task. A page polls the daemon for the report every 5 seconds only while it has the report on screen, or while a complex task waits for the first report that switches it into compact mode: outside compact mode the report is on screen in the open **Task Info** line, so a line opened late shows the latest report at once, and in compact mode the progress and its refresh button sit in the transcript's **Live** card instead. The page's once-a-minute message that the chat is on its screen is answered with the report as well, so a page with the line folded still gets the latest report once a minute and keeps it. The page keeps the last report or estimate it got of up to 50 tasks, so a running task you switch back to shows its last report at once, before the daemon has answered (an estimate kept with neither a report nor an error shows nothing here; it is what the task's row in the Chats panel counts down to when the row came without one). Earlier or later tasks loaded into the thread by scrolling carry their own folded **Task Info** lines.
- **Compact mode**: Tick **Compact mode**, the last line of the "…" menu under the chat box, to toggle a short view of a running task (tasks start in compact mode by default, and always on mobile layouts; on desktop, a complex task that starts with the mode turned off still switches into it automatically when its first progress report arrives, unless you toggled the mode for that task, and manual choices are kept in the browser and followed by its other windows).
  - Under the task's text, the transcript reads, top to bottom, as a folded **Task Info** line, a folded **Timeline** line that a click opens to a chart of the task's sub-agents like the one `/timeline` draws (one bar each over time; drawn without a model call, with the sub-agents whose task texts open alike in one colour, and redrawn every 30 seconds while the line is open; before the task has started a sub-agent the open line says so instead), a folded **Artifacts** line (it appears once a tool call of the running task has produced a picture such as a screenshot, and opens to all the pictures the task's tool calls have produced, oldest first, each over a line with its description or the tool's name, its file name and the time of the call, also on a page that opened the task while it was running, such as after a reload or on another device; a click on a picture toggles its full size), the full answer to the latest `/ask` question (which folds under `Trajectory N events` when the next answer arrives), a **Live** card with a Refresh button at its top, elapsed time, remaining-time estimate and progress bar, model, steps, cost against budget, and latest progress report, then one **Trajectory** line holding the folded events (`Trajectory N events`; earlier events fold into it as newer ones arrive, and a click opens them: the page drops the folded events of a running task as it goes, so a line opened over dropped events reads `Loading…` until the daemon has sent them again), and a one-line row for the current event (keeping any image it shows visible until the next event arrives) plus one for a Thinking panel the model is still writing into.
  - A question waiting for your answer, a message waiting for the agent, and any panel you manually opened stay expanded.
  - While compact mode is on, the **Task Info** line hides its progress report and refresh button; the **Live** card shows the report instead, refreshes it on schedule while visible, and provides its own top refresh button.
  - The mode changes the view only: while a task is still running with compact mode turned off, the **Timeline** line, **Artifacts** line, and **Live** card go away and only **Task Info** stays. Once a task ends, the **Live** card goes away while **Task Info**, **Timeline**, and (when the task produced at least one picture) **Artifacts** stay under its Trajectory panel whether compact mode is on or off, including after a page reload or when the chat is opened from history (lines you had open stay open when the task ends; a freshly loaded transcript starts with them folded, earlier or later tasks loaded into the thread by scrolling keep only their own **Task Info** line, and **Save chat** leaves out the lines). On a finished task, **Timeline** fetches its chart when opened and stops polling once drawn (retrying every 30 seconds only if drawing failed; folding and reopening asks again), and **Artifacts** after a reload loads the folded Trajectory's events when first opened to show its pictures while leaving the Trajectory panel folded.
- **Live steering**
  - Inject a message into your running agent or switch its model mid-run.
  - Until the agent has read an injected message, its panel offers **Edit**, which turns the message's text into an editor in place (**Save** or Enter stores the new text, Shift+Enter breaks the line, **Cancel** or Escape before saving leaves the message as it was; an empty text is refused, and so is an edit of a message the agent has read meanwhile), **Force**, which interrupts the tool call or model call in progress so the agent reads the message in its next step, and **Delete**, which takes the message out of the queue.
  - Wrap the message in `<task>…</task>` to queue it as the next task instead (after a click on an earlier task in the Chats panel, it continues that task).
  - A queued `<task>/command …</task>` runs as that slash command, through its SEA, in a run of its own once the current run has finished.
- **Agent questions**
  - When an agent asks a question, the connected surfaces bring its tab forward and turn the composer into the answer box. The question stands in a **Question** panel of the transcript; one that a tool other than `ask_user_question` asks gets such a panel too, for as long as it is open.
- **Chat sounds**
  - A soft tone plays when you send a message, and a soft chime when a task finishes or the agent asks a question (sub-agents and scheduled runs finish silently). When the browser blocks sound on a page you have not clicked or typed in yet, the finish or question chime waits for your next click or key press there, while a blocked send tone is dropped.
  - Each has its own row in the **Sounds** subpanel of Settings, on by default and kept per browser: untick **Message sent** to mute the first, **Chat finished** to mute the second (the question's chime too). A row also lists the sounds to choose from (five for each of the two), with a button that plays the one listed. The subpanel's **Volume** slider sets how loud KISS Sorcar's own sounds are and nothing else (not speech or a file that is played), **Output device** is the **Speaker** of **Voice and Speech**, where speech plays too, and **Test** plays the **Chat finished** sound at that volume on that device. A project's panel has a **Sounds** group of its own, with a volume and, for each of the two sounds, a box, the sound to play and a button that plays it: what you change there and save holds for that project's chats instead of the browser's choice. A setting saved equal to this browser's own is not kept (each browser's choice holds for it again). A browser in which the former single sound checkbox was unticked keeps both sounds off until you change them, and a project's former single override counts for both sounds (saving the project replaces it with the two settings, each kept only where it differs from this browser's).
  - **Mute sounds and speech** (Settings, **Voice and Speech**) silences them together with the spoken replies, whatever the checkboxes or a project say.
- **Chat notifications**
  - A chat that finishes or fails while you look at another one says so for a few seconds in a corner of the window, with a **Show chat** button (a sub-agent or a scheduled run does not, and neither does a task whose own tab is not open in the page). A chat that asks a question comes to the front by itself.
  - The **Notifications** subpanel of Settings has a box for each, on by default and kept per browser (**Notify when a chat finishes**, and **Notify when a chat asks a question**, which decides only the question's desktop notification: the chat comes to the front either way), and **Also notify on the desktop**, off by default: with it ticked, and once the browser lets the site notify you, both are also shown as a notification of your system while the window is hidden or another one has the focus, unless you are at another KISS Sorcar page that the same browser has open at the same address. When several such pages are open, one of them shows it; a page at the local address and one at the tunnel URL do not know of each other.
  - A project's panel has the same three boxes in its **Notifications** group: what you change there and save holds for that project's chats, kept like its sounds only where it differs from this browser's.
- **Browser tab**
  - Streams a real browser running alongside the daemon to the owner's connected surfaces, selecting the browser executable in fallback order: `KISS_BROWSER` when set, the machine's default browser when it is Chromium-based, the first installed Chromium-family browser, then Playwright's bundled Chromium.
  - Streams a tab the agent drives in your own Chrome (`attach_to_chrome`, `use_my_chrome`) as a Browser tab too. The tab stays yours: it is shown as it is, only what a viewer does in the Browser tab reaches it, and closing the Browser tab leaves the Chrome tab open. If the Chrome extension reports `target_closed` (which can also mean a restricted page Chrome will not let an extension debug), the Browser tab stays open and retries after two seconds while someone is watching; when Chrome refuses, its message appears under the address bar (preceded by a plain-language note when another extension's frame, such as a password manager's pop-up, blocks capture and explaining that the picture resumes on its own once that frame is gone) and the retries go on. A Chrome tab that is confirmed gone, or a session that ends for another reason, closes the mirror.
  - **Drive my Chrome** in Settings (on by default) runs the bridge that `use_my_chrome` connects through from daemon start; cleared, an agent's first use of your Chrome starts it. Set it up once: in Chrome on the computer that runs KISS Sorcar, open `chrome://extensions`, turn on Developer mode and leave it on, click "Load unpacked", and select `~/kiss_chrome_extension`; Chrome then lists the extension as "KISS Sorcar Bridge".
- **Right sidebar**
  - Named **Side panel** in the page, holds two sections with no header strips: **Apps** (always open, with no fold button, taking three quarters of the available body space by default after its search row, the separator, and the footer strip) and, below it, **Recommendations** (which folds to one line, taking the remaining quarter, and never shorter than its single card up to the lesser of half the panel's available body space and a third of the window height, borrowing height from the scrollable **Apps** grid when the window is short and scrolling longer text inside the card). **Recommendations** starts unfolded, and on the first load of a new daemon version per browser profile it unfolds again and any dragged section height is cleared (reinstalling the same version keeps the saved layout); dragging the separator between **Apps** and **Recommendations** resizes their share, and **Recommendations**' fold state and dragged heights persist in `localStorage`. **Recommendations** is visible from startup, even before the machine's first reply and whenever there are no suggestions or the reply is an error: once the machine answers, its body shows a suggestion card with two buttons in its top right corner, the fold button (**Collapse the recommendation** / **Show the whole recommendation**) and, right of it, the fill-the-window button (**Expand Recommendations**), or, with no card on show, hides both buttons and shows the machine's error if fetching failed or a note explaining that Sorcar suggests tasks every six hours along with a clickable `/recommendations now` command that inserts it into the prompt box. Folded, the card is one line (its icon and the sentence cut with an ellipsis) and **Apps** gets the room. Each suggestion appears as a bordered card with a tinted top-left glow, a header showing a category icon and label inferred from the task's opening verb (or `calendar` for **Planning**): **Bug fix**, **Review**, **Research**, **Analysis**, **Writing**, **Message**, **Planning**, **Housekeeping**, **Operations**, **Build**, or fallback **Idea**, plus an arrow on the right, over the full wrapped task text; clicking a card opens a new chat with that task in the prompt box. Beside the card, `<` steps back through a trail of up to 50 suggestions shown on the current machine (counting the card on show, so up to 49 steps back, and including suggestions since dropped by rotation) and stays hidden while no earlier suggestion has been shown; `>` steps forward through the trail when you have stepped back, or else advances to the next listed suggestion (wrapping to the first after the last), and stays hidden when there is no next suggestion. While shown as a sidebar card with a next suggestion (another listed suggestion or a forward entry in the trail), cards rotate automatically every 30 seconds (skipping ticks while the page is hidden, the card is folded, or the body is hovered or focused), replaying the forward trail after stepping back just like `>`; stepping manually with `<` or `>` restarts the 30-second timer without scheduling removal. Each automatic tick remembers the card it rotates off-screen, and the next active tick drops that previous card from the stored list (keeping its click record) only if more than one listed suggestion remains and it is still in the same machine's list and not back on show, so the last listed suggestion is always kept; rotation stops once no forward step remains, leaving that card on show (stepping back with `<` restarts replay). Expanding **Recommendations** to fill the window lists every suggestion whole, one under another, under a **Search recommendations** box with **Expand Recommendations** at the end of the search row (matching suggestions that contain every typed word, case-insensitively, or showing `No recommendations found`; Escape clears a non-empty query and closes the expanded panel when empty), hides the card's fold button and the `<` and `>` buttons, and pauses rotation until closed again.
  - **Apps** is a home-screen grid of tiles, each an icon over its name. A **Search apps** box at the top of the section filters tiles as you type by tile name, accessible label (ignoring a leading `Open `), or suite name — the seven KISS Office tiles (**Calendar**, **Chat**, **Documents**, **Drive**, **Meetings**, **Presentations**, and **Spreadsheets**) carry suite `KISS Office`, so searching `KISS Office` or `office` matches all seven (case-insensitive substring match, showing `No apps found` when none match; pressing Enter in the box activates the first visible matching tile and does nothing when none match, while Escape or the `×` button clears the query). In a window 900px wide or wider, a `_` button (**Collapse the side panel**) sits at the right end of the top row of **Apps**: clicking it collapses the right sidebar and its resize handle to a prominent filled brand-gradient **Apps** icon (four squares, **Apps: show the side panel**, styled like **+ New**) at the right end of the top strip, gives the freed width to the content pane when a content tab is open (keeping the chat's width) or to the chat when no content tab is open, and persists across reloads (`localStorage`). A width dragged for the content pane while the sidebar is collapsed is stored without the freed width; if that puts the stored width under the pane's minimum, the pane stands at its minimum beside the open sidebar and, collapsed again, takes only the part of the freed width beyond that shortfall, the chat taking the rest. While the sidebar is collapsed, the **Source Control** badge is not polled and news from a task or a switch of chat starts no reload of the **Explorer** and **Source Control** views, which catch up once they are back on screen (replies to requests already sent are still handled and can send more); the 30-second refresh behind the other panels goes on. Clicking the **Apps** icon brings the right sidebar back with any open app still open: an expanded content pane stays expanded beside it, and any other expanded panel closes first. In a window narrower than 900px, as on most phones, both buttons are hidden and the collapsed state does not apply. The grid lists the eleven free tiles alphabetically first, followed by the ten enterprise-version tiles alphabetically: **Browser** (requests a new browser tab on the chat's machine in the content pane on each click), **Connectors** (window title **Connectors (legacy)**), **Explorer** (working-directory file tree; clicking a file opens it in a content tab, and choosing **Add Folder to Explorer...** from a root folder's context menu on a local workspace opens the folder picker above the tree), **Extensions**, **Machines**, **Plugins**, **Schedule**, **Skills**, **Source Control** (Git changes and commits, with diff view, stage/unstage, commit, and history), **Spend**, and **Terminal** (opens a new numbered terminal tab on the chat's machine in the content pane on each click), followed by **Baby TV**, **Calendar**, **Chat**, **Connect**, **Documents**, **Drive**, **Meetings**, **Presentations**, **SDLC**, and **Spreadsheets** (pressing an enterprise tile opens nothing and shows a sticky notice that says so and names `kisssorcar@gmail.com` for details). The nine self-contained apps (loaded from `src/kiss/apps/apps.json`: **Connectors**, **Explorer**, **Extensions**, **Machines**, **Plugins**, **Schedule**, **Skills**, **Source Control**, and **Spend**) each open inline inside the **Apps** section in place of the search box and tile grid, with a back button (**← Apps**) at the top left that receives focus and returns to the grid with focus back on that app's tile. Only one of these apps is open at a time, its state (search text, results, and scroll position) is kept while hidden, and reloads start on the grid; in a window narrower than 900px, as on most phones, picking a file in **Explorer** or a diff in **Source Control** switches to the content tab while leaving the app open when you return to **Apps**. The grid comes back scrolled as far as it was, the second press of a double click on a tile or on the back button does nothing, and in a window under 600px tall (a phone on its side) the open app has the whole panel, with **Recommendations** hidden until the back button returns to the grid. In a side panel dragged too narrow for its top row, the row wraps onto further lines, which keeps `_` whole in a panel 55px wide or wider (56px on touch; the panel can be dragged down to a 10px sliver, which no button fits in). **Terminal** and **Browser** still open tabs in the content pane without auto-expanding. **Source Control** carries a badge with the changed-file count of the chat tab's task worktree when matched, or else the current worktree (hidden when the count is zero). News from a task marks an Explorer or Source Control view that is not on screen for a reload when it next shows, instead of reloading it at once.
  - The **Machines** app lists this machine and every registered one (the machines of the top strip's machine drop-down), each on a single line with its name, its state (`this machine`, `reachable`, `not reachable`, or `checking…`), a details fold button, and **Delete** on a registered machine. Unfolding a row reveals its address, why it is not reachable (when unreachable), its key fingerprint under **Key** where one is known, a live 5-minute load graph for a reachable machine (CPU, memory, and busiest-disk I/O sampled every 3 seconds with `psutil` and polled every 3 seconds while unfolded and visible, with the latest percentages underneath or `n/a` when a machine does not report disk work), and **Reboot** on every machine, this one included. **Add a machine** opens a form that takes an SSH login, or the machine's URL and password, and an optional name. A registered machine keeps its name. **Delete** and **Reboot** ask first and act only on the machine its row lists: when another machine has taken that name since the list was shown, nothing is done to it and the app says so. **Reboot** restarts the machine's operating system, which interrupts the tasks running there: the machine's daemon runs `shutdown /r /t 5` on Windows, `sudo -n shutdown -r now` on macOS, and `sudo -n systemctl reboot` on Linux, followed by `systemctl reboot` only when the first cannot be started or exits with an error, not when it is still running after 30 seconds (`sudo -n` never asks for a password, so it fails where one is needed), or instead the command line in its `KISS_REBOOT_COMMAND` environment variable when that is set; when no command succeeds, the machine's row says why. Under the list, each form of `/machine` has a **Use** button that puts it into the prompt box.
  - A strip under the sections, at the bottom of the sidebar, holds **Refresh the app** at its left end, which reloads the page as the browser's reload does (the desktop app's window and the phone's Home Screen app have no address bar), and the appearance buttons at its right end (**Dark mode** / **Light mode**, **High contrast**, **Auto mode** for light by day and dark 7 pm to 7 am on the device's clock, **Decrease font size**, and **Increase font size**), all sized to match the composer's icon buttons.
- **Expanding, in-place, and folding panels**
  - A compact 24px icon button (28px on phones and tablets as detected by the page) in the top right corner of a panel makes that panel fill the whole window: **Recommendations** in the right sidebar (in the top right corner of the recommendation card, right of the fold button, hidden with no card on show, and at the end of its search row while expanded; neither the Chats panel nor the **Apps** section has an expand button), the chat, the pane of the file, app, browser, terminal, and Projects tabs (**Expand contents**, at the end of its row of tabs), Settings, the promptlets, a folder picker, the sign-in panel, and the tips (a phone or tablet in a window narrower than 900px shows none on the chat or the pane of the tabs, each of which fills the window there already). The expanded panel begins below the top strip, and the button becomes a same-size collapse button in that corner (its two arrows now point at each other); it or Escape puts the panel back, and one panel fills the window at a time. In a window at least 900px wide the expanded pane of the open tabs leaves the right sidebar on show beside it: the pane covers the Chats panel and the chat, the sidebar's **_** button collapses it to the **Apps** icon of the top strip so that the pane has the whole width, and the icon brings the sidebar back beside the pane, which stays expanded. The chat that fills the window keeps the row of its sub-agents' tabs, and the pane of the open tabs keeps its own row, where the tabs switch and close as before; when the last of them closes, the pane gives the window back. A **Close contents** (**×**) button sits directly to the left of **Expand contents** at the top right of the content pane's tab row; pressing it goes through the pane's tabs one at a time, the one on screen last, and the pane closes with its last tab. A tab with unsaved changes asks first: **Don't save** closes it at once and **Save and close** closes it when its save has succeeded, and either goes on with the next tab right away, while **Keep editing** or Escape stops there and leaves that file, the tabs after it, and the pane open.
  - These open in the flow of the page, next to what asked for them, instead of over it: Settings (the **Settings** row at the top of the Chats panel opens and closes it; its **×** and Escape close it too; while a custom model's edit has unsaved changes, each of the three asks **Discard changes** or **Keep editing** first), the sign-in panel, and the folder picker of the chat's working directory at the top of the chat, where they push the transcript down; the promptlets and **Save Prompt** right above the prompt box; the folder picker of **Default working directory** under its row in Settings; and the one that adds a folder to the Explorer at the top of the Explorer.
  - A question that follows something you pressed (a delete, a replace, closing without saving, a name to give) is asked where you pressed and never as a notification; Escape answers with its last button, the one that changes nothing. Closing a file tab with unsaved changes asks **Save and close**, **Don't save** or **Keep editing** under the tab's Save bar, and a save that finds the file changed on disk asks **Overwrite**, **Reload from disk** or **Keep editing** there (**Close All** and **Close Others** ask about one edited file at a time). The Explorer asks in the entry's own row: **Delete** or **Keep** for a delete, and the text to look for of **Find in Folder...**. When a rename, a copy or a move would replace an entry, it asks **Replace** or **Keep existing** in the row of the entry that is in the way, or of the nearest folder above it that is in sight when that row is folded away (when the tree shows neither any more, nothing is replaced and a notice says so); after **Replace**, a rename or a move that would take a file open with unsaved edits asks **Replace** or **Keep editing** once more. Source Control asks under the commit for the name of **Create Branch...** and of **Create Tag...**, for the tag's message, and for the other side of **Compare with...**. A notification is left for what tells you something rather than asks: an error, a chat in another tab that ended (**Show chat**; a chat that asks something comes to the front itself), the result of **Create pull request** with its link (**Open pull request** or **Open page**), and a new version, which the app announces on its own and whose notice keeps its buttons (**Update**, **Update when idle** and **Remind me later**; once the update waits for the running tasks to end, **Update now** and **Cancel**).
  - A small handle centred on the top edge of the prompt box (**Collapse input panel**) hides the prompt box and the row of buttons under it. All that stays is a chat-bubble button at the left end of where the row was (**Expand input panel**), and pressing it brings them back; a fold from pressing the handle survives a reload. On a phone or tablet, the prompt box starts folded on load (even after reloading an open prompt box) and folds again whenever you switch chat tabs, open a chat or task from history, or start a task in the chat on screen; starting a new chat (including from a **Recommendations** suggestion) or inserting a **Suggested next** task or an ID from the transcript into the prompt box unfolds it. On a phone or tablet in a window narrower than 900px, any fold floats the chat-bubble button over the lower right corner of the transcript (above the bottom screen-switcher bar, while the top strip stays visible at the top), with a floating **Stop** button beside it whenever the chat on screen has a running task so you can stop the task without unfolding the prompt box (while a file or another non-chat tab is shown in the chat's place, the whole composer area, bubble included, is hidden); in a wider window on a tablet, an automatic fold keeps the row of buttons under the box and only pressing the handle hides that row too.
- **Desktop app and phone layout**
  - At the end of an install on your own computer, once the daemon is up, the installer tries to register the web app as a desktop app under the product's name and icon (a baby's face, which also heads the strip at the top of the window), an application in `~/Applications` on macOS, a menu entry on Linux, and a Start Menu shortcut on Windows, and then to open it in a window of its own, without an address bar or tabs. The window is a Chromium-family browser in app mode under a profile of its own (`webapp-profile` in the KISS home, `~/.kiss/webapp-profile` by default), separate from your everyday browser, started by `kiss-app` (next to `kiss-web` in the app's `.venv`). On macOS, a click on the app's icon brings the open window to the front, and after the window is closed the daemon quits the app when it finds no window of it left, so that the next click opens it again. Chrome 159 loses track of a window that macOS moves to another display by itself (its title bar dragged while another application is in front), and the next resize would stretch the window across both displays or take it back to the old one: the window asks the daemon where the system has it and places itself there, which sets the browser right, and where each display has its own Spaces a window larger than its display is fitted into it. A registration that fails leaves a warning with the command that starts the app, and the window is tried all the same. When the window does not open (no Chromium-family browser, say), the installer prints the URL and tries your default browser instead; where it can tell that this failed too (Linux without `xdg-open`, for one), it asks you to open the URL yourself. Over SSH, or on Linux without a display, it opens nothing and prints the tunnel URL, or the machine's LAN URLs when it has no tunnel yet; when the daemon is not up in time it prints the command that shows the URL later; and an install run with `KISS_SKIP_LAUNCH` set, like the update the daemon installs itself, opens nothing.
  - A single-line strip centered along the top of the window on every screen of the app (both desktop and narrow layouts, below any phone status-bar or notch safe area, and above expanded panels; absent on the password screen) shows the app icon followed by the active machine and working directory (`machine > directory`) and, once a project exists on the chat's machine, the project (`· project`); each name is a drop-down button with a searchable list. On desktop, when the right sidebar is collapsed, the **Apps** icon sits at the right end of this strip.
  - In a window 900px wide or wider, the Chats panel, the chat, and the right sidebar stand side by side under the top strip, none over another. A file, app, browser, terminal, or Projects tab opens in a fourth pane with a row of tabs of its own, between the chat and the right sidebar at first, and that pane is there only while such a tab is open. The right sidebar (or its **Apps** icon in the top strip while collapsed) stays beside every open content tab. A grip along the top of each pane moves it among the others: drag it past the middle of a neighbour, or press the left or right arrow key while it has the keyboard focus (Escape during a drag puts the panes back as they were, and a double-click on a grip puts them back in their first order). A handle on the edge that faces the chat sizes each pane but the chat, which takes the room the others leave: drag it, or press the left or right arrow key while it has the keyboard focus (a double-click gives the pane its share of the window back). The browser remembers the order and the widths.
  - In a window narrower than 900px a fixed bottom screen-switcher bar (**Chats**, **Agent**, **Content**, **Apps**, with a sliding pill that highlights the active tab and follows swipes; hidden on the password screen, hidden while a panel fills the window, and on a phone or tablet faded out while a text field has focus or the on-screen keyboard is up) runs across the bottom above any home-indicator safe area. While no content tab is open, **Content** is dimmed (`aria-disabled`) yet still accepts a press, showing a "No file is open" notice with instructions rather than switching cards; from a keyboard, plain Left and Right arrow keys move focus along the bar's buttons without wrapping or changing screens (unlike a tap or swipe). The Chats panel, the chat (**Agent**), any open file or app tab (**Content**), and the Side panel (**Apps**) become full-screen cards between the top strip and the bottom screen-switcher bar, with nothing dimmed behind them (in a narrow window on a computer each card keeps a close button and the prompt box's row of buttons keeps a button for each card; a phone or tablet leaves out those buttons; on a phone or tablet the buttons at the bottom of the **Apps** card sit 12px above the bottom screen-switcher bar, moving up with it above any home indicator, except on a screen under 400px tall, such as a phone held sideways, where the gap is 1.6px). The centered top strip stays visible across every card, with a row of tabs directly below it once a chat has sub-agent tabs to switch to or when a file or app tab is open (on a phone or tablet, an open file or app tab hides the composer and its chat-bubble button). In that narrow layout a phone or tablet moves between four cards with the bottom bar or sideways swipes, in this order: **Chats**, **Agent**, **Content** (the open file, app, browser, terminal, or Projects tab; coming from the chat, the tab viewed last, or else the first tab open; skipped while none is open), and **Apps** (the Side panel). The card that comes in or goes out follows the finger during the drag, and it turns on a swipe or when the finger lifts after dragging it more than half the width of the window; lifted sooner, it slides back. A finger that scrolls a row of tabs sideways turns no card, and on a phone or tablet those rows are at least 44px tall.
  - **iPhone Home Screen** in the "…" menu downloads a signed profile that puts a full-screen icon for the web app, named "Sorcar", on an iPhone or iPad Home Screen: open the menu in Safari on the phone, allow the download, then install the profile under **Settings > Profile Downloaded**. The icon opens the address the profile was made with, the machine's tunnel URL at that moment or its first LAN address when no tunnel was up; a machine that publishes neither answers with a page that says so instead of the profile. A page added with Safari's own **Add to Home Screen** is offered the same name.
- **Scheduled automations**
  - For the machine owner, ask in plain language ("every weekday at 9am, summarize my unread Slack messages") and the built-in cron agent creates, lists, pauses, resumes, or removes the schedule; the **Schedule** app (opened from **Apps** in the right sidebar) lists the jobs, each with a "…" menu to edit it, run it now, disable or enable it, copy its prompt or command, and delete it (a new job is created by asking in chat), a **Details** button that unfolds its prompt or command, its next run, and the time its last outcome was recorded (for an outcome from before jobs kept that time, the start of the last scheduled run, if there was one), and a last line that tells whether that outcome was a success or a failure (`No finished run yet` while the job has none), with a **Show chat** link to the run's chat when the job kept the run's task and the history still has it (a command job has none). Jobs belong to the machine and run as its owner.
  - A prompt job runs as a fresh task with no time limit, on the default model (unless the job names its own) and the **Max budget per task** of Settings; the same pre-run classifier as for a chat task picks its system prompt. A prompt that is a slash command (`/recommendations now`) runs that command instead, on the budget the command sets for itself, if any; a model the job names wins over the command's, and if the command locks its model, the run fails when the job names a different one. A command job runs a shell command with no LLM, for at most 10 minutes unless it sets its own timeout. Cron expressions and timestamps without an offset are read in the machine's local time, and the **Schedule** app shows run times in the viewer's time zone.

#### Remote access

- **Settings -> Access my machine from the Internet**:
  - Opening a tunnel requires a non-empty remote password and either signing in to the KISS tunnel server with Google or Okta in this subpanel (which registers the account and generates a remote password if none is set) or choosing **Use the free Cloudflare tunnel with the remote password** to publish the machine through the free Cloudflare tunnel on the password alone. Nothing is published until you do one or the other. Choosing the free tunnel saves `tunnel_password_only: true` in `~/.kiss/config.json`, switches the tunneling mode to `cloudflare`, and shows **Free Cloudflare tunnel, reached with the remote password** with a **Stop** button alongside the Google and Okta buttons (signing in takes over from the password-only choice and unlocks the other tunneling modes; pressing **Stop**, signing out, or clearing the remote password closes the tunnel). Pressing the Google or Okta button (or **Use this server and name** below) starts a browser sign-in: it opens a one-use `https://` link on the configured tunnel server's own origin in a browser (in a tab reserved on the click when you are in a browser, or in your default browser through the local daemon when you are in the standalone desktop app, even for a registered remote machine) and puts a waiting card under the buttons with an **Open sign-in page** fallback link to the same one-use address (for when pop-ups were blocked or the tab was closed before it loaded; once the provider's page has opened, the link is spent, so press **Cancel** and sign in again for a new one) and **Cancel**. Against an older tunnel client or server that returns a device prompt instead, the reserved tab closes and the card shows the page address (a link when it is `https://`) and the one-time code to enter there, each with a copy button (at Google's device page, it also links to Google's page that adds another account to the browser first, because Google's own **Use another account** there fails in a browser that already holds an account). While a sign-in is starting or waiting for approval, the sign-in buttons are disabled (stale replies from earlier clicks or after closing Settings are ignored), and pressing **Cancel** abandons the sign-in so it can no longer sign the machine in. Once an account is signed in, the Google and Okta buttons are hidden in every tunneling mode and the subpanel shows the account with its **Sign out** button instead; to change the tunnel server or the machine's name there, edit the fields and press **Use this server and name**, which signs in again with the provider the account signed in with.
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

- **Chat interface options**: `model`, `work_dir`, `chat_id`, `max_budget`, `model_config`, `use_web_tools`, `use_memory`, `compaction`, `auto_classify`, `tool_profile`, `docker_image`, `timeout`, `user_initiated` (default `False`: top-level API runs are marked automatic and hidden in the Chats panel until **Cron tasks** is set to **Shown**), and more.
- **Agent customization options**:
  - `system_prompt`
  - `add_to_system_prompt`
  - `add_to_prompt`
  - `sea_path`: Runs a Sorcar Extension Agent, a Python source file (`.py`) or compiled module (`.pyc` or compatible native extension) imported and executed in the daemon process whose `settings()` configures the run and whose `tools()` supplies extra tool functions.

### Sorcar Extension Agents (SEAs)

A **Sorcar Extension Agent (SEA)** is a Python module at `<name>/<name>_sea.py`, or its compiled form (a compatible native extension or `<name>/<name>_sea.pyc`; source `.py` is preferred when both exist, and stale `__pycache__` entries are never turned into commands), that defines one class deriving from one of the three base classes in `kiss.agents.seas.base.base_sea`.

- Pass the module's path (source `.py`, `.pyc`, or compatible native extension) as `sea_path` to `sorcar.run()`, or as the `agent` of the `run_agent` tool (which also takes the name of a registered command), or to the `sorcar` CLI headless runner.
- On every run, the daemon executes the module (reloading `.pyc` bytecode from a validated snapshot on each run; a native extension loads once per path and requires a daemon restart to pick up changes), instantiates the class, and calls the methods it defines (binding C-level and Cython methods as instance methods so hooks work).
- A SEA builds on another SEA through Python inheritance (`class MySea(ShSea)`, or `sea_class("sh")` from `kiss.agents.sorcar.sea_commands`):
  - The launcher applies base class methods first, so SEA methods never call `super()`.
  - When the model picker checks which SEAs register as models (`register_as_model()`), a source SEA that derives only from the built-in SEA base classes and does not mention `register_as_model` is skipped without loading it, and bytecode installed with a `.declarations.json` sidecar from its source is skipped under the same condition; a custom base, a `register_as_model` mention, missing base metadata, or any other compiled SEA without such source metadata still triggers `load_sea()` and a live call to `register_as_model()`. For a loaded SEA, a base class imported the ordinary way (`from parent_sea import Parent`) is re-executed from its file once that file changes and the derived SEA is loaded again so editing a base class updates the verdict without a restart (native extensions retain their imported classes until the daemon restarts).

#### Base classes

A SEA's behavior starts from its base class:

- `BaseSea`: Runs an ordinary Sorcar session with the caller's or user's settings. Every method on `BaseSea` passes its input through unchanged. Its two built-in progress rules support `/eta` and chat summaries:
  - A run that has the `Bash` tool receives one reminder (`base_sea.ROUND_PLAN_NOTE`) on its first tool turn's usage footer if it has not yet reported how many unfinished rounds or review cycles it plans, counting parallel reviews as one cycle (`Rounds left: N.` at the start of a tool description or reply; `0` for none, `-1` if unknown; updated whenever a round ends or the plan changes, with later tool descriptions and replies read alongside the first), even when the run has no `summary` tool.
  - A run that has the `summary` tool must call it at every tenth step of the `Steps:` footer count, passing the current count in `rounds_left` on every summary even if unchanged; until it does, every other tool call except `finish` runs with `base_sea.SUMMARY_DUE_NOTE` appended to its result asking for `summary(description=..., rounds_left=...)` as the first tool call of the next reply.
- `WorkerSea`: Runs a focused, tool-bound task on the caller's tree:
  - Places `WORKER_DEFAULTS` beneath the subclass's settings (no classifier, no browser, no memory).
  - Drops `create_worktree`, `commit_and_merge`, `app_tool_search`, and `app_tool_call` in `tools()`, so a worker edits the caller's tree in place and does not reach connected apps through the shared cross-app tools (an individual SEA subclass, such as a `ChannelSea` service agent, may still add tools for its own service).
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
  - `llm_response_hook(self, reply)`: Runs after each model reply and before any of the reply's pending tool calls execute (a tool that a CLI-backed model such as Codex ran natively during its turn has already executed). `reply` is an `LLMReply` containing the text, tool calls, call usage with `stop_reason`, step number, the run's cost and token totals so far, and the name of the model that produced the reply.
  - `tool_call_hook(self, name, args)`: Runs before each tool call.
- **`Verdict` return values** (imported from `base_sea` and returned by the response and tool hooks):
  - `ALLOW`: Lets the reply or tool call proceed.
  - `refuse(text)` (tool hook only): Suppresses the call and returns *text* to the model.
  - `allow_with_note(text)` (tool hook only): Lets the call run and appends *text* to its result (`finish` carries no note).
  - `end_run(result, success=True)`: Ends the run with *result* without running the call or any other still-pending call from that reply.
- **`optional_hooks`**: A class attribute naming the executor hooks of the class that a run can do without, such as `optional_hooks = ("llm_call_hook",)`. A hook named there that raises or returns a value of the wrong type is logged once and left out for the rest of the run, which goes on as if the class had no such hook. A hook not named there is treated as a guard: its failure fails the step (a failing `llm_call_hook` stops the model request, a failing `llm_response_hook` the tool calls of the reply it was given, a failing `tool_call_hook` the call it was asked about), and three such failures in a row end the task. A subclass that overrides a named hook, or binds the same function under that name again, names the hook again in its own `optional_hooks`: a hook function that several classes bind is optional only when each of them names it.

#### Tooling

- `/<name> check`: Loads the SEA class in chat and prints its inheritance chain, effective settings, model, tools, defined methods, and the sample prompt a run would use, or reports the first error.
- `sea lint [paths] [--fix] [--registered]`: Checks SEA modules from the shell against the SEA contract:
  - Validates every bundled SEA by default; `--registered` adds the SEAs listed in your `SEAS.md`. Compiled SEAs (`.pyc` or native extensions) run runtime contract checks only, skipping source-only AST checks.
  - `--fix` atomically rewrites renamed and removed keys, old base classes, and verdicts in `.py` files (compiled modules are left untouched). It reports `not fixed <path>: <why>` and saves nothing for a rewrite that would no longer parse, and for a script that was saved or removed while it was being rewritten.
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

- **Direct execution**: `/xxx some text` runs `xxx/xxx_sea.py` (or its compiled `.pyc` / native extension) directly in the active tab with "some text" as the task and the SEA's settings, system prompt, and tools applied to that run (with no relay turn by the chat agent and no nested sub-agent tab).
- **Help**: `/xxx help` prints the SEA's `description()` without making a model call.
- **Sub-task dispatch**: Any task can invoke the same SEA as a sub-task via `run_agent(agent="xxx", task=...)`.
- **Inline command descriptions**: If a task you type names a slash command elsewhere in its text, or an earlier task in the same chat does (such as `... You must use /xxx ...` followed by `continue`), each named command's `description()` is appended after the task under `# Slash commands the user named` so the agent knows what the command does before calling it with `run_agent`. A task that itself runs a slash command gets no such block, and neither does a sub-agent's task.
- **Composer completion popup**: Typing `/` at the start of any word in the composer opens a completion popup (a `/` inside a path such as `src/` or `@docs/` does not). Accepting a command replaces the whole command word, including any part after the cursor, while preserving the text before and after it. Because ranking is derived from task history, every surface shows commands in the same order:
  1. The three commands run most recently.
  2. Commands run at least twice, ordered from most-run to least-run.
  3. All remaining commands.

#### Bundled commands

Channel agents (`/slack`, `/gmail`, and others) register as slash commands, along with 35 of the 37 bundled SEAs in `src/kiss/agents/seas/` (the hidden `coding` and `sorcar` SEAs register no command, and the `base` folder holds the base classes rather than a SEA):

- `/ask`: Answers a question about the current task from its persisted events. In a chat with no running task, it answers about the task a new task there would continue (the task you loaded from history, else the chat's last task).
- `/sh`: Runs a shell command.
- `/sw2`: Runs a task with an empty system prompt and the usual tools except memory.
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
- `/sync_history_and_memory`: Merges the task database (`history.db`, `events.db`, and their `.old` archive files, working with either the split or single-file layout on either side; archived chats count as present) and `memories/` across the local machine and every SSH-registered machine in one `sync_history_and_memory` tool call with no other tools and a $1 budget. Only developer installs (`./install.sh --dev`, marked by `~/.kiss/.dev-install`) participate: on a customer install the command skips everything, and any registered peer without that marker is skipped so history and memory never travel to or from customer machines.
  - **Three-wave execution**: Connects to every SSH machine concurrently, over one multiplexed SSH connection per machine (machines registered by URL rather than SSH are reported as skipped; a machine that fails in one wave is omitted from later waves and reported as skipped or half-synced):
    1. Finds the Sorcar home directory of the daemon each machine was registered with (`~/.kiss` on a stock install or a branded install's own home directory, allowing stock and branded installs to sync with each other).
    2. Pulls each machine's database rows and memories into the local machine.
    3. Pushes the combined union back to each machine so a single run converges every machine that finishes all three waves.
  - **History merge (`src/kiss/scripts/sync_db.py`)**:
    - Unions tasks by ID and events by `(task_id, seq)`, carrying deletions across unless a row is younger than its deletion (since a reused ID is a new task); a key deleted again after reappearing travels with its newer deletion timestamp (incoming rows are written to the active files only, and a synced deletion of an archived task takes effect immediately if its chat is restored first, or otherwise on the daemon's next archive check).
    - Stamps a task row leaving its home database with that machine's short host name in its `machine` column, keeps the existing name on rows originating from a third machine, and clears the stamp when a row returns to the machine it ran on. The Chats panel on every machine then lists synced tasks under the registered machine that ran them, while rows from unregistered hosts remain listed as local.
    - Holds back still-running tasks whose latest activity (the later of start time and newest event) is younger than 300 s on their home machine (or 24 h for rows still holding the web app's start placeholder) so they travel once finished without data loss.
    - Preserves task spend across syncs and late billing: during a delta merge, a machine's manifest reports `tokens`, `cost`, and `steps` for its owner's live copies of tasks run elsewhere (excluding rows the target daemon bills itself). For a matching task and origin, each total rises independently to the larger value, and when at least one rises, a non-empty incoming `model_costs` replaces the per-model split only if none of the three incoming totals is lower, so remote sub-agent charges are neither lost nor double-counted. Separately, `rsorcar` uses `scripts/sync-task-db.sh`: after a whole copy in either direction it attempts to merge the source's archived tasks in the same run; when replacing a remote database it preserves higher eligible spend under the same `model_costs` rule, restores remote sub-agent accounts only with matching charge chains, and copies late charges only for matching parents with none recorded and not billed by the new daemon; and it stops without replacing a remote history file whose split `events.db` is missing.
  - **Memory merge**:
    - A memory page travels in either direction when its content hash differs between the two machines. A pull also takes a page that is the same on both when another machine of the run holds it in another version (other content, or its deletion), so that the latest write wins whichever machine is merged first.
    - Holds, on each side during the merge, the same memory lock an agent takes to write or delete a page, ensuring concurrent writes land cleanly before or after the merge.
    - The page with the newer `updated` timestamp wins; two writes no further apart than the measured spread of the machines' clocks are reported as a conflict instead, and each side keeps its own version.
  - **Usage variants**:
    - `/sync_history_and_memory`: Syncs every registered SSH machine.
    - `/sync_history_and_memory <machine>`: Syncs a single machine.
    - `/sync_history_and_memory dry run`: Reports what would travel without making changes.
- `/install`: Runs `./install.sh --non-interactive --dev` concurrently across every SSH-registered machine via one `install_on_machines` tool call with a $1 budget.
  - Executes inside the private kiss checkout (matched by its `origin` URL `https://github.com/ksenxx/kiss.git`, checking `~/kiss` first, then any `~/<dir>` holding an `install.sh`, then any nested `~/<dir>/kiss` such as `~/work/kiss`).
  - Reports each machine as ok or failed with the trailing lines of its output and the remote-access password redacted.
  - Stopping the task ends the local `ssh` commands and starts no further one; an `install.sh` already started on a machine may still run there.
  - `/install <machine>[,<machine>]` installs only on the named machines.
- `/kssync`: Syncs code, shares history and memory only between development installs, then reinstalls each machine in its existing mode. It reports each step.
  - Before the three steps it dials every registered machine and registers again, over its ssh login, each one that no longer answers (its relay address changed, it was rebuilt, or it no longer has this machine registered), so `/sync` is not stopped by a stale registry entry.
    - An entry is replaced only when the machine answers at its new address. An entry that somebody removed or changed after it was dialled is left alone, and so is a machine that somebody registers again while the repair is under way.
    - Each machine that did not answer gets one outcome: `REGISTERED AGAIN`, `ANSWERS AGAIN` (the registration ended with an error, and the machine answers all the same), `STILL UNREACHABLE` with the reason, or `NO LONGER REGISTERED AS IT WAS DIALLED`.
    - Two repairs are left to you, and for these the `STILL UNREACHABLE` line gives the command to type. A machine whose entry has no ssh login needs `/machine add` (adding it by its URL takes its remote password), or `/machine remove` when another entry answers at its address: the entry is then what an older registration of that machine left behind. A machine whose ssh host key changed, as after a rebuild, is refused by ssh until you forget the old key with the `ssh-keygen -f <known-hosts file> -R <host>` command the report gives.
    - The one exception is an entry written by an older version, which has no key yet: dialling it enrols it, here as everywhere else (see `/machine` below).
  - Next, it asks the machines that answered the initial dial (and remain registered) which machines they reach, matching peers by key fingerprint rather than name. Whenever one answering machine cannot reach another answering machine that has no entry for it, `/kssync` sends the first machine's card to the second and, once added, sends the second machine's card back so the first dials it anew instead of keeping its earlier refusal; it then asks every machine whose card was offered to list its machines again, reporting each introduction (or refusal) along with any registered peer with an address that an answering machine still cannot reach, with the reason.
  - The `/sync` step takes the text after the command (`/kssync this machine only`, `/kssync <remote>/<branch>`). That text applies to `/sync` alone.
    - It runs `/sync` on every registered machine at the same time, then on this checkout, then on every machine at the same time again, so a round lasts as long as its slowest machine and every checkout takes in what the others pushed to the branch that is merged (`main` unless you name another). When two machines push the same branch at once, the one that loses merges the other's commits and pushes again; a machine that still fails in the first round is synced again in the second.
    - A machine that pushes a commit only in the second round (its `/sync` could not run in the first, or the commit was made in between) would leave this checkout and the machines synced before it without that commit, and this checkout is what a customer's machine is sent. So from the second round on `/kssync` asks the remote, before and after the round, where it has the two branches a `/sync` of this checkout reads and writes: the branch that is merged and the branch this checkout is on. When the round moved one of them, this checkout and every machine are synced once more, four rounds at most, and the report says why each extra round ran. When the fourth round moved one too, this checkout is synced once more and the report says to run `/kssync` again. When the remote cannot be asked, the report says so and nothing is synced again. A push to any other branch is not looked for: only a machine that is on that branch takes it in.
    - Each `/sync` is waited for at most an hour. One that is still running then is told to stop, and so is every `/sync` that is running when you stop the step.
    - A customer install deletes its source code once the app is installed, so its machine usually has no kiss checkout to sync. When the repository being synced is the kiss repository, only a registered SSH machine that the check identifies as a customer install without a kiss checkout is left out of every round and listed in the report (the `/install` step sends it a payload); a machine registered by URL only is sent every round and skipped by the `/install` step.
  - On a development install it runs `/sync_history_and_memory`, which checks each peer and skips customer machines. On a customer install it reports the step as skipped without launching it.
  - The `/install` step runs `./install.sh --non-interactive` in the private kiss checkout (found the same way as `/install`, including nested checkouts such as `~/work/kiss`) here and on each registered SSH machine, all at the same time, adding `--dev` only for machines whose own KISS home has `.dev-install`. Unlike standalone `/install`, it keeps customer installs in customer mode. Missing checkouts and machines without an SSH login are reported. A missing checkout fails for this machine (in either mode) and for any registered SSH development install, whereas a registered SSH customer install without a checkout receives a payload instead (below).
    - A customer's registered SSH machine without a kiss checkout has nothing to install from, and without credentials for the private kiss repository it cannot clone one either. `/kssync` sends such a machine the latest commit itself (a customer's machine that does keep a kiss checkout installs from that, like every other machine). It invokes `scripts/customer-payload.sh` from this machine's kiss checkout as the `/sync` step just left it — so the synced commit itself decides what goes into the archive, rather than rules cached in the running daemon from before the pull — packaging the enterprise edition, including the enterprise apps and Google/Okta sign-in. One ssh session unpacks the archive into `~/.kiss/kiss_pkg` on that machine and runs its `install.sh` there, under the lock every installer holds, which is what the Linux installer does with the payload it carries. The installer that runs is therefore always the one just sent. It deletes the payload when it has installed the app. A machine installed this way gets its later versions from `/kssync` as well. On an enterprise installation, where the web app finds no `install.sh` in `~/.kiss/kiss_ai` and has the default public update URL (without `KISS_UPDATE_BOOTSTRAP_URL` set to another URL), it announces no new version and **Update** in Settings installs nothing, giving the already-running reply if an update is already starting or running and otherwise answering "This machine has the enterprise version of KISS Sorcar. The public update would replace it with the free version, without the enterprise apps and the sign-in with Google or Okta, so nothing was installed. Updates come from whoever set this machine up." (the free edition still updates from the public release).
    - The report names the commit sent. Nothing is unpacked while another install or update is running on the machine. When this machine has no kiss checkout itself, there is nothing to send, and the report says so for each such machine. A development install is never sent a payload.
  - A step that fails is reported and the next one still runs.
- `/good_morning`: Generates the morning greeting shown in the web app.
- `/recommendations`: Generates the stored next-task suggestions shown in the web app from your recent tasks, the last 3 days of messages in your connected apps, and what you clicked before: fifty per run, leaving out tasks you have already run. Suggestions that other code adds between runs by calling the module's `add_recommendations()` are placed ahead of the stored list (the first 100 distinct ones of a call, and up to 100 suggestions in all) and kept after the next run's fifty until you run them or newer ones push them off the end; one of them that the list already holds moves to the front in its existing wording and counts as added from then on, so a full list cannot push it off its end in the same call. An added suggestion that the next run makes itself stays in the run's wording and is no longer carried over to later runs. Two suggestions are taken as the same when they are equal once case is ignored, the ends are trimmed, and each run of white space counts as one space. A suggestion you run is removed from the list. In the web app's **Recommendations** sidebar card, an automatic 30-second tick remembers the suggestion it rotates off-screen, and the next active tick drops that previous suggestion from the stored list (keeping its click record for future runs) only if more than one listed suggestion remains and it is still in the same machine's list and not showing again, so the last listed suggestion is always kept; manual `<` or `>` steps only restart the timer (`<` steps back through a trail of up to 50 shown suggestions, counting the card on show, so up to 49 steps back), ticks are skipped while the page is hidden or the section is collapsed, or the body is hovered or focused, and after stepping back both `>` and automatic ticks replay the forward trail until no forward step remains, when rotation stops.
- `/machine`: Registers, forgets, or lists remote Sorcar machines (each keyed machine listed with its short key fingerprint, or `key none yet` for a legacy keyless entry, one written by an older version: connecting to it, which listing does too, first tries to enrol it over its saved SSH login or stored remote password and to save it with its key and without the password; when that fails the entry is left as it was and the connection fails with the reason). `/machine list` also shows what this machine and each reachable machine is made of, as `80 cores, 314 GiB RAM, 2 TiB disk`: its logical CPUs, its memory and the size of the disk under `/`, in binary units rounded down; a machine that runs a version from before this is listed with `specs unknown (its daemon is older)` until it is updated.
  - **Adding a machine**:
    - The name may hold 1 to 63 ASCII letters, digits, `.`, `_`, and `-`, starting with a letter or a digit. Left out, it is the address's host name, with every run of other characters turned into one `-` and the `.`, `_`, and `-` at its ends dropped (`machine` when nothing is left); a host name still too long that way needs a name typed for it. A registered machine cannot be renamed: adding an already-registered machine key under a different name is refused.
    - `/machine add [name] user@host[:port]` (or `ssh://[user@]host[:port]`): Enrols once over SSH through the remote daemon's private inbox (`machine-inbox` in that daemon's home, `~/.kiss` by default), then connects directly to the remote machine's tunnel URL (or `https://<host>:<port>` if it has no tunnel, pinning the certificate returned in the reply when one is provided and otherwise verifying with the system trust store). That address is dialled before the entry is saved to `machines.json`: when it does not answer (for example, because the daemon has no tunnel and its port is closed to this machine), the machine is registered by its key and SSH login alone with no address or certificate pin (clearing any stored address if the machine was already registered under that name), so no other machine is given an address that did not answer, and the add reports an unreachable error; the machine can still link to this one, and cannot be dialled from here until it is added again at an answering address or a card supplies one. No SSH port-forwarding is used; the saved SSH login is used by commands that run shell tools over SSH (`Bash(background=True, machine=...)`, `/install`, `/sync_history_and_memory`) and to bypass `$https_proxy` when dialling a direct pinned address. A host key seen for the first time is accepted and remembered; one that changed is refused, and the error ends with the `ssh-keygen -f <known-hosts file> -R <host>` command that forgets the old key, to run when the machine was rebuilt.
    - `/machine add [name] <https://...> <password>`: Enrols over the remote daemon's tunnel or HTTPS URL using its remote password, switching to the machine's tunnel URL if it reports an answering one. A bare `host[:port]` is read as `https://host:port`, on port 8787 when none is given; a URL written with its scheme and no port is dialled on HTTPS's port, 443. The password is proved in the handshake and is not kept in `machines.json`, but the typed `/machine add` command (password included) stays in the task history like any task text.
    - Every machine link runs over a CNSA 2.0 post-quantum channel (ML-KEM-1024 key exchange, ML-DSA-87 machine identity keys, AES-256-GCM frame encryption, and SHA-384). Subsequent links verify each side's signature against its registered public key; a password-enrolment handshake signs the presented keys and proves the remote password in both directions before recording the new key.
    - After a failed add over SSH, the `/machine` agent (budget $3) can clear three obstacles, inspecting first (it is instructed to ask before adding a key, starting or installing Sorcar, or changing the tunnel mode, and to stop if you decline or cannot be asked, as in a scheduled task; the tunnel check can already start a sign-in and download the tunnel client when that machine has none, before any confirmation), and re-running the add after each step: (1) for a refused SSH key (`Permission denied (publickey)`), appending this machine's public key to `~/.ssh/authorized_keys` through a registered SSH machine that can already log in (saving any existing file as `authorized_keys.bak-<timestamp>`), or giving you the command to run yourself when none can; (2) when no Sorcar daemon is running there, starting an installed daemon through its registered service (macOS LaunchAgent, systemd user unit, or launcher) or installing Sorcar with the public one-line installer (about 1 GB, several minutes); and (3) when the daemon answered enrolment but cannot be dialled, starting a Google (or Okta) tunnel sign-in and showing you the link when nobody is signed in, then turning on its **KISS tunnel server** tunnel (restoring the previous tunnel mode if no address comes up) and confirming that the new address answers. The **Machines** app's **Add a machine** form calls the registry directly, so it reports the same errors without running these setup steps.
  - **Full mesh**:
    - Adding a machine sends it the other existing keyed machines during enrolment (excluding any replaced entry of the same name and skipping legacy keyless entries) and introduces it to the other surviving keyed peers (contacting those with a URL and queuing peers that are offline or have no URL) so reachable peers whose cards include a URL can connect directly (cards without a URL cannot be dialled back; for an add by URL, if the newly enrolled machine cannot be reached at its URL and that entry is still in `machines.json`, not concurrently changed or removed during the check, it stays registered and reports an unreachable error, whereas an add over SSH dials the address before registering and saves the machine without a URL when it does not answer, so other machines receive its key and no address for it). Queued introductions for offline peers are retried after the first answered request, whoever it is for, other than a `machineIntroduce`, on a freshly opened outbound request socket to that peer, and a batch that the peer could not take stays queued. An introduction is the business of the two daemons and names no user: a peer takes it from any machine it has registered, whoever owns either machine, so the new machine and any already-added machine can reach each other both ways once each holds a delivered introduction and an answering address for the other.
    - Adding a machine also adds the machines that were added to it, and adds this machine and its machines to them: an add joins everything registered here with everything registered there. The machine's reply to the enrolment lists the keyed machines registered there (a legacy keyless entry has no card to give), apart from the adding machine and the ones the enrolment just gave it. Once the machine answers at its URL, the adding machine registers the listed machines it lacks (up to the 1,000-machine registry limit: all of them or, without room for all, none) with their key, any URL and certificate pin on the card, and no SSH login. Each brought-along machine's name starts from the other registry's name normalized as a card name (runs of characters other than ASCII letters, digits, `.`, `_`, and `-` turned into `-`, truncated to 63 characters, `.`, `_`, and `-` stripped from both ends, or `machine` if nothing is left), with a name starting with this host's short name plus a dot (such as `node.lab` on host `node`) turned into `node-2.lab` first (trimmed to 63 characters) so it cannot be mistaken for this host's fully qualified name; it keeps that name when it is free and does not match this host's own names or addresses, and otherwise gets `-2`, `-3`, and so on (trimmed to 63 characters). The adding machine then queues their cards for each of the other machines registered here, asks the added machine to tell each listed machine the adding machine's card and the cards of those other machines (`machineIntroduce` with `spread`), and then tells its own machines. A machine that both sides have is told by both, so adding a machine again also restores a pair that a removal ended between a machine registered here and one registered there; two machines that only one side has are not introduced to each other. The added machine's answer to that request means that it queued the cards for its machines, not that they have them: it tells them afterwards, and on either side a machine that is offline keeps its cards queued and gets them as any queued introduction (above). In both `/machine add` and the **Machines** app, the reply lists any machines newly brought along (`Also added the machines registered there: <names>.`); when a step fails (the added machine stops answering, or the registry here has no room), the reply reports it (`Its machines and the machines registered here were not all introduced to each other: <reason>. Add <name> again to finish.`), and adding the machine again, once the cause is gone, repeats the exchange. Both ends of the add must run a version that has this exchange: with an older daemon at either end the machine is added alone, as before. Only an add does this: when `/kssync` registers an unreachable machine again in place of its entry, none of that machine's machines are added, so a machine that was removed here since stays removed.
    - Publishing a public tunnel URL (at start-up, after a tunnel restart, or after a tunnel is turned on or switched in Settings) requests a background announcement; when it runs, if a public tunnel URL is still published and at least one registered machine has both an address and a key, the daemon signs a timestamped card naming that current URL with its own ML-DSA-87 key and sends it to those machines, and any URL superseded before its turn is skipped (a direct `https://<host>:<port>` address is neither signed nor announced, and an announcement to a machine that does not answer is not queued). Through introductions and joins, a machine replaces an address it already holds for another machine only on that machine's own word: when a machine sends a card of itself naming a URL over a link authenticated by its key, that URL replaces the stored address regardless of timestamp, whereas a card passed on by a third machine replaces an existing address only when signed by the named machine's key with a newer timestamp (other registered machines pass signed cards on during introductions and joins, so a machine that missed an announcement can learn the new address later or on the next announcement); a forwarded card that is not signed by that key, or whose timestamp is not newer, leaves the stored address untouched, so one machine cannot redirect links to another, and an older daemon keeps the address it already has.
    - Linked machines must all run this release or a later one. A machine carries out for a linked machine only what that machine sends in the name of a user (its `ping`, its introductions of machines, the end of its link and the relay of a call aside), and an earlier release sends some of its own requests without one. Until the older machine is updated, what a sub-agent that it runs on a newer machine spends after the run has returned is not added to the task, and its `/machine` list shows a newer machine as "reachable  specs unknown (its daemon is older)". Update it with `/install` from a machine that has it registered over ssh, or with **Update** in its own update notice (a machine whose web app refuses the public update, as described under `/kssync` above, shows no such notice).
  - **Removing a machine**:
    - `/machine remove <name>` removes the machine locally and, when the registered entry has both a key and a URL, makes one best-effort request asking it to forget this machine as well so neither side trusts the other once it confirms (other machines in the mesh keep their own links; legacy keyless entries need no remote request, and if a keyed machine has no URL or does not confirm removal, it may still hold this machine's key and name this machine to machines added there; remove this machine there too). Removals are not remembered as a blocklist: adding a machine that still has the removed machine registered brings it back, and re-adding a machine that both sides share restores a removed pair between their machines.
  - **Remote chats and task routing**:
    - Merges every registered machine's tasks alongside local tasks in the Chats panel, ordered with running tasks first, then pinned ones, then the rest, and archived search matches last, each newest first.
    - Keeps displaying the page an unresponsive machine last answered with rather than dropping it, both for the unfiltered list and for the latest search or tag view it answered; for any other filtered view, when the machine has never answered, or after its registration changes, it contributes nothing until it answers again. By contrast, a machine that answers with an error refusal (for example, when another account owns it) is not treated as offline: it contributes no chats for that user and replaces any cached page for that view.
    - Exposes the machine in the machine drop-down of the strip at the top of the window to run chat tasks remotely, and supports `run_agent(machine=<name>, ...)` to run sub-tasks there using that machine's tools, files, and models (nesting its tab under the caller's on every surface). The drop-down lists this machine and then every registered one under a search box that narrows the list as you type, follows the registry without a reload (a machine added or removed in the **Machines** app or by `/machine`, shows there within moments), and marks a machine that does not answer `(not reachable)`. **New chat** opens on the machine the strip shows for the active chat, not on the machine picked last.
    - With a registered machine shown in the top strip, Settings shows and saves that machine's **Max budget per task**, **Default model** and **Fallback model on a content-policy refusal** (among its models), and **Default working directory** (among its folders); a folder or model the machine refuses is named in a notice, and the rest is saved.
    - Projects belong to the machine they are created on: with a registered machine selected in the top strip, **New project** on the Projects page creates the project on that machine with its global settings as defaults, lists its chats under that project in the Chats panel with the machine's name under the project's, and lets you move a chat on that machine into or out of its projects by dragging it, through the chat's menu, or with the top strip's project drop-down.
- `/merge`: Resolves a conflicted git merge.
- `/task_update`: Generates a progress report on a task.
- `/eta`: Estimates how long a running task still needs (`/eta <task id>`). The answer says what the task has done so far and ends with a sentence of the form `Time left: 9-41 min, most likely 19 min (uncorrected estimate 8-20 min, most likely 12 min).`, or `Time left: unknown.` when the agent cannot tell. The numbers in brackets are the agent's own estimate; the ones before them are that estimate corrected by code, with no further model call, from how earlier finished tasks' estimates turned out (the task history holds each estimate next to the time its task really ended; calibration fits an age-weighted regression across finished tasks and then favors similar tasks of the same SEA alongside a machine-neutral background, where in that same-SEA similarity term other machines count one tenth for the most likely value, with older records without a machine counted as the local machine, and with no machine preference for the range spread). The agent normally answers in one model call: what is known of the task (its status, spend, sub-agents and what any running sub-agents are doing, progress log, latest reported round plan (`Rounds left: N.` in a tool description or reply, or `rounds_left` on `summary` calls), and transcript, without the oldest entries of a long one) is put into its prompt. The call asks for low reasoning effort from a model that has levels of it, sets up no prompt cache of its own (a provider that caches by itself still may), and asks for the provider's faster serving of the same model where there is one (the Anthropic API's fast mode, and OpenRouter's fast tier for Claude models, at about twice the price of a call). It has one tool, which reads a task's history when the prompt came without it, at the cost of a second model call, and no other but `finish`. The progress report of a running task in its **Task Info** line (or in the **Live** card in compact mode) is this agent's answer (scheduled follow-up reports after the first use standard serving speed rather than the faster tier).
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
  - The claim gates fail a claim that repeats the wording of an earlier one, and a dependent claim's `the X` or `said X` that only an earlier claim outside its dependency chain introduces (the line names that claim). Other antecedent gaps, undefined terms, a dependent claim of another class than its parent, and an act recited in a system claim are listed as `CHECK` candidates to verify, not failures. The duplicated-sentence gate skips the claims, so method, system, and medium claims that mirror each other pass.
  - The build keeps a paragraph whose every line starts with four spaces or a tab (one equation per line) line by line and without a paragraph number, the PDF shows Greek letters, mathematical signs, and the subscript and superscript digits, signs, and ASCII letters of Unicode's Superscripts and Subscripts block (`x₂`, `tₙ`, `10⁻⁴`), and no `.aux` or `.log` file is left beside the draft.
- `/review_patent`: Reviews a draft or published patent like an examiner, claim by claim: prior-art search, eligibility, novelty, obviousness, and definiteness.
  - Besides the `/write_patent` gates on a Markdown draft, it runs their claim gates on the numbered claims of a PDF or text file, reading two-column PDF pages left column first and the claim layout of a European specification; these gates read only the claims there, so whether the description supports a claim term is left to the reviewer's own reading of the document. When the claim numbers it extracted are not 1 to N in order, the report says that columns or OCR probably lost or split claims and asks for the claims in a text file; when it finds no numbered claims it says so (a scanned PDF has no text to read, an unusual layout can hide the claims) instead of reporting a clean result.
- `/git_extract_knowledge`: Builds the durable memory of a git repository or a plain folder and refreshes it every night (at 03:00 local time by default; a hand-set model and any other hand-set hour are kept across updates, and a job still at the former default of 04:00 moves to 03:00).
  - `/git_extract_knowledge <path or clone URL>` indexes a Git repository's tracked staged files and commits reachable from refs, or a plain folder's files on disk (excluding nested Git repositories and selected dependency, cache, and OS paths), into a store that returns the exact bytes of stored files (files over 64 MiB are recorded without their bytes, and very large commit diffs may be truncated). It writes a memory page for every directory that holds a file, every month of history, every file that text or a table was extracted from (a PDF, a notebook, a workbook, a CSV with rows), and every stored, non-generated text file of at least 20 lines (shorter files without extracts or tables and generated artifacts such as `.min.js` are described on their directory page), plus curated pages (overview, architecture, how-tos, APIs, flows, data), and registers the nightly refresh. `/git_extract_knowledge update <source>` runs an incremental refresh, and `/git_extract_knowledge ask <question>` answers from the memory alone, so it works on a machine where the source is not checked out.
  - Only `index_repo` clones or fetches a clone URL. Generated pages carry `writer: knowledge`, appear separately in [task recall](#persistent-memory), rank alongside other pages in `memory_search` and `memory_pull`, and are left untouched by `/memory_consolidate`. An older store is filled in place on the next index run (keeping history); a newer store is refused untouched.
- `/memory_consolidate`: Merges near-duplicate memory pages without losing a fact.
  - Groups pages connected through pairs with cosine similarity of at least 0.9, skipping any whole group that does not fit in one page or contains a generated knowledge page (`writer: knowledge`) or a page written by an earlier merge, and examines up to 10 eligible groups, most similar first (`--limit N` changes the number). The task's model writes the page that would replace each group; a model of another family where one is configured (`--judge <model>` names it) writes questions from the original pages, checks that the new page answers every one, and reads both sides for a fact that went missing.
  - A dry run by default: it reports proposed merges without changing memory pages (though it can refresh the search index). With `--apply` in the task text it merges passing groups, immediately tries to update the search index for every page in each merged group, keeps the originals in `<memory>/.archive/`, and records the groups it left alone for a lasting reason (separate records, a merged page too large, a fact not kept) so the next run moves on to others. A group whose check ended in a reply that could not be used is not recorded and is examined again.
  - `--list` shows past merges, `--restore <merge>` undoes one without `--apply` (leaving subsequent edits intact and immediately trying to reindex the pages it restored), and `--memory <name>` narrows the job to one memory (a `--restore` of a merge of another memory is then refused).
- `/memory_quiz`: Checks that what your finished tasks learned can be found in memory.
  - For each task of yours from the last 2 days (`--days N`; at most 20 per run, `--limit N`) that ran on this machine and ended in a report, the quiz run's model writes up to 5 questions about the durable knowledge in the report, and the checking model (chosen as for `/memory_consolidate`) confirms that the report states each answer. Memory is then searched as a new task in that directory would search it, and the checking model reads the first 5 results.
  - Each question ends as a hit (found), a retrieval gap (stored, but the search did not bring it up) or a construction gap (never stored). `--task <id prefix>` questions one task.
  - Writes only its log, `<memory root>/.quiz/log.jsonl`, unless the task text holds `--write`; then, for each task with construction gaps, it tries to create one new page marked `writer: quiz` (never overwriting an existing page), quoting the supporting report passage for each fact, and immediately tries to index each new page.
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
  - Writes `reports/timeline-<first 8 characters of the task id>.svg` in the work dir unless the task names another path; a link standing at that name is replaced by the file, not written through.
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
- For the machine owner, the web app's **Skills**, **Extensions**, and **Plugins** apps (opened from **Apps** in the right sidebar) each list what is added, search, add a found item after a security check, and delete an added one with the trash button of its row. These installations are machine-wide. When the check finds something for you to look at, the row shows the findings with **Add anyway** and **Cancel**. **Add anyway** adds what that review was about: an item that changed since, or in which a later check found something else, is checked again first.
- The **Skills** app adds a skill from the [skills.sh](https://skills.sh) registry to `~/.kiss/skills`:
  - Only a skill kept in a GitHub repository can be added, and one whose name the agent already has is refused.
  - A skill may hold at most 500 files, 5 MiB in one file, and 20 MiB in all, in folders at most 32 deep, and nothing but plain files (no links, no sparse files).
  - The skill is taken from the default branch of its repository. The repository archive may be at most 256 MiB, with 100,000 entries and 2 GiB unpacked, and a download may take 5 minutes.
  - A file name with a backslash, a colon, a control or invisible character, or bytes that are not UTF-8 is refused.
  - The model that reads the skill is the default model of the first configured provider. If it declines, a model of another family is asked and the skill needs your review. A request that the provider itself refuses on content policy is made once more on the refusal fallback model when that model can run (see [Provider errors and fallback](#provider-errors-and-fallback)), and a review that this brings back is no decline. `KISS_SKILL_JUDGE_MODEL` names the models to ask instead, separated by commas.
  - `KISS_SKILLS_REGISTRY_URL` and `KISS_SKILLS_ARCHIVE_URL` replace the addresses the registry (`https://skills.sh`) and the repository archives (`https://codeload.github.com`) are read from.
  - A skill of yours or of the project can be deleted; a skill that comes with Sorcar, an extension or a plugin cannot.
- The **Extensions** app adds a Gemini CLI extension (a repository with a `gemini-extension.json`) to `~/.kiss/extensions/<name>/`, and the **Plugins** app a Claude Code plugin to `~/.kiss/plugins/<name>/`:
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

#### Persistent memory

- **File-based memories**: Agents read and write plain Markdown pages with YAML frontmatter in the `general` memory under `memory_dir` (`~/.kiss/memories` by default). Inside a git checkout, Sorcar normally attaches that repository's domain memory shared across linked worktrees (shared writable checkouts have extra restrictions); outside git, it attaches the nearest enclosing plain folder indexed by `/git_extract_knowledge`, if any. Enabled by default (**Use persistent memory** in Settings, `use_memory` in `config.json`, or `KISS_USE_MEMORY`; projects can override it).
- **Task recall and tools**: On runs with memory enabled and available, Sorcar searches attached memories while preparing the main agent's prompt (after any pre-run classification), using the task text (or its first and last 2,000 characters when longer than 4,000). Under `# Memory pages relevant to this task`, it lists one-line page references (not page bodies): up to 5 non-generated hits, followed by up to 3 generated `writer: knowledge` hits under their own heading. During the run, the full toolset includes `memory_search`, `memory_pull`, `memory_read`, `memory_write`, `memory_list`, `memory_delete`, and `memory_refresh`.
- **Hybrid search index**: Each memory keeps an incremental SQLite index named after the embedding model (schema version 7; no SQLite extension required; deleting it loses no pages). Page embeddings are held in memory as 1-bit SimHash codes to shortlist candidates alongside an SQLite FTS5 (`porter unicode61`) keyword index and statement-level embeddings (stored as compact int8 or float16 vectors). For each search, up to 100 pages nearest by page embedding and up to 100 best by BM25 (or `k` when larger) are ranked by page and best-statement vector similarity combined with page and best-statement BM25 scores. If any candidate lacks current statement vectors, that memory ranks the search by page embedding alone; if attached memories return different ranking modes, Sorcar searches all of them again by page embedding alone. Before searching, each memory waits at most 10 seconds from the start of its sync for new or changed pages to be indexed (concurrent searches on the same index share one sync); a longer sync continues in the background while task recall, `memory_search`, and `memory_pull` search the pages already indexed and append a note naming the memories still being built.
- **Cross-encoder reranker (`memory_rerank` / `KISS_MEMORY_RERANK`)**: On by default for searches ranked with statements that return at least 2 merged hits: OpenRouter's `mongodb/rerank-3` cross-encoder reads the query alongside each of the top 30 hits (page title plus up to 4 nearest statements, or title and summary when statements or unchanged indexed text are unavailable) and combines those scores with first-stage scores before cutting to `k`. Requires `OPENROUTER_API_KEY`; without a key, or on an error or 4-second timeout, hits stay in first-stage order. Reranker calls are not charged to the task's budget, and generated-page recall skips reranking. Controlled by `memory_rerank` in `~/.kiss/config.json` (default `true`) and overridden per process by `KISS_MEMORY_RERANK` (`0`, `false`, `no`, or `off` disables it; any other non-empty value enables it). See [src/kiss/server/README.md](src/kiss/server/README.md) for full details.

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
- **App tools**: A task also reaches every connected app directly, through two tools whatever the number of apps:
  - `app_tool_search(query)` returns the definitions of the app tools a query names or describes (`"gmail unread messages"`); an empty query lists the connected apps, their accounts, and their tool names.
  - `app_tool_call(name, arguments)` runs one of them (`gmail__list_messages`; a tool of a named account is `slack_work__post_message`).
  - The apps are looked at on the first call, so a task that touches no app sends only the two definitions; a search that finds nothing checks the apps again first in case an account was signed in since. A tool runs only after its definition was returned to the agent calling it.
  - The pair is the `apps` tool group: runs with the full toolset have it, while `review`, `assistant`, and `WorkerSea` runs, as well as channel agents, do not. It exists in tasks the daemon runs; the one-shot `sorcar` command has no app tools.
  - Sign-in stays with the Connectors app and `run_agent(agent="<app>")`: no sign-in tool is among the app tools.
- **CLI entry points**: Each agent provides its own CLI entry point (`kiss-slack`, `kiss-gmail`, `kiss-whatsapp`, and others).
- **Multiple accounts**: Every connector supports multiple named accounts except iMessage (which uses the Mac's Messages app), WhatsApp (one bridge per machine paired with one phone), and the Govee smart-light helper `govee.py` (one API key). The default account is `default` (kept in the connector's usual folder); named accounts use 1 to 32 lowercase letters, digits, and `_` starting with a letter or digit, stored under `$KISS_HOME/third_party_agents/<connector>/accounts/<account>/` (Slack keeps `slack/<workspace>/`, and its workspace names are not held to that rule). Pick an account with `options={"workspace": "<account>"}` in `run_agent` or `--workspace <account>` on the CLI; `--list-workspaces` lists the connected accounts (Slack lists the workspaces that have a token file or a vault entry, each with the state of its token) and `--delete-workspace <account>` forgets that account's sign-in on this machine and leaves the account at the service in place (`default` is signed out and keeps its folder; a named account's folder and vault entry are deleted too, as are those of any Slack workspace, `default` included). Matrix and Nextcloud Talk also try to revoke at the server what a browser sign-in obtained (an OAuth session, a Login Flow app password).
- **Inbound gateways**: Gateway-capable channels also operate **inbound**:
  - Requesting a gateway in chat (for example, "an always-on Telegram gateway") sets up a recurring poll tick. It is scheduled as a command job that runs the channel's CLI (every 2 minutes by default), so a tick that finds no new message costs no tokens; a gateway becomes a prompt job only when you explicitly ask for one.
  - Each poll tick runs every new message as a Sorcar task with thread continuity, sender allow-lists, and an optional pairing handshake.

### Sign-in

- **On-demand connection**:
  - Every service agent carries `check_<service>_auth` and `authenticate_<service>` tools so a task can connect a service on the spot.
  - A search box over the tiles of the **Connectors** app (opened from **Apps** in the right sidebar; window title **Connectors (legacy)**) narrows them, as you type, to the connectors whose name holds the text, whatever its case; its **×** or Escape empties the box, and the app says **No connectors found** when no name matches. Clicking any service tile there opens an inline accounts window under that tile's row showing its connected accounts (Escape, its close button, or a second click on the tile closes it). **Add account** opens a name field (`default` is filled in while the default account is not connected) and starts a new chat to connect that account; for single-account connectors (iMessage, WhatsApp, or any connector on an older daemon), **Add account** connects `default` right away and the window explains why.
  - Each connected account has its own row. For the machine owner, **Use for tasks** (on a gateway-capable service) sets up an always-on gateway on one of that account's chats so messages sent there run as tasks on this machine and replies go back there; the row then shows "takes tasks from" that chat, the tile carries a badge, and **Stop channel** removes that account's gateway job while keeping its sign-in. The trash button asks **Delete** or **Cancel**: **Delete** stops that account's gateway jobs too and forgets its sign-in stored on this machine without touching the remote account.
- **OAuth flows**:
  - Gmail, Google Calendar, Docs, Drive, Sheets, and Chat sign in to Google directly (authorization code with PKCE and a loopback redirect) and call Google's APIs from your machine, with no broker in between. Each agent asks only for the scopes its tools need and keeps its own token: in the Muse vault on Linux (else in a file only you can read).
  - Google issues tokens only to an OAuth client of a Google Cloud project, and KISS ships no verified Google app, so the first Google sign-in needs a free client of type "Desktop app" that you own. With none configured, `authenticate_<service>()` opens Google's one-page client setup, where the agent creates the client and reads its ID and secret back in your Chrome or in the Browser tab, or you copy them. One client serves all six agents; `KISS_GOOGLE_CLIENT_ID` and `KISS_GOOGLE_CLIENT_SECRET` supply one from the environment when none is saved. A "Desktop app" client you downloaded for an earlier KISS version (`credentials.json` in a Google agent's folder) is taken over, so you are not asked to create another.
  - Google Chat, the sixth Google agent, has two conditions of Google's own: the Chat API serves Google Workspace accounts only, and sending or changing anything needs a Chat app configured in the client's Cloud project (reading does not). The agent can instead act as a Chat bot from a service-account key kept locally at `$KISS_HOME/third_party_agents/googlechat/service_account.json`.
  - GitHub, Microsoft Teams, Slack, and Discord use public OAuth apps with device-code or PKCE flows and no client secret. No KISS-owned app is registered for them yet, so the sign-in asks for the client ID of an app you registered, set in `KISS_<PROVIDER>_CLIENT_ID`.
- **Browser completion**:
  - A browser sign-in (OAuth or a QR code) opens in your own browser, where you are signed in already: your Chrome when the KISS Sorcar Bridge extension is connected there ("Drive my Chrome" in Settings), else your default browser, on the machine you sit at even when the task runs on a registered machine. In your Chrome the agent completes the page itself (it picks the account and presses Allow) and asks you only to enter a password or a code on the page; in your default browser it tells you what to press. When you watch KISS only from another device (a phone or a laptop through the tunnel), the agent gives you the link to open in that device's browser; a sign-in that has to end on the daemon's machine (a `localhost` redirect, a QR code file) is shown in the streamed Browser tab instead. In the Browser tab the agent completes the page in front of you, as it does in your Chrome: it takes over the tab the page opened in, asks you only to enter a password or a code in that tab, and closes the tab when the sign-in is done (a QR code stays yours to scan). That browser gets none of the agent's cookies, and the agent's own browser gets none of the session you signed in to. The agent never asks for your password in these flows, and no sign-in tool takes a 2FA code. With the browser tools on, the agent also opens any other sign-in or authorization page a task comes upon (a command-line tool's login link, a device-code page, a developer console) the same way, with its `open_in_user_browser` tool, rather than only handing you the link.
  - The other connectors take a credential as a tool argument: API-key services (Brave, Notion, Telegram, and others) open the provider's developer portal, where the agent creates the token and reads it back in your Chrome or in the Browser tab, or you copy it; Email and BlueBubbles take a password, IRC an optional server password, Nextcloud Talk an app password in place of its browser sign-in, and PostgreSQL a connection URI that carries one.
- **Linux credential isolation**:
  - For the machine owner on Linux, credentials for the 24 Muse-covered connectors (the six Google agents among them) are isolated by default behind a local auth daemon that starts on demand (managed with `python -m kiss.agents.third_party_agents.muse_auth status|grant|revoke|audit|stop`). Named accounts keep separate vault entries (`<service>-<account>`, such as `telegram-work`; a named Slack workspace's is `slack-<slug>-<hash>`, both parts made from its name) that inherit the connector's host allow-list and read/write policy.
  - The daemon swaps opaque surrogate tokens for real tokens at the network edge and enforces an allow/deny/ask policy with an audit log.
  - Set `KISS_MUSE_AUTH=0` to opt out.

## Models Supported

KISS Sorcar ships a catalog of **1308 models** across **7 provider categories**:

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
  - Gemini (`gemini-*`, including the Gemini flash and `gemini-4-argon` families): `-low`, `-medium`, `-high`, and `-xhigh` on the models that accept it (`gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-helium`, and `gemini-helium`)
  - OpenRouter-listed non-OpenAI ladders (levels read from OpenRouter's model listing rather than probed): DeepSeek V4.1 Flash (`openrouter/deepseek/deepseek-v4.1-flash*`: `-low`, `-high`, `-max`), Meta Muse Ember (`openrouter/meta/muse-ember*`: `-low`, `-medium`, `-high`, `-xhigh`, `-max`), and Tencent Hy4.1 Flash (`openrouter/tencent/hy4.1-flash*`: `-high`)
- **Alias behavior**:
  - Each alias sets `alias_of` to its base model, keeps the same prices and context length, and pins a `thinking` level.
  - The level suffix is stripped before calling the provider.
  - Any Claude generation 5 or newer model name ending in `-low`, `-medium`, `-high`, `-xhigh`, or `-max` (across direct `claude-*`, `cc/`, `openrouter/anthropic/`, and `bedrock/` Claude routes) is treated as that effort level with the suffix stripped before calling the provider even if the model or alias is not yet in `MODEL_INFO.json` (unless that exact name is registered as a custom model ID of its own in `MY_MODELS.json`). Older Claude generations (below 5) still rely on catalog entries.
  - An unlisted effort alias of a Bedrock profile registered in `MY_MODELS.json` with no entry of its own takes its prices and context length from that profile's entry rather than the underlying `claude-*` or `gpt-*` catalog rate (when the profile uses a custom endpoint, only suffixes routed to that endpoint use its entry); a listed alias retains its catalog data, and an explicit priced alias entry in `MY_MODELS.json` takes precedence. For an effort alias not listed in the catalog, an unpriced `MY_MODELS.json` entry that names both an `endpoint` and `alias_of` takes the prices and context length of that target's priced `MY_MODELS.json` entry on the same endpoint (without its `thinking` level or `openrouter_fallback`); any other unpriced `MY_MODELS.json` alias entry does not inherit the profile's prices and instead falls back to any matching catalog rate (with Bedrock's regional multiplier for Bedrock IDs), and the daemon refuses an unlisted alias before any call is sent when no usable pricing can be resolved.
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

A request or turn is billed in one of two ways: a call whose model adapter returns a cost (the charge an `openrouter/*` or OpenRouter decisions response reports — including upstream inference cost on BYOK requests — and the price of a `cc/*` or `codex/*` turn an API key paid for) is billed that amount, and every other call is priced from the catalog and scaled by the tier its response reports (including OpenAI and Gemini service tiers, Anthropic fast mode and US inference geo, Bedrock regional/GovCloud multipliers, unbilled Anthropic refusals, and provider-routed deprecations such as `gemini-2.5-pro` and `gemini-2.5-flash`). An OpenRouter call whose stream ends before it reports usage (after a Stop, a stall, or a lost connection) has its cost and token counts read from OpenRouter's generation record in the background a few seconds later (tried up to five times over about a minute) and added to the task under the model the stream ran on, even after a Stop has ended the run; if the record cannot be read, the call is not billed. For direct `gemini-*` models, `service_tier` in `model_config` selects Standard, Flex, or Priority, and each call is billed at the tier its reply reports (`x-gemini-service-tier` on unary replies, or `usageMetadata.serviceTier` from the streamed body or SDK usage metadata, falling back to `model_config["service_tier"]` only when the reply reports none), so a Priority request served as Standard bills at Standard rates: Priority scales token rates by 1.8x and Flex by 0.5x. Google-routed deprecated IDs (`gemini-2.5-pro` to `gemini-3.8-flash`, `gemini-2.5-flash` to `gemini-3.5-flash-lite`, and their thinking aliases) follow the serving model's tier rules; for all other `gemini-2.5-*`, `gemini-3-*`, and `gemini-3.1-pro*` models, cached input stays at Standard under Flex, while `gemini-3.5-flash-lite` uses its own Flex ($0.02 vs. $0.03 per 1M) and Priority ($0.05 per 1M) cached-input rates.

- **Prompt-cache levers (`KISS_CACHE_LEVERS`)**: Seven named levers control prompt-cache placement, keep-alive pings, lifetime, bulk stubbing, summary generation, and the compaction floor (comma-separated allowlist of enabled lever names; `all`/`1`/`on`/`true`/`yes` enables every lever; `none` disables all of them to restore pre-lever requests). By default, `order` (keeps per-task prompt fields after shared system blocks and moves `AGENTS.md` into its own cached shared block), `prefix` (sends explicit prefix breakpoints for Claude via OpenRouter and GPT-5.6+ on OpenAI/OpenRouter/Bedrock, and `prompt_cache_key` for DeepSeek/Grok/Kimi/GLM via OpenRouter), `pings` (sends keep-alive pings every 240 seconds during long tool calls to refresh the 5-minute TTL for Claude via OpenRouter, matching the Anthropic route; a ping of a streamed step is streamed too, since OpenRouter only reuses the cached conversation for a request sent the same way), and `payback` (once the context reaches half the hand-off limit, the share of the context that a compaction must remove is capped at 35%, so long sessions compact more often and hand off to a new session less often) are **on**; `ttl` (long-lived shared-prefix cache: 1 h for Claude on the Anthropic API, Bedrock Claude 4.5+ excluding Sonnet 4.5, and API-billed Claude Code CLI, or 12 h for GPT-5.6+ on `api.openai.com` when `prefix` is also enabled, reported as `cache_write_long`), `stub` (bulk tool-output clearing on Bedrock/OpenRouter Claude and GPT-5.6+), and `summary` (writes the 10-step progress summary via a cheaper same-family small model from a step digest instead of a task-model turn; Gemini runs and models without a cheaper same-family small model keep their own `summary` tool) are **off** by default. See [src/kiss/server/README.md](src/kiss/server/README.md) for the exact route and configuration details.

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

