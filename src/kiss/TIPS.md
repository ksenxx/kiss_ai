# Tip

## Update button in the settings

If the Update button in settings fails, run the full installation command again.  It will not delete your history.

```
curl -fsSL https://raw.githubusercontent.com/ksenxx/kiss_ai/main/scripts/install.sh | bash
```

If you have `Claude Code` or `Codex` subscription and if they are already authenticated, you will see `cc/*` or `codex/*` models in the model picker.  You can use them to get started quickly without API keys, but API keys with the `bestrouter` model are highly recommended for serious work. For simplicity, you should get an `openrouter` API key and select `ksrouter` in the model picker. 

For **enterprise and team support**, please contact [kisssorcar@gmail.com](kisssorcar@gmail.com). 

# Tip

## For the best experience, install the {{PRODUCT_NAME}} Chrome Extension

```
In Chrome on the computer that runs KISS Sorcar, open chrome://extensions, turn on Developer mode, click "Load unpacked" and select the folder ~/{{CHROME_EXTENSION_DIR}}. It is listed there as "KISS Sorcar Bridge". Leave Developer mode on: without it Chrome switches the extension off.

```

# Tip

## Prompt {{PRODUCT_NAME}} like the Developer of {{PRODUCT_NAME}}

**Always write precise less than 10 sentence prompts.** Long prompts confuse models. **Do not plan ahead of time.** Let {{PRODUCT_NAME}} plan dynamically, which is always better than AI-written static plans. The waterfall model doesn't work well in contemporary times.

**You should not use generic skills for debugging, code review, etc.** Frontier models have been trained on those skills.


# Tip

{{PRODUCT_NAME}} supports commands prefixed with `/`. Type `/` in the chat textbox to see all available commands. To build your own command say `/xyz`, write a Sorcar Extension Agent (or a SEA) in a folder `/path/to/seas` and append the folder to the file `~/{{HOME_DIR}}/SEAS.md`.  Coammnd `/xyz` will then be availble to {{PRODUCT_NAME}} UI.  More information on Sorcar Extension Agents (SEAs) can be found at [https://github.com/ksenxx/kiss_ai/blob/main/README.md](https://github.com/ksenxx/kiss_ai/blob/main/README.md).

Use 
`/xyz help` 
to learn about what the command does.

# Tip

You can ask a question about the current task or the last task by prefixing the question with the command **`/ask`**

```
/ask what is your status? 
```

# Tip

## Model routing with `/autorouter` and `/bestrouter`

### For your best work use, /bestrouter. Requirements:
 - ANTHROPIC_API_KEY, OPENAI_API_KEY, and GEMINI_API_KEY, or
 - OPENROUTER_API_KEY

`autorouter` and `bestrouter` are two bundled model router that decide which model runs your task. Each can be used in three ways:

1. **As a model.** Open the model picker and select `autorouter` or `bestrouter` in place of a model name. Every task you send from that tab then runs through the chosen router, so you never have to prefix your prompts.
2. **As a command.** Prefix a single task: `/autorouter add a --json flag to the export command and cover it with tests`. Run `/autorouter help` or `/bestrouter help` to print what each does.
3. **From a running agent or a Python script.** `run_agent(agent="autorouter", task="...")` or `run_agent(agent="bestrouter", task="...")`.

**What `autorouter` does.** Frontier models cost 40 to 100 times more per token than small models, while most agent tokens go to exploration, file reads, test output, and mechanical edits that a small model handles as well. `autorouter` splits the task into units of work that each have a mechanical acceptance check, classifies every unit into a `small`, `medium`, or `frontier` tier with the cheap non-generative `decide` tool, dispatches each unit to the cheapest model of that tier that your installation can run, verifies the result through the acceptance check, and escalates one tier up on a verified failure. Its objective is cost per accepted task, not cost per token. Every routing decision is appended to the ledger `~/{{HOME_DIR}}/MODEL_DECISIONS.md`, and `/rsi7d all` refreshes the router's per-model cost, speed, and reliability evidence from your own task history into `~/{{HOME_DIR}}/AUTOROUTER.md`, which the router reads on every run.

**What `bestrouter` does.** It answers simple questions and queries on `claude-opus-5-5-medium`, writes the documents, reports and results a human reads (the final summary included) on `gemini-4-neon-high`, and runs every other task, including software development, on `claude-fable-5-2-xhigh`, then dispatches `gpt-6-astra-high` through a non-blocking `run_agent` for a read-only review and debugging pass over that work, on at most 75% of the task budget. Use it when quality matters more than cost; it needs `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `GEMINI_API_KEY`, or `OPENROUTER_API_KEY`, set in Settings.


# Tip

## Sorcar Extension Agents (SEAs)

A **Sorcar Extension Agent (SEA)** is a Python file that defines one `BaseSea` subclass, a complete custom agent: its methods (`settings`, `prompt`, `system_prompt`, `tools` and the two call hooks) compute the run's settings, task prompt, system prompt, model, budget, tools, and safety hooks. Pass the file's path as `sea_path` to `sorcar.run()` and the daemon executes it on every run. All third-party agents, such as the Slack and Gmail agents, are implemented in {{PRODUCT_NAME}} as SEAs. See the "Sorcar Extension Agents (SEAs)" section in `README.md` for a full example, and the detailed SEA guide at <https://github.com/ksenxx/kiss_ai/blob/main/src/kiss/server/README.md>.

# Tip

**Recursive self improvement (RSI)** of a SEA is enabled based on past trajectories of the SEA.  Run `/rsi7d <SEA_NAME> [<SEA_NAME> ...]` to self improve those SEAs from their trajectories of the last 7 days, `/rsi7d all` for every indexed SEA, or `/rsi7d --seas-dir <folder> [<SEA_NAME> ...]` for the SEAs of your own folder (one listed in `~/{{HOME_DIR}}/SEAS.md`, for instance): the tools mine and patch only the SEAs in that scope.  Free-form instructions may follow the scope.  `/rsi7d all` also covers KISS Sorcar itself (its system prompt `src/kiss/SYSTEM.md`, your `~/{{HOME_DIR}}/AGENTS.md`, and its code): changes to Sorcar itself are made only after it asks you for permission in the chat, unless your task text already grants it, e.g. `/rsi7d all, you may modify KISS Sorcar itself without asking`.

# Tip

Run `/git_extract_knowledge <repo-name>` to create a memory/context based on the 
repository <rep-name>.  While running a task, {{PRODUCT_NAME}} can quickly lookup 
the memory about the repository to perform complex tasks on the repository or to
quickly answer questions about the repository.

# Tip

## set_model and Steering-on-the-Fly

You can **instantaneously inject a user message** into a running agent and make the agent take the message into account in the rest of its execution.

Moreover, while an agent is running, you can ask it to **dynamically change its model** for the rest of the agent's execution.

These are unique features of {{PRODUCT_NAME}}. These two **IPs (intellectual properties)** make {{PRODUCT_NAME}} super powerful for multi-model reasoning and dynamic steering of tasks running for hours to days. You can describe model-routing intelligence in a few sentences.

# Tip

## You Can Now Have Voice Chat with {{PRODUCT_NAME}}

If you have an **OPENAI_API_KEY**, with the __Hey Sorcar__ wake word, {{PRODUCT_NAME}} starts behaving like a super-intelligent **Alexa**.

```
Speak 'Hey Sorcar', your task ...
```

Turn on **Voice trigger** in the **…** menu below the chat input box. Once listening, speak 'Hey Sorcar' followed by your task, and {{PRODUCT_NAME}} will automatically run the task and tell you the results using its own voice. Every spoken task runs in one dedicated voice chat, whichever chat you have open, so it never lands in the middle of your other work. The voice interface distinguishes among different speakers. To dictate directly at the cursor without a wake word, click the **mic** button below the chat input box instead.

While a spoken task is running, you can also steer it and ask for its status using voice.

# Tip

## To Use the {{PRODUCT_NAME}} Remote Web/Mobile App

Go to the Settings panel and open **Access my machine from the Internet**. Sign in with Google or Okta there; nothing is published until you do. Then pick a tunneling mode (the free Cloudflare tunnel is the default; the others are a Cloudflare tunnel of your own, Tailscale Funnel and the KISS tunnel server) and copy the URL shown. With the free Cloudflare tunnel, this URL contains a message showing the latest cloudflared URL where you can find the {{PRODUCT_NAME}} web app; with any other tunneling mode it is the web app's own address. Send the URL to your mobile device: you can SMS, Slack, or email it. View or set the remote password in the same subpanel.

Open the URL in a browser on the mobile device and sign in with the same Google or Okta account, or enter your remote password. You will see the same chat interface as on your desktop.

On a phone the four desktop panes are four screens: swipe left or right to move between your chats, the chat, the open file, and the Task Info panel. The file screen is skipped while no file is open.

# Tip

## To Run Tasks from Python Scripts

Any Python process can launch a task on the running {{PRODUCT_NAME}} daemon and block until it finishes:

```python
from kiss.server import sorcar

result = sorcar.run("Summarize README.md", work_dir="/path/to/repo")
print(result.text, result.success, result.cost)

# Continue the same chat with the prior task as context:
sorcar.run("Now fix the typos you found", chat_id=result.chat_id)
```

Extra tools come from a Sorcar Extension Agent: pass `sea_path="/path/to/my_agent.py"`, a Python file whose `BaseSea` subclass defines `tools(self, tools)` returning `tools + [the extra tool functions]`.

# Tip

## To Run {{PRODUCT_NAME}} in a Docker Container

Just run:

```bash
sorcar-docker
```

It runs {{PRODUCT_NAME}} in a Docker container and serves the web app at `https://localhost:8787` on the host machine (the certificate is self-signed; accept it once or install `/ca.crt`). The web app password is printed in `docker logs`, or set `KISS_WEB_PASSWORD` before running it.

# Tip

## AI Discovery and Auto Research

All you need to do is use a variant of the following prompt with {{PRODUCT_NAME}} (the `/discover` command runs the AI discovery loop):

```
/discover Can you AI discover the lightest and fastest AI model that will give >95% accuracy and recall on the data at \<</path/to/data>> at the cost of $0.25 per query?  Use 'modal' CLI to train your models on GPUs and evaluate if needed. Your total budget for Modal.com is $1,000. Experiment with a smaller data subset and fewer model parameters to run experiments quickly, then extrapolate. Do not STOP until you reach the goals. Create a detailed report.
```

# Tip

## AI Optimization of Software and AI Systems

All you need to do is use a variant of the following prompt with {{PRODUCT_NAME}} (the `/discover` command runs the AI discovery loop):

```
/discover Can you run the command \<<command>> in the background and monitor its output in real time to optimize the code at \<<folder_name_or_url>> for the following metrics: \<<speed, accuracy, recall, cost>>. Then use AI discovery to optimize.  You may add diagnostic code that prints metrics, such as running time, at a finer granularity.  Don't forget to remove the diagnostic code after optimization is complete. You MUST NOT STOP until the metrics achieve the following values: \<<give_concrete_values_for_metrics>>. Create a report.
```

# Tip

## Useful Promptlets

Choose **"Inject promptlet"** from the **…** menu below the chat input textbox to insert a useful promptlet into your prompt.

# Tip

## Settings

Click the Settings button (the gear icon) at the bottom of the right sidebar, to the left of the Terminal button. Use the Settings interface to get the URL for the remote web/mobile app, set the budget limit per task, set the working directory, and set various API keys and a custom model endpoint.
