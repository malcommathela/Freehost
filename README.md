# FreeHost

<p align="center"><img src="docs/assets/logo.png" alt="FreeHost logo" width="420"></p>

Local-first orchestration for using remote GPU runtimes as an AI backend.

FreeHost turns a Google Colab GPU into an OpenAI-compatible and Anthropic-compatible
endpoint on your own machine. It handles the GPU runtime lifecycle, the secure data
path, and the protocol translation. The external agent harness (OpenCode, Claude
Code, any OpenAI client) stays unchanged and runs its own agent loop and tools.

**Status: end-to-end proof.** A real `Qwen/Qwen2.5-3B-Instruct` (the default model;
the lighter 1.5B is also measured below) running on a Colab T4 streams tokens
through the local API, and OpenCode and
Claude Code both complete real tool-executing turns against it. See
[Verified against a real runtime](#verified-against-a-real-runtime) and the
[compatibility matrix](#compatibility-matrix) for exact versions and limits.

<p align="center"><img src="assets/screenshots/opencode-desktop.png" alt="Native OpenCode Desktop on Windows running a session against the WSL-hosted FreeHost Qwen2.5-3B model: the shell tool executed echo freehost-gui-tool-ok and the model reported the output" width="860"></p>

The screenshot above is the native Windows OpenCode Desktop app driving a real
session against the WSL2-hosted FreeHost backend (mirrored networking,
`Qwen/Qwen2.5-3B-Instruct` FP16 on a Colab T4): the model called the shell tool,
the tool executed, and the exact output came back. See
[the validated desktop workflow](#native-opencode-desktop-on-windows-freehost-in-wsl2)
below for setup and the exact evidence/limits.

## Product boundary

FreeHost is a model backend and compute-orchestration layer for existing AI
harnesses. It is not a harness, IDE, chat UI, or replacement for OpenCode, Claude
Code, or any other client.

The harness keeps its agent loop, tools, approvals, filesystem and terminal access,
and user experience. FreeHost provides the local API, runtime selection, Colab
lifecycle, the secure data path, streaming, and protocol translation. See
[docs/harness-compatibility.md](docs/harness-compatibility.md) for what was tested
and what "supported" means here.

## How it works

<p align="center"><img src="docs/assets/system-architecture.png" alt="FreeHost system architecture: AI harnesses talk HTTP on 127.0.0.1 to the local FreeHost API, which orchestrates a Google Colab GPU VM over an SSH-over-WebSocket loopback tunnel; the remote agent serves model weights downloaded from Hugging Face on the VM" width="860"></p>

Two independent security planes:

1. **Control plane** — the official `google-colab-cli` owns Google OAuth, session
   creation, and the WebSocket-backed SSH proxy. Its credentials never reach the
   local API or the remote agent.
2. **Inference data plane** — FreeHost mints a random bearer token
   (`secrets.token_urlsafe(32)`), uploads it to the VM in a mode-600 env file, and
   requires it on every remote request. The remote agent binds `127.0.0.1` only, so
   the token is not reachable without the tunnel.

The local API always binds loopback. There is no public endpoint, tunnel, or
unauthenticated route.

## Requirements

- WSL2 (Ubuntu) or Linux/macOS. The Colab CLI does not support native Windows.
- [uv](https://docs.astral.sh/uv/) or any Python 3.10+ environment.
- A Google account with Colab GPU access.
- An ed25519 SSH key (`ssh-keygen -t ed25519`). The Colab embedded sshd rejects
  RSA keys.

## Colab restrictions and runtime availability

FreeHost's remote workflow is SSH-backed: it runs the inference agent inside a
managed Colab runtime and reaches it over an SSH-over-WebSocket loopback tunnel.
That places the workflow under Google's
[Colab FAQ](https://research.google.com/colaboratory/faq.html) and
[Colab Additional Terms of Service](https://research.google.com/colaboratory/tos_v6.html),
including their restricted-activity and resource-limit policies. FreeHost does
not bypass Colab policies; you are responsible for using Colab within them.

What to expect, per Google's documentation:

- **Free runtimes without a positive compute-unit balance may be terminated at
  any time without warning.** The FAQ lists "remote control such as SSH shells,
  remote desktops" among the activities disallowed from managed Colab runtimes
  running free of charge without a positive balance, precisely because Colab
  prioritizes users actively programming in a notebook. A free-tier SSH session
  can therefore disappear without notice, mid-request or between requests.
- **Paid plans remove those specific restrictions only while a positive
  compute-unit balance is maintained.** Google says purchasing a paid plan and
  keeping a positive balance removes the free-tier restrictions above. For
  sustained SSH-backed use that is the recommended setup — but a paid plan is
  **not** a guarantee of uninterrupted operation: when a paid balance is
  exhausted, the free-tier policies and restrictions apply again until it is
  topped up.
- **Resources are dynamic, even on paid plans.** Colab does not publish fixed
  limits: usage limits fluctuate, and GPU types, idle timeouts, maximum VM
  lifetime, and memory profiles vary over time and by availability. Token
  streams are incremental for a model that is actually loaded; an allocated
  runtime may still be reclaimed, idle out, or end at its maximum lifetime.
  Guaranteed resources without Colab-enforced limitations are only offered via
  GCP Marketplace / Colab Enterprise or your own compute (see the FAQ).

When a runtime disappears, expect the in-flight request to fail with an
interrupted-generation `502` rather than a completed answer (see
[Runtime states and recovery](#runtime-states-and-recovery)), the tunnel to drop, and
the model weights cached on that VM to be gone — a fresh runtime re-downloads them.
Your local FreeHost config, API key, and harness files are unaffected. FreeHost
first attempts bounded in-process recovery (tunnel restart, agent relaunch,
session reprovision); if that is exhausted, restart with `freehost start` (or let
the prompt-triggered `ensure-ready` hook run) to provision a new session. The
original prompt is not silently replayed into a completed answer.

## Install

```bash
uv tool install google-colab-cli
colab sessions        # interactive OAuth; approve in a browser
```

The CLI stores the OAuth token in the system keyring. On a headless WSL install
with no Secret Service, point `keyring` at its plaintext file backend instead of
failing:

```bash
mkdir -p ~/.config/python_keyring
printf '[backend]\ndefault-keyring=keyrings.alt.file.PlaintextKeyring\n' \
  > ~/.config/python_keyring/keyringrc.cfg
uv pip install --python ~/.local/share/uv/tools/google-colab-cli/bin/python keyrings.alt
```

This stores the token in `~/.local/share/python_keyring/keyring_pass.cfg` with
owner-only permissions. Treat that file as a credential.

Then install FreeHost:

```bash
git clone https://github.com/malcommathela/Freehost.git
cd Freehost
uv venv ~/.venvs/freehost
source ~/.venvs/freehost/bin/activate
uv pip install -e .
```

That is the complete install for ordinary users. Contributors who want the test
suite instead run `uv pip install -e ".[dev]"` from the same checkout (see
[CONTRIBUTING.md](CONTRIBUTING.md)).

On a stock WSL2 Ubuntu, `python -m venv` can fail because `ensurepip` is not
installed; the `uv` route above avoids that. If you prefer the standard
library, install the `python3-venv` package first (`sudo apt install
python3-venv`), then `python -m venv ~/.venvs/freehost` works as expected.

Keep that virtual environment active for the commands below, so `freehost`,
`pytest`, and `python scripts/measure_stream.py` all resolve to the installed
environment. If you prefer not to activate it, call the executables directly, for
example `~/.venvs/freehost/bin/freehost serve`.

## Quick start

```bash
export FREEHOST_RUNTIME=colab
export FREEHOST_COLAB_BIN="$HOME/.local/bin/colab"
freehost serve
```

Provisioning runs in the background so the API answers immediately:

```bash
curl http://127.0.0.1:8787/health
# {"status":"starting","runtime":"colab",...}

# when status becomes "ready":
curl http://127.0.0.1:8787/v1/models

curl -N http://127.0.0.1:8787/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-3b-instruct",
       "messages":[{"role":"user","content":"hello"}],
       "stream":true}'
```

`freehost status` reports the local API, lifecycle phase, model/precision, remote
hardware (GPU/VRAM/RAM/disk when known), tunnel and remote-agent health, cache
usage, recovery state, and a safe error category; `--json` prints the same data
machine-readably. `freehost down` stops the managed session.

### Runtime states and recovery

The local API stays responsive (`/health` included) while the Colab runtime is
provisioning or recovering. Internally the runtime moves through explicit phases:
`starting → provisioning → launching_agent → tunneling → resolving →
downloading → loading → ready`, with `recovering`, `degraded`, `failed`, and
`stopped` for failure paths. `freehost status` (or `/health`) shows the current
phase, elapsed times, and the last safe failure category — one of `tunnel`,
`agent`, `runtime_lost`, `model_load`, `gpu_oom`, `gpu_unavailable`, `auth`,
`quota`, `timeout`, `transient`, or `permanent`. Fields the runtime cannot verify
(for example RAM before the first hardware probe) are reported as unknown rather
than guessed.

If the remote health check fails mid-session (tunnel drop, remote-agent death,
Colab runtime loss, GPU disappearance), concurrent requests share **one** bounded
recovery operation — never duplicate sessions, tunnels, or agents:

1. Restart the SSH tunnel and wait for the remote agent.
2. Relaunch the remote agent, then restart the tunnel.
3. Reprovision the Colab session from scratch.

The attempt budget and backoff are bounded (`FREEHOST_RECOVERY_ATTEMPTS`,
default `3`; `FREEHOST_RECOVERY_BACKOFF_SECONDS`, default `1.0`, doubling up to
8 s). Permanent failures (authentication, quota, GPU unavailable/OOM, model-load
errors) are not retried indefinitely; recovery stops and reports the category.
Cancelling one client request never cancels the shared startup/recovery for
others.

A generation interrupted by runtime loss is **not** silently replayed or
duplicated, and partial output is never presented as a completed answer: both
APIs return an actionable interrupted error (`502`, or an SSE `error` event
mid-stream) telling the harness/user to retry the request. The original prompt
is not resent automatically.

### Automatic prompt-triggered startup

You do not have to start FreeHost yourself before prompting. `freehost setup` /
`freehost configure` install a small startup hook into each harness (below); the
first prompt to a FreeHost model then runs the shared `freehost ensure-ready`
command, which probes the configured loopback endpoint, verifies the responder
really is FreeHost (and accepts the configured API key), launches a detached
`freehost serve` child inside WSL2/Linux if nothing is listening, and waits —
with progress shown by the harness — until `/health` reports the configured
model ready. The original prompt then proceeds exactly once. Later prompts find
the server already ready and do not re-provision anything. FreeHost is never
auto-stopped after a prompt, and no OS service or supervisor runs permanently.

Independently of any hook, the local API itself now waits for in-flight
provisioning: if a request arrives while Colab/model startup is still running,
it waits for that shared startup to finish (concurrent requests share one
provisioning operation; cancelling one request does not cancel startup for the
others) instead of failing with a temporary `503`. `/health` stays responsive
throughout and reports `starting`/`degraded`/`error` accurately.

`freehost ensure-ready` options: `--timeout` seconds (default 900, or
`FREEHOST_ENSURE_READY_TIMEOUT`), `--host`, `--port`, `--model-id`. It exits
nonzero on authentication failure, a non-FreeHost service on the port, startup
failure, or timeout, and never prints API keys, Colab credentials, or tokens.
Detached server logs go to `~/.config/freehost/server.log`.

- **OpenCode (CLI 1.x and Desktop 2.x):** setup installs a plugin into
  `<opencode-config-dir>/plugins/` matching the detected config version
  (`freehost.js` for V1 configs — a provider-scoped `chat.message` hook keyed on
  `providerID == "freehost"`; `freehost-v2.js` for V2 configs — a `context` hook
  keyed on `model.providerID == "freehost"`). Other providers and auxiliary
  title/compaction requests never trigger a start. On native Windows the plugin
  runs the command inside WSL via `wsl.exe -d <distro>` (distro auto-discovered,
  preferring Ubuntu; override with `FREEHOST_WSL_DISTRO`, binary with
  `FREEHOST_BIN`). Inside WSL it looks for `freehost` on PATH, then
  `~/.venvs/freehost/bin/freehost`, then `~/.local/bin/freehost`.
- **Claude Code:** setup adds a `UserPromptSubmit` hook (960 s timeout) running
  `freehost ensure-ready --claude-hook`. That mode is a no-op unless
  `ANTHROPIC_BASE_URL` points at the configured FreeHost loopback endpoint, so
  ordinary Claude sessions never start FreeHost. On failure the hook blocks the
  prompt with an explanation and Claude preserves it for retry.
- **Codex:** not supported for prompt-triggered startup. Codex hooks expose
  only a model slug — no provider or base-URL identity — and its
  `PreModelRequest` hook cannot block a request, so FreeHost cannot tell a
  Codex prompt is using FreeHost without guessing from model names. Start
  FreeHost manually (`freehost ensure-ready`) for Codex.

Disable any adapter with `freehost setup --no-opencode-startup-plugin
--no-claude-startup-hook` (or `freehost configure opencode --no-startup-plugin` /
`freehost configure claude --no-startup-hook`); the disable flags also remove a
previously installed plugin/hook. To uninstall manually, delete
`<opencode-config-dir>/plugins/freehost*.js` and remove the `UserPromptSubmit`
hook entry from `~/.claude/settings.json`.

If a first prompt fails, the harness shows the reason and the prompt is not
sent (resubmit after fixing). Usual causes: Colab authentication expired or GPU
quota unavailable (run `colab sessions` / `freehost doctor`), an API-key
mismatch between harness config and server (re-run `freehost setup`), a
non-FreeHost service already on the configured port (ensure-ready refuses to
start on top of it), or a cold start exceeding
`FREEHOST_ENSURE_READY_TIMEOUT`. Server output is in
`~/.config/freehost/server.log` (in WSL for the Windows-desktop setup). Colab
free-tier availability/quota still applies to every cold start.

Measure streaming and see remote-side timings:

```bash
python scripts/measure_stream.py
```

## Consumer quick start

After installing (above) from an activated virtual environment:

```bash
freehost doctor   # checks Python, Colab CLI + auth, ssh, key, loopback
freehost setup    # choose a verified model; writes a local API key (0600) and harness config, with backups
freehost models   # list supported models and their limits
export FREEHOST_MODEL_ID=qwen2.5-3b-instruct   # the default setup selects; swap in qwen2.5-1.5b-instruct for the lightweight opt-in
freehost start    # start the local API (auto-loads the API key) and provision Colab in the background
```

`freehost setup` merges config instead of overwriting: OpenCode keeps unrelated
settings (previous file saved as `opencode.jsonc.freehost.bak`), Claude Code
settings merge into the `env` block of `~/.claude/settings.json`. It is safe to
re-run. The API key is stored at `~/.config/freehost/api-key` and never printed;
harness requests must present it (`freehost start` loads it automatically).
To stop everything: `freehost stop` (alias `down`) stops the server-side
session handling via the CLI, and Ctrl-C/`freehost down` releases the Colab
session; restore a harness config from its `.freehost.bak` file to uninstall.

OpenCode configuration location and format:

- The global config is `~/.config/opencode/opencode.jsonc` on Linux, macOS and
  Windows (`%USERPROFILE%\.config\opencode` on Windows); if `XDG_CONFIG_HOME`
  is set for the OpenCode process, it is `$XDG_CONFIG_HOME/opencode` instead.
  The desktop app and CLI read the same global config directory their own
  process sees — an environment variable set only inside WSL is **not** visible
  to a desktop app launched from Windows.
- A missing or empty config gets the current V2 `providers` schema. An existing
  V1-shaped config (`provider`) keeps its shape so older OpenCode 1.x CLI
  installs sharing the same file keep working (OpenCode 2 also reads V1
  configs); pass `--opencode-version 2` (setup) / `--version 2` (configure) to
  write V2 into such a file, or `--opencode-version 1` / `--version 1` to force
  the legacy shape on a fresh config. When both shapes are present, the new
  `providers` entry wins and the legacy entry is left in place.
- The provider lists every supported model ID (see
  [Supported models](#supported-models)) with the profile's context/output
  limits and `tools: true`. The server serves one model per process, so select
  the model FreeHost is actually running (e.g. `FREEHOST_MODEL_ID`).

API-key delivery across the WSL/Windows boundary: the generated config never
contains the key and never references a WSL-only environment variable. Setup
writes the key to a sibling file, `freehost-api-key`, inside the OpenCode
config directory it writes, and the provider setting is
`"apiKey": "{file:freehost-api-key}"` — OpenCode substitutes the file's
contents (resolved relative to the config file) when the desktop/CLI process
loads the config. The key value is never printed or logged. Keep that file
with the config; deleting it breaks authentication until setup is re-run.

#### OpenCode inside WSL/Linux

OpenCode running inside WSL requires `--opencode-target linux` (or an explicit
`--opencode-config-dir`); with no flags inside WSL, setup targets the native
Windows desktop config instead (see next section). The linux target writes the
WSL/Linux config directory (`$XDG_CONFIG_HOME/opencode` or
`~/.config/opencode`), matching the CLI there:

```bash
freehost setup --opencode-target linux
# or explicitly:
freehost setup --opencode-config-dir ~/.config/opencode
```

#### Native OpenCode Desktop on Windows, FreeHost in WSL2

Run setup from WSL without `--opencode-config-dir`: auto-detection finds the
Windows user profile whose `.config/opencode` the desktop app uses (honouring
the Windows `XDG_CONFIG_HOME` when set, then the single profile that already
has an OpenCode config, then the Windows username). If several user profiles
exist and the choice is ambiguous, setup refuses and asks for the explicit
path instead of guessing:

```bash
freehost setup   # in WSL: auto-detects the Windows desktop config dir
# explicit form, if auto-detection cannot decide:
freehost setup --opencode-config-dir /mnt/c/Users/<you>/.config/opencode
# Windows-style paths are accepted too:
freehost setup --opencode-config-dir 'C:\Users\<you>\.config\opencode'
```

Verify WSL-to-Windows loopback forwarding before launching the app: FreeHost
binds `127.0.0.1` only, and in both supported WSL2 networking modes a Windows
app reaching `127.0.0.1:<port>` reaches the WSL-bound server — NAT mode forwards
localhost connections to WSL2, and mirrored mode shares the host loopback
interface. Use `127.0.0.1`, not `localhost`, in the provider URL: mirrored mode
does not forward the IPv6 `::1` loopback, and `localhost` may resolve to `::1`
first. From PowerShell:

```powershell
curl.exe http://127.0.0.1:8787/health
```

Do not bind FreeHost to `0.0.0.0` to work around forwarding problems; if the
probe fails, check the WSL networking mode/firewall rules instead.

<p align="center"><img src="assets/screenshots/opencode-desktop-session.png" alt="OpenCode Desktop session where the FreeHost Qwen2.5-3B model used the write tool to create greeting.txt in the workspace and confirmed its contents" width="860"></p>

Validated desktop workflow (2026-12-13, OpenCode Desktop 2.5.1, WSL2 mirrored
networking, Qwen2.5-3B FP16 on Colab T4):

- `freehost setup` from WSL auto-discovered the Windows config directory and
  wrote the FreeHost provider with a `{file:freehost-api-key}` reference; the
  key file sits beside `opencode.jsonc` and is never printed.
- The desktop model picker listed the FreeHost models (`32K context, Text,
  Tools`); Qwen2.5-3B was selected in the picker.
- Real prompts completed with streaming responses, including shell-tool and
  write-tool turns whose outputs were reported back in the app.
- Requests reached the WSL FreeHost API authenticated (`POST
  /v1/chat/completions` 200 in the WSL log; 401 without/with a wrong key),
  over the loopback-only bind (`127.0.0.1`).
- Honest limits: the tested actions were auto-allowed by the default ruleset,
  so **no approval prompt appeared** — approval-click behaviour is unverified.
  The FP16 and BNB4 3B entries also share the same picker display name
  (`Qwen/Qwen2.5-3B-Instruct`), a known unresolved naming issue. The supervised
  GUI session was driven with Windows UI Automation as a fallback; packaged
  Electron Playwright automation did not succeed for this app and is not claimed
  as evidence. Full evidence and blockers are recorded in
  [docs/harness-compatibility.md](docs/harness-compatibility.md).

### OpenCode

OpenCode 1.x uses the `provider` map; OpenCode 2 uses `providers`. Both are in
`examples/`. `freehost setup` / `freehost configure opencode` write the right
shape for you (V2 by default); merge manually only if you prefer editing by
hand, keeping the rest of an existing file. OpenCode 1.x (legacy):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "freehost/qwen2.5-3b-instruct",
  "provider": {
    "freehost": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "FreeHost",
      "options": {
        "baseURL": "http://127.0.0.1:8787/v1",
        "apiKey": "{file:freehost-api-key}"
      },
      "models": {
        "qwen2.5-3b-instruct": {
          "name": "Qwen2.5 3B Instruct (Colab)"
        }
      }
    }
  }
}
```

OpenCode 2:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "freehost/qwen2.5-3b-instruct",
  "providers": {
    "freehost": {
      "name": "FreeHost",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8787/v1",
        "apiKey": "{file:freehost-api-key}"
      },
      "models": {
        "qwen2.5-3b-instruct": {
          "name": "Qwen2.5 3B Instruct (Colab)"
        }
      }
    }
  }
}
```

Config reloads live. Run `/models`, pick `FreeHost`, and use it normally. The
`{file:freehost-api-key}` reference reads the real API key from the sibling
`freehost-api-key` file that setup writes; when merging an example by hand,
create that file next to `opencode.jsonc` containing only the key. A
`{env:FREEHOST_API_KEY}` reference would only work when the variable happens
to be set in the OpenCode process's own environment, which is not the case
for a Windows desktop app launched outside WSL.

Verified with the OpenCode CLI 1.18.35: `opencode run -m
freehost/qwen2.5-1.5b-instruct "..."` returned a real completion in 18.8 s, and a
bash-tool turn against Qwen2.5-3B ran `echo opencode-3b-tool` and reported the
output in 31.4 s. Requests appear in the FreeHost log as
`POST /v1/chat/completions`.

### Claude Code

Claude Code speaks the Anthropic Messages API, which FreeHost serves at
`/v1/messages`:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export ANTHROPIC_AUTH_TOKEN="$(cat ~/.config/freehost/api-key)"
export ANTHROPIC_MODEL=qwen2.5-3b-instruct
claude
```

(`freehost setup` writes these values, including the real key, into
`~/.claude/settings.json` for you.)

`examples/claude-code.env` contains the full set, including
`ANTHROPIC_SMALL_FAST_MODEL` and `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC`. It
reads the real generated key from `~/.config/freehost/api-key` and fails with an
explanation if that file is missing or empty — there is no placeholder token and
the key is never printed. Source it (`. examples/claude-code.env`) rather than
copying a token value by hand.

The default model is Qwen2.5-3B, which follows tool instructions much more
reliably than 1.5B. The lightweight, faster 1.5B remains an explicit opt-in when
its smaller disk/RAM/VRAM footprint matters more than tool reliability:

```bash
export FREEHOST_MODEL_ID=qwen2.5-1.5b-instruct
export ANTHROPIC_MODEL=qwen2.5-1.5b-instruct
export ANTHROPIC_SMALL_FAST_MODEL=qwen2.5-1.5b-instruct
```

Claude Code warns that it does not know the context window for a non-Claude model
ID; the request still succeeds.

Verified with Claude Code 2.1.337: a plain `claude -p` turn returned the model's
answer in 5.1 s, and a `--allowedTools "Bash"` turn ran `echo claude-tool-test` and
reported its output in 16.4 s (two `/v1/messages` round trips) with Qwen2.5-3B.

### Compatibility matrix

Desktop column below is the supervised OpenCode Desktop 2.5.1 validation on
native Windows against a WSL2 (mirrored networking) FreeHost backend running
Qwen2.5-3B FP16 — see
[the validated desktop workflow](#native-opencode-desktop-on-windows-freehost-in-wsl2).

| Capability | OpenCode CLI 1.18.35 | OpenCode Desktop 2.5.1 (native Windows, WSL2 mirrored) | Claude Code 2.1.337 |
|---|---|---|---|
| Configured provider | `@ai-sdk/openai-compatible`, `options.baseURL` | `freehost` loaded from config (V1 shape normalized; V2 shape also loaded), `{file:freehost-api-key}` auth, loopback `127.0.0.1` | `ANTHROPIC_BASE_URL` |
| Endpoint used | `/v1/chat/completions` | `/v1/chat/completions` | `/v1/messages` (stream) |
| Streaming output | Yes, incremental | Yes — streaming responses in supervised GUI sessions; SSE also verified from a Windows client | Yes, incremental |
| Multi-turn roles | Yes | Yes, tool round-trip (`tool_calls` → tool result → final) in the GUI session | Yes |
| Model selection | `provider/model` | All 5 FreeHost models listed in the GUI picker; Qwen2.5-3B selected in the picker. Known issue: FP16 and BNB4 3B entries share one display name | `ANTHROPIC_MODEL` |
| Tool calls | Yes, harness executed `bash` | Yes, GUI `shell`/`write` tools executed and reported back; approval-click UI unverified (actions were auto-allowed) | Yes, harness executed `Bash` |
| Tool results returned | Yes (OpenAI `role: tool`) | Yes, final answer reported the tool output | Yes (`tool_result` translated) |
| Cancellation | Client close stops generation | Unverified on desktop | Client close stops generation |
| Runtime loss | `503` with reason | Unverified on desktop | `503` with reason |
| Context-window warning | N/A | Unverified on desktop | Warns for non-Claude IDs |
| Best model for tool turns | Qwen2.5-3B | Qwen2.5-3B | Qwen2.5-3B |
| Native desktop app (Windows) + WSL backend | — | Yes: Desktop 2.5.1 on Windows, FreeHost in WSL2 mirrored networking, loopback-only bind, API-key auth. GUI driven via Windows UI Automation fallback in the supervised session; packaged Electron Playwright automation did not succeed and is not claimed. CLI results alone do not count as desktop evidence | — |
| Prompt-triggered startup (`ensure-ready` hook) | Yes — V1 plugin, live cold start from a stopped server (mock and real Colab) | V2 plugin live via Desktop CLI 2.5.1 standalone (mock) | Hook gating/launch validated in WSL (mock); full Claude session not yet exercised |

Tool calls are parsed from the model's `<tool_call>` block and emitted as one
OpenAI `tool_calls` delta (or one Anthropic `tool_use` block) after generation
finishes, not token by token. Harnesses accept this, but a tool call is not visible
until the model stops generating.

The same results, with the required-test checklist and reproduction notes, are in
[docs/harness-compatibility.md](docs/harness-compatibility.md).

The 1.5B model can emit a tool call but often picks the wrong tool from a large
schema (for example, Claude Code's 14-tool set); that is a model-capability limit,
not a protocol failure. Use 3B or larger for real tool loops.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `FREEHOST_HOST` | `127.0.0.1` | Local API bind address |
| `FREEHOST_PORT` | `8787` | Local API port |
| `FREEHOST_RUNTIME` | `mock` | `mock` or `colab` |
| `FREEHOST_COLAB_BIN` | `colab` | Path to the Colab CLI |
| `FREEHOST_COLAB_SESSION` | `freehost` | Managed session name |
| `FREEHOST_COLAB_GPU` | `T4` | `T4`, `L4`, `G4`, `A100`, `H100` |
| `FREEHOST_MODEL` | `Qwen/Qwen2.5-3B-Instruct` | Hugging Face repo |
| `FREEHOST_MODEL_ID` | `qwen2.5-3b-instruct` | ID exposed by the local API. Set `qwen2.5-1.5b-instruct` for the lightweight, faster opt-in |
| `FREEHOST_REMOTE_PORT` | `18080` | Loopback port on both ends |
| `FREEHOST_SSH_KEY` | `~/.ssh/id_ed25519` | Key used for the SSH proxy |
| `FREEHOST_BOOT_TIMEOUT` | `300` | Seconds to wait for the model |
| `FREEHOST_REQUEST_TIMEOUT` | `300` | Per-request streaming timeout |
| `FREEHOST_CONTEXT_TOKENS` | `32768` | Total token budget (input + output) advertised to harnesses and enforced locally and remotely; over-budget requests are rejected, not truncated |
| `FREEHOST_OUTPUT_TOKENS` | `2048` | Max generated tokens per request |
| `FREEHOST_CACHE_MAX_BYTES` | `21474836480` (20 GiB) | Remote model cache budget, enforced before download: free disk, reserve, and cache room (after pruning inactive models) must all fit the resolved artifact |
| `FREEHOST_DISK_RESERVE_BYTES` | `2147483648` (2 GiB) | Disk that must stay free after a download for the OS, logs, and temp files |
| `FREEHOST_QUANTIZATION` | `fp16` | `fp16`, `bnb-4bit`, or `bnb-8bit` (bitsandbytes). Quantized modes fail loudly when CUDA/bitsandbytes/compute capability is missing; they never fall back to fp16 |
| `FREEHOST_MODEL_REVISION` | profile revision | Immutable Hugging Face commit SHA to resolve and download |
| `FREEHOST_ALLOW_RESOURCE_OVERRIDE` | `0` | Set to `1` to bypass local RAM/VRAM shortfalls and to allow custom models (unknown requirements) to start; the remote download disk/reserve gate and cache budget cap always apply |
| `FREEHOST_ENSURE_READY_TIMEOUT` | `900` | Seconds `freehost ensure-ready` (and harness startup hooks) wait for a cold start |
| `FREEHOST_RECOVERY_ATTEMPTS` | `3` | Bounded recovery attempts after remote loss: tunnel restart, agent relaunch, session reprovision (`0` disables recovery attempts) |
| `FREEHOST_RECOVERY_BACKOFF_SECONDS` | `1.0` | Initial delay between recovery attempts, doubling up to 8 s |
| `FREEHOST_WSL_DISTRO` | auto-discovered | WSL distribution the OpenCode Windows plugin uses to run `freehost ensure-ready` |
| `FREEHOST_BIN` | `freehost` | FreeHost CLI the OpenCode plugin invokes (inside WSL on Windows) |

`FREEHOST_RUNTIME=mock` keeps the deterministic offline runtime used by tests.

### Supported models

Select a model by setting only `FREEHOST_MODEL_ID` (one model per process;
restart to switch). Unknown IDs without an explicit `FREEHOST_MODEL` are
rejected at startup. All profiles deploy at fp16 on the Colab GPU with a
32768-token total budget and 2048 max output tokens, advertised per model
through `/v1/models`.

Each profile pins an immutable Hugging Face revision and carries explicit
requirements (`freehost models` / `freehost doctor` print them): artifact
bytes at that revision, minimum RAM, and minimum VRAM. VRAM values below are
measured on the T4 (2026-12-09) with headroom; RAM values are estimates.
Before any download, FreeHost preflights free disk (artifact + reserve),
RAM, and free VRAM against these requirements and fails with the measured
and required values when a resource is short. Custom `FREEHOST_MODEL`
values have unknown requirements and are treated conservatively: startup
requires `FREEHOST_ALLOW_RESOURCE_OVERRIDE=1` unconditionally (even on a
roomy VM), after which remote metadata preflight resolves the real
artifact size before download. The remote disk/reserve and cache-budget
gates are never bypassed by the override.

The default `qwen2.5-3b-instruct` needs more than the 1.5B opt-in on every axis:
a 6.18 GB artifact (vs 3.10 GB), 7 GiB minimum RAM (vs 4 GiB), and 6.6 GB minimum
VRAM at FP16 (vs 3.4 GB) — see the profile requirements printed by
`freehost models`. Preflight checks those values before any download and fails
with the measured vs required numbers when a runtime is short; the T4's ~15 GB
VRAM fits either model comfortably. Explicit `FREEHOST_MODEL` /
`FREEHOST_MODEL_ID` overrides are always preserved — the 3B change only moves the
default, so set `FREEHOST_MODEL_ID=qwen2.5-1.5b-instruct` (and drop the 3B
`FREEHOST_MODEL`) on constrained runtimes.

| `FREEHOST_MODEL_ID` | Hugging Face repo | License | Artifact bytes | VRAM used on T4 (measured) | Notes |
|---|---|---|---|---|---|
| `qwen2.5-1.5b-instruct` | `Qwen/Qwen2.5-1.5B-Instruct` | Apache-2.0 | 3,098,973,447 | ~3.2 GB | Lightweight opt-in: roughly half the disk/RAM/VRAM of the default and faster, but weak tool selection. |
| `qwen2.5-3b-instruct` | `Qwen/Qwen2.5-3B-Instruct` | Apache-2.0 | 6,183,464,935 | ~6.3 GB | Default. Recommended for harness tool loops. |
| `qwen3-4b-instruct-2507` | `Qwen/Qwen3-4B-Instruct-2507` | Apache-2.0 | 8,060,917,568 | ~7.8 GB | Tool-capable; needs explicit tool instruction (see compatibility doc). |
| `qwen2.5-coder-3b-instruct` | `Qwen/Qwen2.5-Coder-3B-Instruct` | Apache-2.0 | 6,183,465,285 | ~6.2 GB | Code-specialised; tool-call format is unstable (see compatibility doc). |
| `qwen2.5-3b-instruct-bnb4` | `Qwen/Qwen2.5-3B-Instruct` | see repo LICENSE | 6,183,464,935 | 2,140,733,440 peak (measured) | Same weights at runtime-quantized 4-bit. T4-validated 2026-12-11/12: ~3× less VRAM than fp16, slower decode (~13 vs ~25 tok/s on short samples); coding, arithmetic, tool-use, streaming, and both API dialects pass. Not a consumer/setup default. |

#### Model cache and cleanup

Weights download only on the Colab VM, into `/content/freehost/hf`, resolved
to an immutable revision first. FreeHost verifies the snapshot (config,
tokenizer, non-empty weights, no incomplete blobs) and loads from the
verified snapshot with `local_files_only=True`, so an interrupted download
is retried/resumed rather than reported ready. `/health` reports the
download/load `phase`, revision, artifact bytes, cache bytes, disk free,
and whether the snapshot was a cache hit. The cache budget is enforced
before download (inactive cached models are pruned oldest-first to fit);
the active model is never pruned. Inspect or clean up with:

```bash
freehost cache status   # remote cache bytes, models, free disk
freehost cache prune    # delete inactive cached models down to FREEHOST_CACHE_MAX_BYTES
```

#### Quantization

`FREEHOST_QUANTIZATION=bnb-4bit` or `bnb-8bit` loads the same pinned
artifact through bitsandbytes with `device_map="auto"` and no silent
fallback: missing bitsandbytes, missing CUDA, or insufficient GPU compute
capability (≥7.5 for 4-bit, ≥6.0 for 8-bit) fails the load with the reason.
fp16 remains the default and the existing model IDs are unchanged. The
`qwen2.5-3b-instruct-bnb4` profile (same pinned artifact, bitsandbytes
4-bit at load) was validated on a real T4 on 2026-12-11/12 (browser
session plus CLI-allocated session): peak VRAM 2,140,733,440 bytes vs
6,316,221,440 fp16, warm load 22.4 s, and coding/arithmetic/tool-use/
streaming checks pass through both the OpenAI and Anthropic APIs. It is
selectable by `FREEHOST_MODEL_ID` but is not a setup/consumer default —
see [experiments/issue16/REPORT.md](experiments/issue16/REPORT.md).
Runtime quantization does not shrink the downloaded artifact (same
6.18 GB on disk); it reduces VRAM, at a decode-speed cost on the T4.

`microsoft/Phi-4-mini-instruct` was evaluated on the T4 (loads and streams,
~7.4 GB VRAM) but is **not** supported: its tool-call output format is
incompatible with the `<tool_call>` parser the Qwen templates use. Details in
[docs/harness-compatibility.md](docs/harness-compatibility.md).

## Verified against a real runtime

Run on 2026-12-09/10 with `google-colab-cli` 0.8.1, a T4 session, and
`Qwen/Qwen2.5-1.5B-Instruct` (fp16, Transformers 5.24.1, torch 2.14.1+cu130).
Tool turns used `Qwen/Qwen2.5-3B-Instruct` on the same T4.

| Measurement | Result |
|---|---|
| Cold provision to ready (fresh session, 1.5B download + load) | 64 s wall, 45 s model load |
| Warm restart (cached weights, 1.5B) | 12.9 s model load |
| 3B model load (fresh download) | 73.6 s |
| VRAM after 1.5B load | 3.2 GB of 14.9 GB |
| Time to first token through the local API | 2.4 s |
| Remote decode throughput | 21.5 tokens/s (96-token reply, 1.5B) |
| Streaming granularity | 86 incremental chunks |
| Client cancellation | closed after 5 chunks in 1.2 s; next request returned `ok` |
| Anthropic `/v1/messages` stream | 16 events, first delta at 1.0 s |
| OpenAI tool call (stream and non-stream) | `finish_reason=tool_calls`, correct arguments |
| Anthropic tool call | one `tool_use` block, `stop_reason=tool_use` |
| OpenCode 1.18.35 plain turn | 18.8 s |
| OpenCode 1.18.35 bash-tool turn (3B) | 31.4 s, command executed |
| Claude Code 2.1.337 plain turn | 5.1 s, exit 0 |
| Claude Code 2.1.337 Bash-tool turn (3B) | 16.4 s, command executed, exit 0 |

An earlier run measured 1.65 s TTFT and 27.6 tokens/s; Colab's shared T4 makes
throughput vary between runs.

The remote reported `device=cuda`, `gpu=Tesla T4`. Port forwarding was verified
separately by serving a directory over HTTP inside the VM and fetching it through
the tunnel from WSL2.

## Testing

```bash
pytest
```

CI runs the same suite on Linux for Python 3.10 and 3.12. The suite mocks the Colab
CLI and the remote model, so it needs no Google account, GPU, or network.

Manual smoke test against a real GPU:

1. `colab sessions` once, to authenticate.
2. Start `freehost serve` with `FREEHOST_RUNTIME=colab`.
3. Wait for `/health` to report `"status":"ready"`.
4. `python scripts/measure_stream.py` — confirm multiple chunks and a non-zero TTFT.
5. Interrupt the client mid-stream; `/health` should stay `ready` and the next
   request should succeed.
6. `freehost down` to release the GPU.

## Limitations

- **Text only.** No images, audio, or embeddings. One model per process; switching
  models requires a restart.
- **Tool calls are not incremental.** A tool call is parsed from the model's
  `<tool_call>` output and sent as one delta after generation ends, so the harness
  sees it slightly later than a native provider would send it.
- **1.5B is unreliable at tool selection.** It can produce a tool call, but with a
  large schema it often picks the wrong tool. Use 3B or larger for agent loops.
- **Context budget must fit the harness prompt.** OpenCode's system prompt plus
  tool schemas need well over 8192 tokens; with too small a budget it loops on
  context summarization instead of finishing (root-caused by trace capture,
  2026-12-10). The default budget is the models' native 32768, which fixed it
  (tool turn completed in 25 s); keep `FREEHOST_CONTEXT_TOKENS` and the harness
  `limit.context` in agreement. See
  [docs/harness-compatibility.md](docs/harness-compatibility.md).
- **A stopped session may come back CPU-only.** If a reused session has no GPU,
  FreeHost fails fast and asks you to run `freehost down`, then start again to
  provision a GPU session.
- **Free-tier Colab allows one SSH session.** A one-shot `colab ssh` command fails
  while the tunnel is open (`HTTP 429`). FreeHost therefore launches the agent and
  runs diagnostics through the Jupyter kernel, not a second SSH session. If a
  previous SSH client died, `colab ssh --force` clears the stale session.
- **Colab sessions expire — and free SSH-backed runtimes may be terminated
  without warning.** See [Colab restrictions and runtime availability](#colab-restrictions-and-runtime-availability)
  and [Runtime states and recovery](#runtime-states-and-recovery). FreeHost
  attempts bounded in-process recovery first; a VM that cannot be reprovisioned
  within the attempt budget still needs a restart (`freehost start`).
- **The HF cache has no hard quota of its own.** FreeHost enforces the budget
  before download using resolved artifact metadata and prunes inactive
  FreeHost-owned model dirs oldest-first; a model larger than
  `FREEHOST_CACHE_MAX_BYTES` is rejected rather than cached over budget.
- **Colibri was evaluated and rejected for this proof.** It targets very large MoE
  models, requires roughly 22 GB of disk and a C/CUDA/Vulkan build, and is not a
  simple path for a 1.5B model on a T4. Transformers is the implemented engine.
- **Self-signed/in-memory keyring.** On a headless WSL box the OAuth token lives in
  a plaintext keyring file; protect it like any other credential.

## Security principles

- Never commit Google credentials, Hugging Face tokens, API keys, or runtime
  secrets. `.env`, tokens, and keys are gitignored.
- Bind to `127.0.0.1` by default and refuse any non-loopback bind address: the
  unauthenticated local API must never be reachable from the network. Put an
  authenticated proxy in front of it if you need remote access.
- Keep control-plane OAuth separate from the inference bearer token.
- Do not log prompts, completions, or credentials. FreeHost redacts bearer
  tokens, API keys, Hugging Face tokens, and credential assignments from
  errors, diagnostics, remote log tails, and `freehost status` output.
- No public tunnel. The remote agent listens on loopback and requires a bearer
  token.
- The prompt-triggered startup lock records an ownership token: a stale holder
  cannot delete a successor's lock, and on POSIX a lock whose owner PID is dead
  is reclaimable immediately.
- Residual risks: the SSH tunnel disables host-key checking because Colab's
  embedded sshd is ephemeral and has no stable host key to pin — the loopback
  forward is still authenticated by the Colab control plane and the inference
  bearer token, but a local process that can race the forwarded port is trusted.
  On headless WSL the Colab OAuth token may sit in a plaintext keyring file;
  protect it like any credential. FreeHost adds no telemetry and no public
  exposure; anything binding beyond loopback is out of scope by design.

## Roadmap

1. ~~Local streaming contract.~~ Done (mock runtime).
2. ~~Colab CLI harness.~~ Done (detect, auth state, provision, inspect, stop).
3. ~~Remote runtime bootstrap.~~ Done (upload, env, health, restart).
4. ~~Secure transport.~~ Done (authenticated SSH-over-WebSocket loopback forward).
5. ~~End-to-end streaming.~~ Done for text; see measurements above.
6. Local runtime behind the same `Runtime` interface — future.
7. Multimodal translation and true incremental tool deltas — future.
8. ~~Better recovery from expired Colab sessions.~~ Done in Reliability 2.0:
   explicit lifecycle phases, failure categories, one shared bounded recovery
   (tunnel restart → agent relaunch → reprovision), and `freehost status`
   diagnostics. See [Runtime states and recovery](#runtime-states-and-recovery).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
