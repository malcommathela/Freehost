# External AI harness compatibility

FreeHost integrates with existing AI harnesses; it does not replace or implement
their agent loops.

## Compatibility policy

A harness is supported only after an end-to-end test demonstrates that it can use
FreeHost as its model provider. A successful curl request or generic
OpenAI-compatible endpoint is not sufficient evidence.

## Initial targets

| Harness/client | Intended integration | Status |
|---|---|---|
| OpenCode | Custom provider with `baseURL` targeting local FreeHost | Verified, 1.18.35 |
| Claude Code | `ANTHROPIC_BASE_URL` targeting local FreeHost | Verified, 2.1.337 |
| Other compatible clients | Documented FreeHost API and model ID | Not verified |

Provider configuration syntax and supported API dialects can change. Record exact
tested versions and reproducible configuration after verification. Do not invent
flags or claim compatibility without running the client.

## Required tests

- [x] Configure base URL and authentication without exposing secrets.
- [x] Select the FreeHost model identifier.
- [x] Receive streamed text incrementally.
- [x] Preserve system/developer/user message roles.
- [x] Complete a multi-turn conversation.
- [x] Exercise tool/function calling if required.
- [x] Handle backend errors, timeouts, and runtime loss.
- [x] Cancel generation and confirm backend cleanup.
- [x] Confirm the harness does not require unsupported provider-specific endpoints.

## Verified results

Environment: Windows 11 + WSL2 (mirrored networking), `google-colab-cli` 0.8.1,
Colab free tier T4, Transformers 5.24.1, torch 2.14.1+cu130, Qwen2.5 fp16 on CUDA.

| Check | OpenCode 1.18.35 | Claude Code 2.1.337 |
|---|---|---|
| Dialect | OpenAI `/v1/chat/completions` | Anthropic `/v1/messages` |
| Configuration | `provider.freehost` with `@ai-sdk/openai-compatible` | `ANTHROPIC_BASE_URL` + `ANTHROPIC_AUTH_TOKEN` |
| Streamed text | Incremental SSE deltas | Incremental SSE events |
| Plain turn | 18.8 s | 5.1 s, exit 0 |
| Tool turn | `bash` executed `echo opencode-3b-tool`, 31.4 s | `Bash` executed `echo claude-tool-test`, 16.4 s, exit 0 |
| Cancellation | Client close stops remote generation; runtime stays ready | Same |
| Runtime loss | `503` with a reason, no hang | `503` with a reason, no hang |

Tool turns used Qwen2.5-3B; 1.5B can emit tool calls but often selects the wrong
tool from a large schema. That is a model-capability limit, not a protocol failure.

Known adapter limits: tool calls are delivered as one delta after generation
finishes rather than token by token, and Claude Code prints an
`unrecognized_model` context-window warning for non-Claude model IDs while still
working.

## Repeat verification after PR #4 merge (2026-12-10)

Environment: Windows 11 + WSL2 Ubuntu, `google-colab-cli` 0.8.1, Colab free-tier
T4, Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct (fp16), OpenCode 1.18.35,
Claude Code 2.1.337. Installed from a fresh `uv` virtual environment following
only the README; the full test suite (81 tests) passed in that clean
environment. Note: `python -m venv` fails on a stock WSL2 Ubuntu without the
`python3-venv` package (`ensurepip` missing); the README now documents the
`uv` route.

| Check | Result |
|---|---|
| Fresh provision to ready (1.5B) | ~90 s; 3B ~110 s including weight download |
| Streaming (`scripts/measure_stream.py`) | 86 incremental chunks; 96 tokens; remote TTFT 1.8 s; remote decode 23.5 tokens/s |
| Cancellation | Client closed after 5 chunks in 1.1 s; `/health` stayed `ready`; next request succeeded |
| Tunnel recovery | SSH tunnel process killed; next request recovered automatically and returned 200 |
| Runtime loss | Session stopped externally and tunnel killed: request returned 503 after the recovery attempt; `/health` reported `degraded` with `recovery_error`. Note the VM kept serving while the SSH tunnel stayed open, and passive `/health` status stays `ready` until a request probes the runtime |
| Reused stopped session | A stopped session can come back as a CPU-only IDLE runtime; model load then exceeds the boot timeout. FreeHost now fails fast for a reused session with no GPU and tells the user to run `freehost down` and restart |
| Claude Code 2.1.337 tool turn (3B) | Completed cleanly: `Bash` ran `echo claude-tool-test`, reply was only the output; expected `unrecognized_model` warning (it assumes a 1M context, larger than the real 8192) |
| OpenCode 1.18.35 tool turn (3B) | Bash tool executed the echo command correctly and the output came back, but the model then looped — repeatedly generating summary-style text and re-running/rewriting files — and did not terminate; the run was killed after over 7 minutes on two attempts. An earlier run (pre-remediation config) completed the same kind of turn in 31.4 s, so termination is unreliable with this model/harness combination, not a protocol failure: the tool-call round trip itself works |

Stop/restart left no orphaned tunnel, SSH, or proxy processes, and the Colab
session was released afterwards.

## Issue #7 investigation (2026-12-10, reliability hardening)

### Context limits

- Advertised and enforced limits now agree: `/v1/models` and `/health` expose
  `FREEHOST_CONTEXT_TOKENS` (default 32768, the Qwen2.5 native window) and
  `FREEHOST_OUTPUT_TOKENS` (2048). Both API dialects include system, messages,
  tool schemas, and tool results in the estimate, reserve the effective output
  budget, and reject over-budget requests with 400. The remote agent applies an
  exact tokenizer check and rejects instead of truncating.
- Claude Code still assumes a 1M context for the custom model ID and prints the
  `unrecognized_model` warning. The Anthropic Messages protocol gives the
  server no supported way to dictate the client's assumed window; Claude Code
  offers its own client-side correction (see its model-config docs). FreeHost
  cannot suppress this warning — documented here rather than claimed fixed.

### Readiness

`/health` in Colab mode now performs a bounded (3 s) probe of the remote
agent's own `/health` over the existing SSH tunnel — no generation, no second
SSH session. Semantics: process liveness is implied by the API responding;
`status`/`ready` report readiness. Probes are serialized; a failed or timed-out
probe marks the runtime `degraded` with `recovery_error`; during tunnel
recovery the endpoint reports not-ready without probing; cancellation leaves
state unchanged. Inference requests still trigger the existing serialized
recovery path. Verified live: after killing the tunnel, `/health` reported
`degraded` immediately (no inference request needed), and the next request
recovered to `ready`.

### OpenCode tool-loop root cause

- Trace capture (logging proxy between OpenCode and FreeHost, redacted): at an
  8192 harness limit, OpenCode made 115 requests for one tiny task — 1 main
  turn (bash tool call, correct), then ~113 context-summarization requests
  (`finish_reason=stop`, no tool calls). OpenCode's system prompt plus its 10
  tool schemas estimate ~13.8k tokens, so its compaction kept triggering; each
  summary response fed the next summarization request. Earlier still, the
  remote agent silently left-truncated prompts to 8192 tokens, cutting the
  system prompt — compounding the confusion.
- Same backend, direct API with a single-tool schema: clean two-turn stop
  (`tool_calls` → `stop`). Claude Code: clean completion. Finishes, tool
  history, usage, and stop reasons were correct in the trace — no FreeHost
  protocol defect in tool-call parsing or translation.
- Fix that the evidence supports: default context budget raised to the models'
  native 32768 (advertised and enforced consistently). With matching server and
  harness limits, the identical OpenCode tool turn completed in 25 s with exit
  0: 3 requests (title, tool call, final answer), `bash` executed once. No loop
  limits or agent-loop logic added to FreeHost; the harness still owns its loop.
  Workaround for custom setups: keep `FREEHOST_CONTEXT_TOKENS` and the harness
  `limit.context` in agreement and large enough for the harness's prompt plus
  tool schemas.

## Model evaluation for expansion (#8, 2026-12-10)

All candidates were run on the same Colab T4 (15360 MiB), fp16, via the
`FREEHOST_MODEL_ID` selection path, with streaming, cancellation, and direct
tool-turn checks. Deployed budget for every profile: 32768 total tokens,
2048 max output.

| Model | VRAM used | Streaming / cancellation | Tool turn (direct API) | Verdict |
|---|---|---|---|---|
| `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0) | 7833 MiB | 85 chunks, clean cancel | No call on a plain prompt (answered in text, even with `tool_choice=required`); with an explicit "call the tool now" instruction it emitted a correct `bash` call and stopped | **Supported** (`qwen3-4b-instruct-2507`); tool use needs explicit instruction |
| `Qwen/Qwen2.5-Coder-3B-Instruct` (Apache-2.0) | 6245 MiB | 84 chunks, clean cancel | Default output was a fenced JSON block (`{"name": "bash", ...}`) without `<tool_call>` markers. The stream parser now also recognizes fenced JSON tool calls constrained to advertised tool names, after which harness tool turns executed in both OpenCode and Claude Code (with explicit instruction); plain prompts may still fence a predicted answer instead of calling tools | **Supported** (`qwen2.5-coder-3b-instruct`) with format-instability caveat |
| `microsoft/Phi-4-mini-instruct` (MIT) | 7425 MiB | 89 chunks, clean cancel | Emitted improvised pseudo-format text (`` ```bash tool_call name=bash args=... ``) even when instructed; never a parseable `<tool_call>` | **Rejected**: chat-template/tool format incompatible with the `<tool_call>` parser; text generation works but harness tool loops do not |

Cold start on a fresh session (download + load) was roughly 2-4 minutes for
the 4B-class candidates; downloads persist in the session's HF cache, so
restarts in the same session load in well under a minute. The existing Qwen2.5
1.5B/3B profiles are unchanged.

## Consumer installation verification (#11, 2026-12-10)

Flow tested as a new user would run it: fresh virtual environment, `freehost
doctor`, `freehost setup --model qwen3-4b-instruct-2507` (writes OpenCode and
Claude configuration with backups, preserves unrelated settings, key file
mode 0600 and never printed), `freehost start` (loads the key automatically;
unauthenticated and wrong-key requests return 401), then both harnesses
against real Colab T4 sessions.

| Check | Qwen3-4B | Qwen2.5-Coder-3B |
|---|---|---|
| OpenCode model selector | `opencode models freehost` lists both consumer models | Same |
| OpenCode plain turn | — | `hello` in 15 s, exit 0 |
| OpenCode tool turn | Bash executed, output returned, final answer only, exit 0 in 41 s (no looping at 32768) | Bash executed after the parser learned fenced-JSON calls (32 s, exit 0); before that fix it emitted fenced JSON that was not executed |
| Claude Code turn | Tool task completed (2 `/v1/messages` requests, `Authorization: Bearer`, exit 0) after an explicit must-call-tool instruction; a plain prompt was answered in text without a tool call | Plain turn 11 s; tool task completed with explicit instruction (2 requests, exit 0); plain prompts may fence a predicted answer instead of calling the tool |
| Cancellation | Client close after 5 chunks (1.3 s); runtime recovered | Same path |
| Runtime loss / recovery | Tunnel kill → `/health` degraded immediately; keyed request recovered tunnel → 200, `ready` | Same server behaviour |

Claude Code still prints the `unrecognized_model` warning and assumes a 1M
context for these IDs; FreeHost enforces 32768 regardless and does not
advertise more. Claude Code's `/model` command reports the configured model
as current (`Current model: qwen2.5-coder-3b-instruct`) and accepts a full
model ID, though only built-in aliases are listed by name.

Known wart: hard-killing the local server can leave a stale server-side SSH
session (HTTP 429 on the next start); recreating the session (`freehost down`
then start) clears it. Graceful shutdown does not leave this state.

## OpenCode Desktop on Windows with a WSL2 backend (issue #22)

### Investigation (official sources)

- Global config location: OpenCode reads `~/.config/opencode/opencode.json(c)`
  and, when `XDG_CONFIG_HOME` is set for that process,
  `$XDG_CONFIG_HOME/opencode/opencode.json(c)`, on all platforms including
  Windows (`%USERPROFILE%\.config\opencode`); it does not use `%APPDATA%` for
  the user config. The desktop app shares this discovery.
  (https://opencode.ai/docs/config)
- Provider schema: current OpenCode uses the plural `providers` map with
  `"package": "@opencode/ai/providers/openai-compatible"` and package
  `settings` (`baseURL`, `apiKey`); models carry `limit` and
  `capabilities.tools`. The hosted V2 docs are the source of truth; the V1
  schema at `https://opencode.ai/config.json` still accepts deprecated fields.
  (https://opencode.ai/docs/providers)
- V1/V2 coexistence: V2 normalizes supported V1 fields in memory without
  rewriting the file, and when both forms set the same value a valid native
  V2 value wins. (`https://opencode.ai/docs/migrate-v1`)
- Config variable substitution: `{env:NAME}` (empty string when unset **in
  the OpenCode process**) and `{file:path}` (relative to the config file
  directory, `~/` or absolute paths allowed; file contents trimmed) are both
  supported in config strings. (https://opencode.ai/docs/config)
- WSL2 networking: in NAT mode (the default), localhost connections from a
  Windows app are forwarded to WSL2, so a server bound to `127.0.0.1` inside
  WSL is reachable at `http://127.0.0.1:<port>` from Windows. In mirrored
  mode the interfaces are shared and `127.0.0.1` works from both sides, but
  `::1` is not supported for host<->guest loopback, so `localhost` (which may
  resolve to `::1` first) must not be used as the provider host. Neither mode
  requires binding `0.0.0.0`.
  (https://learn.microsoft.com/en-us/windows/wsl/networking)

### Implementation decisions

| Decision | Behaviour |
|---|---|
| Fresh/missing config | OpenCode V2 `providers` schema, always. A missing config never silently selects V1. |
| Existing V1-shaped config (`provider`, no `providers`) | Preserved in V1 shape (backward compatibility with older CLI installs sharing the file); use `--opencode-version 2` / `--version 2` to force V2. |
| Both shapes present | V2 entry written; V1 entry left untouched (V2 precedence). |
| Explicit version flag | `--opencode-version {1,2}` on `setup`, `--version {1,2}` on `configure opencode`, overrides detection. |
| Windows desktop discovery from WSL | `--opencode-target windows` (or `auto` inside WSL): Windows `XDG_CONFIG_HOME` if the Windows environment sets it, else the single user profile under `/mnt/c/Users` that already has `.config/opencode`, else the profile matching the Windows username, else the single non-system profile. Ambiguity refuses with instructions instead of guessing. `--opencode-config-dir` accepts `/mnt/c/...` and `C:\...` paths. |
| API-key delivery | Setup writes the key (never printed/logged, never embedded in `opencode.jsonc`) to `freehost-api-key` beside the config it writes and references it as `{file:freehost-api-key}`. This works for a native Windows desktop process that shares no environment with WSL. Configuring without any resolvable key refuses and writes nothing. |
| Model entries | All supported profile IDs (`MODEL_PROFILES`, including the T4-validated `qwen2.5-3b-instruct-bnb4`, which remains excluded from consumer setup defaults) with each profile's context/output limits and `tools: true`. Select the model the server is actually running. |
| Networking | Loopback-only binding unchanged (`127.0.0.1` default, non-loopback refused). Setup prints a `curl http://127.0.0.1:<port>/health` probe to run from the host running OpenCode. |

### Desktop validation performed (2026-12-13)

Environment: Windows 11, native OpenCode Desktop **2.5.1** (Electron 44.9.1),
WSL2 Ubuntu (kernel 6.6.87.2-microsoft-standard-WSL2) with
`networkingMode=mirrored` in `%USERPROFILE%\.wslconfig`, FreeHost from the
issue #22 branch running in WSL, `google-colab-cli` 0.8.1, Colab T4,
`Qwen/Qwen2.5-3B-Instruct` fp16 (32768 context / 2048 output).

What was verified through the desktop app's own embedded server
(`opencode-cli` 2.5.1, the process the GUI drives):

| Check | Result |
|---|---|
| WSL `freehost configure opencode` auto-discovery | Resolved `/mnt/c/Users/<user>/.config/opencode` with no explicit path; existing V1-shaped config preserved, provider rewritten with `{file:freehost-api-key}`, all 5 supported models listed, default model set, backup written |
| Key file | `freehost-api-key` beside the config is byte-identical to the WSL FreeHost key; the desktop server reports a resolved non-empty `apiKey` (never printed) |
| V2 shape in desktop server | Temporarily writing the V2 `providers` shape loaded identically (native package, resolved key); the original file was then restored byte-identical (sha256 verified) |
| Model registry | Desktop server `/api/model` lists all 5 FreeHost model IDs |
| Session + model selection | Session created in a temp workspace; model set to `freehost/qwen2.5-3b-instruct` via the desktop server API |
| Coding/tool prompt | Prompt requiring a shell call: assistant emitted `tool-calls`, the `shell` tool completed, the final assistant message reported the exact output, session outcome `succeeded` |
| Auth at the WSL API | WSL FreeHost log shows `POST /v1/chat/completions` 200 responses for the desktop server's requests (401 without a key, from earlier probes); no credential values in logs or output |
| Streaming from Windows | `POST /v1/chat/completions` with `stream:true` from PowerShell-side client returned 200 with incremental SSE `data:` chunks |
| Loopback forwarding | Windows `curl.exe http://127.0.0.1:8787/health` and `/v1/models` reached the WSL-bound server under mirrored networking. NAT mode was not retested on this machine; the NAT localhost-forwarding statement above rests on Microsoft's documentation |

What was **not** verified (GUI acceptance steps remain open):

- Driving the graphical UI itself — opening a workspace, selecting the model
  in the picker, typing the prompt, and clicking tool approval — was blocked
  in this session: the desktop app is single-instance (an isolated second
  instance with redirected `APPDATA`/`LOCALAPPDATA`/`XDG_CONFIG_HOME` and a
  CDP debug port was absorbed by the running instance), and the Windows
  session was locked (`Enter your PIN` screen; UI Automation exposed only
  the top-level window, not renderer content). No human was present to
  unlock it.
- No permission prompt was observed during the API-driven turn (the shell
  action was allowed by the then-current ruleset), so an approval click in
  the GUI is unproven.
- Fresh-config V2 generation is covered by automated tests; the desktop
  server loaded both the preserved V1 shape and a written V2 shape, but a
  first-run desktop profile was not launched.

CLI evidence above (OpenCode 1.18.35) does **not** count as desktop-app
evidence, and the server-API evidence above is not a substitute for the GUI
steps. Re-running those steps from an unlocked desktop session closes the
remaining acceptance criteria.

### Supervised desktop follow-up (supersedes the picker/steering limits above)

A later supervised session in the native Windows OpenCode Desktop 2.5.1 app
against the WSL2 mirrored-networking backend (Qwen2.5-3B FP16, loopback bind,
`{file:freehost-api-key}` authentication) verified: FreeHost models visible in
the GUI model picker with Qwen2.5-3B selected there, streaming responses, and
shell/write tool execution whose results were reported back in the app. The
README compatibility matrix reflects this validation. The GUI was driven with
Windows UI Automation as a fallback under supervision; packaged Electron
Playwright automation did not succeed for this app and is not claimed as
evidence. Still unverified/limitations: tool-approval clicking (tested actions
were auto-allowed, so no approval prompt appeared), and the FP16/BNB4 3B picker
entries share one display name.

## Prompt-triggered startup (#24–#27, 2026-12-14)

All adapters call the single shared `freehost ensure-ready` command; no harness
adapter duplicates startup, locking, or health polling. The API additionally
waits for in-flight provisioning (`RuntimeManager.ensure_ready` shield-awaits
the shared startup task), so a request submitted while the local API is up but
Colab is still provisioning waits instead of receiving a temporary `503`.

Live validation on this machine (Windows 11 + WSL2 Ubuntu, `google-colab-cli`
0.8.1, Colab T4, Qwen2.5-1.5B fp16 for the real run):

| Check | Result |
|---|---|
| OpenCode CLI 1.18.35 (Windows process) + V1 plugin, mock runtime, server stopped | Cold prompt launched FreeHost in WSL via `wsl.exe`, answer streamed (18.5 s total incl. OpenCode startup); second prompt warm in 8.6 s with the same server PID (no relaunch) |
| Same, real Colab runtime, server stopped, no session | Cold prompt: Colab session created, model provisioned, original prompt answered; 120.9 s total. Warm prompt: 13.8 s, same server PID |
| OpenCode Desktop CLI 2.5.1 (`--standalone run`) + V2 plugin, mock runtime, server stopped | `context` hook fired on `model.providerID`, launched FreeHost in WSL, prompt completed (15.0 s). The Desktop GUI itself was not driven (same single-instance/locked-session blocker as #22) |
| Non-FreeHost provider selected | Plugin hook is a no-op (verified by direct hook invocation); Claude `--claude-hook` mode exits 0 without launching when `ANTHROPIC_BASE_URL` is not FreeHost |
| Remote readiness (API up, provisioning in flight) | `/health` reported `starting`; a chat completion submitted immediately waited 65 s and returned HTTP 200 with the exact reply — no 503 |
| Claude Code hook | `UserPromptSubmit` gating and launch validated by invoking `freehost ensure-ready --claude-hook` in WSL (mock): no-op for a non-FreeHost base URL, launches and returns `systemMessage` for the FreeHost base URL. A full Claude Code terminal/Desktop session with the hook installed was not exercised in this pass |
| Codex | **Unsupported.** Codex `UserPromptSubmit` input carries only a model slug (no provider/base URL) and `PreModelRequest` is diagnostic-only (cannot block), so provider identity cannot be established without guessing from model names. No hook is installed for Codex |
| Concurrency / cancellation | Covered by automated tests: concurrent waiters share one startup, cancelling one waiter does not cancel shared provisioning, failed startup surfaces its error to all waiters on both API protocols. Two live simultaneous prompts were not run |

Implementation notes for the Windows path: the plugin prefers
`FREEHOST_WSL_DISTRO` (else auto-discovers via `wsl.exe -l -q`, preferring
Ubuntu, excluding Docker Desktop), then tries the configured `FREEHOST_BIN`,
`~/.venvs/freehost/bin/freehost`, and `~/.local/bin/freehost` inside that
distro. Candidate attempts are made from JS as simple commands — an inline
shell `for` loop was tried first and found `wsl.exe` argv reconstruction empties
its words. On this machine `~/.venvs/freehost/bin/freehost` was a stale entry
point importing a missing package (pre-existing venv damage, not a plugin bug);
`FREEHOST_BIN` pointing at a working launcher is the documented override.

## Responsibility split

| Concern | Owner |
|---|---|
| Agent loop and planning | External harness |
| Tool execution and permissions | External harness |
| File/terminal access | External harness |
| Model inference | FreeHost-selected runtime |
| Colab provisioning/session lifecycle | FreeHost Colab adapter |
| Client-facing API and streaming | FreeHost |
| Model download/cache in Colab | Remote bootstrap/runtime |

## Recording a compatibility result

Record harness name/version, OS/deployment path, model/runtime, redacted provider
configuration, tested features, pass/fail result, known limitations, and
reproducible steps. Remove prompts and tokens from logs.
