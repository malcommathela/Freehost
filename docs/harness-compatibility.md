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
