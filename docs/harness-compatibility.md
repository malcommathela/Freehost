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
