# External AI harness compatibility

FreeHost integrates with existing AI harnesses; it does not replace or implement their agent loops.

## Compatibility policy

A harness is supported only after an end-to-end test demonstrates that it can use FreeHost as its model provider. A successful curl request or generic OpenAI-compatible endpoint is not sufficient evidence.

## Initial targets

| Harness/client | Intended integration | Status |
|---|---|---|
| OpenCode | Configure a custom provider/base URL targeting local FreeHost | Not yet verified |
| Claude Code | Configure a supported custom model/provider endpoint targeting local FreeHost | Not yet verified |
| Other compatible clients | Use the documented FreeHost API and model ID | Not yet verified |

Provider configuration syntax and supported API dialects can change. Record exact tested versions and reproducible configuration after verification. Do not invent flags or claim compatibility without running the client.

## Required tests

- [ ] Configure base URL and authentication without exposing secrets.
- [ ] Select the FreeHost model identifier.
- [ ] Receive streamed text incrementally.
- [ ] Preserve system/developer/user message roles.
- [ ] Complete a multi-turn conversation.
- [ ] Exercise tool/function calling if required.
- [ ] Handle backend errors, timeouts, and runtime loss.
- [ ] Cancel generation and confirm backend cleanup.
- [ ] Confirm the harness does not require unsupported provider-specific endpoints.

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

Record harness name/version, OS/deployment path, model/runtime, redacted provider configuration, tested features, pass/fail result, known limitations, and reproducible steps. Remove prompts and tokens from logs.
