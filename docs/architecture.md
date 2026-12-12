# Architecture and trust boundaries

## Product boundary

FreeHost is a model-backend and compute-orchestration layer for existing AI
harnesses. It is not itself an agent harness. External clients (OpenCode, Claude
Code, other compatible clients) keep their agent loops, tool execution, approvals,
context assembly, and terminal/filesystem access; FreeHost owns the local API,
runtime selection, lifecycle, streaming delivery, and compute-provider integration.

## Components

- **Local client:** any OpenAI-compatible or Anthropic-compatible client on the host
  machine. FreeHost runs in WSL2 or Linux.
- **Local API:** stable loopback endpoint (`/health`, `/v1/models`,
  `/v1/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens`). Owns the
  runtime lifecycle, health state, streaming, and error normalization.
- **Orchestrator (`orchestrator.py`):** provisions the Colab session, uploads the
  remote agent and its env file, launches it, waits for readiness, restarts the
  tunnel on failure, stops the session on request.
- **Colab CLI adapter (`colab.py`):** wraps `colab` commands, parses hardware,
  normalizes failures, and redacts tokens from error text.
- **Tunnel (`tunnel.py`):** runs `ssh -N -T -L` with `colab ssh --proxy-mode` as the
  `ProxyCommand`, forwarding `127.0.0.1:18080` on both ends over one
  SSH-over-WebSocket connection.
- **Remote agent (`remote_agent.py`):** a standalone FastAPI server uploaded into
  the VM. Loads Transformers models onto CUDA (fp16) or CPU (fp32), streams text
  with `TextIteratorStreamer`, parses `<tool_call>` blocks into OpenAI tool calls,
  enforces a bearer token, and binds `127.0.0.1`. It resolves the model to an
  immutable revision, checks disk/cache budget (pruning inactive cached models
  oldest-first, never the active one), downloads and verifies the snapshot, then
  loads it with `local_files_only=True`. Explicit bitsandbytes quantization
  (`bnb-4bit`/`bnb-8bit`, `device_map="auto"`) fails loudly without CUDA,
  bitsandbytes, or sufficient compute capability; fp16 is the default.
- **Hugging Face:** model source. Weights are downloaded to the VM disk and loaded
  into VM RAM/VRAM. They never stream into local RAM.

## Separate planes

1. **Control plane:** FreeHost to the Colab CLI. Google OAuth credentials are owned
   by the CLI and stored in its keyring; FreeHost only reads auth state and command
   results.
2. **Inference data plane:** FreeHost to the remote agent. Authenticated with an
   independent random bearer token, transported over the SSH tunnel, reachable only
   on loopback.
3. **Model acquisition:** the VM to Hugging Face. No local download.

A Colab login does not authenticate the inference API, and the inference token does
not grant Colab access. Compromise of one plane does not grant the other.

## Lifecycle

```text
serve
  -> require_installed + auth check
  -> ensure_session (create if missing, reuse otherwise)
  -> inspect hardware (GPU, VRAM, RAM, disk, Python)
  -> preflight selected model requirements (artifact+reserve disk, RAM, free VRAM, cache budget)
  -> mint bearer token, write mode-600 env file, upload agent + env
  -> launch agent over a one-shot SSH command (before the tunnel exists)
  -> start tunnel, wait for the local port
  -> poll /health until status=ready (503 while loading)
  -> expose the runtime to the API
```

Ordering matters: the free tier allows one SSH session, so the launch must finish
before the tunnel opens. Diagnostics afterwards go through the Jupyter kernel
(`colab exec`), not a second SSH connection.

If `/health` stops answering, the orchestrator restarts the tunnel and retries. If
that fails, it reports a recoverable runtime-loss error instead of hanging.

## Streaming contract

- Local API uses Server-Sent Events.
- The remote agent emits OpenAI `chat.completion.chunk` objects as tokens decode and
  a final chunk with `finish_reason` plus a `freehost` metrics block
  (`ttft_ms`, `prompt_tokens`, `completion_tokens`, `decode_tokens_per_s`,
  `total_ms`, `cancelled`).
- The local API forwards chunks as they arrive, rewriting only the model ID.
- Anthropic clients get `message_start`, `content_block_start`,
  `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`.
- Tool calls: the remote agent passes OpenAI `tools` into the chat template, detects
  `<tool_call>` blocks in the generated text, and emits one `tool_calls` delta with
  `finish_reason=tool_calls`. The local API forwards it for OpenAI clients and
  converts it to `tool_use` blocks (`input_json_delta`, `stop_reason=tool_use`) for
  Anthropic clients. Incoming `tool_result` blocks become `role: tool` messages.
- Client disconnect sets a cancellation event on the remote; generation stops at the
  next token boundary.

## Error model

| Condition | Local response |
|---|---|
| Runtime still provisioning | `503` with status |
| Colab CLI missing or unauthenticated | `503` with the CLI message |
| Tunnel unreachable | `502` |
| Remote model failed to load | `503` with the remote error |
| Unknown model | `404` |
| Remote rejected bearer token | `502`, token never echoed |
| Remote 4xx for the request | same 4xx |

## Proof gates

- [x] Local SSE chunks arrive incrementally rather than being buffered (58 chunks,
      1.65 s TTFT, real T4).
- [x] Colab CLI provisions and identifies a GPU runtime from WSL2 (T4, 15 GB VRAM).
- [x] A remote inference process is started and health-checked.
- [x] A private authenticated route connects WSL2 to that process (bearer token + SSH
      tunnel; forward verified end to end).
- [x] Real model output streams through the local API.
- [x] Cancellation stops generation (721 ms) without killing the runtime.
- [x] Tool calls round-trip through the OpenAI and Anthropic dialects and are
      executed by OpenCode and Claude Code.
- [x] Tunnel loss is detected and restarted; unrecoverable loss returns a clear
      error. Full session re-provisioning after expiry is not automated yet.

## Known gaps

- Multimodal inputs are not translated.
- Tool calls are delivered as a single post-generation delta, not streamed token by
  token.
- A stopped or expired Colab VM requires a FreeHost restart to reprovision.
- Single model per process; no model switching at runtime.
- Free-tier SSH allows one session, which shapes the launch/diagnostic design above.
