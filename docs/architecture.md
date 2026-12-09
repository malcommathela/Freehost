# FreeHost architecture

## Product boundary

FreeHost is a model-backend and compute-orchestration layer for **existing AI harnesses**. It is not itself an agent harness.

External clients such as Claude Code and OpenCode retain responsibility for agent loops, tool execution, approvals, context assembly, terminal/filesystem access, and user experience.

FreeHost provides the local API, model/runtime selection, lifecycle management, local/remote inference adapters, streaming delivery, and compute-provider integration.

## Components

- **External AI harnesses:** Claude Code, OpenCode, and other clients configured to use FreeHost as their model provider. FreeHost integrates with them; it does not reimplement their agent loops.
- **Local orchestration service:** runs locally; on Windows, WSL2 is the supported initial path. Owns API, routing, lifecycle, health, cancellation, and error normalization.
- **Harness compatibility layer:** provider configuration guidance and end-to-end compatibility tests, not agent logic.
- **FreeHost runtime harness/adapters:** internal components for Google Colab CLI, local inference runtimes, and remote inference servers.
- **Colab runtime:** first remote compute target. Colibri is a candidate inference runtime pending validation against model architecture, hardware, and license.
- **Hugging Face:** model source; initial assumption is model files are downloaded/cached on Colab storage.

## Separate paths

1. **Client/API path:** external harness -> local FreeHost API.
2. **Control plane:** FreeHost -> Google Colab CLI -> Colab session lifecycle.
3. **Inference data plane:** local FreeHost -> authenticated remote inference server -> streamed response.
4. **Model acquisition:** Colab VM -> Hugging Face.

Authentication on one path does not automatically secure another.

## Streaming

SSE over HTTP is the initial candidate for OpenAI-compatible chat-completion streaming. Verify incremental delivery, completion/error signaling, client disconnect behavior, cancellation, and cleanup. Use WebSockets only if a demonstrated requirement justifies them.

## Harness compatibility

Test Claude Code and OpenCode independently for base URL/API-key configuration, model selection, streamed deltas, message roles, tool calling where required, cancellation, errors, timeouts, and any provider-specific endpoints. Do not claim support based only on curl or a basic chat request.

## Windows deployment

WSL2 is the official initial Windows path. FreeHost and Google Colab CLI run inside WSL2; Windows-hosted clients connect through localhost integration. Native Windows Colab CLI execution is not required for the first proof.

## Reliability and security

Colab runtimes may disconnect, expire, be preempted, or become unavailable due to quotas. FreeHost must report runtime loss clearly; it is not an always-on hosting promise.

- Keep the local API loopback-only by default.
- Require authentication before non-loopback exposure.
- Never commit provider tokens or expose them in logs/errors.
- Separate Colab control-plane credentials from inference endpoint credentials.
- Use a private authenticated data-plane route; do not expose a naked public inference port.
- Do not assume SSH ProxyCommand automatically provides HTTP port forwarding.
- Treat model repository access, model license, and model code execution as explicit trust decisions.

## Proof acceptance

- [ ] Colab CLI provisions and inspects a GPU runtime from WSL2.
- [ ] Remote inference server starts and reports model readiness.
- [ ] A private authenticated data-plane route connects WSL2 to the server.
- [ ] Real model output streams through FreeHost into OpenCode.
- [ ] Claude Code compatibility is verified or its limitations are documented.
- [ ] Cancellation/disconnect and runtime expiry are handled predictably.
