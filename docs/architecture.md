# Architecture and trust boundaries

## Components

- **Local client:** Windows app or any OpenAI-compatible client. FreeHost initially runs in WSL2.
- **Orchestration service:** stable local API, runtime selection, lifecycle, health checks, cancellation and error normalization.
- **Harness:** Colab CLI adapter (planned) plus local runtime adapter (planned).
- **Colab instance:** remote compute environment. Colibri is a candidate inference engine, pending compatibility/performance validation. Hugging Face CLI is a candidate model acquisition tool.
- **Hugging Face storage:** external model source. The design assumes model files are downloaded to remote Colab storage, not streamed directly into local RAM.

## Separate planes

1. **Control plane:** FreeHost to Colab CLI/session management.
2. **Inference data plane:** FreeHost to the inference server inside the Colab VM.
3. **Model acquisition:** Colab VM to Hugging Face.

Colab CLI authentication does not automatically authenticate the inference API. The data-plane connection must be independently secured and tested.

## Streaming contract

The local API uses HTTP Server-Sent Events (SSE) for incremental completion chunks. WebSockets are not required for the first token-streaming proof. Cancellation/disconnect propagation is a later acceptance test.

## Proof gates

- [ ] Local SSE chunks arrive incrementally rather than being buffered.
- [ ] Colab CLI provisions and identifies a GPU runtime from WSL2.
- [ ] A remote inference process can be started and health-checked.
- [ ] A private authenticated route connects WSL2 to that process.
- [ ] Real model output streams through the local API.
- [ ] Cancellation stops generation or cleans up the request.
- [ ] Runtime expiry/restart produces a recoverable error.
