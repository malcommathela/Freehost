# FreeHost

Local-first orchestration for using remote GPU runtimes as an AI backend.

**Status: Phase 0 scaffold.** The local streaming API is implemented with a mock runtime. Colab provisioning, remote inference deployment, and secure transport are future milestones.

## Concept

```text
Windows application
       |
       v
Local FreeHost API (WSL2)
       |
       v
Orchestration service
  +-- Harness
  |    +-- Google Colab CLI
  |    +-- Local runtime
  |
  +-- Remote runtime adapter (planned)
             |
             v
        Colab instance
        +-- Colibri runtime (planned)
        +-- Hugging Face CLI (planned)
             |
             v
        Hugging Face model storage
```

## Phase 0 proof

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`
- SSE token/chunk streaming with `stream: true`
- Deterministic mock runtime; no Colab account or GPU required

This proves the local API contract only. It does not yet prove Colab-to-local streaming.

## Run in WSL2

```bash
cd FreeHost
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
freehost
```

In another terminal:

```bash
curl http://127.0.0.1:8787/health
curl http://127.0.0.1:8787/v1/models
curl -N http://127.0.0.1:8787/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"freehost-mock","messages":[{"role":"user","content":"hello"}],"stream":true}'
```

Run tests with `pytest`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `FREEHOST_HOST` | `127.0.0.1` | Bind address |
| `FREEHOST_PORT` | `8787` | Local API port |
| `FREEHOST_RUNTIME` | `mock` | Only `mock` is implemented |

Keep the API bound to loopback. Do not expose it to a network before authentication and transport security exist.

## Roadmap

1. Local streaming contract — scaffold implemented.
2. Colab CLI harness — detect, authenticate, provision, inspect and stop sessions from WSL2.
3. Remote runtime bootstrap — launch and health-check an inference server in Colab.
4. Secure transport — establish a private authenticated path from WSL2 to the remote inference endpoint. Do not assume SSH ProxyCommand automatically gives HTTP port forwarding.
5. End-to-end streaming — real model tokens through the local API; test cancellation, disconnects and runtime expiry.
6. Local runtime — add a real local inference backend behind the same runtime interface.

## Security principles

- Never commit Google credentials, Hugging Face tokens, API keys, or runtime secrets.
- Bind to `127.0.0.1` by default.
- Do not trust identity/tenant claims supplied by arbitrary request JSON.
- Do not log prompts, completions, or credentials by default.
- Add authentication before non-loopback access.

## License

TBD. No license is granted until one is selected.
