# FreeHost

Local-first orchestration for using remote GPU runtimes as an AI backend.

FreeHost turns a Google Colab GPU into an OpenAI-compatible and Anthropic-compatible
endpoint on your own machine. It handles the GPU runtime lifecycle, the secure data
path, and the protocol translation. The external agent harness (OpenCode, Claude
Code, any OpenAI client) stays unchanged and runs its own agent loop and tools.

**Status: end-to-end proof, single model, single harness class.** A real
`Qwen/Qwen2.5-1.5B-Instruct` running on a Colab T4 streams tokens through the local
API. See [Verified against a real runtime](#verified-against-a-real-runtime) for
the exact measurements and [Limitations](#limitations) for what this proof does not
cover.

## How it works

```text
OpenCode / Claude Code / curl   (Windows or WSL)
              |
              |  HTTP on 127.0.0.1
              v
FreeHost local API   /v1/models, /v1/chat/completions, /v1/messages
              |
              |  orchestration: Colab CLI, upload, bootstrap, health, restart
              v
SSH-over-WebSocket tunnel   127.0.0.1:18080  ->  remote 127.0.0.1:18080
              |
              v
Colab GPU VM
  FastAPI inference agent (bearer token, loopback only)
  Transformers + CUDA fp16
              |
              v
Hugging Face model download into the VM disk (not local RAM)
```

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
python -m venv ~/.venvs/freehost
~/.venvs/freehost/bin/python -m pip install -e ".[dev]"
```

## Quick start

```bash
export FREEHOST_RUNTIME=colab
export FREEHOST_COLAB_BIN="$HOME/.local/bin/colab"
~/.venvs/freehost/bin/freehost serve
```

Provisioning runs in the background so the API answers immediately:

```bash
curl http://127.0.0.1:8787/health
# {"status":"starting","runtime":"colab",...}

# when status becomes "ready":
curl http://127.0.0.1:8787/v1/models

curl -N http://127.0.0.1:8787/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-1.5b-instruct",
       "messages":[{"role":"user","content":"hello"}],
       "stream":true}'
```

`freehost status` prints the live Colab session hardware. `freehost down` stops the
managed session.

Measure streaming and see remote-side timings:

```bash
python scripts/measure_stream.py
```

## Harness configuration

### OpenCode

OpenCode 1.x uses the `provider` map; OpenCode 2 uses `providers`. Both are in
`examples/`. Merge the one that matches your installed version into
`~/.config/opencode/opencode.jsonc` and keep the rest of the file. OpenCode 1.x:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "freehost/qwen2.5-1.5b-instruct",
  "provider": {
    "freehost": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "FreeHost",
      "options": {
        "baseURL": "http://127.0.0.1:8787/v1",
        "apiKey": "freehost-local"
      },
      "models": {
        "qwen2.5-1.5b-instruct": {
          "name": "Qwen2.5 1.5B Instruct (Colab)"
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
  "model": "freehost/qwen2.5-1.5b-instruct",
  "providers": {
    "freehost": {
      "name": "FreeHost",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8787/v1",
        "apiKey": "freehost-local"
      },
      "models": {
        "qwen2.5-1.5b-instruct": {
          "name": "Qwen2.5 1.5B Instruct (Colab)"
        }
      }
    }
  }
}
```

Config reloads live. Run `/models`, pick `FreeHost`, and use it normally. The
`apiKey` value is ignored by FreeHost; it exists only because the provider package
expects a credential field.

Verified with OpenCode 1.18.35: `opencode run -m
freehost/qwen2.5-1.5b-instruct "..."` returned a real completion in 18.8 s, and the
request appeared in the FreeHost log as `POST /v1/chat/completions`.

### Claude Code

Claude Code speaks the Anthropic Messages API, which FreeHost serves at
`/v1/messages`:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export ANTHROPIC_AUTH_TOKEN=freehost-local
export ANTHROPIC_MODEL=qwen2.5-1.5b-instruct
claude
```

`examples/claude-code.env` contains the full set, including
`ANTHROPIC_SMALL_FAST_MODEL` and `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC`.

Verified with Claude Code 2.1.337: `claude -p "..." --max-turns 1` returned the
model's answer in 5.1 s with exit code 0. Claude Code warns that it does not know
the context window for a non-Claude model ID; the request still succeeds.

The adapter is text-only: tool use is not translated, so Claude Code features that
require tools will not work. See [Limitations](#limitations).

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `FREEHOST_HOST` | `127.0.0.1` | Local API bind address |
| `FREEHOST_PORT` | `8787` | Local API port |
| `FREEHOST_RUNTIME` | `mock` | `mock` or `colab` |
| `FREEHOST_COLAB_BIN` | `colab` | Path to the Colab CLI |
| `FREEHOST_COLAB_SESSION` | `freehost` | Managed session name |
| `FREEHOST_COLAB_GPU` | `T4` | `T4`, `L4`, `G4`, `A100`, `H100` |
| `FREEHOST_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | Hugging Face repo |
| `FREEHOST_MODEL_ID` | `qwen2.5-1.5b-instruct` | ID exposed by the local API |
| `FREEHOST_REMOTE_PORT` | `18080` | Loopback port on both ends |
| `FREEHOST_SSH_KEY` | `~/.ssh/id_ed25519` | Key used for the SSH proxy |
| `FREEHOST_BOOT_TIMEOUT` | `300` | Seconds to wait for the model |
| `FREEHOST_REQUEST_TIMEOUT` | `300` | Per-request streaming timeout |

`FREEHOST_RUNTIME=mock` keeps the deterministic offline runtime used by tests.

## Verified against a real runtime

Run on 2026-12-09/10 with `google-colab-cli` 0.8.1, a T4 session, and
`Qwen/Qwen2.5-1.5B-Instruct` (fp16, Transformers 5.24.1, torch 2.14.1+cu130):

| Measurement | Result |
|---|---|
| Cold provision to ready (fresh session, model download + load) | 64 s wall, 45 s model load |
| VRAM after load | 3.2 GB of 14.9 GB |
| Time to first token through the local API | 2.4 s |
| Remote decode throughput | 21.5 tokens/s (96-token reply) |
| Streaming granularity | 86 incremental chunks |
| Client cancellation | closed after 5 chunks in 1.2 s; next request returned `ok` |
| Anthropic `/v1/messages` stream | 16 events, first delta at 1.0 s |
| OpenCode 1.18.35 end-to-end | 18.8 s for a one-sentence prompt |
| Claude Code 2.1.337 end-to-end | 5.1 s, exit 0 |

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

- **One model, text only.** No images, audio, embeddings, or tool-call translation.
- **Free-tier Colab allows one SSH session.** A one-shot `colab ssh` command fails
  while the tunnel is open (`HTTP 429`). FreeHost therefore launches the agent and
  runs diagnostics through the Jupyter kernel, not a second SSH session. If a
  previous SSH client died, `colab ssh --force` clears the stale session.
- **No streaming tool calls.** Claude Code and OpenCode tool use depends on
  structured tool-call deltas that the adapter does not emit.
- **Colab sessions expire.** Recovery currently means restarting FreeHost; the
  tunnel is restarted automatically, but a stopped VM needs reprovisioning.
- **Colibri was evaluated and rejected for this proof.** It targets very large MoE
  models, requires roughly 22 GB of disk and a C/CUDA/Vulkan build, and is not a
  simple path for a 1.5B model on a T4. Transformers is the implemented engine.
- **Self-signed/in-memory keyring.** On a headless WSL box the OAuth token lives in
  a plaintext keyring file; protect it like any other credential.

## Security principles

- Never commit Google credentials, Hugging Face tokens, API keys, or runtime
  secrets. `.env`, tokens, and keys are gitignored.
- Bind to `127.0.0.1` by default and warn on anything else.
- Keep control-plane OAuth separate from the inference bearer token.
- Do not log prompts, completions, or credentials.
- No public tunnel. The remote agent listens on loopback and requires a bearer
  token.

## Roadmap

1. ~~Local streaming contract.~~ Done (mock runtime).
2. ~~Colab CLI harness.~~ Done (detect, auth state, provision, inspect, stop).
3. ~~Remote runtime bootstrap.~~ Done (upload, env, health, restart).
4. ~~Secure transport.~~ Done (authenticated SSH-over-WebSocket loopback forward).
5. ~~End-to-end streaming.~~ Done for text; see measurements above.
6. Local runtime behind the same `Runtime` interface — future.
7. Tool-call and multimodal translation — future.
8. Better recovery from expired Colab sessions — future.

## License

TBD. No license is granted until one is selected.
