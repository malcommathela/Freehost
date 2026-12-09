# FreeHost

**FreeHost connects existing AI harnesses to local or remote model runtimes.**

FreeHost is a local-first model backend and compute-orchestration service. Users continue using the AI harnesses they already know—initial targets are **Claude Code** and **OpenCode**. FreeHost is not a coding-agent harness, IDE, chat UI, or replacement for those tools.

## User experience

1. User starts FreeHost locally (Windows support initially uses WSL2).
2. User configures a supported AI harness to use FreeHost as its model provider.
3. FreeHost selects a model runtime, provisions/monitors compute, and routes inference.
4. Generated output streams back to the harness.
5. The external harness retains its own agent loop, tools, approvals, filesystem/terminal access, and workflow.

## Architecture

```text
Claude Code / OpenCode / compatible clients
                    |
                    v
          Local FreeHost API (WSL2)
                    |
          Orchestration service
             +------+------+
             |             |
        Runtime harness   Harness compatibility
        + Colab CLI       + provider/API tests
        + Local runtime
             |
      Secure inference data plane
             |
        Colab instance
        + Colibri (candidate)
        + Hugging Face CLI
             |
      Hugging Face model storage
```

There are two meanings of harness:
- **External AI harnesses:** Claude Code, OpenCode, and other user-facing agent tools. FreeHost integrates with them; it does not reimplement them.
- **FreeHost runtime harness/adapters:** internal components that manage compute providers and inference servers, starting with Google Colab CLI and an optional local runtime.

## Principles

- Integrate with existing harnesses; do not build another agent.
- Keep the orchestration service local and provider-neutral.
- Use WSL2 as the initial Windows integration path.
- Treat Colab as the first compute provider, not the only one.
- Stream model output incrementally.
- Verify each harness independently; an OpenAI-compatible endpoint does not guarantee full feature compatibility.
- Be explicit that Colab sessions can expire, disconnect, or be preempted.

## Proof of concept

1. Integrate Google Colab CLI from WSL2 for authentication, provisioning, status, and teardown.
2. Bootstrap and health-check a remote inference server.
3. Establish a private, authenticated inference data path.
4. Stream real model output through FreeHost into OpenCode and Claude Code.
5. Verify required harness capabilities and document limitations.

The existing mock API is a development aid, not the goal. Prioritize the real Colab-backed end-to-end path. Do not assume Colab CLI authentication secures the inference API or that SSH ProxyCommand automatically provides HTTP port forwarding.

## Security

- Never commit provider credentials or tokens.
- Bind the local API to loopback by default.
- Do not expose unauthenticated public inference ports or tunnels.
- Keep control-plane credentials separate from inference data-plane credentials.
- Avoid logging prompts, completions, or secrets by default.

## Non-goals

- Building or replacing a coding-agent harness.
- Promising always-on production hosting through Colab.
- Assuming every harness supports identical API features.
- Assuming Hugging Face model weights are transparently streamed into local memory.

See [Architecture](docs/architecture.md) and [Harness compatibility](docs/harness-compatibility.md).

## License

Not selected yet.
