# Contributing

FreeHost runs on WSL2 (Ubuntu) or Linux/macOS; the Colab CLI does not support
native Windows. See the [README](README.md) for the full install and quick start.

## Development setup

```bash
git clone https://github.com/malcommathela/Freehost.git
cd Freehost
uv venv ~/.venvs/freehost
source ~/.venvs/freehost/bin/activate
uv pip install -e ".[dev]"
pytest
```

Python 3.10+ is required. CI runs the test suite on Linux for Python 3.10 and
3.12; the suite mocks the Colab CLI and the remote model, so it needs no Google
account, GPU, or network.

For a real-GPU smoke test, follow the "Manual smoke test" steps under
[Testing](README.md#testing). Only claim support in the docs for behaviour you
verified against a real runtime, and record exact versions and limits.

## Ground rules

- The local API binds `127.0.0.1` only. Do not add a way to expose it publicly.
- Never commit Google credentials, Hugging Face tokens, API keys, or runtime
  secrets (`.env`, tokens, and keys are gitignored). Keep the Colab OAuth
  control plane separate from the inference bearer token.
- Do not log prompts, completions, or credentials.
- Work on a branch and open a pull request; keep changes small and covered by
  the existing test suite.
- Update the README/docs in the same change when behaviour or setup changes.
