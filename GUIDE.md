# NeuralForge 0.4.0 · User Guide

One Rust executable serves a 10-tab browser workbench (including a neural trainer and Ollama-compatible model runtime), a SafeTensors/GGUF weight inspector, and an OpenAI + Ollama-compatible gateway. It runs offline CLI operations without a server, Python, or cloud account. Build from the repository root with `cargo build --release --locked`. The primary tested target is x86-64 Windows.

## Start here

Open PowerShell in `target/release` after building:

```powershell
.\neuralforge.exe
```

Select **2** for the GUI, **1** for CLI help, or **3** to keep choosing at launch. You can also run `.\neuralforge.exe gui` directly. Visit **http://127.0.0.1:8080/** in your browser and enter the session key printed in the terminal. Keep that terminal open (`Ctrl+C` stops the service; use `gui --port 8081` if 8080 is busy).

- **Playground**: Send chat completions or embeddings (`mock`, `local`, `backup`, `auto`, registered native models, or enabled cloud aliases). Expand **Request parameters** for streaming SSE, system prompt, temperature, and max tokens. Remote `https://` routes require confirmation in the browser.
- **Models & Trainer**: Import local `.gguf` files (or pull `https://huggingface.co/.../*.gguf`), create custom system-prompt aliases, chat via the pure-Rust GGUF/TinyGPT runtime (`/api/chat`), or train `TinyGPT` / `MLP` neural nets directly in the browser with live Canvas loss curves.
- **Workbench**: Search (`Ctrl+K`) and run all 37 local analyses on UTF-8 inputs up to 256 KiB, view charts/tables/curves, save content-addressed reports (word previews are stripped from context reports), and export JSON.
- **Evaluations & Benchmarks**: Score 1–20 JSONL cases or time 1–20 serial requests against `mock` or enabled `local` (cloud targets are excluded from batch runs and benchmarks).
- **Experiments**: Compare two saved reports with matching kind and engine version; matching `input_sha256` confirms identical input bytes.
- **Diagnostics & Activity**: View CPU/OS info, test local discovery, inspect per-route latency/error/token summaries, export JSON, or clear history.
- **Providers**: Configure a trusted `127.0.0.1` server, select startup mode and routing policy (`local-only`, `free-only`, `allow-paid-fallback`), and inspect the supported free/open provider directory and env variable names.

## CLI

Use `--json` for compact output, `--quiet` to suppress normal output, and `--help` at any level. Invalid arguments exit with `2`, operating errors with `1`. With no command in CI or redirected stdin, the binary prints active config.

```powershell
.\neuralforge.exe mode both
.\neuralforge.exe config
.\neuralforge.exe catalog
.\neuralforge.exe doctor
.\neuralforge.exe inspect .\model.safetensors
.\neuralforge.exe inspect .\model.gguf
.\neuralforge.exe analyze dataset .\examples\records.jsonl --save
.\neuralforge.exe reports
.\neuralforge.exe replay <REPORT_ID> .\examples\records.jsonl
.\neuralforge.exe export <REPORT_ID>
.\neuralforge.exe train gpt .\corpus.txt --steps 150 --save-as my-gpt
.\neuralforge.exe train mlp .\data.jsonl --task classification --steps 150
.\neuralforge.exe model import .\model.gguf --name llama-local
.\neuralforge.exe model list
.\neuralforge.exe model show llama-local
.\neuralforge.exe model create llama-coder --from llama-local --system "You are a concise Rust assistant."
.\neuralforge.exe run my-gpt "Hello"
.\neuralforge.exe gateway providers
.\neuralforge.exe gateway models
.\neuralforge.exe gateway chat mock "Hello"
.\neuralforge.exe gateway embed mock "Test input"
.\neuralforge.exe gateway evaluate mock .\examples\cases.jsonl --save
.\neuralforge.exe gateway benchmark mock --runs 5 --save
.\neuralforge.exe gateway stats
.\neuralforge.exe gateway usage
.\neuralforge.exe gateway clear-usage
```

All 37 tools are listed in [gui/catalog.json](gui/catalog.json) and by `neuralforge catalog`. Module-specific schemas and limits are documented in [RESEARCH.md](RESEARCH.md), [LAB.md](LAB.md), [INSPECT.md](INSPECT.md), and [BACKENDS.md](BACKENDS.md).

### Local, backup, and remote providers

`local-only` is the default policy. Stop CLI-modified state or let GUI changes apply immediately in the running process:

```powershell
.\neuralforge.exe gateway local MODEL_ID --port 11434
.\neuralforge.exe gateway discover
.\neuralforge.exe gateway health
.\neuralforge.exe gateway policy local-only
.\neuralforge.exe gateway chat local "Hello"
.\neuralforge.exe gateway disable
```

- **Local & Backup**: `local` targets `http://127.0.0.1:<port>/v1`. Set `NEURALFORGE_BACKUP_PORT` and `NEURALFORGE_BACKUP_MODEL` for a second loopback server (`backup`).
- **Remote providers (opt-in via env vars only)**: `openrouter`, `groq`, `openai` (+ `NEURALFORGE_OPENAI_EMBEDDING`), `gemini` (+ `NEURALFORGE_GEMINI_EMBEDDING`), `mistral`, `cerebras`, `cohere`, `huggingface`, and `nvidia`. Each requires `NEURALFORGE_<PROVIDER>_KEY` and `NEURALFORGE_<PROVIDER>_MODEL`.
- **Policy behavior**:
  - `local-only`: Only `mock`, `local`, and `backup` are exposed.
  - `free-only`: Adds OpenRouter models ending in `:free` (or providers explicitly tagged `NEURALFORGE_<PROVIDER>_FREE=1`).
  - `allow-paid-fallback`: Exposes all configured cloud adapters.
- **Chain routing (`auto`)**: Set `NEURALFORGE_CHAIN=local,backup,openrouter` (and optionally `NEURALFORGE_CHAIN_STRATEGY=round-robin` instead of `priority`). Only `auto` chat retries the next route, and only on upstream HTTP `429` or `503`. Timeouts (`504`) never replay.

### Using Google Colab GPU models

See [colab/NeuralForge_GPU_Server.ipynb](colab/NeuralForge_GPU_Server.ipynb) to launch an OpenAI-compatible `llama_cpp.server` on a Colab GPU and bridge its port to `127.0.0.1:11434` on Windows.

### API and privacy

- **Auth & Sessions**: Public routes are `/`, `/app.js`, `/style.css`, `/health`, and `/ready`. All `/v1/*` and `/api/*` routes require `Authorization: Bearer <key>`. Interactive sessions rotate on restart and expire after 24 hours. Set `NEURALFORGE_KEY` (32–256 graphic ASCII chars) for headless/quiet startup. Optionally set `NEURALFORGE_INFERENCE_KEY` to grant `/v1/*`-only inference access without admin `/api/*` access.
- **Boundaries**: `Host` and `Origin` must match the bound loopback address. POST `/v1/*` requires `application/json`. Request bodies cap at 1 MiB; upstream JSON/SSE responses cap at 8 MiB. Upstream redirects and system proxies are disabled; client gateway keys are never forwarded upstream.
- **Data storage**: State lives in `NEURALFORGE_HOME` (or `~/.neuralforge`). `usage.json` stores route/status/latency/token counts without prompt or response text. Saved reports are plaintext JSON under `reports/`, strip `context` word previews, and reject common credential prefixes or active `NEURALFORGE_*_KEY` values.

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1",
                api_key=os.environ["NEURALFORGE_KEY"], max_retries=0)
print([m.id for m in client.models.list()])
for chunk in client.chat.completions.create(
    model="mock", messages=[{"role": "user", "content": "Hello"}], stream=True
):
    print(chunk.choices[0].delta.content or "", end="")
print(len(client.embeddings.create(model="mock", input="Hello").data[0].embedding))
```

## Build and verify

From the repository root:

```powershell
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
node --check gui/app.js
cargo test --locked
cargo build --release --locked
$env:NF_BIN = (Resolve-Path target/release/neuralforge.exe).Path
python tests/cli_test.py
python tests/contracts.py
python tools/test_offline_ml.py
python tests/integration.py
```

See [CREDITS.md](CREDITS.md) for project inspirations and [VERIFICATION.md](VERIFICATION.md) for observed test scope and limitations.
