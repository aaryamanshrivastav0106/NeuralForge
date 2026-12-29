![NeuralForge — Local AI workbench](docs/cover.svg)

<p align="center">
  <a href="https://aaryamanshrivastav0106.github.io/NeuralForge/"><b>Project site</b></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="GUIDE.md">User guide</a> ·
  <a href="GUIDE.md#api-and-privacy">API &amp; privacy</a> ·
  <a href="PLAN.md">Architecture</a> ·
  <a href="CREDITS.md">Credits &amp; references</a>
</p>

**NeuralForge is a local-first AI/ML engineering workbench, neural network trainer, and Ollama/OpenAI-compatible LLM runtime written in Rust.** One compiled executable powers a pure-Rust TinyGPT/MLP trainer, a GGUF transformer inference engine, a 37-tool offline research CLI, a SafeTensors/GGUF inspector, a multi-provider gateway, and an embedded browser studio.

Start with the built-in **offline mock** to test integrations without a model download or cloud key, attach a **local** OpenAI-compatible server (`llama-server`, `Ollama`, `vLLM`, or a forwarded Colab GPU runtime), or opt into configured free-tier/cloud endpoints with explicit routing policies. Design inspirations and open-source attributions are documented in [CREDITS.md](CREDITS.md).

| I want to… | Start here |
| --- | --- |
| Train a TinyGPT Transformer or MLP in pure Rust | `neuralforge train gpt corpus.txt --save-as my-gpt` |
| Run local GGUF or trained models (Ollama-style) | `neuralforge model import model.gguf --name local-llm` → `neuralforge run local-llm` |
| Test chat, streaming, embeddings, or free LLM APIs | [Local & multi-provider gateway](#local--multi-provider-llm-gateway) |
| Run 37 offline eval, stats, safety, RAG & model-ops checks | [37 built-in research tools](#37-built-in-research-tools) |
| Inspect SafeTensors or GGUF weights without loading tensors | `neuralforge inspect <model.safetensors\|model.gguf>` |
| Measure latency, batch-score prompts & compare runs | [Benchmarking, evaluation & history](#benchmarking-evaluation-and-history) |
| Train linear/logistic models, PCA, or HPO grids in Python | [Optional Python ML helper](BACKENDS.md) |
| Run everything in the browser | [Launch the workbench](#quick-start) |

![A mock chat request and its response in the NeuralForge Playground](docs/playground.png)

## Quick start

Install a current stable [Rust toolchain](https://rustup.rs/). From a terminal:

```sh
git clone https://github.com/aaryamanshrivastav0106/NeuralForge.git
cd NeuralForge
cargo build --release --locked
cargo run --release --locked -- gui
```

Open **http://127.0.0.1:8080/** and enter the session key printed in the terminal. In **Playground**, select `mock`, enter a message, and press **Ctrl + Enter**. Stop the gateway with **Ctrl + C**.

Prefer the terminal? Try the mock provider or any analyzer without starting the web server:

```sh
cargo run --release --locked -- gateway chat mock "Hello"
cargo run --release --locked -- catalog
cargo run --release --locked -- doctor
```

## Local & multi-provider LLM gateway

Point your OpenAI-compatible client at `http://127.0.0.1:8080/v1` and pass the session key (or a restricted `NEURALFORGE_INFERENCE_KEY` for `/v1/*`-only access). See the [Python SDK example](GUIDE.md#api-and-privacy) for streaming and embeddings.

| Endpoint | Supported behavior |
| --- | --- |
| `GET /v1/models` | List active aliases enabled under your current routing policy (`local-only` by default). |
| `POST /v1/chat/completions` | Send text messages and receive JSON or a Server-Sent Events stream. |
| `POST /v1/embeddings` | Generate embeddings via `mock`, `local`, `backup`, `openai-embed`, or `gemini-embed`. |

Supported fixed-destination adapters (opt-in via environment variables; no keys are bundled):
- **Offline / Loopback:** `mock` (built-in), `local` (`127.0.0.1`), `backup` (`NEURALFORGE_BACKUP_PORT` + `NEURALFORGE_BACKUP_MODEL`).
- **Cloud / Free-Tier Compatible:** `openrouter` (`:free` variants supported under `free-only`), `groq`, `gemini` (+ `gemini-embed`), `mistral`, `cerebras`, `cohere`, `huggingface`, `nvidia`, and `openai` (+ `openai-embed`).
- **Chain routing (`auto`):** Configure order with `NEURALFORGE_CHAIN` and optional `NEURALFORGE_CHAIN_STRATEGY=round-robin`. Chat retries the next route only on upstream HTTP `429` or `503` (timeouts do not replay).

Run `neuralforge gateway providers` or open **Providers** in the GUI to see exact environment variable names and active status.

## 37 built-in research tools

All 37 tools run 100% offline in Rust (up to 256 KiB UTF-8 input) from both `neuralforge analyze <kind> <file>` and the browser **Workbench** (`Ctrl+K` to search):

- **Data & Retrieval:** `dataset`, `split` (SHA-256 80/10/10), `dedup` (exact + MinHash), `contamination` (n-gram & Jaccard leakage), `retrieval`, `fusion` (RRF), `bm25`, `rag-eval` (offline lexical grounding/relevance proxy).
- **Text & Safety:** `context`, `tokenizer` (`cl100k_base` / `o200k_base`), `text-stats` (entropy, TTR, Unicode scripts), `chunking` (`tiktoken-rs` budget stats), `pii-safety` (offline PII/Luhn/secret + prompt-injection heuristic scan without echoing matched text).
- **Evaluation & Statistics:** `evaluation`, `classification` (confusion matrix, macro/weighted F1), `regression` (MAE, RMSE, R²), `prompt-suite`, `prompt-diff` (assertions & regressions), `text-metrics` (BLEU-1..4, ROUGE-1/2/L, Levenshtein), `json-schema`, `calibration` (ECE, MCE, Brier, reliability bins), `roc-pr` (AUROC, PR-AUC), `significance` (exact McNemar's test + paired bootstrap CI).
- **Vectors, Training & Model Ops:** `embeddings`, `neighbors`, `embedding-diff`, `cluster` (deterministic k-means), `training`, `distill`, `hpo` (parameter correlations & Pareto frontier), `vram` (weights + GQA KV cache), `lora` (LoRA/QLoRA memory & rank sweep), `scaling` (Chinchilla `6ND`/`20N`), `quant-compare`, `trace` (span p50/p95/p99, orphan/cycle checks), `pipeline`, `manifest`.

```sh
cargo run --release --locked -- analyze dataset examples/records.jsonl
cargo run --release --locked -- analyze evaluation examples/predictions.jsonl
cargo run --release --locked -- analyze tokenizer examples/tokens.json
cargo run --release --locked -- analyze pipeline examples/pipeline.json --save
```

Append `--json` for compact output or `--save` to persist a content-addressed report under `reports/` (listing with `reports`, verifying with `reports <ID>`, reproducing with `replay <ID> <file>`, or exporting JSONL with `export <ID>`).

## Benchmarking, evaluation and history

```sh
cargo run --release --locked -- gateway evaluate mock examples/cases.jsonl --save
cargo run --release --locked -- gateway benchmark mock --runs 5 --save
cargo run --release --locked -- gateway stats
cargo run --release --locked -- gateway usage
```

- **Evaluations** score 1–20 JSONL prompt/expected cases against `mock` or an enabled `local` model without persisting prompt bodies.
- **Benchmarks** measure serial request latency (`median_ms`, `p95_ms`, `error_rate`, `requests_per_second`) and exclude cloud routes.
- **Activity** tracks request metadata (excluding prompts and responses) and supports JSON export or clearing (`gateway clear-usage`).

## Scope and trust boundaries

The gateway is designed for one trusted user on `127.0.0.1` (`Host` and `Origin` checked, payload limits enforced, upstream redirects and proxies disabled, no client credentials forwarded). Never expose the gateway port to a network. See [PLAN.md](PLAN.md), [GUIDE.md](GUIDE.md), [VERIFICATION.md](VERIFICATION.md), and [CREDITS.md](CREDITS.md) for architecture, test scope, and design attributions.
