# Architecture

NeuralForge embeds its browser workbench assets (`gui/`) at compile time into one native Rust binary. The CLI and HTTP server share configuration, gateway routing, artifact verification, and all 37 analysis tools. Python is optional and used only by `tools/offline_ml.py` and the test suite.

| Component | Responsibility |
| --- | --- |
| [main.rs](src/main.rs) | Command parsing, first-run mode choice, SafeTensors/GGUF auto-dispatch, runtime startup |
| [config.rs](src/config.rs) | Versioned settings (`config.json`), model ID validation, state directory resolution |
| [providers.rs](src/providers.rs) | Fixed HTTPS provider allowlist, policy filtering, chain ordering (`priority`/`round-robin`), metadata catalog |
| [gateway.rs](src/gateway.rs) | Loopback HTTP server, OpenAI `/v1/*` + Ollama `/api/*` endpoints, admin vs inference auth, 24h session expiry, streaming, fallback, usage telemetry, batch eval & benchmarks |
| [trainer.rs](src/trainer.rs) | Pure-Rust `TinyGPT` causal transformer and `MLP` trainer with analytical backprop, AdamW, finite-diff checked gradients, streaming generation, and embeddings |
| [runtime.rs](src/runtime.rs) | Ollama-compatible local model registry (`models/`) and pure-Rust GGUF v2/v3 transformer inference engine (`RMSNorm`, `RoPE`, GQA, `SwiGLU`, KV cache, `F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`/`Q4_1`/`Q4_K`/`Q6_K`) |
| [analysis.rs](src/analysis.rs) | Shared 37-tool registry and core dataset, context, evaluation, and vector analyses |
| [research.rs](src/research.rs) | Classification, regression, retrieval, nearest neighbors, embedding drift, SHA-256 dataset split |
| [lab.rs](src/lab.rs) | Training replay, distillation overlap, k-means clustering, prompt-suite comparison |
| [stats_eval.rs](src/stats_eval.rs) | Calibration (ECE/MCE/Brier), ROC/PR curves, McNemar + bootstrap significance, BLEU/ROUGE/Levenshtein, lexical RAG audit, JSON Schema validator, prompt-diff |
| [data_safety.rs](src/data_safety.rs) | MinHash deduplication, n-gram contamination, PII/secret & prompt-injection scanner, BM25, chunking, corpus text-stats |
| [model_ops.rs](src/model_ops.rs) | VRAM/KV-cache, LoRA memory, Chinchilla scaling, quantization table, HPO studies, trace spans, GGUF v2/v3 inspector |
| [workflows.rs](src/workflows.rs) | `tiktoken-rs` token budgets, reciprocal rank fusion, extension manifest check, bounded pipelines |
| [inspect.rs](src/inspect.rs) | Strict bounded SafeTensors header validator and streaming SHA-256 inspector |
| [artifacts.rs](src/artifacts.rs) | Content-addressed report store, credential exclusion, context preview sanitization, index & replay |
| [gui](gui/) | Embedded CSP-compliant browser workbench (`index.html`, `app.js`, `style.css`, `catalog.json`) |
| [tools](tools/) | Optional stdlib-only Python ML helper (`offline_ml.py`) and unit tests |

## Trust boundaries & remote data flow

- **Local-only default**: No external network calls occur unless you explicitly enable a non-local policy and provide `NEURALFORGE_<PROVIDER>_KEY` + `NEURALFORGE_<PROVIDER>_MODEL` environment variables (or configure `local`/`backup` pointing to a loopback relay).
- **Fixed destinations**: HTTP settings (`PUT /api/config`) never accept URLs or API keys. Cloud destinations are fixed compile-time HTTPS URLs.
- **Auth separation**: `NEURALFORGE_KEY` grants admin access (`/api/*` and `/v1/*`). `NEURALFORGE_INFERENCE_KEY` restricts callers to `/v1/*` only. Both are compared in constant time (`subtle::ConstantTimeEq`) and expire 24 hours after process start.
- **No upstream credential/redirect leakage**: Gateway keys are never sent upstream. Upstream redirects and system proxies are disabled (`reqwest` `.no_proxy()` and `.redirect(Policy::none())`). Upstream error bodies are never echoed to clients.
- **Report privacy**: `usage.json` stores no prompt/response bodies. Saved reports strip `context.token_preview`, scan for credential patterns before writing, and hash the entire file with SHA-256. However, saved reports are plaintext on disk—protect `NEURALFORGE_HOME`.
- **Non-goals & honest caveats**: `rag-eval` and `pii-safety` are deterministic offline lexical/heuristic tools, not LLM-as-judge or full DLP guarantees. `vram`, `lora`, `scaling`, and `quant-compare` report analytical estimates, not profiled hardware benchmarks.

## Next milestones

- Benchmark and verify live streaming/concurrency against GPU-backed `llama-server` and `vLLM` instances (including bridged Colab runtimes).
- Support multi-shard SafeTensors (`.index.json`) and split GGUF inspection.
- Add optional per-provider token/rate budgeting and cost tracking based on provider-reported usage.
- Cross-platform release packaging and verification on Linux and macOS.
