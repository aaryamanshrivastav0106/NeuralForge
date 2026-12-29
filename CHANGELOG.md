# Changelog

## 0.4.0 · Pure-Rust neural network trainer & Ollama-compatible local runtime

- **Pure-Rust Neural Network Trainer (`src/trainer.rs`, `neuralforge train`, GUI **Trainer**)**:
  - **TinyGPT**: Autoregressive causal Transformer LM (compact byte vocab, token+pos embeddings, Pre-LayerNorm, multi-head causal self-attention, GELU FFN, full analytical backpropagation, AdamW, gradient clipping, cosine LR schedule, incremental UTF-8 generation, and L2-normalized mean-pooled embeddings).
  - **MLP**: Multi-layer perceptron for regression (MSE) and multi-class classification (Softmax cross-entropy) with `relu`/`gelu`/`tanh`/`sigmoid`, feature standardization, and AdamW.
  - Verified with central finite-difference numerical gradient checks across all layers and parameters.
- **Ollama-Compatible GGUF Runtime & Model Registry (`src/runtime.rs`, `neuralforge model`, `neuralforge run`, GUI **Models**)**:
  - Pure-Rust GGUF v2/v3 transformer inference engine supporting LLaMA/Qwen2/Mistral-style weights (`RMSNorm`, `RoPE` normal & NeoX, GQA causal attention, `SwiGLU`, KV cache), BPE/SentencePiece tokenization, and `F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`/`Q4_1`/`Q4_K`/`Q6_K`/`I8`/`I16`/`I32` dequantization.
  - Local model registry under `NEURALFORGE_HOME/models/` (`import`, opt-in Hugging Face `.gguf` `pull`, `create` aliases, `show`, `list`, `rm`), interactive `neuralforge run` terminal REPL, and Ollama-compatible HTTP endpoints (`GET /api/tags`, `POST /api/show`, `POST /api/generate`, `POST /api/chat`, `POST /api/embed`, `POST /api/embeddings`, `POST /api/create`, `DELETE /api/delete`, `POST /api/models/import`, `POST /api/models/pull`, `POST /api/train`).
  - Registered local GGUF & TinyGPT models automatically expose OpenAI-compatible `/v1/chat/completions` (JSON + SSE streaming) and `/v1/embeddings`.
- **Upgraded Project Site (`docs/`)**: Updated [GitHub Pages](https://aaryamanshrivastav0106.github.io/NeuralForge/) with interactive 37-tool filtering, trainer/runtime walkthroughs, and SEO metadata (`robots.txt`, `sitemap.xml`, JSON-LD).

## 0.3.0 · Full AI/ML research workbench & free LLM API gateway

- **37 built-in offline tools** across 11 categories in both CLI (`neuralforge analyze <kind>`) and the browser Workbench (`gui/catalog.json`):
  - **Statistical & Eval Suite (`src/stats_eval.rs`)**: `calibration` (ECE, MCE, Brier, log loss, reliability bins), `roc-pr` (AUROC, PR-AUC, threshold curves), `significance` (exact McNemar's test + paired bootstrap CI + Cohen's d), `text-metrics` (BLEU-1..4, ROUGE-1/2/L, Jaccard, Levenshtein), `rag-eval` (offline lexical grounding/relevance/precision/recall/redundancy proxy), `json-schema` (bounded structured output validator), and `prompt-diff` (multi-model rubric regression diff).
  - **Data Curation, Search & Safety (`src/data_safety.rs`)**: `dedup` (exact + MinHash Jaccard clustering), `contamination` (train/eval n-gram & near-match leakage), `pii-safety` (PII/Luhn/secret + prompt-injection heuristic scanner with zero raw-value echoing), `bm25` (Okapi BM25 ranking + retrieval metrics), `chunking` (fixed/sentence/paragraph + `tiktoken-rs` budget stats), and `text-stats` (Unicode scripts, entropy, TTR, `cl100k_base` vs `o200k_base` comparison).
  - **Model Ops & Binary Inspection (`src/model_ops.rs`)**: `vram` (weights + GQA KV-cache + activations), `lora` (LoRA/QLoRA memory & rank sweep), `scaling` (Chinchilla `6ND` / `20N` compute & GPU hours), `quant-compare` (F32 to Q2_K bandwidth & size table), `hpo` (trial ranking, Spearman/Pearson correlations, top-quartile ranges, Pareto frontier), `trace` (span p50/p95/p99, orphan & cycle detection), plus **GGUF v2/v3 inspection** in `neuralforge inspect <file>` alongside SafeTensors.
- **Expanded Gateway & Free-Tier Provider Templates (`src/providers.rs`, `src/gateway.rs`)**:
  - Added opt-in compile-time HTTPS routes for Google Gemini (`gemini`, `gemini-embed`), Mistral (`mistral`), Cerebras (`cerebras`), Cohere (`cohere`), Hugging Face Router (`huggingface`), and NVIDIA NIM (`nvidia`), alongside `openrouter`, `groq`, `openai`, `openai-embed`, `backup`, `local`, and `mock`. `local-only` remains the default.
  - Added `NEURALFORGE_CHAIN_STRATEGY=round-robin|priority`, `NEURALFORGE_<PROVIDER>_FREE=1`, `/health` and `/ready` semaphore bypass, `GET /api/providers`, `GET /api/stats`, `DELETE /api/usage`, and CLI `gateway providers`, `gateway stats`, `gateway clear-usage`.
- **Upgraded Browser GUI (`gui/`)**:
  - Tool search (`Ctrl+K`), interactive Canvas/SVG charts (reliability diagram, ROC/PR curves, VRAM breakdown, quant bars, BM25 scores, HPO progression, trace waterfall, safety severity bars, chunk histogram), Playground streaming & request parameters, Provider directory with copyable env snippets, and per-route Activity telemetry.
- **Python Offline ML Helper (`tools/offline_ml.py`)**:
  - Added `logreg`, `pca`, `hpo-grid`, and `synthetic-data` (stdlib-only, 19 unit tests).
- **Colab GPU Launcher (`colab/NeuralForge_GPU_Server.ipynb`)**:
  - Auto-detects Colab GPU VRAM and serves the largest quantized GGUF model via an OpenAI-compatible endpoint.

## 0.2.0 · Research workbench preview

- Added 14 analysis modes, a shared 18-tool catalog, UTF-8 import, charts, a confusion matrix, and JSON export.
- Added offline and local batch scoring, saved latency benchmarks, comparison, and runtime diagnostics.
- Added fixed remote provider destinations, an optional backup server, and explicitly ordered chat fallback.
- Added an optional inference-only key, 24-hour process session expiry, and JSON content-type validation.
- Added SafeTensors inspection and `tools/offline_ml.py` CPU regression/distillation helper.
