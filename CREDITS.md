# Design references and attribution

NeuralForge uses its own pure-Rust routing, web interface, evaluation, statistics, safety scanning, memory modeling, and binary inspection code, plus an optional Python standard-library ML helper. These open-source projects informed workflows, metrics, and interoperability. GitHub popularity is a discovery signal, not a quality guarantee.

| Project | What informed NeuralForge |
| --- | --- |
| [FreeLLMAPI](https://github.com/tashfeenahmed/freellmapi) | A single API entry point with explicit model aliases and optional fallback. No bundled keys, token pooling, or quota guarantees. |
| [LiteLLM](https://github.com/BerriAI/litellm), [Portkey Gateway](https://github.com/Portkey-AI/gateway), and [Bifrost](https://github.com/maximhq/bifrost) | Provider adapters, OpenAI-compatible request boundary, priority/round-robin chain ordering, and visible routing decisions. |
| [Open WebUI](https://github.com/open-webui/open-webui) | Browser-based workspace with model selection, parameter controls, and local inference. |
| [MLflow](https://github.com/mlflow/mlflow), [Langfuse](https://github.com/langfuse/langfuse), and [Opik](https://github.com/comet-ml/opik) | Run comparison, local artifacts, request measurements, and trace span latency/cycle analysis. |
| [Promptfoo](https://github.com/promptfoo/promptfoo), [DeepEval](https://github.com/confident-ai/deepeval), and [Hugging Face Evaluate](https://github.com/huggingface/evaluate) | Reusable test cases, named metrics, assertion rubrics, paired evaluations, and regression tracking. |
| [EleutherAI LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) | Paired statistical comparison (McNemar's test and paired bootstrap confidence intervals). |
| [RAGAS](https://github.com/explodinggradients/ragas) | Decomposing RAG evaluation into faithfulness/grounding, relevance, context recall, precision, and redundancy. NeuralForge computes offline lexical overlap proxies rather than LLM-as-judge calls. |
| [NeuroLens Knowledge Retrieval Engine](https://github.com/udityamerit/NeuroLens-Knowledge-Retrieval-Engine) and [Qdrant](https://github.com/qdrant/qdrant) | Ranked document retrieval, reciprocal rank fusion, BM25 scoring, and nearby vector inspection in memory. |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) and [temperature_scaling](https://github.com/gpleiss/temperature_scaling) | Classification reports, regression metrics, ROC/PR curves, ECE/MCE calibration, reliability diagrams, deterministic clustering, and PCA/logistic regression baselines. |
| [DataTrove](https://github.com/huggingface/datatrove) and [datasketch](https://github.com/ekzhu/datasketch) | MinHash near-duplicate detection, train/eval n-gram contamination checks, and corpus profiling. |
| [Rebuff](https://github.com/protectai/rebuff) and [Presidio](https://github.com/microsoft/presidio) | Offline heuristic PII/secret detection and prompt-injection risk flagging without echoing matched values. |
| [Optuna](https://github.com/optuna/optuna) | Hyperparameter trial ranking, parameter correlation analysis, top-quartile ranges, and Pareto frontiers. |
| [llama.cpp](https://github.com/ggerganov/llama.cpp), [Ollama](https://github.com/ollama/ollama), [nanoGPT](https://github.com/karpathy/nanoGPT), [PEFT](https://github.com/huggingface/peft), [Unsloth](https://github.com/unslothai/unsloth), and [LLM-Tools](https://github.com/manuelescobar-dev/LLM-Tools) | GGUF v2/v3 tensor layout and quantization formats, local model registry & Ollama REST API conventions (`/api/tags`, `/api/chat`, `/api/generate`, `/api/show`, `/api/embed`), compact GPT transformer training patterns, KV-cache/GQA VRAM sizing, and LoRA memory estimates. |
| [SafeTensors](https://github.com/safetensors/safetensors) | File format for validating tensor ranges and reading storage metadata without executing code. |
| [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers) and [tiktoken](https://github.com/openai/tiktoken) | Distinguishing text encodings and plain word counts. The Rust dependency is [tiktoken-rs](https://github.com/zurawiki/tiktoken-rs). |

Several repositories use the NeuroLens name; the retrieval engine above is the relevant reference here. [wxian3/NeuroLens](https://github.com/wxian3/NeuroLens) was reviewed for context and its camera calibration workflow is not implemented.

## Protocols and dependencies

Cloud provider adapters target documented OpenAI-compatible endpoints:
- [OpenAI API](https://platform.openai.com/docs/api-reference/chat/create)
- [OpenRouter API](https://openrouter.ai/docs/api/reference/overview) & [free variants](https://openrouter.ai/docs/guides/routing/model-variants/free)
- [Groq compatibility](https://console.groq.com/docs/openai)
- [Google Gemini OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai)
- [Mistral API](https://docs.mistral.ai/api/)
- [Cerebras Inference](https://inference-docs.cerebras.ai/)
- [Cohere OpenAI compatibility](https://docs.cohere.com/docs/compatibility-api)
- [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers/index)
- [NVIDIA NIM](https://docs.api.nvidia.com/nim/)

Independently configured accounts and each provider's terms apply. [Cargo.toml](Cargo.toml) lists runtime dependencies and [Cargo.lock](Cargo.lock) pins exact versions. The optional training helper uses the Python standard library only. End-to-end tests use the OpenAI Python SDK and Playwright. This project is independent of all referenced maintainers.
