# NeuralForge 0.4.0 Verification

Tested on x86-64 Windows (`rustc 1.100.1`, `cargo 1.100.1`, `node v26.13.0`, `Python 3.13.17`). See [GUIDE.md](GUIDE.md#build-and-verify) to reproduce all checks.

| Check | Scope & Result |
| --- | --- |
| `cargo fmt --check` | Passed |
| `cargo clippy --all-targets --locked -- -D warnings` | Passed (0 warnings) |
| `node --check gui/app.js` & `node --check docs/site.js` | Passed |
| `cargo test --locked` | **67 passed, 0 failed** (core analysis, research, lab, stats/eval, data/safety, model-ops, TinyGPT & MLP finite-difference gradient checks and convergence, GGUF v3 + TinyGPT runtime/dequantization, SafeTensors + GGUF inspect, providers, workflows, and all 37 catalog examples) |
| `cargo build --release --locked` | Passed (`target/release/neuralforge.exe`) |
| `python tests/cli_test.py -v` | **4 passed, 0 failed** |
| `python tests/contracts.py -v` | **6 passed, 0 failed** (batch eval, replay/export, credential exclusion, routing policies, `429`/`503` fallback vs `504` no-replay, `NEURALFORGE_INFERENCE_KEY` isolation, `/api/providers`, `/api/stats`, `DELETE /api/usage`, GGUF v3 + SafeTensors `inspect`, all 37 `analyze` tools, and end-to-end CLI + HTTP Ollama `/api/tags`, `/api/show`, `/api/generate`, `/api/chat` NDJSON, `/api/embed`, `/v1/chat/completions` SSE, `/api/train`, `/api/create`, `/api/delete`) |
| `python tools/test_offline_ml.py -v` | **19 passed, 0 failed** (`train`, `distill`, `logreg`, `pca`, `hpo-grid`, `synthetic-data`, `diagnostics`, zero subprocess/network imports) |
| `git diff --check` | Passed |
| `python tests/integration.py` | **Not run in this environment** (`openai` and `playwright` Python packages are not installed in this sandboxed Python environment) |

Live cloud provider APIs, live GPU/Colab inference servers, and Linux/macOS targets were not tested in this run. These automated checks do not constitute an independent security audit.
