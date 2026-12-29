# Backends and Optional Offline ML Tooling

NeuralForge's core Rust executable (`neuralforge`) requires no Python interpreter at runtime and keeps **`local-only`** as its default policy.

## Gateway routes

| Route | Activation | Behavior |
| --- | --- | --- |
| `mock` | Always built in | Offline echo and 32-dimension byte histograms for protocol testing. Does not perform language inference. |
| `local` | `gateway local` or GUI Providers | Opt-in OpenAI-compatible HTTP client targeting `127.0.0.1:<port>/v1`. |
| `backup` | `NEURALFORGE_BACKUP_PORT` + `NEURALFORGE_BACKUP_MODEL` | Second loopback server on `127.0.0.1` used standalone or in `NEURALFORGE_CHAIN`. |
| `openrouter`, `groq`, `openai`, `openai-embed`, `gemini`, `gemini-embed`, `mistral`, `cerebras`, `cohere`, `huggingface`, `nvidia` | Explicit `NEURALFORGE_<PROVIDER>_KEY` + `NEURALFORGE_<PROVIDER>_MODEL` (+ policy) | Fixed compile-time HTTPS destinations. Disabled under `local-only`. `free-only` enables OpenRouter `:free` variants (or providers explicitly tagged `NEURALFORGE_<PROVIDER>_FREE=1`). `allow-paid-fallback` enables all configured providers. |
| `auto` | `NEURALFORGE_CHAIN` (comma-separated aliases) | Ordered chat routing (`priority` default or `NEURALFORGE_CHAIN_STRATEGY=round-robin`). Retries next route only on upstream HTTP `429` or `503`; timeouts (`504`) never replay. |

Run `neuralforge gateway providers` (or open **Providers** in the GUI) to inspect all provider templates, base URLs, and environment variable names. No secret values are ever displayed or stored in `config.json`.

## Optional helper: `tools/offline_ml.py`

[tools/offline_ml.py](tools/offline_ml.py) is an optional, standalone Python 3 CLI that uses the **standard library only**. It performs **no subprocess execution**, **no external network requests**, and **no third-party imports**.

### Subcommands

| Subcommand | Input schema (UTF-8 JSONL / flags) | Output | What it does |
| --- | --- | --- | --- |
| `train` | `{"x": [numbers], "y": number}` | JSONL metrics (`step`, `loss`, `val_loss`, `task`) + optional `--weights-out` | Deterministic CPU batch gradient descent minimizing MSE for multivariate linear regression (with optional `--l2`). |
| `distill` | `{"x": [numbers], "teacher": number}` | JSONL metrics (`task: "distill"`) + optional `--weights-out` | Fits a linear student model by MSE gradient descent to offline precomputed numeric teacher labels. |
| `logreg` | `{"x": [numbers], "y": 0\|1}` | JSONL metrics (`step`, `loss`, `accuracy`, `val_loss`, `val_accuracy`, `task: "logreg"`) + optional `--weights-out` | Deterministic CPU binary logistic regression with numerically stable sigmoid/BCE and optional `--l2`. |
| `pca` | `{"x": [numbers]}` | JSON report (`mean`, `explained_variance`, `explained_variance_ratio`, `vectors`, `projected`) | Deterministic power-iteration PCA with double Gram-Schmidt re-orthogonalization and Hotelling deflation. |
| `hpo-grid` | `{"x": [...], "y": ...}` + `--lrs` / `--l2s` | JSONL trial rows (`trial_id`, `params`, `score`, `duration_s`, `state`) | Grid search over `linear` or `logreg`; pipe straight into `neuralforge analyze hpo -`. |
| `synthetic-data` | `--preset linear\|classification\|clusters\|rag-cases` | Reproducible JSONL dataset | Seeded dataset generator for testing NeuralForge analyzers and training scripts. |
| `diagnostics` | None | JSON report (`--pretty` optional) | Reports Python/OS metadata, CPU count, best-effort RAM, and `shutil.which` / `importlib.util.find_spec` booleans. |

### Usage examples

```sh
python tools/offline_ml.py synthetic-data --preset linear --rows 100 --features 2 --out data.jsonl
python tools/offline_ml.py train data.jsonl --steps 100 --lr 0.01 --val-split 0.2 --seed 42 --weights-out weights.json | neuralforge analyze dataset -
python tools/offline_ml.py logreg class_data.jsonl --steps 100 --lr 0.1 --l2 0.01 --weights-out logreg.json
python tools/offline_ml.py pca data.jsonl --components 2 --pretty
python tools/offline_ml.py hpo-grid data.jsonl --task linear --lrs 0.001,0.01,0.05 --l2s 0,0.01 | neuralforge analyze hpo -
python tools/offline_ml.py diagnostics --pretty
```

## Bounds, validation, and privacy

- **Resource bounds:** `MAX_INPUT_BYTES = 1 MiB` (read bounded via `read(max_bytes + 1)`), `MAX_ROWS = 10,000`, `MAX_FEATURES = 256`, `MAX_STEPS = 5,000`, `MAX_LR = 100.0`, `MAX_OPS = 25,000,000`, `MAX_ABS_VALUE = 1e100`.
- **Strict JSONL validation:** Rejects invalid UTF-8, malformed JSON, excessive nesting, non-object rows, duplicate JSON keys, missing required fields, empty or ragged `x` arrays, booleans/strings/nulls in numeric fields, `NaN`, `Infinity`, and float64 overflow.
- **No-overwrite outputs:** File output flags (`--weights-out`, `--metrics-out`, `--out`) require an existing parent directory, distinct paths, and exclusive creation (`open(..., "x")`); existing files and symlinks are never overwritten.
- **Limitations:** Pure-Python CPU execution only (`capabilities.gpu_verified` is always `false`). Finding external binaries/modules in `diagnostics` checks PATH/importability only and does not run them or verify GPU drivers.
