# NeuralForge Research Analysis Suite

`src/research.rs` provides an offline, pure in-memory evaluation and vector-analysis module exposed through a single bounded entrypoint matching `src/analysis.rs`:

```rust
pub fn analyze(kind: &str, text: &str) -> Result<serde_json::Value, String>
```

All six analyses enforce strict size, memory, and output bounds, avoid retaining or echoing raw user text (except validated short class/item labels), and return actionable error messages on invalid payloads.

## Supported Kinds

| Kind | Input Format | Primary Outputs |
| --- | --- | --- |
| `classification` | JSONL (`expected`, `actual` strings) | Confusion matrix, accuracy, per-class / macro / weighted precision, recall, F1 |
| `regression` | JSONL (`expected`, `actual` finite numbers) | MAE, RMSE, and R² (`null` when target variance is zero) |
| `retrieval` | JSONL (`relevant`, `ranked` string arrays, optional `k`) | Hit rate, MRR, precision, recall, nDCG, and `@1`/`@3`/`@5`/`@10` cutoffs |
| `neighbors` | JSON object (`query`, `vectors`, optional `k`) | Cosine top-`k` matches with index, optional short `id`, and similarity |
| `embedding-diff` | JSON object (`before`, `after` aligned vectors) | Cosine similarity bounds and drift (`1 - cosine`) summary percentiles |
| `split` | JSONL (arbitrary JSON objects) | Deterministic SHA-256 `80/10/10` train/validation/test assignments without raw rows |

## Global Limits and Privacy Rules

| Bound | Limit | Purpose |
| --- | --- | --- |
| `MAX_INPUT_BYTES` | `262,144` bytes (256 KiB) | Matches `src/analysis.rs` input ceiling |
| `MAX_CLASSES` | `64` distinct labels | Caps classification confusion matrix at `64 × 64` cells |
| `MAX_LABEL_CHARS` | `64` characters | Prevents long prompts or raw text in class labels or neighbor IDs |
| `MAX_VECTOR_DIM` | `16,384` elements | Bounds per-vector memory for high-dimensional embeddings |
| `DEFAULT_TOP_K` / `MAX_TOP_K` | `10` / `100` | Caps `neighbors` output size and candidate heap memory |
| `MAX_ROW_K` | `10,000` | Bounds optional per-row `k` in `retrieval` |
| `MAX_SPLIT_ASSIGNMENTS` | `1,024` entries | Bounds `split` JSON output size while keeping full aggregate counts |

- **No raw text leakage**: Extra JSON fields (such as `prompt`, `text`, `raw`, or `metadata`) are ignored and never copied into reports or error strings. Retrieval document IDs and `split` row keys/values are never emitted in reports.
- **Short labels only**: `classification` labels and optional `neighbors` item IDs (`"id"` or `"label"`) must be non-empty, control-character-free strings of at most 64 characters. Oversized labels return an error referencing only the line or index number.
- **Empty / all-invalid inputs**: Empty or whitespace-only inputs, unknown `kind` values, and JSONL inputs with zero valid rows return explicit `Err(String)` diagnostics.

---

## Exact Payload Contracts and Examples

### 1. `"classification"`

**Input (JSONL):** Each non-empty line must be a JSON object with non-empty string fields `"expected"` and `"actual"` (at most 64 characters, no control characters, at most 64 distinct labels total). Non-object or unparseable lines increment `malformed_rows`; objects missing valid string labels increment `invalid_rows`.

```jsonl
{"expected":"cat","actual":"cat","prompt":"hidden"}
{"expected":"cat","actual":"dog"}
{"expected":"dog","actual":"dog"}
```

**Output (JSON):** Zero denominators in per-class precision, recall, or F1 yield `0.0`. Macro averages are unweighted means across all observed labels; weighted averages weight by per-class `support`.

```json
{
  "kind": "classification",
  "rows": 3,
  "valid_rows": 3,
  "malformed_rows": 0,
  "invalid_rows": 0,
  "labels": ["cat", "dog"],
  "accuracy": 0.6666666666666666,
  "confusion_matrix": {
    "cat": { "cat": 1, "dog": 1 },
    "dog": { "cat": 0, "dog": 1 }
  },
  "per_class": {
    "cat": {
      "precision": 1.0,
      "recall": 0.5,
      "f1": 0.6666666666666666,
      "support": 2,
      "predicted": 1
    },
    "dog": {
      "precision": 0.5,
      "recall": 1.0,
      "f1": 0.6666666666666666,
      "support": 1,
      "predicted": 2
    }
  },
  "macro": {
    "precision": 0.75,
    "recall": 0.75,
    "f1": 0.6666666666666666
  },
  "weighted": {
    "precision": 0.8333333333333334,
    "recall": 0.6666666666666666,
    "f1": 0.6666666666666666
  }
}
```

---

### 2. `"regression"`

**Input (JSONL):** Each non-empty line must be a JSON object with finite numeric `"expected"` and `"actual"` values. Non-finite residuals or dynamic ranges that overflow `f64` return an error.

```jsonl
{"expected":1.0,"actual":1.5}
{"expected":2.0,"actual":2.0}
{"expected":3.0,"actual":2.5}
```

**Output (JSON):** `mae` and `rmse` use scaled/running accumulation to avoid overflow on large magnitudes. When all `expected` values are identical (zero target variance), `r2` is `null` while `mae` and `rmse` remain finite.

```json
{
  "kind": "regression",
  "rows": 3,
  "valid_rows": 3,
  "malformed_rows": 0,
  "invalid_rows": 0,
  "mae": 0.3333333333333333,
  "rmse": 0.408248290463863,
  "r2": 0.75
}
```

---

### 3. `"retrieval"`

**Input (JSONL):** Each non-empty line must be a JSON object with a non-empty `"relevant"` string array, a `"ranked"` string array, and an optional positive integer `"k"` (`1..=10000`). Duplicate IDs in `"relevant"` are deduplicated; duplicate IDs in `"ranked"` are credited only at their first occurrence so recall and nDCG never exceed `1.0`.

```jsonl
{"relevant":["doc1"],"ranked":["doc2","doc3","doc1"]}
{"relevant":["doc4"],"ranked":["doc4","doc5"]}
```

**Output (JSON):** Top-level `hit_rate`, `mrr`, `precision`, `recall`, and `ndcg` evaluate each row at its `"k"` field (or `ranked.len()` when `"k"` is omitted). `at_k` always reports fixed cutoffs `1`, `3`, `5`, and `10` (with `precision@k = hits_in_top_k / k` and binary-relevance `nDCG@k = DCG@k / IDCG@k`).

```json
{
  "kind": "retrieval",
  "rows": 2,
  "valid_rows": 2,
  "malformed_rows": 0,
  "invalid_rows": 0,
  "hit_rate": 1.0,
  "mrr": 0.6666666666666666,
  "precision": 0.4166666666666667,
  "recall": 1.0,
  "ndcg": 0.75,
  "at_k": {
    "1": { "hit_rate": 0.5, "precision": 0.5, "recall": 0.5, "ndcg": 0.5 },
    "3": { "hit_rate": 1.0, "precision": 0.3333333333333333, "recall": 1.0, "ndcg": 0.75 },
    "5": { "hit_rate": 1.0, "precision": 0.2, "recall": 1.0, "ndcg": 0.75 },
    "10": { "hit_rate": 1.0, "precision": 0.1, "recall": 1.0, "ndcg": 0.75 }
  }
}
```

---

### 4. `"neighbors"`

**Input (JSON object):** Requires `"query"` (non-empty, non-zero finite number array) and `"vectors"` (non-empty array of either raw numeric vectors or objects `{"vector": [...], "id": "<short label>"}` matching `query` dimension). Optional `"k"` must be an integer in `1..=100` (defaults to `10`, clamped to `vectors.len()`). Ties break deterministically by ascending `index`.

```json
{
  "query": [1.0, 0.0],
  "k": 2,
  "vectors": [
    {"id": "doc-a", "vector": [0.0, 1.0]},
    {"id": "doc-b", "vector": [0.8, 0.6]},
    [1.0, 0.0]
  ]
}
```

**Output (JSON):**

```json
{
  "kind": "neighbors",
  "dimensions": 2,
  "candidate_count": 3,
  "k": 2,
  "neighbors": [
    { "index": 2, "cosine_similarity": 1.0 },
    { "index": 1, "id": "doc-b", "cosine_similarity": 0.8 }
  ]
}
```

---

### 5. `"embedding-diff"`

**Input (JSON object):** Requires aligned non-empty arrays `"before"` and `"after"` of equal length where every vector is non-empty, non-zero, finite, and shares the same dimension.

```json
{
  "before": [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
  "after": [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.8, 0.6]]
}
```

**Output (JSON):** Cosine drift per pair is `1.0 - cosine_similarity` (in `[0.0, 2.0]`).

```json
{
  "kind": "embedding-diff",
  "count": 4,
  "dimensions": 2,
  "mean_cosine_similarity": 0.2,
  "min_cosine_similarity": -1.0,
  "max_cosine_similarity": 1.0,
  "mean_drift": 0.8,
  "min_drift": 0.0,
  "median_drift": 0.6,
  "p95_drift": 2.0,
  "max_drift": 2.0,
  "max_drift_index": 2
}
```

---

### 6. `"split"`

**Input (JSONL):** Each non-empty line is parsed as a JSON object. Keys are canonicalized in sorted order (`serde_json::to_string`) and hashed with `SHA-256` (`"neuralforge-split-v1:" || canonical_json`). The top 64 bits modulo `10,000` assign `train` (`0..8000`), `validation` (`8000..9000`), or `test` (`9000..10000`). Identical rows (even with reordered keys or whitespace) always receive the same `row_hash` and `partition`, independent of dataset order.

```jsonl
{"id":1,"text":"Example row one"}
{"text":"Example row one","id":1}
{"id":2,"text":"Example row two"}
```

**Output (JSON):** Raw row contents are never included. `assignments` is capped at `1,024` entries (`assignments_truncated` signals truncation), while `counts` (summing to `valid_rows`) and `unique_counts` (summing to `unique_rows`) cover all valid rows. Exact `partition`, `counts`, `unique_counts`, and `row_hash` values below illustrate the schema:

```json
{
  "kind": "split",
  "rows": 3,
  "valid_rows": 3,
  "malformed_rows": 0,
  "unique_rows": 2,
  "duplicate_rows": 1,
  "target_ratios": { "train": 0.8, "validation": 0.1, "test": 0.1 },
  "counts": { "train": "<int>", "validation": "<int>", "test": "<int>" },
  "unique_counts": { "train": "<int>", "validation": "<int>", "test": "<int>" },
  "assignments_returned": 3,
  "assignments_truncated": false,
  "assignments": [
    { "row": 0, "line": 1, "partition": "<train|validation|test>", "row_hash": "<16-hex-sha256-prefix>" },
    { "row": 1, "line": 2, "partition": "<same-as-row-0>", "row_hash": "<same-as-row-0>" },
    { "row": 2, "line": 3, "partition": "<train|validation|test>", "row_hash": "<16-hex-sha256-prefix>" }
  ]
}
```

---

## CLI & Unit Tests

All six kinds (`classification`, `regression`, `retrieval`, `neighbors`, `embedding-diff`, `split`) are available in `neuralforge analyze <kind> <file>` and the browser **Workbench** selector. Run unit tests with:

```sh
cargo test --locked research
```
