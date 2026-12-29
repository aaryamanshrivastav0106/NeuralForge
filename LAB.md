# NeuralForge Offline Research Module (`src/lab.rs`)

`src/lab.rs` is a pure-Rust (Edition 2024), offline research analysis module using only existing crate dependencies (`serde_json`) and the Rust standard library.

## Entry Point

```rust
pub fn analyze(kind: &str, text: &str) -> Result<serde_json::Value, String>
```

### Supported `kind` Values

| `kind` | Input Format | Purpose |
| --- | --- | --- |
| `"training"` | JSONL | Replay training trajectory, select best step, and compute generalization gap |
| `"distill"` | JSONL | Measure prompt/triple deduplication quality and teacher/student word overlap (no raw data in output) |
| `"cluster"` | JSON object | Deterministic bounded k-means clustering with degenerate-input rejection |
| `"prompt-suite"` | JSONL | Per-model exact/folded accuracy and head-to-head wins/regressions vs. first stable key (no prompt values in output) |

### Global Limits & Validation

- Maximum input size: `262144` bytes (`256 * 1024`).
- Maximum JSONL rows (`"training"`, `"distill"`, `"prompt-suite"`): `4096` non-empty lines.
- Cluster bounds: `1 <= k <= 128`, `1 <= points <= 2048`, `1 <= dimensions <= 128`, `k <= points`.
- All parsed numbers and intermediate/final floating-point results are verified with `f64::is_finite()`; `NaN`, `Infinity`, overflow, empty inputs, and unsupported `kind` strings return `Err(String)`.

---

## 1. `"training"`

### Input Schema (JSONL)

Each non-empty line is a JSON object:

- `step`: non-negative integer (`u64`), unique across the file.
- `loss`: finite JSON number.
- `val_loss`: optional finite JSON number (or `null` / omitted).

Lines may appear out of `step` order; `analyze` sorts the trajectory ascending by `step` and records `out_of_order_rows`.

### Metrics & Math

- **Trajectory replay**: Sorted ascending by `step`, computing `delta_loss = loss[i] - loss[i-1]`, exponential moving average `ema_loss` (`alpha = 0.2`, initialized to `loss[0]`), and per-step `generalization_gap = val_loss - loss`.
- **Best step**: Selects minimum `val_loss` step (earliest step on tie) when any `val_loss` is present (`best_metric = "val_loss"`), otherwise minimum `loss` step (`best_metric = "loss"`). Also reports `best_train_step` and `best_val_step`.
- **Slopes**: Ordinary least squares linear slope of `loss` vs. `step` (`loss_slope`) and `val_loss` vs. `step` (`val_loss_slope`) when at least 2 points exist with non-zero step variance.
- **Generalization gap**: Summarized across rows with `val_loss` (`null` if none exist). `overfitting_detected` is `true` when the final validation step occurs after `best_val_step` with higher `val_loss` and equal or lower training `loss`.

### Result Schema

```json
{
  "kind": "training",
  "rows": 4,
  "out_of_order_rows": 1,
  "val_rows": 3,
  "best_step": 2,
  "best_metric": "val_loss",
  "best_train_step": 3,
  "best_train_loss": 0.3,
  "best_val_step": 2,
  "best_val_loss": 0.6,
  "summary": {
    "initial_step": 0,
    "final_step": 3,
    "initial_loss": 1.0,
    "final_loss": 0.3,
    "min_loss": 0.3,
    "max_loss": 1.0,
    "mean_loss": 0.625,
    "loss_change": -0.7,
    "loss_slope": -0.23,
    "val_loss_slope": -0.09285714285714286,
    "improved_steps": 3,
    "regressed_steps": 0,
    "flat_steps": 0,
    "overfitting_detected": true
  },
  "generalization_gap": {
    "count": 3,
    "final_step": 3,
    "final_gap": 0.6,
    "best_val_step": 2,
    "best_val_gap": 0.1,
    "mean_gap": 0.26666666666666666,
    "min_gap": 0.1,
    "max_gap": 0.6,
    "gap_change": 0.5
  },
  "trajectory": [
    {
      "step": 0,
      "loss": 1.0,
      "val_loss": 1.1,
      "generalization_gap": 0.1,
      "delta_loss": null,
      "ema_loss": 1.0
    }
  ]
}
```

---

## 2. `"distill"`

### Input Schema (JSONL)

Each non-empty line is a JSON object with required string fields:

- `prompt`: string
- `teacher`: string
- `student`: string

### Privacy & Metrics

No raw prompt, teacher, or student text or tokens are included in the output or error messages.

- **Dedup quality**: Exact and whitespace/case-normalized `prompt` uniqueness, `(prompt, teacher, student)` triple uniqueness, `teacher` and `student` uniqueness, and empty-field counts.
- **Word overlap**: Alphanumeric lowercase word tokenization per row:
  - Set Jaccard similarity (`|T ∩ S| / |T ∪ S|`, `0.0` if both empty)
  - Multiset token F1 / ROUGE-1 F1 (`2 * sum_w min(c_T(w), c_S(w)) / (|T_tokens| + |S_tokens|)`)
  - Unique teacher word recall (`|T ∩ S| / |T|`) and unique student word precision (`|T ∩ S| / |S|`)
  - Student-to-teacher token length ratio (`mean_length_ratio`, `null` if all teachers have 0 tokens)

### Result Schema

```json
{
  "kind": "distill",
  "rows": 4,
  "dedup_quality": {
    "unique_prompts": 3,
    "duplicate_prompts": 1,
    "prompt_uniqueness_rate": 0.75,
    "normalized_unique_prompts": 2,
    "normalized_duplicate_prompts": 2,
    "normalized_prompt_uniqueness_rate": 0.5,
    "unique_triples": 3,
    "duplicate_triples": 1,
    "triple_uniqueness_rate": 0.75,
    "unique_teachers": 2,
    "duplicate_teachers": 2,
    "teacher_uniqueness_rate": 0.5,
    "unique_students": 2,
    "duplicate_students": 2,
    "student_uniqueness_rate": 0.5,
    "empty_prompts": 0,
    "empty_teachers": 0,
    "empty_students": 1
  },
  "word_overlap": {
    "mean_jaccard": 0.45,
    "min_jaccard": 0.0,
    "max_jaccard": 0.6,
    "mean_token_f1": 0.5625,
    "mean_teacher_recall": 0.45,
    "mean_student_precision": 0.75,
    "mean_teacher_words": 4.75,
    "mean_student_words": 2.25,
    "mean_length_ratio": 0.45,
    "exact_teacher_student_matches": 0,
    "empty_token_pairs": 1
  }
}
```

---

## 3. `"cluster"`

### Input Schema (JSON Object)

```json
{
  "points": [[10.0, 1.0], [0.0, 0.0], [10.0, 0.0], [0.0, 1.0]],
  "k": 2
}
```

### Algorithm & Degenerate Rejection

- **Degenerate / invalid cases rejected with `Err`**:
  - Empty `points`, `k == 0`, `k > points.len()`, or `k > 128`
  - Empty point vectors (`dim == 0`), `dim > 128`, or mismatched dimensions across points
  - Non-finite coordinates or squared-distance overflow
  - Fewer than `k` distinct points (canonicalizing `-0.0` to `0.0`)
  - All points identical when `points.len() > 1`
- **Deterministic initialization**: Selects the lexicographically smallest point (via `f64::total_cmp`) as the first centroid, then iteratively selects the point with maximum squared Euclidean distance to its nearest chosen centroid (lowest index breaks ties).
- **Bounded Lloyd iterations**: Up to `64` iterations, stopping early when cluster assignments stabilize or max squared centroid shift is `<= 1e-12`. Any empty cluster during iteration deterministically claims the point with largest distance from its current centroid among clusters of size `> 1`.

### Result Schema

```json
{
  "kind": "cluster",
  "k": 2,
  "points": 4,
  "distinct_points": 4,
  "dimensions": 2,
  "iterations": 2,
  "converged": true,
  "inertia": 1.0,
  "assignments": [1, 0, 1, 0],
  "clusters": [
    { "id": 0, "size": 2, "centroid": [0.0, 0.5], "inertia": 0.5 },
    { "id": 1, "size": 2, "centroid": [10.0, 0.5], "inertia": 0.5 }
  ]
}
```

---

## 4. `"prompt-suite"`

### Input Schema (JSONL)

Each non-empty line is a JSON object:

- `id`: non-empty unique string identifying the test case.
- `expected`: string.
- `outputs`: non-empty JSON object mapping `model_name -> string`. All rows in a suite must contain the same set of model names. Any extra `"prompt"` field is ignored and never emitted.

### Evaluation & Head-to-Head Rules

- **Exact**: `output == expected`.
- **Folded**: `output` and `expected` match after whitespace trimming/collapsing and Unicode lowercasing.
- **First stable key**: `serde_json` stores object keys in sorted order (`BTreeSet` / `BTreeMap` without `preserve_order`), so `baseline_model` is deterministically the lexicographically smallest model name across the suite, regardless of key order in the JSONL lines.
- **Head-to-head**: For every model other than `baseline_model`, computes `wins`, `regressions`, `ties`, and `net = wins - regressions` under `folded` (top-level and `folded` object) and `exact` (`exact` object), plus `regression_ids` (folded regressions) and `exact_regression_ids` (exact regressions). No `prompt`, `expected`, or model `outputs` values appear in the output.

### Result Schema

```json
{
  "kind": "prompt-suite",
  "cases": 3,
  "models": ["alpha", "zeta"],
  "baseline_model": "alpha",
  "per_model": {
    "alpha": {
      "cases": 3,
      "exact_matches": 1,
      "exact_mismatches": 2,
      "exact_rate": 0.3333333333333333,
      "folded_matches": 2,
      "folded_mismatches": 1,
      "folded_rate": 0.6666666666666666
    },
    "zeta": {
      "cases": 3,
      "exact_matches": 1,
      "exact_mismatches": 2,
      "exact_rate": 0.3333333333333333,
      "folded_matches": 2,
      "folded_mismatches": 1,
      "folded_rate": 0.6666666666666666
    }
  },
  "head_to_head": {
    "zeta": {
      "baseline": "alpha",
      "cases": 3,
      "wins": 1,
      "regressions": 1,
      "ties": 1,
      "net": 0,
      "exact": { "wins": 1, "regressions": 1, "ties": 1, "net": 0 },
      "folded": { "wins": 1, "regressions": 1, "ties": 1, "net": 0 },
      "regression_ids": ["c2"],
      "exact_regression_ids": ["c2"]
    }
  }
}
```

---

## CLI & Unit Tests

Run via the CLI (`neuralforge analyze training <file>`, `distill`, `cluster`, `prompt-suite`) or in the browser **Workbench**, and run unit tests with:

```sh
cargo test --locked lab
```

Example Rust usage across all four analysis kinds:

```rust
fn run_lab_samples() -> Result<(), String> {
    let train = r#"{"step":0,"loss":1.0,"val_loss":1.1}
{"step":1,"loss":0.6,"val_loss":0.7}
{"step":2,"loss":0.3,"val_loss":0.9}"#;
    let train_res = crate::lab::analyze("training", train)?;
    assert_eq!(train_res["best_step"], 1);
    assert_eq!(train_res["summary"]["overfitting_detected"], true);

    let distill = r#"{"prompt":"Define Rust","teacher":"Safe systems language","student":"Safe language"}
{"prompt":"Define JSON","teacher":"Structured text format","student":"Structured text format"}"#;
    let distill_res = crate::lab::analyze("distill", distill)?;
    assert_eq!(distill_res["rows"], 2);
    assert_eq!(distill_res["dedup_quality"]["unique_prompts"], 2);

    let cluster = r#"{"points":[[0.0,0.0],[0.0,1.0],[10.0,0.0],[10.0,1.0]],"k":2}"#;
    let cluster_res = crate::lab::analyze("cluster", cluster)?;
    assert_eq!(cluster_res["converged"], true);
    assert!((cluster_res["inertia"].as_f64().unwrap() - 1.0).abs() < 1e-12);

    let suite = r#"{"id":"c1","expected":"Paris","outputs":{"baseline":"paris","challenger":"Paris"}}
{"id":"c2","expected":"42","outputs":{"baseline":"42","challenger":"41"}}"#;
    let suite_res = crate::lab::analyze("prompt-suite", suite)?;
    assert_eq!(suite_res["baseline_model"], "baseline");
    assert_eq!(suite_res["head_to_head"]["challenger"]["regressions"], 1);
    Ok(())
}
```
