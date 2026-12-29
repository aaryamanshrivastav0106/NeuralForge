use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

pub const TOOLS: &[&str] = &[
    "classification",
    "regression",
    "split",
    "neighbors",
    "retrieval",
    "embedding-diff",
    "dataset",
    "context",
    "evaluation",
    "embeddings",
    "tokenizer",
    "prompt-suite",
    "cluster",
    "training",
    "distill",
    "manifest",
    "fusion",
    "pipeline",
    "calibration",
    "roc-pr",
    "significance",
    "text-metrics",
    "rag-eval",
    "json-schema",
    "prompt-diff",
    "dedup",
    "contamination",
    "pii-safety",
    "bm25",
    "chunking",
    "text-stats",
    "vram",
    "lora",
    "scaling",
    "quant-compare",
    "hpo",
    "trace",
];
const MAX_INPUT_BYTES: usize = 256 * 1024;
const MAX_DATASET_COLUMNS: usize = 64;

pub fn analyze(kind: &str, text: &str) -> Result<serde_json::Value, String> {
    if text.len() > MAX_INPUT_BYTES {
        return Err(format!("input exceeds maximum of {MAX_INPUT_BYTES} bytes"));
    }
    match kind {
        "classification" | "regression" | "neighbors" | "retrieval" | "embedding-diff"
        | "split" => crate::research::analyze(kind, text),
        "dataset" => analyze_dataset(text),
        "context" => analyze_context(text),
        "evaluation" => analyze_evaluation(text),
        "embeddings" => analyze_embeddings(text),
        "prompt-suite" | "training" | "cluster" | "distill" => crate::lab::analyze(kind, text),
        "calibration" | "roc-pr" | "significance" | "text-metrics" | "rag-eval" | "json-schema"
        | "prompt-diff" => crate::stats_eval::analyze(kind, text),
        "dedup" | "contamination" | "pii-safety" | "bm25" | "chunking" | "text-stats" => {
            crate::data_safety::analyze(kind, text)
        }
        "vram" | "lora" | "scaling" | "quant-compare" | "hpo" | "trace" => {
            crate::model_ops::analyze(kind, text)
        }
        _ => crate::workflows::analyze(kind, text),
    }
}

#[derive(Default)]
struct ColStats {
    present: usize,
    nulls: usize,
    first_type: Option<&'static str>,
    type_drift: bool,
}

fn analyze_dataset(text: &str) -> Result<Value, String> {
    let (mut rows, mut valid, mut malformed, mut duplicates, mut drift_rows) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut seen, mut baseline, mut cols) = (
        HashSet::new(),
        None::<BTreeSet<String>>,
        BTreeMap::<String, ColStats>::new(),
    );
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        rows += 1;
        let parsed = serde_json::from_str::<Value>(line).ok();
        let Some(map) = parsed.as_ref().and_then(Value::as_object) else {
            malformed += 1;
            continue;
        };
        valid += 1;
        // serde_json uses sorted object keys without preserve_order.
        let canon = serde_json::to_string(map).map_err(|_| "Invalid row")?;
        if !seen.insert(canon) {
            duplicates += 1;
        }
        let mut row_drift = match &baseline {
            Some(base) => map.len() != base.len() || !base.iter().all(|k| map.contains_key(k)),
            None => {
                baseline = Some(map.keys().cloned().collect());
                false
            }
        };
        for (k, v) in map {
            if !cols.contains_key(k) && cols.len() >= MAX_DATASET_COLUMNS {
                return Err(format!(
                    "dataset exceeds maximum of {MAX_DATASET_COLUMNS} columns"
                ));
            }
            let st = cols.entry(k.clone()).or_default();
            st.present += 1;
            let ty = match v {
                Value::Null => {
                    st.nulls += 1;
                    continue;
                }
                Value::Bool(_) => "bool",
                Value::Number(_) => "number",
                Value::String(_) => "string",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
            };
            if let Some(prev) = st.first_type {
                if prev != ty {
                    st.type_drift = true;
                    row_drift = true;
                }
            } else {
                st.first_type = Some(ty);
            }
        }
        if row_drift {
            drift_rows += 1;
        }
    }
    let (mut missing, mut nulls, mut drift) = (BTreeMap::new(), BTreeMap::new(), Vec::new());
    for (k, s) in &cols {
        if s.present < valid {
            missing.insert(k.clone(), valid.saturating_sub(s.present));
            drift.push(k.clone());
        } else if s.type_drift {
            drift.push(k.clone());
        }
        if s.nulls > 0 {
            nulls.insert(k.clone(), s.nulls);
        }
    }
    Ok(json!({
        "kind": "dataset", "rows": rows, "valid_rows": valid, "malformed_rows": malformed,
        "duplicate_rows": duplicates, "columns": cols.len(), "missing_fields": missing,
        "null_fields": nulls, "schema_drift_fields": drift, "schema_drift_rows": drift_rows,
    }))
}

fn analyze_context(text: &str) -> Result<Value, String> {
    let (mut words, mut line_count, mut repeated) = (0usize, 0usize, 0usize);
    let mut preview = Vec::new();
    for tok in text.split_whitespace() {
        words += 1;
        if preview.len() < 16 {
            preview.push(tok.chars().take(64).collect::<String>());
        }
    }
    let mut counts = HashMap::new();
    for raw in text.lines() {
        line_count += 1;
        let norm = raw.trim();
        if norm.is_empty() {
            continue;
        }
        let c = counts.entry(norm).or_insert(0usize);
        *c += 1;
        if *c > 1 {
            repeated += 1;
        }
    }
    Ok(json!({
        "kind": "context", "word_count": words, "token_preview": preview, "line_count": line_count,
        "repeated_lines": repeated, "distinct_repeated_lines": counts.values().filter(|&&c| c > 1).count(),
    }))
}

fn analyze_evaluation(text: &str) -> Result<Value, String> {
    let (mut rows, mut valid, mut malformed, mut invalid, mut matches) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        rows += 1;
        let parsed = serde_json::from_str::<Value>(line).ok();
        let Some(map) = parsed.as_ref().and_then(Value::as_object) else {
            malformed += 1;
            continue;
        };
        match (map.get("expected"), map.get("actual")) {
            (Some(Value::String(e)), Some(Value::String(a))) => {
                valid += 1;
                if e == a {
                    matches += 1;
                }
            }
            _ => invalid += 1,
        }
    }
    let rate = (valid > 0).then(|| matches as f64 / valid as f64);
    Ok(json!({
        "kind": "evaluation", "rows": rows, "valid_rows": valid, "malformed_rows": malformed,
        "invalid_rows": invalid, "exact_matches": matches, "mismatches": valid.saturating_sub(matches),
        "exact_match_rate": rate,
    }))
}

fn parse_vec(val: &Value) -> Result<Vec<f64>, String> {
    let arr = val
        .as_array()
        .ok_or("embeddings must contain two JSON arrays")?;
    if arr.is_empty() {
        return Err("embedding vectors must not be empty".into());
    }
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        out.push(
            v.as_f64()
                .filter(|x| x.is_finite())
                .ok_or("embedding elements must be finite numbers")?,
        );
    }
    let scale = out.iter().map(|x| x.abs()).fold(0.0, f64::max);
    if scale > 0.0 {
        for x in &mut out {
            *x /= scale;
        }
    }
    Ok(out)
}

fn analyze_embeddings(text: &str) -> Result<Value, String> {
    let root: Value =
        serde_json::from_str(text).map_err(|_| "invalid embeddings JSON".to_string())?;
    let pair = root
        .as_array()
        .ok_or("embeddings input must be a JSON array of two vectors")?;
    let [first, second] = pair.as_slice() else {
        return Err("embeddings input must contain exactly two vectors".into());
    };
    let (a, b) = (parse_vec(first)?, parse_vec(second)?);
    if a.len() != b.len() {
        return Err("embedding vector dimensions do not match".into());
    }
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if !dot.is_finite() || !na.is_finite() || !nb.is_finite() {
        return Err("embedding computation produced non-finite value".into());
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return Err("embedding vector must not be zero".into());
    }
    Ok(
        json!({ "kind": "embeddings", "dimensions": a.len(), "cosine_similarity": (dot / denom).clamp(-1.0, 1.0) }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dataset_counts_drift_and_privacy() {
        let input = "{\"a\":1,\"b\":\"secret_val\"}\n{\"b\":\"secret_val\",\"a\":1}\n{\"a\":\"two\",\"b\":null,\"c\":true}\nbad\n[1]";
        let res = analyze("dataset", input).unwrap();
        assert_eq!(
            json!([
                res["rows"],
                res["valid_rows"],
                res["malformed_rows"],
                res["duplicate_rows"]
            ]),
            json!([5, 3, 2, 1])
        );
        assert_eq!(res["null_fields"]["b"], 1);
        assert_eq!(res["missing_fields"]["c"], 2);
        assert_eq!(res["schema_drift_fields"], json!(["a", "c"]));
        assert_eq!(res["schema_drift_rows"], 1);
        assert!(!res.to_string().contains("secret_val"));
        let ok64 = format!(
            "{{{}}}",
            (0..64)
                .map(|i| format!("\"c{i}\":1"))
                .collect::<Vec<_>>()
                .join(",")
        );
        assert_eq!(analyze("dataset", &ok64).unwrap()["columns"], 64);
        let wide = format!(
            "{{{}}}",
            (0..65)
                .map(|i| format!("\"c{i}\":1"))
                .collect::<Vec<_>>()
                .join(",")
        );
        assert!(analyze("dataset", &wide).is_err());
    }

    #[test]
    fn context_evaluation_embeddings_and_limits() {
        let ctx = analyze("context", "dup line\nalpha beta\ndup line\n").unwrap();
        assert_eq!(
            json!([ctx["word_count"], ctx["line_count"], ctx["repeated_lines"]]),
            json!([6, 3, 1])
        );
        assert_eq!(
            ctx["token_preview"],
            json!(["dup", "line", "alpha", "beta", "dup", "line"])
        );
        let ev = analyze("evaluation", "{\"expected\":\"secret_ok\",\"actual\":\"secret_ok\"}\n{\"expected\":\"a\",\"actual\":\"b\"}\n{\"expected\":1,\"actual\":\"1\"}\n{bad").unwrap();
        assert_eq!(
            json!([
                ev["exact_matches"],
                ev["mismatches"],
                ev["invalid_rows"],
                ev["malformed_rows"]
            ]),
            json!([1, 1, 1, 1])
        );
        assert_eq!(ev["exact_match_rate"], 0.5);
        assert!(!ev.to_string().contains("secret_ok"));
        assert_eq!(
            analyze("evaluation", "").unwrap()["exact_match_rate"],
            Value::Null
        );
        let emb = analyze("embeddings", "[[1,0],[1,0]]").unwrap();
        assert!((emb["cosine_similarity"].as_f64().unwrap() - 1.0).abs() < 1e-12);
        assert!(analyze("embeddings", "[[0,0],[1,0]]").is_err());
        assert!(analyze("embeddings", "[[1,0],[1]]").is_err());
        assert!(analyze("context", &"x".repeat(MAX_INPUT_BYTES + 1)).is_err());
        assert!(analyze("unknown", "hi").is_err());
    }
}
