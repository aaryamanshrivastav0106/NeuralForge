use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;

const MAX_INPUT_BYTES: usize = 256 * 1024;
const MAX_CLASSES: usize = 64;
const MAX_LABEL_CHARS: usize = 64;
const MAX_VECTOR_DIM: usize = 16_384;
const DEFAULT_TOP_K: usize = 10;
const MAX_TOP_K: usize = 100;
const MAX_ROW_K: usize = 10_000;
const MAX_SPLIT_ASSIGNMENTS: usize = 1024;
const RETRIEVAL_CUTOFFS: [usize; 4] = [1, 3, 5, 10];

/// Run an offline, bounded in-memory research analysis on UTF-8 input up to 256 KiB.
pub fn analyze(kind: &str, text: &str) -> Result<serde_json::Value, String> {
    if text.len() > MAX_INPUT_BYTES {
        return Err(format!("input exceeds maximum of {MAX_INPUT_BYTES} bytes"));
    }
    match kind {
        "classification" => analyze_classification(text),
        "regression" => analyze_regression(text),
        "retrieval" => analyze_retrieval(text),
        "neighbors" => analyze_neighbors(text),
        "embedding-diff" => analyze_embedding_diff(text),
        "split" => analyze_split(text),
        _ => Err(
            "unsupported research analysis kind; expected classification, regression, retrieval, neighbors, embedding-diff, or split"
                .into(),
        ),
    }
}

fn validate_short_label(val: &Value, context: &str) -> Result<String, String> {
    let s = val
        .as_str()
        .ok_or_else(|| format!("{context} must be a string"))?;
    if s.trim().is_empty() {
        return Err(format!("{context} must not be empty"));
    }
    if s.chars().any(char::is_control) {
        return Err(format!("{context} must not contain control characters"));
    }
    if s.chars().count() > MAX_LABEL_CHARS {
        return Err(format!(
            "{context} exceeds maximum length of {MAX_LABEL_CHARS} characters"
        ));
    }
    Ok(s.to_string())
}

fn parse_unit_vector(val: &Value, context: &str) -> Result<Vec<f64>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{context} must be a JSON array of numbers"))?;
    if arr.is_empty() {
        return Err(format!("{context} must not be empty"));
    }
    if arr.len() > MAX_VECTOR_DIM {
        return Err(format!(
            "{context} exceeds maximum dimension of {MAX_VECTOR_DIM}"
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut scale = 0.0_f64;
    for item in arr {
        let x = item
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("{context} elements must be finite numbers"))?;
        let ax = x.abs();
        if ax > scale {
            scale = ax;
        }
        out.push(x);
    }
    if scale == 0.0 {
        return Err(format!("{context} must not be a zero vector"));
    }
    let mut sum_sq = 0.0_f64;
    for x in &mut out {
        *x /= scale;
        sum_sq += *x * *x;
    }
    let norm = sum_sq.sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return Err(format!("{context} norm is not finite"));
    }
    for x in &mut out {
        *x /= norm;
    }
    Ok(out)
}

fn dot_unit(a: &[f64], b: &[f64]) -> Result<f64, String> {
    let mut dot = 0.0_f64;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
    }
    if !dot.is_finite() {
        return Err("cosine similarity produced a non-finite value".into());
    }
    Ok(dot.clamp(-1.0, 1.0))
}

fn analyze_classification(text: &str) -> Result<Value, String> {
    let (mut rows, mut valid, mut malformed, mut invalid) = (0usize, 0usize, 0usize, 0usize);
    let mut labels = BTreeSet::<String>::new();
    let mut counts = BTreeMap::<(String, String), usize>::new();

    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        rows += 1;
        let Ok(Value::Object(map)) = serde_json::from_str::<Value>(line) else {
            malformed += 1;
            continue;
        };
        let (Some(Value::String(exp)), Some(Value::String(act))) =
            (map.get("expected"), map.get("actual"))
        else {
            invalid += 1;
            continue;
        };
        if exp.trim().is_empty()
            || act.trim().is_empty()
            || exp.chars().any(char::is_control)
            || act.chars().any(char::is_control)
        {
            invalid += 1;
            continue;
        }
        if exp.chars().count() > MAX_LABEL_CHARS || act.chars().count() > MAX_LABEL_CHARS {
            return Err(format!(
                "classification label on line {} exceeds maximum of {MAX_LABEL_CHARS} characters",
                idx + 1
            ));
        }
        let mut added = usize::from(!labels.contains(exp.as_str()));
        if exp != act && !labels.contains(act.as_str()) {
            added += 1;
        }
        if labels.len() + added > MAX_CLASSES {
            return Err(format!(
                "classification exceeds maximum of {MAX_CLASSES} distinct classes"
            ));
        }
        labels.insert(exp.clone());
        labels.insert(act.clone());
        *counts.entry((exp.clone(), act.clone())).or_insert(0) += 1;
        valid += 1;
    }

    if rows == 0 {
        return Err(
            "classification input is empty; expected JSONL rows with \"expected\" and \"actual\" string fields"
                .into(),
        );
    }
    if valid == 0 {
        return Err(format!(
            "no valid classification rows found (malformed: {malformed}, invalid: {invalid}); expected JSONL objects with non-empty \"expected\" and \"actual\" strings"
        ));
    }

    let label_list: Vec<String> = labels.into_iter().collect();
    let mut confusion_matrix = BTreeMap::<String, BTreeMap<String, usize>>::new();
    for exp in &label_list {
        let mut row_map = BTreeMap::new();
        for act in &label_list {
            let count = counts
                .get(&(exp.clone(), act.clone()))
                .copied()
                .unwrap_or(0);
            row_map.insert(act.clone(), count);
        }
        confusion_matrix.insert(exp.clone(), row_map);
    }

    let mut per_class = BTreeMap::<String, Value>::new();
    let (mut total_tp, mut macro_p, mut macro_r, mut macro_f1) =
        (0usize, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut weighted_p, mut weighted_r, mut weighted_f1) = (0.0_f64, 0.0_f64, 0.0_f64);

    for label in &label_list {
        let row = &confusion_matrix[label];
        let tp = row.get(label).copied().unwrap_or(0);
        let support: usize = row.values().sum();
        let predicted: usize = confusion_matrix
            .values()
            .map(|r| r.get(label).copied().unwrap_or(0))
            .sum();
        let fp = predicted.saturating_sub(tp);
        let fn_count = support.saturating_sub(tp);

        let precision = if predicted > 0 {
            tp as f64 / predicted as f64
        } else {
            0.0
        };
        let recall = if support > 0 {
            tp as f64 / support as f64
        } else {
            0.0
        };
        let f1_denom = 2 * tp + fp + fn_count;
        let f1 = if f1_denom > 0 {
            (2 * tp) as f64 / f1_denom as f64
        } else {
            0.0
        };

        total_tp += tp;
        macro_p += precision;
        macro_r += recall;
        macro_f1 += f1;

        let weight = support as f64;
        weighted_p += weight * precision;
        weighted_r += weight * recall;
        weighted_f1 += weight * f1;

        per_class.insert(
            label.clone(),
            json!({
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
                "predicted": predicted,
            }),
        );
    }

    let num_classes = label_list.len() as f64;
    let total_valid = valid as f64;
    Ok(json!({
        "kind": "classification",
        "rows": rows,
        "valid_rows": valid,
        "malformed_rows": malformed,
        "invalid_rows": invalid,
        "labels": label_list,
        "accuracy": total_tp as f64 / total_valid,
        "confusion_matrix": confusion_matrix,
        "per_class": per_class,
        "macro": {
            "precision": macro_p / num_classes,
            "recall": macro_r / num_classes,
            "f1": macro_f1 / num_classes,
        },
        "weighted": {
            "precision": weighted_p / total_valid,
            "recall": weighted_r / total_valid,
            "f1": weighted_f1 / total_valid,
        },
    }))
}

fn analyze_regression(text: &str) -> Result<Value, String> {
    let (mut rows, mut malformed, mut invalid) = (0usize, 0usize, 0usize);
    let mut pairs = Vec::<(f64, f64)>::new();

    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        rows += 1;
        let Ok(Value::Object(map)) = serde_json::from_str::<Value>(line) else {
            malformed += 1;
            continue;
        };
        let expected = map
            .get("expected")
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite());
        let actual = map
            .get("actual")
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite());
        let (Some(e), Some(a)) = (expected, actual) else {
            invalid += 1;
            continue;
        };
        if !(a - e).is_finite() {
            return Err(format!(
                "regression residual on line {} overflows finite range",
                idx + 1
            ));
        }
        pairs.push((e, a));
    }

    if rows == 0 {
        return Err(
            "regression input is empty; expected JSONL rows with finite numeric \"expected\" and \"actual\" fields"
                .into(),
        );
    }
    let valid = pairs.len();
    if valid == 0 {
        return Err(format!(
            "no valid regression rows found (malformed: {malformed}, invalid: {invalid}); expected JSONL objects with finite numeric \"expected\" and \"actual\" fields"
        ));
    }

    let n = valid as f64;
    let mut mean_y = 0.0_f64;
    for (i, &(e, _)) in pairs.iter().enumerate() {
        mean_y += (e - mean_y) / (i + 1) as f64;
    }

    let (mut mae, mut max_err, mut max_dev) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (i, &(e, a)) in pairs.iter().enumerate() {
        let err = (a - e).abs();
        let dev = (e - mean_y).abs();
        if !dev.is_finite() {
            return Err("regression target deviation overflows finite range".into());
        }
        mae += (err - mae) / (i + 1) as f64;
        if err > max_err {
            max_err = err;
        }
        if dev > max_dev {
            max_dev = dev;
        }
    }

    let rmse = if max_err == 0.0 {
        0.0
    } else {
        let mut sum_scaled = 0.0_f64;
        for &(e, a) in &pairs {
            let r = (a - e) / max_err;
            sum_scaled += r * r;
        }
        max_err * (sum_scaled / n).sqrt()
    };

    let r2 = if max_dev == 0.0 {
        Value::Null
    } else {
        let scale = max_err.max(max_dev);
        let (mut ss_res, mut ss_tot) = (0.0_f64, 0.0_f64);
        for &(e, a) in &pairs {
            let re = (a - e) / scale;
            let de = (e - mean_y) / scale;
            ss_res += re * re;
            ss_tot += de * de;
        }
        if ss_tot == 0.0 || !ss_tot.is_finite() {
            return Err("regression R2 calculation exceeded representable dynamic range".into());
        }
        let val = 1.0 - (ss_res / ss_tot);
        if !val.is_finite() {
            return Err("regression R2 calculation overflowed finite range".into());
        }
        json!(val)
    };

    Ok(json!({
        "kind": "regression",
        "rows": rows,
        "valid_rows": valid,
        "malformed_rows": malformed,
        "invalid_rows": invalid,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }))
}

fn parse_string_array(val: Option<&Value>) -> Option<Vec<&str>> {
    let arr = val?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(item.as_str()?);
    }
    Some(out)
}

fn retrieval_at_k(
    relevant: &HashSet<&str>,
    ranked: &[&str],
    k: usize,
) -> (f64, f64, f64, f64, f64) {
    if k == 0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let mut seen_hits = HashSet::<&str>::new();
    let mut hits = 0usize;
    let mut first_rr = 0.0_f64;
    let mut dcg = 0.0_f64;
    for (rank_idx, &doc_id) in ranked.iter().take(k).enumerate() {
        if relevant.contains(doc_id) && seen_hits.insert(doc_id) {
            hits += 1;
            if first_rr == 0.0 {
                first_rr = 1.0 / (rank_idx + 1) as f64;
            }
            dcg += 1.0 / ((rank_idx + 2) as f64).log2();
        }
    }
    let hit = if hits > 0 { 1.0 } else { 0.0 };
    let precision = hits as f64 / k as f64;
    let recall = hits as f64 / relevant.len() as f64;
    let ideal_hits = k.min(relevant.len());
    let idcg: f64 = (0..ideal_hits).map(|i| 1.0 / ((i + 2) as f64).log2()).sum();
    let ndcg = if idcg > 0.0 {
        (dcg / idcg).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (hit, first_rr, precision, recall, ndcg)
}

#[derive(Clone, Copy, Default)]
struct CutoffAcc {
    sum_hit: f64,
    sum_p: f64,
    sum_r: f64,
    sum_ndcg: f64,
}

fn analyze_retrieval(text: &str) -> Result<Value, String> {
    let (mut rows, mut valid, mut malformed, mut invalid) = (0usize, 0usize, 0usize, 0usize);
    let (mut sum_hit, mut sum_mrr, mut sum_p, mut sum_r, mut sum_ndcg) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut cutoffs = [CutoffAcc::default(); 4];

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        rows += 1;
        let Ok(Value::Object(map)) = serde_json::from_str::<Value>(line) else {
            malformed += 1;
            continue;
        };
        let (Some(relevant_list), Some(ranked)) = (
            parse_string_array(map.get("relevant")),
            parse_string_array(map.get("ranked")),
        ) else {
            invalid += 1;
            continue;
        };
        let relevant_set: HashSet<&str> = relevant_list.into_iter().collect();
        if relevant_set.is_empty() {
            invalid += 1;
            continue;
        }
        let row_k = match map.get("k") {
            None => None,
            Some(v) => {
                let Some(k) = v
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| (1..=MAX_ROW_K).contains(&n))
                else {
                    invalid += 1;
                    continue;
                };
                Some(k)
            }
        };

        let primary_k = row_k.unwrap_or(ranked.len());
        let (hit, rr, p, r, ndcg) = retrieval_at_k(&relevant_set, &ranked, primary_k);
        sum_hit += hit;
        sum_mrr += rr;
        sum_p += p;
        sum_r += r;
        sum_ndcg += ndcg;

        for (cutoff, acc) in RETRIEVAL_CUTOFFS.iter().zip(cutoffs.iter_mut()) {
            let (ch, _, cp, cr, cn) = retrieval_at_k(&relevant_set, &ranked, *cutoff);
            acc.sum_hit += ch;
            acc.sum_p += cp;
            acc.sum_r += cr;
            acc.sum_ndcg += cn;
        }
        valid += 1;
    }

    if rows == 0 {
        return Err(
            "retrieval input is empty; expected JSONL rows with \"relevant\" and \"ranked\" string arrays"
                .into(),
        );
    }
    if valid == 0 {
        return Err(format!(
            "no valid retrieval rows found (malformed: {malformed}, invalid: {invalid}); expected JSONL objects with non-empty \"relevant\" and \"ranked\" string arrays"
        ));
    }

    let denom = valid as f64;
    let mut at_k = BTreeMap::new();
    for (cutoff, acc) in RETRIEVAL_CUTOFFS.iter().zip(cutoffs.iter()) {
        at_k.insert(
            cutoff.to_string(),
            json!({
                "hit_rate": acc.sum_hit / denom,
                "precision": acc.sum_p / denom,
                "recall": acc.sum_r / denom,
                "ndcg": acc.sum_ndcg / denom,
            }),
        );
    }

    Ok(json!({
        "kind": "retrieval",
        "rows": rows,
        "valid_rows": valid,
        "malformed_rows": malformed,
        "invalid_rows": invalid,
        "hit_rate": sum_hit / denom,
        "mrr": sum_mrr / denom,
        "precision": sum_p / denom,
        "recall": sum_r / denom,
        "ndcg": sum_ndcg / denom,
        "at_k": at_k,
    }))
}

struct NeighborHit {
    index: usize,
    id: Option<String>,
    score: f64,
}

fn neighbor_cmp(a: &NeighborHit, b: &NeighborHit) -> Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| a.index.cmp(&b.index))
}

fn analyze_neighbors(text: &str) -> Result<Value, String> {
    if text.trim().is_empty() {
        return Err(
            "neighbors input is empty; expected a JSON object with \"query\" and \"vectors\""
                .into(),
        );
    }
    let root: Value =
        serde_json::from_str(text).map_err(|_| "invalid neighbors JSON".to_string())?;
    let obj = root
        .as_object()
        .ok_or("neighbors input must be a JSON object")?;
    let query_val = obj
        .get("query")
        .ok_or("neighbors input must contain a \"query\" vector")?;
    let query = parse_unit_vector(query_val, "query vector")?;
    let dim = query.len();

    let requested_k = match obj.get("k") {
        None => DEFAULT_TOP_K,
        Some(v) => {
            let n = v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("neighbors \"k\" must be a positive integer")?;
            if !(1..=MAX_TOP_K).contains(&n) {
                return Err(format!("neighbors \"k\" must be between 1 and {MAX_TOP_K}"));
            }
            n
        }
    };

    let vectors_val = obj
        .get("vectors")
        .and_then(Value::as_array)
        .ok_or("neighbors input must contain a \"vectors\" array")?;
    if vectors_val.is_empty() {
        return Err("neighbors \"vectors\" array must not be empty".into());
    }

    let take = requested_k.min(vectors_val.len());
    let mut top = Vec::<NeighborHit>::with_capacity(take);

    for (idx, item) in vectors_val.iter().enumerate() {
        let (id, vec_val) = match item {
            Value::Array(_) => (None, item),
            Value::Object(cand) => {
                let id = match cand.get("id").or_else(|| cand.get("label")) {
                    None => None,
                    Some(v) => {
                        let ctx = format!("vector id at index {idx}");
                        Some(validate_short_label(v, &ctx)?)
                    }
                };
                let vec_val = cand.get("vector").ok_or_else(|| {
                    format!("vector entry at index {idx} must contain \"vector\"")
                })?;
                (id, vec_val)
            }
            _ => {
                return Err(format!(
                    "vector entry at index {idx} must be a numeric array or an object with \"vector\""
                ));
            }
        };

        let vec = parse_unit_vector(vec_val, &format!("vector at index {idx}"))?;
        if vec.len() != dim {
            return Err(format!(
                "vector at index {idx} has dimension {}, expected {dim}",
                vec.len()
            ));
        }
        let score = dot_unit(&query, &vec)?;
        let hit = NeighborHit {
            index: idx,
            id,
            score,
        };
        if top.len() < take {
            let pos = top
                .binary_search_by(|x| neighbor_cmp(x, &hit))
                .unwrap_or_else(|e| e);
            top.insert(pos, hit);
        } else if top
            .last()
            .is_some_and(|worst| neighbor_cmp(&hit, worst) == Ordering::Less)
        {
            top.pop();
            let pos = top
                .binary_search_by(|x| neighbor_cmp(x, &hit))
                .unwrap_or_else(|e| e);
            top.insert(pos, hit);
        }
    }

    let neighbors_json: Vec<Value> = top
        .into_iter()
        .map(|h| match h.id {
            Some(id) => json!({
                "index": h.index,
                "id": id,
                "cosine_similarity": h.score,
            }),
            None => json!({
                "index": h.index,
                "cosine_similarity": h.score,
            }),
        })
        .collect();

    Ok(json!({
        "kind": "neighbors",
        "dimensions": dim,
        "candidate_count": vectors_val.len(),
        "k": take,
        "neighbors": neighbors_json,
    }))
}

fn analyze_embedding_diff(text: &str) -> Result<Value, String> {
    if text.trim().is_empty() {
        return Err(
            "embedding-diff input is empty; expected a JSON object with \"before\" and \"after\" vector arrays"
                .into(),
        );
    }
    let root: Value =
        serde_json::from_str(text).map_err(|_| "invalid embedding-diff JSON".to_string())?;
    let obj = root
        .as_object()
        .ok_or("embedding-diff input must be a JSON object")?;
    let before = obj
        .get("before")
        .and_then(Value::as_array)
        .ok_or("embedding-diff input must contain a \"before\" array of vectors")?;
    let after = obj
        .get("after")
        .and_then(Value::as_array)
        .ok_or("embedding-diff input must contain an \"after\" array of vectors")?;

    if before.is_empty() || after.is_empty() {
        return Err("embedding-diff \"before\" and \"after\" arrays must not be empty".into());
    }
    if before.len() != after.len() {
        return Err(format!(
            "embedding-diff \"before\" ({}) and \"after\" ({}) arrays must have equal length",
            before.len(),
            after.len()
        ));
    }

    let mut dim: Option<usize> = None;
    let mut drifts = Vec::with_capacity(before.len());
    let (mut sum_cos, mut min_cos, mut max_cos) = (0.0_f64, f64::INFINITY, f64::NEG_INFINITY);
    let (mut sum_drift, mut max_drift_seen, mut max_drift_idx) = (0.0_f64, -1.0_f64, 0usize);

    for (idx, (b_val, a_val)) in before.iter().zip(after.iter()).enumerate() {
        let b_vec = parse_unit_vector(b_val, &format!("before vector at index {idx}"))?;
        let expected_dim = match dim {
            Some(d) => {
                if b_vec.len() != d {
                    return Err(format!(
                        "before vector at index {idx} has dimension {}, expected {d}",
                        b_vec.len()
                    ));
                }
                d
            }
            None => {
                dim = Some(b_vec.len());
                b_vec.len()
            }
        };
        let a_vec = parse_unit_vector(a_val, &format!("after vector at index {idx}"))?;
        if a_vec.len() != expected_dim {
            return Err(format!(
                "after vector at index {idx} has dimension {}, expected {expected_dim}",
                a_vec.len()
            ));
        }

        let cos = dot_unit(&b_vec, &a_vec)?;
        let drift = (1.0 - cos).clamp(0.0, 2.0);
        sum_cos += cos;
        if cos < min_cos {
            min_cos = cos;
        }
        if cos > max_cos {
            max_cos = cos;
        }
        sum_drift += drift;
        if drift > max_drift_seen {
            max_drift_seen = drift;
            max_drift_idx = idx;
        }
        drifts.push(drift);
    }

    let count = drifts.len();
    drifts.sort_by(f64::total_cmp);
    let min_drift = drifts[0];
    let max_drift = drifts[count - 1];
    let median_drift = if count % 2 == 1 {
        drifts[count / 2]
    } else {
        (drifts[count / 2 - 1] + drifts[count / 2]) / 2.0
    };
    let p95_drift = drifts[(count * 95).div_ceil(100) - 1];
    let denom = count as f64;

    Ok(json!({
        "kind": "embedding-diff",
        "count": count,
        "dimensions": dim.unwrap_or(0),
        "mean_cosine_similarity": sum_cos / denom,
        "min_cosine_similarity": min_cos,
        "max_cosine_similarity": max_cos,
        "mean_drift": sum_drift / denom,
        "min_drift": min_drift,
        "median_drift": median_drift,
        "p95_drift": p95_drift,
        "max_drift": max_drift,
        "max_drift_index": max_drift_idx,
    }))
}

#[derive(Clone, Copy)]
enum Partition {
    Train,
    Validation,
    Test,
}

impl Partition {
    fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
            Self::Test => "test",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Train => 0,
            Self::Validation => 1,
            Self::Test => 2,
        }
    }
}

fn split_digest_and_partition(canon: &str) -> ([u8; 32], Partition) {
    const DOMAIN: &[u8] = b"neuralforge-split-v1:";
    let mut payload = Vec::with_capacity(DOMAIN.len() + canon.len());
    payload.extend_from_slice(DOMAIN);
    payload.extend_from_slice(canon.as_bytes());
    let mut key = [0u8; 32];
    for (dst, byte) in key.iter_mut().zip(Sha256::digest(&payload)) {
        *dst = byte;
    }
    let bucket_bytes = [
        key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
    ];
    let bucket = u64::from_be_bytes(bucket_bytes) % 10_000;
    let partition = if bucket < 8_000 {
        Partition::Train
    } else if bucket < 9_000 {
        Partition::Validation
    } else {
        Partition::Test
    };
    (key, partition)
}

fn short_hex(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn analyze_split(text: &str) -> Result<Value, String> {
    let (mut rows, mut valid, mut malformed, mut duplicates) = (0usize, 0usize, 0usize, 0usize);
    let mut seen = HashMap::<[u8; 32], Partition>::new();
    let mut counts = [0usize; 3];
    let mut unique_counts = [0usize; 3];
    let mut assignments = Vec::<Value>::new();

    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        rows += 1;
        let Ok(Value::Object(map)) = serde_json::from_str::<Value>(line) else {
            malformed += 1;
            continue;
        };
        // serde_json uses sorted object keys without preserve_order.
        let canon = serde_json::to_string(&map).map_err(|_| "invalid JSON row".to_string())?;
        let (key, part) = split_digest_and_partition(&canon);
        let partition = match seen.entry(key) {
            Entry::Occupied(e) => {
                duplicates += 1;
                *e.get()
            }
            Entry::Vacant(e) => {
                e.insert(part);
                unique_counts[part.index()] += 1;
                part
            }
        };
        counts[partition.index()] += 1;
        if assignments.len() < MAX_SPLIT_ASSIGNMENTS {
            assignments.push(json!({
                "row": valid,
                "line": idx + 1,
                "partition": partition.as_str(),
                "row_hash": short_hex(&key[..8]),
            }));
        }
        valid += 1;
    }

    if rows == 0 {
        return Err("split input is empty; expected JSONL objects".into());
    }
    if valid == 0 {
        return Err(format!(
            "no valid JSON objects found for split (malformed: {malformed})"
        ));
    }

    Ok(json!({
        "kind": "split",
        "rows": rows,
        "valid_rows": valid,
        "malformed_rows": malformed,
        "unique_rows": seen.len(),
        "duplicate_rows": duplicates,
        "target_ratios": {
            "train": 0.8,
            "validation": 0.1,
            "test": 0.1,
        },
        "counts": {
            "train": counts[0],
            "validation": counts[1],
            "test": counts[2],
        },
        "unique_counts": {
            "train": unique_counts[0],
            "validation": unique_counts[1],
            "test": unique_counts[2],
        },
        "assignments_returned": assignments.len(),
        "assignments_truncated": valid > MAX_SPLIT_ASSIGNMENTS,
        "assignments": assignments,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12, "expected {b}, got {a}");
    }

    #[test]
    fn global_limits_and_kind_validation() {
        assert!(analyze("unknown", "{}").is_err());
        for kind in [
            "classification",
            "regression",
            "retrieval",
            "neighbors",
            "embedding-diff",
            "split",
        ] {
            assert!(analyze(kind, "").is_err(), "{kind} should reject empty");
            assert!(
                analyze(kind, "   \n\t  ").is_err(),
                "{kind} should reject whitespace"
            );
        }

        let too_big = "x".repeat(MAX_INPUT_BYTES + 1);
        assert!(analyze("split", &too_big).is_err());

        // Exact 256 KiB boundary succeeds.
        let unit = "{\"a\":1}\n";
        let exact = unit.repeat(MAX_INPUT_BYTES / unit.len());
        assert_eq!(exact.len(), MAX_INPUT_BYTES);
        assert_eq!(analyze("split", &exact).unwrap()["valid_rows"], 32768);
    }

    #[test]
    fn classification_normal_malformed_and_boundaries() {
        let normal = concat!(
            "{\"expected\":\"cat\",\"actual\":\"cat\",\"secret_prompt\":\"do_not_leak\"}\n",
            "{\"expected\":\"cat\",\"actual\":\"cat\"}\n",
            "{\"expected\":\"cat\",\"actual\":\"dog\"}\n",
            "{\"expected\":\"dog\",\"actual\":\"dog\"}\n",
            "{\"expected\":\"dog\",\"actual\":\"bird\"}\n",
            "{\"expected\":\"bird\",\"actual\":\"bird\"}\n",
        );
        let res = analyze("classification", normal).unwrap();
        assert_eq!(res["kind"], "classification");
        assert_eq!(res["valid_rows"], 6);
        assert_eq!(res["labels"], json!(["bird", "cat", "dog"]));
        approx_eq(res["accuracy"].as_f64().unwrap(), 4.0 / 6.0);
        assert_eq!(res["confusion_matrix"]["cat"]["cat"], 2);
        assert_eq!(res["confusion_matrix"]["cat"]["dog"], 1);
        assert_eq!(res["confusion_matrix"]["dog"]["bird"], 1);
        assert!(!res.to_string().contains("secret_prompt"));
        assert!(!res.to_string().contains("do_not_leak"));

        // bird: tp=1, pred=2, sup=1 -> p=0.5, r=1.0, f1=2/3
        // cat:  tp=2, pred=2, sup=3 -> p=1.0, r=2/3, f1=0.8
        // dog:  tp=1, pred=2, sup=2 -> p=0.5, r=0.5, f1=0.5
        approx_eq(res["per_class"]["bird"]["f1"].as_f64().unwrap(), 2.0 / 3.0);
        approx_eq(res["per_class"]["cat"]["f1"].as_f64().unwrap(), 0.8);
        approx_eq(res["per_class"]["dog"]["f1"].as_f64().unwrap(), 0.5);
        approx_eq(
            res["macro"]["f1"].as_f64().unwrap(),
            (2.0 / 3.0 + 0.8 + 0.5) / 3.0,
        );
        approx_eq(
            res["weighted"]["f1"].as_f64().unwrap(),
            (2.0 / 3.0 + 3.0 * 0.8 + 2.0 * 0.5) / 6.0,
        );

        // Malformed and invalid rows mixed with valid row, plus zero-support class in actual.
        let mixed = concat!(
            "{bad json\n",
            "[1, 2]\n",
            "{\"expected\": 1, \"actual\": \"a\"}\n",
            "{\"expected\": \"\", \"actual\": \"a\"}\n",
            "{\"expected\": \"a\", \"actual\": \"ghost\"}\n",
        );
        let mixed_res = analyze("classification", mixed).unwrap();
        assert_eq!(mixed_res["rows"], 5);
        assert_eq!(mixed_res["valid_rows"], 1);
        assert_eq!(mixed_res["malformed_rows"], 2);
        assert_eq!(mixed_res["invalid_rows"], 2);
        approx_eq(mixed_res["per_class"]["ghost"]["f1"].as_f64().unwrap(), 0.0);

        // All malformed/invalid returns Err.
        assert!(analyze("classification", "{bad\n{\"expected\":1,\"actual\":2}").is_err());

        // Label length boundary.
        let ok_label = "a".repeat(MAX_LABEL_CHARS);
        assert!(
            analyze(
                "classification",
                &format!("{{\"expected\":\"{ok_label}\",\"actual\":\"{ok_label}\"}}")
            )
            .is_ok()
        );
        let secret_long = format!("secret_{}", "x".repeat(MAX_LABEL_CHARS));
        let err = analyze(
            "classification",
            &format!("{{\"expected\":\"{secret_long}\",\"actual\":\"a\"}}"),
        )
        .unwrap_err();
        assert!(!err.contains(&secret_long));

        // Class count boundary: 64 ok, 65 err.
        let ok64 = (0..MAX_CLASSES)
            .map(|i| format!("{{\"expected\":\"c{i}\",\"actual\":\"c{i}\"}}"))
            .collect::<Vec<_>>()
            .join("\n");
        let ok64_res = analyze("classification", &ok64).unwrap();
        assert_eq!(ok64_res["labels"].as_array().unwrap().len(), 64);
        let over65 = (0..=MAX_CLASSES)
            .map(|i| format!("{{\"expected\":\"c{i}\",\"actual\":\"c{i}\"}}"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(analyze("classification", &over65).is_err());
    }

    #[test]
    fn regression_normal_malformed_and_boundaries() {
        let normal = concat!(
            "{\"expected\":1,\"actual\":2,\"note\":\"private_text\"}\n",
            "{\"expected\":2,\"actual\":3}\n",
            "{\"expected\":3,\"actual\":4}\n",
        );
        let res = analyze("regression", normal).unwrap();
        assert_eq!(res["kind"], "regression");
        assert_eq!(res["valid_rows"], 3);
        approx_eq(res["mae"].as_f64().unwrap(), 1.0);
        approx_eq(res["rmse"].as_f64().unwrap(), 1.0);
        approx_eq(res["r2"].as_f64().unwrap(), -0.5);
        assert!(!res.to_string().contains("private_text"));

        // Perfect fit + mixed malformed/invalid rows.
        let mixed = concat!(
            "{bad\n",
            "{\"expected\":\"1\",\"actual\":1}\n",
            "{\"expected\":10,\"actual\":10}\n",
            "{\"expected\":20,\"actual\":20}\n",
        );
        let mixed_res = analyze("regression", mixed).unwrap();
        assert_eq!(
            json!([
                mixed_res["rows"],
                mixed_res["valid_rows"],
                mixed_res["malformed_rows"],
                mixed_res["invalid_rows"]
            ]),
            json!([4, 2, 1, 1])
        );
        approx_eq(mixed_res["mae"].as_f64().unwrap(), 0.0);
        approx_eq(mixed_res["rmse"].as_f64().unwrap(), 0.0);
        approx_eq(mixed_res["r2"].as_f64().unwrap(), 1.0);

        // Constant expected -> r2 is null while mae and rmse stay finite.
        let constant = "{\"expected\":5,\"actual\":5}\n{\"expected\":5,\"actual\":7}\n";
        let const_res = analyze("regression", constant).unwrap();
        assert_eq!(const_res["r2"], Value::Null);
        approx_eq(const_res["mae"].as_f64().unwrap(), 1.0);
        approx_eq(const_res["rmse"].as_f64().unwrap(), 2.0_f64.sqrt());

        // Large magnitude scaling boundary (does not overflow).
        let huge = "{\"expected\":1e200,\"actual\":1e200}\n{\"expected\":2e200,\"actual\":2e200}\n";
        let huge_res = analyze("regression", huge).unwrap();
        approx_eq(huge_res["r2"].as_f64().unwrap(), 1.0);

        assert!(analyze("regression", "{\"expected\":null,\"actual\":1}").is_err());
    }

    #[test]
    fn retrieval_normal_malformed_and_boundaries() {
        let normal = concat!(
            "{\"relevant\":[\"d1\",\"d3\"],\"ranked\":[\"d2\",\"d1\",\"d4\",\"d3\"],\"query\":\"secret_q\"}\n",
            "{\"relevant\":[\"d5\"],\"ranked\":[\"d5\",\"d6\"]}\n",
        );
        let res = analyze("retrieval", normal).unwrap();
        assert_eq!(res["kind"], "retrieval");
        assert_eq!(res["valid_rows"], 2);
        approx_eq(res["hit_rate"].as_f64().unwrap(), 1.0);
        approx_eq(res["mrr"].as_f64().unwrap(), (0.5 + 1.0) / 2.0);
        approx_eq(res["precision"].as_f64().unwrap(), (0.5 + 0.5) / 2.0);
        approx_eq(res["recall"].as_f64().unwrap(), 1.0);
        approx_eq(res["at_k"]["1"]["hit_rate"].as_f64().unwrap(), 0.5);
        approx_eq(res["at_k"]["1"]["recall"].as_f64().unwrap(), 0.5);
        assert!(!res.to_string().contains("secret_q"));
        assert!(!res.to_string().contains("d1"));

        // Duplicate ranked IDs must not inflate recall or nDCG above 1.0, and empty ranked scores 0.
        let dedup_and_empty = concat!(
            "{\"relevant\":[\"d1\"],\"ranked\":[\"d1\",\"d1\"]}\n",
            "{\"relevant\":[\"d1\"],\"ranked\":[]}\n",
            "{bad\n",
            "{\"relevant\":[],\"ranked\":[\"d1\"]}\n",
            "{\"relevant\":[\"d1\"],\"ranked\":[123]}\n",
            "{\"relevant\":[\"d1\"],\"ranked\":[\"d1\"],\"k\":0}\n",
        );
        let edge = analyze("retrieval", dedup_and_empty).unwrap();
        assert_eq!(
            json!([
                edge["rows"],
                edge["valid_rows"],
                edge["malformed_rows"],
                edge["invalid_rows"]
            ]),
            json!([6, 2, 1, 3])
        );
        approx_eq(edge["recall"].as_f64().unwrap(), 0.5);
        approx_eq(edge["ndcg"].as_f64().unwrap(), 0.5);
        approx_eq(edge["precision"].as_f64().unwrap(), 0.25);

        // Optional k cutoff on row.
        let with_k = "{\"relevant\":[\"a\",\"b\"],\"ranked\":[\"a\",\"x\",\"b\"],\"k\":2}";
        let k_res = analyze("retrieval", with_k).unwrap();
        approx_eq(k_res["precision"].as_f64().unwrap(), 0.5);
        approx_eq(k_res["recall"].as_f64().unwrap(), 0.5);

        assert!(analyze("retrieval", "{\"relevant\":[],\"ranked\":[\"a\"]}").is_err());
    }

    #[test]
    fn neighbors_normal_malformed_and_boundaries() {
        let normal = r#"{
            "query": [1.0, 0.0],
            "k": 2,
            "vectors": [
                {"id": "orth", "vector": [0.0, 1.0], "raw": "hidden_text"},
                {"id": "near", "vector": [0.8, 0.6]},
                [1.0, 0.0]
            ]
        }"#;
        let res = analyze("neighbors", normal).unwrap();
        assert_eq!(res["kind"], "neighbors");
        assert_eq!(res["dimensions"], 2);
        assert_eq!(res["candidate_count"], 3);
        assert_eq!(res["k"], 2);
        assert_eq!(res["neighbors"][0]["index"], 2);
        approx_eq(
            res["neighbors"][0]["cosine_similarity"].as_f64().unwrap(),
            1.0,
        );
        assert_eq!(res["neighbors"][1]["index"], 1);
        assert_eq!(res["neighbors"][1]["id"], "near");
        approx_eq(
            res["neighbors"][1]["cosine_similarity"].as_f64().unwrap(),
            0.8,
        );
        assert!(!res.to_string().contains("hidden_text"));

        // Tie breaking by index and default k > len clamping.
        let ties = r#"{"query":[1,0],"vectors":[[1,0],[0,1],[1,0]]}"#;
        let tie_res = analyze("neighbors", ties).unwrap();
        assert_eq!(tie_res["k"], 3);
        assert_eq!(tie_res["neighbors"][0]["index"], 0);
        assert_eq!(tie_res["neighbors"][1]["index"], 2);
        assert_eq!(tie_res["neighbors"][2]["index"], 1);

        // Magnitude scaling.
        let scaled = r#"{"query":[1e200,0],"vectors":[[3e-200,4e-200]]}"#;
        let scaled_res = analyze("neighbors", scaled).unwrap();
        approx_eq(
            scaled_res["neighbors"][0]["cosine_similarity"]
                .as_f64()
                .unwrap(),
            0.6,
        );

        // Malformed and boundary rejections.
        assert!(analyze("neighbors", "[]").is_err());
        assert!(analyze("neighbors", r#"{"query":[0,0],"vectors":[[1,0]]}"#).is_err());
        assert!(analyze("neighbors", r#"{"query":[1,0],"vectors":[]}"#).is_err());
        assert!(analyze("neighbors", r#"{"query":[1,0],"vectors":[[1]]}"#).is_err());
        assert!(analyze("neighbors", r#"{"query":[1,0],"vectors":[[0,0]]}"#).is_err());
        assert!(analyze("neighbors", r#"{"query":[1,0],"vectors":[[1,0]],"k":0}"#).is_err());
        assert!(analyze("neighbors", r#"{"query":[1,0],"vectors":[[1,0]],"k":101}"#).is_err());
        assert!(analyze("neighbors", r#"{"query":[1,0],"vectors":[[1,0]],"k":1.5}"#).is_err());
        let long_id = "x".repeat(MAX_LABEL_CHARS + 1);
        let bad_payload =
            format!(r#"{{"query":[1,0],"vectors":[{{"id":"{long_id}","vector":[1,0]}}]}}"#);
        assert!(analyze("neighbors", &bad_payload).is_err());
    }

    #[test]
    fn embedding_diff_normal_malformed_and_boundaries() {
        let normal = r#"{
            "before": [[1, 0], [1, 0], [1, 0], [1, 0]],
            "after":  [[1, 0], [0, 1], [-1, 0], [0.8, 0.6]]
        }"#;
        let res = analyze("embedding-diff", normal).unwrap();
        assert_eq!(res["kind"], "embedding-diff");
        assert_eq!(res["count"], 4);
        assert_eq!(res["dimensions"], 2);
        // Cosines: [1.0, 0.0, -1.0, 0.8]; drifts: [0.0, 1.0, 2.0, 0.2] -> sorted [0.0, 0.2, 1.0, 2.0]
        approx_eq(res["min_cosine_similarity"].as_f64().unwrap(), -1.0);
        approx_eq(res["max_cosine_similarity"].as_f64().unwrap(), 1.0);
        approx_eq(res["mean_cosine_similarity"].as_f64().unwrap(), 0.8 / 4.0);
        approx_eq(res["min_drift"].as_f64().unwrap(), 0.0);
        approx_eq(res["median_drift"].as_f64().unwrap(), 0.6);
        approx_eq(res["p95_drift"].as_f64().unwrap(), 2.0);
        approx_eq(res["max_drift"].as_f64().unwrap(), 2.0);
        approx_eq(res["mean_drift"].as_f64().unwrap(), 3.2 / 4.0);
        assert_eq!(res["max_drift_index"], 2);

        // Single element boundary.
        let single = r#"{"before":[[3e-200,4e-200]],"after":[[3e200,4e200]]}"#;
        let single_res = analyze("embedding-diff", single).unwrap();
        approx_eq(single_res["max_drift"].as_f64().unwrap(), 0.0);
        approx_eq(single_res["p95_drift"].as_f64().unwrap(), 0.0);

        // Malformed and mismatched inputs.
        assert!(analyze("embedding-diff", "[]").is_err());
        assert!(analyze("embedding-diff", r#"{"before":[],"after":[]}"#).is_err());
        assert!(
            analyze(
                "embedding-diff",
                r#"{"before":[[1,0]],"after":[[1,0],[1,0]]}"#
            )
            .is_err()
        );
        assert!(analyze("embedding-diff", r#"{"before":[[1,0]],"after":[[1,0,0]]}"#).is_err());
        assert!(analyze("embedding-diff", r#"{"before":[[0,0]],"after":[[1,0]]}"#).is_err());
    }

    #[test]
    fn split_deterministic_identical_rows_and_boundaries() {
        // Reordered keys and whitespace produce identical row hash and partition.
        let dup_input = concat!(
            "{\"alpha\":\"secret_value\",\"beta\":1}\n",
            "{ \"beta\" : 1 , \"alpha\" : \"secret_value\" }\n",
            "{bad json\n",
            "[1, 2]\n",
        );
        let r1 = analyze("split", dup_input).unwrap();
        let r2 = analyze("split", dup_input).unwrap();
        assert_eq!(r1, r2);
        assert_eq!(r1["kind"], "split");
        assert_eq!(r1["rows"], 4);
        assert_eq!(r1["valid_rows"], 2);
        assert_eq!(r1["malformed_rows"], 2);
        assert_eq!(r1["unique_rows"], 1);
        assert_eq!(r1["duplicate_rows"], 1);
        assert_eq!(
            r1["assignments"][0]["partition"],
            r1["assignments"][1]["partition"]
        );
        assert_eq!(
            r1["assignments"][0]["row_hash"],
            r1["assignments"][1]["row_hash"]
        );
        assert!(!r1.to_string().contains("secret_value"));
        assert!(!r1.to_string().contains("alpha"));

        // 300 distinct rows cover all three partitions and remain order-independent.
        let many: Vec<String> = (0..300).map(|i| format!("{{\"row_id\":{i}}}")).collect();
        let forward = analyze("split", &many.join("\n")).unwrap();
        let mut rev = many;
        rev.reverse();
        let backward = analyze("split", &rev.join("\n")).unwrap();
        assert_eq!(forward["counts"], backward["counts"]);
        assert!(forward["counts"]["train"].as_u64().unwrap() > 0);
        assert!(forward["counts"]["validation"].as_u64().unwrap() > 0);
        assert!(forward["counts"]["test"].as_u64().unwrap() > 0);
        assert_eq!(forward["assignments_truncated"], false);

        // Assignment list truncation boundary (> MAX_SPLIT_ASSIGNMENTS).
        let over: String = (0..(MAX_SPLIT_ASSIGNMENTS + 50))
            .map(|i| format!("{{\"i\":{i}}}"))
            .collect::<Vec<_>>()
            .join("\n");
        let over_res = analyze("split", &over).unwrap();
        assert_eq!(over_res["valid_rows"], MAX_SPLIT_ASSIGNMENTS + 50);
        assert_eq!(over_res["assignments_returned"], MAX_SPLIT_ASSIGNMENTS);
        assert_eq!(over_res["assignments_truncated"], true);

        assert!(analyze("split", "{bad\n[1]").is_err());
    }
}
