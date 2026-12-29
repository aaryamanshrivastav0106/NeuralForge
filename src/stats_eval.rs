use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};

const MAX_INPUT_BYTES: usize = 256 * 1024;
const MAX_ROWS: usize = 4096;
const MAX_CURVE_POINTS: usize = 64;
const MAX_SAMPLES: usize = 64;
const MAX_BOOTSTRAP_ITERS: usize = 5000;
const MAX_SCHEMA_DEPTH: usize = 16;
const MAX_CHAR_SIM_LEN: usize = 2048;
const MAX_LCS_TOKENS: usize = 512;
const MAX_ID_LEN: usize = 64;
const DEFAULT_CALIBRATION_BINS: usize = 10;
const DEFAULT_BOOTSTRAP_ITERS: usize = 1000;
const DEFAULT_SEED: u64 = 42;
const LOG_LOSS_EPS: f64 = 1e-15;
const GROUNDING_THRESHOLD: f64 = 0.4;

pub fn analyze(kind: &str, text: &str) -> Result<Value, String> {
    if text.len() > MAX_INPUT_BYTES {
        return Err(format!("input exceeds maximum of {MAX_INPUT_BYTES} bytes"));
    }
    match kind {
        "calibration" => analyze_calibration(text),
        "roc-pr" => analyze_roc_pr(text),
        "significance" => analyze_significance(text),
        "text-metrics" => analyze_text_metrics(text),
        "rag-eval" => analyze_rag_eval(text),
        "json-schema" => analyze_json_schema(text),
        "prompt-diff" => analyze_prompt_diff(text),
        _ => Err("unsupported stats evaluation kind".to_string()),
    }
}

fn round6(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    let rounded = (x * 1_000_000.0).round() / 1_000_000.0;
    if rounded == 0.0 { 0.0 } else { rounded }
}

fn clean_f64(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 { 0.0 } else { x }
}

fn finite_f64(v: &Value, field: &str, row: usize) -> Result<f64, String> {
    let n = v
        .as_f64()
        .ok_or_else(|| format!("row {row}: field '{field}' must be a finite number"))?;
    if !n.is_finite() {
        return Err(format!("row {row}: field '{field}' must be finite"));
    }
    Ok(n)
}

fn parse_binary(v: &Value, field: &str, row: usize) -> Result<u8, String> {
    if let Some(b) = v.as_bool() {
        return Ok(u8::from(b));
    }
    if let Some(i) = v.as_i64() {
        return match i {
            0 => Ok(0),
            1 => Ok(1),
            _ => Err(format!("row {row}: field '{field}' must be 0, 1, or bool")),
        };
    }
    if let Some(u) = v.as_u64() {
        return match u {
            0 => Ok(0),
            1 => Ok(1),
            _ => Err(format!("row {row}: field '{field}' must be 0, 1, or bool")),
        };
    }
    if let Some(f) = v.as_f64()
        && f.is_finite()
    {
        if f == 0.0 {
            return Ok(0);
        }
        if f == 1.0 {
            return Ok(1);
        }
    }
    Err(format!("row {row}: field '{field}' must be 0, 1, or bool"))
}

fn is_binary_value(v: &Value) -> bool {
    if v.is_boolean() {
        return true;
    }
    if let Some(i) = v.as_i64() {
        return i == 0 || i == 1;
    }
    if let Some(u) = v.as_u64() {
        return u == 0 || u == 1;
    }
    false
}

type JsonlRows = Vec<(usize, Map<String, Value>)>;

fn parse_jsonl_objects(text: &str) -> Result<JsonlRows, String> {
    let mut rows = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if rows.len() >= MAX_ROWS {
            return Err(format!("input exceeds maximum of {MAX_ROWS} rows"));
        }
        let parsed: Value = serde_json::from_str(line)
            .map_err(|_| format!("line {}: invalid JSON object", idx + 1))?;
        let map = match parsed {
            Value::Object(m) => m,
            _ => return Err(format!("line {}: expected JSON object", idx + 1)),
        };
        rows.push((idx + 1, map));
    }
    if rows.is_empty() {
        return Err("input contains no rows".to_string());
    }
    Ok(rows)
}

fn parse_bins(v: &Value) -> Result<usize, String> {
    let b = v
        .as_u64()
        .ok_or_else(|| "field 'bins' must be an integer between 2 and 50".to_string())?;
    if !(2..=50).contains(&b) {
        return Err("field 'bins' must be between 2 and 50".to_string());
    }
    Ok(b as usize)
}

fn sanitize_id(raw: &str, fallback_index: usize) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':' | '/'))
        .take(MAX_ID_LEN)
        .collect();
    if cleaned.is_empty() {
        format!("item-{}", fallback_index + 1)
    } else {
        cleaned
    }
}

fn downsample_indices(len: usize, max_points: usize) -> Vec<usize> {
    if len == 0 || max_points == 0 {
        return Vec::new();
    }
    if len <= max_points {
        return (0..len).collect();
    }
    if max_points == 1 {
        return vec![0];
    }
    let mut indices = Vec::with_capacity(max_points);
    let last = len - 1;
    for i in 0..max_points {
        let idx = (i * last) / (max_points - 1);
        if indices.last().copied() != Some(idx) {
            indices.push(idx);
        }
    }
    if indices.last().copied() != Some(last) {
        indices.push(last);
    }
    indices
}

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                seed
            },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_index(&mut self, bound: usize) -> usize {
        (self.next_u64() % (bound as u64)) as usize
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

// ---------------------------------------------------------------------------
// 1. Calibration
// ---------------------------------------------------------------------------

fn analyze_calibration(text: &str) -> Result<Value, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("input contains no rows".to_string());
    }

    let mut pairs: Vec<(f64, u8)> = Vec::new();
    let mut num_bins = DEFAULT_CALIBRATION_BINS;

    let wrapper = serde_json::from_str::<Value>(trimmed).ok();
    let used_wrapper = if let Some(Value::Object(map)) = wrapper.as_ref() {
        map.contains_key("rows")
    } else {
        false
    };

    if used_wrapper {
        let map = wrapper
            .as_ref()
            .and_then(Value::as_object)
            .ok_or_else(|| "expected JSON object wrapper".to_string())?;
        if let Some(b_val) = map.get("bins") {
            num_bins = parse_bins(b_val)?;
        }
        let rows = map
            .get("rows")
            .and_then(Value::as_array)
            .ok_or_else(|| "field 'rows' must be an array".to_string())?;
        if rows.is_empty() {
            return Err("field 'rows' must not be empty".to_string());
        }
        if rows.len() > MAX_ROWS {
            return Err(format!("input exceeds maximum of {MAX_ROWS} rows"));
        }
        for (i, item) in rows.iter().enumerate() {
            let obj = item
                .as_object()
                .ok_or_else(|| format!("row {}: expected JSON object", i + 1))?;
            let prob_v = obj
                .get("prob")
                .ok_or_else(|| format!("row {}: missing field 'prob'", i + 1))?;
            let label_v = obj
                .get("label")
                .ok_or_else(|| format!("row {}: missing field 'label'", i + 1))?;
            let prob = finite_f64(prob_v, "prob", i + 1)?;
            if !(0.0..=1.0).contains(&prob) {
                return Err(format!("row {}: field 'prob' must be within [0, 1]", i + 1));
            }
            let label = parse_binary(label_v, "label", i + 1)?;
            pairs.push((prob, label));
        }
    } else {
        let rows = parse_jsonl_objects(trimmed)?;
        for (line_no, map) in rows {
            if let Some(b_val) = map.get("bins") {
                num_bins = parse_bins(b_val)?;
            }
            let prob_v = map
                .get("prob")
                .ok_or_else(|| format!("row {line_no}: missing field 'prob'"))?;
            let label_v = map
                .get("label")
                .ok_or_else(|| format!("row {line_no}: missing field 'label'"))?;
            let prob = finite_f64(prob_v, "prob", line_no)?;
            if !(0.0..=1.0).contains(&prob) {
                return Err(format!("row {line_no}: field 'prob' must be within [0, 1]"));
            }
            let label = parse_binary(label_v, "label", line_no)?;
            pairs.push((prob, label));
        }
    }

    let n = pairs.len();
    let n_f = n as f64;
    let mut sum_p = 0.0;
    let mut sum_y = 0.0;
    let mut brier_sum = 0.0;
    let mut log_loss_sum = 0.0;

    let mut bin_counts = vec![0usize; num_bins];
    let mut bin_conf_sum = vec![0.0f64; num_bins];
    let mut bin_acc_sum = vec![0.0f64; num_bins];

    for &(p, y_u8) in &pairs {
        let y = f64::from(y_u8);
        sum_p += p;
        sum_y += y;
        let diff = p - y;
        brier_sum += diff * diff;
        let pc = p.clamp(LOG_LOSS_EPS, 1.0 - LOG_LOSS_EPS);
        log_loss_sum -= y * pc.ln() + (1.0 - y) * (1.0 - pc).ln();

        let idx = ((p * (num_bins as f64)).floor() as usize).min(num_bins - 1);
        bin_counts[idx] += 1;
        bin_conf_sum[idx] += p;
        bin_acc_sum[idx] += y;
    }

    let positive_rate = sum_y / n_f;
    let mean_confidence = sum_p / n_f;
    let brier_score = brier_sum / n_f;
    let log_loss = log_loss_sum / n_f;
    let overconfidence_gap = mean_confidence - positive_rate;

    let mut ece = 0.0;
    let mut mce = 0.0f64;
    let mut bins_out = Vec::with_capacity(num_bins);
    for i in 0..num_bins {
        let c = bin_counts[i];
        let low = (i as f64) / (num_bins as f64);
        let high = ((i + 1) as f64) / (num_bins as f64);
        let (avg_conf, avg_acc, gap) = if c > 0 {
            let cf = c as f64;
            let ac = bin_conf_sum[i] / cf;
            let aa = bin_acc_sum[i] / cf;
            let g = ac - aa;
            let abs_g = g.abs();
            ece += (cf / n_f) * abs_g;
            if abs_g > mce {
                mce = abs_g;
            }
            (ac, aa, g)
        } else {
            (0.0, 0.0, 0.0)
        };
        bins_out.push(json!({
            "index": i,
            "low": round6(low),
            "high": round6(high),
            "count": c,
            "avg_confidence": round6(avg_conf),
            "avg_accuracy": round6(avg_acc),
            "gap": round6(gap),
        }));
    }

    Ok(json!({
        "kind": "calibration",
        "count": n,
        "positive_rate": round6(positive_rate),
        "mean_confidence": round6(mean_confidence),
        "brier_score": round6(brier_score),
        "log_loss": clean_f64(log_loss),
        "ece": round6(ece),
        "mce": round6(mce),
        "overconfidence_gap": round6(overconfidence_gap),
        "bins": bins_out,
    }))
}

// ---------------------------------------------------------------------------
// 2. ROC / PR
// ---------------------------------------------------------------------------

fn analyze_roc_pr(text: &str) -> Result<Value, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("input contains no rows".to_string());
    }

    let mut pairs: Vec<(f64, u8)> = Vec::new();
    let wrapper = serde_json::from_str::<Value>(trimmed).ok();
    let used_wrapper = if let Some(Value::Object(map)) = wrapper.as_ref() {
        map.contains_key("scores") || map.contains_key("labels")
    } else {
        false
    };

    if used_wrapper {
        let map = wrapper
            .as_ref()
            .and_then(Value::as_object)
            .ok_or_else(|| "expected JSON object wrapper".to_string())?;
        let scores = map
            .get("scores")
            .and_then(Value::as_array)
            .ok_or_else(|| "field 'scores' must be an array".to_string())?;
        let labels = map
            .get("labels")
            .and_then(Value::as_array)
            .ok_or_else(|| "field 'labels' must be an array".to_string())?;
        if scores.len() != labels.len() {
            return Err("fields 'scores' and 'labels' must have equal length".to_string());
        }
        if scores.is_empty() {
            return Err("fields 'scores' and 'labels' must not be empty".to_string());
        }
        if scores.len() > MAX_ROWS {
            return Err(format!("input exceeds maximum of {MAX_ROWS} rows"));
        }
        for (i, (sv, lv)) in scores.iter().zip(labels.iter()).enumerate() {
            let s = finite_f64(sv, "scores", i + 1)?;
            let y = parse_binary(lv, "labels", i + 1)?;
            pairs.push((s, y));
        }
    } else {
        let rows = parse_jsonl_objects(trimmed)?;
        for (line_no, map) in rows {
            let sv = map
                .get("score")
                .ok_or_else(|| format!("row {line_no}: missing field 'score'"))?;
            let lv = map
                .get("label")
                .ok_or_else(|| format!("row {line_no}: missing field 'label'"))?;
            let s = finite_f64(sv, "score", line_no)?;
            let y = parse_binary(lv, "label", line_no)?;
            pairs.push((s, y));
        }
    }

    let positives = pairs.iter().filter(|(_, y)| *y == 1).count();
    let negatives = pairs.len() - positives;
    if positives == 0 || negatives == 0 {
        return Err("roc-pr requires at least one positive and one negative label".to_string());
    }

    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let p_total = positives as f64;
    let n_total = negatives as f64;

    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut prev_fpr = 0.0;
    let mut prev_tpr = 0.0;
    let mut prev_recall = 0.0;
    let mut auroc = 0.0;
    let mut average_precision = 0.0;

    let mut best_f1 = -1.0f64;
    let mut best_f1_threshold = pairs[0].0;
    let mut best_youden = f64::NEG_INFINITY;
    let mut best_youden_threshold = pairs[0].0;

    let mut roc_all: Vec<(Option<f64>, f64, f64)> = vec![(None, 0.0, 0.0)];
    let mut pr_all: Vec<(Option<f64>, f64, f64)> = vec![(None, 0.0, 1.0)];

    let mut i = 0;
    while i < pairs.len() {
        let threshold = pairs[i].0;
        let mut group_pos = 0usize;
        let mut group_neg = 0usize;
        while i < pairs.len() && pairs[i].0 == threshold {
            if pairs[i].1 == 1 {
                group_pos += 1;
            } else {
                group_neg += 1;
            }
            i += 1;
        }
        tp += group_pos;
        fp += group_neg;

        let tpr = (tp as f64) / p_total;
        let fpr = (fp as f64) / n_total;
        let recall = tpr;
        let precision = if tp + fp > 0 {
            (tp as f64) / ((tp + fp) as f64)
        } else {
            0.0
        };

        auroc += (fpr - prev_fpr) * (tpr + prev_tpr) * 0.5;
        average_precision += (recall - prev_recall) * precision;

        let f1 = if precision + recall > 0.0 {
            2.0 * precision * recall / (precision + recall)
        } else {
            0.0
        };
        if f1 > best_f1 {
            best_f1 = f1;
            best_f1_threshold = threshold;
        }
        let youden = tpr - fpr;
        if youden > best_youden {
            best_youden = youden;
            best_youden_threshold = threshold;
        }

        roc_all.push((Some(threshold), fpr, tpr));
        pr_all.push((Some(threshold), recall, precision));
        prev_fpr = fpr;
        prev_tpr = tpr;
        prev_recall = recall;
    }

    let roc_curve: Vec<Value> = downsample_indices(roc_all.len(), MAX_CURVE_POINTS)
        .into_iter()
        .map(|idx| {
            let (thr, fpr, tpr) = roc_all[idx];
            json!({
                "threshold": thr.map(round6),
                "fpr": round6(fpr),
                "tpr": round6(tpr),
            })
        })
        .collect();

    let pr_curve: Vec<Value> = downsample_indices(pr_all.len(), MAX_CURVE_POINTS)
        .into_iter()
        .map(|idx| {
            let (thr, recall, precision) = pr_all[idx];
            json!({
                "threshold": thr.map(round6),
                "recall": round6(recall),
                "precision": round6(precision),
            })
        })
        .collect();

    Ok(json!({
        "kind": "roc-pr",
        "count": pairs.len(),
        "positives": positives,
        "negatives": negatives,
        "auroc": round6(auroc.clamp(0.0, 1.0)),
        "average_precision": round6(average_precision.clamp(0.0, 1.0)),
        "best_f1_threshold": round6(best_f1_threshold),
        "best_f1": round6(best_f1.max(0.0)),
        "best_youden_threshold": round6(best_youden_threshold),
        "best_youden_j": round6(best_youden),
        "roc_curve": roc_curve,
        "pr_curve": pr_curve,
    }))
}

// ---------------------------------------------------------------------------
// 3. Statistical Significance (McNemar exact / Paired t + bootstrap)
// ---------------------------------------------------------------------------

fn mcnemar_exact_two_sided(a_only: usize, b_only: usize) -> f64 {
    let m = a_only + b_only;
    if m == 0 {
        return 1.0;
    }
    let k = a_only.min(b_only);
    let mode = m / 2;
    let mut weights = vec![0.0f64; m + 1];
    weights[mode] = 1.0;
    for i in (mode + 1)..=m {
        weights[i] = weights[i - 1] * ((m - i + 1) as f64) / (i as f64);
    }
    for i in (0..mode).rev() {
        weights[i] = weights[i + 1] * ((i + 1) as f64) / ((m - i) as f64);
    }
    let total: f64 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return 1.0;
    }
    let tail: f64 = weights[..=k].iter().sum();
    clean_f64((2.0 * tail / total).clamp(0.0, 1.0))
}

fn paired_bootstrap(diffs: &[f64], iterations: usize, seed: u64) -> (f64, f64, f64) {
    let n = diffs.len();
    let n_f = n as f64;
    let obs_mean = diffs.iter().sum::<f64>() / n_f;
    let mut rng = XorShift64::new(seed);
    let mut boot_means = Vec::with_capacity(iterations);
    let mut extreme_count = 0usize;
    let obs_abs = obs_mean.abs();

    for _ in 0..iterations {
        let mut sum = 0.0;
        for _ in 0..n {
            sum += diffs[rng.next_index(n)];
        }
        let m = sum / n_f;
        if (m - obs_mean).abs() + 1e-12 >= obs_abs {
            extreme_count += 1;
        }
        boot_means.push(m);
    }

    boot_means.sort_by(|a, b| a.total_cmp(b));
    let ci_low = percentile_sorted(&boot_means, 0.025);
    let ci_high = percentile_sorted(&boot_means, 0.975);
    let p_val = ((extreme_count + 1) as f64) / ((iterations + 1) as f64);
    (ci_low, ci_high, p_val.clamp(0.0, 1.0))
}

fn analyze_significance(text: &str) -> Result<Value, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("input contains no data".to_string());
    }

    let mut a_raw: Vec<Value> = Vec::new();
    let mut b_raw: Vec<Value> = Vec::new();
    let mut explicit_mode: Option<String> = None;
    let mut iterations = DEFAULT_BOOTSTRAP_ITERS;
    let mut seed = DEFAULT_SEED;

    let wrapper = serde_json::from_str::<Value>(trimmed).ok();
    let used_wrapper = if let Some(Value::Object(map)) = wrapper.as_ref() {
        map.get("a").is_some_and(Value::is_array) && map.get("b").is_some_and(Value::is_array)
    } else {
        false
    };

    if used_wrapper {
        let map = wrapper
            .as_ref()
            .and_then(Value::as_object)
            .ok_or_else(|| "expected JSON object".to_string())?;
        let arr_a = map
            .get("a")
            .and_then(Value::as_array)
            .ok_or_else(|| "field 'a' must be an array".to_string())?;
        let arr_b = map
            .get("b")
            .and_then(Value::as_array)
            .ok_or_else(|| "field 'b' must be an array".to_string())?;
        if arr_a.len() != arr_b.len() {
            return Err("fields 'a' and 'b' must have equal length".to_string());
        }
        if arr_a.is_empty() {
            return Err("fields 'a' and 'b' must not be empty".to_string());
        }
        if arr_a.len() > MAX_ROWS {
            return Err(format!("input exceeds maximum of {MAX_ROWS} rows"));
        }
        a_raw.extend(arr_a.iter().cloned());
        b_raw.extend(arr_b.iter().cloned());
        if let Some(m) = map.get("mode") {
            let ms = m
                .as_str()
                .ok_or_else(|| "field 'mode' must be 'binary' or 'continuous'".to_string())?;
            if ms != "binary" && ms != "continuous" {
                return Err("field 'mode' must be 'binary' or 'continuous'".to_string());
            }
            explicit_mode = Some(ms.to_string());
        }
        if let Some(iv) = map.get("iterations") {
            let it = iv
                .as_u64()
                .ok_or_else(|| "field 'iterations' must be a positive integer".to_string())?;
            if it == 0 {
                return Err("field 'iterations' must be at least 1".to_string());
            }
            iterations = (it as usize).min(MAX_BOOTSTRAP_ITERS);
        }
        if let Some(sv) = map.get("seed") {
            seed = sv
                .as_u64()
                .ok_or_else(|| "field 'seed' must be an unsigned integer".to_string())?;
        }
    } else {
        let rows = parse_jsonl_objects(trimmed)?;
        for (line_no, map) in rows {
            let av = map
                .get("a")
                .ok_or_else(|| format!("row {line_no}: missing field 'a'"))?;
            let bv = map
                .get("b")
                .ok_or_else(|| format!("row {line_no}: missing field 'b'"))?;
            a_raw.push(av.clone());
            b_raw.push(bv.clone());
        }
    }

    let mode = match explicit_mode {
        Some(m) => m,
        None => {
            if a_raw.iter().all(is_binary_value) && b_raw.iter().all(is_binary_value) {
                "binary".to_string()
            } else {
                "continuous".to_string()
            }
        }
    };

    let n = a_raw.len();
    let n_f = n as f64;

    if mode == "binary" {
        let mut both_pass = 0usize;
        let mut both_fail = 0usize;
        let mut a_only = 0usize;
        let mut b_only = 0usize;
        let mut diffs = Vec::with_capacity(n);

        for (i, (av, bv)) in a_raw.iter().zip(b_raw.iter()).enumerate() {
            let a = parse_binary(av, "a", i + 1)?;
            let b = parse_binary(bv, "b", i + 1)?;
            match (a, b) {
                (1, 1) => both_pass += 1,
                (0, 0) => both_fail += 1,
                (1, 0) => a_only += 1,
                _ => b_only += 1,
            }
            diffs.push(f64::from(b) - f64::from(a));
        }

        let rate_a = ((both_pass + a_only) as f64) / n_f;
        let rate_b = ((both_pass + b_only) as f64) / n_f;
        let diff = rate_b - rate_a;
        let discordant = a_only + b_only;
        let chi2_cc = if discordant == 0 {
            0.0
        } else {
            let num = ((a_only as f64) - (b_only as f64)).abs() - 1.0;
            let adj = num.max(0.0);
            adj * adj / (discordant as f64)
        };
        let p_value_exact = mcnemar_exact_two_sided(a_only, b_only);
        let (ci_low, ci_high, p_boot) = paired_bootstrap(&diffs, iterations, seed);

        Ok(json!({
            "kind": "significance",
            "mode": "binary",
            "n": n,
            "both_pass": both_pass,
            "both_fail": both_fail,
            "a_only": a_only,
            "b_only": b_only,
            "chi2_cc": round6(chi2_cc),
            "p_value_exact": clean_f64(p_value_exact),
            "rate_a": round6(rate_a),
            "rate_b": round6(rate_b),
            "diff": round6(diff),
            "bootstrap_iterations": iterations,
            "seed": seed,
            "ci95_low": round6(ci_low),
            "ci95_high": round6(ci_high),
            "p_value_bootstrap": clean_f64(p_boot),
        }))
    } else {
        let mut a_vals = Vec::with_capacity(n);
        let mut b_vals = Vec::with_capacity(n);
        let mut diffs = Vec::with_capacity(n);
        let mut wins_b = 0usize;
        let mut ties = 0usize;

        for (i, (av, bv)) in a_raw.iter().zip(b_raw.iter()).enumerate() {
            let a = finite_f64(av, "a", i + 1)?;
            let b = finite_f64(bv, "b", i + 1)?;
            a_vals.push(a);
            b_vals.push(b);
            let d = b - a;
            if !d.is_finite() {
                return Err(format!("row {}: difference overflows finite range", i + 1));
            }
            diffs.push(d);
            if b > a {
                wins_b += 1;
            } else if b == a {
                ties += 1;
            }
        }

        let mean_a = a_vals.iter().sum::<f64>() / n_f;
        let mean_b = b_vals.iter().sum::<f64>() / n_f;
        let mean_diff = diffs.iter().sum::<f64>() / n_f;
        let std_diff = if n >= 2 {
            let var = diffs
                .iter()
                .map(|d| {
                    let delta = d - mean_diff;
                    delta * delta
                })
                .sum::<f64>()
                / ((n - 1) as f64);
            var.max(0.0).sqrt()
        } else {
            0.0
        };
        let cohens_d = if std_diff > 0.0 {
            mean_diff / std_diff
        } else {
            0.0
        };
        let t_stat = if std_diff > 0.0 && n >= 2 {
            mean_diff / (std_diff / n_f.sqrt())
        } else {
            0.0
        };
        let win_rate_b = (wins_b as f64) / n_f;
        let tie_rate = (ties as f64) / n_f;
        let (ci_low, ci_high, p_boot) = paired_bootstrap(&diffs, iterations, seed);

        Ok(json!({
            "kind": "significance",
            "mode": "continuous",
            "n": n,
            "mean_a": round6(mean_a),
            "mean_b": round6(mean_b),
            "mean_diff": round6(mean_diff),
            "std_diff": round6(std_diff),
            "cohens_d": round6(cohens_d),
            "t_stat": round6(t_stat),
            "win_rate_b": round6(win_rate_b),
            "tie_rate": round6(tie_rate),
            "bootstrap_iterations": iterations,
            "seed": seed,
            "ci95_low": round6(ci_low),
            "ci95_high": round6(ci_high),
            "p_value_bootstrap": clean_f64(p_boot),
        }))
    }
}

// ---------------------------------------------------------------------------
// 4. Text Metrics (BLEU, ROUGE, Jaccard, Char Similarity)
// ---------------------------------------------------------------------------

fn tokenize_words(s: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn normalize_folded(s: &str) -> String {
    tokenize_words(s).join(" ")
}

fn ngram_counts(tokens: &[String], n: usize) -> BTreeMap<Vec<&str>, usize> {
    let mut counts = BTreeMap::new();
    if tokens.len() < n || n == 0 {
        return counts;
    }
    for window in tokens.windows(n) {
        let key: Vec<&str> = window.iter().map(String::as_str).collect();
        *counts.entry(key).or_insert(0) += 1;
    }
    counts
}

fn clipped_ngram_overlap(
    ref_tokens: &[String],
    cand_tokens: &[String],
    n: usize,
) -> (usize, usize) {
    if cand_tokens.len() < n || n == 0 {
        return (0, 0);
    }
    let cand_counts = ngram_counts(cand_tokens, n);
    let ref_counts = ngram_counts(ref_tokens, n);
    let total = cand_tokens.len() - n + 1;
    let mut clipped = 0usize;
    for (gram, c_cnt) in cand_counts {
        if let Some(&r_cnt) = ref_counts.get(&gram) {
            clipped += c_cnt.min(r_cnt);
        }
    }
    (clipped, total)
}

fn rouge_n_f1(ref_tokens: &[String], cand_tokens: &[String], n: usize) -> f64 {
    if ref_tokens.len() < n && cand_tokens.len() < n {
        return 1.0;
    }
    if ref_tokens.len() < n || cand_tokens.len() < n {
        return 0.0;
    }
    let (overlap, total_cand) = clipped_ngram_overlap(ref_tokens, cand_tokens, n);
    let total_ref = ref_tokens.len() - n + 1;
    let precision = (overlap as f64) / (total_cand as f64);
    let recall = (overlap as f64) / (total_ref as f64);
    if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    }
}

fn lcs_len(a: &[String], b: &[String]) -> usize {
    let a = if a.len() > MAX_LCS_TOKENS {
        &a[..MAX_LCS_TOKENS]
    } else {
        a
    };
    let b = if b.len() > MAX_LCS_TOKENS {
        &b[..MAX_LCS_TOKENS]
    } else {
        b
    };
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut prev = vec![0usize; short.len() + 1];
    let mut curr = vec![0usize; short.len() + 1];
    for lb in long {
        for (j, sa) in short.iter().enumerate() {
            if lb == sa {
                curr[j + 1] = prev[j] + 1;
            } else {
                curr[j + 1] = curr[j].max(prev[j + 1]);
            }
        }
        std::mem::swap(&mut prev, &mut curr);
        curr.fill(0);
    }
    prev[short.len()]
}

fn rouge_l(ref_tokens: &[String], cand_tokens: &[String]) -> (f64, f64, f64) {
    if ref_tokens.is_empty() && cand_tokens.is_empty() {
        return (1.0, 1.0, 1.0);
    }
    if ref_tokens.is_empty() || cand_tokens.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let r_len = ref_tokens.len().min(MAX_LCS_TOKENS) as f64;
    let c_len = cand_tokens.len().min(MAX_LCS_TOKENS) as f64;
    let lcs = lcs_len(ref_tokens, cand_tokens) as f64;
    let precision = lcs / c_len;
    let recall = lcs / r_len;
    let f1 = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };
    (precision, recall, f1)
}

fn set_jaccard(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let inter = a.intersection(b).count();
    let union = a.len() + b.len() - inter;
    if union == 0 {
        1.0
    } else {
        (inter as f64) / (union as f64)
    }
}

fn char_similarity(reference: &str, candidate: &str) -> (f64, bool) {
    let mut r_chars: Vec<char> = reference.chars().take(MAX_CHAR_SIM_LEN + 1).collect();
    let mut c_chars: Vec<char> = candidate.chars().take(MAX_CHAR_SIM_LEN + 1).collect();
    let truncated = r_chars.len() > MAX_CHAR_SIM_LEN || c_chars.len() > MAX_CHAR_SIM_LEN;
    r_chars.truncate(MAX_CHAR_SIM_LEN);
    c_chars.truncate(MAX_CHAR_SIM_LEN);

    let max_len = r_chars.len().max(c_chars.len());
    if max_len == 0 {
        return (1.0, truncated);
    }
    let (short, long) = if r_chars.len() <= c_chars.len() {
        (&r_chars, &c_chars)
    } else {
        (&c_chars, &r_chars)
    };
    let mut prev: Vec<usize> = (0..=short.len()).collect();
    let mut curr = vec![0usize; short.len() + 1];
    for (i, &lc) in long.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &sc) in short.iter().enumerate() {
            let cost = usize::from(lc != sc);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    let dist = prev[short.len()];
    let sim = 1.0 - (dist as f64) / (max_len as f64);
    (sim.clamp(0.0, 1.0), truncated)
}

fn bleu_scores(
    clipped: &[usize; 4],
    totals: &[usize; 4],
    ref_len: usize,
    cand_len: usize,
) -> (f64, [f64; 4]) {
    let bp = if cand_len == 0 {
        0.0
    } else if cand_len > ref_len {
        1.0
    } else {
        (1.0 - (ref_len as f64) / (cand_len as f64)).exp()
    };

    let mut precisions = [0.0f64; 4];
    for n in 0..4 {
        if totals[n] == 0 {
            precisions[n] = 0.0;
        } else if clipped[n] == 0 {
            precisions[n] = 1.0 / ((totals[n] + 1) as f64);
        } else {
            precisions[n] = (clipped[n] as f64) / (totals[n] as f64);
        }
    }

    let mut bleus = [0.0f64; 4];
    for k in 0..4 {
        if bp == 0.0 || precisions[..=k].iter().any(|&p| p <= 0.0) {
            bleus[k] = 0.0;
        } else {
            let log_avg = precisions[..=k].iter().map(|p| p.ln()).sum::<f64>() / ((k + 1) as f64);
            bleus[k] = (bp * log_avg.exp()).clamp(0.0, 1.0);
        }
    }
    (bp, bleus)
}

fn analyze_text_metrics(text: &str) -> Result<Value, String> {
    let rows = parse_jsonl_objects(text)?;
    let count = rows.len();
    let count_f = count as f64;

    let mut clipped = [0usize; 4];
    let mut totals = [0usize; 4];
    let mut total_ref_len = 0usize;
    let mut total_cand_len = 0usize;

    let mut rouge1_sum = 0.0;
    let mut rouge2_sum = 0.0;
    let mut rouge_l_p_sum = 0.0;
    let mut rouge_l_r_sum = 0.0;
    let mut rouge_l_f_sum = 0.0;
    let mut jaccard_sum = 0.0;
    let mut char_sim_sum = 0.0;
    let mut exact_matches = 0usize;
    let mut folded_matches = 0usize;
    let mut length_ratio_sum = 0.0;
    let mut truncated_rows = 0usize;

    for (line_no, map) in rows {
        let reference = map
            .get("reference")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("row {line_no}: field 'reference' must be a string"))?;
        let candidate = map
            .get("candidate")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("row {line_no}: field 'candidate' must be a string"))?;

        if reference == candidate {
            exact_matches += 1;
        }
        if normalize_folded(reference) == normalize_folded(candidate) {
            folded_matches += 1;
        }

        let ref_tokens = tokenize_words(reference);
        let cand_tokens = tokenize_words(candidate);
        total_ref_len += ref_tokens.len();
        total_cand_len += cand_tokens.len();

        for n in 1..=4 {
            let (c, t) = clipped_ngram_overlap(&ref_tokens, &cand_tokens, n);
            clipped[n - 1] += c;
            totals[n - 1] += t;
        }

        rouge1_sum += rouge_n_f1(&ref_tokens, &cand_tokens, 1);
        rouge2_sum += rouge_n_f1(&ref_tokens, &cand_tokens, 2);
        let (rp, rr, rf) = rouge_l(&ref_tokens, &cand_tokens);
        rouge_l_p_sum += rp;
        rouge_l_r_sum += rr;
        rouge_l_f_sum += rf;

        let ref_set: BTreeSet<String> = ref_tokens.iter().cloned().collect();
        let cand_set: BTreeSet<String> = cand_tokens.iter().cloned().collect();
        jaccard_sum += set_jaccard(&ref_set, &cand_set);

        let (csim, was_trunc) = char_similarity(reference, candidate);
        char_sim_sum += csim;
        if was_trunc {
            truncated_rows += 1;
        }

        let ratio = if ref_tokens.is_empty() {
            if cand_tokens.is_empty() { 1.0 } else { 0.0 }
        } else {
            (cand_tokens.len() as f64) / (ref_tokens.len() as f64)
        };
        length_ratio_sum += ratio;
    }

    let (bp, bleus) = bleu_scores(&clipped, &totals, total_ref_len, total_cand_len);

    Ok(json!({
        "kind": "text-metrics",
        "count": count,
        "bleu1": round6(bleus[0]),
        "bleu2": round6(bleus[1]),
        "bleu3": round6(bleus[2]),
        "bleu4": round6(bleus[3]),
        "brevity_penalty": round6(bp),
        "rouge1_f1": round6(rouge1_sum / count_f),
        "rouge2_f1": round6(rouge2_sum / count_f),
        "rouge_l_f1": round6(rouge_l_f_sum / count_f),
        "rouge_l_precision": round6(rouge_l_p_sum / count_f),
        "rouge_l_recall": round6(rouge_l_r_sum / count_f),
        "mean_token_jaccard": round6(jaccard_sum / count_f),
        "mean_char_similarity": round6(char_sim_sum / count_f),
        "exact_match_rate": round6((exact_matches as f64) / count_f),
        "folded_match_rate": round6((folded_matches as f64) / count_f),
        "mean_length_ratio": round6(length_ratio_sum / count_f),
        "char_sim_truncated_rows": truncated_rows,
    }))
}

// ---------------------------------------------------------------------------
// 5. RAG Evaluation (Offline Lexical/Heuristic RAGAS-inspired Audit)
// ---------------------------------------------------------------------------

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "but"
            | "if"
            | "in"
            | "on"
            | "at"
            | "to"
            | "for"
            | "of"
            | "with"
            | "by"
            | "from"
            | "as"
            | "is"
            | "am"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "it"
            | "its"
            | "this"
            | "that"
            | "these"
            | "those"
            | "do"
            | "does"
            | "did"
            | "has"
            | "have"
            | "had"
            | "can"
            | "could"
            | "will"
            | "would"
            | "shall"
            | "should"
            | "may"
            | "might"
            | "not"
            | "no"
            | "so"
            | "than"
            | "then"
            | "too"
            | "very"
            | "just"
            | "also"
            | "into"
            | "about"
            | "over"
            | "after"
            | "before"
            | "between"
            | "such"
            | "which"
            | "who"
            | "whom"
            | "what"
            | "when"
            | "where"
            | "why"
            | "how"
            | "we"
            | "you"
            | "they"
            | "he"
            | "she"
            | "our"
            | "your"
            | "their"
            | "his"
            | "her"
            | "my"
            | "me"
            | "us"
            | "them"
    )
}

fn content_words(s: &str) -> BTreeSet<String> {
    tokenize_words(s)
        .into_iter()
        .filter(|w| {
            !is_stopword(w) && (w.chars().count() > 1 || w.chars().all(|c| c.is_ascii_digit()))
        })
        .collect()
}

fn split_sentences(s: &str) -> Vec<&str> {
    s.split(['.', '!', '?', '\n'])
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .collect()
}

fn coverage_fraction(target: &BTreeSet<String>, source: &BTreeSet<String>) -> f64 {
    if target.is_empty() {
        return 1.0;
    }
    let hits = target.iter().filter(|w| source.contains(*w)).count();
    (hits as f64) / (target.len() as f64)
}

fn analyze_rag_eval(text: &str) -> Result<Value, String> {
    let rows = parse_jsonl_objects(text)?;
    let count = rows.len();
    let count_f = count as f64;

    let mut faithfulness_sum = 0.0;
    let mut grounding_rate_sum = 0.0;
    let mut unsupported_sentences = 0usize;
    let mut relevance_sum = 0.0;
    let mut recall_sum = 0.0;
    let mut reference_rows = 0usize;
    let mut precision_sum = 0.0;
    let mut redundancy_sum = 0.0;
    let mut contexts_total = 0usize;

    for (line_no, map) in rows {
        let query = map
            .get("query")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("row {line_no}: field 'query' must be a string"))?;
        let answer = map
            .get("answer")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("row {line_no}: field 'answer' must be a string"))?;
        let ctx_arr = map
            .get("contexts")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("row {line_no}: field 'contexts' must be an array"))?;

        let mut context_sets: Vec<BTreeSet<String>> = Vec::with_capacity(ctx_arr.len());
        let mut union_ctx: BTreeSet<String> = BTreeSet::new();
        for (ci, cv) in ctx_arr.iter().enumerate() {
            let cs = cv
                .as_str()
                .ok_or_else(|| format!("row {line_no}: context {ci} must be a string"))?;
            let words = content_words(cs);
            union_ctx.extend(words.iter().cloned());
            context_sets.push(words);
        }
        contexts_total += context_sets.len();

        let ref_words = match map.get("reference") {
            Some(Value::String(r)) if !r.trim().is_empty() => Some(content_words(r)),
            Some(Value::Null) | None => None,
            Some(Value::String(_)) => None,
            Some(_) => {
                return Err(format!(
                    "row {line_no}: field 'reference' must be a string or null"
                ));
            }
        };

        let query_words = content_words(query);
        let answer_words = content_words(answer);

        faithfulness_sum += coverage_fraction(&answer_words, &union_ctx);
        relevance_sum += coverage_fraction(&query_words, &answer_words);

        let sentences = split_sentences(answer);
        let mut content_sentences = 0usize;
        let mut grounded_sentences = 0usize;
        for sent in sentences {
            let sw = content_words(sent);
            if sw.is_empty() {
                continue;
            }
            content_sentences += 1;
            let best_overlap = context_sets
                .iter()
                .map(|cw| coverage_fraction(&sw, cw))
                .fold(0.0f64, f64::max);
            if best_overlap >= GROUNDING_THRESHOLD {
                grounded_sentences += 1;
            } else {
                unsupported_sentences += 1;
            }
        }
        grounding_rate_sum += if content_sentences == 0 {
            1.0
        } else {
            (grounded_sentences as f64) / (content_sentences as f64)
        };

        let mut qr_words = query_words.clone();
        if let Some(ref rw) = ref_words {
            recall_sum += coverage_fraction(rw, &union_ctx);
            reference_rows += 1;
            qr_words.extend(rw.iter().cloned());
        }

        let ctx_prec = if context_sets.is_empty() {
            0.0
        } else {
            let relevant_ctx = context_sets
                .iter()
                .filter(|cw| qr_words.iter().any(|w| cw.contains(w)))
                .count();
            (relevant_ctx as f64) / (context_sets.len() as f64)
        };
        precision_sum += ctx_prec;

        let ctx_red = if context_sets.len() < 2 {
            0.0
        } else {
            let mut pair_sum = 0.0;
            let mut pair_count = 0usize;
            for i in 0..context_sets.len() {
                for j in (i + 1)..context_sets.len() {
                    if !context_sets[i].is_empty() || !context_sets[j].is_empty() {
                        pair_sum += set_jaccard(&context_sets[i], &context_sets[j]);
                    }
                    pair_count += 1;
                }
            }
            pair_sum / (pair_count as f64)
        };
        redundancy_sum += ctx_red;
    }

    let context_recall = if reference_rows > 0 {
        Value::from(round6(recall_sum / (reference_rows as f64)))
    } else {
        Value::Null
    };

    Ok(json!({
        "kind": "rag-eval",
        "scoring_method": "lexical_heuristic_offline",
        "disclaimer": "Lexical overlap proxy only; not an LLM-as-judge evaluation.",
        "count": count,
        "reference_rows": reference_rows,
        "faithfulness_proxy": round6(faithfulness_sum / count_f),
        "sentence_grounding_rate": round6(grounding_rate_sum / count_f),
        "unsupported_sentences": unsupported_sentences,
        "answer_relevance_proxy": round6(relevance_sum / count_f),
        "context_recall_proxy": context_recall,
        "context_precision_proxy": round6(precision_sum / count_f),
        "context_redundancy": round6(redundancy_sum / count_f),
        "mean_contexts": round6((contexts_total as f64) / count_f),
    }))
}

// ---------------------------------------------------------------------------
// 6. JSON Schema Validation Subset
// ---------------------------------------------------------------------------

struct SchemaError {
    path: String,
    rule: &'static str,
}

fn value_matches_type(v: &Value, expected: &str) -> bool {
    match expected {
        "object" => v.is_object(),
        "array" => v.is_array(),
        "string" => v.is_string(),
        "number" => v.as_f64().is_some_and(f64::is_finite),
        "integer" => {
            v.is_i64()
                || v.is_u64()
                || v.as_f64()
                    .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
        }
        "boolean" => v.is_boolean(),
        "null" => v.is_null(),
        _ => false,
    }
}

fn sanitize_path_key(key: &str) -> String {
    let cleaned: String = key
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        .take(32)
        .collect();
    if cleaned.is_empty() {
        "key".to_string()
    } else {
        cleaned
    }
}

fn check_schema_depth(schema: &Value, depth: usize) -> Result<(), String> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(format!(
            "schema exceeds maximum nesting depth of {MAX_SCHEMA_DEPTH}"
        ));
    }
    let Some(obj) = schema.as_object() else {
        return Err("schema must be a JSON object".to_string());
    };
    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        for sub in props.values() {
            check_schema_depth(sub, depth + 1)?;
        }
    }
    if let Some(add) = obj.get("additionalProperties")
        && add.is_object()
    {
        check_schema_depth(add, depth + 1)?;
    }
    if let Some(items) = obj.get("items") {
        check_schema_depth(items, depth + 1)?;
    }
    if let Some(any_of) = obj.get("anyOf").and_then(Value::as_array) {
        for sub in any_of {
            check_schema_depth(sub, depth + 1)?;
        }
    }
    if let Some(one_of) = obj.get("oneOf").and_then(Value::as_array) {
        for sub in one_of {
            check_schema_depth(sub, depth + 1)?;
        }
    }
    Ok(())
}

fn validate_against_schema(
    val: &Value,
    schema: &Map<String, Value>,
    path: &str,
    depth: usize,
    errors: &mut Vec<SchemaError>,
) {
    if depth > MAX_SCHEMA_DEPTH {
        errors.push(SchemaError {
            path: path.to_string(),
            rule: "maxDepth",
        });
        return;
    }

    if let Some(type_val) = schema.get("type") {
        let ok = match type_val {
            Value::String(s) => value_matches_type(val, s),
            Value::Array(arr) => arr
                .iter()
                .filter_map(Value::as_str)
                .any(|s| value_matches_type(val, s)),
            _ => false,
        };
        if !ok {
            errors.push(SchemaError {
                path: path.to_string(),
                rule: "type",
            });
            return;
        }
    }

    if let Some(c) = schema.get("const")
        && val != c
    {
        errors.push(SchemaError {
            path: path.to_string(),
            rule: "const",
        });
    }

    if let Some(arr) = schema.get("enum").and_then(Value::as_array)
        && !arr.iter().any(|candidate| candidate == val)
    {
        errors.push(SchemaError {
            path: path.to_string(),
            rule: "enum",
        });
    }

    if let Some(s) = val.as_str() {
        let len = s.chars().count();
        if let Some(min_l) = schema.get("minLength").and_then(Value::as_u64)
            && (len as u64) < min_l
        {
            errors.push(SchemaError {
                path: path.to_string(),
                rule: "minLength",
            });
        }
        if let Some(max_l) = schema.get("maxLength").and_then(Value::as_u64)
            && (len as u64) > max_l
        {
            errors.push(SchemaError {
                path: path.to_string(),
                rule: "maxLength",
            });
        }
    }

    if let Some(num) = val.as_f64() {
        if let Some(min_v) = schema.get("minimum").and_then(Value::as_f64)
            && num < min_v
        {
            errors.push(SchemaError {
                path: path.to_string(),
                rule: "minimum",
            });
        }
        if let Some(max_v) = schema.get("maximum").and_then(Value::as_f64)
            && num > max_v
        {
            errors.push(SchemaError {
                path: path.to_string(),
                rule: "maximum",
            });
        }
    }

    if let Some(arr) = val.as_array() {
        let len = arr.len() as u64;
        if let Some(min_i) = schema.get("minItems").and_then(Value::as_u64)
            && len < min_i
        {
            errors.push(SchemaError {
                path: path.to_string(),
                rule: "minItems",
            });
        }
        if let Some(max_i) = schema.get("maxItems").and_then(Value::as_u64)
            && len > max_i
        {
            errors.push(SchemaError {
                path: path.to_string(),
                rule: "maxItems",
            });
        }
        if let Some(items_schema) = schema.get("items").and_then(Value::as_object) {
            for (idx, item) in arr.iter().enumerate() {
                let child_path = format!("{path}[{idx}]");
                validate_against_schema(item, items_schema, &child_path, depth + 1, errors);
            }
        }
    }

    if let Some(obj) = val.as_object() {
        if let Some(req) = schema.get("required").and_then(Value::as_array) {
            for r in req.iter().filter_map(Value::as_str) {
                if !obj.contains_key(r) {
                    let child_path = format!("{path}.{}", sanitize_path_key(r));
                    errors.push(SchemaError {
                        path: child_path,
                        rule: "required",
                    });
                }
            }
        }
        let props = schema.get("properties").and_then(Value::as_object);
        if let Some(props_map) = props {
            for (k, sub_v) in props_map {
                if let Some(field_val) = obj.get(k)
                    && let Some(sub_schema) = sub_v.as_object()
                {
                    let child_path = format!("{path}.{}", sanitize_path_key(k));
                    validate_against_schema(field_val, sub_schema, &child_path, depth + 1, errors);
                }
            }
        }
        if let Some(add_props) = schema.get("additionalProperties") {
            for (k, field_val) in obj {
                let defined = props.is_some_and(|p| p.contains_key(k));
                if defined {
                    continue;
                }
                match add_props {
                    Value::Bool(false) => {
                        let child_path = format!("{path}.{}", sanitize_path_key(k));
                        errors.push(SchemaError {
                            path: child_path,
                            rule: "additionalProperties",
                        });
                    }
                    Value::Object(sub_schema) => {
                        let child_path = format!("{path}.{}", sanitize_path_key(k));
                        validate_against_schema(
                            field_val,
                            sub_schema,
                            &child_path,
                            depth + 1,
                            errors,
                        );
                    }
                    _ => {}
                }
            }
        }
    }

    if let Some(any_of) = schema.get("anyOf").and_then(Value::as_array) {
        let matched = any_of.iter().any(|sub| {
            let Some(sub_obj) = sub.as_object() else {
                return false;
            };
            let mut sub_errors = Vec::new();
            validate_against_schema(val, sub_obj, path, depth + 1, &mut sub_errors);
            sub_errors.is_empty()
        });
        if !matched {
            errors.push(SchemaError {
                path: path.to_string(),
                rule: "anyOf",
            });
        }
    }

    if let Some(one_of) = schema.get("oneOf").and_then(Value::as_array) {
        let matches = one_of
            .iter()
            .filter(|sub| {
                let Some(sub_obj) = sub.as_object() else {
                    return false;
                };
                let mut sub_errors = Vec::new();
                validate_against_schema(val, sub_obj, path, depth + 1, &mut sub_errors);
                sub_errors.is_empty()
            })
            .count();
        if matches != 1 {
            errors.push(SchemaError {
                path: path.to_string(),
                rule: "oneOf",
            });
        }
    }
}

fn analyze_json_schema(text: &str) -> Result<Value, String> {
    let parsed: Value =
        serde_json::from_str(text.trim()).map_err(|_| "invalid JSON payload".to_string())?;
    let root = parsed
        .as_object()
        .ok_or_else(|| "expected JSON object with 'schema' and 'outputs'".to_string())?;
    let schema_val = root
        .get("schema")
        .ok_or_else(|| "missing field 'schema'".to_string())?;
    check_schema_depth(schema_val, 0)?;
    let schema_obj = schema_val
        .as_object()
        .ok_or_else(|| "field 'schema' must be a JSON object".to_string())?;
    let outputs = root
        .get("outputs")
        .and_then(Value::as_array)
        .ok_or_else(|| "field 'outputs' must be an array".to_string())?;
    if outputs.is_empty() {
        return Err("field 'outputs' must not be empty".to_string());
    }
    if outputs.len() > MAX_ROWS {
        return Err(format!(
            "field 'outputs' exceeds maximum of {MAX_ROWS} rows"
        ));
    }

    let total = outputs.len();
    let mut valid = 0usize;
    let mut invalid = 0usize;
    let mut rule_failures: BTreeMap<String, usize> = BTreeMap::new();
    let mut invalid_indices: Vec<usize> = Vec::new();
    let mut sample_errors: Vec<Value> = Vec::new();

    for (idx, item) in outputs.iter().enumerate() {
        let mut errors = Vec::new();
        let candidate_owned;
        let candidate = if let Some(raw_str) = item.as_str() {
            match serde_json::from_str::<Value>(raw_str) {
                Ok(v) => {
                    candidate_owned = v;
                    &candidate_owned
                }
                Err(_) => {
                    errors.push(SchemaError {
                        path: "$".to_string(),
                        rule: "json_parse",
                    });
                    item
                }
            }
        } else {
            item
        };

        if errors.is_empty() {
            validate_against_schema(candidate, schema_obj, "$", 0, &mut errors);
        }

        if errors.is_empty() {
            valid += 1;
        } else {
            invalid += 1;
            if invalid_indices.len() < MAX_SAMPLES {
                invalid_indices.push(idx);
            }
            for err in errors {
                *rule_failures.entry(err.rule.to_string()).or_insert(0) += 1;
                if sample_errors.len() < MAX_SAMPLES {
                    sample_errors.push(json!({
                        "index": idx,
                        "path": err.path,
                        "rule": err.rule,
                    }));
                }
            }
        }
    }

    Ok(json!({
        "kind": "json-schema",
        "total": total,
        "valid": valid,
        "invalid": invalid,
        "pass_rate": round6((valid as f64) / (total as f64)),
        "rule_failures": rule_failures,
        "invalid_indices": invalid_indices,
        "sample_errors": sample_errors,
    }))
}

// ---------------------------------------------------------------------------
// 7. Prompt Diff Regression Suite
// ---------------------------------------------------------------------------

enum Assertion {
    Contains(String),
    NotContains(String),
    Prefix(String),
    Suffix(String),
    Exact(String),
    Folded(String),
    JsonValid,
    MinChars(usize),
    MaxChars(usize),
}

impl Assertion {
    fn from_value(v: &Value, case_idx: usize, assertion_idx: usize) -> Result<Self, String> {
        let obj = v
            .as_object()
            .ok_or_else(|| format!("case {case_idx} assertion {assertion_idx}: expected object"))?;
        let kind = obj.get("kind").and_then(Value::as_str).ok_or_else(|| {
            format!("case {case_idx} assertion {assertion_idx}: missing string 'kind'")
        })?;
        match kind {
            "contains" | "not_contains" | "prefix" | "suffix" | "exact" | "folded" => {
                let s = obj
                    .get("value")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        format!(
                            "case {case_idx} assertion {assertion_idx}: '{kind}' requires string 'value'"
                        )
                    })?
                    .to_string();
                Ok(match kind {
                    "contains" => Self::Contains(s),
                    "not_contains" => Self::NotContains(s),
                    "prefix" => Self::Prefix(s),
                    "suffix" => Self::Suffix(s),
                    "exact" => Self::Exact(s),
                    _ => Self::Folded(s),
                })
            }
            "json_valid" => Ok(Self::JsonValid),
            "min_chars" | "max_chars" => {
                let n = obj
                    .get("value")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        format!(
                            "case {case_idx} assertion {assertion_idx}: '{kind}' requires non-negative integer 'value'"
                        )
                    })? as usize;
                Ok(if kind == "min_chars" {
                    Self::MinChars(n)
                } else {
                    Self::MaxChars(n)
                })
            }
            _ => Err(format!(
                "case {case_idx} assertion {assertion_idx}: unsupported assertion kind"
            )),
        }
    }

    fn evaluate(&self, output: &str) -> bool {
        match self {
            Self::Contains(s) => output.contains(s.as_str()),
            Self::NotContains(s) => !output.contains(s.as_str()),
            Self::Prefix(s) => output.starts_with(s.as_str()),
            Self::Suffix(s) => output.ends_with(s.as_str()),
            Self::Exact(s) => output == s,
            Self::Folded(s) => normalize_folded(output) == normalize_folded(s),
            Self::JsonValid => serde_json::from_str::<Value>(output).is_ok(),
            Self::MinChars(n) => output.chars().count() >= *n,
            Self::MaxChars(n) => output.chars().count() <= *n,
        }
    }
}

struct ParsedCase {
    id: String,
    assertions: Vec<Assertion>,
    outputs: BTreeMap<String, String>,
}

#[derive(Default)]
struct ModelStats {
    passed: usize,
    failed: usize,
    assertions_passed: usize,
    assertions_total: usize,
    case_results: Vec<bool>,
}

fn analyze_prompt_diff(text: &str) -> Result<Value, String> {
    let parsed: Value =
        serde_json::from_str(text.trim()).map_err(|_| "invalid JSON payload".to_string())?;
    let root = parsed
        .as_object()
        .ok_or_else(|| "expected JSON object with 'cases'".to_string())?;
    let raw_cases = root
        .get("cases")
        .and_then(Value::as_array)
        .ok_or_else(|| "field 'cases' must be an array".to_string())?;
    if raw_cases.is_empty() {
        return Err("field 'cases' must not be empty".to_string());
    }
    if raw_cases.len() > MAX_ROWS {
        return Err(format!("field 'cases' exceeds maximum of {MAX_ROWS} rows"));
    }

    let mut cases = Vec::with_capacity(raw_cases.len());
    let mut model_set: BTreeSet<String> = BTreeSet::new();

    for (c_idx, cv) in raw_cases.iter().enumerate() {
        let obj = cv
            .as_object()
            .ok_or_else(|| format!("case {c_idx}: expected JSON object"))?;
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .map(|s| sanitize_id(s, c_idx))
            .unwrap_or_else(|| format!("case-{}", c_idx + 1));

        let raw_assertions = obj
            .get("assertions")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("case {c_idx}: field 'assertions' must be an array"))?;
        let mut assertions = Vec::with_capacity(raw_assertions.len());
        for (a_idx, av) in raw_assertions.iter().enumerate() {
            assertions.push(Assertion::from_value(av, c_idx, a_idx)?);
        }

        let raw_outputs = obj
            .get("outputs")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("case {c_idx}: field 'outputs' must be an object"))?;
        let mut outputs = BTreeMap::new();
        for (model_raw, ov) in raw_outputs {
            let model_id = sanitize_id(model_raw, outputs.len());
            let out_str = ov
                .as_str()
                .ok_or_else(|| format!("case {c_idx}: model output must be a string"))?;
            model_set.insert(model_id.clone());
            outputs.insert(model_id, out_str.to_string());
        }

        cases.push(ParsedCase {
            id,
            assertions,
            outputs,
        });
    }

    if model_set.is_empty() {
        return Err("no model outputs found in cases".to_string());
    }

    let models: Vec<String> = model_set.into_iter().collect();
    let baseline_model = models[0].clone();
    let mut stats: BTreeMap<String, ModelStats> = BTreeMap::new();

    for model in &models {
        let mut st = ModelStats {
            case_results: Vec::with_capacity(cases.len()),
            ..ModelStats::default()
        };
        for case in &cases {
            let a_total = case.assertions.len();
            st.assertions_total += a_total;
            let case_pass = match case.outputs.get(model) {
                Some(output) => {
                    let mut a_pass = 0usize;
                    for assertion in &case.assertions {
                        if assertion.evaluate(output) {
                            a_pass += 1;
                        }
                    }
                    st.assertions_passed += a_pass;
                    a_pass == a_total
                }
                None => false,
            };
            if case_pass {
                st.passed += 1;
            } else {
                st.failed += 1;
            }
            st.case_results.push(case_pass);
        }
        stats.insert(model.clone(), st);
    }

    let mut per_model = Map::new();
    let total_cases = cases.len() as f64;
    for model in &models {
        let st = &stats[model];
        let a_rate = if st.assertions_total > 0 {
            (st.assertions_passed as f64) / (st.assertions_total as f64)
        } else {
            1.0
        };
        per_model.insert(
            model.clone(),
            json!({
                "passed": st.passed,
                "failed": st.failed,
                "pass_rate": round6((st.passed as f64) / total_cases),
                "assertion_pass_rate": round6(a_rate),
            }),
        );
    }

    let base_results = &stats[&baseline_model].case_results;
    let mut head_to_head = Map::new();
    for model in models.iter().skip(1) {
        let m_results = &stats[model].case_results;
        let mut wins = 0usize;
        let mut regressions = 0usize;
        let mut ties = 0usize;
        let mut regression_ids: Vec<String> = Vec::new();
        for (idx, (&b_ok, &m_ok)) in base_results.iter().zip(m_results.iter()).enumerate() {
            match (b_ok, m_ok) {
                (false, true) => wins += 1,
                (true, false) => {
                    regressions += 1;
                    if regression_ids.len() < MAX_SAMPLES {
                        regression_ids.push(cases[idx].id.clone());
                    }
                }
                _ => ties += 1,
            }
        }
        let net = (wins as i64) - (regressions as i64);
        head_to_head.insert(
            model.clone(),
            json!({
                "wins": wins,
                "regressions": regressions,
                "ties": ties,
                "net": net,
                "regression_ids": regression_ids,
            }),
        );
    }

    Ok(json!({
        "kind": "prompt-diff",
        "cases": cases.len(),
        "models": models,
        "baseline_model": baseline_model,
        "per_model": per_model,
        "head_to_head": head_to_head,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn rejects_unknown_kind_and_oversized_input() {
        assert!(analyze("unknown-kind", "{}").is_err());
        let big = "a".repeat(MAX_INPUT_BYTES + 1);
        assert!(analyze("calibration", &big).is_err());
    }

    #[test]
    fn calibration_wrapper_and_jsonl() {
        let input = r#"{"rows":[{"prob":0.9,"label":1},{"prob":0.8,"label":true},{"prob":0.2,"label":0},{"prob":0.1,"label":false}],"bins":5}"#;
        let out = analyze("calibration", input).unwrap();
        assert_eq!(out["kind"], "calibration");
        assert_eq!(out["count"], 4);
        assert!(approx(out["positive_rate"].as_f64().unwrap(), 0.5, 1e-6));
        assert!(approx(out["mean_confidence"].as_f64().unwrap(), 0.5, 1e-6));
        assert!(approx(
            out["overconfidence_gap"].as_f64().unwrap(),
            0.0,
            1e-6
        ));
        assert!(approx(out["brier_score"].as_f64().unwrap(), 0.025, 1e-6));
        assert_eq!(out["bins"].as_array().unwrap().len(), 5);
        assert!(out["ece"].as_f64().unwrap() > 0.1);
        assert!(out["mce"].as_f64().unwrap() >= out["ece"].as_f64().unwrap());

        let jsonl = "{\"prob\":1.0,\"label\":1}\n{\"prob\":0.0,\"label\":0}\n";
        let out2 = analyze("calibration", jsonl).unwrap();
        assert_eq!(out2["count"], 2);
        assert!(approx(out2["brier_score"].as_f64().unwrap(), 0.0, 1e-6));
        assert!(approx(out2["ece"].as_f64().unwrap(), 0.0, 1e-6));
        assert!(out2["log_loss"].as_f64().unwrap().is_finite());

        assert!(analyze("calibration", r#"{"prob":1.5,"label":1}"#).is_err());
        assert!(
            analyze(
                "calibration",
                r#"{"rows":[{"prob":0.5,"label":1}],"bins":1}"#
            )
            .is_err()
        );
    }

    #[test]
    fn roc_pr_perfect_and_ties() {
        let perfect = r#"{"scores":[0.95,0.8,0.3,0.1],"labels":[1,1,0,0]}"#;
        let out = analyze("roc-pr", perfect).unwrap();
        assert_eq!(out["kind"], "roc-pr");
        assert_eq!(out["positives"], 2);
        assert_eq!(out["negatives"], 2);
        assert!(approx(out["auroc"].as_f64().unwrap(), 1.0, 1e-6));
        assert!(approx(
            out["average_precision"].as_f64().unwrap(),
            1.0,
            1e-6
        ));
        assert!(approx(out["best_f1"].as_f64().unwrap(), 1.0, 1e-6));
        assert!(approx(out["best_youden_j"].as_f64().unwrap(), 1.0, 1e-6));
        assert!(out["roc_curve"].as_array().unwrap().len() <= MAX_CURVE_POINTS);
        assert!(out["pr_curve"].as_array().unwrap().len() <= MAX_CURVE_POINTS);

        // Complete tie should yield AUROC = 0.5
        let tied = "{\"score\":0.5,\"label\":1}\n{\"score\":0.5,\"label\":0}\n";
        let out_tied = analyze("roc-pr", tied).unwrap();
        assert!(approx(out_tied["auroc"].as_f64().unwrap(), 0.5, 1e-6));

        // Single class must fail
        assert!(analyze("roc-pr", r#"{"scores":[0.1,0.9],"labels":[1,1]}"#).is_err());
    }

    #[test]
    fn roc_pr_downsamples_large_curves() {
        let mut lines = String::new();
        for i in 0..200 {
            let label = usize::from(i >= 100);
            lines.push_str(&format!("{{\"score\":{i},\"label\":{label}}}\n"));
        }
        let out = analyze("roc-pr", &lines).unwrap();
        assert!(out["roc_curve"].as_array().unwrap().len() <= MAX_CURVE_POINTS);
        assert!(out["pr_curve"].as_array().unwrap().len() <= MAX_CURVE_POINTS);
        assert!(approx(out["auroc"].as_f64().unwrap(), 1.0, 1e-6));
    }

    #[test]
    fn significance_binary_and_continuous() {
        let bin = r#"{
            "a":[1,0,0,0,0,0,0,0,0,0,0,0,1,1],
            "b":[1,1,1,1,1,1,1,1,1,1,1,1,0,1],
            "mode":"binary",
            "iterations":500,
            "seed":7
        }"#;
        let out = analyze("significance", bin).unwrap();
        assert_eq!(out["kind"], "significance");
        assert_eq!(out["mode"], "binary");
        assert_eq!(out["both_pass"], 2);
        assert_eq!(out["a_only"], 1);
        assert_eq!(out["b_only"], 11);
        assert!(out["p_value_exact"].as_f64().unwrap() < 0.01);
        assert!(out["ci95_low"].as_f64().unwrap() > 0.0);

        // Deterministic reproducibility
        let out_rep = analyze("significance", bin).unwrap();
        assert_eq!(out["ci95_low"], out_rep["ci95_low"]);
        assert_eq!(out["ci95_high"], out_rep["ci95_high"]);

        // Zero discordant pairs edge case
        let zero_disc = r#"{"a":[1,0,1,0],"b":[1,0,1,0],"mode":"binary"}"#;
        let out_z = analyze("significance", zero_disc).unwrap();
        assert_eq!(out_z["chi2_cc"], 0.0);
        assert_eq!(out_z["p_value_exact"], 1.0);

        // Continuous JSONL paired
        let cont = "{\"a\":1.0,\"b\":3.0}\n{\"a\":2.0,\"b\":4.0}\n{\"a\":3.0,\"b\":5.0}\n";
        let out_c = analyze("significance", cont).unwrap();
        assert_eq!(out_c["mode"], "continuous");
        assert!(approx(out_c["mean_diff"].as_f64().unwrap(), 2.0, 1e-6));
        assert!(approx(out_c["std_diff"].as_f64().unwrap(), 0.0, 1e-6));
        assert!(approx(out_c["cohens_d"].as_f64().unwrap(), 0.0, 1e-6));
        assert!(approx(out_c["win_rate_b"].as_f64().unwrap(), 1.0, 1e-6));
        assert!(approx(out_c["tie_rate"].as_f64().unwrap(), 0.0, 1e-6));
    }

    #[test]
    fn text_metrics_exact_partial_and_privacy() {
        let secret = "SUPER_SECRET_SENTINEL_9988";
        let jsonl = format!(
            "{{\"reference\":\"the quick brown fox jumps over {secret}\",\"candidate\":\"the quick brown fox jumps over {secret}\"}}\n"
        );
        let out = analyze("text-metrics", &jsonl).unwrap();
        assert_eq!(out["kind"], "text-metrics");
        assert!(approx(out["bleu1"].as_f64().unwrap(), 1.0, 1e-6));
        assert!(approx(out["bleu4"].as_f64().unwrap(), 1.0, 1e-6));
        assert!(approx(out["rouge1_f1"].as_f64().unwrap(), 1.0, 1e-6));
        assert!(approx(out["rouge2_f1"].as_f64().unwrap(), 1.0, 1e-6));
        assert!(approx(out["rouge_l_f1"].as_f64().unwrap(), 1.0, 1e-6));
        assert!(approx(
            out["mean_token_jaccard"].as_f64().unwrap(),
            1.0,
            1e-6
        ));
        assert!(approx(
            out["mean_char_similarity"].as_f64().unwrap(),
            1.0,
            1e-6
        ));
        assert!(approx(out["exact_match_rate"].as_f64().unwrap(), 1.0, 1e-6));
        assert!(approx(
            out["folded_match_rate"].as_f64().unwrap(),
            1.0,
            1e-6
        ));
        assert!(!out.to_string().contains(secret));

        let folded = "{\"reference\":\"Hello, World!\",\"candidate\":\"hello   world\"}\n";
        let out_f = analyze("text-metrics", folded).unwrap();
        assert_eq!(out_f["exact_match_rate"], 0.0);
        assert_eq!(out_f["folded_match_rate"], 1.0);
    }

    #[test]
    fn rag_eval_metrics_and_privacy() {
        let secret = "RAG_PRIVATE_PAYLOAD_7711";
        let line = format!(
            "{{\"query\":\"What color is the sky? {secret}\",\"answer\":\"The sky appears blue during daylight. Mars is purple.\",\"contexts\":[\"The sky appears blue during daylight because of Rayleigh scattering.\",\"Rayleigh scattering affects blue light.\"],\"reference\":\"The sky appears blue during daylight.\"}}\n"
        );
        let out = analyze("rag-eval", &line).unwrap();
        assert_eq!(out["kind"], "rag-eval");
        assert_eq!(out["scoring_method"], "lexical_heuristic_offline");
        assert_eq!(
            out["disclaimer"],
            "Lexical overlap proxy only; not an LLM-as-judge evaluation."
        );
        assert_eq!(out["unsupported_sentences"], 1);
        assert!(out["sentence_grounding_rate"].as_f64().unwrap() < 1.0);
        assert!(out["faithfulness_proxy"].as_f64().unwrap() < 1.0);
        assert!(approx(
            out["context_recall_proxy"].as_f64().unwrap(),
            1.0,
            1e-6
        ));
        assert!(out["context_redundancy"].as_f64().unwrap() > 0.0);
        assert!(!out.to_string().contains(secret));

        // Without reference -> null
        let no_ref = r#"{"query":"sky color","answer":"blue sky","contexts":["blue sky above"]}"#;
        let out_nr = analyze("rag-eval", no_ref).unwrap();
        assert!(out_nr["context_recall_proxy"].is_null());
    }

    #[test]
    fn json_schema_validation_and_privacy() {
        let secret = "LEAK_ME_NOT_SCHEMA_VAL";
        let payload = json!({
            "schema": {
                "type": "object",
                "required": ["name", "score"],
                "additionalProperties": false,
                "properties": {
                    "name": {"type": "string", "minLength": 2, "maxLength": 10},
                    "score": {"type": "number", "minimum": 0, "maximum": 1},
                    "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
                    "choice": {"oneOf": [{"const": "a"}, {"enum": ["b", "c"]}]}
                }
            },
            "outputs": [
                {"name": "ok", "score": 0.5, "tags": ["x"], "choice": "b"},
                "{\"name\":\"ok\",\"score\":0.9}",
                {"name": secret, "score": 2.0, "extra": true},
                "not valid json"
            ]
        })
        .to_string();
        let out = analyze("json-schema", &payload).unwrap();
        assert_eq!(out["kind"], "json-schema");
        assert_eq!(out["total"], 4);
        assert_eq!(out["valid"], 2);
        assert_eq!(out["invalid"], 2);
        assert_eq!(out["invalid_indices"], json!([2, 3]));
        let rf = out["rule_failures"].as_object().unwrap();
        assert_eq!(rf.get("maxLength").and_then(Value::as_u64), Some(1));
        assert_eq!(rf.get("maximum").and_then(Value::as_u64), Some(1));
        assert_eq!(
            rf.get("additionalProperties").and_then(Value::as_u64),
            Some(1)
        );
        assert_eq!(rf.get("json_parse").and_then(Value::as_u64), Some(1));
        assert!(!out.to_string().contains(secret));

        // Excessive schema depth rejected
        let mut deep = json!({"type": "string"});
        for _ in 0..=MAX_SCHEMA_DEPTH + 1 {
            deep = json!({"type": "array", "items": deep});
        }
        let deep_req = json!({"schema": deep, "outputs": [[]]}).to_string();
        assert!(analyze("json-schema", &deep_req).is_err());
    }

    #[test]
    fn prompt_diff_baseline_regressions_and_privacy() {
        let secret = "PROMPT_DIFF_SECRET_5544";
        let payload = json!({
            "cases": [
                {
                    "id": "geo-1",
                    "assertions": [
                        {"kind": "contains", "value": "Paris"},
                        {"kind": "not_contains", "value": "Berlin"},
                        {"kind": "min_chars", "value": 5}
                    ],
                    "outputs": {
                        "modelB": format!("Paris is nice {secret}"),
                        "modelA": "Paris is the capital"
                    }
                },
                {
                    "id": "json-1",
                    "assertions": [
                        {"kind": "json_valid"},
                        {"kind": "max_chars", "value": 20}
                    ],
                    "outputs": {
                        "modelA": "not-json",
                        "modelB": "{\"ok\":true}"
                    }
                },
                {
                    "id": "fold-1",
                    "assertions": [
                        {"kind": "folded", "value": "Hello World"},
                        {"kind": "prefix", "value": "hello"},
                        {"kind": "suffix", "value": "!"}
                    ],
                    "outputs": {
                        "modelA": "hello, world!",
                        "modelB": "nope"
                    }
                }
            ]
        })
        .to_string();

        let out = analyze("prompt-diff", &payload).unwrap();
        assert_eq!(out["kind"], "prompt-diff");
        assert_eq!(out["baseline_model"], "modelA");
        assert_eq!(out["models"], json!(["modelA", "modelB"]));
        assert_eq!(out["per_model"]["modelA"]["passed"], 2);
        assert_eq!(out["per_model"]["modelB"]["passed"], 2);
        assert_eq!(out["head_to_head"]["modelB"]["wins"], 1);
        assert_eq!(out["head_to_head"]["modelB"]["regressions"], 1);
        assert_eq!(out["head_to_head"]["modelB"]["ties"], 1);
        assert_eq!(out["head_to_head"]["modelB"]["net"], 0);
        assert_eq!(
            out["head_to_head"]["modelB"]["regression_ids"],
            json!(["fold-1"])
        );
        assert!(!out.to_string().contains(secret));

        // Bad assertion kind must not echo value
        let bad = json!({
            "cases": [{
                "id": "c1",
                "assertions": [{"kind": "bogus", "value": secret}],
                "outputs": {"m1": "x"}
            }]
        })
        .to_string();
        let err = analyze("prompt-diff", &bad).unwrap_err();
        assert!(!err.contains(secret));
    }
}
