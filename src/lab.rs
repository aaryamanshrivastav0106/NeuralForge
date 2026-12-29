use serde_json::{Map, Value, json};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

const MAX_INPUT_BYTES: usize = 256 * 1024;
const MAX_ROWS: usize = 4096;
const MAX_POINTS: usize = 2048;
const MAX_DIMENSIONS: usize = 128;
const MAX_K: usize = 128;
const MAX_KMEANS_ITERS: usize = 64;
const KMEANS_TOL: f64 = 1e-12;
const EMA_ALPHA: f64 = 0.2;

pub fn analyze(kind: &str, text: &str) -> Result<serde_json::Value, String> {
    if text.len() > MAX_INPUT_BYTES {
        return Err(format!("input exceeds maximum of {MAX_INPUT_BYTES} bytes"));
    }
    match kind {
        "training" => analyze_training(text),
        "distill" => analyze_distill(text),
        "cluster" => analyze_cluster(text),
        "prompt-suite" => analyze_prompt_suite(text),
        _ => Err("unsupported lab analysis kind".into()),
    }
}

fn non_empty_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines().enumerate().filter_map(|(idx, raw)| {
        let trimmed = raw.trim();
        (!trimmed.is_empty()).then_some((idx + 1, trimmed))
    })
}

fn parse_finite_f64(val: &Value, field: &str) -> Result<f64, String> {
    val.as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("{field} must be a finite number"))
}

fn check_finite(val: f64, label: &str) -> Result<f64, String> {
    if val.is_finite() {
        Ok(val)
    } else {
        Err(format!("{label} produced non-finite value"))
    }
}

fn parse_json_object_line(line_no: usize, line: &str) -> Result<Map<String, Value>, String> {
    let parsed: Value =
        serde_json::from_str(line).map_err(|_| format!("line {line_no}: invalid JSON"))?;
    match parsed {
        Value::Object(map) => Ok(map),
        _ => Err(format!("line {line_no}: expected JSON object")),
    }
}

fn req_string<'a>(
    map: &'a Map<String, Value>,
    field: &str,
    line_no: usize,
) -> Result<&'a str, String> {
    map.get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("line {line_no}: missing or non-string '{field}'"))
}

struct TrainPoint {
    step: u64,
    loss: f64,
    val_loss: Option<f64>,
}

fn linear_slope(xs: &[f64], ys: &[f64], label: &str) -> Result<Option<f64>, String> {
    if xs.len() < 2 || xs.len() != ys.len() {
        return Ok(None);
    }
    let n = xs.len() as f64;
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        sum_x = check_finite(sum_x + x, label)?;
        sum_y = check_finite(sum_y + y, label)?;
    }
    let mean_x = check_finite(sum_x / n, label)?;
    let mean_y = check_finite(sum_y / n, label)?;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = check_finite(x - mean_x, label)?;
        let dy = check_finite(y - mean_y, label)?;
        num = check_finite(num + check_finite(dx * dy, label)?, label)?;
        den = check_finite(den + check_finite(dx * dx, label)?, label)?;
    }
    if den == 0.0 {
        return Ok(None);
    }
    Ok(Some(check_finite(num / den, label)?))
}

fn analyze_training(text: &str) -> Result<Value, String> {
    let mut points = Vec::new();
    let mut seen_steps = HashSet::new();
    let mut last_input_step: Option<u64> = None;
    let mut out_of_order_rows = 0usize;

    for (line_no, line) in non_empty_lines(text) {
        if points.len() >= MAX_ROWS {
            return Err(format!("training input exceeds maximum of {MAX_ROWS} rows"));
        }
        let map = parse_json_object_line(line_no, line)?;
        let step = map
            .get("step")
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("line {line_no}: step must be a non-negative integer"))?;
        if !seen_steps.insert(step) {
            return Err(format!("line {line_no}: duplicate step {step}"));
        }
        if last_input_step.is_some_and(|prev| step < prev) {
            out_of_order_rows += 1;
        }
        last_input_step = Some(step);

        let loss_val = map
            .get("loss")
            .ok_or_else(|| format!("line {line_no}: missing 'loss'"))?;
        let loss =
            parse_finite_f64(loss_val, "loss").map_err(|e| format!("line {line_no}: {e}"))?;
        let val_loss = match map.get("val_loss") {
            None | Some(Value::Null) => None,
            Some(v) => {
                Some(parse_finite_f64(v, "val_loss").map_err(|e| format!("line {line_no}: {e}"))?)
            }
        };
        points.push(TrainPoint {
            step,
            loss,
            val_loss,
        });
    }

    if points.is_empty() {
        return Err("training input contains no rows".into());
    }
    points.sort_by_key(|p| p.step);

    let mut trajectory = Vec::with_capacity(points.len());
    let mut step_xs = Vec::with_capacity(points.len());
    let mut loss_ys = Vec::with_capacity(points.len());
    let mut val_xs = Vec::new();
    let mut val_ys = Vec::new();
    let mut val_indices = Vec::new();

    let mut sum_loss = 0.0_f64;
    let mut min_loss = points[0].loss;
    let mut max_loss = points[0].loss;
    let mut best_train_idx = 0usize;
    let mut best_val_idx: Option<usize> = None;
    let mut improved_steps = 0usize;
    let mut regressed_steps = 0usize;
    let mut flat_steps = 0usize;
    let mut ema = points[0].loss;

    let mut sum_gap = 0.0_f64;
    let mut min_gap = f64::INFINITY;
    let mut max_gap = f64::NEG_INFINITY;

    for (i, pt) in points.iter().enumerate() {
        sum_loss = check_finite(sum_loss + pt.loss, "sum_loss")?;
        if pt.loss < min_loss {
            min_loss = pt.loss;
            best_train_idx = i;
        }
        if pt.loss > max_loss {
            max_loss = pt.loss;
        }

        let delta_loss = if i == 0 {
            None
        } else {
            let prev = points[i - 1].loss;
            if pt.loss < prev {
                improved_steps += 1;
            } else if pt.loss > prev {
                regressed_steps += 1;
            } else {
                flat_steps += 1;
            }
            ema = check_finite(EMA_ALPHA * pt.loss + (1.0 - EMA_ALPHA) * ema, "ema_loss")?;
            Some(check_finite(pt.loss - prev, "delta_loss")?)
        };

        let gap = match pt.val_loss {
            Some(vl) => {
                let g = check_finite(vl - pt.loss, "generalization_gap")?;
                sum_gap = check_finite(sum_gap + g, "sum_generalization_gap")?;
                if g < min_gap {
                    min_gap = g;
                }
                if g > max_gap {
                    max_gap = g;
                }
                match best_val_idx {
                    None => best_val_idx = Some(i),
                    Some(prev_best) => {
                        if vl < points[prev_best].val_loss.unwrap() {
                            best_val_idx = Some(i);
                        }
                    }
                }
                val_indices.push(i);
                val_xs.push(pt.step as f64);
                val_ys.push(vl);
                Some(g)
            }
            None => None,
        };

        step_xs.push(pt.step as f64);
        loss_ys.push(pt.loss);
        trajectory.push(json!({
            "step": pt.step,
            "loss": pt.loss,
            "val_loss": pt.val_loss,
            "generalization_gap": gap,
            "delta_loss": delta_loss,
            "ema_loss": ema,
        }));
    }

    let mean_loss = check_finite(sum_loss / points.len() as f64, "mean_loss")?;
    let initial = &points[0];
    let final_pt = points.last().unwrap();
    let loss_change = check_finite(final_pt.loss - initial.loss, "loss_change")?;
    let loss_slope = linear_slope(&step_xs, &loss_ys, "loss_slope")?;
    let val_loss_slope = linear_slope(&val_xs, &val_ys, "val_loss_slope")?;

    let (best_step, best_metric, best_val_step, best_val_loss) = match best_val_idx {
        Some(idx) => (
            points[idx].step,
            "val_loss",
            Some(points[idx].step),
            points[idx].val_loss,
        ),
        None => (points[best_train_idx].step, "loss", None, None),
    };

    let (gen_gap_json, overfitting_detected) =
        if let (Some(bv_idx), Some(&last_val_idx)) = (best_val_idx, val_indices.last()) {
            let bv_pt = &points[bv_idx];
            let lv_pt = &points[last_val_idx];
            let bv_vl = bv_pt.val_loss.unwrap();
            let lv_vl = lv_pt.val_loss.unwrap();
            let bv_gap = check_finite(bv_vl - bv_pt.loss, "best_val_generalization_gap")?;
            let final_gap = check_finite(lv_vl - lv_pt.loss, "final_generalization_gap")?;
            let mean_gap = check_finite(
                sum_gap / val_indices.len() as f64,
                "mean_generalization_gap",
            )?;
            let first_val_pt = &points[val_indices[0]];
            let first_gap = check_finite(
                first_val_pt.val_loss.unwrap() - first_val_pt.loss,
                "first_generalization_gap",
            )?;
            let gap_change = check_finite(final_gap - first_gap, "gap_change")?;
            let overfit = last_val_idx > bv_idx && lv_vl > bv_vl && lv_pt.loss <= bv_pt.loss;
            (
                json!({
                    "count": val_indices.len(),
                    "final_step": lv_pt.step,
                    "final_gap": final_gap,
                    "best_val_step": bv_pt.step,
                    "best_val_gap": bv_gap,
                    "mean_gap": mean_gap,
                    "min_gap": min_gap,
                    "max_gap": max_gap,
                    "gap_change": gap_change,
                }),
                overfit,
            )
        } else {
            (Value::Null, false)
        };

    Ok(json!({
        "kind": "training",
        "rows": points.len(),
        "out_of_order_rows": out_of_order_rows,
        "val_rows": val_indices.len(),
        "best_step": best_step,
        "best_metric": best_metric,
        "best_train_step": points[best_train_idx].step,
        "best_train_loss": points[best_train_idx].loss,
        "best_val_step": best_val_step,
        "best_val_loss": best_val_loss,
        "summary": {
            "initial_step": initial.step,
            "final_step": final_pt.step,
            "initial_loss": initial.loss,
            "final_loss": final_pt.loss,
            "min_loss": min_loss,
            "max_loss": max_loss,
            "mean_loss": mean_loss,
            "loss_change": loss_change,
            "loss_slope": loss_slope,
            "val_loss_slope": val_loss_slope,
            "improved_steps": improved_steps,
            "regressed_steps": regressed_steps,
            "flat_steps": flat_steps,
            "overfitting_detected": overfitting_detected,
        },
        "generalization_gap": gen_gap_json,
        "trajectory": trajectory,
    }))
}

fn normalize_whitespace_lower(s: &str) -> String {
    let mut out = String::new();
    for word in s.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        for ch in word.chars() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
    }
    out
}

fn tokenize_words(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn analyze_distill(text: &str) -> Result<Value, String> {
    let mut rows = 0usize;
    let mut seen_prompts = HashSet::new();
    let mut seen_norm_prompts = HashSet::new();
    let mut seen_teachers = HashSet::new();
    let mut seen_students = HashSet::new();
    let mut seen_triples = HashSet::new();

    let mut empty_prompts = 0usize;
    let mut empty_teachers = 0usize;
    let mut empty_students = 0usize;
    let mut exact_teacher_student_matches = 0usize;
    let mut empty_token_pairs = 0usize;

    let mut sum_jaccard = 0.0_f64;
    let mut min_jaccard = f64::INFINITY;
    let mut max_jaccard = f64::NEG_INFINITY;
    let mut sum_token_f1 = 0.0_f64;
    let mut sum_recall = 0.0_f64;
    let mut sum_precision = 0.0_f64;
    let mut sum_t_words = 0.0_f64;
    let mut sum_s_words = 0.0_f64;
    let mut sum_len_ratio = 0.0_f64;
    let mut len_ratio_rows = 0usize;

    for (line_no, line) in non_empty_lines(text) {
        if rows >= MAX_ROWS {
            return Err(format!("distill input exceeds maximum of {MAX_ROWS} rows"));
        }
        let map = parse_json_object_line(line_no, line)?;
        let prompt = req_string(&map, "prompt", line_no)?.to_owned();
        let teacher = req_string(&map, "teacher", line_no)?.to_owned();
        let student = req_string(&map, "student", line_no)?.to_owned();
        rows += 1;

        if prompt.trim().is_empty() {
            empty_prompts += 1;
        }
        if teacher.trim().is_empty() {
            empty_teachers += 1;
        }
        if student.trim().is_empty() {
            empty_students += 1;
        }
        if teacher == student {
            exact_teacher_student_matches += 1;
        }

        seen_norm_prompts.insert(normalize_whitespace_lower(&prompt));

        let t_words = tokenize_words(&teacher);
        let s_words = tokenize_words(&student);

        let mut t_counts: HashMap<&str, usize> = HashMap::new();
        for w in &t_words {
            *t_counts.entry(w.as_str()).or_insert(0) += 1;
        }
        let mut s_counts: HashMap<&str, usize> = HashMap::new();
        for w in &s_words {
            *s_counts.entry(w.as_str()).or_insert(0) += 1;
        }

        if t_counts.is_empty() || s_counts.is_empty() {
            empty_token_pairs += 1;
        }

        let mut unique_inter = 0usize;
        let mut bag_inter = 0usize;
        for (w, &tc) in &t_counts {
            if let Some(&sc) = s_counts.get(w) {
                unique_inter += 1;
                bag_inter += tc.min(sc);
            }
        }
        let unique_union = t_counts.len() + s_counts.len() - unique_inter;
        let jaccard = if unique_union == 0 {
            0.0
        } else {
            unique_inter as f64 / unique_union as f64
        };
        let recall = if t_counts.is_empty() {
            0.0
        } else {
            unique_inter as f64 / t_counts.len() as f64
        };
        let precision = if s_counts.is_empty() {
            0.0
        } else {
            unique_inter as f64 / s_counts.len() as f64
        };
        let total_tokens = t_words.len() + s_words.len();
        let token_f1 = if total_tokens == 0 {
            0.0
        } else {
            (2 * bag_inter) as f64 / total_tokens as f64
        };

        sum_jaccard = check_finite(sum_jaccard + jaccard, "mean_jaccard")?;
        if jaccard < min_jaccard {
            min_jaccard = jaccard;
        }
        if jaccard > max_jaccard {
            max_jaccard = jaccard;
        }
        sum_token_f1 = check_finite(sum_token_f1 + token_f1, "mean_token_f1")?;
        sum_recall = check_finite(sum_recall + recall, "mean_teacher_recall")?;
        sum_precision = check_finite(sum_precision + precision, "mean_student_precision")?;
        sum_t_words = check_finite(sum_t_words + t_words.len() as f64, "mean_teacher_words")?;
        sum_s_words = check_finite(sum_s_words + s_words.len() as f64, "mean_student_words")?;
        if !t_words.is_empty() {
            let ratio = s_words.len() as f64 / t_words.len() as f64;
            sum_len_ratio = check_finite(sum_len_ratio + ratio, "mean_length_ratio")?;
            len_ratio_rows += 1;
        }

        seen_prompts.insert(prompt.clone());
        seen_teachers.insert(teacher.clone());
        seen_students.insert(student.clone());
        seen_triples.insert((prompt, teacher, student));
    }

    if rows == 0 {
        return Err("distill input contains no rows".into());
    }

    let n = rows as f64;
    let unique_prompts = seen_prompts.len();
    let norm_unique_prompts = seen_norm_prompts.len();
    let unique_triples = seen_triples.len();
    let unique_teachers = seen_teachers.len();
    let unique_students = seen_students.len();
    let mean_len_ratio = (len_ratio_rows > 0)
        .then(|| check_finite(sum_len_ratio / len_ratio_rows as f64, "mean_length_ratio"))
        .transpose()?;

    Ok(json!({
        "kind": "distill",
        "rows": rows,
        "dedup_quality": {
            "unique_prompts": unique_prompts,
            "duplicate_prompts": rows - unique_prompts,
            "prompt_uniqueness_rate": unique_prompts as f64 / n,
            "normalized_unique_prompts": norm_unique_prompts,
            "normalized_duplicate_prompts": rows - norm_unique_prompts,
            "normalized_prompt_uniqueness_rate": norm_unique_prompts as f64 / n,
            "unique_triples": unique_triples,
            "duplicate_triples": rows - unique_triples,
            "triple_uniqueness_rate": unique_triples as f64 / n,
            "unique_teachers": unique_teachers,
            "duplicate_teachers": rows - unique_teachers,
            "teacher_uniqueness_rate": unique_teachers as f64 / n,
            "unique_students": unique_students,
            "duplicate_students": rows - unique_students,
            "student_uniqueness_rate": unique_students as f64 / n,
            "empty_prompts": empty_prompts,
            "empty_teachers": empty_teachers,
            "empty_students": empty_students,
        },
        "word_overlap": {
            "mean_jaccard": check_finite(sum_jaccard / n, "mean_jaccard")?,
            "min_jaccard": min_jaccard,
            "max_jaccard": max_jaccard,
            "mean_token_f1": check_finite(sum_token_f1 / n, "mean_token_f1")?,
            "mean_teacher_recall": check_finite(sum_recall / n, "mean_teacher_recall")?,
            "mean_student_precision": check_finite(sum_precision / n, "mean_student_precision")?,
            "mean_teacher_words": check_finite(sum_t_words / n, "mean_teacher_words")?,
            "mean_student_words": check_finite(sum_s_words / n, "mean_student_words")?,
            "mean_length_ratio": mean_len_ratio,
            "exact_teacher_student_matches": exact_teacher_student_matches,
            "empty_token_pairs": empty_token_pairs,
        },
    }))
}

fn canonical_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn cmp_points(a: &[f64], b: &[f64]) -> Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        let ord = x.total_cmp(y);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

fn sq_dist(a: &[f64], b: &[f64]) -> Result<f64, String> {
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = check_finite(x - y, "coordinate difference")?;
        let sq = check_finite(d * d, "squared distance")?;
        sum = check_finite(sum + sq, "distance sum")?;
    }
    Ok(sum)
}

fn analyze_cluster(text: &str) -> Result<Value, String> {
    let root: Value = serde_json::from_str(text).map_err(|_| "invalid cluster JSON".to_string())?;
    let obj = root
        .as_object()
        .ok_or("cluster input must be a JSON object")?;
    let k_u64 = obj
        .get("k")
        .and_then(Value::as_u64)
        .ok_or("k must be a positive integer")?;
    let k = usize::try_from(k_u64).map_err(|_| "k is out of range")?;
    if k == 0 {
        return Err("k must be at least 1".into());
    }
    if k > MAX_K {
        return Err(format!("k exceeds maximum of {MAX_K}"));
    }

    let raw_points = obj
        .get("points")
        .and_then(Value::as_array)
        .ok_or("points must be a JSON array")?;
    if raw_points.is_empty() {
        return Err("points must not be empty".into());
    }
    if raw_points.len() > MAX_POINTS {
        return Err(format!("points exceeds maximum of {MAX_POINTS}"));
    }
    if k > raw_points.len() {
        return Err("k must not exceed number of points".into());
    }

    let mut dim: Option<usize> = None;
    let mut points = Vec::with_capacity(raw_points.len());
    let mut distinct = HashSet::new();

    for (idx, item) in raw_points.iter().enumerate() {
        let arr = item
            .as_array()
            .ok_or_else(|| format!("point {idx} must be an array"))?;
        if arr.is_empty() {
            return Err("point vectors must not be empty".into());
        }
        if arr.len() > MAX_DIMENSIONS {
            return Err(format!(
                "point dimensions exceed maximum of {MAX_DIMENSIONS}"
            ));
        }
        match dim {
            None => dim = Some(arr.len()),
            Some(expected) if arr.len() != expected => {
                return Err("point dimensions do not match".into());
            }
            Some(_) => {}
        }
        let mut vec = Vec::with_capacity(arr.len());
        let mut bits = Vec::with_capacity(arr.len());
        for val in arr {
            let x = canonical_zero(parse_finite_f64(val, "point coordinate")?);
            bits.push(x.to_bits());
            vec.push(x);
        }
        distinct.insert(bits);
        points.push(vec);
    }

    let dim = dim.unwrap();
    if distinct.len() < k {
        return Err("degenerate cluster input: fewer distinct points than k".into());
    }
    if points.len() > 1 && distinct.len() == 1 {
        return Err("degenerate cluster input: all points are identical".into());
    }

    let mut first_idx = 0usize;
    for i in 1..points.len() {
        if cmp_points(&points[i], &points[first_idx]) == Ordering::Less {
            first_idx = i;
        }
    }

    let mut centroids = Vec::with_capacity(k);
    centroids.push(points[first_idx].clone());
    let mut min_dist_sq = vec![f64::INFINITY; points.len()];

    for _ in 1..k {
        let latest = centroids.last().unwrap();
        let mut best_idx = 0usize;
        let mut best_dist = -1.0_f64;
        for (i, pt) in points.iter().enumerate() {
            let d = sq_dist(pt, latest)?;
            if d < min_dist_sq[i] {
                min_dist_sq[i] = d;
            }
            if min_dist_sq[i] > best_dist {
                best_dist = min_dist_sq[i];
                best_idx = i;
            }
        }
        if best_dist <= 0.0 {
            return Err("degenerate cluster input: unable to select distinct centroids".into());
        }
        centroids.push(points[best_idx].clone());
    }

    let mut assignments = vec![0usize; points.len()];
    let mut converged = false;
    let mut iterations = 0usize;
    let mut inertia = 0.0_f64;

    for iter in 0..MAX_KMEANS_ITERS {
        iterations = iter + 1;
        let mut new_assignments = vec![0usize; points.len()];
        let mut point_dists = vec![0.0_f64; points.len()];
        let mut counts = vec![0usize; k];

        for (i, pt) in points.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_d = sq_dist(pt, &centroids[0])?;
            for (c, cent) in centroids.iter().enumerate().skip(1) {
                let d = sq_dist(pt, cent)?;
                if d < best_d {
                    best_d = d;
                    best_c = c;
                }
            }
            new_assignments[i] = best_c;
            point_dists[i] = best_d;
            counts[best_c] += 1;
        }

        for empty_c in 0..k {
            if counts[empty_c] > 0 {
                continue;
            }
            let mut donor_idx: Option<usize> = None;
            let mut donor_dist = -1.0_f64;
            for (i, &dist) in point_dists.iter().enumerate() {
                if counts[new_assignments[i]] > 1 && dist > donor_dist {
                    donor_dist = dist;
                    donor_idx = Some(i);
                }
            }
            let p_idx =
                donor_idx.ok_or("degenerate cluster input: empty cluster cannot be recovered")?;
            let old_c = new_assignments[p_idx];
            counts[old_c] -= 1;
            new_assignments[p_idx] = empty_c;
            counts[empty_c] += 1;
            point_dists[p_idx] = 0.0;
        }

        let mut new_centroids = vec![vec![0.0_f64; dim]; k];
        for (i, pt) in points.iter().enumerate() {
            let c = new_assignments[i];
            for (d_idx, &val) in pt.iter().enumerate() {
                new_centroids[c][d_idx] =
                    check_finite(new_centroids[c][d_idx] + val, "centroid sum")?;
            }
        }
        for (c, cent) in new_centroids.iter_mut().enumerate() {
            let cnt = counts[c] as f64;
            for val in cent.iter_mut() {
                *val = canonical_zero(check_finite(*val / cnt, "centroid mean")?);
            }
        }

        let mut max_shift_sq = 0.0_f64;
        for (old_c, new_c) in centroids.iter().zip(new_centroids.iter()) {
            let shift = sq_dist(old_c, new_c)?;
            if shift > max_shift_sq {
                max_shift_sq = shift;
            }
        }

        let mut cur_inertia = 0.0_f64;
        for (i, pt) in points.iter().enumerate() {
            let d = sq_dist(pt, &new_centroids[new_assignments[i]])?;
            cur_inertia = check_finite(cur_inertia + d, "inertia")?;
        }

        let same_assign = iter > 0 && new_assignments == assignments;
        assignments = new_assignments;
        centroids = new_centroids;
        inertia = cur_inertia;

        if same_assign || max_shift_sq <= KMEANS_TOL {
            converged = true;
            break;
        }
    }

    let mut cluster_sizes = vec![0usize; k];
    let mut cluster_inertias = vec![0.0_f64; k];
    for (i, pt) in points.iter().enumerate() {
        let c = assignments[i];
        cluster_sizes[c] += 1;
        let d = sq_dist(pt, &centroids[c])?;
        cluster_inertias[c] = check_finite(cluster_inertias[c] + d, "cluster inertia")?;
    }

    let clusters: Vec<Value> = (0..k)
        .map(|c| {
            json!({
                "id": c,
                "size": cluster_sizes[c],
                "centroid": centroids[c],
                "inertia": cluster_inertias[c],
            })
        })
        .collect();

    Ok(json!({
        "kind": "cluster",
        "k": k,
        "points": points.len(),
        "distinct_points": distinct.len(),
        "dimensions": dim,
        "iterations": iterations,
        "converged": converged,
        "inertia": inertia,
        "assignments": assignments,
        "clusters": clusters,
    }))
}

struct SuiteCase {
    id: String,
    outcomes: BTreeMap<String, (bool, bool)>,
}

fn analyze_prompt_suite(text: &str) -> Result<Value, String> {
    let mut cases = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut expected_models: Option<BTreeSet<String>> = None;

    for (line_no, line) in non_empty_lines(text) {
        if cases.len() >= MAX_ROWS {
            return Err(format!(
                "prompt-suite input exceeds maximum of {MAX_ROWS} rows"
            ));
        }
        let map = parse_json_object_line(line_no, line)?;
        let id = req_string(&map, "id", line_no)?;
        if id.trim().is_empty() {
            return Err(format!("line {line_no}: 'id' must not be empty"));
        }
        if !seen_ids.insert(id.to_owned()) {
            return Err(format!("line {line_no}: duplicate case id"));
        }

        let expected = req_string(&map, "expected", line_no)?;
        let expected_folded = normalize_whitespace_lower(expected);

        let outputs = map
            .get("outputs")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("line {line_no}: missing or non-object 'outputs'"))?;
        if outputs.is_empty() {
            return Err(format!("line {line_no}: 'outputs' must not be empty"));
        }

        let mut row_models = BTreeSet::new();
        let mut outcomes = BTreeMap::new();
        for (model, val) in outputs {
            if model.trim().is_empty() {
                return Err(format!("line {line_no}: model name must not be empty"));
            }
            let out_str = val.as_str().ok_or_else(|| {
                format!("line {line_no}: output for model '{model}' must be a string")
            })?;
            let exact = out_str == expected;
            let folded = exact || normalize_whitespace_lower(out_str) == expected_folded;
            row_models.insert(model.clone());
            outcomes.insert(model.clone(), (exact, folded));
        }

        match &expected_models {
            None => expected_models = Some(row_models),
            Some(base_models) if &row_models != base_models => {
                return Err(format!(
                    "line {line_no}: outputs model keys do not match initial case"
                ));
            }
            Some(_) => {}
        }

        cases.push(SuiteCase {
            id: id.to_owned(),
            outcomes,
        });
    }

    if cases.is_empty() {
        return Err("prompt-suite input contains no cases".into());
    }

    let models = expected_models.unwrap();
    let baseline = models.iter().next().unwrap().clone();
    let n = cases.len();
    let n_f64 = n as f64;

    let mut per_model = BTreeMap::new();
    for model in &models {
        let mut exact_matches = 0usize;
        let mut folded_matches = 0usize;
        for c in &cases {
            let &(exact, folded) = c.outcomes.get(model).unwrap();
            if exact {
                exact_matches += 1;
            }
            if folded {
                folded_matches += 1;
            }
        }
        per_model.insert(
            model.clone(),
            json!({
                "cases": n,
                "exact_matches": exact_matches,
                "exact_mismatches": n - exact_matches,
                "exact_rate": exact_matches as f64 / n_f64,
                "folded_matches": folded_matches,
                "folded_mismatches": n - folded_matches,
                "folded_rate": folded_matches as f64 / n_f64,
            }),
        );
    }

    let mut head_to_head = BTreeMap::new();
    for model in models.iter().filter(|m| *m != &baseline) {
        let mut exact_wins = 0usize;
        let mut exact_regressions = 0usize;
        let mut exact_ties = 0usize;
        let mut folded_wins = 0usize;
        let mut folded_regressions = 0usize;
        let mut folded_ties = 0usize;
        let mut regression_ids = Vec::new();
        let mut exact_regression_ids = Vec::new();

        for c in &cases {
            let &(base_exact, base_folded) = c.outcomes.get(&baseline).unwrap();
            let &(mod_exact, mod_folded) = c.outcomes.get(model).unwrap();

            match (mod_exact, base_exact) {
                (true, false) => exact_wins += 1,
                (false, true) => {
                    exact_regressions += 1;
                    exact_regression_ids.push(c.id.clone());
                }
                _ => exact_ties += 1,
            }
            match (mod_folded, base_folded) {
                (true, false) => folded_wins += 1,
                (false, true) => {
                    folded_regressions += 1;
                    regression_ids.push(c.id.clone());
                }
                _ => folded_ties += 1,
            }
        }

        head_to_head.insert(
            model.clone(),
            json!({
                "baseline": baseline,
                "cases": n,
                "wins": folded_wins,
                "regressions": folded_regressions,
                "ties": folded_ties,
                "net": folded_wins as isize - folded_regressions as isize,
                "exact": {
                    "wins": exact_wins,
                    "regressions": exact_regressions,
                    "ties": exact_ties,
                    "net": exact_wins as isize - exact_regressions as isize,
                },
                "folded": {
                    "wins": folded_wins,
                    "regressions": folded_regressions,
                    "ties": folded_ties,
                    "net": folded_wins as isize - folded_regressions as isize,
                },
                "regression_ids": regression_ids,
                "exact_regression_ids": exact_regression_ids,
            }),
        );
    }

    let model_list: Vec<String> = models.into_iter().collect();

    Ok(json!({
        "kind": "prompt-suite",
        "cases": n,
        "models": model_list,
        "baseline_model": baseline,
        "per_model": per_model,
        "head_to_head": head_to_head,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_replay_best_step_and_gap() {
        let input = concat!(
            "{\"step\":2,\"loss\":0.5,\"val_loss\":0.6}\n",
            "{\"step\":0,\"loss\":1.0,\"val_loss\":1.1}\n",
            "{\"step\":1,\"loss\":0.7}\n",
            "{\"step\":3,\"loss\":0.3,\"val_loss\":0.9}\n",
        );
        let res = analyze("training", input).unwrap();
        assert_eq!(res["kind"], "training");
        assert_eq!(res["rows"], 4);
        assert_eq!(res["out_of_order_rows"], 1);
        assert_eq!(res["val_rows"], 3);
        assert_eq!(res["best_step"], 2);
        assert_eq!(res["best_metric"], "val_loss");
        assert_eq!(res["best_train_step"], 3);
        assert_eq!(res["best_val_step"], 2);
        assert_eq!(res["summary"]["overfitting_detected"], true);
        assert!((res["generalization_gap"]["final_gap"].as_f64().unwrap() - 0.6).abs() < 1e-12);
        assert!((res["generalization_gap"]["best_val_gap"].as_f64().unwrap() - 0.1).abs() < 1e-12);

        let traj = res["trajectory"].as_array().unwrap();
        assert_eq!(traj.len(), 4);
        assert_eq!(traj[0]["step"], 0);
        assert_eq!(traj[0]["delta_loss"], Value::Null);
        assert_eq!(traj[1]["step"], 1);
        assert_eq!(traj[1]["val_loss"], Value::Null);
        assert_eq!(traj[1]["generalization_gap"], Value::Null);
        assert!((traj[1]["delta_loss"].as_f64().unwrap() - (-0.3)).abs() < 1e-12);
    }

    #[test]
    fn training_without_val_and_invalid_cases() {
        let no_val = "{\"step\":1,\"loss\":0.8}\n{\"step\":2,\"loss\":0.4}\n";
        let res = analyze("training", no_val).unwrap();
        assert_eq!(res["best_step"], 2);
        assert_eq!(res["best_metric"], "loss");
        assert_eq!(res["generalization_gap"], Value::Null);
        assert_eq!(res["summary"]["overfitting_detected"], false);

        assert!(analyze("training", "").is_err());
        assert!(analyze("training", "{bad").is_err());
        assert!(analyze("training", "{\"step\":-1,\"loss\":0.5}").is_err());
        assert!(analyze("training", "{\"step\":1.5,\"loss\":0.5}").is_err());
        assert!(
            analyze(
                "training",
                "{\"step\":1,\"loss\":0.5}\n{\"step\":1,\"loss\":0.4}"
            )
            .is_err()
        );
        assert!(analyze("training", "{\"step\":1,\"loss\":\"NaN\"}").is_err());
        assert!(analyze("training", "{\"step\":1,\"loss\":1e309}").is_err());
        assert!(analyze("training", "{\"step\":1,\"loss\":0.5,\"val_loss\":\"inf\"}").is_err());
    }

    #[test]
    fn distill_dedup_overlap_and_privacy() {
        let input = concat!(
            "{\"prompt\":\"Explain   rust\",\"teacher\":\"Rust uses ownership and borrowing\",\"student\":\"Rust uses ownership\"}\n",
            "{\"prompt\":\"explain rust\",\"teacher\":\"Rust uses ownership and borrowing\",\"student\":\"Rust uses ownership\"}\n",
            "{\"prompt\":\"Explain   rust\",\"teacher\":\"Rust uses ownership and borrowing\",\"student\":\"Rust uses ownership\"}\n",
            "{\"prompt\":\"What is JSON?\",\"teacher\":\"JSON is text data\",\"student\":\"\"}\n",
        );
        let res = analyze("distill", input).unwrap();
        assert_eq!(res["kind"], "distill");
        assert_eq!(res["rows"], 4);
        assert_eq!(res["dedup_quality"]["unique_prompts"], 3);
        assert_eq!(res["dedup_quality"]["normalized_unique_prompts"], 2);
        assert_eq!(res["dedup_quality"]["unique_triples"], 3);
        assert_eq!(res["dedup_quality"]["empty_students"], 1);
        assert_eq!(res["word_overlap"]["empty_token_pairs"], 1);
        assert!(res["word_overlap"]["mean_jaccard"].as_f64().unwrap() > 0.4);
        assert!(res["word_overlap"]["mean_token_f1"].as_f64().unwrap() > 0.5);

        let serialized = res.to_string();
        assert!(!serialized.contains("ownership"));
        assert!(!serialized.contains("borrowing"));
        assert!(!serialized.contains("Explain"));
        assert!(!serialized.contains("JSON is text"));

        assert!(analyze("distill", "").is_err());
        assert!(analyze("distill", "{\"prompt\":\"a\",\"teacher\":\"b\"}").is_err());
        assert!(
            analyze(
                "distill",
                "{\"prompt\":1,\"teacher\":\"b\",\"student\":\"c\"}"
            )
            .is_err()
        );
    }

    #[test]
    fn cluster_deterministic_and_rejects_degenerate() {
        let input = "{\"points\":[[10.0,1.0],[0.0,0.0],[10.0,0.0],[0.0,1.0]],\"k\":2}";
        let res1 = analyze("cluster", input).unwrap();
        let res2 = analyze("cluster", input).unwrap();
        assert_eq!(res1, res2);
        assert_eq!(res1["kind"], "cluster");
        assert_eq!(res1["k"], 2);
        assert_eq!(res1["converged"], true);
        assert!((res1["inertia"].as_f64().unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(res1["assignments"][0], res1["assignments"][2]);
        assert_eq!(res1["assignments"][1], res1["assignments"][3]);
        assert_ne!(res1["assignments"][0], res1["assignments"][1]);

        let single_k = analyze("cluster", "{\"points\":[[0.0],[2.0]],\"k\":1}").unwrap();
        assert_eq!(single_k["clusters"][0]["centroid"], json!([1.0]));

        assert!(analyze("cluster", "{\"points\":[],\"k\":1}").is_err());
        assert!(analyze("cluster", "{\"points\":[[0,0],[1,1]],\"k\":0}").is_err());
        assert!(analyze("cluster", "{\"points\":[[0,0],[1,1]],\"k\":3}").is_err());
        assert!(analyze("cluster", "{\"points\":[[],[]],\"k\":1}").is_err());
        assert!(analyze("cluster", "{\"points\":[[0,0],[1]],\"k\":2}").is_err());
        assert!(analyze("cluster", "{\"points\":[[1,1],[1,1],[2,2]],\"k\":3}").is_err());
        assert!(analyze("cluster", "{\"points\":[[1,1],[1,1]],\"k\":1}").is_err());
        assert!(analyze("cluster", "{\"points\":[[\"NaN\",0],[1,0]],\"k\":2}").is_err());
        assert!(analyze("cluster", "{\"points\":[[-1e308,0],[1e308,0]],\"k\":2}").is_err());
    }

    #[test]
    fn prompt_suite_eval_head_to_head_and_privacy() {
        let input = concat!(
            "{\"id\":\"c1\",\"prompt\":\"secret_prompt_1\",\"expected\":\"Paris\",\"outputs\":{\"zeta\":\"Paris\",\"alpha\":\"paris\"}}\n",
            "{\"id\":\"c2\",\"prompt\":\"secret_prompt_2\",\"expected\":\"42\",\"outputs\":{\"alpha\":\"42\",\"zeta\":\"41\"}}\n",
            "{\"id\":\"c3\",\"prompt\":\"secret_prompt_3\",\"expected\":\"Blue\",\"outputs\":{\"alpha\":\"Red\",\"zeta\":\"  blue  \"}}\n",
        );
        let res = analyze("prompt-suite", input).unwrap();
        assert_eq!(res["kind"], "prompt-suite");
        assert_eq!(res["cases"], 3);
        assert_eq!(res["baseline_model"], "alpha");
        assert_eq!(res["per_model"]["alpha"]["exact_matches"], 1);
        assert_eq!(res["per_model"]["alpha"]["folded_matches"], 2);
        assert_eq!(res["per_model"]["zeta"]["exact_matches"], 1);
        assert_eq!(res["per_model"]["zeta"]["folded_matches"], 2);

        let h2h = &res["head_to_head"]["zeta"];
        assert_eq!(h2h["baseline"], "alpha");
        assert_eq!(h2h["wins"], 1);
        assert_eq!(h2h["regressions"], 1);
        assert_eq!(h2h["ties"], 1);
        assert_eq!(h2h["net"], 0);
        assert_eq!(h2h["exact"]["wins"], 1);
        assert_eq!(h2h["exact"]["regressions"], 1);
        assert_eq!(h2h["regression_ids"], json!(["c2"]));
        assert_eq!(h2h["exact_regression_ids"], json!(["c2"]));

        let serialized = res.to_string();
        assert!(!serialized.contains("secret_prompt"));
        assert!(!serialized.contains("Paris"));
        assert!(!serialized.contains("Blue"));

        assert!(analyze("prompt-suite", "").is_err());
        assert!(
            analyze(
                "prompt-suite",
                "{\"id\":\"\",\"expected\":\"a\",\"outputs\":{\"m\":\"a\"}}"
            )
            .is_err()
        );
        assert!(
            analyze(
                "prompt-suite",
                "{\"id\":\"c1\",\"expected\":\"a\",\"outputs\":{}}"
            )
            .is_err()
        );
        assert!(analyze(
            "prompt-suite",
            "{\"id\":\"c1\",\"expected\":\"a\",\"outputs\":{\"m\":\"a\"}}\n{\"id\":\"c1\",\"expected\":\"a\",\"outputs\":{\"m\":\"a\"}}"
        ).is_err());
        assert!(analyze(
            "prompt-suite",
            "{\"id\":\"c1\",\"expected\":\"a\",\"outputs\":{\"m1\":\"a\"}}\n{\"id\":\"c2\",\"expected\":\"a\",\"outputs\":{\"m2\":\"a\"}}"
        ).is_err());
    }

    #[test]
    fn common_limits_and_unknown_kind() {
        assert!(analyze("unknown", "{}").is_err());
        assert!(analyze("training", &"x".repeat(MAX_INPUT_BYTES + 1)).is_err());
    }
}
