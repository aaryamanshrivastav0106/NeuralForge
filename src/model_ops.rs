use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::Path;

const MAX_INPUT_BYTES: usize = 256 * 1024;
const MAX_HPO_TRIALS: usize = 4_096;
const MAX_HPO_PARAMS: usize = 64;
const MAX_HPO_OBJECTIVES: usize = 8;
const MAX_TRACE_SPANS: usize = 10_000;
const MAX_TRACE_GROUPS: usize = 256;
const MAX_LORA_MODULES: usize = 16;

const MAX_GGUF_FILE_BYTES: u64 = 1024 * 1024 * 1024 * 1024; // 1 TiB
const MAX_GGUF_TENSORS: usize = 100_000;
const MAX_GGUF_METADATA_KV: usize = 10_000;
const MAX_GGUF_HEADER_BYTES: u64 = 256 * 1024 * 1024; // 256 MiB
const MAX_GGUF_STRING_BYTES: u64 = 16 * 1024 * 1024; // 16 MiB
const MAX_GGUF_ARRAY_ITEMS: u64 = 16 * 1024 * 1024; // 16M elements
const MAX_GGUF_ARRAY_DEPTH: usize = 8;
const MAX_GGUF_KEY_BYTES: usize = 1_024;
const MAX_GGUF_TENSOR_NAME_BYTES: usize = 1_024;
const MAX_GGUF_DIMS: u32 = 8;
const MAX_GGUF_ALIGNMENT: u64 = 65_536;
const DEFAULT_GGUF_ALIGNMENT: u64 = 32;
const MAX_TRACKED_GROUPS: usize = 4_096;
const MAX_REPORTED_GROUPS: usize = 128;
const MAX_REPORTED_TENSORS: usize = 32;
const MAX_DISPLAY_NAME_CHARS: usize = 128;
const MAX_PREFIX_CHARS: usize = 96;
const HASH_BUF_SIZE: usize = 64 * 1024;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_ARCH_SUFFIXES: &[&str] = &[
    "block_count",
    "context_length",
    "embedding_length",
    "feed_forward_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.layer_norm_rms_epsilon",
    "vocab_size",
];

const LORA_RANK_SWEEP: &[usize] = &[4, 8, 16, 32, 64, 128];
const GPU_TIERS_GB: &[f64] = &[8.0, 12.0, 16.0, 24.0, 48.0, 80.0];

pub fn analyze(kind: &str, text: &str) -> Result<Value, String> {
    if text.len() > MAX_INPUT_BYTES {
        return Err(format!("input exceeds maximum of {MAX_INPUT_BYTES} bytes"));
    }
    match kind {
        "vram" => analyze_vram(text),
        "lora" => analyze_lora(text),
        "scaling" => analyze_scaling(text),
        "quant-compare" => analyze_quant_compare(text),
        "hpo" => analyze_hpo(text),
        "trace" => analyze_trace(text),
        _ => Err(format!("unsupported model_ops analysis kind: {kind}")),
    }
}

fn round2(v: f64) -> f64 {
    if v.is_finite() {
        (v * 100.0).round() / 100.0
    } else {
        0.0
    }
}

fn round4(v: f64) -> f64 {
    if v.is_finite() {
        (v * 10_000.0).round() / 10_000.0
    } else {
        0.0
    }
}

fn round6(v: f64) -> f64 {
    if v.is_finite() {
        (v * 1_000_000.0).round() / 1_000_000.0
    } else {
        0.0
    }
}

fn parse_object(text: &str, ctx: &str) -> Result<Value, String> {
    let v: Value = serde_json::from_str(text).map_err(|_| format!("invalid JSON for {ctx}"))?;
    if !v.is_object() {
        return Err(format!("{ctx} input must be a JSON object"));
    }
    Ok(v)
}

fn get_f64_opt(obj: &Map<String, Value>, key: &str) -> Result<Option<f64>, String> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let n = val
        .as_f64()
        .ok_or_else(|| format!("field '{key}' must be a number"))?;
    if !n.is_finite() {
        return Err(format!("field '{key}' must be finite"));
    }
    Ok(Some(n))
}

fn get_f64_req(obj: &Map<String, Value>, key: &str) -> Result<f64, String> {
    get_f64_opt(obj, key)?.ok_or_else(|| format!("missing required numeric field '{key}'"))
}

fn get_pos_f64_req(obj: &Map<String, Value>, key: &str, max: f64) -> Result<f64, String> {
    let n = get_f64_req(obj, key)?;
    if n <= 0.0 || n > max {
        return Err(format!("field '{key}' must be in (0, {max}]"));
    }
    Ok(n)
}

fn get_pos_f64_opt(obj: &Map<String, Value>, key: &str, max: f64) -> Result<Option<f64>, String> {
    let Some(n) = get_f64_opt(obj, key)? else {
        return Ok(None);
    };
    if n <= 0.0 || n > max {
        return Err(format!("field '{key}' must be in (0, {max}]"));
    }
    Ok(Some(n))
}

fn get_usize_opt(
    obj: &Map<String, Value>,
    key: &str,
    min: usize,
    max: usize,
) -> Result<Option<usize>, String> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let n = val
        .as_u64()
        .ok_or_else(|| format!("field '{key}' must be a non-negative integer"))?;
    let n = usize::try_from(n).map_err(|_| format!("field '{key}' out of range"))?;
    if n < min || n > max {
        return Err(format!("field '{key}' must be in [{min}, {max}]"));
    }
    Ok(Some(n))
}

fn get_str_opt<'a>(obj: &'a Map<String, Value>, key: &str) -> Result<Option<&'a str>, String> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let s = val
        .as_str()
        .ok_or_else(|| format!("field '{key}' must be a string"))?;
    Ok(Some(s))
}

fn get_bool_opt(obj: &Map<String, Value>, key: &str) -> Result<Option<bool>, String> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    val.as_bool()
        .map(Some)
        .ok_or_else(|| format!("field '{key}' must be a boolean"))
}

fn sanitize_display(text: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(text.len().min(max_chars));
    let keep = max_chars.saturating_sub(3);
    let mut count = 0usize;
    let mut truncated = false;
    for ch in text.chars() {
        let safe = if ch.is_control() { '?' } else { ch };
        if count < max_chars {
            out.push(safe);
            count += 1;
        } else {
            truncated = true;
            break;
        }
    }
    if truncated && max_chars >= 3 {
        let trimmed: String = out.chars().take(keep).collect();
        return format!("{trimmed}...");
    }
    out
}

fn sanitize_identifier(text: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(text.len().min(max_chars));
    for ch in text.chars().take(max_chars) {
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.') {
            out.push(ch);
        }
    }
    out
}

fn extract_layer_prefix(name: &str) -> String {
    let sep = if name.contains('.') {
        '.'
    } else if name.contains('/') {
        '/'
    } else {
        return "(root)".to_string();
    };
    let parts: Vec<&str> = name.split(sep).collect();
    let sep_str = sep.to_string();
    if let Some(idx) = parts
        .iter()
        .position(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
    {
        return sanitize_display(&parts[..=idx].join(&sep_str), MAX_PREFIX_CHARS);
    }
    if parts.len() >= 2 {
        let prefix = parts[..parts.len() - 1].join(&sep_str);
        if prefix.is_empty() {
            "(root)".to_string()
        } else {
            sanitize_display(&prefix, MAX_PREFIX_CHARS)
        }
    } else {
        "(root)".to_string()
    }
}

/// Bits-per-weight lookup for standard model quantization formats.
/// K-quant `_M` values reflect typical llama.cpp effective averages across mixed tensor types.
fn quant_bpw(quant: &str) -> Result<(&'static str, f64, &'static str), String> {
    match quant.trim().to_ascii_uppercase().as_str() {
        "F32" | "FP32" => Ok(("F32", 32.0, "lossless reference (full precision)")),
        "F16" | "FP16" => Ok(("F16", 16.0, "lossless reference")),
        "BF16" => Ok(("BF16", 16.0, "lossless reference")),
        "FP8" => Ok(("FP8", 8.0, "minimal loss")),
        "INT8" => Ok(("INT8", 8.0, "minimal loss")),
        "Q8_0" => Ok(("Q8_0", 8.5, "very low loss")),
        "Q6_K" => Ok(("Q6_K", 6.5625, "very low loss")),
        "Q5_K_M" => Ok(("Q5_K_M", 5.69, "low loss")),
        "Q4_K_M" => Ok(("Q4_K_M", 4.85, "balanced")),
        "Q4_0" => Ok(("Q4_0", 4.5, "moderate loss")),
        "INT4" => Ok(("INT4", 4.0, "balanced")),
        "Q3_K_M" => Ok(("Q3_K_M", 3.9, "noticeable loss")),
        "Q2_K" => Ok(("Q2_K", 2.625, "heavy loss")),
        _ => Err(format!(
            "unsupported quant '{quant}'; expected one of F32, F16, BF16, FP8, INT8, Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q4_0, Q3_K_M, Q2_K, INT4"
        )),
    }
}

fn kv_bytes_per_element(dtype: &str) -> Result<(&'static str, f64), String> {
    match dtype.trim().to_ascii_lowercase().as_str() {
        "f32" | "fp32" => Ok(("fp32", 4.0)),
        "f16" | "fp16" => Ok(("fp16", 2.0)),
        "bf16" => Ok(("bf16", 2.0)),
        "fp8" | "int8" | "q8_0" => Ok(("fp8", 1.0)),
        "q4_0" | "int4" => Ok(("q4", 0.5)),
        _ => Err(format!(
            "unsupported kv_dtype '{dtype}'; expected one of fp32, fp16, bf16, fp8, int8, q8_0, q4_0, int4"
        )),
    }
}

fn recommend_gpu_tiers(total_gb: f64) -> (Vec<&'static str>, &'static str) {
    let fitting: Vec<&'static str> = GPU_TIERS_GB
        .iter()
        .copied()
        .filter(|&tier| total_gb <= tier)
        .map(|tier| match tier as u64 {
            8 => "8 GB",
            12 => "12 GB",
            16 => "16 GB",
            24 => "24 GB",
            48 => "48 GB",
            80 => "80 GB",
            _ => "multi-GPU",
        })
        .collect();
    if fitting.is_empty() {
        (vec!["multi-GPU"], "multi-GPU")
    } else {
        let min_tier = fitting[0];
        (fitting, min_tier)
    }
}

fn analyze_vram(text: &str) -> Result<Value, String> {
    let root = parse_object(text, "vram")?;
    let obj = root.as_object().ok_or("vram input must be a JSON object")?;

    let params_b = get_pos_f64_req(obj, "params_b", 10_000.0)?;
    let quant_raw = get_str_opt(obj, "quant")?.unwrap_or("Q4_K_M");
    let (quant, bpw, _) = quant_bpw(quant_raw)?;

    let context_len = get_usize_opt(obj, "context_len", 1, 10_000_000)?.unwrap_or(4096);
    let batch_size = get_usize_opt(obj, "batch_size", 1, 4_096)?.unwrap_or(1);
    let num_layers = get_usize_opt(obj, "num_layers", 1, 1_024)?.unwrap_or(32);
    let hidden_size = get_usize_opt(obj, "hidden_size", 1, 131_072)?.unwrap_or(4096);
    let num_heads = get_usize_opt(obj, "num_heads", 1, 4_096)?.unwrap_or(32);
    let num_kv_heads = get_usize_opt(obj, "num_kv_heads", 1, num_heads)?.unwrap_or(num_heads);

    let head_dim = if let Some(hd) = get_usize_opt(obj, "head_dim", 1, 4_096)? {
        hd
    } else if hidden_size % num_heads == 0 {
        hidden_size / num_heads
    } else {
        return Err(
            "hidden_size must be divisible by num_heads when head_dim is not specified".into(),
        );
    };

    let kv_raw = get_str_opt(obj, "kv_dtype")?.unwrap_or("fp16");
    let (kv_dtype, kv_elem_bytes) = kv_bytes_per_element(kv_raw)?;

    let overhead_gb = get_f64_opt(obj, "overhead_gb")?.unwrap_or(1.0);
    if !(0.0..=1_024.0).contains(&overhead_gb) {
        return Err("field 'overhead_gb' must be in [0, 1024]".into());
    }
    let vram_gb = get_pos_f64_opt(obj, "vram_gb", 100_000.0)?;

    // Decimal GB (1e9 bytes) keeps 8B @ FP16 = 16.0 GB and aligns with GPU GB/s specs.
    let weights_gb = params_b * (bpw / 8.0);
    let kv_gb_per_token =
        2.0 * (num_layers as f64) * (num_kv_heads as f64) * (head_dim as f64) * kv_elem_bytes / 1e9;
    let kv_cache_gb = kv_gb_per_token * (context_len as f64) * (batch_size as f64);

    // Inference activation working-buffer heuristic: chunked prefill cap of 2048 tokens,
    // ~10 fp16 hidden-width buffers active concurrently.
    let eff_chunk = context_len.min(2048) as f64;
    let activations_gb = (batch_size as f64) * eff_chunk * (hidden_size as f64) * 10.0 * 2.0 / 1e9;

    let total_gb = weights_gb + kv_cache_gb + activations_gb + overhead_gb;
    if !total_gb.is_finite() {
        return Err("computed VRAM estimate overflowed finite range".into());
    }

    let (fits_vram, max_context_estimate) = match vram_gb {
        Some(avail) => {
            let fits = total_gb <= avail;
            let remaining = avail - weights_gb - overhead_gb - activations_gb;
            let max_ctx = if remaining <= 0.0 || kv_gb_per_token <= 0.0 {
                0u64
            } else {
                let raw = remaining / (kv_gb_per_token * batch_size as f64);
                if raw.is_finite() && raw >= 0.0 {
                    raw.floor().min(u64::MAX as f64) as u64
                } else {
                    0u64
                }
            };
            (Some(fits), Some(max_ctx))
        }
        None => (None, None),
    };

    let (recommended_gpu_tiers, min_recommended_gpu) = recommend_gpu_tiers(total_gb);

    Ok(json!({
        "tool": "vram",
        "params_b": params_b,
        "quant": quant,
        "bpw": bpw,
        "context_len": context_len,
        "batch_size": batch_size,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "kv_dtype": kv_dtype,
        "vram_gb": vram_gb,
        "weights_gb": round4(weights_gb),
        "kv_cache_gb": round4(kv_cache_gb),
        "activations_gb": round4(activations_gb),
        "overhead_gb": round4(overhead_gb),
        "total_gb": round4(total_gb),
        "fits_vram": fits_vram,
        "max_context_estimate": max_context_estimate,
        "recommended_gpu_tiers": recommended_gpu_tiers,
        "min_recommended_gpu": min_recommended_gpu,
        "units": "decimal GB (1e9 bytes)",
        "kv_cache_formula": "2 * num_layers * num_kv_heads * head_dim * context_len * batch_size * kv_bytes / 1e9",
        "activations_formula": "batch_size * min(context_len, 2048) * hidden_size * 10 * 2 / 1e9",
        "note": "Estimates exclude framework-specific allocator fragmentation."
    }))
}

fn lora_base_bytes_per_param(dtype: &str) -> Result<(&'static str, f64), String> {
    match dtype.trim().to_ascii_lowercase().as_str() {
        "4bit" | "nf4" | "qlora" => Ok(("4bit", 0.53125)), // 4.25 bpw NF4 + double-quant scale overhead
        "int4" => Ok(("int4", 0.5)),
        "int8" | "8bit" | "fp8" => Ok(("int8", 1.0)),
        "fp16" | "f16" => Ok(("fp16", 2.0)),
        "bf16" => Ok(("bf16", 2.0)),
        "fp32" | "f32" => Ok(("fp32", 4.0)),
        _ => Err(format!(
            "unsupported base_dtype '{dtype}'; expected one of 4bit, int8, fp16, bf16"
        )),
    }
}

fn lora_optimizer_bytes_per_param(opt: &str) -> Result<(&'static str, f64), String> {
    match opt.trim().to_ascii_lowercase().as_str() {
        "adamw" => Ok(("adamw", 8.0)),           // fp32 first & second moments
        "adamw_8bit" => Ok(("adamw_8bit", 2.0)), // 8-bit quantized moments
        "sgd" => Ok(("sgd", 4.0)),               // fp32 momentum buffer
        _ => Err(format!(
            "unsupported optimizer '{opt}'; expected one of adamw, adamw_8bit, sgd"
        )),
    }
}

fn resolve_lora_module(
    name: &str,
    hidden_size: usize,
    kv_dim: usize,
    intermediate_size: usize,
    vocab_size: usize,
    num_layers: usize,
) -> Result<(&'static str, usize, usize, usize), String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "q" | "q_proj" => Ok(("q", hidden_size, hidden_size, num_layers)),
        "k" | "k_proj" => Ok(("k", hidden_size, kv_dim, num_layers)),
        "v" | "v_proj" => Ok(("v", hidden_size, kv_dim, num_layers)),
        "o" | "o_proj" => Ok(("o", hidden_size, hidden_size, num_layers)),
        "gate" | "gate_proj" => Ok(("gate", hidden_size, intermediate_size, num_layers)),
        "up" | "up_proj" => Ok(("up", hidden_size, intermediate_size, num_layers)),
        "down" | "down_proj" => Ok(("down", intermediate_size, hidden_size, num_layers)),
        "lm_head" => Ok(("lm_head", hidden_size, vocab_size, 1)),
        _ => Err(format!(
            "unsupported LoRA target module '{name}'; expected q, k, v, o, gate, up, down, or lm_head"
        )),
    }
}

fn lora_trainable_for_rank(modules: &[(&'static str, usize, usize, usize)], rank: usize) -> u128 {
    let r = rank as u128;
    modules
        .iter()
        .map(|&(_, d_in, d_out, layers)| {
            let per_layer = (d_in as u128) * r + r * (d_out as u128);
            per_layer * (layers as u128)
        })
        .sum()
}

fn analyze_lora(text: &str) -> Result<Value, String> {
    let root = parse_object(text, "lora")?;
    let obj = root.as_object().ok_or("lora input must be a JSON object")?;

    let params_b = get_pos_f64_req(obj, "params_b", 10_000.0)?;
    let rank = get_usize_opt(obj, "rank", 1, 4_096)?.unwrap_or(16);
    let alpha = get_pos_f64_opt(obj, "alpha", 100_000.0)?.unwrap_or((rank * 2) as f64);
    let num_layers = get_usize_opt(obj, "num_layers", 1, 1_024)?.unwrap_or(32);
    let hidden_size = get_usize_opt(obj, "hidden_size", 1, 131_072)?.unwrap_or(4096);
    let intermediate_size = get_usize_opt(obj, "intermediate_size", 1, 524_288)?
        .unwrap_or_else(|| ((hidden_size as f64) * 3.5).round() as usize);
    let vocab_size = get_usize_opt(obj, "vocab_size", 1, 1_000_000)?.unwrap_or(32_000);
    let batch_size = get_usize_opt(obj, "batch_size", 1, 4_096)?.unwrap_or(1);
    let seq_len = get_usize_opt(obj, "seq_len", 1, 1_000_000)?.unwrap_or(2048);
    let gradient_checkpointing = get_bool_opt(obj, "gradient_checkpointing")?.unwrap_or(true);

    let num_heads = get_usize_opt(obj, "num_heads", 1, 4_096)?;
    let num_kv_heads = get_usize_opt(obj, "num_kv_heads", 1, 4_096)?;
    let kv_dim = match (num_heads, num_kv_heads) {
        (Some(nh), Some(nkv)) => {
            if nkv > nh {
                return Err("num_kv_heads must be <= num_heads".into());
            }
            if hidden_size % nh != 0 {
                return Err("hidden_size must be divisible by num_heads".into());
            }
            (hidden_size / nh) * nkv
        }
        (None, Some(_)) => {
            return Err("num_heads must be specified when num_kv_heads is provided".into());
        }
        _ => hidden_size,
    };

    let (base_dtype, base_bytes_per_param) =
        lora_base_bytes_per_param(get_str_opt(obj, "base_dtype")?.unwrap_or("4bit"))?;
    let (optimizer, opt_bytes_per_param) =
        lora_optimizer_bytes_per_param(get_str_opt(obj, "optimizer")?.unwrap_or("adamw"))?;

    let default_modules = ["q", "k", "v", "o", "gate", "up", "down"];
    let mut resolved = Vec::new();
    let mut seen = BTreeSet::new();
    if let Some(arr_val) = obj.get("target_modules") {
        let arr = arr_val
            .as_array()
            .ok_or("field 'target_modules' must be an array of strings")?;
        if arr.is_empty() {
            return Err("field 'target_modules' must not be empty".into());
        }
        if arr.len() > MAX_LORA_MODULES {
            return Err(format!(
                "field 'target_modules' exceeds maximum of {MAX_LORA_MODULES} entries"
            ));
        }
        for item in arr {
            let name = item
                .as_str()
                .ok_or("each target_modules entry must be a string")?;
            let spec = resolve_lora_module(
                name,
                hidden_size,
                kv_dim,
                intermediate_size,
                vocab_size,
                num_layers,
            )?;
            if seen.insert(spec.0) {
                resolved.push(spec);
            }
        }
    } else {
        for name in default_modules {
            let spec = resolve_lora_module(
                name,
                hidden_size,
                kv_dim,
                intermediate_size,
                vocab_size,
                num_layers,
            )?;
            if seen.insert(spec.0) {
                resolved.push(spec);
            }
        }
    }

    let total_params = params_b * 1e9;
    let base_weights_gb = params_b * base_bytes_per_param;

    // Training activation heuristic (fp16/bf16 tensors):
    // - checkpointed: 1 checkpoint per layer + ~16 active working tensors for recomputation
    // - uncheckpointed: ~12 stored activation tensors per layer
    let act_factor = if gradient_checkpointing {
        (num_layers as f64) + 16.0
    } else {
        (num_layers as f64) * 12.0
    };
    let activations_gb =
        (batch_size as f64) * (seq_len as f64) * (hidden_size as f64) * 2.0 * act_factor / 1e9;

    let trainable_params = lora_trainable_for_rank(&resolved, rank);
    let trainable_f = trainable_params as f64;
    let trainable_percent = trainable_f / total_params * 100.0;
    let adapter_mb = trainable_f * 2.0 / 1e6;
    let trainable_weights_gb = trainable_f * 2.0 / 1e9;
    let gradients_gb = trainable_f * 2.0 / 1e9;
    let optimizer_gb = trainable_f * opt_bytes_per_param / 1e9;
    let total_training_gb =
        base_weights_gb + trainable_weights_gb + gradients_gb + optimizer_gb + activations_gb;

    let per_module: Vec<Value> = resolved
        .iter()
        .map(|&(name, d_in, d_out, layers)| {
            let per_layer = (d_in as u128) * (rank as u128) + (rank as u128) * (d_out as u128);
            let total = per_layer * (layers as u128);
            json!({
                "module": name,
                "d_in": d_in,
                "d_out": d_out,
                "layers_applied": layers,
                "params_per_layer": per_layer as u64,
                "total_params": total as u64,
            })
        })
        .collect();

    let rank_sweep: Vec<Value> = LORA_RANK_SWEEP
        .iter()
        .map(|&r| {
            let p = lora_trainable_for_rank(&resolved, r) as f64;
            let pct = p / total_params * 100.0;
            let a_mb = p * 2.0 / 1e6;
            let w_gb = p * 2.0 / 1e9;
            let g_gb = p * 2.0 / 1e9;
            let o_gb = p * opt_bytes_per_param / 1e9;
            let tot = base_weights_gb + w_gb + g_gb + o_gb + activations_gb;
            json!({
                "rank": r,
                "trainable_params": p.round() as u64,
                "trainable_percent": round4(pct),
                "adapter_mb": round4(a_mb),
                "optimizer_gb": round4(o_gb),
                "total_training_gb": round4(tot),
            })
        })
        .collect();

    let target_module_names: Vec<&str> = resolved.iter().map(|m| m.0).collect();

    Ok(json!({
        "tool": "lora",
        "params_b": params_b,
        "rank": rank,
        "alpha": alpha,
        "scaling_factor": round4(alpha / (rank as f64)),
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "kv_dim": kv_dim,
        "intermediate_size": intermediate_size,
        "target_modules": target_module_names,
        "base_dtype": base_dtype,
        "base_bpw": round4(base_bytes_per_param * 8.0),
        "optimizer": optimizer,
        "gradient_checkpointing": gradient_checkpointing,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "trainable_params": trainable_params as u64,
        "trainable_percent": round4(trainable_percent),
        "adapter_mb": round4(adapter_mb),
        "base_weights_gb": round4(base_weights_gb),
        "trainable_weights_gb": round4(trainable_weights_gb),
        "gradients_gb": round4(gradients_gb),
        "optimizer_gb": round4(optimizer_gb),
        "activations_gb": round4(activations_gb),
        "total_training_gb": round4(total_training_gb),
        "per_module": per_module,
        "rank_sweep": rank_sweep,
        "units": "decimal GB (1e9 bytes), MB (1e6 bytes)",
        "assumptions": {
            "adapter_formula": "params_per_module = d_in * r + r * d_out (no bias)",
            "q_o_shape": "hidden_size -> hidden_size",
            "k_v_shape": if kv_dim == hidden_size {
                "hidden_size -> hidden_size (MHA assumed; pass num_heads and num_kv_heads for GQA/MQA)"
            } else {
                "hidden_size -> (hidden_size / num_heads) * num_kv_heads (GQA/MQA)"
            },
            "gate_up_shape": "hidden_size -> intermediate_size",
            "down_shape": "intermediate_size -> hidden_size",
            "base_4bit_bpw": "4.25 bpw (NF4 + double-quant scale overhead)",
            "adapter_precision": "fp16/bf16 weights and gradients (2 bytes/param)",
            "optimizer_bytes_per_param": opt_bytes_per_param,
            "activations_heuristic": if gradient_checkpointing {
                "batch_size * seq_len * hidden_size * 2 * (num_layers + 16) / 1e9"
            } else {
                "batch_size * seq_len * hidden_size * 2 * (num_layers * 12) / 1e9"
            }
        }
    }))
}

fn analyze_scaling(text: &str) -> Result<Value, String> {
    let root = parse_object(text, "scaling")?;
    let obj = root
        .as_object()
        .ok_or("scaling input must be a JSON object")?;

    let params_b = get_pos_f64_opt(obj, "params_b", 100_000.0)?;
    let tokens_b = get_pos_f64_opt(obj, "tokens_b", 1_000_000.0)?;
    let compute_flops = get_pos_f64_opt(obj, "compute_flops", 1e35)?;
    let gpu_count = get_usize_opt(obj, "gpu_count", 1, 1_000_000)?;
    let gpu_tflops = get_pos_f64_opt(obj, "gpu_tflops", 1_000_000.0)?;
    let mfu = get_pos_f64_opt(obj, "mfu", 1.0)?.unwrap_or(0.4);
    let tokens_per_day = get_pos_f64_opt(obj, "tokens_per_day", 1e20)?;

    if params_b.is_none() && compute_flops.is_none() {
        return Err("scaling input requires 'params_b' (or 'compute_flops')".into());
    }

    let chinchilla_optimal_params_b = if let Some(c) = compute_flops {
        // C = 6 * N * D, D = 20 * N => C = 120 * N^2 => N = sqrt(C / 120)
        let n = (c / 120.0).sqrt();
        if n.is_finite() { Some(n / 1e9) } else { None }
    } else {
        tokens_b.map(|d| d / 20.0)
    };

    let chinchilla_optimal_tokens_b = params_b.map(|p| 20.0 * p);

    let (training_flops, implied_tokens_b) = match (params_b, tokens_b, compute_flops) {
        (Some(p), Some(d), _) => {
            let f = 6.0 * (p * 1e9) * (d * 1e9);
            (if f.is_finite() { Some(f) } else { None }, Some(d))
        }
        (Some(p), None, Some(c)) => {
            let d = c / (6.0 * p * 1e9) / 1e9;
            (Some(c), if d.is_finite() { Some(d) } else { None })
        }
        (Some(p), None, None) => {
            let d = 20.0 * p;
            let f = 6.0 * (p * 1e9) * (d * 1e9);
            (if f.is_finite() { Some(f) } else { None }, Some(d))
        }
        (None, _, Some(c)) => (Some(c), chinchilla_optimal_params_b.map(|p| 20.0 * p)),
        (None, _, None) => (None, None),
    };

    let inference_flops_per_token = params_b.map(|p| 2.0 * p * 1e9);

    let tokens_per_param = match (params_b, tokens_b, compute_flops) {
        (Some(p), Some(d), _) => Some(d / p),
        (Some(p), None, Some(c)) => {
            let ratio = c / (6.0 * (p * 1e9) * (p * 1e9));
            if ratio.is_finite() { Some(ratio) } else { None }
        }
        _ => None,
    };

    let training_regime = tokens_per_param.map(|r| {
        if r < 15.0 {
            "undertrained"
        } else if r <= 30.0 {
            "near-chinchilla"
        } else {
            "overtrained"
        }
    });

    let (estimated_gpu_hours, estimated_wall_hours, estimated_days) =
        if let (Some(flops), Some(gpus), Some(tflops)) = (training_flops, gpu_count, gpu_tflops) {
            let eff_flops_s = (gpus as f64) * (tflops * 1e12) * mfu;
            let secs = flops / eff_flops_s;
            if secs.is_finite() && secs >= 0.0 {
                let wall_h = secs / 3600.0;
                let gpu_h = wall_h * (gpus as f64);
                let days = secs / 86_400.0;
                (
                    Some(round2(gpu_h)),
                    Some(round2(wall_h)),
                    Some(round2(days)),
                )
            } else {
                (None, None, None)
            }
        } else if let (Some(d_b), Some(tpd)) = (implied_tokens_b, tokens_per_day) {
            let days = (d_b * 1e9) / tpd;
            if days.is_finite() && days >= 0.0 {
                let wall_h = days * 24.0;
                let gpu_h = gpu_count.map(|g| round2(wall_h * g as f64));
                (gpu_h, Some(round2(wall_h)), Some(round2(days)))
            } else {
                (None, None, None)
            }
        } else {
            (None, None, None)
        };

    Ok(json!({
        "tool": "scaling",
        "params_b": params_b,
        "tokens_b": tokens_b,
        "compute_flops": compute_flops,
        "gpu_count": gpu_count,
        "gpu_tflops": gpu_tflops,
        "mfu": mfu,
        "tokens_per_day": tokens_per_day,
        "training_flops": training_flops,
        "inference_flops_per_token": inference_flops_per_token,
        "chinchilla_optimal_tokens_b": chinchilla_optimal_tokens_b.map(round4),
        "chinchilla_optimal_params_b": chinchilla_optimal_params_b.map(round4),
        "tokens_per_param": tokens_per_param.map(round4),
        "training_regime": training_regime,
        "estimated_gpu_hours": estimated_gpu_hours,
        "estimated_wall_hours": estimated_wall_hours,
        "estimated_days": estimated_days,
        "formulas": {
            "training_flops": "6 * N * D",
            "inference_flops_per_token": "2 * N",
            "chinchilla_optimal_tokens": "D = 20 * N",
            "chinchilla_optimal_params": "N = sqrt(C / 120) or N = D / 20",
            "gpu_time": "seconds = training_flops / (gpu_count * gpu_tflops * 1e12 * mfu)"
        },
        "note": "Chinchilla ratios (D=20N) are compute-optimal for training loss; modern inference-oriented models are often intentionally overtrained."
    }))
}

fn analyze_quant_compare(text: &str) -> Result<Value, String> {
    let root = parse_object(text, "quant-compare")?;
    let obj = root
        .as_object()
        .ok_or("quant-compare input must be a JSON object")?;

    let params_b = get_pos_f64_req(obj, "params_b", 10_000.0)?;
    let bandwidth_gbps = get_pos_f64_opt(obj, "memory_bandwidth_gbps", 1_000_000.0)?;
    let context_len = get_usize_opt(obj, "context_len", 1, 10_000_000)?.unwrap_or(4096);
    let vram_gb = get_pos_f64_opt(obj, "vram_gb", 100_000.0)?;

    const QUANTS: &[&str] = &[
        "F32", "F16", "BF16", "FP8", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K",
    ];

    let mut comparisons = Vec::with_capacity(QUANTS.len());
    for q in QUANTS {
        let (canon, bpw, tier) = quant_bpw(q)?;
        let weights_gb = params_b * (bpw / 8.0);
        let saved_pct = (1.0 - bpw / 16.0) * 100.0;
        let max_tok_s = bandwidth_gbps.map(|bw| {
            let v = bw / weights_gb;
            if v.is_finite() { round2(v) } else { 0.0 }
        });
        let fits_vram = vram_gb.map(|v| weights_gb <= v);
        comparisons.push(json!({
            "quant": canon,
            "bpw": bpw,
            "weights_gb": round4(weights_gb),
            "memory_saved_vs_fp16_pct": round2(saved_pct),
            "theoretical_max_tok_s": max_tok_s,
            "fits_vram": fits_vram,
            "relative_quality_tier": tier,
        }));
    }

    Ok(json!({
        "tool": "quant-compare",
        "params_b": params_b,
        "memory_bandwidth_gbps": bandwidth_gbps,
        "context_len": context_len,
        "vram_gb": vram_gb,
        "comparisons": comparisons,
        "units": "decimal GB (1e9 bytes)",
        "note": "theoretical_max_tok_s is a batch-1 memory-bandwidth ceiling (bandwidth / weights_gb) with zero overhead; actual throughput is lower. fits_vram checks model weights only — use 'vram' for full KV cache and activation sizing."
    }))
}

struct HpoTrial {
    trial_id: String,
    params: BTreeMap<String, Value>,
    score: Option<f64>,
    duration_s: Option<f64>,
    state: String,
    objectives: Vec<Option<f64>>,
}

fn parse_hpo_trial(
    val: &Value,
    idx: usize,
    objective_names: &[String],
) -> Result<HpoTrial, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| format!("trial row {} must be a JSON object", idx + 1))?;

    let trial_id = match get_str_opt(obj, "trial_id")? {
        Some(s) => sanitize_display(s, 64),
        None => format!("t{}", idx + 1),
    };

    let state_raw = get_str_opt(obj, "state")?.unwrap_or("complete");
    let state = match state_raw.trim().to_ascii_lowercase().as_str() {
        "complete" | "completed" => "complete".to_string(),
        "failed" | "fail" => "failed".to_string(),
        "pruned" => "pruned".to_string(),
        _ => {
            return Err(format!(
                "invalid trial state '{state_raw}'; expected complete, failed, or pruned"
            ));
        }
    };

    let score = get_f64_opt(obj, "score")?;
    let duration_s = get_f64_opt(obj, "duration_s")?;
    if let Some(d) = duration_s
        && d < 0.0
    {
        return Err("trial 'duration_s' must be non-negative".into());
    }

    let mut params = BTreeMap::new();
    if let Some(p_val) = obj.get("params") {
        let p_obj = p_val
            .as_object()
            .ok_or("trial 'params' must be a JSON object")?;
        if p_obj.len() > MAX_HPO_PARAMS {
            return Err(format!(
                "trial 'params' exceeds maximum of {MAX_HPO_PARAMS} keys"
            ));
        }
        for (k, v) in p_obj {
            if let Some(n) = v.as_f64()
                && !n.is_finite()
            {
                return Err(format!("non-finite numeric parameter '{k}'"));
            }
            if v.is_number() || v.is_boolean() || v.is_string() || v.is_null() {
                params.insert(sanitize_display(k, 64), v.clone());
            }
        }
    }

    let mut objectives = Vec::with_capacity(objective_names.len());
    let values_map = obj.get("values").and_then(Value::as_object);
    let metrics_map = obj.get("metrics").and_then(Value::as_object);
    for name in objective_names {
        let ov = if let Some(m) = values_map.filter(|m| m.contains_key(name)) {
            get_f64_opt(m, name)?
        } else if let Some(m) = metrics_map.filter(|m| m.contains_key(name)) {
            get_f64_opt(m, name)?
        } else if obj.contains_key(name) {
            get_f64_opt(obj, name)?
        } else {
            None
        };
        objectives.push(ov);
    }

    Ok(HpoTrial {
        trial_id,
        params,
        score,
        duration_s,
        state,
        objectives,
    })
}

fn hpo_trial_to_json(t: &HpoTrial, objective_names: &[String]) -> Value {
    let mut out = json!({
        "trial_id": t.trial_id,
        "params": t.params,
        "score": t.score,
        "duration_s": t.duration_s,
        "state": t.state,
    });
    if !objective_names.is_empty() {
        let mut obj_map = Map::new();
        for (name, val) in objective_names.iter().zip(t.objectives.iter()) {
            obj_map.insert(name.clone(), json!(val));
        }
        out["values"] = Value::Object(obj_map);
    }
    out
}

fn rank_with_ties(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut indexed: Vec<(usize, f64)> = values.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && indexed[j].1 == indexed[i].1 {
            j += 1;
        }
        let avg_rank = ((i + j - 1) as f64) / 2.0 + 1.0;
        for item in &indexed[i..j] {
            ranks[item.0] = avg_rank;
        }
        i = j;
    }
    ranks
}

fn pearson_corr(xs: &[f64], ys: &[f64]) -> Option<f64> {
    let n = xs.len();
    if n < 3 || n != ys.len() {
        return None;
    }
    let nf = n as f64;
    let mx = xs.iter().sum::<f64>() / nf;
    let my = ys.iter().sum::<f64>() / nf;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    if dx2 <= 0.0 || dy2 <= 0.0 {
        return None;
    }
    let r = num / (dx2 * dy2).sqrt();
    if r.is_finite() {
        Some(r.clamp(-1.0, 1.0))
    } else {
        None
    }
}

fn median_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n.is_multiple_of(2) {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    } else {
        sorted[n / 2]
    }
}

fn analyze_hpo(text: &str) -> Result<Value, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("hpo input is empty".into());
    }

    let mut direction = "maximize".to_string();
    let mut objective_names: Vec<String> = Vec::new();
    let mut objective_dirs: Vec<bool> = Vec::new(); // true = maximize
    let mut trials: Vec<HpoTrial> = Vec::new();

    // Detect wrapper JSON object `{"trials": [...], ...}` vs JSONL lines.
    let parsed_wrapper = if trimmed.starts_with('{') {
        serde_json::from_str::<Value>(trimmed).ok()
    } else {
        None
    };

    let wrapper_opt = match parsed_wrapper {
        Some(Value::Object(map)) if map.contains_key("trials") => Some(map),
        _ => None,
    };

    if let Some(wrapper) = wrapper_opt {
        if let Some(dir) = get_str_opt(&wrapper, "direction")? {
            direction = match dir.trim().to_ascii_lowercase().as_str() {
                "maximize" | "max" => "maximize".to_string(),
                "minimize" | "min" => "minimize".to_string(),
                _ => {
                    return Err(format!(
                        "invalid direction '{dir}'; expected 'maximize' or 'minimize'"
                    ));
                }
            };
        }
        let default_max = direction == "maximize";

        if let Some(obj_arr) = wrapper.get("objectives") {
            let arr = obj_arr
                .as_array()
                .ok_or("field 'objectives' must be an array of strings")?;
            if arr.len() > MAX_HPO_OBJECTIVES {
                return Err(format!(
                    "field 'objectives' exceeds maximum of {MAX_HPO_OBJECTIVES}"
                ));
            }
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or("each objective name must be a string")?;
                objective_names.push(sanitize_display(s, 64));
            }
        }

        if let Some(dir_arr) = wrapper.get("objective_directions") {
            let arr = dir_arr
                .as_array()
                .ok_or("field 'objective_directions' must be an array of strings")?;
            if arr.len() != objective_names.len() {
                return Err("objective_directions length must match objectives length".into());
            }
            for item in arr {
                let d = item
                    .as_str()
                    .ok_or("each objective_directions entry must be a string")?;
                match d.trim().to_ascii_lowercase().as_str() {
                    "maximize" | "max" => objective_dirs.push(true),
                    "minimize" | "min" => objective_dirs.push(false),
                    _ => return Err(format!("invalid objective direction '{d}'")),
                }
            }
        } else {
            objective_dirs.resize(objective_names.len(), default_max);
        }

        let trials_arr = wrapper
            .get("trials")
            .and_then(Value::as_array)
            .ok_or("wrapper field 'trials' must be an array")?;
        if trials_arr.len() > MAX_HPO_TRIALS {
            return Err(format!(
                "hpo input exceeds maximum of {MAX_HPO_TRIALS} trials"
            ));
        }
        for (i, item) in trials_arr.iter().enumerate() {
            trials.push(parse_hpo_trial(item, i, &objective_names)?);
        }
    } else {
        for raw in trimmed.lines() {
            let line = raw.trim();
            if line.is_empty() {
                continue;
            }
            if trials.len() >= MAX_HPO_TRIALS {
                return Err(format!(
                    "hpo input exceeds maximum of {MAX_HPO_TRIALS} trials"
                ));
            }
            let val: Value = serde_json::from_str(line)
                .map_err(|_| format!("invalid JSON on trial line {}", trials.len() + 1))?;
            trials.push(parse_hpo_trial(&val, trials.len(), &objective_names)?);
        }
    }

    if trials.is_empty() {
        return Err("hpo input contains no trials".into());
    }

    let maximize = direction == "maximize";
    let mut completed = 0usize;
    let mut failed = 0usize;
    let mut pruned = 0usize;
    let mut scored_indices: Vec<usize> = Vec::new();
    let mut param_keys = BTreeSet::new();

    for (idx, t) in trials.iter().enumerate() {
        match t.state.as_str() {
            "complete" => {
                completed += 1;
                if t.score.is_some() {
                    scored_indices.push(idx);
                }
            }
            "failed" => failed += 1,
            "pruned" => pruned += 1,
            _ => {}
        }
        for k in t.params.keys() {
            if param_keys.len() < MAX_HPO_PARAMS {
                param_keys.insert(k.clone());
            }
        }
    }

    scored_indices.sort_by(|&a, &b| {
        let sa = trials[a].score.unwrap_or(0.0);
        let sb = trials[b].score.unwrap_or(0.0);
        let cmp = if maximize {
            sb.total_cmp(&sa)
        } else {
            sa.total_cmp(&sb)
        };
        cmp.then_with(|| trials[a].trial_id.cmp(&trials[b].trial_id))
    });

    let best_trial = scored_indices
        .first()
        .map(|&i| hpo_trial_to_json(&trials[i], &objective_names));

    let top_trials: Vec<Value> = scored_indices
        .iter()
        .take(10)
        .map(|&i| hpo_trial_to_json(&trials[i], &objective_names))
        .collect();

    // Correlations for numeric parameters vs score across completed scored trials.
    let mut param_correlations = BTreeMap::new();
    for key in &param_keys {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for &idx in &scored_indices {
            if let (Some(pv), Some(sc)) = (
                trials[idx].params.get(key).and_then(Value::as_f64),
                trials[idx].score,
            ) && pv.is_finite()
                && sc.is_finite()
            {
                xs.push(pv);
                ys.push(sc);
            }
        }
        if let Some(pearson) = pearson_corr(&xs, &ys) {
            let rx = rank_with_ties(&xs);
            let ry = rank_with_ties(&ys);
            let spearman = pearson_corr(&rx, &ry).unwrap_or(0.0);
            param_correlations.insert(
                key.clone(),
                json!({
                    "n": xs.len(),
                    "pearson": round6(pearson),
                    "spearman": round6(spearman),
                }),
            );
        }
    }

    // Top-quartile numeric parameter ranges.
    let top_q_len = if scored_indices.is_empty() {
        0
    } else {
        (scored_indices.len() as f64 * 0.25).ceil() as usize
    }
    .max(usize::from(!scored_indices.is_empty()));

    let mut top_quartile_ranges = BTreeMap::new();
    for key in &param_keys {
        let mut vals = Vec::new();
        for &idx in scored_indices.iter().take(top_q_len) {
            if let Some(pv) = trials[idx].params.get(key).and_then(Value::as_f64)
                && pv.is_finite()
            {
                vals.push(pv);
            }
        }
        if !vals.is_empty() {
            vals.sort_by(f64::total_cmp);
            top_quartile_ranges.insert(
                key.clone(),
                json!({
                    "count": vals.len(),
                    "min": vals[0],
                    "max": vals[vals.len() - 1],
                    "median": round6(median_sorted(&vals)),
                }),
            );
        }
    }

    // Multi-objective Pareto frontier (only non-dominated completed trials).
    let mut pareto_frontier = Vec::new();
    if !objective_names.is_empty() {
        let eligible: Vec<usize> = trials
            .iter()
            .enumerate()
            .filter(|(_, t)| t.state == "complete" && t.objectives.iter().all(Option::is_some))
            .map(|(i, _)| i)
            .collect();
        for &i in &eligible {
            let mut dominated = false;
            for &j in &eligible {
                if i == j {
                    continue;
                }
                let mut j_ge_all = true;
                let mut j_gt_any = false;
                for k in 0..objective_names.len() {
                    let vi = trials[i].objectives[k].unwrap_or(0.0);
                    let vj = trials[j].objectives[k].unwrap_or(0.0);
                    if objective_dirs[k] {
                        if vj < vi {
                            j_ge_all = false;
                            break;
                        }
                        if vj > vi {
                            j_gt_any = true;
                        }
                    } else {
                        if vj > vi {
                            j_ge_all = false;
                            break;
                        }
                        if vj < vi {
                            j_gt_any = true;
                        }
                    }
                }
                if j_ge_all && j_gt_any {
                    dominated = true;
                    break;
                }
            }
            if !dominated {
                pareto_frontier.push(hpo_trial_to_json(&trials[i], &objective_names));
            }
        }
    }

    Ok(json!({
        "tool": "hpo",
        "trial_count": trials.len(),
        "completed": completed,
        "failed": failed,
        "pruned": pruned,
        "direction": direction,
        "objectives": objective_names,
        "best_trial": best_trial,
        "top_trials": top_trials,
        "param_correlations": param_correlations,
        "top_quartile_count": top_q_len,
        "top_quartile_ranges": top_quartile_ranges,
        "pareto_frontier": pareto_frontier,
    }))
}

struct TraceSpan {
    trace_id: String,
    span_id: String,
    parent_id: Option<String>,
    name: String,
    model: String,
    start_ms: f64,
    end_ms: f64,
    duration_ms: f64,
    status: String,
    is_error: bool,
    tokens: u64,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

fn is_error_status(status: &str) -> bool {
    matches!(
        status.trim().to_ascii_lowercase().as_str(),
        "error" | "err" | "failed" | "fail" | "timeout" | "cancelled" | "canceled"
    )
}

fn analyze_trace(text: &str) -> Result<Value, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("trace input is empty".into());
    }

    let mut spans: Vec<TraceSpan> = Vec::new();
    for raw in trimmed.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if spans.len() >= MAX_TRACE_SPANS {
            return Err(format!(
                "trace input exceeds maximum of {MAX_TRACE_SPANS} spans"
            ));
        }
        let val: Value = serde_json::from_str(line)
            .map_err(|_| format!("invalid JSON on trace line {}", spans.len() + 1))?;
        let obj = val
            .as_object()
            .ok_or_else(|| format!("trace line {} must be a JSON object", spans.len() + 1))?;

        let trace_id = get_str_opt(obj, "trace_id")?
            .filter(|s| !s.trim().is_empty())
            .ok_or("trace span requires non-empty string 'trace_id'")?;
        let span_id = get_str_opt(obj, "span_id")?
            .filter(|s| !s.trim().is_empty())
            .ok_or("trace span requires non-empty string 'span_id'")?;
        let parent_id = get_str_opt(obj, "parent_id")?
            .filter(|s| !s.trim().is_empty())
            .map(|s| sanitize_display(s, 128));
        let name = get_str_opt(obj, "name")?
            .filter(|s| !s.trim().is_empty())
            .ok_or("trace span requires non-empty string 'name'")?;

        let start_ms = get_f64_req(obj, "start_ms")?;
        let end_ms = get_f64_req(obj, "end_ms")?;
        if end_ms < start_ms {
            return Err("trace span 'end_ms' must be >= 'start_ms'".into());
        }
        let duration_ms = end_ms - start_ms;
        if !duration_ms.is_finite() {
            return Err("trace span duration overflowed finite range".into());
        }

        let status = sanitize_display(get_str_opt(obj, "status")?.unwrap_or("ok"), 32);
        let is_error = is_error_status(&status);
        let model = sanitize_display(
            get_str_opt(obj, "model")?
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("(unspecified)"),
            96,
        );

        let tokens = match obj.get("tokens") {
            None | Some(Value::Null) => 0u64,
            Some(v) => {
                if let Some(u) = v.as_u64() {
                    u
                } else if let Some(f) = v.as_f64() {
                    if !f.is_finite() || f < 0.0 {
                        return Err(
                            "trace span 'tokens' must be a non-negative finite number".into()
                        );
                    }
                    f.round().min(u64::MAX as f64) as u64
                } else {
                    return Err("trace span 'tokens' must be a non-negative number".into());
                }
            }
        };

        spans.push(TraceSpan {
            trace_id: sanitize_display(trace_id, 128),
            span_id: sanitize_display(span_id, 128),
            parent_id,
            name: sanitize_display(name, 128),
            model,
            start_ms,
            end_ms,
            duration_ms,
            status,
            is_error,
            tokens,
        });
    }

    if spans.is_empty() {
        return Err("trace input contains no spans".into());
    }

    let span_count = spans.len();
    let mut error_count = 0usize;
    let mut total_tokens = 0u64;
    let mut all_durations = Vec::with_capacity(span_count);

    // Group by trace_id for orphan & cycle detection + summaries.
    struct TraceAgg {
        span_indices: Vec<usize>,
        min_start: f64,
        max_end: f64,
        error_count: usize,
        total_tokens: u64,
        root_span_count: usize,
    }
    let mut traces: HashMap<String, TraceAgg> = HashMap::new();
    let mut model_durs: BTreeMap<String, (Vec<f64>, usize, u64)> = BTreeMap::new();
    let mut name_durs: BTreeMap<String, (Vec<f64>, usize)> = BTreeMap::new();

    for (idx, s) in spans.iter().enumerate() {
        if s.is_error {
            error_count += 1;
        }
        total_tokens = total_tokens.saturating_add(s.tokens);
        all_durations.push(s.duration_ms);

        let tr = traces
            .entry(s.trace_id.clone())
            .or_insert_with(|| TraceAgg {
                span_indices: Vec::new(),
                min_start: s.start_ms,
                max_end: s.end_ms,
                error_count: 0,
                total_tokens: 0,
                root_span_count: 0,
            });
        tr.span_indices.push(idx);
        if s.start_ms < tr.min_start {
            tr.min_start = s.start_ms;
        }
        if s.end_ms > tr.max_end {
            tr.max_end = s.end_ms;
        }
        if s.is_error {
            tr.error_count += 1;
        }
        tr.total_tokens = tr.total_tokens.saturating_add(s.tokens);
        if s.parent_id.is_none() {
            tr.root_span_count += 1;
        }

        if model_durs.contains_key(&s.model) || model_durs.len() < MAX_TRACE_GROUPS {
            let entry = model_durs
                .entry(s.model.clone())
                .or_insert((Vec::new(), 0, 0));
            entry.0.push(s.duration_ms);
            if s.is_error {
                entry.1 += 1;
            }
            entry.2 = entry.2.saturating_add(s.tokens);
        }
        if name_durs.contains_key(&s.name) || name_durs.len() < MAX_TRACE_GROUPS {
            let entry = name_durs.entry(s.name.clone()).or_insert((Vec::new(), 0));
            entry.0.push(s.duration_ms);
            if s.is_error {
                entry.1 += 1;
            }
        }
    }

    // Detect orphan parent references and cycles iteratively (no recursion overflow).
    type TraceSummaryRow = (String, f64, usize, usize, u64, f64, f64, usize);
    let mut orphan_parent_count = 0usize;
    let mut cycle_detected = false;
    let mut traces_summary_raw: Vec<TraceSummaryRow> = Vec::with_capacity(traces.len());

    for (tid, agg) in &traces {
        let mut id_to_parent: HashMap<&str, Option<&str>> =
            HashMap::with_capacity(agg.span_indices.len());
        for &idx in &agg.span_indices {
            id_to_parent.insert(spans[idx].span_id.as_str(), spans[idx].parent_id.as_deref());
        }
        for &idx in &agg.span_indices {
            if let Some(pid) = spans[idx].parent_id.as_deref()
                && !id_to_parent.contains_key(pid)
            {
                orphan_parent_count += 1;
            }
        }
        if !cycle_detected {
            // 0 = unvisited, 1 = visiting, 2 = done
            let mut state: HashMap<&str, u8> = HashMap::with_capacity(id_to_parent.len());
            for &start_id in id_to_parent.keys() {
                if state.get(start_id).copied().unwrap_or(0) != 0 {
                    continue;
                }
                let mut path = Vec::new();
                let mut cur = Some(start_id);
                while let Some(node) = cur {
                    match state.get(node).copied().unwrap_or(0) {
                        1 => {
                            cycle_detected = true;
                            break;
                        }
                        2 => break,
                        _ => {
                            state.insert(node, 1);
                            path.push(node);
                            cur = id_to_parent
                                .get(node)
                                .copied()
                                .flatten()
                                .filter(|p| id_to_parent.contains_key(p));
                        }
                    }
                }
                for node in path {
                    state.insert(node, 2);
                }
                if cycle_detected {
                    break;
                }
            }
        }
        traces_summary_raw.push((
            tid.clone(),
            agg.max_end - agg.min_start,
            agg.span_indices.len(),
            agg.error_count,
            agg.total_tokens,
            agg.min_start,
            agg.max_end,
            agg.root_span_count,
        ));
    }

    all_durations.sort_by(f64::total_cmp);
    let mean_ms = all_durations.iter().sum::<f64>() / span_count as f64;

    let mut by_model = BTreeMap::new();
    for (model, (mut durs, errs, toks)) in model_durs {
        durs.sort_by(f64::total_cmp);
        let cnt = durs.len();
        by_model.insert(
            model,
            json!({
                "count": cnt,
                "errors": errs,
                "error_rate": round6(errs as f64 / cnt as f64),
                "total_tokens": toks,
                "p50_ms": round4(percentile_sorted(&durs, 0.50)),
                "p95_ms": round4(percentile_sorted(&durs, 0.95)),
            }),
        );
    }

    let mut by_name = BTreeMap::new();
    for (name, (mut durs, errs)) in name_durs {
        durs.sort_by(f64::total_cmp);
        let cnt = durs.len();
        let mean = durs.iter().sum::<f64>() / cnt as f64;
        by_name.insert(
            name,
            json!({
                "count": cnt,
                "errors": errs,
                "error_rate": round6(errs as f64 / cnt as f64),
                "mean_ms": round4(mean),
                "max_ms": round4(durs[cnt - 1]),
            }),
        );
    }

    let mut slowest_idx: Vec<usize> = (0..span_count).collect();
    slowest_idx.sort_by(|&a, &b| {
        spans[b]
            .duration_ms
            .total_cmp(&spans[a].duration_ms)
            .then_with(|| spans[a].span_id.cmp(&spans[b].span_id))
    });
    let slowest_spans: Vec<Value> = slowest_idx
        .iter()
        .take(10)
        .map(|&i| {
            let s = &spans[i];
            json!({
                "trace_id": s.trace_id,
                "span_id": s.span_id,
                "parent_id": s.parent_id,
                "name": s.name,
                "model": s.model,
                "duration_ms": round4(s.duration_ms),
                "status": s.status,
                "tokens": s.tokens,
            })
        })
        .collect();

    traces_summary_raw.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let traces_summary: Vec<Value> = traces_summary_raw
        .into_iter()
        .take(20)
        .map(|(tid, dur, sc, ec, toks, start, end, roots)| {
            json!({
                "trace_id": tid,
                "span_count": sc,
                "error_count": ec,
                "total_tokens": toks,
                "duration_ms": round4(dur),
                "start_ms": round4(start),
                "end_ms": round4(end),
                "root_span_count": roots,
            })
        })
        .collect();

    Ok(json!({
        "tool": "trace",
        "span_count": span_count,
        "trace_count": traces.len(),
        "error_count": error_count,
        "error_rate": round6(error_count as f64 / span_count as f64),
        "latency_ms": {
            "min": round4(all_durations[0]),
            "p50": round4(percentile_sorted(&all_durations, 0.50)),
            "p95": round4(percentile_sorted(&all_durations, 0.95)),
            "p99": round4(percentile_sorted(&all_durations, 0.99)),
            "max": round4(all_durations[span_count - 1]),
            "mean": round4(mean_ms),
        },
        "total_tokens": total_tokens,
        "by_model": by_model,
        "by_name": by_name,
        "slowest_spans": slowest_spans,
        "orphan_parent_count": orphan_parent_count,
        "cycle_detected": cycle_detected,
        "traces_summary": traces_summary,
        "note": "Raw prompt, completion, and content fields are excluded from trace reports."
    }))
}

// ---------------------------------------------------------------------------
// GGUF v2 / v3 binary inspector
// ---------------------------------------------------------------------------

struct GgmlTypeInfo {
    name: &'static str,
    block_size: u64,
    type_size: u64,
}

fn ggml_type_info(code: u32) -> Result<GgmlTypeInfo, String> {
    let (name, block_size, type_size) = match code {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        16 => ("IQ2_XXS", 256, 66),
        17 => ("IQ2_XS", 256, 74),
        18 => ("IQ3_XXS", 256, 98),
        19 => ("IQ1_S", 256, 50),
        20 => ("IQ4_NL", 32, 18),
        21 => ("IQ3_S", 256, 110),
        22 => ("IQ2_S", 256, 82),
        23 => ("IQ4_XS", 256, 136),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        29 => ("IQ1_M", 256, 56),
        30 => ("BF16", 1, 2),
        _ => return Err(format!("unsupported GGML tensor type id: {code}")),
    };
    Ok(GgmlTypeInfo {
        name,
        block_size,
        type_size,
    })
}

fn gguf_fixed_type_width(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1), // u8, i8, bool
        2 | 3 => Some(2),     // u16, i16
        4..=6 => Some(4),     // u32, i32, f32
        10..=12 => Some(8),   // u64, i64, f64
        _ => None,
    }
}

struct HashingReader<R: Read> {
    inner: R,
    hasher: Sha256,
    pos: u64,
    file_size: u64,
    scratch: Vec<u8>,
}

impl<R: Read> HashingReader<R> {
    fn new(inner: R, file_size: u64) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            pos: 0,
            file_size,
            scratch: vec![0u8; HASH_BUF_SIZE],
        }
    }

    fn read_exact_bytes(&mut self, dst: &mut [u8]) -> Result<(), String> {
        let new_pos = self
            .pos
            .checked_add(dst.len() as u64)
            .ok_or("GGUF offset overflow")?;
        if new_pos > self.file_size {
            return Err("unexpected end of GGUF file".into());
        }
        let mut filled = 0;
        while filled < dst.len() {
            match self.inner.read(&mut dst[filled..]) {
                Ok(0) => return Err("unexpected end of GGUF file".into()),
                Ok(n) => filled += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("failed to read GGUF file ({:?})", e.kind())),
            }
        }
        self.hasher.update(&*dst);
        self.pos = new_pos;
        Ok(())
    }

    fn skip_bytes(&mut self, mut count: u64) -> Result<(), String> {
        let end_pos = self
            .pos
            .checked_add(count)
            .ok_or("GGUF skip length overflow")?;
        if end_pos > self.file_size {
            return Err("unexpected end of GGUF file".into());
        }
        while count > 0 {
            let chunk = count.min(self.scratch.len() as u64) as usize;
            let mut filled = 0;
            while filled < chunk {
                match self.inner.read(&mut self.scratch[filled..chunk]) {
                    Ok(0) => return Err("unexpected end of GGUF file".into()),
                    Ok(n) => filled += n,
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) => return Err(format!("failed to read GGUF file ({:?})", e.kind())),
                }
            }
            self.hasher.update(&self.scratch[..chunk]);
            self.pos += chunk as u64;
            count -= chunk as u64;
        }
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        let mut b = [0u8; 1];
        self.read_exact_bytes(&mut b)?;
        Ok(b[0])
    }

    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let mut b = [0u8; 2];
        self.read_exact_bytes(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        let mut b = [0u8; 2];
        self.read_exact_bytes(&mut b)?;
        Ok(i16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(i32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(i64::from_le_bytes(b))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(f32::from_le_bytes(b))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(f64::from_le_bytes(b))
    }

    fn read_string_bounded(&mut self, max_bytes: usize, label: &str) -> Result<String, String> {
        let len = self.read_u64()?;
        if len > max_bytes as u64 {
            return Err(format!("GGUF {label} exceeds maximum of {max_bytes} bytes"));
        }
        let mut buf = vec![0u8; len as usize];
        self.read_exact_bytes(&mut buf)?;
        String::from_utf8(buf).map_err(|_| format!("GGUF {label} is not valid UTF-8"))
    }

    fn skip_string(&mut self) -> Result<(), String> {
        let len = self.read_u64()?;
        if len > MAX_GGUF_STRING_BYTES {
            return Err("GGUF metadata string exceeds maximum allowed length".into());
        }
        self.skip_bytes(len)
    }

    fn skip_value(&mut self, ty: u32, depth: usize) -> Result<(), String> {
        if depth > MAX_GGUF_ARRAY_DEPTH {
            return Err("GGUF metadata array nesting exceeds limit".into());
        }
        if let Some(w) = gguf_fixed_type_width(ty) {
            if ty == 7 {
                let b = self.read_u8()?;
                if b > 1 {
                    return Err("invalid boolean value in GGUF metadata".into());
                }
                return Ok(());
            }
            return self.skip_bytes(w);
        }
        match ty {
            8 => self.skip_string(),
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                if count > MAX_GGUF_ARRAY_ITEMS {
                    return Err("GGUF metadata array length exceeds limit".into());
                }
                if let Some(w) = gguf_fixed_type_width(elem_type) {
                    if elem_type == 7 {
                        for _ in 0..count {
                            if self.read_u8()? > 1 {
                                return Err("invalid boolean value in GGUF metadata array".into());
                            }
                        }
                        return Ok(());
                    }
                    let total = count
                        .checked_mul(w)
                        .ok_or("GGUF metadata array byte length overflow")?;
                    return self.skip_bytes(total);
                }
                for _ in 0..count {
                    self.skip_value(elem_type, depth + 1)?;
                }
                Ok(())
            }
            _ => Err(format!("unknown GGUF metadata value type: {ty}")),
        }
    }

    fn stream_to_eof_sha256(mut self) -> Result<String, String> {
        let mut remaining = self
            .file_size
            .checked_sub(self.pos)
            .ok_or("GGUF file position past file size")?;
        loop {
            match self.inner.read(&mut self.scratch) {
                Ok(0) => break,
                Ok(n) => {
                    let nu = n as u64;
                    if nu > remaining {
                        return Err("GGUF file grew during inspection".into());
                    }
                    self.hasher.update(&self.scratch[..n]);
                    self.pos += nu;
                    remaining -= nu;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("failed to read GGUF data ({:?})", e.kind())),
            }
        }
        if remaining != 0 {
            return Err("GGUF file truncated during inspection".into());
        }
        let mut hex = String::with_capacity(64);
        for byte in self.hasher.finalize() {
            write!(&mut hex, "{byte:02x}").unwrap();
        }
        Ok(hex)
    }
}

fn read_gguf_numeric(reader: &mut HashingReader<File>, ty: u32) -> Result<Option<Value>, String> {
    match ty {
        0 => Ok(Some(json!(reader.read_u8()?))),
        1 => Ok(Some(json!(reader.read_i8()?))),
        2 => Ok(Some(json!(reader.read_u16()?))),
        3 => Ok(Some(json!(reader.read_i16()?))),
        4 => Ok(Some(json!(reader.read_u32()?))),
        5 => Ok(Some(json!(reader.read_i32()?))),
        6 => {
            let f = reader.read_f32()? as f64;
            Ok(f.is_finite().then(|| json!(f)))
        }
        10 => Ok(Some(json!(reader.read_u64()?))),
        11 => Ok(Some(json!(reader.read_i64()?))),
        12 => {
            let f = reader.read_f64()?;
            Ok(f.is_finite().then(|| json!(f)))
        }
        _ => {
            reader.skip_value(ty, 0)?;
            Ok(None)
        }
    }
}

fn is_arch_candidate_key(key: &str) -> bool {
    GGUF_ARCH_SUFFIXES.iter().any(|suffix| {
        key.ends_with(suffix)
            && key.len() > suffix.len() + 1
            && key.as_bytes()[key.len() - suffix.len() - 1] == b'.'
    })
}

fn ceil_align(value: u64, align: u64) -> Result<u64, String> {
    if align == 0 {
        return Err("invalid zero alignment".into());
    }
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(align - rem)
            .ok_or_else(|| "GGUF alignment offset overflow".to_string())
    }
}

fn byte_share(part: u64, total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let raw = part as f64 / total as f64;
    if raw.is_finite() {
        round6(raw.clamp(0.0, 1.0))
    } else {
        0.0
    }
}

#[derive(Default)]
struct GgufDist {
    tensors: usize,
    elements: u64,
    bytes: u64,
}

#[derive(Default)]
struct GgufGroup {
    tensors: usize,
    elements: u64,
    bytes: u64,
    dtypes: BTreeSet<&'static str>,
}

struct GgufTensorRecord {
    name: String,
    layer_prefix: String,
    dtype: &'static str,
    shape: Vec<u64>,
    elements: u64,
    bytes: u64,
    offset: u64,
}

/// Inspect a local GGUF v2/v3 model file read-only without loading tensor weights.
///
/// Retains only allowlisted structural metadata keys (never arbitrary metadata strings),
/// validates tensor types, alignment, and data bounds, summarizes dtype and layer distributions,
/// and computes a streaming whole-file lowercase hex SHA-256.
pub fn inspect_gguf(path: &Path) -> Result<Value, String> {
    let file = File::open(path).map_err(|e| format!("unable to open file ({:?})", e.kind()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("unable to read file metadata ({:?})", e.kind()))?;
    if !meta.is_file() {
        return Err("expected a regular GGUF file".into());
    }
    let file_size = meta.len();
    if file_size < 24 {
        return Err("GGUF file too small: missing 24-byte header".into());
    }
    if file_size > MAX_GGUF_FILE_BYTES {
        return Err("GGUF file exceeds maximum supported size".into());
    }

    let mut reader = HashingReader::new(file, file_size);

    let mut magic = [0u8; 4];
    reader.read_exact_bytes(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err("invalid GGUF magic header".into());
    }

    let version = reader.read_u32()?;
    if version != 2 && version != 3 {
        return Err(format!(
            "unsupported GGUF version {version}; expected 2 or 3"
        ));
    }

    let tensor_count_u64 = reader.read_u64()?;
    if tensor_count_u64 > MAX_GGUF_TENSORS as u64 {
        return Err(format!(
            "GGUF tensor_count exceeds maximum of {MAX_GGUF_TENSORS}"
        ));
    }
    let tensor_count = tensor_count_u64 as usize;

    let kv_count_u64 = reader.read_u64()?;
    if kv_count_u64 > MAX_GGUF_METADATA_KV as u64 {
        return Err(format!(
            "GGUF metadata_kv_count exceeds maximum of {MAX_GGUF_METADATA_KV}"
        ));
    }
    let kv_count = kv_count_u64 as usize;

    // Parse bounded metadata KVs, retaining ONLY allowlisted structural keys.
    let mut architecture: Option<String> = None;
    let mut tokenizer_model: Option<String> = None;
    let mut file_type: Option<Value> = None;
    let mut quant_version: Option<Value> = None;
    let mut alignment: u64 = DEFAULT_GGUF_ALIGNMENT;
    let mut arch_numeric_candidates: BTreeMap<String, Value> = BTreeMap::new();

    for _ in 0..kv_count {
        if reader.pos > MAX_GGUF_HEADER_BYTES {
            return Err("GGUF header exceeds maximum allowed size".into());
        }
        let key = reader.read_string_bounded(MAX_GGUF_KEY_BYTES, "metadata key")?;
        let val_type = reader.read_u32()?;

        match key.as_str() {
            "general.architecture" => {
                if val_type == 8 {
                    let s = reader.read_string_bounded(128, "architecture string")?;
                    let clean = sanitize_identifier(&s, 64);
                    if !clean.is_empty() {
                        architecture = Some(clean);
                    }
                } else {
                    reader.skip_value(val_type, 0)?;
                }
            }
            "tokenizer.ggml.model" => {
                if val_type == 8 {
                    let s = reader.read_string_bounded(128, "tokenizer model string")?;
                    let clean = sanitize_identifier(&s, 64);
                    if !clean.is_empty() {
                        tokenizer_model = Some(clean);
                    }
                } else {
                    reader.skip_value(val_type, 0)?;
                }
            }
            "general.file_type" => {
                if let Some(v) = read_gguf_numeric(&mut reader, val_type)? {
                    file_type = Some(v);
                }
            }
            "general.quantization_version" => {
                if let Some(v) = read_gguf_numeric(&mut reader, val_type)? {
                    quant_version = Some(v);
                }
            }
            "general.alignment" => {
                if let Some(v) = read_gguf_numeric(&mut reader, val_type)?
                    && let Some(a) = v.as_u64()
                {
                    if a == 0 || !a.is_power_of_two() || a > MAX_GGUF_ALIGNMENT {
                        return Err("invalid GGUF general.alignment value".into());
                    }
                    alignment = a;
                }
            }
            _ if is_arch_candidate_key(&key) => {
                if let Some(v) = read_gguf_numeric(&mut reader, val_type)?
                    && arch_numeric_candidates.len() < 128
                {
                    arch_numeric_candidates.insert(key, v);
                }
            }
            _ => {
                reader.skip_value(val_type, 0)?;
            }
        }
    }

    // Build safe model_summary containing only allowlisted structural keys matching resolved arch.
    let mut model_summary = Map::new();
    if let Some(ref arch) = architecture {
        model_summary.insert("general.architecture".into(), json!(arch));
        for suffix in GGUF_ARCH_SUFFIXES {
            let full_key = format!("{arch}.{suffix}");
            if let Some(val) = arch_numeric_candidates.get(&full_key) {
                model_summary.insert(full_key, val.clone());
            }
        }
    }
    if let Some(v) = file_type {
        model_summary.insert("general.file_type".into(), v);
    }
    if let Some(v) = quant_version {
        model_summary.insert("general.quantization_version".into(), v);
    }
    if let Some(ref tm) = tokenizer_model {
        model_summary.insert("tokenizer.ggml.model".into(), json!(tm));
    }
    model_summary.insert("general.alignment".into(), json!(alignment));

    // Parse tensor info table.
    struct PendingTensor {
        name: String,
        shape: Vec<u64>,
        dtype: &'static str,
        elements: u64,
        bytes: u64,
        offset: u64,
    }
    let mut pending: Vec<PendingTensor> = Vec::with_capacity(tensor_count.min(4_096));
    let mut seen_names: HashSet<String> = HashSet::with_capacity(tensor_count.min(4_096));

    for _ in 0..tensor_count {
        if reader.pos > MAX_GGUF_HEADER_BYTES {
            return Err("GGUF header exceeds maximum allowed size".into());
        }
        let name = reader.read_string_bounded(MAX_GGUF_TENSOR_NAME_BYTES, "tensor name")?;
        if name.is_empty() {
            return Err("GGUF tensor name must not be empty".into());
        }
        if !seen_names.insert(name.clone()) {
            return Err("duplicate tensor name in GGUF tensor table".into());
        }
        let n_dims = reader.read_u32()?;
        if n_dims > MAX_GGUF_DIMS {
            return Err(format!(
                "GGUF tensor rank {n_dims} exceeds maximum of {MAX_GGUF_DIMS}"
            ));
        }
        let mut shape = Vec::with_capacity(n_dims as usize);
        let mut elements: u64 = if n_dims == 0 { 0 } else { 1 };
        for _ in 0..n_dims {
            let dim = reader.read_u64()?;
            shape.push(dim);
            elements = elements
                .checked_mul(dim)
                .ok_or("GGUF tensor element count overflow")?;
        }
        let type_code = reader.read_u32()?;
        let info = ggml_type_info(type_code)?;
        let offset = reader.read_u64()?;

        let bytes = if elements == 0 {
            0
        } else if info.block_size == 1 {
            elements
                .checked_mul(info.type_size)
                .ok_or("GGUF tensor byte size overflow")?
        } else {
            let blocks = elements.div_ceil(info.block_size);
            blocks
                .checked_mul(info.type_size)
                .ok_or("GGUF tensor byte size overflow")?
        };

        pending.push(PendingTensor {
            name,
            shape,
            dtype: info.name,
            elements,
            bytes,
            offset,
        });
    }
    drop(seen_names);

    let header_bytes = reader.pos;
    let data_start = ceil_align(header_bytes, alignment)?;
    if data_start > file_size {
        return Err("GGUF aligned data section starts past end of file".into());
    }
    let padding_bytes = data_start - header_bytes;
    let data_bytes = file_size - data_start;

    let mut total_elements: u64 = 0;
    let mut all_tensors_aligned = true;
    let mut dtype_stats: BTreeMap<&'static str, GgufDist> = BTreeMap::new();
    let mut layer_groups_map: BTreeMap<String, GgufGroup> = BTreeMap::new();
    let mut layer_groups_capped = false;
    let mut largest_tensors: Vec<GgufTensorRecord> = Vec::new();

    for t in pending {
        let end = t
            .offset
            .checked_add(t.bytes)
            .ok_or("GGUF tensor data offset overflow")?;
        if end > data_bytes {
            return Err("GGUF tensor data extends beyond end of file".into());
        }
        if t.offset % alignment != 0 {
            all_tensors_aligned = false;
        }
        total_elements = total_elements
            .checked_add(t.elements)
            .ok_or("GGUF total element count overflow")?;

        let dist = dtype_stats.entry(t.dtype).or_default();
        dist.tensors += 1;
        dist.elements = dist
            .elements
            .checked_add(t.elements)
            .ok_or("dtype element count overflow")?;
        dist.bytes = dist
            .bytes
            .checked_add(t.bytes)
            .ok_or("dtype byte count overflow")?;

        let prefix = extract_layer_prefix(&t.name);
        if let Some(g) = layer_groups_map.get_mut(&prefix) {
            g.tensors += 1;
            g.elements = g
                .elements
                .checked_add(t.elements)
                .ok_or("layer group element count overflow")?;
            g.bytes = g
                .bytes
                .checked_add(t.bytes)
                .ok_or("layer group byte count overflow")?;
            g.dtypes.insert(t.dtype);
        } else if layer_groups_map.len() < MAX_TRACKED_GROUPS {
            let mut g = GgufGroup {
                tensors: 1,
                elements: t.elements,
                bytes: t.bytes,
                dtypes: BTreeSet::new(),
            };
            g.dtypes.insert(t.dtype);
            layer_groups_map.insert(prefix.clone(), g);
        } else {
            layer_groups_capped = true;
        }

        let display_name = sanitize_display(&t.name, MAX_DISPLAY_NAME_CHARS);
        let should_push = largest_tensors.len() < MAX_REPORTED_TENSORS
            || largest_tensors.last().is_some_and(|last| {
                t.bytes > last.bytes || (t.bytes == last.bytes && display_name < last.name)
            });
        if should_push {
            if largest_tensors.len() == MAX_REPORTED_TENSORS {
                largest_tensors.pop();
            }
            largest_tensors.push(GgufTensorRecord {
                name: display_name,
                layer_prefix: prefix,
                dtype: t.dtype,
                shape: t.shape,
                elements: t.elements,
                bytes: t.bytes,
                offset: t.offset,
            });
            largest_tensors.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));
        }
    }

    // Stream remaining bytes (padding + tensor data) to compute whole-file SHA-256.
    let sha256 = reader.stream_to_eof_sha256()?;

    let mut dtype_distribution = Map::new();
    for (dtype, d) in dtype_stats {
        dtype_distribution.insert(
            dtype.to_string(),
            json!({
                "tensors": d.tensors,
                "elements": d.elements,
                "bytes": d.bytes,
                "byte_share": byte_share(d.bytes, data_bytes),
            }),
        );
    }

    let mut groups_vec: Vec<(String, GgufGroup)> = layer_groups_map.into_iter().collect();
    groups_vec.sort_by(|a, b| b.1.bytes.cmp(&a.1.bytes).then_with(|| a.0.cmp(&b.0)));
    let layer_groups_truncated = groups_vec.len() > MAX_REPORTED_GROUPS || layer_groups_capped;
    groups_vec.truncate(MAX_REPORTED_GROUPS);
    let layer_groups: Vec<Value> = groups_vec
        .into_iter()
        .map(|(prefix, g)| {
            let dtypes: Vec<&str> = g.dtypes.into_iter().collect();
            json!({
                "prefix": prefix,
                "tensors": g.tensors,
                "elements": g.elements,
                "bytes": g.bytes,
                "dtypes": dtypes,
            })
        })
        .collect();

    let largest_json: Vec<Value> = largest_tensors
        .into_iter()
        .map(|t| {
            json!({
                "name": t.name,
                "layer_prefix": t.layer_prefix,
                "dtype": t.dtype,
                "shape": t.shape,
                "elements": t.elements,
                "bytes": t.bytes,
                "offset": t.offset,
            })
        })
        .collect();

    Ok(json!({
        "format": "gguf",
        "schema_version": 1,
        "version": version,
        "file_bytes": file_size,
        "header_bytes": header_bytes,
        "data_bytes": data_bytes,
        "sha256": sha256,
        "metadata_kv_count": kv_count,
        "architecture": architecture,
        "model_summary": model_summary,
        "tensor_count": tensor_count,
        "total_elements": total_elements,
        "dtype_distribution": dtype_distribution,
        "layer_groups_truncated": layer_groups_truncated,
        "layer_groups": layer_groups,
        "largest_tensors": largest_json,
        "header_alignment": {
            "alignment": alignment,
            "data_start": data_start,
            "padding_bytes": padding_bytes,
            "all_tensors_aligned": all_tensors_aligned,
        },
        "limits": {
            "max_file_bytes": MAX_GGUF_FILE_BYTES,
            "max_header_bytes": MAX_GGUF_HEADER_BYTES,
            "max_tensors": MAX_GGUF_TENSORS,
            "max_metadata_kv": MAX_GGUF_METADATA_KV,
            "max_string_bytes": MAX_GGUF_STRING_BYTES,
            "max_array_items": MAX_GGUF_ARRAY_ITEMS,
            "max_dims": MAX_GGUF_DIMS,
            "max_key_bytes": MAX_GGUF_KEY_BYTES,
            "max_reported_groups": MAX_REPORTED_GROUPS,
            "max_reported_tensors": MAX_REPORTED_TENSORS,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(tag: &str, bytes: &[u8]) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "neuralforge_gguf_test_{}_{}_{}.gguf",
                std::process::id(),
                id,
                tag
            ));
            std::fs::write(&path, bytes).expect("write test fixture");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        push_gguf_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(buf, v);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        push_gguf_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
        push_gguf_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_kv_bool(buf: &mut Vec<u8>, k: &str, v: bool) {
        push_gguf_str(buf, k);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(v));
    }

    fn push_kv_str_array(buf: &mut Vec<u8>, k: &str, items: &[&str]) {
        push_gguf_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&8u32.to_le_bytes()); // elem_type = STRING
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for s in items {
            push_gguf_str(buf, s);
        }
    }

    fn push_tensor_info(buf: &mut Vec<u8>, name: &str, dims: &[u64], ggml_type: u32, offset: u64) {
        push_gguf_str(buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ggml_type.to_le_bytes());
        buf.extend_from_slice(&offset.to_le_bytes());
    }

    fn expected_sha256(bytes: &[u8]) -> String {
        let mut hex = String::with_capacity(64);
        for b in Sha256::digest(bytes) {
            write!(&mut hex, "{b:02x}").unwrap();
        }
        hex
    }

    fn build_valid_gguf_v3() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&2u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&8u64.to_le_bytes()); // metadata_kv_count

        push_kv_str(&mut buf, "general.architecture", "llama");
        push_kv_u32(&mut buf, "general.file_type", 15);
        push_kv_u32(&mut buf, "llama.block_count", 32);
        push_kv_u32(&mut buf, "llama.context_length", 8192);
        push_kv_f32(&mut buf, "llama.attention.layer_norm_rms_epsilon", 1e-5);
        push_kv_bool(&mut buf, "general.secret_flag", true);
        push_kv_str(&mut buf, "general.description", "DO_NOT_LEAK_SECRET_DESC");
        push_kv_str_array(
            &mut buf,
            "tokenizer.ggml.tokens",
            &["SECRET_TOK_1", "SECRET_TOK_2"],
        );

        // Tensor 0: F16 [4, 2] = 8 elems = 16 bytes @ offset 0
        push_tensor_info(&mut buf, "blk.0.attn_norm.weight", &[4, 2], 1, 0);
        // Tensor 1: Q4_0 [32] = 32 elems = 18 bytes @ offset 32 (aligned to 32)
        push_tensor_info(&mut buf, "blk.0.attn_q.weight", &[32], 2, 32);

        // Align to 32 bytes.
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        // Data section: 32 + 32 = 64 bytes (covers offset 0..16 and 32..50).
        buf.resize(buf.len() + 64, 0xAB);
        buf
    }

    #[test]
    fn vram_basic_and_fit() {
        let input = r#"{
            "params_b": 8.0,
            "quant": "Q4_K_M",
            "context_len": 8192,
            "batch_size": 1,
            "num_layers": 32,
            "hidden_size": 4096,
            "num_heads": 32,
            "num_kv_heads": 8,
            "kv_dtype": "fp16",
            "overhead_gb": 1.0,
            "vram_gb": 16.0
        }"#;
        let out = analyze("vram", input).expect("vram should succeed");
        assert_eq!(out["weights_gb"], 4.85);
        assert_eq!(out["fits_vram"], true);
        assert!(out["max_context_estimate"].as_u64().unwrap() > 8192);
        assert_eq!(out["min_recommended_gpu"], "8 GB");
        assert_eq!(
            out["note"],
            "Estimates exclude framework-specific allocator fragmentation."
        );
    }

    #[test]
    fn vram_rejects_bad_quant_and_nan() {
        assert!(analyze("vram", r#"{"params_b":8.0,"quant":"Q99"}"#).is_err());
        assert!(analyze("vram", r#"{"params_b":0}"#).is_err());
        assert!(
            analyze(
                "vram",
                r#"{"params_b":8.0,"num_heads":8,"num_kv_heads":16}"#
            )
            .is_err()
        );
    }

    #[test]
    fn lora_estimate_and_rank_sweep() {
        let input = r#"{
            "params_b": 8.0,
            "rank": 16,
            "alpha": 32,
            "num_layers": 32,
            "hidden_size": 4096,
            "target_modules": ["q","k","v","o","gate","up","down"],
            "base_dtype": "4bit",
            "optimizer": "adamw",
            "gradient_checkpointing": true,
            "batch_size": 1,
            "seq_len": 2048,
            "intermediate_size": 14336
        }"#;
        let out = analyze("lora", input).expect("lora should succeed");
        assert_eq!(out["scaling_factor"], 2.0);
        assert_eq!(out["rank_sweep"].as_array().unwrap().len(), 6);
        assert!(out["trainable_params"].as_u64().unwrap() > 0);
        assert!(
            out["total_training_gb"].as_f64().unwrap() > out["base_weights_gb"].as_f64().unwrap()
        );
    }

    #[test]
    fn scaling_chinchilla_and_gpu_hours() {
        let input = r#"{
            "params_b": 7.0,
            "tokens_b": 140.0,
            "gpu_count": 8,
            "gpu_tflops": 989.0,
            "mfu": 0.4
        }"#;
        let out = analyze("scaling", input).expect("scaling should succeed");
        assert_eq!(out["training_regime"], "near-chinchilla");
        assert_eq!(out["chinchilla_optimal_tokens_b"], 140.0);
        assert_eq!(out["chinchilla_optimal_params_b"], 7.0);
        assert_eq!(out["tokens_per_param"], 20.0);
        assert!(out["estimated_gpu_hours"].as_f64().unwrap() > 0.0);
        assert!(out["estimated_days"].as_f64().unwrap() > 0.0);

        let over = analyze("scaling", r#"{"params_b":8.0,"tokens_b":15000.0}"#).unwrap();
        assert_eq!(over["training_regime"], "overtrained");
        let under = analyze("scaling", r#"{"params_b":70.0,"tokens_b":100.0}"#).unwrap();
        assert_eq!(under["training_regime"], "undertrained");
    }

    #[test]
    fn quant_compare_table() {
        let input = r#"{
            "params_b": 8.0,
            "memory_bandwidth_gbps": 1008.0,
            "context_len": 4096,
            "vram_gb": 24.0
        }"#;
        let out = analyze("quant-compare", input).expect("quant-compare should succeed");
        let rows = out["comparisons"].as_array().unwrap();
        assert_eq!(rows.len(), 10);
        assert_eq!(rows[0]["quant"], "F32");
        assert_eq!(rows[0]["fits_vram"], false);
        let q4 = rows.iter().find(|r| r["quant"] == "Q4_K_M").unwrap();
        assert_eq!(q4["fits_vram"], true);
        assert_eq!(q4["relative_quality_tier"], "balanced");
        assert!(q4["theoretical_max_tok_s"].as_f64().unwrap() > 200.0);
    }

    #[test]
    fn hpo_jsonl_and_pareto_wrapper() {
        let jsonl = concat!(
            r#"{"trial_id":"t1","params":{"lr":0.001,"batch":32},"score":0.80,"duration_s":10.0,"state":"complete"}"#,
            "\n",
            r#"{"trial_id":"t2","params":{"lr":0.005,"batch":64},"score":0.90,"duration_s":11.0,"state":"complete"}"#,
            "\n",
            r#"{"trial_id":"t3","params":{"lr":0.01,"batch":128},"score":0.95,"duration_s":12.0,"state":"complete"}"#,
            "\n",
            r#"{"trial_id":"t4","params":{"lr":0.1,"batch":256},"score":null,"duration_s":2.0,"state":"failed"}"#,
            "\n",
        );
        let out = analyze("hpo", jsonl).expect("hpo jsonl should succeed");
        assert_eq!(out["trial_count"], 4);
        assert_eq!(out["completed"], 3);
        assert_eq!(out["failed"], 1);
        assert_eq!(out["best_trial"]["trial_id"], "t3");
        assert!(
            out["param_correlations"]["batch"]["pearson"]
                .as_f64()
                .unwrap()
                > 0.9
        );
        assert_eq!(out["top_quartile_ranges"]["batch"]["min"], 128.0);

        let wrapped = r#"{
            "direction": "maximize",
            "objectives": ["acc", "latency"],
            "objective_directions": ["maximize", "minimize"],
            "trials": [
                {"trial_id":"a","params":{"lr":0.01},"score":0.9,"values":{"acc":0.9,"latency":10},"state":"complete"},
                {"trial_id":"b","params":{"lr":0.02},"score":0.85,"values":{"acc":0.85,"latency":5},"state":"complete"},
                {"trial_id":"c","params":{"lr":0.03},"score":0.8,"values":{"acc":0.8,"latency":20},"state":"complete"}
            ]
        }"#;
        let mo = analyze("hpo", wrapped).expect("hpo wrapper should succeed");
        let pf = mo["pareto_frontier"].as_array().unwrap();
        assert_eq!(pf.len(), 2);
    }

    #[test]
    fn trace_metrics_orphans_cycles_and_privacy() {
        let jsonl = concat!(
            r#"{"trace_id":"tr1","span_id":"s1","parent_id":null,"name":"root","start_ms":0,"end_ms":200,"status":"ok","tokens":10,"model":"gpt-x","prompt":"SECRET_PROMPT_LEAK"}"#,
            "\n",
            r#"{"trace_id":"tr1","span_id":"s2","parent_id":"s1","name":"llm.call","start_ms":20,"end_ms":140,"status":"ok","tokens":42,"model":"gpt-x","content":"SECRET_CONTENT"}"#,
            "\n",
            r#"{"trace_id":"tr1","span_id":"s3","parent_id":"missing","name":"tool","start_ms":140,"end_ms":190,"status":"error","tokens":0,"model":"tool"}"#,
            "\n",
        );
        let out = analyze("trace", jsonl).expect("trace should succeed");
        assert_eq!(out["span_count"], 3);
        assert_eq!(out["trace_count"], 1);
        assert_eq!(out["error_count"], 1);
        assert_eq!(out["total_tokens"], 52);
        assert_eq!(out["orphan_parent_count"], 1);
        assert_eq!(out["cycle_detected"], false);
        let rendered = out.to_string();
        assert!(!rendered.contains("SECRET_PROMPT_LEAK"));
        assert!(!rendered.contains("SECRET_CONTENT"));

        let cyclic = concat!(
            r#"{"trace_id":"c1","span_id":"a","parent_id":"b","name":"n","start_ms":0,"end_ms":10,"status":"ok"}"#,
            "\n",
            r#"{"trace_id":"c1","span_id":"b","parent_id":"a","name":"n","start_ms":0,"end_ms":10,"status":"ok"}"#,
            "\n",
        );
        let cout = analyze("trace", cyclic).expect("cyclic trace should succeed");
        assert_eq!(cout["cycle_detected"], true);
    }

    #[test]
    fn gguf_v3_valid_and_metadata_privacy() {
        let raw = build_valid_gguf_v3();
        let file = TempFile::new("valid_v3", &raw);
        let report = inspect_gguf(file.path()).expect("valid gguf v3 should inspect");

        assert_eq!(report["format"], "gguf");
        assert_eq!(report["schema_version"], 1);
        assert_eq!(report["version"], 3);
        assert_eq!(report["file_bytes"], raw.len() as u64);
        assert_eq!(report["sha256"], expected_sha256(&raw));
        assert_eq!(report["metadata_kv_count"], 8);
        assert_eq!(report["architecture"], "llama");
        assert_eq!(report["model_summary"]["llama.block_count"], 32);
        assert_eq!(report["model_summary"]["llama.context_length"], 8192);
        assert_eq!(report["tensor_count"], 2);
        assert_eq!(report["total_elements"], 40);
        assert_eq!(report["dtype_distribution"]["F16"]["bytes"], 16);
        assert_eq!(report["dtype_distribution"]["Q4_0"]["bytes"], 18);
        assert_eq!(report["header_alignment"]["all_tensors_aligned"], true);

        let rendered = report.to_string();
        assert!(!rendered.contains("DO_NOT_LEAK_SECRET_DESC"));
        assert!(!rendered.contains("SECRET_TOK_1"));
    }

    #[test]
    fn gguf_corrupt_cases_and_no_path_leak() {
        let bad_magic = TempFile::new(
            "bad_magic",
            b"GGXX\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        );
        assert!(inspect_gguf(bad_magic.path()).is_err());

        let bad_ver = TempFile::new(
            "bad_ver",
            b"GGUF\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        );
        assert!(inspect_gguf(bad_ver.path()).is_err());

        let mut oob = build_valid_gguf_v3();
        oob.truncate(oob.len() - 40); // tensor 1 extends beyond EOF
        let oob_file = TempFile::new("oob", &oob);
        assert!(inspect_gguf(oob_file.path()).is_err());

        let missing = std::env::temp_dir().join("neuralforge_definitely_missing_secret_name.gguf");
        let err = inspect_gguf(&missing).unwrap_err();
        assert!(!err.contains("definitely_missing_secret_name"));
    }
}
