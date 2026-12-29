use crate::config::home;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const MAX_MODEL_NAME_LEN: usize = 128;
const MAX_GGUF_FILE_BYTES: u64 = 1024 * 1024 * 1024 * 1024; // 1 TiB
const MAX_GGUF_RUNTIME_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB
const MAX_GGUF_TENSORS: usize = 100_000;
const MAX_GGUF_METADATA_KV: usize = 20_000;
const MAX_GGUF_HEADER_BYTES: u64 = 256 * 1024 * 1024; // 256 MiB
const MAX_GGUF_STRING_BYTES: u64 = 16 * 1024 * 1024; // 16 MiB
const MAX_GGUF_ARRAY_ITEMS: u64 = 16 * 1024 * 1024;
const MAX_GGUF_ARRAY_DEPTH: usize = 8;
const MAX_GGUF_KEY_BYTES: usize = 1_024;
const MAX_GGUF_TENSOR_NAME_BYTES: usize = 1_024;
const MAX_GGUF_DIMS: u32 = 8;
const MAX_GGUF_ALIGNMENT: u64 = 65_536;
const DEFAULT_GGUF_ALIGNMENT: u64 = 32;
const MAX_CONTEXT_LEN: usize = 4_096;
const MAX_GENERATION_TOKENS: usize = 4_096;
const MAX_CHECKPOINT_BYTES: u64 = 64 * 1024 * 1024;
const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;
const HASH_BUF_SIZE: usize = 64 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ChatMsg {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct InferParams {
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub repeat_penalty: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub seed: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct InferResult {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_ms: f64,
    pub done_reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ModelEntry {
    pub name: String,
    pub kind: String,
    pub architecture: String,
    pub quant: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub created_at: String,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub parameters: InferParams,
    #[serde(default)]
    pub source_path: Option<String>,
    #[serde(default)]
    pub checkpoint_file: Option<String>,
}

// ---------------------------------------------------------------------------
// Name Validation, Paths, Timestamps, Hashing
// ---------------------------------------------------------------------------

fn validate_model_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > MAX_MODEL_NAME_LEN {
        return Err(format!(
            "model name must be 1..={MAX_MODEL_NAME_LEN} characters"
        ));
    }
    if name.contains("..") || name.contains('/') || name.contains('\\') {
        return Err("model name must not contain '..', '/', or '\\'".into());
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
    {
        return Err("model name may only contain [a-zA-Z0-9._:-]".into());
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        write!(&mut hex, "{b:02x}").unwrap();
    }
    hex
}

fn models_root() -> PathBuf {
    home().join("models")
}

fn manifest_path_in(models_dir: &Path, name: &str) -> PathBuf {
    models_dir.join(format!("{}.json", sha256_hex(name.as_bytes())))
}

fn checkpoints_dir_in(models_dir: &Path) -> PathBuf {
    models_dir.join("checkpoints")
}

fn blobs_dir_in(models_dir: &Path) -> PathBuf {
    models_dir.join("blobs")
}

fn now_rfc3339() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format_unix_rfc3339(secs)
}

fn format_unix_rfc3339(epoch_secs: u64) -> String {
    let days = (epoch_secs / 86_400) as i64;
    let rem = epoch_secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;

    // Howard Hinnant's civil-from-days algorithm in UTC.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

fn atomic_write_bytes(dest: &Path, bytes: &[u8]) -> Result<(), String> {
    let Some(parent) = dest.parent() else {
        return Err("invalid destination path".into());
    };
    fs::create_dir_all(parent)
        .map_err(|e| format!("cannot create storage dir ({:?})", e.kind()))?;
    let tmp = parent.join(format!(".tmp-{}", rand::random::<u64>()));
    fs::write(&tmp, bytes)
        .and_then(|_| fs::rename(&tmp, dest))
        .map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("cannot persist model file ({:?})", e.kind())
        })
}

fn canonical_path_string(path: &Path) -> Result<String, String> {
    let canon = fs::canonicalize(path)
        .map_err(|e| format!("cannot resolve model file path ({:?})", e.kind()))?;
    let raw = canon.to_string_lossy().into_owned();
    #[cfg(windows)]
    {
        if let Some(stripped) = raw.strip_prefix(r"\\?\")
            && !stripped.starts_with(r"UNC\")
        {
            return Ok(stripped.to_string());
        }
    }
    Ok(raw)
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

fn merge_params(override_p: &InferParams, base: &InferParams) -> InferParams {
    InferParams {
        temperature: override_p.temperature.or(base.temperature),
        top_k: override_p.top_k.or(base.top_k),
        top_p: override_p.top_p.or(base.top_p),
        repeat_penalty: override_p.repeat_penalty.or(base.repeat_penalty),
        max_tokens: override_p.max_tokens.or(base.max_tokens),
        seed: override_p.seed.or(base.seed),
    }
}

fn format_parameters_text(p: &InferParams) -> String {
    let mut lines = Vec::new();
    if let Some(t) = p.temperature
        && t.is_finite()
    {
        lines.push(format!("temperature {t}"));
    }
    if let Some(k) = p.top_k {
        lines.push(format!("top_k {k}"));
    }
    if let Some(tp) = p.top_p
        && tp.is_finite()
    {
        lines.push(format!("top_p {tp}"));
    }
    if let Some(rp) = p.repeat_penalty
        && rp.is_finite()
    {
        lines.push(format!("repeat_penalty {rp}"));
    }
    if let Some(mt) = p.max_tokens {
        lines.push(format!("num_predict {mt}"));
    }
    if let Some(s) = p.seed {
        lines.push(format!("seed {s}"));
    }
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// Public Registry API (+ *_in helpers for isolated testing)
// ---------------------------------------------------------------------------

pub fn list_models() -> Result<Vec<ModelEntry>, String> {
    list_models_in(&models_root())
}

fn list_models_in(models_dir: &Path) -> Result<Vec<ModelEntry>, String> {
    if !models_dir
        .try_exists()
        .map_err(|e| format!("cannot inspect models directory ({:?})", e.kind()))?
    {
        return Ok(vec![]);
    }
    let meta = fs::symlink_metadata(models_dir)
        .map_err(|e| format!("cannot inspect models directory ({:?})", e.kind()))?;
    if !meta.is_dir() {
        return Err("models storage path is not a directory".into());
    }

    let entries_dir = fs::read_dir(models_dir)
        .map_err(|e| format!("cannot list models directory ({:?})", e.kind()))?;
    let mut out = Vec::new();
    for item in entries_dir {
        let Ok(dir_entry) = item else { continue };
        let path = dir_entry.path();
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if fname.starts_with('.') || !fname.ends_with(".json") {
            continue;
        }
        let Ok(fmeta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !fmeta.is_file() || fmeta.len() > MAX_MANIFEST_BYTES {
            continue;
        }
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        if let Ok(entry) = serde_json::from_slice::<ModelEntry>(&bytes)
            && validate_model_name(&entry.name).is_ok()
        {
            out.push(entry);
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

pub fn get_model(name: &str) -> Result<ModelEntry, String> {
    get_model_in(&models_root(), name)
}

fn get_model_in(models_dir: &Path, name: &str) -> Result<ModelEntry, String> {
    validate_model_name(name)?;
    let path = manifest_path_in(models_dir, name);
    if !path
        .try_exists()
        .map_err(|e| format!("cannot check model manifest ({:?})", e.kind()))?
    {
        return Err(format!("model '{name}' not found"));
    }
    let meta = fs::symlink_metadata(&path)
        .map_err(|e| format!("cannot read model manifest ({:?})", e.kind()))?;
    if !meta.is_file() || meta.len() > MAX_MANIFEST_BYTES {
        return Err(format!("model '{name}' manifest is invalid"));
    }
    let bytes =
        fs::read(&path).map_err(|e| format!("cannot read model manifest ({:?})", e.kind()))?;
    let entry: ModelEntry = serde_json::from_slice(&bytes)
        .map_err(|_| format!("model '{name}' manifest is corrupt"))?;
    if entry.name != name {
        return Err(format!("model '{name}' manifest name mismatch"));
    }
    Ok(entry)
}

pub fn show_model(name: &str) -> Result<Value, String> {
    show_model_in(&models_root(), name)
}

fn show_model_in(models_dir: &Path, name: &str) -> Result<Value, String> {
    let entry = get_model_in(models_dir, name)?;
    let params_str = format_parameters_text(&entry.parameters);

    let from_ref = if entry.kind == "gguf" {
        entry
            .source_path
            .as_deref()
            .and_then(|p| Path::new(p).file_name())
            .and_then(|n| n.to_str())
            .unwrap_or(&entry.name)
            .to_string()
    } else {
        entry.name.clone()
    };

    let mut modelfile_lines = vec![format!("FROM {from_ref}")];
    if let Some(ref sys) = entry.system_prompt
        && !sys.is_empty()
    {
        modelfile_lines.push(format!("SYSTEM \"\"\"{sys}\"\"\""));
    }
    for line in params_str.lines() {
        modelfile_lines.push(format!("PARAMETER {line}"));
    }
    let modelfile = modelfile_lines.join("\n");

    let mut model_info = Map::new();
    model_info.insert("general.architecture".into(), json!(entry.architecture));
    model_info.insert("general.quantization".into(), json!(entry.quant));
    model_info.insert("general.size_bytes".into(), json!(entry.size_bytes));
    model_info.insert("general.sha256".into(), json!(entry.sha256));

    if entry.kind == "gguf"
        && let Some(ref sp) = entry.source_path
        && let Ok(parsed) = parse_gguf_header_summary(Path::new(sp))
    {
        for (k, v) in parsed.summary {
            model_info.insert(k, v);
        }
    } else if entry.kind == "tinygpt"
        && let Some(ref cf) = entry.checkpoint_file
        && let Ok(ckpt) = read_checkpoint_file(Path::new(cf))
    {
        if let Some(cfg) = ckpt.get("config") {
            model_info.insert("tinygpt.config".into(), cfg.clone());
        }
        if let Some(vocab) = ckpt.get("vocab").and_then(Value::as_array) {
            model_info.insert("tinygpt.vocab_size".into(), json!(vocab.len()));
        }
    }

    let details = json!({
        "parent_model": "",
        "format": entry.kind,
        "family": entry.architecture,
        "families": [entry.architecture],
        "parameter_size": Value::Null,
        "quantization_level": entry.quant,
    });

    Ok(json!({
        "modelfile": modelfile,
        "parameters": params_str,
        "details": details,
        "model_info": model_info,
        "entry": entry,
    }))
}

pub fn import_gguf(path: &Path, name: &str, system: Option<String>) -> Result<ModelEntry, String> {
    import_gguf_in(&models_root(), path, name, system)
}

fn import_gguf_in(
    models_dir: &Path,
    path: &Path,
    name: &str,
    system: Option<String>,
) -> Result<ModelEntry, String> {
    validate_model_name(name)?;
    let parsed = parse_gguf_and_hash(path)?;
    let canonical = canonical_path_string(path)?;
    let entry = ModelEntry {
        name: name.to_string(),
        kind: "gguf".to_string(),
        architecture: parsed.architecture,
        quant: parsed.quant,
        size_bytes: parsed.file_bytes,
        sha256: parsed.sha256,
        created_at: now_rfc3339(),
        system_prompt: system.filter(|s| !s.is_empty()),
        parameters: InferParams::default(),
        source_path: Some(canonical),
        checkpoint_file: None,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&entry).map_err(|e| e.to_string())?;
    atomic_write_bytes(&manifest_path_in(models_dir, name), &manifest_bytes)?;
    Ok(entry)
}

pub fn register_tinygpt(
    name: &str,
    checkpoint: &Value,
    system: Option<String>,
) -> Result<ModelEntry, String> {
    register_tinygpt_in(&models_root(), name, checkpoint, system)
}

fn register_tinygpt_in(
    models_dir: &Path,
    name: &str,
    checkpoint: &Value,
    system: Option<String>,
) -> Result<ModelEntry, String> {
    validate_model_name(name)?;
    let fmt = checkpoint.get("format").and_then(Value::as_str);
    if fmt != Some("neuralforge-tinygpt-v1") {
        return Err("invalid TinyGPT checkpoint: expected format 'neuralforge-tinygpt-v1'".into());
    }
    if checkpoint.get("config").is_none() || checkpoint.get("weights").is_none() {
        return Err("invalid TinyGPT checkpoint: missing config or weights".into());
    }

    let ckpt_bytes = serde_json::to_vec(checkpoint).map_err(|e| e.to_string())?;
    if ckpt_bytes.len() as u64 > MAX_CHECKPOINT_BYTES {
        return Err("TinyGPT checkpoint exceeds maximum size".into());
    }
    let sha256 = sha256_hex(&ckpt_bytes);
    let size_bytes = ckpt_bytes.len() as u64;

    let ckpt_path = checkpoints_dir_in(models_dir).join(format!("{sha256}.json"));
    atomic_write_bytes(&ckpt_path, &ckpt_bytes)?;
    let ckpt_path_str = canonical_path_string(&ckpt_path)?;

    let entry = ModelEntry {
        name: name.to_string(),
        kind: "tinygpt".to_string(),
        architecture: "tinygpt".to_string(),
        quant: "F32".to_string(),
        size_bytes,
        sha256,
        created_at: now_rfc3339(),
        system_prompt: system.filter(|s| !s.is_empty()),
        parameters: InferParams::default(),
        source_path: None,
        checkpoint_file: Some(ckpt_path_str),
    };
    let manifest_bytes = serde_json::to_vec_pretty(&entry).map_err(|e| e.to_string())?;
    atomic_write_bytes(&manifest_path_in(models_dir, name), &manifest_bytes)?;
    Ok(entry)
}

pub fn create_alias(
    name: &str,
    from: &str,
    system: Option<String>,
    params: Option<InferParams>,
) -> Result<ModelEntry, String> {
    create_alias_in(&models_root(), name, from, system, params)
}

fn create_alias_in(
    models_dir: &Path,
    name: &str,
    from: &str,
    system: Option<String>,
    params: Option<InferParams>,
) -> Result<ModelEntry, String> {
    validate_model_name(name)?;
    let base = get_model_in(models_dir, from)?;
    let merged_system = match system {
        Some(s) if !s.is_empty() => Some(s),
        Some(_) => None,
        None => base.system_prompt,
    };
    let merged_params = match params {
        Some(ref p) => merge_params(p, &base.parameters),
        None => base.parameters,
    };
    let entry = ModelEntry {
        name: name.to_string(),
        kind: base.kind,
        architecture: base.architecture,
        quant: base.quant,
        size_bytes: base.size_bytes,
        sha256: base.sha256,
        created_at: now_rfc3339(),
        system_prompt: merged_system,
        parameters: merged_params,
        source_path: base.source_path,
        checkpoint_file: base.checkpoint_file,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&entry).map_err(|e| e.to_string())?;
    atomic_write_bytes(&manifest_path_in(models_dir, name), &manifest_bytes)?;
    Ok(entry)
}

pub fn delete_model(name: &str) -> Result<Value, String> {
    delete_model_in(&models_root(), name)
}

fn is_path_within_dir(file_path: &Path, dir: &Path) -> bool {
    let Ok(canon_file) = fs::canonicalize(file_path) else {
        return false;
    };
    let Ok(canon_dir) = fs::canonicalize(dir) else {
        return false;
    };
    canon_file.starts_with(&canon_dir)
}

fn delete_model_in(models_dir: &Path, name: &str) -> Result<Value, String> {
    let entry = get_model_in(models_dir, name)?;
    let mpath = manifest_path_in(models_dir, name);
    fs::remove_file(&mpath)
        .map_err(|e| format!("cannot delete model manifest ({:?})", e.kind()))?;

    let remaining = list_models_in(models_dir).unwrap_or_default();

    if let Some(ref cf) = entry.checkpoint_file {
        let still_referenced = remaining
            .iter()
            .any(|m| m.checkpoint_file.as_deref() == Some(cf.as_str()));
        if !still_referenced {
            let ckpt_path = Path::new(cf);
            if is_path_within_dir(ckpt_path, &checkpoints_dir_in(models_dir)) {
                let _ = fs::remove_file(ckpt_path);
            }
        }
    }

    if let Some(ref sp) = entry.source_path {
        let still_referenced = remaining
            .iter()
            .any(|m| m.source_path.as_deref() == Some(sp.as_str()));
        if !still_referenced {
            let blob_path = Path::new(sp);
            if is_path_within_dir(blob_path, &blobs_dir_in(models_dir)) {
                let _ = fs::remove_file(blob_path);
            }
        }
    }

    Ok(json!({ "deleted": true, "name": name }))
}

// ---------------------------------------------------------------------------
// Unified Inference & Embedding API
// ---------------------------------------------------------------------------

pub fn generate_stream(
    name: &str,
    prompt: &str,
    params: &InferParams,
    on_token: &mut dyn FnMut(&str) -> bool,
) -> Result<InferResult, String> {
    generate_stream_in(&models_root(), name, prompt, params, on_token)
}

fn generate_stream_in(
    models_dir: &Path,
    name: &str,
    prompt: &str,
    params: &InferParams,
    on_token: &mut dyn FnMut(&str) -> bool,
) -> Result<InferResult, String> {
    let entry = get_model_in(models_dir, name)?;
    let eff_params = merge_params(params, &entry.parameters);

    match entry.kind.as_str() {
        "gguf" => {
            let sp = entry
                .source_path
                .as_deref()
                .ok_or_else(|| "GGUF model entry missing source_path".to_string())?;
            let runner = GgufRunner::load(Path::new(sp))?;
            let eff_prompt = match entry.system_prompt {
                Some(ref sys) if !sys.is_empty() => format!("{sys}\n\n{prompt}"),
                _ => prompt.to_string(),
            };
            runner.generate_stream(&eff_prompt, &eff_params, on_token)
        }
        "tinygpt" => {
            let cf = entry
                .checkpoint_file
                .as_deref()
                .ok_or_else(|| "TinyGPT model entry missing checkpoint_file".to_string())?;
            let ckpt = read_checkpoint_file(Path::new(cf))?;
            let eff_prompt = match entry.system_prompt {
                Some(ref sys) if !sys.is_empty() => {
                    if prompt.is_empty() {
                        sys.clone()
                    } else {
                        format!("{sys}\n{prompt}")
                    }
                }
                _ => prompt.to_string(),
            };
            run_tinygpt_stream(&ckpt, &eff_prompt, &eff_params, on_token)
        }
        other => Err(format!("unsupported model kind '{other}'")),
    }
}

pub fn chat_stream(
    name: &str,
    messages: &[ChatMsg],
    params: &InferParams,
    on_token: &mut dyn FnMut(&str) -> bool,
) -> Result<InferResult, String> {
    chat_stream_in(&models_root(), name, messages, params, on_token)
}

fn chat_stream_in(
    models_dir: &Path,
    name: &str,
    messages: &[ChatMsg],
    params: &InferParams,
    on_token: &mut dyn FnMut(&str) -> bool,
) -> Result<InferResult, String> {
    let entry = get_model_in(models_dir, name)?;
    let eff_params = merge_params(params, &entry.parameters);

    match entry.kind.as_str() {
        "gguf" => {
            let sp = entry
                .source_path
                .as_deref()
                .ok_or_else(|| "GGUF model entry missing source_path".to_string())?;
            let runner = GgufRunner::load(Path::new(sp))?;
            runner.chat_stream(
                messages,
                entry.system_prompt.as_deref(),
                &eff_params,
                on_token,
            )
        }
        "tinygpt" => {
            let cf = entry
                .checkpoint_file
                .as_deref()
                .ok_or_else(|| "TinyGPT model entry missing checkpoint_file".to_string())?;
            let ckpt = read_checkpoint_file(Path::new(cf))?;
            let prompt = format_plain_chat(messages, entry.system_prompt.as_deref());
            run_tinygpt_stream(&ckpt, &prompt, &eff_params, on_token)
        }
        other => Err(format!("unsupported model kind '{other}'")),
    }
}

pub fn embed(name: &str, input: &str) -> Result<Vec<f32>, String> {
    embed_in(&models_root(), name, input)
}

fn embed_in(models_dir: &Path, name: &str, input: &str) -> Result<Vec<f32>, String> {
    let entry = get_model_in(models_dir, name)?;
    match entry.kind.as_str() {
        "gguf" => {
            let sp = entry
                .source_path
                .as_deref()
                .ok_or_else(|| "GGUF model entry missing source_path".to_string())?;
            let runner = GgufRunner::load(Path::new(sp))?;
            runner.embed(input)
        }
        "tinygpt" => {
            let cf = entry
                .checkpoint_file
                .as_deref()
                .ok_or_else(|| "TinyGPT model entry missing checkpoint_file".to_string())?;
            let ckpt = read_checkpoint_file(Path::new(cf))?;
            crate::trainer::embed_gpt(&ckpt, input)
        }
        other => Err(format!("unsupported model kind '{other}'")),
    }
}

fn read_checkpoint_file(path: &Path) -> Result<Value, String> {
    let file =
        File::open(path).map_err(|e| format!("cannot open checkpoint file ({:?})", e.kind()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("cannot read checkpoint metadata ({:?})", e.kind()))?;
    if !meta.is_file() || meta.len() > MAX_CHECKPOINT_BYTES {
        return Err("invalid or oversized checkpoint file".into());
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.take(MAX_CHECKPOINT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read checkpoint file ({:?})", e.kind()))?;
    serde_json::from_slice(&bytes).map_err(|_| "corrupt TinyGPT checkpoint JSON".into())
}

fn format_plain_chat(messages: &[ChatMsg], system_prompt: Option<&str>) -> String {
    let mut out = String::new();
    let has_system = messages
        .iter()
        .any(|m| m.role.eq_ignore_ascii_case("system"));
    if !has_system
        && let Some(sys) = system_prompt
        && !sys.is_empty()
    {
        out.push_str("System: ");
        out.push_str(sys);
        out.push('\n');
    }
    for msg in messages {
        let role = msg.role.trim();
        if role.eq_ignore_ascii_case("system") {
            out.push_str("System: ");
        } else if role.eq_ignore_ascii_case("assistant") {
            out.push_str("Assistant: ");
        } else {
            out.push_str("User: ");
        }
        out.push_str(&msg.content);
        out.push('\n');
    }
    out.push_str("Assistant:");
    out
}

fn run_tinygpt_stream(
    ckpt: &Value,
    prompt: &str,
    params: &InferParams,
    on_token: &mut dyn FnMut(&str) -> bool,
) -> Result<InferResult, String> {
    let started = Instant::now();
    let max_tokens = params
        .max_tokens
        .unwrap_or(128)
        .clamp(1, MAX_GENERATION_TOKENS);
    let temperature = params.temperature.unwrap_or(0.8);
    let top_k = params.top_k.unwrap_or(40);
    let seed = params.seed.unwrap_or_else(rand::random::<u64>);

    let mut completion_tokens = 0usize;
    let mut stopped_by_cb = false;
    let text = crate::trainer::generate_gpt_stream(
        ckpt,
        prompt,
        max_tokens,
        temperature,
        top_k,
        seed,
        &mut |piece| {
            completion_tokens += 1;
            let cont = on_token(piece);
            if !cont {
                stopped_by_cb = true;
            }
            cont
        },
    )?;

    let done_reason = if stopped_by_cb || completion_tokens < max_tokens {
        "stop".to_string()
    } else {
        "length".to_string()
    };

    Ok(InferResult {
        text,
        prompt_tokens: prompt.len(),
        completion_tokens,
        total_ms: started.elapsed().as_secs_f64() * 1000.0,
        done_reason,
    })
}

// ---------------------------------------------------------------------------
// GGUF Binary Parsing & GGML Type Metadata
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GgmlTypeInfo {
    code: u32,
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
        code,
        name,
        block_size,
        type_size,
    })
}

fn gguf_fixed_type_width(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn ceil_align(value: u64, align: u64) -> Result<u64, String> {
    if align == 0 {
        return Err("invalid zero GGUF alignment".into());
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

struct GgufReader {
    inner: File,
    hasher: Option<Sha256>,
    pos: u64,
    file_size: u64,
    scratch: Vec<u8>,
}

impl GgufReader {
    fn new(inner: File, file_size: u64, hash: bool) -> Self {
        Self {
            inner,
            hasher: hash.then(Sha256::new),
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
        if let Some(ref mut h) = self.hasher {
            h.update(dst);
        }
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
        if self.hasher.is_none() {
            self.inner
                .seek(SeekFrom::Current(
                    i64::try_from(count).map_err(|_| "seek overflow")?,
                ))
                .map_err(|e| format!("failed to seek GGUF file ({:?})", e.kind()))?;
            self.pos = end_pos;
            return Ok(());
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
            if let Some(ref mut h) = self.hasher {
                h.update(&self.scratch[..chunk]);
            }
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

    fn read_scalar_as_u64(&mut self, ty: u32) -> Result<Option<u64>, String> {
        match ty {
            0 => Ok(Some(u64::from(self.read_u8()?))),
            1 => Ok(u64::try_from(self.read_i8()?).ok()),
            2 => Ok(Some(u64::from(self.read_u16()?))),
            3 => Ok(u64::try_from(self.read_i16()?).ok()),
            4 => Ok(Some(u64::from(self.read_u32()?))),
            5 => Ok(u64::try_from(self.read_i32()?).ok()),
            10 => Ok(Some(self.read_u64()?)),
            11 => Ok(u64::try_from(self.read_i64()?).ok()),
            _ => {
                self.skip_value(ty, 0)?;
                Ok(None)
            }
        }
    }

    fn read_scalar_as_f64(&mut self, ty: u32) -> Result<Option<f64>, String> {
        match ty {
            0 => Ok(Some(f64::from(self.read_u8()?))),
            1 => Ok(Some(f64::from(self.read_i8()?))),
            2 => Ok(Some(f64::from(self.read_u16()?))),
            3 => Ok(Some(f64::from(self.read_i16()?))),
            4 => Ok(Some(f64::from(self.read_u32()?))),
            5 => Ok(Some(f64::from(self.read_i32()?))),
            6 => {
                let f = f64::from(self.read_f32()?);
                Ok(f.is_finite().then_some(f))
            }
            10 => Ok(Some(self.read_u64()? as f64)),
            11 => Ok(Some(self.read_i64()? as f64)),
            12 => {
                let f = self.read_f64()?;
                Ok(f.is_finite().then_some(f))
            }
            _ => {
                self.skip_value(ty, 0)?;
                Ok(None)
            }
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
                        return Err("GGUF file grew during import".into());
                    }
                    if let Some(ref mut h) = self.hasher {
                        h.update(&self.scratch[..n]);
                    }
                    self.pos += nu;
                    remaining -= nu;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("failed to read GGUF data ({:?})", e.kind())),
            }
        }
        if remaining != 0 {
            return Err("GGUF file truncated during import".into());
        }
        let hasher = self.hasher.ok_or("internal hashing error")?;
        let mut hex = String::with_capacity(64);
        for b in hasher.finalize() {
            write!(&mut hex, "{b:02x}").unwrap();
        }
        Ok(hex)
    }

    fn into_inner(self) -> File {
        self.inner
    }
}

#[derive(Clone, Debug)]
struct TensorDesc {
    name: String,
    dims: Vec<u64>,
    info: GgmlTypeInfo,
    elements: u64,
    bytes: u64,
    offset: u64,
}

struct GgufImportSummary {
    file_bytes: u64,
    sha256: String,
    architecture: String,
    quant: String,
    #[allow(dead_code)]
    summary: Map<String, Value>,
}

fn is_arch_suffixed_key(key: &str) -> bool {
    const SUFFIXES: &[&str] = &[
        "block_count",
        "context_length",
        "embedding_length",
        "feed_forward_length",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.layer_norm_rms_epsilon",
        "rope.freq_base",
        "rope.dimension_count",
        "vocab_size",
    ];
    SUFFIXES.iter().any(|s| {
        key.ends_with(s)
            && key.len() > s.len() + 1
            && key.as_bytes()[key.len() - s.len() - 1] == b'.'
    })
}

fn parse_gguf_header_and_table(
    reader: &mut GgufReader,
    file_size: u64,
    read_tokenizer: bool,
) -> Result<ParsedGgufHeader, String> {
    if file_size < 24 {
        return Err("GGUF file too small: missing 24-byte header".into());
    }
    let mut magic = [0u8; 4];
    reader.read_exact_bytes(&mut magic)?;
    if &magic != b"GGUF" {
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

    let mut architecture: Option<String> = None;
    let mut alignment: u64 = DEFAULT_GGUF_ALIGNMENT;
    let mut tokenizer_model: Option<String> = None;
    let mut add_bos_token: Option<bool> = None;
    let mut bos_token_id: Option<usize> = None;
    let mut eos_token_id: Option<usize> = None;
    let mut tokens: Vec<String> = Vec::new();
    let mut merges: Vec<String> = Vec::new();
    let mut scores: Vec<f32> = Vec::new();
    let mut numeric_kvs: BTreeMap<String, f64> = BTreeMap::new();

    for _ in 0..kv_count {
        if reader.pos > MAX_GGUF_HEADER_BYTES {
            return Err("GGUF header exceeds maximum allowed size".into());
        }
        let key = reader.read_string_bounded(MAX_GGUF_KEY_BYTES, "metadata key")?;
        let ty = reader.read_u32()?;
        match key.as_str() {
            "general.architecture" if ty == 8 => {
                let s = reader.read_string_bounded(128, "architecture string")?;
                let clean = sanitize_identifier(&s, 64);
                if !clean.is_empty() {
                    architecture = Some(clean);
                }
            }
            "general.alignment" => {
                if let Some(a) = reader.read_scalar_as_u64(ty)? {
                    if a == 0 || !a.is_power_of_two() || a > MAX_GGUF_ALIGNMENT {
                        return Err("invalid GGUF general.alignment value".into());
                    }
                    alignment = a;
                }
            }
            "tokenizer.ggml.model" if ty == 8 => {
                let s = reader.read_string_bounded(128, "tokenizer model")?;
                let clean = sanitize_identifier(&s, 64);
                if !clean.is_empty() {
                    tokenizer_model = Some(clean);
                }
            }
            "tokenizer.ggml.bos_token_id" => {
                if let Some(v) = reader.read_scalar_as_u64(ty)? {
                    bos_token_id = usize::try_from(v).ok();
                }
            }
            "tokenizer.ggml.eos_token_id" => {
                if let Some(v) = reader.read_scalar_as_u64(ty)? {
                    eos_token_id = usize::try_from(v).ok();
                }
            }
            "tokenizer.ggml.add_bos_token" if ty == 7 => {
                let b = reader.read_u8()?;
                if b > 1 {
                    return Err("invalid boolean in tokenizer.ggml.add_bos_token".into());
                }
                add_bos_token = Some(b == 1);
            }
            "tokenizer.ggml.tokens" if read_tokenizer && ty == 9 => {
                let elem_ty = reader.read_u32()?;
                let count = reader.read_u64()?;
                if elem_ty != 8 || count > 1_000_000 {
                    return Err("invalid tokenizer.ggml.tokens array".into());
                }
                tokens.reserve((count as usize).min(16_384));
                for _ in 0..count {
                    tokens.push(reader.read_string_bounded(4_096, "token")?);
                }
            }
            "tokenizer.ggml.merges" if read_tokenizer && ty == 9 => {
                let elem_ty = reader.read_u32()?;
                let count = reader.read_u64()?;
                if elem_ty != 8 || count > 1_000_000 {
                    return Err("invalid tokenizer.ggml.merges array".into());
                }
                merges.reserve((count as usize).min(16_384));
                for _ in 0..count {
                    merges.push(reader.read_string_bounded(4_096, "merge")?);
                }
            }
            "tokenizer.ggml.scores" if read_tokenizer && ty == 9 => {
                let elem_ty = reader.read_u32()?;
                let count = reader.read_u64()?;
                if elem_ty != 6 || count > 1_000_000 {
                    return Err("invalid tokenizer.ggml.scores array".into());
                }
                scores.reserve((count as usize).min(16_384));
                for _ in 0..count {
                    scores.push(reader.read_f32()?);
                }
            }
            _ if key == "general.file_type" || is_arch_suffixed_key(&key) => {
                if let Some(v) = reader.read_scalar_as_f64(ty)?
                    && numeric_kvs.len() < 256
                {
                    numeric_kvs.insert(key, v);
                }
            }
            _ => {
                reader.skip_value(ty, 0)?;
            }
        }
    }

    let mut tensors = Vec::with_capacity(tensor_count.min(4_096));
    let mut seen_names = HashSet::with_capacity(tensor_count.min(4_096));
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
            return Err(format!("GGUF tensor rank {n_dims} exceeds {MAX_GGUF_DIMS}"));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        let mut elements: u64 = if n_dims == 0 { 0 } else { 1 };
        for _ in 0..n_dims {
            let d = reader.read_u64()?;
            dims.push(d);
            elements = elements
                .checked_mul(d)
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
            elements
                .div_ceil(info.block_size)
                .checked_mul(info.type_size)
                .ok_or("GGUF tensor byte size overflow")?
        };
        tensors.push(TensorDesc {
            name,
            dims,
            info,
            elements,
            bytes,
            offset,
        });
    }

    let header_bytes = reader.pos;
    let data_start = ceil_align(header_bytes, alignment)?;
    if data_start > file_size {
        return Err("GGUF aligned data section starts past end of file".into());
    }
    let data_bytes = file_size - data_start;

    for t in &tensors {
        let end = t
            .offset
            .checked_add(t.bytes)
            .ok_or("GGUF tensor offset overflow")?;
        if end > data_bytes {
            return Err("GGUF tensor data extends beyond end of file".into());
        }
    }

    Ok(ParsedGgufHeader {
        architecture: architecture.unwrap_or_else(|| "llama".to_string()),
        tokenizer_model: tokenizer_model.unwrap_or_else(|| "llama".to_string()),
        add_bos_token,
        bos_token_id,
        eos_token_id,
        tokens,
        merges,
        scores,
        numeric_kvs,
        tensors,
        data_start,
    })
}

struct ParsedGgufHeader {
    architecture: String,
    tokenizer_model: String,
    add_bos_token: Option<bool>,
    bos_token_id: Option<usize>,
    eos_token_id: Option<usize>,
    tokens: Vec<String>,
    merges: Vec<String>,
    scores: Vec<f32>,
    numeric_kvs: BTreeMap<String, f64>,
    tensors: Vec<TensorDesc>,
    data_start: u64,
}

impl ParsedGgufHeader {
    fn dominant_quant(&self) -> String {
        let mut by_dtype: BTreeMap<&'static str, u64> = BTreeMap::new();
        for t in &self.tensors {
            // Prefer 2D+ weight matrices when summarizing dominant quantization.
            if t.dims.len() >= 2 {
                *by_dtype.entry(t.info.name).or_insert(0) += t.bytes;
            }
        }
        if by_dtype.is_empty() {
            for t in &self.tensors {
                *by_dtype.entry(t.info.name).or_insert(0) += t.bytes;
            }
        }
        by_dtype
            .into_iter()
            .max_by_key(|&(_, b)| b)
            .map(|(name, _)| name.to_string())
            .unwrap_or_else(|| "F32".to_string())
    }

    fn summary_map(&self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("general.architecture".into(), json!(self.architecture));
        m.insert("tokenizer.ggml.model".into(), json!(self.tokenizer_model));
        let prefix = format!("{}.", self.architecture);
        for (k, v) in &self.numeric_kvs {
            if k == "general.file_type" || k.starts_with(&prefix) {
                m.insert(k.clone(), json!(v));
            }
        }
        m
    }
}

struct GgufHeaderSummaryResult {
    summary: Map<String, Value>,
}

fn parse_gguf_header_summary(path: &Path) -> Result<GgufHeaderSummaryResult, String> {
    let file = File::open(path).map_err(|e| format!("cannot open GGUF file ({:?})", e.kind()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("cannot read GGUF metadata ({:?})", e.kind()))?;
    if !meta.is_file() || meta.len() > MAX_GGUF_FILE_BYTES {
        return Err("invalid GGUF file".into());
    }
    let mut reader = GgufReader::new(file, meta.len(), false);
    let parsed = parse_gguf_header_and_table(&mut reader, meta.len(), false)?;
    Ok(GgufHeaderSummaryResult {
        summary: parsed.summary_map(),
    })
}

fn parse_gguf_and_hash(path: &Path) -> Result<GgufImportSummary, String> {
    let file = File::open(path).map_err(|e| format!("cannot open GGUF file ({:?})", e.kind()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("cannot read GGUF metadata ({:?})", e.kind()))?;
    if !meta.is_file() {
        return Err("expected a regular GGUF file".into());
    }
    let file_size = meta.len();
    if file_size > MAX_GGUF_FILE_BYTES {
        return Err("GGUF file exceeds maximum supported size".into());
    }
    let mut reader = GgufReader::new(file, file_size, true);
    let parsed = parse_gguf_header_and_table(&mut reader, file_size, false)?;
    let quant = parsed.dominant_quant();
    let summary = parsed.summary_map();
    let architecture = parsed.architecture;
    let sha256 = reader.stream_to_eof_sha256()?;

    Ok(GgufImportSummary {
        file_bytes: file_size,
        sha256,
        architecture,
        quant,
        summary,
    })
}

// ---------------------------------------------------------------------------
// Exact GGML Dequantization Kernels
// ---------------------------------------------------------------------------

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = (bits >> 10) & 0x1F;
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: u32 = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        f32::from_bits(sign | (e << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        let e = u32::from(exp) + 112;
        f32::from_bits(sign | (e << 23) | (mant << 13))
    }
}

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn read_le_u16(slice: &[u8]) -> u16 {
    u16::from_le_bytes([slice[0], slice[1]])
}

pub fn dequantize_f32(src: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let need = n.checked_mul(4).ok_or("F32 size overflow")?;
    if src.len() < need {
        return Err("truncated F32 tensor data".into());
    }
    let mut out = Vec::with_capacity(n);
    for &chunk in src[..need].as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

pub fn dequantize_f16(src: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let need = n.checked_mul(2).ok_or("F16 size overflow")?;
    if src.len() < need {
        return Err("truncated F16 tensor data".into());
    }
    let mut out = Vec::with_capacity(n);
    for &chunk in src[..need].as_chunks::<2>().0 {
        out.push(f16_to_f32(u16::from_le_bytes(chunk)));
    }
    Ok(out)
}

pub fn dequantize_bf16(src: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let need = n.checked_mul(2).ok_or("BF16 size overflow")?;
    if src.len() < need {
        return Err("truncated BF16 tensor data".into());
    }
    let mut out = Vec::with_capacity(n);
    for &chunk in src[..need].as_chunks::<2>().0 {
        out.push(bf16_to_f32(u16::from_le_bytes(chunk)));
    }
    Ok(out)
}

pub fn dequantize_i8(src: &[u8], n: usize) -> Result<Vec<f32>, String> {
    if src.len() < n {
        return Err("truncated I8 tensor data".into());
    }
    Ok(src[..n].iter().map(|&b| f32::from(b as i8)).collect())
}

pub fn dequantize_i16(src: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let need = n.checked_mul(2).ok_or("I16 size overflow")?;
    if src.len() < need {
        return Err("truncated I16 tensor data".into());
    }
    let mut out = Vec::with_capacity(n);
    for &chunk in src[..need].as_chunks::<2>().0 {
        out.push(f32::from(i16::from_le_bytes(chunk)));
    }
    Ok(out)
}

pub fn dequantize_i32(src: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let need = n.checked_mul(4).ok_or("I32 size overflow")?;
    if src.len() < need {
        return Err("truncated I32 tensor data".into());
    }
    let mut out = Vec::with_capacity(n);
    for &chunk in src[..need].as_chunks::<4>().0 {
        out.push(i32::from_le_bytes(chunk) as f32);
    }
    Ok(out)
}

pub fn dequantize_q8_0(src: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let blocks = n.div_ceil(32);
    let need = blocks.checked_mul(34).ok_or("Q8_0 size overflow")?;
    if src.len() < need {
        return Err("truncated Q8_0 tensor data".into());
    }
    let mut out = Vec::with_capacity(blocks * 32);
    for blk in src[..need].as_chunks::<34>().0 {
        let d = f16_to_f32(read_le_u16(&blk[0..2]));
        for &q in &blk[2..34] {
            out.push(d * f32::from(q as i8));
        }
    }
    out.truncate(n);
    Ok(out)
}

pub fn dequantize_q4_0(src: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let blocks = n.div_ceil(32);
    let need = blocks.checked_mul(18).ok_or("Q4_0 size overflow")?;
    if src.len() < need {
        return Err("truncated Q4_0 tensor data".into());
    }
    let mut out = Vec::with_capacity(blocks * 32);
    for blk in src[..need].as_chunks::<18>().0 {
        let d = f16_to_f32(read_le_u16(&blk[0..2]));
        let qs = &blk[2..18];
        let base = out.len();
        out.resize(base + 32, 0.0);
        for j in 0..16 {
            let x0 = i32::from(qs[j] & 0x0F) - 8;
            let x1 = i32::from(qs[j] >> 4) - 8;
            out[base + j] = (x0 as f32) * d;
            out[base + j + 16] = (x1 as f32) * d;
        }
    }
    out.truncate(n);
    Ok(out)
}

pub fn dequantize_q4_1(src: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let blocks = n.div_ceil(32);
    let need = blocks.checked_mul(20).ok_or("Q4_1 size overflow")?;
    if src.len() < need {
        return Err("truncated Q4_1 tensor data".into());
    }
    let mut out = Vec::with_capacity(blocks * 32);
    for blk in src[..need].as_chunks::<20>().0 {
        let d = f16_to_f32(read_le_u16(&blk[0..2]));
        let m = f16_to_f32(read_le_u16(&blk[2..4]));
        let qs = &blk[4..20];
        let base = out.len();
        out.resize(base + 32, 0.0);
        for j in 0..16 {
            let x0 = f32::from(qs[j] & 0x0F);
            let x1 = f32::from(qs[j] >> 4);
            out[base + j] = x0 * d + m;
            out[base + j + 16] = x1 * d + m;
        }
    }
    out.truncate(n);
    Ok(out)
}

fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

pub fn dequantize_q4_k(src: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let blocks = n.div_ceil(256);
    let need = blocks.checked_mul(144).ok_or("Q4_K size overflow")?;
    if src.len() < need {
        return Err("truncated Q4_K tensor data".into());
    }
    let mut out = Vec::with_capacity(blocks * 256);
    for blk in src[..need].as_chunks::<144>().0 {
        let d = f16_to_f32(read_le_u16(&blk[0..2]));
        let dmin = f16_to_f32(read_le_u16(&blk[2..4]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let min2 = dmin * f32::from(m2);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            for &byte in q {
                out.push(d1 * f32::from(byte & 0x0F) - min1);
            }
            for &byte in q {
                out.push(d2 * f32::from(byte >> 4) - min2);
            }
        }
    }
    out.truncate(n);
    Ok(out)
}

pub fn dequantize_q6_k(src: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let blocks = n.div_ceil(256);
    let need = blocks.checked_mul(210).ok_or("Q6_K size overflow")?;
    if src.len() < need {
        return Err("truncated Q6_K tensor data".into());
    }
    let mut out = Vec::with_capacity(blocks * 256);
    for blk in src[..need].as_chunks::<210>().0 {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(read_le_u16(&blk[208..210]));
        for half in 0..2 {
            let ql_b = half * 64;
            let qh_b = half * 32;
            let sc_b = half * 8;
            let base = out.len();
            out.resize(base + 128, 0.0);
            for l in 0..32 {
                let is = l / 16;
                let q1 = i32::from((ql[ql_b + l] & 0x0F) | ((qh[qh_b + l] & 3) << 4)) - 32;
                let q2 =
                    i32::from((ql[ql_b + l + 32] & 0x0F) | (((qh[qh_b + l] >> 2) & 3) << 4)) - 32;
                let q3 = i32::from((ql[ql_b + l] >> 4) | (((qh[qh_b + l] >> 4) & 3) << 4)) - 32;
                let q4 =
                    i32::from((ql[ql_b + l + 32] >> 4) | (((qh[qh_b + l] >> 6) & 3) << 4)) - 32;
                out[base + l] = d * f32::from(scales[sc_b + is] as i8) * (q1 as f32);
                out[base + l + 32] = d * f32::from(scales[sc_b + is + 2] as i8) * (q2 as f32);
                out[base + l + 64] = d * f32::from(scales[sc_b + is + 4] as i8) * (q3 as f32);
                out[base + l + 96] = d * f32::from(scales[sc_b + is + 6] as i8) * (q4 as f32);
            }
        }
    }
    out.truncate(n);
    Ok(out)
}

fn dequantize_tensor(code: u32, src: &[u8], elements: usize) -> Result<Vec<f32>, String> {
    match code {
        0 => dequantize_f32(src, elements),
        1 => dequantize_f16(src, elements),
        2 => dequantize_q4_0(src, elements),
        3 => dequantize_q4_1(src, elements),
        8 => dequantize_q8_0(src, elements),
        12 => dequantize_q4_k(src, elements),
        14 => dequantize_q6_k(src, elements),
        24 => dequantize_i8(src, elements),
        25 => dequantize_i16(src, elements),
        26 => dequantize_i32(src, elements),
        30 => dequantize_bf16(src, elements),
        other => Err(format!(
            "unsupported GGML tensor type id {other} for runtime inference"
        )),
    }
}

// ---------------------------------------------------------------------------
// Tokenizer (SentencePiece + GPT-2/BPE + <0xXX> Byte Fallback)
// ---------------------------------------------------------------------------

struct GgufTokenizer {
    model: String,
    tokens: Vec<String>,
    scores: Vec<f32>,
    token_to_id: HashMap<String, usize>,
    merges: HashMap<(String, String), usize>,
    byte_tokens: [Option<usize>; 256],
    special_tokens: Vec<(String, usize)>,
    max_tok_bytes: usize,
    uses_spm_prefix: bool,
    bos_id: Option<usize>,
    eos_id: Option<usize>,
    add_bos: bool,
    gpt2_b2u: [char; 256],
    gpt2_u2b: HashMap<char, u8>,
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n: u32 = 0;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c).unwrap_or('?');
        b2u[usize::from(b)] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

fn parse_byte_fallback_token(tok: &str) -> Option<u8> {
    let inner = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    if inner.len() != 2 {
        return None;
    }
    u8::from_str_radix(inner, 16).ok()
}

impl GgufTokenizer {
    fn from_header(h: ParsedGgufHeader) -> (Self, String) {
        let arch = h.architecture;
        let model = h.tokenizer_model;
        let mut token_to_id = HashMap::with_capacity(h.tokens.len());
        let mut byte_tokens = [None; 256];
        let mut special_tokens = Vec::new();
        let mut uses_spm_prefix = false;
        let mut max_tok_bytes = 1usize;

        for (id, tok) in h.tokens.iter().enumerate() {
            max_tok_bytes = max_tok_bytes.max(tok.len());
            token_to_id.entry(tok.clone()).or_insert(id);
            if let Some(b) = parse_byte_fallback_token(tok) {
                byte_tokens[usize::from(b)] = Some(id);
            }
            if tok.contains('\u{2581}') {
                uses_spm_prefix = true;
            }
            if tok.len() >= 3
                && tok.starts_with('<')
                && tok.ends_with('>')
                && parse_byte_fallback_token(tok).is_none()
            {
                special_tokens.push((tok.clone(), id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let mut merges = HashMap::with_capacity(h.merges.len());
        for (rank, m) in h.merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let add_bos = h
            .add_bos_token
            .unwrap_or_else(|| model != "gpt2" && h.bos_token_id.is_some());
        let (gpt2_b2u, gpt2_u2b) = build_gpt2_byte_tables();
        let bos = h.bos_token_id;
        let eos = h.eos_token_id;

        let tok = Self {
            model,
            tokens: h.tokens,
            scores: h.scores,
            token_to_id,
            merges,
            byte_tokens,
            special_tokens,
            max_tok_bytes,
            uses_spm_prefix,
            bos_id: bos,
            eos_id: eos,
            add_bos,
            gpt2_b2u,
            gpt2_u2b,
        };
        (tok, arch)
    }

    fn has_token(&self, tok: &str) -> bool {
        self.token_to_id.contains_key(tok)
    }

    fn id_of(&self, tok: &str) -> Option<usize> {
        self.token_to_id.get(tok).copied()
    }

    fn encode(&self, text: &str, force_bos: bool) -> Vec<usize> {
        let mut ids = Vec::new();
        if (force_bos || self.add_bos)
            && let Some(bos) = self.bos_id
        {
            ids.push(bos);
        }
        if text.is_empty() || self.tokens.is_empty() {
            return ids;
        }

        // Split around any recognized special tokens first.
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, usize, usize)> = None;
            for (sp, id) in &self.special_tokens {
                if let Some(pos) = rest.find(sp.as_str()) {
                    let cand = (pos, sp.len(), *id);
                    if earliest.is_none_or(|e| cand.0 < e.0 || (cand.0 == e.0 && cand.1 > e.1)) {
                        earliest = Some(cand);
                    }
                }
            }
            if let Some((pos, len, id)) = earliest {
                if pos > 0 {
                    self.encode_plain(&rest[..pos], &mut ids);
                }
                ids.push(id);
                rest = &rest[pos + len..];
            } else {
                self.encode_plain(rest, &mut ids);
                break;
            }
        }
        ids
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<usize>) {
        if self.model == "gpt2" {
            let mapped: String = text
                .bytes()
                .map(|b| self.gpt2_b2u[usize::from(b)])
                .collect();
            self.encode_bpe_or_greedy(&mapped, text, ids);
            return;
        }

        // SentencePiece / default
        let prepared = if self.uses_spm_prefix {
            let replaced = text.replace(' ', "\u{2581}");
            if replaced.starts_with('\u{2581}') {
                replaced
            } else {
                format!("\u{2581}{replaced}")
            }
        } else {
            text.to_string()
        };
        self.encode_bpe_or_greedy(&prepared, &prepared, ids);
    }

    fn encode_bpe_or_greedy(&self, prepared: &str, raw_fallback: &str, ids: &mut Vec<usize>) {
        if !self.merges.is_empty() {
            let mut syms: Vec<String> = prepared.chars().map(|c| c.to_string()).collect();
            loop {
                if syms.len() < 2 {
                    break;
                }
                let mut best: Option<(usize, usize)> = None;
                for i in 0..(syms.len() - 1) {
                    if let Some(&rank) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone()))
                        && best.is_none_or(|(_, br)| rank < br)
                    {
                        best = Some((i, rank));
                    }
                }
                let Some((idx, _)) = best else { break };
                let merged = format!("{}{}", syms[idx], syms[idx + 1]);
                syms[idx] = merged;
                syms.remove(idx + 1);
            }
            for s in syms {
                self.push_symbol(&s, ids);
            }
            return;
        }

        if !self.scores.is_empty() {
            let mut syms: Vec<String> = prepared.chars().map(|c| c.to_string()).collect();
            loop {
                if syms.len() < 2 {
                    break;
                }
                let mut best: Option<(usize, f32, usize)> = None;
                for i in 0..(syms.len() - 1) {
                    let cand = format!("{}{}", syms[i], syms[i + 1]);
                    if let Some(&id) = self.token_to_id.get(&cand) {
                        let score = self.scores.get(id).copied().unwrap_or(0.0);
                        if best.is_none_or(|(_, bs, _)| score > bs) {
                            best = Some((i, score, id));
                        }
                    }
                }
                let Some((idx, _, _)) = best else { break };
                let merged = format!("{}{}", syms[idx], syms[idx + 1]);
                syms[idx] = merged;
                syms.remove(idx + 1);
            }
            for s in syms {
                self.push_symbol(&s, ids);
            }
            return;
        }

        // Longest-match greedy fallback over vocab, then byte fallback.
        let src = if self.uses_spm_prefix {
            prepared
        } else {
            raw_fallback
        };
        let mut pos = 0usize;
        while pos < src.len() {
            let mut best_end = None;
            let mut best_id = None;
            let window_end = src.len().min(pos + self.max_tok_bytes);
            for (end, ch) in src[pos..].char_indices() {
                let abs_end = pos + end + ch.len_utf8();
                if abs_end > window_end {
                    break;
                }
                if let Some(&id) = self.token_to_id.get(&src[pos..abs_end]) {
                    best_end = Some(abs_end);
                    best_id = Some(id);
                }
            }
            if let (Some(end), Some(id)) = (best_end, best_id) {
                ids.push(id);
                pos = end;
            } else {
                let ch = src[pos..].chars().next().unwrap();
                let char_slice = &src[pos..pos + ch.len_utf8()];
                self.push_symbol(char_slice, ids);
                pos += ch.len_utf8();
            }
        }
    }

    fn push_symbol(&self, sym: &str, ids: &mut Vec<usize>) {
        if let Some(&id) = self.token_to_id.get(sym) {
            ids.push(id);
            return;
        }
        for b in sym.as_bytes() {
            if let Some(id) = self.byte_tokens[usize::from(*b)] {
                ids.push(id);
            } else if !self.tokens.is_empty() {
                ids.push(0); // <unk>
            }
        }
    }

    fn decode_token_into(&self, id: usize, pending: &mut Vec<u8>) -> String {
        if self.bos_id == Some(id) || self.eos_id == Some(id) {
            return String::new();
        }
        let Some(tok) = self.tokens.get(id) else {
            return String::new();
        };
        if let Some(b) = parse_byte_fallback_token(tok) {
            pending.push(b);
            return drain_valid_utf8(pending);
        }
        if self.model == "gpt2" {
            for ch in tok.chars() {
                if let Some(&b) = self.gpt2_u2b.get(&ch) {
                    pending.push(b);
                } else if ch == '\u{0120}' {
                    pending.push(b' ');
                } else {
                    pending.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
                }
            }
            return drain_valid_utf8(pending);
        }

        let mut out = String::new();
        if !pending.is_empty() {
            out.push_str(&String::from_utf8_lossy(pending));
            pending.clear();
        }
        for ch in tok.chars() {
            match ch {
                '\u{2581}' => out.push(' '),
                '\u{0120}' if self.model == "bpe" => out.push(' '),
                other => out.push(other),
            }
        }
        out
    }

    fn flush_pending(&self, pending: &mut Vec<u8>) -> String {
        if pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(pending).into_owned();
        pending.clear();
        s
    }
}

fn drain_valid_utf8(buf: &mut Vec<u8>) -> String {
    match std::str::from_utf8(buf) {
        Ok(s) => {
            let out = s.to_string();
            buf.clear();
            out
        }
        Err(e) => {
            let valid_up_to = e.valid_up_to();
            let out = if valid_up_to > 0 {
                let s = std::str::from_utf8(&buf[..valid_up_to])
                    .unwrap_or_default()
                    .to_string();
                buf.drain(..valid_up_to);
                s
            } else {
                String::new()
            };
            if e.error_len().is_some() && !buf.is_empty() {
                buf.remove(0);
            }
            out
        }
    }
}

// ---------------------------------------------------------------------------
// Transformer Weights, Forward Pass with KV Cache, and Sampling
// ---------------------------------------------------------------------------

struct MatrixWeight {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl MatrixWeight {
    fn from_desc(
        desc: &TensorDesc,
        data: Vec<f32>,
        expected_cols: usize,
        expected_rows: usize,
    ) -> Result<Self, String> {
        if desc.dims.len() != 2 {
            return Err(format!("tensor '{}' must be 2D", desc.name));
        }
        let cols = desc.dims[0] as usize;
        let rows = desc.dims[1] as usize;
        if cols == 0 || rows == 0 {
            return Err(format!("tensor '{}' has zero dimension", desc.name));
        }
        if cols != expected_cols || rows != expected_rows {
            return Err(format!(
                "tensor '{}' shape [{cols}, {rows}] does not match expected [{expected_cols}, {expected_rows}]",
                desc.name
            ));
        }
        if data.len() != cols * rows {
            return Err(format!("tensor '{}' element count mismatch", desc.name));
        }
        Ok(Self { rows, cols, data })
    }

    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        for (dst, row_slice) in out
            .iter_mut()
            .zip(self.data.chunks_exact(self.cols))
            .take(self.rows)
        {
            let mut sum = 0.0f32;
            for (&w, &xi) in row_slice.iter().zip(x.iter()) {
                sum += w * xi;
            }
            *dst = sum;
        }
    }
}

struct TransformerLayer {
    attn_norm: Vec<f32>,
    wq: MatrixWeight,
    bq: Option<Vec<f32>>,
    wk: MatrixWeight,
    bk: Option<Vec<f32>>,
    wv: MatrixWeight,
    bv: Option<Vec<f32>>,
    wo: MatrixWeight,
    bo: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    w_gate: MatrixWeight,
    w_up: MatrixWeight,
    w_down: MatrixWeight,
}

struct KvLayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
}

pub struct GgufRunner {
    #[allow(dead_code)]
    architecture: String,
    n_embd: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_ff: usize,
    max_seq_len: usize,
    vocab_size: usize,
    rope_dim: usize,
    freq_base: f32,
    rms_eps: f32,
    is_neox_rope: bool,
    token_embd: Vec<f32>,
    output_norm: Vec<f32>,
    output_weight: Option<MatrixWeight>,
    layers: Vec<TransformerLayer>,
    tokenizer: GgufTokenizer,
}

impl GgufRunner {
    pub fn load(path: &Path) -> Result<Self, String> {
        let file =
            File::open(path).map_err(|e| format!("cannot open GGUF model ({:?})", e.kind()))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("cannot read GGUF metadata ({:?})", e.kind()))?;
        if !meta.is_file() {
            return Err("expected a regular GGUF file".into());
        }
        let file_size = meta.len();
        if file_size > MAX_GGUF_RUNTIME_BYTES {
            return Err("GGUF model exceeds maximum runtime memory limit".into());
        }

        let mut reader = GgufReader::new(file, file_size, false);
        let header = parse_gguf_header_and_table(&mut reader, file_size, true)?;
        let mut file = reader.into_inner();

        let arch = header.architecture.clone();
        let get_num = |suffix: &str| -> Option<f64> {
            header.numeric_kvs.get(&format!("{arch}.{suffix}")).copied()
        };

        let tensor_map: HashMap<String, TensorDesc> = header
            .tensors
            .iter()
            .map(|t| (t.name.clone(), t.clone()))
            .collect();

        let n_layers = get_num("block_count")
            .and_then(|v| (1.0..=512.0).contains(&v).then_some(v as usize))
            .ok_or_else(|| format!("missing or invalid {arch}.block_count"))?;
        let n_embd = get_num("embedding_length")
            .and_then(|v| (1.0..=65_536.0).contains(&v).then_some(v as usize))
            .ok_or_else(|| format!("missing or invalid {arch}.embedding_length"))?;
        let n_heads = get_num("attention.head_count")
            .and_then(|v| (1.0..=1_024.0).contains(&v).then_some(v as usize))
            .ok_or_else(|| format!("missing or invalid {arch}.attention.head_count"))?;
        if !n_embd.is_multiple_of(n_heads) {
            return Err("embedding_length must be divisible by attention.head_count".into());
        }
        let head_dim = n_embd / n_heads;
        let n_kv_heads = get_num("attention.head_count_kv")
            .and_then(|v| (v >= 1.0 && v <= n_heads as f64).then_some(v as usize))
            .unwrap_or(n_heads);
        if !n_heads.is_multiple_of(n_kv_heads) {
            return Err("attention.head_count must be divisible by attention.head_count_kv".into());
        }
        let context_length = get_num("context_length")
            .and_then(|v| (v >= 1.0).then_some(v as usize))
            .unwrap_or(512)
            .clamp(1, MAX_CONTEXT_LEN);
        let freq_base = get_num("rope.freq_base").unwrap_or(10_000.0) as f32;
        let rope_dim = get_num("rope.dimension_count")
            .and_then(|v| (v >= 2.0 && v <= head_dim as f64).then_some(v as usize))
            .unwrap_or(head_dim);
        let rms_eps = get_num("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;

        let emb_desc = tensor_map
            .get("token_embd.weight")
            .ok_or("missing token_embd.weight tensor")?;
        if emb_desc.dims.len() != 2 || emb_desc.dims[0] as usize != n_embd {
            return Err("invalid token_embd.weight dimensions".into());
        }
        let vocab_size = emb_desc.dims[1] as usize;
        if vocab_size == 0 {
            return Err("token_embd.weight vocab_size must be > 0".into());
        }

        let n_ff = get_num("feed_forward_length")
            .and_then(|v| (1.0..=262_144.0).contains(&v).then_some(v as usize))
            .or_else(|| {
                tensor_map
                    .get("blk.0.ffn_gate.weight")
                    .and_then(|t| t.dims.get(1).map(|&d| d as usize))
            })
            .ok_or_else(|| format!("missing {arch}.feed_forward_length"))?;

        let data_start = header.data_start;
        let load_tensor = |f: &mut File, name: &str| -> Result<(TensorDesc, Vec<f32>), String> {
            let desc = tensor_map
                .get(name)
                .ok_or_else(|| format!("missing required GGUF tensor '{name}'"))?;
            let byte_len = usize::try_from(desc.bytes).map_err(|_| "tensor too large")?;
            let mut raw = vec![0u8; byte_len];
            f.seek(SeekFrom::Start(
                data_start
                    .checked_add(desc.offset)
                    .ok_or("tensor file offset overflow")?,
            ))
            .map_err(|e| format!("cannot seek GGUF tensor ({:?})", e.kind()))?;
            f.read_exact(&mut raw)
                .map_err(|e| format!("cannot read GGUF tensor ({:?})", e.kind()))?;
            let elems = usize::try_from(desc.elements).map_err(|_| "tensor element overflow")?;
            let floats = dequantize_tensor(desc.info.code, &raw, elems)?;
            Ok((desc.clone(), floats))
        };

        let load_opt_1d =
            |f: &mut File, name: &str, expected_len: usize| -> Result<Option<Vec<f32>>, String> {
                if !tensor_map.contains_key(name) {
                    return Ok(None);
                }
                let (desc, vals) = load_tensor(f, name)?;
                if desc.dims.len() != 1
                    || desc.dims[0] as usize != expected_len
                    || vals.len() != expected_len
                {
                    return Err(format!("tensor '{name}' must have shape [{expected_len}]"));
                }
                Ok(Some(vals))
            };

        let (_, token_embd) = load_tensor(&mut file, "token_embd.weight")?;
        let output_norm = load_opt_1d(&mut file, "output_norm.weight", n_embd)?
            .ok_or("missing required GGUF tensor 'output_norm.weight'")?;
        let output_weight = if tensor_map.contains_key("output.weight") {
            let (desc, data) = load_tensor(&mut file, "output.weight")?;
            Some(MatrixWeight::from_desc(&desc, data, n_embd, vocab_size)?)
        } else {
            None
        };

        let kv_dim = n_kv_heads * head_dim;
        let q_dim = n_heads * head_dim;
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let attn_norm = load_opt_1d(&mut file, &format!("blk.{l}.attn_norm.weight"), n_embd)?
                .ok_or_else(|| format!("missing blk.{l}.attn_norm.weight"))?;
            let (dq, wq_data) = load_tensor(&mut file, &format!("blk.{l}.attn_q.weight"))?;
            let wq = MatrixWeight::from_desc(&dq, wq_data, n_embd, q_dim)?;
            let bq = load_opt_1d(&mut file, &format!("blk.{l}.attn_q.bias"), q_dim)?;

            let (dk, wk_data) = load_tensor(&mut file, &format!("blk.{l}.attn_k.weight"))?;
            let wk = MatrixWeight::from_desc(&dk, wk_data, n_embd, kv_dim)?;
            let bk = load_opt_1d(&mut file, &format!("blk.{l}.attn_k.bias"), kv_dim)?;

            let (dv, wv_data) = load_tensor(&mut file, &format!("blk.{l}.attn_v.weight"))?;
            let wv = MatrixWeight::from_desc(&dv, wv_data, n_embd, kv_dim)?;
            let bv = load_opt_1d(&mut file, &format!("blk.{l}.attn_v.bias"), kv_dim)?;

            let (do_, wo_data) = load_tensor(&mut file, &format!("blk.{l}.attn_output.weight"))?;
            let wo = MatrixWeight::from_desc(&do_, wo_data, q_dim, n_embd)?;
            let bo = load_opt_1d(&mut file, &format!("blk.{l}.attn_output.bias"), n_embd)?;

            let ffn_norm = load_opt_1d(&mut file, &format!("blk.{l}.ffn_norm.weight"), n_embd)?
                .ok_or_else(|| format!("missing blk.{l}.ffn_norm.weight"))?;

            let (dg, wg_data) = load_tensor(&mut file, &format!("blk.{l}.ffn_gate.weight"))?;
            let w_gate = MatrixWeight::from_desc(&dg, wg_data, n_embd, n_ff)?;
            let (du, wu_data) = load_tensor(&mut file, &format!("blk.{l}.ffn_up.weight"))?;
            let w_up = MatrixWeight::from_desc(&du, wu_data, n_embd, n_ff)?;
            let (dd, wd_data) = load_tensor(&mut file, &format!("blk.{l}.ffn_down.weight"))?;
            let w_down = MatrixWeight::from_desc(&dd, wd_data, n_ff, n_embd)?;

            layers.push(TransformerLayer {
                attn_norm,
                wq,
                bq,
                wk,
                bk,
                wv,
                bv,
                wo,
                bo,
                ffn_norm,
                w_gate,
                w_up,
                w_down,
            });
        }

        let is_neox_rope = arch == "qwen2";
        let (tokenizer, architecture) = GgufTokenizer::from_header(header);

        Ok(Self {
            architecture,
            n_embd,
            n_heads,
            n_kv_heads,
            head_dim,
            n_ff,
            max_seq_len: context_length,
            vocab_size,
            rope_dim,
            freq_base,
            rms_eps,
            is_neox_rope,
            token_embd,
            output_norm,
            output_weight,
            layers,
            tokenizer,
        })
    }

    #[allow(dead_code)]
    pub fn architecture(&self) -> &str {
        &self.architecture
    }

    #[allow(dead_code)]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn alloc_kv_cache(&self, max_len: usize) -> Vec<KvLayerCache> {
        let kv_dim = self.n_kv_heads * self.head_dim;
        let cap = max_len * kv_dim;
        (0..self.layers.len())
            .map(|_| KvLayerCache {
                k: vec![0.0; cap],
                v: vec![0.0; cap],
            })
            .collect()
    }

    fn forward_hidden(
        &self,
        token: usize,
        pos: usize,
        kv_cache: &mut [KvLayerCache],
        out_hidden: &mut [f32],
    ) -> Result<(), String> {
        if token >= self.vocab_size {
            return Err(format!(
                "token id {token} out of range ({})",
                self.vocab_size
            ));
        }
        if pos >= self.max_seq_len {
            return Err("sequence position exceeds model context_length".into());
        }

        let emb_start = token * self.n_embd;
        let mut x = self.token_embd[emb_start..emb_start + self.n_embd].to_vec();
        let mut xb = vec![0.0f32; self.n_embd];
        let mut xb2 = vec![0.0f32; self.n_embd];
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; q_dim];
        let mut att_scores = vec![0.0f32; pos + 1];
        let mut gate = vec![0.0f32; self.n_ff];
        let mut up = vec![0.0f32; self.n_ff];
        let mut ff_hidden = vec![0.0f32; self.n_ff];

        let gqa_ratio = self.n_heads / self.n_kv_heads;
        let scale = 1.0 / (self.head_dim as f32).sqrt();

        for (l, layer) in self.layers.iter().enumerate() {
            rms_norm(&x, &layer.attn_norm, self.rms_eps, &mut xb);

            layer.wq.matvec(&xb, &mut q);
            if let Some(ref b) = layer.bq {
                add_inplace(&mut q, b);
            }
            layer.wk.matvec(&xb, &mut k);
            if let Some(ref b) = layer.bk {
                add_inplace(&mut k, b);
            }
            layer.wv.matvec(&xb, &mut v);
            if let Some(ref b) = layer.bv {
                add_inplace(&mut v, b);
            }

            apply_rope(
                &mut q,
                self.n_heads,
                self.head_dim,
                self.rope_dim,
                pos,
                self.freq_base,
                self.is_neox_rope,
            );
            apply_rope(
                &mut k,
                self.n_kv_heads,
                self.head_dim,
                self.rope_dim,
                pos,
                self.freq_base,
                self.is_neox_rope,
            );

            let cache = &mut kv_cache[l];
            let kv_off = pos * kv_dim;
            cache.k[kv_off..kv_off + kv_dim].copy_from_slice(&k);
            cache.v[kv_off..kv_off + kv_dim].copy_from_slice(&v);

            attn_out.fill(0.0);
            for h in 0..self.n_heads {
                let kv_h = h / gqa_ratio;
                let q_head = &q[h * self.head_dim..(h + 1) * self.head_dim];
                for (t, score) in att_scores.iter_mut().enumerate() {
                    let k_off = t * kv_dim + kv_h * self.head_dim;
                    let k_head = &cache.k[k_off..k_off + self.head_dim];
                    *score = dot(q_head, k_head) * scale;
                }
                softmax_inplace(&mut att_scores);

                let out_head = &mut attn_out[h * self.head_dim..(h + 1) * self.head_dim];
                for (t, &w) in att_scores.iter().enumerate() {
                    let v_off = t * kv_dim + kv_h * self.head_dim;
                    let v_head = &cache.v[v_off..v_off + self.head_dim];
                    for (o, &vi) in out_head.iter_mut().zip(v_head.iter()) {
                        *o += w * vi;
                    }
                }
            }

            layer.wo.matvec(&attn_out, &mut xb2);
            if let Some(ref b) = layer.bo {
                add_inplace(&mut xb2, b);
            }
            add_inplace(&mut x, &xb2);

            rms_norm(&x, &layer.ffn_norm, self.rms_eps, &mut xb);
            layer.w_gate.matvec(&xb, &mut gate);
            layer.w_up.matvec(&xb, &mut up);
            for ((dst, &g), &u) in ff_hidden.iter_mut().zip(gate.iter()).zip(up.iter()) {
                let silu = g / (1.0 + (-g).exp());
                *dst = silu * u;
            }
            layer.w_down.matvec(&ff_hidden, &mut xb2);
            add_inplace(&mut x, &xb2);
        }

        rms_norm(&x, &self.output_norm, self.rms_eps, out_hidden);
        Ok(())
    }

    fn compute_logits(&self, hidden: &[f32], logits: &mut [f32]) {
        if let Some(ref out_w) = self.output_weight {
            out_w.matvec(hidden, logits);
        } else {
            for (dst, row_slice) in logits
                .iter_mut()
                .zip(self.token_embd.chunks_exact(self.n_embd))
                .take(self.vocab_size)
            {
                *dst = dot(row_slice, hidden);
            }
        }
    }

    pub fn embed(&self, input: &str) -> Result<Vec<f32>, String> {
        let mut tokens = self.tokenizer.encode(input, true);
        if tokens.is_empty() {
            tokens.push(self.tokenizer.bos_id.unwrap_or(0).min(self.vocab_size - 1));
        }
        let usable = tokens.len().min(self.max_seq_len);
        let mut kv_cache = self.alloc_kv_cache(usable);
        let mut hidden = vec![0.0f32; self.n_embd];
        let mut pooled = vec![0.0f32; self.n_embd];

        for (pos, &tok) in tokens.iter().take(usable).enumerate() {
            let safe_tok = if tok < self.vocab_size { tok } else { 0 };
            self.forward_hidden(safe_tok, pos, &mut kv_cache, &mut hidden)?;
            add_inplace(&mut pooled, &hidden);
        }

        let inv = 1.0 / (usable as f32);
        for v in &mut pooled {
            *v *= inv;
        }
        let norm_sq: f32 = pooled.iter().map(|&v| v * v).sum();
        let norm = norm_sq.sqrt();
        if norm > 1e-12 && norm.is_finite() {
            for v in &mut pooled {
                *v /= norm;
            }
        }
        Ok(pooled)
    }

    pub fn generate_stream(
        &self,
        prompt: &str,
        params: &InferParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<InferResult, String> {
        let extra_stops = Vec::new();
        self.generate_with_stops(prompt, params, &extra_stops, on_token)
    }

    pub fn chat_stream(
        &self,
        messages: &[ChatMsg],
        system_prompt: Option<&str>,
        params: &InferParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<InferResult, String> {
        let (prompt, extra_stops) = self.format_chat_prompt(messages, system_prompt);
        self.generate_with_stops(&prompt, params, &extra_stops, on_token)
    }

    fn format_chat_prompt(
        &self,
        messages: &[ChatMsg],
        system_prompt: Option<&str>,
    ) -> (String, Vec<usize>) {
        let has_system = messages
            .iter()
            .any(|m| m.role.eq_ignore_ascii_case("system"));
        let mut all_msgs = Vec::with_capacity(messages.len() + 1);
        if !has_system
            && let Some(sys) = system_prompt
            && !sys.is_empty()
        {
            all_msgs.push(ChatMsg {
                role: "system".to_string(),
                content: sys.to_string(),
            });
        }
        all_msgs.extend_from_slice(messages);

        if self.tokenizer.has_token("<|im_start|>") && self.tokenizer.has_token("<|im_end|>") {
            let mut prompt = String::new();
            for m in &all_msgs {
                prompt.push_str("<|im_start|>");
                prompt.push_str(m.role.trim());
                prompt.push('\n');
                prompt.push_str(&m.content);
                prompt.push_str("<|im_end|>\n");
            }
            prompt.push_str("<|im_start|>assistant\n");
            let stops = self.tokenizer.id_of("<|im_end|>").into_iter().collect();
            return (prompt, stops);
        }

        if self.tokenizer.has_token("<|start_header_id|>") && self.tokenizer.has_token("<|eot_id|>")
        {
            let mut prompt = String::new();
            for m in &all_msgs {
                prompt.push_str("<|start_header_id|>");
                prompt.push_str(m.role.trim());
                prompt.push_str("<|end_header_id|>\n\n");
                prompt.push_str(&m.content);
                prompt.push_str("<|eot_id|>");
            }
            prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            let stops = self.tokenizer.id_of("<|eot_id|>").into_iter().collect();
            return (prompt, stops);
        }

        (format_plain_chat(messages, system_prompt), Vec::new())
    }

    fn generate_with_stops(
        &self,
        prompt: &str,
        params: &InferParams,
        extra_stops: &[usize],
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<InferResult, String> {
        let started = Instant::now();
        let mut prompt_ids = self.tokenizer.encode(prompt, false);
        if prompt_ids.is_empty() {
            prompt_ids.push(self.tokenizer.bos_id.unwrap_or(0).min(self.vocab_size - 1));
        }

        let max_tokens = params
            .max_tokens
            .unwrap_or(128)
            .clamp(1, MAX_GENERATION_TOKENS);
        let available = self.max_seq_len.saturating_sub(1);
        if prompt_ids.len() > available && available > 0 {
            let keep_start = prompt_ids.len() - available;
            prompt_ids.drain(..keep_start);
        }
        let prompt_tokens = prompt_ids.len();
        let total_cap = (prompt_tokens + max_tokens).min(self.max_seq_len);

        let mut kv_cache = self.alloc_kv_cache(total_cap);
        let mut hidden = vec![0.0f32; self.n_embd];
        let mut logits = vec![0.0f32; self.vocab_size];

        let mut pos = 0usize;
        for &tok in &prompt_ids {
            let safe_tok = if tok < self.vocab_size { tok } else { 0 };
            self.forward_hidden(safe_tok, pos, &mut kv_cache, &mut hidden)?;
            pos += 1;
        }

        let temperature = params.temperature.unwrap_or(0.7);
        let top_k = params.top_k.unwrap_or(40);
        let top_p = params.top_p.unwrap_or(0.9);
        let repeat_penalty = params.repeat_penalty.unwrap_or(1.1);
        let mut rng = XorShift64::new(params.seed.unwrap_or_else(rand::random::<u64>));

        let mut history = prompt_ids;
        let mut generated = String::new();
        let mut pending_bytes = Vec::new();
        let mut completion_tokens = 0usize;
        let mut done_reason = if pos >= self.max_seq_len {
            "length".to_string()
        } else {
            "stop".to_string()
        };

        while completion_tokens < max_tokens && pos < self.max_seq_len {
            self.compute_logits(&hidden, &mut logits);
            apply_repeat_penalty(&mut logits, &history, repeat_penalty);
            let next_tok = sample_token(&logits, temperature, top_k, top_p, &mut rng);

            if self.tokenizer.eos_id == Some(next_tok) || extra_stops.contains(&next_tok) {
                done_reason = "stop".to_string();
                break;
            }

            completion_tokens += 1;
            history.push(next_tok);

            let piece = self
                .tokenizer
                .decode_token_into(next_tok, &mut pending_bytes);
            if !piece.is_empty() {
                generated.push_str(&piece);
                if !on_token(&piece) {
                    done_reason = "stop".to_string();
                    break;
                }
            }

            if completion_tokens >= max_tokens || pos + 1 >= self.max_seq_len {
                done_reason = if completion_tokens >= max_tokens {
                    "length".to_string()
                } else {
                    "stop".to_string()
                };
                break;
            }

            self.forward_hidden(next_tok, pos, &mut kv_cache, &mut hidden)?;
            pos += 1;
        }

        let tail = self.tokenizer.flush_pending(&mut pending_bytes);
        if !tail.is_empty() {
            generated.push_str(&tail);
            let _ = on_token(&tail);
        }

        Ok(InferResult {
            text: generated,
            prompt_tokens,
            completion_tokens,
            total_ms: started.elapsed().as_secs_f64() * 1000.0,
            done_reason,
        })
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

fn add_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (ss / (x.len().max(1) as f32) + eps).sqrt();
    for ((dst, &xi), &wi) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *dst = xi * inv_rms * wi;
    }
}

fn apply_rope(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
    is_neox: bool,
) {
    let half = rope_dim / 2;
    let pos_f = pos as f32;
    let dim_f = rope_dim as f32;
    for head in vec.chunks_exact_mut(head_dim).take(n_heads) {
        if is_neox {
            for i in 0..half {
                let freq = 1.0 / freq_base.powf((2 * i) as f32 / dim_f);
                let angle = pos_f * freq;
                let (sin_a, cos_a) = angle.sin_cos();
                let v0 = head[i];
                let v1 = head[i + half];
                head[i] = v0 * cos_a - v1 * sin_a;
                head[i + half] = v0 * sin_a + v1 * cos_a;
            }
        } else {
            for i in 0..half {
                let freq = 1.0 / freq_base.powf((2 * i) as f32 / dim_f);
                let angle = pos_f * freq;
                let (sin_a, cos_a) = angle.sin_cos();
                let v0 = head[2 * i];
                let v1 = head[2 * i + 1];
                head[2 * i] = v0 * cos_a - v1 * sin_a;
                head[2 * i + 1] = v0 * sin_a + v1 * cos_a;
            }
        }
    }
}

fn softmax_inplace(vals: &mut [f32]) {
    if vals.is_empty() {
        return;
    }
    let max_val = vals
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in vals.iter_mut() {
        let e = if v.is_finite() {
            (*v - max_val).exp()
        } else {
            0.0
        };
        *v = e;
        sum += e;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for v in vals.iter_mut() {
            *v *= inv;
        }
    } else {
        let u = 1.0 / (vals.len() as f32);
        vals.fill(u);
    }
}

// ---------------------------------------------------------------------------
// Sampling & XorShift64
// ---------------------------------------------------------------------------

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn apply_repeat_penalty(logits: &mut [f32], history: &[usize], penalty: f64) {
    if !penalty.is_finite() || penalty <= 1.0 {
        return;
    }
    let p = penalty as f32;
    let start = history.len().saturating_sub(64);
    let mut seen = HashSet::new();
    for &id in &history[start..] {
        if id < logits.len() && seen.insert(id) {
            if logits[id] > 0.0 {
                logits[id] /= p;
            } else {
                logits[id] *= p;
            }
        }
    }
}

fn sample_token(
    logits: &[f32],
    temperature: f64,
    top_k: usize,
    top_p: f64,
    rng: &mut XorShift64,
) -> usize {
    if logits.is_empty() {
        return 0;
    }
    if !temperature.is_finite() || temperature <= 0.0 || top_k == 1 {
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v > best_val {
                best_val = v;
                best_id = i;
            }
        }
        return best_id;
    }

    let inv_t = 1.0 / (temperature as f32);
    let mut cands: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            (
                i,
                if v.is_finite() {
                    v * inv_t
                } else {
                    f32::NEG_INFINITY
                },
            )
        })
        .collect();

    if top_k > 0 && top_k < cands.len() {
        cands.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
        cands.truncate(top_k);
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));

    let max_l = cands[0].1;
    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(cands.len());
    let mut sum = 0.0f64;
    for (id, l) in cands {
        let p = if l.is_finite() {
            f64::from((l - max_l).exp())
        } else {
            0.0
        };
        probs.push((id, p));
        sum += p;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return probs[0].0;
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    if top_p.is_finite() && top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for (_, p) in &probs {
            cum += *p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let new_sum: f64 = probs.iter().map(|(_, p)| *p).sum();
        if new_sum > 0.0 {
            for (_, p) in &mut probs {
                *p /= new_sum;
            }
        }
    }

    let r = rng.next_f64();
    let mut acc = 0.0f64;
    for &(id, p) in &probs {
        acc += p;
        if r < acc {
            return id;
        }
    }
    probs[0].0
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "neuralforge_runtime_test_{}_{}_{}",
                std::process::id(),
                id,
                tag
            ));
            fs::create_dir_all(&path).expect("create temp test dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn f32_to_f16_bits(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;
        if exp == 255 {
            if mant == 0 {
                return sign | 0x7C00;
            }
            return sign | 0x7E00;
        }
        let half_exp = exp - 127 + 15;
        if half_exp >= 31 {
            return sign | 0x7C00;
        }
        if half_exp <= 0 {
            if half_exp < -10 {
                return sign;
            }
            let m = (mant | 0x0080_0000) >> (14 - half_exp);
            return sign | (m as u16);
        }
        sign | ((half_exp as u16) << 10) | ((mant >> 13) as u16)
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

    fn push_kv_str_array(buf: &mut Vec<u8>, k: &str, items: &[&str]) {
        push_gguf_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for s in items {
            push_gguf_str(buf, s);
        }
    }

    fn push_kv_f32_array(buf: &mut Vec<u8>, k: &str, items: &[f32]) {
        push_gguf_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for &v in items {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn encode_f32_tensor(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn encode_q8_0_tensor(vals: &[f32]) -> Vec<u8> {
        assert!(vals.len().is_multiple_of(32));
        let mut out = Vec::new();
        for blk in vals.as_chunks::<32>().0 {
            let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = if amax == 0.0 { 1.0 } else { amax / 127.0 };
            out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for &v in blk {
                let q = (v / d).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
        out
    }

    fn encode_q4_0_tensor(vals: &[f32]) -> Vec<u8> {
        assert!(vals.len().is_multiple_of(32));
        let mut out = Vec::new();
        for blk in vals.as_chunks::<32>().0 {
            let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = if amax == 0.0 { 1.0 } else { amax / 7.0 };
            out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for j in 0..16 {
                let q0 = ((blk[j] / d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                let q1 = ((blk[j + 16] / d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                out.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
        out
    }

    fn build_tiny_llama_gguf() -> Vec<u8> {
        // Tiny valid LLaMA model: n_embd=32, n_heads=4, n_kv_heads=2 (GQA!), n_ff=64,
        // n_layers=1, vocab=10, context_length=64, mixing F32, Q8_0, and Q4_0 tensors!
        let n_embd = 32usize;
        let n_ff = 64usize;
        let q_dim = 32usize;
        let kv_dim = 16usize;
        let vocab_size = 10usize;

        let tokens = [
            "<unk>",
            "<s>",
            "</s>",
            "\u{2581}hello",
            "\u{2581}world",
            "\u{2581}rust",
            "!",
            "<0x41>",
            "<0x42>",
            "\u{2581}ok",
        ];
        let scores = [0.0f32; 10];

        // Deterministic synthetic weights
        let mut embd = vec![0.0f32; vocab_size * n_embd];
        for t in 0..vocab_size {
            for d in 0..n_embd {
                embd[t * n_embd + d] = ((t + 1) as f32) * 0.05 + ((d % 5) as f32) * 0.01;
            }
        }
        let ones_embd = vec![1.0f32; n_embd];
        let mut wq = vec![0.0f32; q_dim * n_embd];
        for r in 0..q_dim {
            wq[r * n_embd + (r % n_embd)] = 0.25;
        }
        let mut wk = vec![0.0f32; kv_dim * n_embd];
        for r in 0..kv_dim {
            wk[r * n_embd + (r % n_embd)] = 0.25;
        }
        let mut wv = vec![0.0f32; kv_dim * n_embd];
        for r in 0..kv_dim {
            wv[r * n_embd + (r % n_embd)] = 0.25;
        }
        let mut wo = vec![0.0f32; n_embd * q_dim];
        for r in 0..n_embd {
            wo[r * q_dim + r] = 0.25;
        }
        let w_gate = vec![0.05f32; n_ff * n_embd];
        let w_up = vec![0.05f32; n_ff * n_embd];
        let w_down = vec![0.02f32; n_embd * n_ff];
        let mut w_out = vec![0.0f32; vocab_size * n_embd];
        // Bias logits slightly toward token 4 ("▁world") and token 9 ("▁ok")
        for d in 0..n_embd {
            w_out[4 * n_embd + d] = 0.4;
            w_out[9 * n_embd + d] = 0.2;
        }

        // Tensor entries: (name, dims, ggml_type, encoded_bytes)
        let tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
            (
                "token_embd.weight",
                vec![n_embd as u64, vocab_size as u64],
                0, // F32
                encode_f32_tensor(&embd),
            ),
            (
                "blk.0.attn_norm.weight",
                vec![n_embd as u64],
                0,
                encode_f32_tensor(&ones_embd),
            ),
            (
                "blk.0.attn_q.weight",
                vec![n_embd as u64, q_dim as u64],
                8, // Q8_0
                encode_q8_0_tensor(&wq),
            ),
            (
                "blk.0.attn_k.weight",
                vec![n_embd as u64, kv_dim as u64],
                2, // Q4_0
                encode_q4_0_tensor(&wk),
            ),
            (
                "blk.0.attn_v.weight",
                vec![n_embd as u64, kv_dim as u64],
                8, // Q8_0
                encode_q8_0_tensor(&wv),
            ),
            (
                "blk.0.attn_output.weight",
                vec![q_dim as u64, n_embd as u64],
                2, // Q4_0
                encode_q4_0_tensor(&wo),
            ),
            (
                "blk.0.ffn_norm.weight",
                vec![n_embd as u64],
                0,
                encode_f32_tensor(&ones_embd),
            ),
            (
                "blk.0.ffn_gate.weight",
                vec![n_embd as u64, n_ff as u64],
                8, // Q8_0
                encode_q8_0_tensor(&w_gate),
            ),
            (
                "blk.0.ffn_up.weight",
                vec![n_embd as u64, n_ff as u64],
                0,
                encode_f32_tensor(&w_up),
            ),
            (
                "blk.0.ffn_down.weight",
                vec![n_ff as u64, n_embd as u64],
                0,
                encode_f32_tensor(&w_down),
            ),
            (
                "output_norm.weight",
                vec![n_embd as u64],
                0,
                encode_f32_tensor(&ones_embd),
            ),
            (
                "output.weight",
                vec![n_embd as u64, vocab_size as u64],
                0,
                encode_f32_tensor(&w_out),
            ),
        ];

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&14u64.to_le_bytes()); // kv_count

        push_kv_str(&mut buf, "general.architecture", "llama");
        push_kv_u32(&mut buf, "llama.block_count", 1);
        push_kv_u32(&mut buf, "llama.context_length", 64);
        push_kv_u32(&mut buf, "llama.embedding_length", n_embd as u32);
        push_kv_u32(&mut buf, "llama.attention.head_count", 4);
        push_kv_u32(&mut buf, "llama.attention.head_count_kv", 2);
        push_kv_u32(&mut buf, "llama.feed_forward_length", n_ff as u32);
        push_kv_f32(&mut buf, "llama.rope.freq_base", 10_000.0);
        push_kv_f32(&mut buf, "llama.attention.layer_norm_rms_epsilon", 1e-5);
        push_kv_str(&mut buf, "tokenizer.ggml.model", "llama");
        push_kv_str_array(&mut buf, "tokenizer.ggml.tokens", &tokens);
        push_kv_f32_array(&mut buf, "tokenizer.ggml.scores", &scores);
        push_kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 1);
        push_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 2);

        let mut offset = 0u64;
        let mut data_section = Vec::new();
        for (name, dims, ggml_type, bytes) in &tensors {
            push_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ggml_type.to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());

            data_section.extend_from_slice(bytes);
            while !data_section.len().is_multiple_of(32) {
                data_section.push(0);
            }
            offset = data_section.len() as u64;
        }

        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        buf.extend_from_slice(&data_section);
        buf
    }

    #[test]
    fn dequantization_kernels_exact_math() {
        // F16: 0.0, -1.5, 65504.0, subnormal 2^-24, +inf
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0xBE00), -1.5);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert!((f16_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
        assert!(f16_to_f32(0x7C00).is_infinite());

        // BF16: 1.0 (0x3F80), -2.0 (0xC000)
        let bf = dequantize_bf16(&[0x80, 0x3F, 0x00, 0xC0], 2).unwrap();
        assert_eq!(bf, vec![1.0, -2.0]);

        // I8 / I16 / I32
        assert_eq!(dequantize_i8(&[0xFF, 0x05], 2).unwrap(), vec![-1.0, 5.0]);
        assert_eq!(
            dequantize_i16(&(-300i16).to_le_bytes(), 1).unwrap(),
            vec![-300.0]
        );
        assert_eq!(
            dequantize_i32(&123_456i32.to_le_bytes(), 1).unwrap(),
            vec![123_456.0]
        );

        // Q8_0: d=0.5 (0x3800), q[i] = i - 16
        let mut q8_blk = Vec::with_capacity(34);
        q8_blk.extend_from_slice(&0x3800u16.to_le_bytes());
        for i in 0..32i8 {
            q8_blk.push((i - 16) as u8);
        }
        let dq8 = dequantize_q8_0(&q8_blk, 32).unwrap();
        for (i, &val) in dq8.iter().enumerate() {
            assert!((val - 0.5 * ((i as f32) - 16.0)).abs() < 1e-6);
        }

        // Q4_0: d=2.0 (0x4000), low nibble -> [0..16], high nibble -> [16..32]
        let mut q4_blk = Vec::with_capacity(18);
        q4_blk.extend_from_slice(&0x4000u16.to_le_bytes());
        for j in 0..16u8 {
            // low = 9 -> (9 - 8)*2 = +2.0; high = 5 -> (5 - 8)*2 = -6.0
            let byte = if j == 0 { 0x59 } else { 0x88 };
            q4_blk.push(byte);
        }
        let dq4 = dequantize_q4_0(&q4_blk, 32).unwrap();
        assert_eq!(dq4[0], 2.0);
        assert_eq!(dq4[16], -6.0);
        assert_eq!(dq4[1], 0.0);
        assert_eq!(dq4[17], 0.0);

        // Q4_1: d=1.0 (0x3C00), m=-2.0 (0xC000)
        let mut q4_1_blk = Vec::with_capacity(20);
        q4_1_blk.extend_from_slice(&0x3C00u16.to_le_bytes());
        q4_1_blk.extend_from_slice(&0xC000u16.to_le_bytes());
        q4_1_blk.resize(20, 0x73); // low=3 -> 3*1-2=1.0, high=7 -> 7*1-2=5.0
        let dq41 = dequantize_q4_1(&q4_1_blk, 32).unwrap();
        assert_eq!(dq41[0], 1.0);
        assert_eq!(dq41[16], 5.0);

        // Q4_K: 256 elements, d=1.0, dmin=0.5, scale[0]=2, scale[4]=4, qs[0]=0x23
        let mut q4k_blk = vec![0u8; 144];
        q4k_blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d=1.0
        q4k_blk[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // dmin=0.5
        q4k_blk[4] = 2; // sc1 = 2
        q4k_blk[8] = 4; // m1 = 4 -> min1 = 0.5 * 4 = 2.0
        q4k_blk[5] = 3; // sc2 = 3
        q4k_blk[9] = 2; // m2 = 2 -> min2 = 0.5 * 2 = 1.0
        q4k_blk[16] = 0x23; // low=3 -> 2*3 - 2 = 4.0; high=2 -> 3*2 - 1 = 5.0
        let dq4k = dequantize_q4_k(&q4k_blk, 256).unwrap();
        assert_eq!(dq4k[0], 4.0);
        assert_eq!(dq4k[32], 5.0);

        // Q6_K: 256 elements, d=0.5, scale[0]=2, ql[0]=0x05, qh[0]=0x02 (bits0..2=2 -> q1 = (5 | (2<<4)) - 32 = 37-32 = 5)
        let mut q6k_blk = vec![0u8; 210];
        q6k_blk[0] = 0x05;
        q6k_blk[128] = 0x02;
        q6k_blk[192] = 2u8;
        q6k_blk[208..210].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        let dq6k = dequantize_q6_k(&q6k_blk, 256).unwrap();
        // out[0] = 0.5 * 2 * 5 = 5.0
        assert!((dq6k[0] - 5.0).abs() < 1e-6);
    }

    #[test]
    fn model_name_validation_and_empty_listing_no_mkdir() {
        assert!(validate_model_name("llama3:8b-q4_0.v1").is_ok());
        assert!(validate_model_name("").is_err());
        assert!(validate_model_name("a..b").is_err());
        assert!(validate_model_name("a/b").is_err());
        assert!(validate_model_name(r"a\b").is_err());
        assert!(validate_model_name("bad name").is_err());
        assert!(validate_model_name(&"x".repeat(129)).is_err());

        let tmp = TempDir::new("no_mkdir");
        let missing = tmp.path().join("nonexistent_models_dir");
        assert!(!missing.exists());
        let list = list_models_in(&missing).expect("listing missing dir succeeds");
        assert!(list.is_empty());
        assert!(!missing.exists(), "list_models must not create models/");
    }

    #[test]
    fn gguf_registry_inference_embed_alias_and_delete() {
        let tmp = TempDir::new("e2e");
        let models_dir = tmp.path().join("models");
        let gguf_path = tmp.path().join("tiny_llama.gguf");
        let raw_gguf = build_tiny_llama_gguf();
        fs::write(&gguf_path, &raw_gguf).unwrap();

        // Missing file error must not leak path
        let missing = tmp.path().join("secret_missing_model_file.gguf");
        let err = import_gguf_in(&models_dir, &missing, "bad", None).unwrap_err();
        assert!(!err.contains("secret_missing_model_file"));

        let imported = import_gguf_in(
            &models_dir,
            &gguf_path,
            "tiny-llama:test",
            Some("Be concise.".to_string()),
        )
        .expect("import_gguf");
        assert_eq!(imported.kind, "gguf");
        assert_eq!(imported.architecture, "llama");
        assert_eq!(imported.size_bytes, raw_gguf.len() as u64);
        assert_eq!(imported.sha256, sha256_hex(&raw_gguf));

        let listed = list_models_in(&models_dir).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "tiny-llama:test");

        let shown = show_model_in(&models_dir, "tiny-llama:test").unwrap();
        assert!(shown["modelfile"].as_str().unwrap().contains("Be concise."));
        assert_eq!(shown["details"]["family"], "llama");
        assert_eq!(shown["entry"]["name"], "tiny-llama:test");

        // Greedy deterministic generate_stream
        let greedy = InferParams {
            temperature: Some(0.0),
            max_tokens: Some(4),
            seed: Some(7),
            ..Default::default()
        };
        let mut streamed_tokens = Vec::new();
        let res1 = generate_stream_in(
            &models_dir,
            "tiny-llama:test",
            "hello",
            &greedy,
            &mut |tok| {
                streamed_tokens.push(tok.to_string());
                true
            },
        )
        .expect("generate_stream greedy");
        assert_eq!(res1.completion_tokens, 4);
        assert_eq!(res1.done_reason, "length");
        assert!(!res1.text.is_empty());
        assert_eq!(streamed_tokens.concat(), res1.text);

        let res2 = generate_stream_in(
            &models_dir,
            "tiny-llama:test",
            "hello",
            &greedy,
            &mut |_| true,
        )
        .expect("repeat greedy");
        assert_eq!(res1.text, res2.text);

        // Early callback abort
        let mut seen = 0usize;
        let stopped = generate_stream_in(
            &models_dir,
            "tiny-llama:test",
            "hello",
            &greedy,
            &mut |_| {
                seen += 1;
                false
            },
        )
        .expect("early stop");
        assert_eq!(seen, 1);
        assert_eq!(stopped.done_reason, "stop");

        // Sampled chat_stream
        let sampled = InferParams {
            temperature: Some(0.7),
            top_k: Some(5),
            top_p: Some(0.95),
            repeat_penalty: Some(1.1),
            max_tokens: Some(3),
            seed: Some(42),
        };
        let msgs = vec![ChatMsg {
            role: "user".to_string(),
            content: "hello rust".to_string(),
        }];
        let chat_res = chat_stream_in(&models_dir, "tiny-llama:test", &msgs, &sampled, &mut |_| {
            true
        })
        .expect("chat_stream");
        assert!(chat_res.prompt_tokens > 0);
        assert_eq!(chat_res.completion_tokens, 3);

        // Embed
        let vec_emb = embed_in(&models_dir, "tiny-llama:test", "hello world").expect("embed");
        assert_eq!(vec_emb.len(), 32);
        let norm: f32 = vec_emb.iter().map(|&v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");

        // Alias + Delete
        let alias = create_alias_in(
            &models_dir,
            "tiny-alias",
            "tiny-llama:test",
            Some("Custom prompt".to_string()),
            Some(InferParams {
                temperature: Some(0.2),
                ..Default::default()
            }),
        )
        .expect("create_alias");
        assert_eq!(alias.source_path, imported.source_path);
        assert_eq!(alias.system_prompt.as_deref(), Some("Custom prompt"));
        assert_eq!(alias.parameters.temperature, Some(0.2));

        let del_alias = delete_model_in(&models_dir, "tiny-alias").expect("delete alias");
        assert_eq!(del_alias["deleted"], true);
        assert!(
            gguf_path.exists(),
            "external GGUF file must never be deleted"
        );

        let del_base = delete_model_in(&models_dir, "tiny-llama:test").expect("delete base");
        assert_eq!(del_base["deleted"], true);
        assert!(list_models_in(&models_dir).unwrap().is_empty());
    }

    #[test]
    fn tinygpt_checkpoint_registration_alias_and_shared_cleanup() {
        let tmp = TempDir::new("tinygpt_reg");
        let models_dir = tmp.path().join("models");

        let bad = json!({"format": "wrong-format"});
        assert!(register_tinygpt_in(&models_dir, "bad-gpt", &bad, None).is_err());

        let ckpt = json!({
            "format": "neuralforge-tinygpt-v1",
            "config": {"dim": 16, "layers": 1, "heads": 2, "block_size": 16},
            "vocab": [97, 98, 99],
            "weights": {"dummy": [0.1, 0.2]}
        });
        let reg = register_tinygpt_in(&models_dir, "my-gpt", &ckpt, Some("Sys".into()))
            .expect("register_tinygpt");
        assert_eq!(reg.kind, "tinygpt");
        let ckpt_path = PathBuf::from(reg.checkpoint_file.as_ref().unwrap());
        assert!(ckpt_path.exists());

        create_alias_in(&models_dir, "my-gpt-alias", "my-gpt", None, None).expect("alias tinygpt");

        delete_model_in(&models_dir, "my-gpt").expect("delete original");
        assert!(
            ckpt_path.exists(),
            "checkpoint must remain while alias references it"
        );

        delete_model_in(&models_dir, "my-gpt-alias").expect("delete alias");
        assert!(
            !ckpt_path.exists(),
            "unreferenced checkpoint should be removed after last alias is deleted"
        );
    }
}
