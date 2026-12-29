use crate::{analysis, config::home};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
pub fn digest(data: &[u8]) -> String {
    use std::fmt::Write;
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(data) {
        write!(&mut hex, "{byte:02x}").unwrap();
    }
    hex
}
fn valid(id: &str) -> bool {
    id.len() == 64 && id.bytes().all(|x| x.is_ascii_hexdigit())
}
pub fn run(kind: &str, text: &str, save: bool) -> Result<Value, String> {
    let report = analysis::analyze(kind, text)?;
    if !save {
        return Ok(report);
    }
    save_report(kind, &digest(text.as_bytes()), report)
}
pub fn sanitize(report: &mut Value) {
    match report {
        Value::Object(map) => {
            if map.get("kind").and_then(Value::as_str) == Some("context") {
                map.remove("token_preview");
            }
            for item in map.values_mut() {
                sanitize(item)
            }
        }
        Value::Array(values) => {
            for item in values {
                sanitize(item)
            }
        }
        _ => (),
    }
}
pub fn save_report(kind: &str, input_id: &str, mut report: Value) -> Result<Value, String> {
    sanitize(&mut report);
    let record = json!({"version":2,"engine":env!("CARGO_PKG_VERSION"),"kind":kind,"created_ms":std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis() as u64,"input_sha256":input_id,"report":report});
    let bytes = serde_json::to_vec_pretty(&record).map_err(|e| e.to_string())?;
    if bytes.len() > 4 * 1024 * 1024 {
        return Err("Report exceeds 4 MiB".into());
    }
    let raw = String::from_utf8_lossy(&bytes);
    if [
        "ghp_",
        "github_pat_",
        "sk-proj-",
        "sk-or-",
        "Bearer ",
        "-----BEGIN PRIVATE KEY",
        "gsk_",
        "hf_",
        "xoxb-",
        "AKIA",
    ]
    .iter()
    .any(|p| raw.contains(p))
        || std::env::vars_os().any(|(k, v)| {
            k.to_string_lossy().starts_with("NEURALFORGE_")
                && k.to_string_lossy().ends_with("_KEY")
                && v.len() >= 8
                && raw.contains(v.to_string_lossy().as_ref())
        })
    {
        return Err("Remove credentials from labels before saving".into());
    }
    let id = digest(&bytes);
    let dir = home().join("reports");
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let path = dir.join(&id);
    if !path.exists() {
        if list()?.as_array().unwrap().len() >= 1000 {
            return Err("Report limit reached. Archive old reports before saving more.".into());
        }
        let tmp = dir.join(format!("{}.tmp", rand::random::<u128>()));
        fs::write(&tmp, bytes)
            .and_then(|_| fs::rename(tmp, path))
            .map_err(|e| e.to_string())?;
    }
    read(&id)?;
    Ok(json!({"id":id,"record":record}))
}
pub fn read(id: &str) -> Result<Value, String> {
    if !valid(id) {
        return Err("Expected a SHA-256 report ID".into());
    }
    let path = home().join("reports").join(id);
    let meta = fs::symlink_metadata(&path).map_err(|_| "Report unavailable")?;
    if !meta.is_file() || meta.len() > 4 * 1024 * 1024 {
        return Err("Not a supported report file".into());
    }
    let bytes = fs::read(path).map_err(|_| "Report unavailable")?;
    if digest(&bytes) != id {
        return Err("Report integrity check failed".into());
    }
    serde_json::from_slice(&bytes).map_err(|_| "Invalid report".into())
}
pub fn list() -> Result<Value, String> {
    let dir = home().join("reports");
    let mut ids = vec![];
    if dir.exists() {
        for file in fs::read_dir(dir).map_err(|e| e.to_string())?.flatten() {
            let name = file.file_name().to_string_lossy().to_string();
            if valid(&name) {
                ids.push(name)
            }
        }
    }
    ids.sort();
    Ok(json!(ids))
}

// The list view reads a bounded prefix. Selecting an item always verifies the whole file.
pub fn index() -> Result<Value, String> {
    use std::io::Read;
    let mut entries = Vec::new();
    let Value::Array(ids) = list()? else {
        unreachable!()
    };
    for item in ids.into_iter().take(1000) {
        let Some(id) = item.as_str() else { continue };
        let path = home().join("reports").join(id);
        if !fs::symlink_metadata(&path).is_ok_and(|m| m.is_file()) {
            continue;
        }
        let Ok(file) = fs::File::open(path) else {
            continue;
        };
        let mut prefix = vec![];
        if file.take(512).read_to_end(&mut prefix).is_err() {
            continue;
        }
        let header = String::from_utf8_lossy(&prefix);
        let field = |name: &str| {
            header
                .lines()
                .find_map(|line| line.strip_prefix(&format!("  \"{name}\": ")))
                .map(|s| s.trim_end_matches(',').trim_matches('"'))
        };
        let kind = field("kind")
            .filter(|s| {
                *s == "benchmark" || *s == "model-evaluation" || analysis::TOOLS.contains(s)
            })
            .unwrap_or("report");
        let at = field("created_ms")
            .and_then(|x| x.parse::<u64>().ok())
            .unwrap_or_default();
        entries.push(json!({"id":id,"kind":kind,"at":at}))
    }
    entries.sort_by_key(|v| std::cmp::Reverse(v["at"].as_u64()));
    Ok(json!(entries))
}
