use crate::{analysis, config::home};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;

fn digest(data: &[u8]) -> String {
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
    let record = json!({"version":1,"engine":env!("CARGO_PKG_VERSION"),"input_sha256":digest(text.as_bytes()),"report":report});
    let bytes = serde_json::to_vec_pretty(&record).map_err(|e| e.to_string())?;
    let id = digest(&bytes);
    let dir = home().join("reports");
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let path = dir.join(&id);
    if !path.exists() {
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
    let bytes = fs::read(home().join("reports").join(id)).map_err(|_| "Report unavailable")?;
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
