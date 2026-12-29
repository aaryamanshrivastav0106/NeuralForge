use crate::{analysis, artifacts};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub fn tokenize(text: &str, encoding: &str, window: usize) -> Result<Value, String> {
    if text.len() > 262144 || !(1..=10_000_000).contains(&window) {
        return Err("Use up to 256 KiB and a window of 1–10000000 tokens".into());
    }
    let bpe = match encoding {
        "cl100k_base" => tiktoken_rs::cl100k_base_singleton(),
        "o200k_base" => tiktoken_rs::o200k_base_singleton(),
        _ => return Err("Choose cl100k_base or o200k_base".into()),
    };
    let count = bpe.encode_ordinary(text).len();
    Ok(
        json!({"kind":"tokenizer","encoding":encoding,"tokens":count,"window":window,"remaining":window.saturating_sub(count),"over_budget":count.saturating_sub(window),"percent":100.0*count as f64/window as f64,"bytes":text.len(),"scope":"plain text without chat framing"}),
    )
}
pub fn analyze(kind: &str, text: &str) -> Result<Value, String> {
    match kind {
        "tokenizer" => {
            let v: Value = serde_json::from_str(text)
                .map_err(|_| "Expected JSON with text, encoding and window")?;
            let window = usize::try_from(v["window"].as_u64().ok_or("Missing token window")?)
                .map_err(|_| "Token window out of range")?;
            tokenize(
                v["text"].as_str().ok_or("Missing text")?,
                v["encoding"].as_str().ok_or("Missing encoding")?,
                window,
            )
        }
        "fusion" => fusion(text),
        "manifest" => manifest(text),
        "pipeline" => pipeline(text),
        _ => Err("Unknown analysis".into()),
    }
}
fn fusion(text: &str) -> Result<Value, String> {
    let lists: Vec<Vec<String>> =
        serde_json::from_str(text).map_err(|_| "Provide an array of ranked ID lists")?;
    if !(2..=16).contains(&lists.len()) {
        return Err("Need 2–16 rankings".into());
    }
    let mut scores = BTreeMap::new();
    for list in &lists {
        if list.is_empty() || list.len() > 1000 {
            return Err("Each ranking needs 1–1000 results".into());
        }
        let mut seen = std::collections::HashSet::new();
        for (index, id) in list.iter().enumerate() {
            if !safe_id(id) || !seen.insert(id) {
                return Err("Use distinct short document IDs per ranking".into());
            }
            *scores.entry(id).or_insert(0.0_f64) += 1.0 / (61 + index) as f64;
        }
    }
    let mut ranked: Vec<_> = scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok(
        json!({"kind":"fusion","method":"reciprocal rank fusion","offset":60,"rankings":lists.len(),"unique":ranked.len(),"top":ranked.iter().take(50).map(|(id,score)|json!({"id":id,"score":score})).collect::<Vec<_>>() }),
    )
}
fn safe_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u8,
    name: String,
    permissions: Vec<String>,
    analysis: String,
}
fn manifest(text: &str) -> Result<Value, String> {
    let m: Manifest = serde_json::from_str(text)
        .map_err(|_| "Expected version, name, permissions and analysis only")?;
    if m.version != 1
        || !safe_id(&m.name)
        || m.permissions != ["input:read"]
        || !analysis::TOOLS.contains(&m.analysis.as_str())
        || matches!(m.analysis.as_str(), "pipeline" | "manifest")
    {
        return Err("Only v1 built-in analysis manifests with input:read are accepted".into());
    }
    Ok(json!({"kind":"manifest","valid":true,"enabled":false,"analysis":m.analysis,"name":m.name}))
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Flow {
    steps: Vec<String>,
    input: String,
}
fn pipeline(text: &str) -> Result<Value, String> {
    let flow: Flow =
        serde_json::from_str(text).map_err(|_| "Expected steps array and input string")?;
    if !(1..=8).contains(&flow.steps.len())
        || flow.steps.iter().any(|s| {
            !analysis::TOOLS.contains(&s.as_str()) || matches!(s.as_str(), "pipeline" | "manifest")
        })
    {
        return Err("Provide 1–8 built-in analysis names without nested pipelines".into());
    }
    let mut steps = vec![];
    let mut size = 0;
    for (i, name) in flow.steps.iter().enumerate() {
        let mut report = analysis::analyze(name, &flow.input)
            .map_err(|e| format!("Step {} ({name}): {e}", i + 1))?;
        artifacts::sanitize(&mut report);
        size += serde_json::to_vec(&report)
            .map_err(|_| "Invalid step result")?
            .len();
        if size > 4 * 1024 * 1024 {
            return Err("Pipeline results exceed 4 MiB".into());
        }
        steps.push(json!({"analysis":name,"report":report}));
    }
    Ok(
        json!({"kind":"pipeline","steps":steps,"input_sha256":artifacts::digest(flow.input.as_bytes())}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn counts() {
        assert_eq!(
            tokenize("hello world", "cl100k_base", 1).unwrap()["over_budget"],
            1
        );
        assert_eq!(tokenize("", "o200k_base", 20).unwrap()["tokens"], 0);
        assert!(tokenize("a", "unknown", 10).is_err());
        assert!(tokenize("a", "cl100k_base", 0).is_err())
    }
    #[test]
    fn rankings() {
        assert_eq!(
            fusion(r#"[["a","b"],["b","c"]]"#).unwrap()["top"][0]["id"],
            "b"
        );
        assert!(fusion(r#"[["a","a"],["b"]]"#).is_err())
    }
    #[test]
    fn no_code() {
        assert!(
            manifest(r#"{"version":1,"permissions":["network"],"analysis":"context","name":"x"}"#)
                .is_err()
        );
        assert_eq!(
            manifest(
                r#"{"version":1,"permissions":["input:read"],"analysis":"context","name":"x"}"#
            )
            .unwrap()["enabled"],
            false
        );
        assert!(pipeline(r#"{"steps":["pipeline"],"input":""}"#).is_err());
        assert!(
            !pipeline(r#"{"steps":["context","dataset"],"input":"private"}"#)
                .unwrap()
                .to_string()
                .contains("private")
        )
    }
}
