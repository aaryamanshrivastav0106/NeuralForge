use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::{fs, path::PathBuf};
#[derive(Clone, Debug, ValueEnum, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    Cli,
    Gui,
    Both,
}
#[derive(Clone, Debug, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Policy {
    LocalOnly,
    FreeOnly,
    AllowPaidFallback,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub version: u8,
    pub mode: Mode,
    pub policy: Policy,
    pub port: u16,
    pub model: String,
    pub enabled: bool,
    pub timeout: u64,
    pub concurrency: usize,
    pub history: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            version: 1,
            mode: Mode::Both,
            policy: Policy::LocalOnly,
            port: 11434,
            model: String::new(),
            enabled: false,
            timeout: 60,
            concurrency: 4,
            history: 100,
        }
    }
}
pub fn home() -> PathBuf {
    std::env::var_os("NEURALFORGE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(
                std::env::var_os("USERPROFILE")
                    .or_else(|| std::env::var_os("HOME"))
                    .expect("Set NEURALFORGE_HOME"),
            )
            .join(".neuralforge")
        })
}
pub fn valid_model(model: &str) -> bool {
    !model.is_empty()
        && model.len() <= 128
        && model
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.:/".contains(&b))
        && !["ghp_", "github_pat_", "sk-", "gsk_", "hf_"]
            .iter()
            .any(|s| model.starts_with(s))
}
impl Config {
    pub fn validate(&self) -> Result<(), String> {
        if self.version != 1
            || self.port < 1024
            || !(1..=300).contains(&self.timeout)
            || !(1..=16).contains(&self.concurrency)
            || self.history > 1000
            || (self.enabled && self.model.is_empty())
            || (!self.model.is_empty() && !valid_model(&self.model))
        {
            return Err("Check version 1, port 1024–65535, model ID, timeout 1–300, concurrency 1–16 and history 0–1000.".into());
        }
        Ok(())
    }
    pub fn read() -> Result<Self, String> {
        let path = home().join("config.json");
        if !path.try_exists().map_err(|e| e.to_string())? {
            return Ok(Self::default());
        }
        let c: Self = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|_| "Invalid config.json. Check the schema in README.")?;
        c.validate()?;
        Ok(c)
    }
    pub fn save(&self) -> Result<(), String> {
        self.validate()?;
        fs::create_dir_all(home()).map_err(|e| e.to_string())?;
        let tmp = home().join(format!("config-{}.tmp", rand::random::<u64>()));
        fs::write(&tmp, serde_json::to_vec_pretty(self).unwrap())
            .and_then(|_| fs::rename(tmp, home().join("config.json")))
            .map_err(|e| e.to_string())
    }
}
