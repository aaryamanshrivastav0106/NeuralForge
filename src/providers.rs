//! Destinations are fixed at build time. The HTTP configuration never accepts credentials or URLs.
use crate::config::{Config, Policy};
use serde_json::{Map, Value, json};
use std::env;

struct ProviderTemplate {
    id: &'static str,
    name: &'static str,
    base_url: &'static str,
    key_env: &'static str,
    model_env: &'static str,
    free_env: &'static str,
    embedding_env: Option<&'static str>,
    embedding_alias: Option<&'static str>,
    free_tier_note: &'static str,
}

const TEMPLATES: &[ProviderTemplate] = &[
    ProviderTemplate {
        id: "openrouter",
        name: "OpenRouter",
        base_url: "https://openrouter.ai/api/v1",
        key_env: "NEURALFORGE_OPENROUTER_KEY",
        model_env: "NEURALFORGE_OPENROUTER_MODEL",
        free_env: "NEURALFORGE_OPENROUTER_FREE",
        embedding_env: None,
        embedding_alias: None,
        free_tier_note: "Models ending in :free are treated as free-tier; verify rate limits.",
    },
    ProviderTemplate {
        id: "groq",
        name: "Groq",
        base_url: "https://api.groq.com/openai/v1",
        key_env: "NEURALFORGE_GROQ_KEY",
        model_env: "NEURALFORGE_GROQ_MODEL",
        free_env: "NEURALFORGE_GROQ_FREE",
        embedding_env: None,
        embedding_alias: None,
        free_tier_note: "Free developer tier with rate limits; set NEURALFORGE_GROQ_FREE=1 for free-only.",
    },
    ProviderTemplate {
        id: "openai",
        name: "OpenAI",
        base_url: "https://api.openai.com/v1",
        key_env: "NEURALFORGE_OPENAI_KEY",
        model_env: "NEURALFORGE_OPENAI_MODEL",
        free_env: "NEURALFORGE_OPENAI_FREE",
        embedding_env: Some("NEURALFORGE_OPENAI_EMBEDDING"),
        embedding_alias: Some("openai-embed"),
        free_tier_note: "Paid API; verify account credits and billing limits.",
    },
    ProviderTemplate {
        id: "gemini",
        name: "Google Gemini",
        base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
        key_env: "NEURALFORGE_GEMINI_KEY",
        model_env: "NEURALFORGE_GEMINI_MODEL",
        free_env: "NEURALFORGE_GEMINI_FREE",
        embedding_env: Some("NEURALFORGE_GEMINI_EMBEDDING"),
        embedding_alias: Some("gemini-embed"),
        free_tier_note: "Free tier available on eligible models; set NEURALFORGE_GEMINI_FREE=1 for free-only.",
    },
    ProviderTemplate {
        id: "mistral",
        name: "Mistral",
        base_url: "https://api.mistral.ai/v1",
        key_env: "NEURALFORGE_MISTRAL_KEY",
        model_env: "NEURALFORGE_MISTRAL_MODEL",
        free_env: "NEURALFORGE_MISTRAL_FREE",
        embedding_env: None,
        embedding_alias: None,
        free_tier_note: "Free experiment tier may be available; set NEURALFORGE_MISTRAL_FREE=1 for free-only.",
    },
    ProviderTemplate {
        id: "cerebras",
        name: "Cerebras",
        base_url: "https://api.cerebras.ai/v1",
        key_env: "NEURALFORGE_CEREBRAS_KEY",
        model_env: "NEURALFORGE_CEREBRAS_MODEL",
        free_env: "NEURALFORGE_CEREBRAS_FREE",
        embedding_env: None,
        embedding_alias: None,
        free_tier_note: "Free developer tier with rate limits; set NEURALFORGE_CEREBRAS_FREE=1 for free-only.",
    },
    ProviderTemplate {
        id: "cohere",
        name: "Cohere",
        base_url: "https://api.cohere.ai/compatibility/v1",
        key_env: "NEURALFORGE_COHERE_KEY",
        model_env: "NEURALFORGE_COHERE_MODEL",
        free_env: "NEURALFORGE_COHERE_FREE",
        embedding_env: None,
        embedding_alias: None,
        free_tier_note: "Trial key tier with rate limits; set NEURALFORGE_COHERE_FREE=1 for free-only.",
    },
    ProviderTemplate {
        id: "huggingface",
        name: "Hugging Face",
        base_url: "https://router.huggingface.co/v1",
        key_env: "NEURALFORGE_HUGGINGFACE_KEY",
        model_env: "NEURALFORGE_HUGGINGFACE_MODEL",
        free_env: "NEURALFORGE_HUGGINGFACE_FREE",
        embedding_env: None,
        embedding_alias: None,
        free_tier_note: "Monthly free inference credits may apply; set NEURALFORGE_HUGGINGFACE_FREE=1 for free-only.",
    },
    ProviderTemplate {
        id: "nvidia",
        name: "NVIDIA NIM",
        base_url: "https://integrate.api.nvidia.com/v1",
        key_env: "NEURALFORGE_NVIDIA_KEY",
        model_env: "NEURALFORGE_NVIDIA_MODEL",
        free_env: "NEURALFORGE_NVIDIA_FREE",
        embedding_env: None,
        embedding_alias: None,
        free_tier_note: "Free developer credits may apply; set NEURALFORGE_NVIDIA_FREE=1 for free-only.",
    },
];

#[derive(Clone)]
pub struct Route {
    pub alias: &'static str,
    pub model: String,
    pub base: String,
    pub key_var: Option<&'static str>,
    pub embedding: bool,
    pub free: bool,
}
impl Route {
    pub fn describe(&self) -> Value {
        json!({"id":self.alias,"object":"model","created":0,"owned_by":if self.key_var.is_some(){self.alias}else{"loopback"},"upstream":self.model,"destination":self.base,"pricing":if self.key_var.is_none(){"local"}else if self.free{"free variant · verify limits"}else{"verify provider tier · may be paid"},"operation":if self.key_var.is_none(){"provider dependent"}else if self.embedding{"embeddings"}else{"chat"}})
    }
    pub fn local(c: &Config) -> Self {
        Self {
            alias: "local",
            model: c.model.clone(),
            base: format!("http://127.0.0.1:{}/v1", c.port),
            key_var: None,
            embedding: false,
            free: true,
        }
    }
    fn allowed(&self, policy: &Policy) -> bool {
        self.key_var.is_none()
            || match policy {
                Policy::LocalOnly => false,
                Policy::FreeOnly => self.free,
                Policy::AllowPaidFallback => true,
            }
    }
}

fn valid_key(key: &str) -> bool {
    !key.is_empty() && key.bytes().all(|b| b.is_ascii_graphic())
}

fn is_free(alias: &str, model: &str, free_flag: Option<&str>) -> bool {
    (alias == "openrouter" && model.ends_with(":free"))
        || free_flag.is_some_and(|v| {
            let trimmed = v.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
        })
}

fn cloud_with<F: Fn(&str) -> Option<String>>(get: F) -> Vec<Route> {
    let mut routes = Vec::new();
    for t in TEMPLATES {
        let Some(key) = get(t.key_env) else {
            continue;
        };
        if !valid_key(&key) {
            continue;
        }
        let free_flag = get(t.free_env);
        if let Some(model) = get(t.model_env)
            && crate::config::valid_model(&model)
            && model != key
        {
            let free = is_free(t.id, &model, free_flag.as_deref());
            routes.push(Route {
                alias: t.id,
                model,
                base: t.base_url.into(),
                key_var: Some(t.key_env),
                embedding: false,
                free,
            });
        }
        if let Some(emb_env) = t.embedding_env
            && let Some(emb_alias) = t.embedding_alias
            && let Some(model) = get(emb_env)
            && crate::config::valid_model(&model)
            && model != key
        {
            let free = is_free(t.id, &model, free_flag.as_deref());
            routes.push(Route {
                alias: emb_alias,
                model,
                base: t.base_url.into(),
                key_var: Some(t.key_env),
                embedding: true,
                free,
            });
        }
    }
    routes
}

fn cloud() -> Vec<Route> {
    cloud_with(|name| env::var(name).ok())
}

fn catalog_info_with<F: Fn(&str) -> Option<String>>(c: &Config, get: F) -> Value {
    let routes = cloud_with(get);
    let items: Vec<Value> = TEMPLATES
        .iter()
        .map(|t| {
            let matching: Vec<&Route> = routes
                .iter()
                .filter(|r| r.alias == t.id || t.embedding_alias.is_some_and(|ea| r.alias == ea))
                .collect();
            let configured = !matching.is_empty();
            let enabled_under_policy = matching.iter().any(|r| r.allowed(&c.policy));
            let mut obj = Map::new();
            obj.insert("id".into(), json!(t.id));
            obj.insert("name".into(), json!(t.name));
            obj.insert("base_url".into(), json!(t.base_url));
            obj.insert("key_env".into(), json!(t.key_env));
            obj.insert("model_env".into(), json!(t.model_env));
            obj.insert("free_env".into(), json!(t.free_env));
            if let Some(emb_env) = t.embedding_env {
                obj.insert("embedding_env".into(), json!(emb_env));
            }
            obj.insert("configured".into(), json!(configured));
            obj.insert("enabled_under_policy".into(), json!(enabled_under_policy));
            obj.insert("free_tier_note".into(), json!(t.free_tier_note));
            Value::Object(obj)
        })
        .collect();
    Value::Array(items)
}

pub fn catalog_info(c: &Config) -> Value {
    catalog_info_with(c, |name| env::var(name).ok())
}

pub fn available(c: &Config) -> Vec<Route> {
    let mut routes = vec![];
    if c.enabled {
        routes.push(Route::local(c))
    }
    if let Ok(raw) = env::var("NEURALFORGE_BACKUP_PORT")
        && let Ok(port) = raw.parse::<u16>()
        && port >= 1024
        && port != c.port
        && let Ok(model) = env::var("NEURALFORGE_BACKUP_MODEL")
        && crate::config::valid_model(&model)
    {
        routes.push(Route {
            alias: "backup",
            model,
            base: format!("http://127.0.0.1:{port}/v1"),
            key_var: None,
            embedding: false,
            free: true,
        })
    }
    routes.extend(cloud().into_iter().filter(|r| r.allowed(&c.policy)));
    routes
}
pub fn chain(c: &Config) -> Vec<Route> {
    let routes = available(c);
    let mut selected: Vec<Route> = vec![];
    for name in env::var("NEURALFORGE_CHAIN")
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
    {
        if let Some(r) = routes.iter().find(|r| r.alias == name && !r.embedding)
            && !selected.iter().any(|s| s.alias == name)
        {
            selected.push(r.clone())
        }
    }
    selected
}

fn rotate_chain(mut routes: Vec<Route>, strategy: &str, counter: usize) -> Vec<Route> {
    if routes.len() > 1 && strategy.trim().eq_ignore_ascii_case("round-robin") {
        let shift = counter % routes.len();
        routes.rotate_left(shift);
    }
    routes
}

pub fn chain_ordered(c: &Config, counter: usize) -> Vec<Route> {
    let strategy = env::var("NEURALFORGE_CHAIN_STRATEGY").unwrap_or_default();
    rotate_chain(chain(c), &strategy, counter)
}

pub fn models(c: &Config) -> Value {
    let mut data = vec![
        json!({"id":"mock","object":"model","created":0,"owned_by":"neuralforge","operation":"offline echo and byte histogram"}),
    ];
    data.extend(available(c).iter().map(Route::describe));
    let chain = chain(c);
    if !chain.is_empty() {
        data.push(json!({"id":"auto","object":"model","created":0,"owned_by":"neuralforge","operation":"chat","routes":chain.iter().map(Route::describe).collect::<Vec<_>>() }))
    }
    for m in crate::runtime::list_models().unwrap_or_default() {
        data.push(json!({
            "id": m.name,
            "object": "model",
            "created": 0,
            "owned_by": "neuralforge-native",
            "kind": m.kind,
            "architecture": m.architecture,
            "quant": m.quant,
            "operation": "chat",
        }));
    }
    json!({"object":"list","data":data})
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn policy_boundaries() {
        let mut route = Route::local(&Config::default());
        assert!(route.allowed(&Policy::LocalOnly));
        route.key_var = Some("unused");
        assert!(!route.allowed(&Policy::LocalOnly));
        assert!(route.allowed(&Policy::FreeOnly));
        route.free = false;
        assert!(!route.allowed(&Policy::FreeOnly));
        assert!(route.allowed(&Policy::AllowPaidFallback));
    }

    #[test]
    fn templates_all_https_and_unique() {
        let mut ids = std::collections::HashSet::new();
        for t in TEMPLATES {
            assert!(t.base_url.starts_with("https://"), "{}", t.id);
            assert!(ids.insert(t.id), "duplicate id {}", t.id);
        }
        for expected in [
            "openrouter",
            "groq",
            "openai",
            "gemini",
            "mistral",
            "cerebras",
            "cohere",
            "huggingface",
            "nvidia",
        ] {
            assert!(ids.contains(expected), "missing template {expected}");
        }
    }

    #[test]
    fn free_env_and_gemini_embedding_boundaries() {
        let mut vars = HashMap::new();
        vars.insert("NEURALFORGE_GROQ_KEY", "test_groq_secret_value");
        vars.insert("NEURALFORGE_GROQ_MODEL", "llama-fixture");
        vars.insert("NEURALFORGE_OPENROUTER_KEY", "test_or_secret_value");
        vars.insert("NEURALFORGE_OPENROUTER_MODEL", "demo/model:free");
        vars.insert("NEURALFORGE_GEMINI_KEY", "test_gemini_secret_value");
        vars.insert("NEURALFORGE_GEMINI_MODEL", "gemini-2.5-flash");
        vars.insert("NEURALFORGE_GEMINI_EMBEDDING", "text-embedding-004");
        vars.insert("NEURALFORGE_MISTRAL_KEY", "test_mistral_secret_value");
        vars.insert("NEURALFORGE_MISTRAL_MODEL", "mistral-small");
        vars.insert("NEURALFORGE_MISTRAL_FREE", "1");
        vars.insert("NEURALFORGE_CEREBRAS_KEY", "test_cerebras_secret_value");
        vars.insert("NEURALFORGE_CEREBRAS_MODEL", "cerebras-fixture");
        vars.insert("NEURALFORGE_COHERE_KEY", "test_cohere_secret_value");
        vars.insert("NEURALFORGE_COHERE_MODEL", "cohere-fixture");
        vars.insert("NEURALFORGE_HUGGINGFACE_KEY", "test_hf_secret_value");
        vars.insert("NEURALFORGE_HUGGINGFACE_MODEL", "org/model");
        vars.insert("NEURALFORGE_NVIDIA_KEY", "test_nvidia_secret_value");
        vars.insert("NEURALFORGE_NVIDIA_MODEL", "nv/model");

        let lookup = |k: &str| vars.get(k).map(|s| (*s).to_owned());
        let routes = cloud_with(lookup);
        let by_alias = |a: &str| routes.iter().find(|r| r.alias == a).expect(a);

        assert!(by_alias("openrouter").free);
        assert!(!by_alias("groq").free);
        assert!(!by_alias("gemini").free);
        assert!(by_alias("gemini-embed").embedding);
        assert!(!by_alias("gemini-embed").free);
        assert!(by_alias("mistral").free);
        assert!(!by_alias("cerebras").free);
        assert!(!by_alias("cohere").free);
        assert!(!by_alias("huggingface").free);
        assert!(!by_alias("nvidia").free);

        vars.insert("NEURALFORGE_GEMINI_FREE", "true");
        let routes_free = cloud_with(|k| vars.get(k).map(|s| (*s).to_owned()));
        assert!(
            routes_free
                .iter()
                .find(|r| r.alias == "gemini")
                .unwrap()
                .free
        );
        assert!(
            routes_free
                .iter()
                .find(|r| r.alias == "gemini-embed")
                .unwrap()
                .free
        );

        let desc = by_alias("groq").describe();
        assert_eq!(desc["pricing"], "verify provider tier · may be paid");
        assert_eq!(
            by_alias("openrouter").describe()["pricing"],
            "free variant · verify limits"
        );
    }

    #[test]
    fn catalog_info_never_leaks_keys_and_tracks_policy() {
        let secret = "super_secret_provider_token_12345";
        let mut vars = HashMap::new();
        vars.insert("NEURALFORGE_GROQ_KEY", secret);
        vars.insert("NEURALFORGE_GROQ_MODEL", "fixture");
        vars.insert("NEURALFORGE_GEMINI_KEY", secret);
        vars.insert("NEURALFORGE_GEMINI_EMBEDDING", "text-embedding-004");
        vars.insert("NEURALFORGE_MISTRAL_KEY", secret);
        vars.insert("NEURALFORGE_MISTRAL_MODEL", "mistral-small");
        vars.insert("NEURALFORGE_MISTRAL_FREE", "1");

        let lookup = |k: &str| vars.get(k).map(|s| (*s).to_owned());
        let cfg = Config {
            policy: Policy::FreeOnly,
            ..Config::default()
        };
        let info = catalog_info_with(&cfg, lookup);
        let serialized = info.to_string();
        assert!(!serialized.contains(secret));

        let arr = info.as_array().unwrap();
        assert_eq!(arr.len(), TEMPLATES.len());

        let find = |id: &str| arr.iter().find(|item| item["id"] == id).unwrap();
        assert_eq!(find("groq")["configured"], true);
        assert_eq!(find("groq")["enabled_under_policy"], false);
        assert_eq!(find("gemini")["configured"], true);
        assert_eq!(find("gemini")["enabled_under_policy"], false);
        assert_eq!(
            find("gemini")["embedding_env"],
            "NEURALFORGE_GEMINI_EMBEDDING"
        );
        assert_eq!(find("mistral")["configured"], true);
        assert_eq!(find("mistral")["enabled_under_policy"], true);
        assert_eq!(find("nvidia")["configured"], false);
        assert_eq!(find("nvidia")["enabled_under_policy"], false);
        assert!(find("nvidia").get("embedding_env").is_none());
    }

    #[test]
    fn chain_ordered_round_robin_and_priority() {
        let mk = |alias: &'static str| Route {
            alias,
            model: "m".into(),
            base: "https://example.invalid/v1".into(),
            key_var: Some("K"),
            embedding: false,
            free: true,
        };
        let base = vec![mk("a"), mk("b"), mk("c")];
        let aliases = |v: Vec<Route>| v.into_iter().map(|r| r.alias).collect::<Vec<_>>();

        assert_eq!(
            aliases(rotate_chain(base.clone(), "priority", 2)),
            vec!["a", "b", "c"]
        );
        assert_eq!(
            aliases(rotate_chain(base.clone(), "", 1)),
            vec!["a", "b", "c"]
        );
        assert_eq!(
            aliases(rotate_chain(base.clone(), "round-robin", 0)),
            vec!["a", "b", "c"]
        );
        assert_eq!(
            aliases(rotate_chain(base.clone(), "round-robin", 1)),
            vec!["b", "c", "a"]
        );
        assert_eq!(
            aliases(rotate_chain(base.clone(), "ROUND-ROBIN", 2)),
            vec!["c", "a", "b"]
        );
        assert_eq!(
            aliases(rotate_chain(base, "round-robin", 3)),
            vec!["a", "b", "c"]
        );
    }
}
