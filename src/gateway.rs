pub use crate::providers::models;
use crate::providers::{self, Route};
use crate::runtime::{ChatMsg, InferParams, InferResult};
use crate::trainer::{GptConfig, MlpConfig};
use crate::{Gateway, config::*};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{delete, get, post},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs,
    io::Write as _,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use subtle::ConstantTimeEq;
use tokio::sync::Semaphore;
type Reply = Result<Response, ApiError>;
struct ApiError(u16, String);
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (StatusCode::from_u16(self.0).unwrap(),Json(json!({"error":{"message":self.1,"type":"neuralforge_error","code":self.0,"param":null}}))).into_response()
    }
}
fn bad(s: impl Into<String>) -> ApiError {
    ApiError(400, s.into())
}
fn upstream() -> ApiError {
    ApiError(
        502,
        "Provider request failed. Check the server, model and timeout.".into(),
    )
}
struct App {
    config: Mutex<Config>,
    key: String,
    started: Instant,
    inference: Option<String>,
    port: u16,
    client: reqwest::Client,
    slots: Arc<Semaphore>,
    discovery: Mutex<Option<(Instant, u16, Value)>>,
    rr: AtomicUsize,
}
type Shared = Arc<App>;
impl App {
    fn new(c: Config, key: String, port: u16) -> Shared {
        Arc::new(App {
            discovery: Mutex::new(None),
            slots: Arc::new(Semaphore::new(c.concurrency)),
            config: Mutex::new(c),
            inference: std::env::var("NEURALFORGE_INFERENCE_KEY").ok(),
            key,
            started: Instant::now(),
            port,
            client: reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .unwrap(),
            rr: AtomicUsize::new(0),
        })
    }
    fn snapshot(&self, c: Config) -> Shared {
        Arc::new(App {
            discovery: Mutex::new(None),
            slots: Arc::new(Semaphore::new(c.concurrency)),
            config: Mutex::new(c),
            inference: None,
            key: String::new(),
            started: Instant::now(),
            port: self.port,
            client: self.client.clone(),
            rr: AtomicUsize::new(0),
        })
    }
    fn config(&self) -> Config {
        self.config.lock().unwrap().clone()
    }
    fn record(&self, entry: Value) {
        let keep = self.config().history;
        if keep == 0 {
            return;
        }
        let Ok(_guard) = lock_usage() else {
            eprintln!("Cannot lock usage file");
            return;
        };
        let Value::Array(mut log) = history() else {
            return;
        };
        log.push(entry);
        let trim = log.len().saturating_sub(keep);
        log.drain(..trim);
        let path = home().join("usage.json");
        let tmp = home().join(format!("usage-{}.tmp", rand::random::<u64>()));
        if fs::create_dir_all(home())
            .and_then(|_| fs::write(&tmp, serde_json::to_vec(&log).unwrap()))
            .and_then(|_| fs::rename(tmp, path))
            .is_err()
        {
            eprintln!("Cannot persist usage metadata")
        }
    }
}
fn lock_usage() -> std::io::Result<fs::File> {
    fs::create_dir_all(home())?;
    let file = fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(home().join("usage.lock"))?;
    file.lock()?;
    Ok(file)
}
pub fn history() -> Value {
    fs::read(home().join("usage.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .filter(Value::is_array)
        .unwrap_or(json!([]))
}
pub fn clear_usage() -> Result<Value, String> {
    let _guard = lock_usage().map_err(|_| "Cannot lock usage file".to_string())?;
    let path = home().join("usage.json");
    let tmp = home().join(format!("usage-{}.tmp", rand::random::<u64>()));
    fs::create_dir_all(home())
        .and_then(|_| fs::write(&tmp, b"[]"))
        .and_then(|_| fs::rename(&tmp, path))
        .map_err(|_| {
            let _ = fs::remove_file(&tmp);
            "Cannot clear usage metadata".to_string()
        })?;
    Ok(json!({"cleared": true}))
}
fn latency_summary(mut times: Vec<f64>) -> (Option<f64>, Option<f64>, Option<f64>) {
    if times.is_empty() {
        return (None, None, None);
    }
    times.sort_by(f64::total_cmp);
    let n = times.len();
    let p50 = (times[n / 2] + times[(n - 1) / 2]) / 2.0;
    let p95 = times[(n * 95).div_ceil(100) - 1];
    let mean = times.iter().sum::<f64>() / n as f64;
    (Some(p50), Some(p95), Some(mean))
}
fn aggregate_stats(log: &Value) -> Value {
    let entries = log.as_array().map(Vec::as_slice).unwrap_or(&[]);
    let mut total_requests: u64 = 0;
    let mut failures: u64 = 0;
    let mut fallback_requests: u64 = 0;
    let mut stream_requests: u64 = 0;
    let mut total_tokens: u64 = 0;
    let mut prompt_tokens: u64 = 0;
    let mut completion_tokens: u64 = 0;
    let mut all_times: Vec<f64> = Vec::new();
    struct RouteAgg {
        requests: u64,
        errors: u64,
        tokens: u64,
        times: Vec<f64>,
    }
    let mut routes: BTreeMap<String, RouteAgg> = BTreeMap::new();
    for entry in entries {
        total_requests = total_requests.saturating_add(1);
        let is_err = entry["status"].as_u64().is_some_and(|s| s >= 400);
        if is_err {
            failures = failures.saturating_add(1);
        }
        let is_fallback = entry["fallback_used"] == true
            || entry["attempts"].as_array().is_some_and(|a| a.len() > 1);
        if is_fallback {
            fallback_requests = fallback_requests.saturating_add(1);
        }
        if entry["stream"] == true {
            stream_requests = stream_requests.saturating_add(1);
        }
        let tok = entry["tokens"].as_u64().unwrap_or(0);
        total_tokens = total_tokens.saturating_add(tok);
        prompt_tokens = prompt_tokens.saturating_add(entry["prompt_tokens"].as_u64().unwrap_or(0));
        completion_tokens =
            completion_tokens.saturating_add(entry["completion_tokens"].as_u64().unwrap_or(0));
        let ms = entry["ms"].as_f64().filter(|x| x.is_finite() && *x >= 0.0);
        if let Some(m) = ms {
            all_times.push(m);
        }
        let route_name = entry["model"].as_str().unwrap_or("unknown").to_owned();
        let agg = routes.entry(route_name).or_insert(RouteAgg {
            requests: 0,
            errors: 0,
            tokens: 0,
            times: Vec::new(),
        });
        agg.requests = agg.requests.saturating_add(1);
        if is_err {
            agg.errors = agg.errors.saturating_add(1);
        }
        agg.tokens = agg.tokens.saturating_add(tok);
        if let Some(m) = ms {
            agg.times.push(m);
        }
    }
    let error_rate = if total_requests == 0 {
        0.0
    } else {
        failures as f64 / total_requests as f64
    };
    let (p50_ms, p95_ms, mean_ms) = latency_summary(all_times);
    let mut by_route: Vec<Value> = routes
        .into_iter()
        .map(|(route, agg)| {
            let rate = if agg.requests == 0 {
                0.0
            } else {
                agg.errors as f64 / agg.requests as f64
            };
            let (rp50, rp95, rmean) = latency_summary(agg.times);
            json!({
                "route": route,
                "requests": agg.requests,
                "errors": agg.errors,
                "error_rate": rate,
                "p50_ms": rp50,
                "p95_ms": rp95,
                "mean_ms": rmean,
                "tokens": agg.tokens,
            })
        })
        .collect();
    by_route.sort_by(|a, b| {
        b["requests"]
            .as_u64()
            .unwrap_or(0)
            .cmp(&a["requests"].as_u64().unwrap_or(0))
            .then_with(|| a["route"].as_str().cmp(&b["route"].as_str()))
    });
    json!({
        "total_requests": total_requests,
        "failures": failures,
        "error_rate": error_rate,
        "fallback_requests": fallback_requests,
        "stream_requests": stream_requests,
        "total_tokens": total_tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "mean_ms": mean_ms,
        "by_route": by_route,
    })
}
pub fn stats() -> Value {
    aggregate_stats(&history())
}
async fn guard(State(a): State<Shared>, r: Request, next: Next) -> Response {
    let host = format!("127.0.0.1:{}", a.port);
    let headers = r.headers().clone();
    let header = |name: &str| {
        headers
            .get(name)
            .and_then(|h| h.to_str().ok())
            .unwrap_or("")
    };
    if header("host") != host
        || (r.headers().contains_key("origin") && header("origin") != format!("http://{host}"))
    {
        return ApiError(403, "Use the loopback URL printed at startup".into()).into_response();
    }
    let public = matches!(
        r.uri().path(),
        "/" | "/app.js" | "/style.css" | "/health" | "/ready"
    );
    if !public {
        if a.started.elapsed() >= Duration::from_secs(86400) {
            return ApiError(401, "Session expired. Restart NeuralForge.".into()).into_response();
        }
        let authorized = |secret: &str| {
            bool::from(
                header("authorization")
                    .as_bytes()
                    .ct_eq(format!("Bearer {secret}").as_bytes()),
            )
        };
        let inference_allowed = r.uri().path().starts_with("/v1/")
            || matches!(
                r.uri().path(),
                "/api/tags"
                    | "/api/show"
                    | "/api/generate"
                    | "/api/chat"
                    | "/api/embed"
                    | "/api/embeddings"
            );
        if !authorized(&a.key)
            && !(inference_allowed && a.inference.as_deref().is_some_and(authorized))
        {
            return ApiError(401, "Enter the gateway key from the terminal".into()).into_response();
        }
    }
    if matches!(r.uri().path(), "/v1/chat/completions" | "/v1/embeddings")
        && r.method() == "POST"
        && !header("content-type")
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .eq_ignore_ascii_case("application/json")
    {
        return ApiError(415, "Send application/json".into()).into_response();
    }
    let slot = if matches!(r.uri().path(), "/health" | "/ready") {
        None
    } else {
        match a.slots.clone().try_acquire_owned() {
            Ok(s) => Some(s),
            Err(_) => return ApiError(429, "Concurrency limit reached".into()).into_response(),
        }
    };
    let mut res = next.run(r).await;
    let h = res.headers_mut();
    h.insert("cache-control", "no-store".parse().unwrap());
    h.insert("content-security-policy","default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'none'".parse().unwrap());
    h.insert("x-content-type-options", "nosniff".parse().unwrap());
    let (parts, body) = res.into_parts();
    use http_body_util::BodyExt;
    let mut frames = body;
    Response::from_parts(
        parts,
        Body::from_stream(async_stream::stream! {
        let _permit=slot;
        while let Some(frame)=frames.frame().await{
        match frame{Ok(f)=>if let Ok(data)=f.into_data(){yield Ok::<_,axum::Error>(data)},Err(e)=>{yield Err(e);break}}
        }
        }),
    )
}
pub async fn serve(c: Config, port: u16, show: bool) -> Result<(), String> {
    if port < 1024 || (c.enabled && port == c.port) {
        return Err("Choose a different port above 1023".into());
    }
    let key = std::env::var("NEURALFORGE_KEY").unwrap_or_else(|_| {
        format!(
            "{:032x}{:032x}",
            rand::random::<u128>(),
            rand::random::<u128>()
        )
    });
    if key.len() < 32 || key.len() > 256 || !key.bytes().all(|b| b.is_ascii_graphic()) {
        return Err("Use a random NEURALFORGE_KEY of 32–256 printable ASCII characters".into());
    }
    let a = App::new(c, key, port);
    if a.inference.as_ref().is_some_and(|k| {
        k == &a.key || k.len() < 32 || k.len() > 256 || !k.bytes().all(|b| b.is_ascii_graphic())
    }) {
        return Err("Use a distinct random 32–256 character inference key".into());
    }
    let app = Router::new()
        .route(
            "/",
            get(|| async { Html(include_str!("../gui/index.html")) }),
        )
        .route(
            "/app.js",
            get(|| async {
                (
                    [("content-type", "text/javascript")],
                    include_str!("../gui/app.js"),
                )
            }),
        )
        .route(
            "/style.css",
            get(|| async {
                (
                    [("content-type", "text/css")],
                    include_str!("../gui/style.css"),
                )
            }),
        )
        .route("/health", get(|| async { Json(json!({"status":"ok"})) }))
        .route("/ready", get(|| async { Json(json!({"ready":true})) }))
        .route(
            "/v1/models",
            get(|State(a): State<Shared>| async move { Json(models(&a.config())) }),
        )
        .route("/v1/chat/completions", post(chat))
        .route("/v1/embeddings", post(embed))
        .route(
            "/api/config",
            get(|State(a): State<Shared>| async move { Json(a.config()) }).put(update),
        )
        .route(
            "/api/experiments",
            get(|| async {
                tokio::task::spawn_blocking(crate::artifacts::index)
                    .await
                    .map_err(|_| bad("Cannot list reports"))?
                    .map(Json)
                    .map_err(bad)
            }),
        )
        .route("/api/catalog", get(|| async { Json(crate::catalog()) }))
        .route(
            "/api/providers",
            get(
                |State(a): State<Shared>| async move { Json(providers::catalog_info(&a.config())) },
            ),
        )
        .route("/api/doctor", get(|| async { Json(crate::diagnostics()) }))
        .route(
            "/api/evaluate",
            post(|State(a): State<Shared>, Json(v): Json<Value>| async move {
                evaluate(
                    a,
                    v["model"].as_str().unwrap_or(""),
                    v["text"].as_str().unwrap_or(""),
                    v["save"] == true,
                )
                .await
                .map(Json)
            }),
        )
        .route("/api/benchmark", post(bench_api))
        .route(
            "/api/health",
            get(|State(a): State<Shared>| async move { Json(health(a).await) }),
        )
        .route(
            "/api/stats",
            get(|| async {
                tokio::task::spawn_blocking(stats)
                    .await
                    .map_err(|_| bad("Cannot compute stats"))
                    .map(Json)
            }),
        )
        .route(
            "/api/usage",
            get(|| async { Json(history()) }).delete(|| async {
                tokio::task::spawn_blocking(clear_usage)
                    .await
                    .map_err(|_| bad("Cannot clear usage"))?
                    .map(Json)
                    .map_err(bad)
            }),
        )
        .route(
            "/api/discover",
            get(discover).delete(|State(a): State<Shared>| async move {
                a.discovery.lock().unwrap().take();
                Json(json!({"cleared":true}))
            }),
        )
        .route("/api/analyze", post(analyze))
        .route("/api/tags", get(ollama_tags))
        .route("/api/show", post(ollama_show))
        .route("/api/generate", post(ollama_generate))
        .route("/api/chat", post(ollama_chat))
        .route("/api/embed", post(ollama_embed))
        .route("/api/embeddings", post(ollama_embeddings))
        .route("/api/create", post(ollama_create))
        .route("/api/delete", delete(ollama_delete))
        .route("/api/models/import", post(import_model_api))
        .route("/api/models/pull", post(pull_model_api))
        .route("/api/train", post(train_api))
        .route(
            "/api/reports",
            get(|| async { crate::artifacts::list().map(Json).map_err(bad) }),
        )
        .route(
            "/api/reports/{id}",
            get(
                |axum::extract::Path(id): axum::extract::Path<String>| async move {
                    crate::artifacts::read(&id).map(Json).map_err(bad)
                },
            ),
        )
        .layer(DefaultBodyLimit::max(1_048_576))
        .layer(tower_http::timeout::TimeoutLayer::with_status_code(
            StatusCode::REQUEST_TIMEOUT,
            Duration::from_secs(310),
        ))
        .layer(middleware::from_fn_with_state(a.clone(), guard))
        .with_state(a.clone());
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .map_err(|_| "Port unavailable. Try --port 8081")?;
    if show {
        println!("NeuralForge   http://127.0.0.1:{port}/   •   Ctrl+C to stop");
        if std::env::var_os("NEURALFORGE_KEY").is_none() {
            println!("Session key (private): {}", a.key)
        }
    }
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            tokio::signal::ctrl_c().await.ok();
        })
        .await
        .map_err(|e| e.to_string())
}
async fn update(State(a): State<Shared>, Json(c): Json<Config>) -> Reply {
    if c.port == a.port {
        return Err(bad("Inference and gateway ports must differ"));
    }
    let mut current = a.config.lock().unwrap();
    if c.concurrency != current.concurrency {
        return Err(bad("Change concurrency offline in config.json"));
    }
    c.save().map_err(bad)?;
    *current = c.clone();
    a.discovery.lock().unwrap().take();
    Ok(Json(c).into_response())
}
async fn analyze(Json(v): Json<Value>) -> Reply {
    let r = tokio::task::spawn_blocking(move || {
        crate::artifacts::run(
            v["kind"].as_str().ok_or("Expected an analysis kind")?,
            v["text"].as_str().ok_or("Expected a text string")?,
            v["save"] == true,
        )
    })
    .await
    .map_err(|_| bad("Analysis could not finish"))?
    .map_err(bad)?;
    Ok(Json(r).into_response())
}
async fn discover(State(a): State<Shared>) -> Reply {
    let c = a.config();
    if !c.enabled {
        return Err(bad("Enable the local provider first"));
    }
    if let Some((when, port, ids)) = a.discovery.lock().unwrap().as_ref()
        && *port == c.port
        && when.elapsed() < Duration::from_secs(15)
    {
        return Ok(Json(ids.clone()).into_response());
    }
    let route = Route::local(&c);
    let res = match send(&a, &c, &route, "models", None).await {
        Err(ApiError(502..=504, _)) => {
            tokio::time::sleep(Duration::from_millis(150)).await;
            send(&a, &c, &route, "models", None).await?
        }
        other => other?,
    };
    let data = read_json(res).await?;
    let ids: Vec<_> = data["data"]
        .as_array()
        .ok_or_else(upstream)?
        .iter()
        .filter_map(|m| m["id"].as_str())
        .take(256)
        .collect();
    let result = json!(ids);
    *a.discovery.lock().unwrap() = Some((Instant::now(), c.port, result.clone()));
    Ok(Json(result).into_response())
}
async fn send(
    a: &App,
    c: &Config,
    route: &Route,
    path: &str,
    v: Option<Value>,
) -> Result<reqwest::Response, ApiError> {
    let url = format!("{}/{path}", route.base);
    if route.base == format!("http://127.0.0.1:{}/v1", a.port) {
        return Err(bad("Gateway cannot route to itself"));
    }
    let req = if let Some(body) = v {
        a.client.post(url).json(&body)
    } else {
        a.client.get(url)
    };
    let req = if let Some(name) = route.key_var {
        req.bearer_auth(std::env::var(name).map_err(|_| bad("Provider key unavailable"))?)
    } else {
        req
    };
    let res = req
        .timeout(Duration::from_secs(c.timeout))
        .send()
        .await
        .map_err(|e| {
            if e.is_timeout() {
                ApiError(504, "Provider timed out".into())
            } else if e.is_connect() {
                ApiError(503, "Provider unavailable".into())
            } else {
                upstream()
            }
        })?;
    if !res.status().is_success() {
        return Err(match res.status().as_u16() {
            429 => ApiError(429, "Provider quota or rate limit reached".into()),
            503 => ApiError(503, "Provider unavailable".into()),
            401 | 403 => ApiError(502, "Provider rejected its configured credential".into()),
            400 | 422 => bad("Provider rejected the request. Check model parameters."),
            _ => upstream(),
        });
    }
    Ok(res)
}
async fn read_json(mut res: reqwest::Response) -> Result<Value, ApiError> {
    let mut b = Vec::new();
    while let Some(chunk) = res.chunk().await.map_err(|_| upstream())? {
        if b.len() + chunk.len() > 8_388_608 {
            return Err(upstream());
        }
        b.extend_from_slice(&chunk)
    }
    serde_json::from_slice(&b).map_err(|_| upstream())
}
async fn chat(State(a): State<Shared>, body: Bytes) -> Reply {
    invoke(a, parse(body)?, false).await
}
async fn embed(State(a): State<Shared>, body: Bytes) -> Reply {
    invoke(a, parse(body)?, true).await
}
fn parse(body: Bytes) -> Result<Value, ApiError> {
    serde_json::from_slice(&body).map_err(|_| bad("Expected JSON"))
}
fn vector(s: &str) -> Vec<f64> {
    let mut v = vec![0.0_f64; 32];
    for b in s.bytes() {
        v[b as usize % 32] += 1.0
    }
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1.);
    v.iter_mut().for_each(|x| *x /= n);
    v
}
#[derive(Default)]
struct UsageTokens {
    total: Option<u64>,
    prompt: Option<u64>,
    completion: Option<u64>,
}
async fn invoke(a: Shared, v: Value, emb: bool) -> Reply {
    let c = a.config();
    let requested = v["model"].as_str().unwrap_or("").to_owned();
    let routes = match requested.as_str() {
        "mock" => vec![],
        "auto" if !emb => {
            let idx = a.rr.fetch_add(1, Ordering::Relaxed);
            providers::chain_ordered(&c, idx)
        }
        alias => providers::available(&c)
            .into_iter()
            .filter(|r| r.alias == alias && (r.key_var.is_none() || r.embedding == emb))
            .collect(),
    };
    let is_native = if requested != "mock" && routes.is_empty() {
        let probe = requested.clone();
        tokio::task::spawn_blocking(move || crate::runtime::get_model(&probe).is_ok())
            .await
            .unwrap_or(false)
    } else {
        false
    };
    if requested != "mock" && routes.is_empty() && !is_native {
        return Err(ApiError(
            404,
            "Model not enabled for this operation and policy. Check /v1/models.".into(),
        ));
    }
    if v.get("stream").is_some_and(|x| !x.is_boolean()) {
        return Err(bad("stream must be boolean"));
    }
    if emb
        && v.get("encoding_format")
            .is_some_and(|x| x != "float" && x != "base64")
    {
        return Err(bad("Expected float or base64"));
    }
    let streaming = v["stream"] == true;
    let (chat_msgs, text) = if emb {
        if streaming {
            return Err(bad("Embeddings do not stream"));
        }
        let s = v["input"]
            .as_str()
            .ok_or_else(|| bad("Expected a single input string"))?
            .to_owned();
        (Vec::new(), s)
    } else {
        parse_messages(&v)?
    };
    let native_params = if is_native && !emb {
        parse_openai_params(&v)?
    } else {
        InferParams::default()
    };
    let mut alias = if is_native {
        requested.as_str()
    } else {
        "mock"
    };
    let path = if emb {
        "embeddings"
    } else {
        "chat/completions"
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let id = format!("chatcmpl-{:032x}", rand::random::<u128>());
    let t = Instant::now();
    if is_native && !emb && streaming {
        return invoke_native_stream(a, c, requested, id, now, t, chat_msgs, native_params).await;
    }
    let mut usage = UsageTokens::default();
    let mut attempts = Vec::new();
    let result = if is_native {
        if emb {
            let encoding_b64 = v["encoding_format"] == "base64";
            let model_name = requested.clone();
            let input_text = text.clone();
            match tokio::task::spawn_blocking(move || {
                crate::runtime::embed(&model_name, &input_text)
            })
            .await
            {
                Ok(Ok(vec)) => Ok(Json(json!({
                    "object": "list",
                    "model": requested,
                    "data": [{
                        "index": 0,
                        "object": "embedding",
                        "embedding": encode_embedding(&vec, encoding_b64)
                    }]
                }))
                .into_response()),
                Ok(Err(e)) => Err(runtime_err(e)),
                Err(_) => Err(bad("Native embedding failed")),
            }
        } else {
            let model_name = requested.clone();
            match tokio::task::spawn_blocking(move || {
                crate::runtime::chat_stream(&model_name, &chat_msgs, &native_params, &mut |_| true)
            })
            .await
            {
                Ok(Ok(res)) => {
                    usage.prompt = Some(res.prompt_tokens as u64);
                    usage.completion = Some(res.completion_tokens as u64);
                    usage.total = Some((res.prompt_tokens + res.completion_tokens) as u64);
                    Ok(Json(json!({
                        "id": id,
                        "model": requested,
                        "created": now,
                        "object": "chat.completion",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": res.text},
                            "finish_reason": res.done_reason
                        }],
                        "usage": {
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "total_tokens": res.prompt_tokens + res.completion_tokens
                        }
                    }))
                    .into_response())
                }
                Ok(Err(e)) => Err(runtime_err(e)),
                Err(_) => Err(bad("Native inference failed")),
            }
        }
    } else if routes.is_empty() {
        fixture(&id, now, &text, &v, emb, streaming)
    } else {
        let mut outcome = Err(upstream());
        for route in &routes {
            alias = route.alias;
            outcome = forward(&a, &c, route, path, v.clone(), &mut usage).await;
            let status = outcome.as_ref().err().map_or(200, |e| e.0);
            attempts.push(json!({"alias":alias,"status":status}));
            if !matches!(status, 429 | 503) {
                break;
            }
        }
        outcome
    };
    let fallback_used = attempts.len() > 1;
    let entry = json!({
        "requested": requested,
        "attempts": attempts,
        "fallback_used": fallback_used,
        "policy": c.policy,
        "id": id,
        "at": now,
        "model": alias,
        "endpoint": path,
        "ms": t.elapsed().as_secs_f64() * 1000.0,
        "status": result.as_ref().err().map_or(200, |e| e.0),
        "stream": streaming,
        "tokens": usage.total,
        "prompt_tokens": usage.prompt,
        "completion_tokens": usage.completion,
    });
    if tokio::task::spawn_blocking(move || a.record(entry))
        .await
        .is_err()
    {
        eprintln!("Usage write failed")
    }
    result.map(|mut r| {
        r.headers_mut()
            .insert("x-neuralforge-route", alias.parse().unwrap());
        r.headers_mut().insert("x-request-id", id.parse().unwrap());
        r
    })
}
fn sse(body: Body) -> Response {
    ([("content-type", "text/event-stream")], body).into_response()
}
pub async fn cli(c: Config, g: &Gateway) -> Result<Value, String> {
    let a = App::new(c, String::new(), 0);
    let run = |m: &str, s: &str, emb: bool| {
        invoke(
            a.clone(),
            if emb {
                json!({"model":m,"input":s})
            } else {
                json!({"model":m,"messages":[{"role":"user","content":s}]})
            },
            emb,
        )
    };
    let res = match g {
        Gateway::Health => return Ok(health(a).await),
        Gateway::Discover => discover(State(a)).await,
        Gateway::Chat { model, prompt } => run(model, prompt, false).await,
        Gateway::Embed { model, text } => run(model, text, true).await,
        Gateway::Evaluate { model, file, save } => {
            use std::io::Read;
            let mut text = String::new();
            fs::File::open(file)
                .map_err(|_| "Cannot open dataset")?
                .take(262145)
                .read_to_string(&mut text)
                .map_err(|_| "Expected UTF-8")?;
            return evaluate(a, model, &text, *save).await.map_err(|e| e.1);
        }
        Gateway::Benchmark { model, runs, save } => {
            return benchmark(a, model, *runs, *save).await.map_err(|e| e.1);
        }
        _ => unreachable!(),
    }
    .map_err(|e| e.1)?;
    serde_json::from_slice(
        &axum::body::to_bytes(res.into_body(), 16_777_216)
            .await
            .map_err(|_| "Response too large")?,
    )
    .map_err(|_| "Invalid response".into())
}
async fn forward(
    a: &App,
    c: &Config,
    route: &Route,
    path: &str,
    mut v: Value,
    usage: &mut UsageTokens,
) -> Reply {
    let emb = path == "embeddings";
    let streaming = v["stream"] == true;
    v.as_object_mut().unwrap().retain(|k, _| {
        if emb {
            matches!(k.as_str(), "input" | "encoding_format")
        } else {
            matches!(
                k.as_str(),
                "messages"
                    | "temperature"
                    | "max_tokens"
                    | "max_completion_tokens"
                    | "stream"
                    | "top_p"
                    | "stop"
                    | "seed"
                    | "stream_options"
            )
        }
    });
    v["model"] = json!(route.model);
    let mut res = send(a, c, route, path, Some(v)).await?;
    if streaming {
        if !res
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .starts_with("text/event-stream")
        {
            return Err(upstream());
        }
        let stream = async_stream::stream! {
        let mut size=0;
        loop{let chunk=match res.chunk().await{Ok(Some(b))=>b,Ok(None)=>break,Err(e)=>{yield Err(std::io::Error::other(e));break}};
        size+=chunk.len();if size>8_388_608{yield Err(std::io::Error::other("Stream limit"));break}
        yield Ok(chunk);
        }};
        return Ok(sse(Body::from_stream(stream)));
    }
    let mut out = read_json(res).await?;
    if (emb && !out["data"].is_array()) || (!emb && !out["choices"].is_array()) {
        return Err(upstream());
    }
    usage.total = out["usage"]["total_tokens"].as_u64();
    usage.prompt = out["usage"]["prompt_tokens"].as_u64();
    usage.completion = out["usage"]["completion_tokens"].as_u64();
    out["model"] = json!(route.alias);
    Ok(Json(out).into_response())
}
fn fixture(id: &str, now: u64, text: &str, v: &Value, emb: bool, streaming: bool) -> Reply {
    if emb {
        let vec = vector(text);
        let data = if v["encoding_format"] == "base64" {
            use base64::Engine;
            json!(
                base64::engine::general_purpose::STANDARD.encode(
                    vec.iter()
                        .flat_map(|x| (*x as f32).to_le_bytes())
                        .collect::<Vec<_>>()
                )
            )
        } else {
            json!(vec)
        };
        return Ok(Json(json!({"object":"list","model":"mock","data":[{"index":0,"object":"embedding","embedding":data}]})).into_response());
    }
    let reply = format!("Mock echo · {text}");
    if streaming {
        let mut s = String::new();
        for (delta, finish) in [
            (json!({"role":"assistant"}), Value::Null),
            (json!({"content":reply}), Value::Null),
            (json!({}), json!("stop")),
        ] {
            let chunk = json!({"id":id,"object":"chat.completion.chunk","created":now,"model":"mock","choices":[{"index":0,"delta":delta,"finish_reason":finish}]});
            s.push_str(&format!("data: {chunk}\n\n"))
        }
        s.push_str("data: [DONE]\n\n");
        return Ok(sse(Body::from(s)));
    }
    Ok(Json(json!({"id":id,"model":"mock","created":now,"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":reply},"finish_reason":"stop"}]})).into_response())
}
async fn health(a: Shared) -> Value {
    let config = a.config();
    let status = if !config.enabled {
        "disabled"
    } else if discover(State(a)).await.is_ok() {
        "reachable"
    } else {
        "unreachable"
    };
    json!({"mock":"ready","local":status,"policy":config.policy,"models":models(&config)["data"],"remote_probe":"not contacted"})
}
#[derive(serde::Deserialize)]
struct Bench {
    #[serde(default)]
    save: bool,
    model: String,
    runs: u8,
}
async fn bench_api(State(a): State<Shared>, Json(req): Json<Bench>) -> Reply {
    Ok(Json(benchmark(a, &req.model, req.runs, req.save).await?).into_response())
}
async fn benchmark(a: Shared, model: &str, runs: u8, save: bool) -> Result<Value, ApiError> {
    if !(1..=20).contains(&runs) {
        return Err(bad("Use 1–20 runs"));
    }
    let c = a.config();
    if !(model == "mock" || model == "local" && c.enabled) {
        return Err(bad(
            "Select mock or an enabled local model. Cloud benchmarks are disabled.",
        ));
    }
    let snapshot = a.snapshot(c.clone());
    let mut times = vec![];
    let mut errors = vec![];
    let start = Instant::now();
    for _ in 0..runs {
        let t = Instant::now();
        match invoke(
            snapshot.clone(),
            json!({"messages":[{"role":"user","content":"Reply with OK"}],"model":model}),
            false,
        )
        .await
        {
            Ok(_) => times.push(t.elapsed().as_secs_f64() * 1000.0),
            Err(e) => {
                errors.push(e.0);
                if e.0 == 429 {
                    break;
                }
            }
        }
    }
    let elapsed = start.elapsed().as_secs_f64().max(f64::EPSILON);
    times.sort_by(f64::total_cmp);
    let n = times.len();
    let attempted = n + errors.len();
    let median = (n > 0).then(|| (times[n / 2] + times[(n - 1) / 2]) / 2.0);
    let p95 = (n > 0).then(|| times[(n * 95).div_ceil(100) - 1]);
    let mut result = json!({"kind":"benchmark","model":model,"model_id":if model=="local"{&c.model}else{"mock"},"runs":attempted,"requested":runs,"successes":n,"error_rate":errors.len() as f64/attempted as f64,"errors":errors,"concurrency":1,"median_ms":median,"p95_ms":p95,"requests_per_second":n as f64/elapsed,"elapsed_s":elapsed,"latencies_ms":times,"os":std::env::consts::OS,"arch":std::env::consts::ARCH,"engine":env!("CARGO_PKG_VERSION"),"timeout_s":c.timeout,"workload":"fixed-chat-v1","policy":c.policy});
    if save {
        let record = crate::artifacts::save_report(
            "benchmark",
            &crate::artifacts::digest(b"Reply with OK"),
            result.clone(),
        )
        .map_err(bad)?;
        result["report_id"] = record["id"].clone()
    }
    Ok(result)
}

#[derive(serde::Deserialize)]
struct Case {
    prompt: String,
    expected: String,
}
async fn evaluate(a: Shared, model: &str, text: &str, save: bool) -> Result<Value, ApiError> {
    let c = a.config();
    if model != "mock" && !(model == "local" && c.enabled) {
        return Err(bad("Only mock or enabled local evaluation is supported"));
    }
    if text.len() > 262144 {
        return Err(bad("Maximum dataset size is 256 KiB"));
    }
    let mut cases = vec![];
    for (i, line) in text
        .lines()
        .enumerate()
        .filter(|(_, s)| !s.trim().is_empty())
    {
        let case: Case = serde_json::from_str(line).map_err(|_| {
            bad(format!(
                "Line {} requires prompt and expected strings",
                i + 1
            ))
        })?;
        if case.prompt.trim().is_empty() || cases.len() >= 20 {
            return Err(bad("Use 1–20 non-empty prompts"));
        }
        cases.push(case)
    }
    if cases.is_empty() {
        return Err(bad("Provide a JSONL dataset"));
    }
    let snapshot = a.snapshot(c.clone());
    let mut outcomes = vec![];
    let mut exact = 0;
    let mut normalized = 0;
    for case in cases {
        let start = Instant::now();
        let response = invoke(
            snapshot.clone(),
            json!({"model":model,"messages":[{"role":"user","content":case.prompt}]}),
            false,
        )
        .await?;
        let body = axum::body::to_bytes(response.into_body(), 8388608)
            .await
            .map_err(|_| upstream())?;
        let parsed: Value = serde_json::from_slice(&body).map_err(|_| upstream())?;
        let actual = parsed["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(upstream)?;
        let matched = actual == case.expected;
        let folded = actual.trim().to_lowercase() == case.expected.trim().to_lowercase();
        exact += usize::from(matched);
        normalized += usize::from(folded);
        outcomes.push(json!({"case":outcomes.len()+1,"exact":matched,"trimmed_lowercase":folded,"ms":start.elapsed().as_secs_f64()*1000.0}))
    }
    let n = outcomes.len();
    let report = json!({"kind":"model-evaluation","model":model,"model_id":if model=="local"{&c.model}else{"mock"},"cases":n,"exact_matches":exact,"exact_rate":exact as f64/n as f64,"trimmed_lowercase_rate":normalized as f64/n as f64,"outcomes":outcomes,"policy":c.policy,"timeout_s":c.timeout});
    if save {
        crate::artifacts::save_report(
            "model-evaluation",
            &crate::artifacts::digest(text.as_bytes()),
            report,
        )
        .map_err(bad)
    } else {
        Ok(report)
    }
}

fn runtime_err(msg: String) -> ApiError {
    if msg.ends_with(" not found") {
        ApiError(404, msg)
    } else {
        bad(msg)
    }
}

fn valid_native_name(name: &str) -> Result<(), ApiError> {
    if name.is_empty()
        || name.len() > 128
        || name.contains("..")
        || name.contains('/')
        || name.contains('\\')
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
    {
        return Err(bad(
            "Invalid model name (use 1–128 chars of [a-zA-Z0-9._:-])",
        ));
    }
    Ok(())
}

fn opt_string(v: &Value, key: &str) -> Result<Option<String>, ApiError> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(bad(format!("{key} must be a string"))),
    }
}

fn opt_f64(obj: &Value, key: &str) -> Result<Option<f64>, ApiError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(val) => val
            .as_f64()
            .filter(|x| x.is_finite())
            .map(Some)
            .ok_or_else(|| bad(format!("{key} must be a finite number"))),
    }
}

fn opt_usize(obj: &Value, key: &str) -> Result<Option<usize>, ApiError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(val) => val
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| bad(format!("{key} must be a non-negative integer"))),
    }
}

fn opt_u64(obj: &Value, key: &str) -> Result<Option<u64>, ApiError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(val) => val
            .as_u64()
            .map(Some)
            .ok_or_else(|| bad(format!("{key} must be a non-negative integer"))),
    }
}

fn parse_openai_params(v: &Value) -> Result<InferParams, ApiError> {
    Ok(InferParams {
        temperature: opt_f64(v, "temperature")?,
        top_k: opt_usize(v, "top_k")?,
        top_p: opt_f64(v, "top_p")?,
        repeat_penalty: opt_f64(v, "repeat_penalty")?,
        max_tokens: opt_usize(v, "max_tokens")?.or(opt_usize(v, "max_completion_tokens")?),
        seed: opt_u64(v, "seed")?,
    })
}

fn parse_ollama_options(v: &Value) -> Result<InferParams, ApiError> {
    let Some(opts) = v.get("options") else {
        return Ok(InferParams::default());
    };
    if opts.is_null() {
        return Ok(InferParams::default());
    }
    if !opts.is_object() {
        return Err(bad("options must be an object"));
    }
    Ok(InferParams {
        temperature: opt_f64(opts, "temperature")?,
        top_k: opt_usize(opts, "top_k")?,
        top_p: opt_f64(opts, "top_p")?,
        repeat_penalty: opt_f64(opts, "repeat_penalty")?,
        max_tokens: opt_usize(opts, "num_predict")?.or(opt_usize(opts, "max_tokens")?),
        seed: opt_u64(opts, "seed")?,
    })
}

fn parse_messages(v: &Value) -> Result<(Vec<ChatMsg>, String), ApiError> {
    let msgs = v["messages"]
        .as_array()
        .filter(|m| !m.is_empty() && m.len() <= 256)
        .ok_or_else(|| bad("Provide 1–256 messages"))?;
    let mut out = Vec::with_capacity(msgs.len());
    for m in msgs {
        let Some(role) = m["role"].as_str() else {
            return Err(bad("Only text messages are supported"));
        };
        let Some(content) = m["content"].as_str() else {
            return Err(bad("Only text messages are supported"));
        };
        let norm_role = match role {
            "user" | "assistant" | "system" => role,
            "developer" => "system",
            _ => return Err(bad("Only text messages are supported")),
        };
        out.push(ChatMsg {
            role: norm_role.to_owned(),
            content: content.to_owned(),
        });
    }
    let last = out.last().unwrap().content.clone();
    Ok((out, last))
}

fn encode_embedding(vec: &[f32], b64: bool) -> Value {
    if b64 {
        use base64::Engine;
        let bytes: Vec<u8> = vec.iter().flat_map(|x| x.to_le_bytes()).collect();
        json!(base64::engine::general_purpose::STANDARD.encode(bytes))
    } else {
        json!(vec)
    }
}

fn format_unix_rfc3339(epoch_secs: u64) -> String {
    let days = (epoch_secs / 86_400) as i64;
    let rem = epoch_secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;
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

fn now_epoch_and_iso() -> (u64, String) {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    (now, format_unix_rfc3339(now))
}

#[allow(clippy::too_many_arguments)]
fn record_native_usage(
    a: &App,
    requested: &str,
    endpoint: &str,
    policy: &Policy,
    id: &str,
    at: u64,
    ms: f64,
    status: u16,
    stream: bool,
    res: Option<&InferResult>,
) {
    let (pt, ct, tt) = match res {
        Some(r) => (
            Some(r.prompt_tokens as u64),
            Some(r.completion_tokens as u64),
            Some((r.prompt_tokens + r.completion_tokens) as u64),
        ),
        None => (None, None, None),
    };
    let entry = json!({
        "requested": requested,
        "attempts": [],
        "fallback_used": false,
        "policy": policy,
        "id": id,
        "at": at,
        "model": requested,
        "endpoint": endpoint,
        "ms": ms,
        "status": status,
        "stream": stream,
        "tokens": tt,
        "prompt_tokens": pt,
        "completion_tokens": ct,
    });
    a.record(entry);
}

enum StreamMsg {
    Token(String),
    Done(Result<InferResult, String>),
}

fn mk_sse_chunk(id: &str, created: u64, model: &str, delta: Value, finish: Value) -> Bytes {
    let chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    });
    Bytes::from(format!("data: {chunk}\n\n"))
}

#[allow(clippy::too_many_arguments)]
async fn invoke_native_stream(
    a: Shared,
    c: Config,
    requested: String,
    id: String,
    now: u64,
    t: Instant,
    chat_msgs: Vec<ChatMsg>,
    params: InferParams,
) -> Reply {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<StreamMsg>();
    let a_rec = a.clone();
    let model_name = requested.clone();
    let req_id = id.clone();
    let policy = c.policy.clone();
    tokio::task::spawn_blocking(move || {
        let res = crate::runtime::chat_stream(&model_name, &chat_msgs, &params, &mut |tok| {
            tx.send(StreamMsg::Token(tok.to_owned())).is_ok()
        });
        let status = match &res {
            Ok(_) => 200,
            Err(e) if e.ends_with(" not found") => 404,
            Err(_) => 400,
        };
        record_native_usage(
            &a_rec,
            &model_name,
            "chat/completions",
            &policy,
            &req_id,
            now,
            t.elapsed().as_secs_f64() * 1000.0,
            status,
            true,
            res.as_ref().ok(),
        );
        let _ = tx.send(StreamMsg::Done(res));
    });

    let first = rx
        .recv()
        .await
        .ok_or_else(|| bad("Native inference task failed"))?;
    if let StreamMsg::Done(Err(e)) = first {
        return Err(runtime_err(e));
    }

    let model_out = requested.clone();
    let id_out = id.clone();
    let stream = async_stream::stream! {
        yield Ok::<_, std::io::Error>(mk_sse_chunk(&id_out, now, &model_out, json!({"role": "assistant"}), Value::Null));
        match first {
            StreamMsg::Token(tok) => {
                if !tok.is_empty() {
                    yield Ok(mk_sse_chunk(&id_out, now, &model_out, json!({"content": tok}), Value::Null));
                }
            }
            StreamMsg::Done(Ok(res)) => {
                yield Ok(mk_sse_chunk(&id_out, now, &model_out, json!({}), json!(res.done_reason)));
                yield Ok(Bytes::from_static(b"data: [DONE]\n\n"));
                return;
            }
            StreamMsg::Done(Err(_)) => return,
        }
        while let Some(msg) = rx.recv().await {
            match msg {
                StreamMsg::Token(tok) => {
                    if !tok.is_empty() {
                        yield Ok(mk_sse_chunk(&id_out, now, &model_out, json!({"content": tok}), Value::Null));
                    }
                }
                StreamMsg::Done(Ok(res)) => {
                    yield Ok(mk_sse_chunk(&id_out, now, &model_out, json!({}), json!(res.done_reason)));
                    yield Ok(Bytes::from_static(b"data: [DONE]\n\n"));
                    break;
                }
                StreamMsg::Done(Err(_)) => {
                    yield Ok(mk_sse_chunk(&id_out, now, &model_out, json!({}), json!("stop")));
                    yield Ok(Bytes::from_static(b"data: [DONE]\n\n"));
                    break;
                }
            }
        }
    };

    let mut resp = sse(Body::from_stream(stream));
    resp.headers_mut()
        .insert("x-neuralforge-route", requested.parse().unwrap());
    resp.headers_mut()
        .insert("x-request-id", id.parse().unwrap());
    Ok(resp)
}

fn ollama_chunk(
    model: &str,
    created_at: &str,
    is_chat: bool,
    content: &str,
    done: bool,
    res: Option<&InferResult>,
) -> Value {
    let mut obj = if is_chat {
        json!({
            "model": model,
            "created_at": created_at,
            "message": {"role": "assistant", "content": content},
            "done": done,
        })
    } else {
        json!({
            "model": model,
            "created_at": created_at,
            "response": content,
            "done": done,
        })
    };
    if let Some(r) = res {
        obj["done_reason"] = json!(r.done_reason);
        obj["total_duration"] = json!((r.total_ms.max(0.0) * 1_000_000.0) as u64);
        obj["prompt_eval_count"] = json!(r.prompt_tokens);
        obj["eval_count"] = json!(r.completion_tokens);
    }
    obj
}

async fn ollama_run<F>(
    a: Shared,
    model: String,
    endpoint: &'static str,
    is_chat: bool,
    streaming: bool,
    work: F,
) -> Reply
where
    F: FnOnce(&mut dyn FnMut(&str) -> bool) -> Result<InferResult, String> + Send + 'static,
{
    let c = a.config();
    let (now, created_at) = now_epoch_and_iso();
    let id = format!("ollama-{:032x}", rand::random::<u128>());
    let t = Instant::now();

    if !streaming {
        let a_rec = a.clone();
        let model_rec = model.clone();
        let policy = c.policy.clone();
        let req_id = id.clone();
        let res = tokio::task::spawn_blocking(move || {
            let out = work(&mut |_| true);
            let status = match &out {
                Ok(_) => 200,
                Err(e) if e.ends_with(" not found") => 404,
                Err(_) => 400,
            };
            record_native_usage(
                &a_rec,
                &model_rec,
                endpoint,
                &policy,
                &req_id,
                now,
                t.elapsed().as_secs_f64() * 1000.0,
                status,
                false,
                out.as_ref().ok(),
            );
            out
        })
        .await
        .map_err(|_| bad("Native inference failed"))?
        .map_err(runtime_err)?;
        return Ok(Json(ollama_chunk(
            &model,
            &created_at,
            is_chat,
            &res.text,
            true,
            Some(&res),
        ))
        .into_response());
    }

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<StreamMsg>();
    let a_rec = a.clone();
    let model_rec = model.clone();
    let policy = c.policy.clone();
    let req_id = id.clone();
    tokio::task::spawn_blocking(move || {
        let out = work(&mut |tok| tx.send(StreamMsg::Token(tok.to_owned())).is_ok());
        let status = match &out {
            Ok(_) => 200,
            Err(e) if e.ends_with(" not found") => 404,
            Err(_) => 400,
        };
        record_native_usage(
            &a_rec,
            &model_rec,
            endpoint,
            &policy,
            &req_id,
            now,
            t.elapsed().as_secs_f64() * 1000.0,
            status,
            true,
            out.as_ref().ok(),
        );
        let _ = tx.send(StreamMsg::Done(out));
    });

    let first = rx
        .recv()
        .await
        .ok_or_else(|| bad("Native inference failed"))?;
    if let StreamMsg::Done(Err(e)) = first {
        return Err(runtime_err(e));
    }

    let stream = async_stream::stream! {
        match first {
            StreamMsg::Token(tok) => {
                if !tok.is_empty() {
                    let line = ollama_chunk(&model, &created_at, is_chat, &tok, false, None);
                    yield Ok::<_, std::io::Error>(Bytes::from(format!("{line}\n")));
                }
            }
            StreamMsg::Done(Ok(res)) => {
                let line = ollama_chunk(&model, &created_at, is_chat, "", true, Some(&res));
                yield Ok::<_, std::io::Error>(Bytes::from(format!("{line}\n")));
                return;
            }
            StreamMsg::Done(Err(_)) => return,
        }
        while let Some(msg) = rx.recv().await {
            match msg {
                StreamMsg::Token(tok) => {
                    if !tok.is_empty() {
                        let line = ollama_chunk(&model, &created_at, is_chat, &tok, false, None);
                        yield Ok(Bytes::from(format!("{line}\n")));
                    }
                }
                StreamMsg::Done(Ok(res)) => {
                    let line = ollama_chunk(&model, &created_at, is_chat, "", true, Some(&res));
                    yield Ok(Bytes::from(format!("{line}\n")));
                    break;
                }
                StreamMsg::Done(Err(_)) => {
                    let line = ollama_chunk(&model, &created_at, is_chat, "", true, None);
                    yield Ok(Bytes::from(format!("{line}\n")));
                    break;
                }
            }
        }
    };

    Ok((
        [("content-type", "application/x-ndjson")],
        Body::from_stream(stream),
    )
        .into_response())
}

async fn ollama_tags() -> Reply {
    let list = tokio::task::spawn_blocking(crate::runtime::list_models)
        .await
        .map_err(|_| bad("Cannot list models"))?
        .map_err(bad)?;
    let models: Vec<Value> = list
        .into_iter()
        .map(|m| {
            json!({
                "name": m.name,
                "model": m.name,
                "modified_at": m.created_at,
                "size": m.size_bytes,
                "digest": m.sha256,
                "details": {
                    "parent_model": "",
                    "format": m.kind,
                    "family": m.architecture,
                    "families": [m.architecture],
                    "parameter_size": Value::Null,
                    "quantization_level": m.quant,
                }
            })
        })
        .collect();
    Ok(Json(json!({ "models": models })).into_response())
}

async fn ollama_show(body: Bytes) -> Reply {
    let v = parse(body)?;
    let name = v["model"]
        .as_str()
        .or_else(|| v["name"].as_str())
        .ok_or_else(|| bad("Expected model name"))?
        .to_owned();
    let info = tokio::task::spawn_blocking(move || crate::runtime::show_model(&name))
        .await
        .map_err(|_| bad("Cannot inspect model"))?
        .map_err(runtime_err)?;
    Ok(Json(info).into_response())
}

async fn ollama_generate(State(a): State<Shared>, body: Bytes) -> Reply {
    let v = parse(body)?;
    let model = v["model"]
        .as_str()
        .ok_or_else(|| bad("Expected model name"))?
        .to_owned();
    if v.get("stream").is_some_and(|x| !x.is_boolean()) {
        return Err(bad("stream must be boolean"));
    }
    if v.get("prompt").is_some_and(|p| !p.is_string()) {
        return Err(bad("prompt must be a string"));
    }
    let raw_prompt = v["prompt"].as_str().unwrap_or("").to_owned();
    let system = opt_string(&v, "system")?;
    let prompt = match system {
        Some(ref sys) if !sys.is_empty() => format!("{sys}\n\n{raw_prompt}"),
        _ => raw_prompt,
    };
    let streaming = v["stream"] != false;
    let params = parse_ollama_options(&v)?;
    let model_run = model.clone();
    ollama_run(a, model, "api/generate", false, streaming, move |on_tok| {
        crate::runtime::generate_stream(&model_run, &prompt, &params, on_tok)
    })
    .await
}

async fn ollama_chat(State(a): State<Shared>, body: Bytes) -> Reply {
    let v = parse(body)?;
    let model = v["model"]
        .as_str()
        .ok_or_else(|| bad("Expected model name"))?
        .to_owned();
    if v.get("stream").is_some_and(|x| !x.is_boolean()) {
        return Err(bad("stream must be boolean"));
    }
    let (messages, _) = parse_messages(&v)?;
    let streaming = v["stream"] != false;
    let params = parse_ollama_options(&v)?;
    let model_run = model.clone();
    ollama_run(a, model, "api/chat", true, streaming, move |on_tok| {
        crate::runtime::chat_stream(&model_run, &messages, &params, on_tok)
    })
    .await
}

async fn ollama_embed(State(a): State<Shared>, body: Bytes) -> Reply {
    let v = parse(body)?;
    let model = v["model"]
        .as_str()
        .ok_or_else(|| bad("Expected model name"))?
        .to_owned();
    let inputs: Vec<String> = if let Some(s) = v["input"].as_str() {
        vec![s.to_owned()]
    } else if let Some(arr) = v["input"].as_array() {
        if arr.is_empty() || arr.len() > 128 {
            return Err(bad("Provide 1–128 input strings"));
        }
        arr.iter()
            .map(|x| x.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| bad("Expected input string or array of strings"))?
    } else {
        return Err(bad("Expected input string or array of strings"));
    };
    let c = a.config();
    let (now, _) = now_epoch_and_iso();
    let id = format!("embed-{:032x}", rand::random::<u128>());
    let t = Instant::now();
    let model_run = model.clone();
    let res = tokio::task::spawn_blocking(move || {
        let mut out = Vec::with_capacity(inputs.len());
        for text in &inputs {
            out.push(crate::runtime::embed(&model_run, text)?);
        }
        Ok::<Vec<Vec<f32>>, String>(out)
    })
    .await
    .map_err(|_| bad("Embedding failed"))?;
    let status = match &res {
        Ok(_) => 200,
        Err(e) if e.ends_with(" not found") => 404,
        Err(_) => 400,
    };
    let a_rec = a.clone();
    let model_rec = model.clone();
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let _ = tokio::task::spawn_blocking(move || {
        record_native_usage(
            &a_rec,
            &model_rec,
            "api/embed",
            &c.policy,
            &id,
            now,
            ms,
            status,
            false,
            None,
        );
    })
    .await;
    let embeddings = res.map_err(runtime_err)?;
    Ok(Json(json!({ "model": model, "embeddings": embeddings })).into_response())
}

async fn ollama_embeddings(State(a): State<Shared>, body: Bytes) -> Reply {
    let v = parse(body)?;
    let model = v["model"]
        .as_str()
        .ok_or_else(|| bad("Expected model name"))?
        .to_owned();
    let prompt = v["prompt"]
        .as_str()
        .or_else(|| v["input"].as_str())
        .ok_or_else(|| bad("Expected prompt string"))?
        .to_owned();
    let c = a.config();
    let (now, _) = now_epoch_and_iso();
    let id = format!("embed-{:032x}", rand::random::<u128>());
    let t = Instant::now();
    let model_run = model.clone();
    let res = tokio::task::spawn_blocking(move || crate::runtime::embed(&model_run, &prompt))
        .await
        .map_err(|_| bad("Embedding failed"))?;
    let status = match &res {
        Ok(_) => 200,
        Err(e) if e.ends_with(" not found") => 404,
        Err(_) => 400,
    };
    let a_rec = a.clone();
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let _ = tokio::task::spawn_blocking(move || {
        record_native_usage(
            &a_rec,
            &model,
            "api/embeddings",
            &c.policy,
            &id,
            now,
            ms,
            status,
            false,
            None,
        );
    })
    .await;
    let embedding = res.map_err(runtime_err)?;
    Ok(Json(json!({ "embedding": embedding })).into_response())
}

async fn ollama_create(body: Bytes) -> Reply {
    let v = parse(body)?;
    let name = v["model"]
        .as_str()
        .or_else(|| v["name"].as_str())
        .ok_or_else(|| bad("Expected model name"))?
        .to_owned();
    let from = v["from"]
        .as_str()
        .ok_or_else(|| bad("Expected base model 'from'"))?
        .to_owned();
    let system = opt_string(&v, "system")?;
    let params = match v.get("parameters").filter(|x| !x.is_null()) {
        Some(p) => Some(
            serde_json::from_value::<InferParams>(p.clone())
                .map_err(|_| bad("Invalid parameters"))?,
        ),
        None => None,
    };
    let name = name.to_owned();
    let entry = tokio::task::spawn_blocking(move || {
        crate::runtime::create_alias(&name, &from, system, params)
    })
    .await
    .map_err(|_| bad("Cannot create alias"))?
    .map_err(runtime_err)?;
    Ok(Json(json!({ "status": "success", "model": entry })).into_response())
}

async fn ollama_delete(body: Bytes) -> Reply {
    let v = parse(body)?;
    let name = v["model"]
        .as_str()
        .or_else(|| v["name"].as_str())
        .ok_or_else(|| bad("Expected model name"))?
        .to_owned();
    let out = tokio::task::spawn_blocking(move || crate::runtime::delete_model(&name))
        .await
        .map_err(|_| bad("Cannot delete model"))?
        .map_err(runtime_err)?;
    Ok(Json(out).into_response())
}

async fn import_model_api(body: Bytes) -> Reply {
    let v = parse(body)?;
    let path = v["path"]
        .as_str()
        .ok_or_else(|| bad("Expected file path"))?
        .to_owned();
    let name = v["name"]
        .as_str()
        .ok_or_else(|| bad("Expected model name"))?
        .to_owned();
    let system = opt_string(&v, "system")?;
    let name = name.to_owned();
    let entry = tokio::task::spawn_blocking(move || {
        crate::runtime::import_gguf(std::path::Path::new(&path), &name, system)
    })
    .await
    .map_err(|_| bad("Model import failed"))?
    .map_err(bad)?;
    Ok(Json(entry).into_response())
}

pub async fn pull_gguf(url: &str, name: &str, system: Option<String>) -> Result<Value, String> {
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| e.to_string())?;
    let entry = pull_gguf_impl(&client, url, name, system)
        .await
        .map_err(|e| e.1)?;
    Ok(json!(entry))
}

async fn pull_model_api(State(a): State<Shared>, body: Bytes) -> Reply {
    let v = parse(body)?;
    let url = v["url"]
        .as_str()
        .ok_or_else(|| bad("Expected url string"))?
        .to_owned();
    let name = v["name"]
        .as_str()
        .ok_or_else(|| bad("Expected model name"))?
        .to_owned();
    let system = opt_string(&v, "system")?;
    let entry = pull_gguf_impl(&a.client, &url, &name, system).await?;
    Ok(Json(entry).into_response())
}

async fn pull_gguf_impl(
    client: &reqwest::Client,
    url: &str,
    name: &str,
    system: Option<String>,
) -> Result<crate::runtime::ModelEntry, ApiError> {
    const MAX_PULL_BYTES: u64 = 4 * 1024 * 1024 * 1024;
    valid_native_name(name)?;
    if url.len() > 2048
        || !url.starts_with("https://huggingface.co/")
        || !url.ends_with(".gguf")
        || !url.bytes().all(|b| b.is_ascii_graphic())
        || url.contains('@')
    {
        return Err(bad(
            "Pull URL must be an https://huggingface.co/.../*.gguf URL",
        ));
    }

    let mut res = client
        .get(url)
        .timeout(Duration::from_secs(300))
        .send()
        .await
        .map_err(|e| {
            if e.is_timeout() {
                ApiError(504, "Model download timed out".into())
            } else {
                ApiError(502, "Model download failed".into())
            }
        })?;
    if !res.status().is_success() {
        return Err(ApiError(
            502,
            format!(
                "Model download failed with status {}",
                res.status().as_u16()
            ),
        ));
    }
    if res.content_length().is_some_and(|n| n > MAX_PULL_BYTES) {
        return Err(ApiError(413, "Model file exceeds 4 GiB limit".into()));
    }

    let blobs_dir = home().join("models").join("blobs");
    let tmp_path = blobs_dir.join(format!(".pull-{}.tmp", rand::random::<u64>()));
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Bytes>(8);
    let writer_dir = blobs_dir.clone();
    let writer_tmp = tmp_path.clone();
    let writer = tokio::task::spawn_blocking(move || -> Result<String, String> {
        fs::create_dir_all(&writer_dir).map_err(|_| "Cannot create blobs directory".to_string())?;
        let mut file =
            fs::File::create(&writer_tmp).map_err(|_| "Cannot create blob file".to_string())?;
        let mut hasher = Sha256::new();
        let mut total: u64 = 0;
        while let Some(chunk) = rx.blocking_recv() {
            total = total.saturating_add(chunk.len() as u64);
            if total > MAX_PULL_BYTES {
                return Err("Model file exceeds 4 GiB limit".into());
            }
            file.write_all(&chunk)
                .map_err(|_| "Cannot write downloaded model".to_string())?;
            hasher.update(&chunk);
        }
        file.flush()
            .map_err(|_| "Cannot flush downloaded model".to_string())?;
        let mut hex = String::with_capacity(64);
        for b in hasher.finalize() {
            write!(&mut hex, "{b:02x}").unwrap();
        }
        Ok(hex)
    });

    let mut downloaded: u64 = 0;
    let mut stream_err: Option<ApiError> = None;
    loop {
        match res.chunk().await {
            Ok(Some(chunk)) => {
                downloaded = downloaded.saturating_add(chunk.len() as u64);
                if downloaded > MAX_PULL_BYTES {
                    stream_err = Some(ApiError(413, "Model file exceeds 4 GiB limit".into()));
                    break;
                }
                if tx.send(chunk).await.is_err() {
                    stream_err = Some(bad("Cannot write downloaded model"));
                    break;
                }
            }
            Ok(None) => break,
            Err(_) => {
                stream_err = Some(ApiError(502, "Model download interrupted".into()));
                break;
            }
        }
    }
    drop(tx);
    let writer_res = writer.await.map_err(|_| bad("Download writer failed"))?;
    if let Some(err) = stream_err {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    let sha256 = match writer_res {
        Ok(s) => s,
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(bad(e));
        }
    };

    let name = name.to_owned();
    let entry = tokio::task::spawn_blocking(move || {
        let blob_path = blobs_dir.join(format!("{sha256}.gguf"));
        if blob_path.exists() {
            let _ = fs::remove_file(&tmp_path);
        } else if fs::rename(&tmp_path, &blob_path).is_err() {
            let _ = fs::remove_file(&tmp_path);
            return Err("Cannot finalize downloaded model".to_string());
        }
        match crate::runtime::import_gguf(&blob_path, &name, system) {
            Ok(entry) => Ok(entry),
            Err(e) => {
                let canon_blob = fs::canonicalize(&blob_path).ok();
                let still_used = crate::runtime::list_models()
                    .unwrap_or_default()
                    .iter()
                    .any(|m| {
                        m.source_path
                            .as_deref()
                            .and_then(|p| fs::canonicalize(p).ok())
                            .is_some_and(|cp| Some(cp) == canon_blob)
                    });
                if !still_used {
                    let _ = fs::remove_file(&blob_path);
                }
                Err(e)
            }
        }
    })
    .await
    .map_err(|_| bad("Model verification failed"))?
    .map_err(bad)?;

    Ok(entry)
}

async fn train_api(body: Bytes) -> Reply {
    let v = parse(body)?;
    let arch = v["arch"]
        .as_str()
        .ok_or_else(|| bad("Expected arch ('gpt' or 'mlp')"))?
        .to_owned();
    let text = v["text"]
        .as_str()
        .ok_or_else(|| bad("Expected training text"))?
        .to_owned();
    let save_as = opt_string(&v, "save_as")?;
    let system = opt_string(&v, "system")?;
    if let Some(ref s) = save_as {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            valid_native_name(trimmed)?;
        }
    }
    let cfg_val = v.get("config").cloned().unwrap_or_else(|| json!({}));

    let out = match arch.as_str() {
        "gpt" => {
            let cfg: GptConfig =
                serde_json::from_value(cfg_val).map_err(|_| bad("Invalid TinyGPT config"))?;
            tokio::task::spawn_blocking(move || {
                let mut res = crate::trainer::train_gpt(&text, &cfg)?;
                if let Some(save_name) = save_as.as_deref().map(str::trim).filter(|s| !s.is_empty())
                {
                    let entry =
                        crate::runtime::register_tinygpt(save_name, &res["checkpoint"], system)?;
                    if let Some(obj) = res.as_object_mut() {
                        obj.insert(
                            "saved_model".into(),
                            serde_json::to_value(entry).map_err(|e| e.to_string())?,
                        );
                    }
                }
                Ok::<Value, String>(res)
            })
            .await
            .map_err(|_| bad("Training task failed"))?
            .map_err(bad)?
        }
        "mlp" => {
            let cfg: MlpConfig =
                serde_json::from_value(cfg_val).map_err(|_| bad("Invalid MLP config"))?;
            tokio::task::spawn_blocking(move || crate::trainer::train_mlp(&text, &cfg))
                .await
                .map_err(|_| bad("Training task failed"))?
                .map_err(bad)?
        }
        _ => return Err(bad("arch must be 'gpt' or 'mlp'")),
    };

    Ok(Json(out).into_response())
}
