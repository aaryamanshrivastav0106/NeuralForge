use crate::{Gateway, config::*};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};
use std::{
    fs,
    sync::{Arc, Mutex},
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
        "Local inference failed. Check the server, model and timeout.".into(),
    )
}
struct App {
    config: Mutex<Config>,
    key: String,
    port: u16,
    client: reqwest::Client,
    slots: Arc<Semaphore>,
}
type Shared = Arc<App>;
impl App {
    fn new(c: Config, key: String, port: u16) -> Shared {
        Arc::new(App {
            slots: Arc::new(Semaphore::new(c.concurrency)),
            config: Mutex::new(c),
            key,
            port,
            client: reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .unwrap(),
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
pub fn models(c: &Config) -> Value {
    let mut data = vec![json!({"id":"mock","object":"model","created":0,"owned_by":"neuralforge"})];
    if c.enabled {
        data.push(json!({"id":"local","object":"model","created":0,"owned_by":"loopback"}))
    }
    json!({"object":"list","data":data})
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
    if !matches!(
        r.uri().path(),
        "/" | "/app.js" | "/style.css" | "/health" | "/ready"
    ) && !bool::from(
        header("authorization")
            .as_bytes()
            .ct_eq(format!("Bearer {}", a.key).as_bytes()),
    ) {
        return ApiError(401, "Enter the gateway key from the terminal".into()).into_response();
    }
    let Ok(slot) = a.slots.clone().try_acquire_owned() else {
        return ApiError(429, "Concurrency limit reached".into()).into_response();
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
        .route("/api/usage", get(|| async { Json(history()) }))
        .route("/api/discover", get(discover))
        .route("/api/analyze", post(analyze))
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
    Ok(Json(c).into_response())
}
async fn analyze(Json(v): Json<Value>) -> Reply {
    let r = crate::artifacts::run(
        v["kind"].as_str().unwrap_or(""),
        v["text"].as_str().unwrap_or(""),
        v["save"] == true,
    )
    .map_err(bad)?;
    Ok(Json(r).into_response())
}
async fn discover(State(a): State<Shared>) -> Reply {
    let c = a.config();
    if !c.enabled {
        return Err(bad("Enable the local provider first"));
    }
    let res = send(&a, &c, "models", None).await?;
    let data = read_json(res).await?;
    let ids: Vec<_> = data["data"]
        .as_array()
        .ok_or_else(upstream)?
        .iter()
        .filter_map(|m| m["id"].as_str())
        .take(256)
        .collect();
    Ok(Json(json!(ids)).into_response())
}
async fn send(
    a: &App,
    c: &Config,
    path: &str,
    v: Option<Value>,
) -> Result<reqwest::Response, ApiError> {
    let url = format!("http://127.0.0.1:{}/v1/{path}", c.port);
    let req = if let Some(body) = v {
        a.client.post(url).json(&body)
    } else {
        a.client.get(url)
    };
    let res = req
        .timeout(Duration::from_secs(c.timeout))
        .send()
        .await
        .map_err(|_| upstream())?;
    if !res.status().is_success() {
        return Err(upstream());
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
async fn invoke(a: Shared, v: Value, emb: bool) -> Reply {
    let c = a.config();
    let local = match v["model"].as_str() {
        Some("mock") => false,
        Some("local") if c.enabled => true,
        _ => return Err(ApiError(404, "Choose mock or configure local".into())),
    };
    let streaming = v["stream"] == true;
    let text = if emb {
        if streaming {
            return Err(bad("Embeddings do not stream"));
        }
        v["input"]
            .as_str()
            .ok_or_else(|| bad("Expected a single input string"))?
            .to_owned()
    } else {
        let msgs = v["messages"]
            .as_array()
            .filter(|m| !m.is_empty() && m.len() <= 256)
            .ok_or_else(|| bad("Provide 1–256 messages"))?;
        if msgs.iter().any(|m| {
            !matches!(
                m["role"].as_str(),
                Some("user" | "assistant" | "system" | "developer")
            ) || !m["content"].is_string()
        }) {
            return Err(bad("Only text messages are supported"));
        }
        msgs.last().unwrap()["content"].as_str().unwrap().to_owned()
    };
    let alias = if local { "local" } else { "mock" };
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
    let mut usage = Value::Null;
    let result = if local {
        forward(&a, &c, path, v, &mut usage).await
    } else {
        fixture(&id, now, &text, &v, emb, streaming)
    };

    let entry = json!({"id":id,"at":now,"model":alias,"endpoint":path,"ms":t.elapsed().as_secs_f64()*1000.0,"status":result.as_ref().err().map_or(200,|e|e.0),"stream":streaming,"tokens":usage});
    if tokio::task::spawn_blocking(move || a.record(entry))
        .await
        .is_err()
    {
        eprintln!("Usage write failed")
    }
    result.map(|mut r| {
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
    let res=match g{
Gateway::Health=>return Ok(json!({"mock":"ready","local":if !a.config().enabled{"disabled"}else if discover(State(a)).await.is_ok(){"reachable"}else{"unreachable"}})),
Gateway::Discover=>discover(State(a)).await,
Gateway::Chat{model,prompt}=>run(model,prompt,false).await,
Gateway::Embed{model,text}=>run(model,text,true).await,
Gateway::Benchmark{model,runs}=>{
let mut times=Vec::new();
for _ in 0..*runs{let start=Instant::now();let _=run(model,"Reply with OK",false).await.map_err(|e|e.1)?; times.push(start.elapsed().as_secs_f64()*1000.)}
times.sort_by(f64::total_cmp);
return Ok(json!({"model":model,"runs":runs,"concurrency":1,"median_ms":times[times.len()/2],"p95_ms":times[(times.len()*95).div_ceil(100)-1],"os":std::env::consts::OS,"arch":std::env::consts::ARCH}))
},_=>unreachable!()
}.map_err(|e|e.1)?;
    serde_json::from_slice(
        &axum::body::to_bytes(res.into_body(), 16_777_216)
            .await
            .map_err(|_| "Response too large")?,
    )
    .map_err(|_| "Invalid response".into())
}

async fn forward(a: &App, c: &Config, path: &str, mut v: Value, usage: &mut Value) -> Reply {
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
    v["model"] = json!(c.model);
    let mut res = send(a, c, path, Some(v)).await?;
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
    *usage = json!(out["usage"]["total_tokens"].as_u64());
    out["model"] = json!("local");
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
