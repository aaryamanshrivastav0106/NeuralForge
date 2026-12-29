mod analysis;
mod artifacts;
mod config;
mod data_safety;
mod gateway;
mod inspect;
mod lab;
mod model_ops;
mod providers;
mod research;
mod runtime;
mod stats_eval;
mod trainer;
mod workflows;
use clap::{Parser, Subcommand};
use config::*;
use serde_json::{Value, json};
use std::{
    io::{self, IsTerminal, Read, Write},
    path::PathBuf,
};
#[derive(Parser)]
#[command(version, about = "Local AI engineering workbench")]
struct Args {
    #[arg(long, global = true)]
    /// Emit compact JSON for command results
    json: bool,
    #[arg(long, short, global = true)]
    /// Suppress successful command output
    quiet: bool,
    #[command(subcommand)]
    command: Option<Command>,
}
#[derive(Subcommand)]
enum Command {
    /// Choose the default interface
    Mode { mode: Mode },
    /// Start the browser workbench and gateway
    Gui {
        #[arg(long, default_value_t = 8080)]
        port: u16,
    },
    /// Validate and show active settings
    Config,
    /// List saved report IDs or verify and display one
    Reports { id: Option<String> },
    /// Check SafeTensors or GGUF layout and compute a streaming file digest
    Inspect { file: PathBuf },
    /// Verify the original input and reproduce a saved analysis
    Replay { id: String, file: PathBuf },
    /// Export a verified report as one JSON Lines record
    Export { id: String },
    /// Show processor and runtime diagnostics
    Doctor,
    /// List analyses with documentation and runnable sample inputs
    Catalog,
    /// Inspect a local file or stdin (-)
    Analyze {
        #[arg(value_parser=clap::builder::PossibleValuesParser::new(analysis::TOOLS.iter().copied()))]
        kind: String,
        file: PathBuf,
        #[arg(long)]
        save: bool,
    },
    #[command(subcommand)]
    /// Manage providers, run inference and inspect metadata
    Gateway(Gateway),
    #[command(subcommand)]
    /// Train pure-Rust TinyGPT or MLP neural networks locally
    Train(TrainCmd),
    #[command(subcommand)]
    /// Manage local GGUF and trained TinyGPT models (Ollama-compatible)
    Model(ModelCmd),
    /// Run a local GGUF or TinyGPT model in the terminal (like `ollama run`)
    Run {
        model: String,
        #[arg(trailing_var_arg = true)]
        prompt: Vec<String>,
        #[arg(long)]
        temperature: Option<f64>,
        #[arg(long)]
        max_tokens: Option<usize>,
    },
}
#[derive(Subcommand)]
enum TrainCmd {
    /// Train a pure-Rust causal Transformer (TinyGPT) on UTF-8 text
    Gpt {
        file: PathBuf,
        #[arg(long, default_value_t = 48)]
        dim: usize,
        #[arg(long, default_value_t = 2)]
        layers: usize,
        #[arg(long, default_value_t = 4)]
        heads: usize,
        #[arg(long, default_value_t = 48)]
        block_size: usize,
        #[arg(long, default_value_t = 120)]
        steps: usize,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        #[arg(long, default_value_t = 0.005)]
        lr: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        save_as: Option<String>,
        #[arg(long)]
        system: Option<String>,
    },
    /// Train a pure-Rust Multi-Layer Perceptron on JSONL (`{"x":[...],"y":...}`)
    Mlp {
        file: PathBuf,
        #[arg(long, default_value = "regression")]
        task: String,
        #[arg(long, default_value = "gelu")]
        activation: String,
        #[arg(long, default_value = "32,16")]
        hidden: String,
        #[arg(long, default_value_t = 150)]
        steps: usize,
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
        #[arg(long, default_value_t = 0.01)]
        lr: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        checkpoint_out: Option<PathBuf>,
    },
}
#[derive(Subcommand)]
enum ModelCmd {
    /// List locally registered GGUF and TinyGPT models
    List,
    /// Inspect manifest, architecture and parameters for a registered model
    Show { name: String },
    /// Register a local GGUF file into the NeuralForge model registry
    Import {
        file: PathBuf,
        #[arg(long)]
        name: String,
        #[arg(long)]
        system: Option<String>,
    },
    /// Pull a GGUF file from https://huggingface.co/ and register it locally
    Pull {
        url: String,
        #[arg(long)]
        name: String,
        #[arg(long)]
        system: Option<String>,
    },
    /// Create a derived alias with custom system prompt and sampling defaults
    Create {
        name: String,
        #[arg(long)]
        from: String,
        #[arg(long)]
        system: Option<String>,
        #[arg(long)]
        temperature: Option<f64>,
    },
    /// Remove a model from the local registry
    Rm { name: String },
}
#[derive(Subcommand)]
enum Gateway {
    /// Start the authenticated gateway and GUI on loopback
    Serve {
        #[arg(long, default_value_t = 8080)]
        port: u16,
    },
    /// Configure the loopback OpenAI-compatible provider
    Local {
        model: String,
        #[arg(long, default_value_t = 11434)]
        port: u16,
    },
    /// Disable the local provider while retaining its model ID
    Disable,
    /// List configured model aliases
    Models,
    /// List supported provider templates and environment variable names
    Providers,
    /// Read retained request metadata
    Usage,
    /// Summarize retained request latency, errors and token totals
    Stats,
    /// Clear retained request metadata
    ClearUsage,
    /// Check model discovery on the enabled provider
    Health,
    /// Query the configured local server for its model IDs
    Discover,
    /// Save a routing preference. Cloud requires explicit environment setup
    Policy { policy: Policy },
    /// Send one text prompt to a configured alias
    Chat { model: String, prompt: String },
    /// Generate one embedding from text
    Embed { model: String, text: String },
    /// Score a JSONL prompt/expected dataset via mock or local only
    Evaluate {
        model: String,
        file: PathBuf,
        #[arg(long)]
        save: bool,
    },
    /// Time one to twenty local calls
    Benchmark {
        model: String,
        #[arg(long,default_value_t=3,value_parser=clap::value_parser!(u8).range(1..=20))]
        runs: u8,
        #[arg(long)]
        save: bool,
    },
}
fn main() {
    let a = Args::parse();
    match run(&a) {
        Ok(Some(v)) if !a.quiet => {
            if a.json {
                println!("{v}")
            } else if let Some(s) = v.as_str() {
                println!("{s}")
            } else {
                println!("{}", serde_json::to_string_pretty(&v).unwrap())
            }
        }
        Err(e) => {
            if a.json {
                eprintln!("{}", json!({"error":e}))
            } else {
                eprintln!("Error: {e}")
            }
            std::process::exit(1)
        }
        _ => (),
    }
}
fn run(a: &Args) -> Result<Option<Value>, String> {
    let mut c = Config::read()?;
    let mut cmd = a.command.as_ref();
    let gui = Command::Gui { port: 8080 };
    if cmd.is_none() {
        if a.json || a.quiet || std::env::var_os("CI").is_some() || !io::stdin().is_terminal() {
            return Ok(Some(json!(c)));
        }
        if c.mode == Mode::Both {
            print!("NeuralForge\n[1] CLI    [2] GUI    [3] Both / choose later\nChoose > ");
            io::stdout().flush().ok();
            let mut ans = String::new();
            io::stdin().read_line(&mut ans).map_err(|e| e.to_string())?;
            c.mode = match ans.trim() {
                "1" => Mode::Cli,
                "2" => Mode::Gui,
                "3" | "" => Mode::Both,
                _ => return Err("Choose 1, 2 or 3".into()),
            };
            c.save()?;
        }
        if c.mode == Mode::Gui {
            cmd = Some(&gui)
        } else {
            use clap::CommandFactory;
            Args::command().print_help().ok();
            println!();
            return Ok(None);
        }
    }
    let v = match cmd.unwrap() {
        Command::Config => json!(c),
        Command::Inspect { file } => inspect_model(file)?,
        Command::Doctor => diagnostics(),
        Command::Catalog => catalog(),
        Command::Export { id } => {
            let record = artifacts::read(id)?;
            if !a.quiet {
                println!("{record}")
            }
            return Ok(None);
        }
        Command::Replay { id, file } => {
            let record = artifacts::read(id)?;
            if record["kind"] == "benchmark" || record["kind"] == "model-evaluation" {
                return Err("Run benchmarks explicitly. Replay is for offline analyses.".into());
            }
            if record["version"] != 2 || record["engine"] != env!("CARGO_PKG_VERSION") {
                return Err("Replay requires a report from this engine version".into());
            }
            let mut text = String::new();
            std::fs::File::open(file)
                .map_err(|_| "Cannot open input")?
                .take(262145)
                .read_to_string(&mut text)
                .map_err(|_| "Expected UTF-8")?;
            if record["input_sha256"] != artifacts::digest(text.as_bytes()) {
                return Err("Original input digest mismatch".into());
            }
            let mut result =
                analysis::analyze(record["kind"].as_str().ok_or("No analysis kind")?, &text)?;
            artifacts::sanitize(&mut result);
            json!({"identical":result==record["report"],"report":result,"id":id})
        }
        Command::Mode { mode } => {
            c.mode = mode.clone();
            c.save()?;
            json!(c)
        }
        Command::Reports { id } => match id {
            Some(id) => artifacts::read(id)?,
            None => artifacts::list()?,
        },
        Command::Analyze { kind, file, save } => {
            let s = read_text_input(file)?;
            artifacts::run(kind, &s, *save)?
        }
        Command::Train(t) => match t {
            TrainCmd::Gpt {
                file,
                dim,
                layers,
                heads,
                block_size,
                steps,
                batch_size,
                lr,
                seed,
                save_as,
                system,
            } => {
                let s = read_text_input(file)?;
                let cfg = trainer::GptConfig {
                    dim: *dim,
                    layers: *layers,
                    heads: *heads,
                    block_size: *block_size,
                    steps: *steps,
                    batch_size: *batch_size,
                    lr: *lr,
                    seed: *seed,
                    ..Default::default()
                };
                let mut res = trainer::train_gpt(&s, &cfg)?;
                if let Some(name) = save_as.as_deref().filter(|n| !n.trim().is_empty()) {
                    let entry =
                        runtime::register_tinygpt(name, &res["checkpoint"], system.clone())?;
                    res["saved_model"] = json!(entry);
                }
                if let Some(obj) = res.as_object_mut() {
                    obj.remove("checkpoint");
                }
                res
            }
            TrainCmd::Mlp {
                file,
                task,
                activation,
                hidden,
                steps,
                batch_size,
                lr,
                seed,
                checkpoint_out,
            } => {
                let s = read_text_input(file)?;
                let hidden_dims = hidden
                    .split(',')
                    .map(|p| p.trim().parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "Expected comma-separated positive integers for --hidden")?;
                let cfg = trainer::MlpConfig {
                    hidden_dims,
                    activation: activation.clone(),
                    task: task.clone(),
                    steps: *steps,
                    batch_size: *batch_size,
                    lr: *lr,
                    seed: *seed,
                    ..Default::default()
                };
                let mut res = trainer::train_mlp(&s, &cfg)?;
                if let Some(out_path) = checkpoint_out {
                    let bytes =
                        serde_json::to_vec_pretty(&res["checkpoint"]).map_err(|e| e.to_string())?;
                    std::fs::write(out_path, bytes).map_err(|e| e.to_string())?;
                }
                if let Some(obj) = res.as_object_mut() {
                    obj.remove("checkpoint");
                }
                res
            }
        },
        Command::Model(m) => match m {
            ModelCmd::List => json!(runtime::list_models()?),
            ModelCmd::Show { name } => runtime::show_model(name)?,
            ModelCmd::Import { file, name, system } => {
                json!(runtime::import_gguf(file, name, system.clone())?)
            }
            ModelCmd::Pull { url, name, system } => {
                runtime()?.block_on(gateway::pull_gguf(url, name, system.clone()))?
            }
            ModelCmd::Create {
                name,
                from,
                system,
                temperature,
            } => {
                let params = temperature.map(|t| runtime::InferParams {
                    temperature: Some(t),
                    ..Default::default()
                });
                json!(runtime::create_alias(name, from, system.clone(), params)?)
            }
            ModelCmd::Rm { name } => runtime::delete_model(name)?,
        },
        Command::Run {
            model,
            prompt,
            temperature,
            max_tokens,
        } => {
            let params = runtime::InferParams {
                temperature: *temperature,
                max_tokens: *max_tokens,
                ..Default::default()
            };
            if !prompt.is_empty() {
                let text = prompt.join(" ");
                return run_native_prompt(model, &text, &params, a.json, a.quiet);
            }
            if !io::stdin().is_terminal() {
                let mut text = String::new();
                io::stdin()
                    .take(262145)
                    .read_to_string(&mut text)
                    .map_err(|_| "Expected UTF-8 input")?;
                return run_native_prompt(model, text.trim_end(), &params, a.json, a.quiet);
            }
            run_native_repl(model, &params, a.quiet)?;
            return Ok(None);
        }
        Command::Gui { port } | Command::Gateway(Gateway::Serve { port }) => {
            if (a.quiet || !io::stdout().is_terminal()) && std::env::var("NEURALFORGE_KEY").is_err()
            {
                return Err("Quiet or redirected serving requires NEURALFORGE_KEY".into());
            }
            runtime()?.block_on(gateway::serve(c, *port, !a.quiet))?;
            return Ok(None);
        }
        Command::Gateway(g) => match g {
            Gateway::Local { model, port } => {
                c.model = model.clone();
                c.port = *port;
                c.enabled = true;
                c.save()?;
                json!(c)
            }
            Gateway::Disable => {
                c.enabled = false;
                c.save()?;
                json!(c)
            }
            Gateway::Policy { policy } => {
                c.policy = policy.clone();
                c.save()?;
                json!(c)
            }
            Gateway::Models => gateway::models(&c),
            Gateway::Providers => providers::catalog_info(&c),
            Gateway::Usage => gateway::history(),
            Gateway::Stats => gateway::stats(),
            Gateway::ClearUsage => gateway::clear_usage()?,
            _ => runtime()?.block_on(gateway::cli(c, g))?,
        },
    };
    Ok(Some(v))
}
fn read_text_input(file: &PathBuf) -> Result<String, String> {
    let src: Box<dyn Read> = if file.as_os_str() == "-" {
        Box::new(io::stdin())
    } else {
        Box::new(std::fs::File::open(file).map_err(|e| e.to_string())?)
    };
    let mut s = String::new();
    src.take(262145)
        .read_to_string(&mut s)
        .map_err(|_| "Expected UTF-8 input")?;
    Ok(s)
}
fn run_native_prompt(
    model: &str,
    prompt: &str,
    params: &runtime::InferParams,
    as_json: bool,
    quiet: bool,
) -> Result<Option<Value>, String> {
    let msgs = vec![runtime::ChatMsg {
        role: "user".into(),
        content: prompt.into(),
    }];
    let mut noop = |_tok: &str| true;
    let mut printer = |tok: &str| {
        if !quiet {
            print!("{tok}");
            io::stdout().flush().ok();
        }
        true
    };
    let res = if as_json {
        runtime::chat_stream(model, &msgs, params, &mut noop)?
    } else {
        let _r = runtime::chat_stream(model, &msgs, params, &mut printer)?;
        if !quiet {
            println!();
        }
        return Ok(None);
    };
    Ok(Some(json!({
        "model": model,
        "text": res.text,
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "total_ms": res.total_ms,
        "done_reason": res.done_reason,
    })))
}
fn run_native_repl(model: &str, params: &runtime::InferParams, quiet: bool) -> Result<(), String> {
    let _ = runtime::get_model(model)?;
    let mut history: Vec<runtime::ChatMsg> = Vec::new();
    if !quiet {
        println!("NeuralForge runtime ({model}) • type /bye to exit");
    }
    loop {
        if !quiet {
            print!(">>> ");
            io::stdout().flush().ok();
        }
        let mut line = String::new();
        if io::stdin()
            .read_line(&mut line)
            .map_err(|e| e.to_string())?
            == 0
        {
            break;
        }
        let trimmed = line.trim();
        if trimmed == "/bye" || trimmed == "/exit" {
            break;
        }
        if trimmed.is_empty() {
            continue;
        }
        history.push(runtime::ChatMsg {
            role: "user".into(),
            content: trimmed.to_string(),
        });
        let mut printer = |tok: &str| {
            if !quiet {
                print!("{tok}");
                io::stdout().flush().ok();
            }
            true
        };
        let res = runtime::chat_stream(model, &history, params, &mut printer)?;
        if !quiet {
            println!();
        }
        history.push(runtime::ChatMsg {
            role: "assistant".into(),
            content: res.text,
        });
    }
    Ok(())
}
fn inspect_model(path: &std::path::Path) -> Result<Value, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("Cannot open file ({})", e.kind()))?;
    let mut magic = [0u8; 4];
    if file.take(4).read_exact(&mut magic).is_ok() && &magic == b"GGUF" {
        return model_ops::inspect_gguf(path);
    }
    inspect::inspect(path)
}
fn runtime() -> Result<tokio::runtime::Runtime, String> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| e.to_string())
}
fn diagnostics() -> Value {
    json!({"version":env!("CARGO_PKG_VERSION"),"os":std::env::consts::OS,"arch":std::env::consts::ARCH,"cpu_threads":std::thread::available_parallelism().ok().map(usize::from),"acceleration":"CPU · no GPU runtime loaded","analysis_limit_kib":256,"analyses":analysis::TOOLS,"report_count":artifacts::list().ok().and_then(|v|v.as_array().map(Vec::len))})
}

fn catalog() -> Value {
    serde_json::from_str(include_str!("../gui/catalog.json")).expect("embedded catalog")
}
#[cfg(test)]
mod contracts {
    #[test]
    fn catalog_examples() {
        let catalog = super::catalog();
        let items = catalog.as_array().unwrap();
        assert_eq!(items.len(), crate::analysis::TOOLS.len());
        for &kind in crate::analysis::TOOLS {
            let tool = items.iter().find(|t| t["id"] == kind).unwrap();
            crate::analysis::analyze(kind, tool["sample"].as_str().unwrap())
                .unwrap_or_else(|e| panic!("{kind} {e}"));
        }
    }
}
