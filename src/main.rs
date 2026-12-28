mod analysis;
mod artifacts;
mod config;
mod gateway;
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
    /// Inspect a local file or stdin (-)
    Analyze {
        #[arg(value_parser=["dataset","context","evaluation","embeddings"])]
        kind: String,
        file: PathBuf,
        #[arg(long)]
        save: bool,
    },
    #[command(subcommand)]
    /// Manage providers, run inference and inspect metadata
    Gateway(Gateway),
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
    /// Read retained request metadata
    Usage,
    /// Check model discovery on the enabled provider
    Health,
    /// Query the configured local server for its model IDs
    Discover,
    /// Save a routing preference. All current routes are local
    Policy { policy: Policy },
    /// Send one text prompt to mock or local
    Chat { model: String, prompt: String },
    /// Generate one embedding from text
    Embed { model: String, text: String },
    /// Time one to twenty local calls
    Benchmark {
        model: String,
        #[arg(long,default_value_t=3,value_parser=clap::value_parser!(u8).range(1..=20))]
        runs: u8,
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
            let src: Box<dyn Read> = if file.as_os_str() == "-" {
                Box::new(io::stdin())
            } else {
                Box::new(std::fs::File::open(file).map_err(|e| e.to_string())?)
            };
            let mut s = String::new();
            src.take(262145)
                .read_to_string(&mut s)
                .map_err(|_| "Expected UTF-8 input")?;
            artifacts::run(kind, &s, *save)?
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
            Gateway::Usage => gateway::history(),
            _ => runtime()?.block_on(gateway::cli(c, g))?,
        },
    };
    Ok(Some(v))
}
fn runtime() -> Result<tokio::runtime::Runtime, String> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| e.to_string())
}
