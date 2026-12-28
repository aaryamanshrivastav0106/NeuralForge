![NeuralForge — Local AI workbench](docs/cover.svg)

<p align="center">
  <a href="https://aaryamanshrivastav0106.github.io/NeuralForge/"><b>Project site</b></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="GUIDE.md">User guide</a> ·
  <a href="GUIDE.md#api-and-privacy">API &amp; privacy</a> ·
  <a href="PLAN.md">Architecture</a>
</p>

**Test an AI client before you install a model.** NeuralForge bundles a Rust CLI, a browser workbench and a loopback gateway. Start with the built-in echo provider, then point the same client at a local inference server. You choose where each request goes.

![A mock chat request and its response in the NeuralForge Playground](docs/playground.png)

## Quick start

Install a current stable [Rust toolchain](https://rustup.rs/). From a terminal, run

```sh
git clone https://github.com/aaryamanshrivastav0106/NeuralForge.git
cd NeuralForge
cargo build --release --locked
cargo run --release --locked -- gui
```

Open **http://127.0.0.1:8080/** and enter the session key printed in the terminal. In **Playground**, select `mock`, enter a message and press **Ctrl + Enter**. Stop the gateway with **Ctrl + C**.

Prefer the terminal? These commands run independently of the web server.

```sh
cargo run --release -- gateway chat mock "Hello"
cargo run --release -- gateway benchmark mock --runs 5
cargo run --release -- analyze dataset examples/records.jsonl
```

The sample has four records. Look for one duplicate, one null label and a change in the type of `id`. Add `--save` to keep a report. Run `neuralforge reports` with the built binary to find its SHA-256 identifier.

## What you can do

| Workflow | Where to start |
| --- | --- |
| Exercise a client | Test model listing, chat, SSE streaming and single-string embeddings against the [local API](GUIDE.md#api-and-privacy). |
| Connect a model | Set a trusted loopback port and model ID in **Providers**, then select the `local` alias. |
| Inspect data | Find malformed JSON Lines, duplicate records, missing fields and type changes in **Workbench**. |
| Compare outputs | Calculate exact-match scores, count repeated lines or measure cosine similarity between two vectors. |
| Review a run | Open **Activity** to see timings, status and reported tokens. Export metadata as JSON. |

## Scope of the preview

The mock provider echoes text and generates byte histograms. It does not run an LLM. Local inference requires your own compatible server. No cloud routes or paid fallback are active. The CLI and GUI share settings and saved reports.

The gateway is designed for one trusted user. Anyone with its session key can change the configured provider. Keep the port on loopback. Usage history excludes message bodies. Explicitly saved reports can contain field names and a short text preview.

[Build and test](GUIDE.md#build-and-verify) · [Verification notes](VERIFICATION.md) · [Known limits and roadmap](PLAN.md)
