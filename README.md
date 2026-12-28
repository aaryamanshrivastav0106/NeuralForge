![NeuralForge — Local AI workbench](docs/cover.svg)

<p align="center">
  <a href="https://aaryamanshrivastav0106.github.io/NeuralForge/"><b>Project site</b></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="GUIDE.md">User guide</a> ·
  <a href="GUIDE.md#api-and-privacy">API &amp; privacy</a> ·
  <a href="PLAN.md">Architecture</a>
</p>

**NeuralForge is a local AI workbench and LLM gateway written in Rust.** Use it to test an OpenAI-compatible client, measure local inference latency, or check the data behind an evaluation. The CLI and browser UI share one binary, configuration and report store.

Start with the **offline mock** to test your integration without a model download or cloud account. When you have a compatible local server, switch from `mock` to `local` and keep the same client URL.

| I want to… | Start here |
| --- | --- |
| Test a chat or embedding client | [Gateway endpoints and streaming](#local-llm-gateway) |
| Find data problems or score predictions | [Four runnable examples](#analysis-examples) |
| Measure latency and inspect failures | [Benchmarking and request history](#benchmarking-and-request-history) |
| Run everything in my browser | [Launch the workbench](#quick-start) |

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

Prefer the terminal? Try the mock provider without starting the web server.

```sh
cargo run --release --locked -- gateway chat mock "Hello"
```

## Local LLM gateway

Point your client at `http://127.0.0.1:8080/v1` and use the private session key from the terminal. The gateway implements a subset of the OpenAI API. See the [Python SDK example](GUIDE.md#api-and-privacy) for a streaming request.

| Endpoint | Supported behavior |
| --- | --- |
| `GET /v1/models` | List configured aliases, including the built-in `mock`. |
| `POST /v1/chat/completions` | Send text messages and receive JSON or a Server-Sent Events stream. |
| `POST /v1/embeddings` | Generate a vector from one input string. |

To use your own model, open **Providers**, enter the port of a trusted OpenAI-compatible server on `127.0.0.1` and its exact model ID, enable the provider and save. Check discovery, then choose `local` in **Playground**. [Configure via CLI →](GUIDE.md#local-provider)

## Analysis examples

These examples run offline from the repository root. In the GUI, open **Workbench** and use **Load example** to try the same types of analysis.

| Analysis | Sample input | What to look for |
| --- | --- | --- |
| Dataset quality | [records.jsonl](examples/records.jsonl) | Four rows, one duplicate, one null label and a type change in `id`. Also detects malformed records and missing fields. |
| Exact-match evaluation | [predictions.jsonl](examples/predictions.jsonl) | Two of three predictions match. Capitalization matters. |
| Context inspection | [context.txt](examples/context.txt) | One repeated line. Counts whitespace-separated words, not model tokens. |
| Embedding similarity | [vectors.json](examples/vectors.json) | Cosine similarity of 0.8 between two vectors. |

```sh
cargo run --release --locked -- analyze dataset examples/records.jsonl
cargo run --release --locked -- analyze evaluation examples/predictions.jsonl
cargo run --release --locked -- analyze context examples/context.txt
cargo run --release --locked -- analyze embeddings examples/vectors.json
```

Append `--json` for compact machine-readable output or `--save` to keep a report. Run `cargo run --release --locked -- reports` to list saved SHA-256 identifiers. Pass an ID to the same command to verify and read the report.

## Benchmarking and request history

```sh
cargo run --release --locked -- gateway benchmark mock --runs 5
cargo run --release --locked -- gateway usage
```

The benchmark reports median and p95 latency for serial requests, including metadata writes. The mock measures local overhead. To measure inference, replace `mock` with `local` after configuring your model.

Open **Activity** to review status codes, latency and provider-reported token counts, or export the history as JSON. Streaming latency measures time to response headers. It excludes the time to finish generating the answer.

## Scope of the preview

The mock provider echoes text and generates byte histograms. It does not run an LLM. Local inference requires your own compatible server. No cloud routes or paid fallback are active. The CLI and GUI share settings and saved reports.

The gateway is designed for one trusted user. Anyone with its session key can change the configured provider. Keep the port on loopback. Usage history excludes message bodies. Explicitly saved reports can contain field names and a short text preview.

[Build and test](GUIDE.md#build-and-verify) · [Verification notes](VERIFICATION.md) · [Known limits and roadmap](PLAN.md)
