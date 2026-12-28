# NeuralForge 0.1.0 · Windows preview

One Rust executable serves a browser workbench and an OpenAI-compatible subset. It also runs CLI operations without a server, Python or a cloud account. Build from the repository root with cargo build --release --locked. The tested target is x86-64 Windows.

## Start here

Open PowerShell in target/release after building.

```powershell
.\neuralforge.exe
```

Select **2** for the GUI, **1** for CLI help, or **3** to keep choosing at launch. You can also run ` .\neuralforge.exe gui ` directly. Visit **http://127.0.0.1:8080/** in your browser and enter the session key printed in the terminal. Keep that terminal open. Ctrl+C stops the service. Use `gui --port 8081` if the port is busy. The printed address must match the browser address, including the port.

- **Playground** sends one text chat or embedding request. Start with mock. It echoes the last message or returns a normalized byte histogram for protocol tests. It does no language inference.
- **Workbench** analyzes text locally. Choose an analysis and load an example. Saving is optional. A saved report can include field names and a short word preview. Open a saved report by its content hash to check integrity.
- **Activity** shows retained request metadata, including errors after routing. Export saves JSON. Refresh to include other CLI activity. Streaming timings cover upstream startup only. Later stream failures and streamed token usage are not counted.
- **Providers** configures a single trusted loopback inference server. Enter its port and exact installed model ID, enable it, save, then check discovery. Select the local alias in Playground. A successful discovery only confirms that the model list is available. The provider must support the requested operation.

## CLI

Run these examples from the binary folder. Use --json for compact command results, --quiet to suppress normal output, and --help at any level. Invalid arguments exit with 2, operating errors with 1. With no command in CI or a redirected input stream the program prints configuration.

```powershell
.\neuralforge.exe mode both
.\neuralforge.exe config
.\neuralforge.exe gateway models
.\neuralforge.exe gateway chat mock "Hello"
.\neuralforge.exe gateway embed mock "Test input"
.\neuralforge.exe gateway benchmark mock --runs 5
.\neuralforge.exe --json gateway usage
'{"expected":"yes","actual":"yes"}' | .\neuralforge.exe analyze evaluation - --save
.\neuralforge.exe reports
.\neuralforge.exe analyze dataset .\records.jsonl
.\neuralforge.exe gateway serve --port 8080
```

Use `reports ID` to verify and read an artifact. The 256 KiB UTF-8 analysis limit applies to files and stdin. Dataset input is JSON Lines with up to 64 distinct top-level keys. Evaluation compares expected and actual strings, ignoring invalid rows in the denominator. Context counts whitespace words, not model-specific tokens. Embeddings analysis takes a pair of vectors such as [[1,2],[3,4]]. The benchmark runs serial calls with a fixed prompt, includes metadata persistence and aborts on error. Do not put sensitive prompts in command arguments or shell history.

### Local provider

With a trusted OpenAI-compatible server already running, replace MODEL_ID with a real installed model. Stop a running NeuralForge instance before changing settings via CLI, then restart to reload. GUI changes take effect immediately in the serving process.

```powershell
.\neuralforge.exe gateway local MODEL_ID --port 11434
.\neuralforge.exe gateway discover
.\neuralforge.exe gateway health
.\neuralforge.exe gateway policy local-only
.\neuralforge.exe gateway chat local "Hello"
.\neuralforge.exe gateway disable
```

Only mock and local are registered. The local adapter sends HTTP to 127.0.0.1 on the configured port under /v1. It does not forward the gateway key, follow redirects or use system proxies. Pick only a provider you trust to process data locally. A local relay could itself send data to a remote service. The three stored preferences local-only, free-only and allow-paid-fallback all restrict this preview to the same two routes. No cloud billing, automatic retries, third-party quotas or paid fallback are implemented.

### API and privacy

The public health and ready routes check the running gateway. Data routes require Authorization with a Bearer key. A random session key is created at interactive startup. Restart to rotate it. For automation supply NEURALFORGE_KEY in the environment using a secret manager, with 32–256 printable non-space ASCII characters. Replace the variable and restart to rotate. Quiet or redirected service startup requires this variable. All holders have administrative access, including changing the local destination. Do not share the key or expose the port.

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1",
                api_key=os.environ["NEURALFORGE_KEY"], max_retries=0)
print(client.models.list())
for chunk in client.chat.completions.create(
    model="mock", messages=[{"role":"user","content":"Hello"}], stream=True
):
    print(chunk.choices[0].delta.content or "", end="")
print(client.embeddings.create(model="mock", input="Hello").data[0].embedding)
```

Supported endpoints are GET /v1/models, POST /v1/chat/completions and POST /v1/embeddings. Use text messages, one embedding string and a 1 MiB HTTP body limit. Local responses are capped at 8 MiB. Upstream SSE events pass through with the provider's original model ID. Tool calls, images, structured output and batches are unsupported. Extra request options may be ignored. API errors from framework limits may be plain text.

State lives under the user profile in .neuralforge or NEURALFORGE_HOME. Version 1 config.json includes mode, policy, enabled, model, port, timeout (1–300 seconds), concurrency (1–16, change offline) and history (0–1000). Default concurrency is 4 and history is 100. Setting history to zero stops new writes and leaves old entries intact. usage.json contains metadata, not message text. Saved reports are plaintext and include the input SHA-256 hash. Protect the state directory. Back it up while stopped and restore to a separate directory with NEURALFORGE_HOME. No automatic artifact deletion. Logs and reports are local. No background service is installed.

## Build and verify

Use a current Rust toolchain with rustfmt and Clippy. From the source directory run the following. Python dependencies are test-only. The browser test uses installed Microsoft Edge and an isolated temporary profile. No live model is contacted.

```powershell
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
cargo build --release --locked
$env:NF_BIN = (Resolve-Path target/release/neuralforge.exe).Path
python tests/cli_test.py
python -m pip install openai==3.76.1 playwright==1.66.1
python tests/integration.py
```

On Linux and macOS the source build command is the same. Run ./target/release/neuralforge gui. Those targets have not been tested. To update, stop the server, back up state and replace the binary. See PLAN.md for trust boundaries and remaining milestones. Keep GUI and CLI behavior in shared Rust services. Extend fixture tests for new provider capabilities. A live local model and a completed security review are still needed before production use.
