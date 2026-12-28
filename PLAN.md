# Architecture

NeuralForge embeds the browser assets at compile time. The CLI and HTTP handlers use the same configuration, inference and analysis modules. No Python interpreter is required at runtime.

| Component | Responsibility |
| --- | --- |
| [main.rs](src/main.rs) | Command parsing, first-run choice and runtime startup |
| [config.rs](src/config.rs) | Versioned settings, validation and local storage |
| [gateway.rs](src/gateway.rs) | Loopback HTTP, authentication, routing, streaming and usage history |
| [analysis.rs](src/analysis.rs) | Dataset, context, evaluation and vector analysis |
| [artifacts.rs](src/artifacts.rs) | Content-addressed reports and integrity verification |
| [gui](gui/) | Embedded browser interface |

## Trust boundaries

The local account, state directory and configured provider must be trusted. API clients with a gateway key have administrative access. The server restricts Host and Origin, caps payloads, disables upstream redirects and proxies, and does not forward client credentials. It renders model responses as text. Content hashes can detect corrupted reports but do not establish the identity of their author.

A malicious browser extension, a compromised local account or an inference server forwarding data elsewhere can violate these assumptions. Never expose the server to a network. Keep report files private.

## Next milestones

- Verify against live local inference servers and separate administrative and inference permissions.
- Measure streaming failures, throughput and concurrency on reproducible workloads.
- Add explicit routing constraints, provider limits and cost evidence before enabling remote providers.
- Expand experiment tracking, resumable pipelines and optional ML tools with resource limits.
- Complete independent security review and cross-platform packaging before a stable release.
