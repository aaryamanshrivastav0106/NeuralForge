# Preview verification

Tested on x86-64 Windows with Rust 1.100.1. See the [test instructions](GUIDE.md#build-and-verify) to reproduce the checks.

| Check | Result |
| --- | --- |
| Rust formatting, Clippy with warnings denied, JavaScript syntax and locked release build | Passed |
| Rust analysis tests | 2 passed |
| Python CLI tests | 4 passed |
| Python OpenAI client | Model list, chat, SSE and embeddings passed against offline fixtures |
| Microsoft Edge | Playground, report integrity, settings, metadata privacy and mobile layout passed |
| Gateway boundaries | Rejected missing authentication, unexpected hosts and origins, invalid input and oversized bodies |

Live inference, paid providers and other operating systems were not tested. These checks do not constitute an independent security audit.
