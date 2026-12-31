# Getting started

## Install

```bash
cargo install canact --locked --features cli
```

Prebuilt archives ship on GitHub Releases (macOS, Linux, Windows x64):

```bash
curl --proto '=https' --tlsv1.2 -LsSf \
  https://github.com/canact/canact/releases/latest/download/canact-installer.sh | sh
```

```bash
brew trust canact/tap
brew install canact/tap/canact
```

Windows (Scoop, x64):

```powershell
scoop bucket add canact https://github.com/canact/scoop-bucket
scoop install canact/canact
```

Library (runtime only, no CLI):

```toml
canact = { version = "0.13", default-features = false, features = ["runtime"] }
```

MSRV is Rust 1.95.

## First probe

```bash
canact probe --provider ollama --model llama3.2:3b --cheap --json
```

The built-in Ollama URL is `http://127.0.0.1:11434/v1`. That string
is the crate constant `OLLAMA_BASE_URL`. Nothing reads an environment
variable of that name. Pass `--base-url` to use a different URL.
With `--model` on that URL, the catalog call is one `POST /api/show`
for that id. Context and vision come from that reply.

`--cheap` is `--suite=policy` (host-policy fields, 4k ladder).
`--full` adds sequencing and the 8k/16k ladder. `--suite=all`
adds diagnostics.

Cloud hosts need a key before any HTTP call. The first match in
this table wins. `--api-key` is visible in shell history and the
process list; prefer an env var. `canact probe --no-login` skips
stored Grok and Claude Code logins. Env vars still apply.
`canact probe --dry-run` prints the provider, the model id when
`--model` is set, redacted base URL, suite, context ladder, and
probe names, then exits. JSON adds
`contextLadder`. `--advertised-context` skips a later rung larger
than that prior. The 4096 rung still runs. Dry-run does not read a
login, the cache, or the network.
`canact probe --fail-on weak` exits 2 when a finished row is Weak.
`--fail-on degraded` also exits 2 for Medium. A skipped row or a
probe error does not count. An unknown value exits 1. Without
`--fail-on`, exit 2 is only when native and XML tool calling both
completed below Medium. A run whose tool probes did not finish
exits 0, is not cached, and says so on stderr. A live HTTP 429
aborts with exit 1, prints no card, and is not cached.

| Provider label | Default URL when `--base-url` is omitted | What is tried, first match wins | Stored login |
| --- | --- | --- | --- |
| empty | `https://api.openai.com/v1`, unless a key selects the xAI, Anthropic, or OpenRouter host | `--api-key`, else `OPENAI_API_KEY`, else `XAI_API_KEY` then `GROK_API_KEY` then Grok login, else `ANTHROPIC_AUTH_TOKEN` then `ANTHROPIC_API_KEY` then Claude Code login, else `OPENROUTER_API_KEY` | Grok login unless `--api-key`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `XAI_API_KEY`, or `GROK_API_KEY` is set. An Anthropic env key does not skip it. Claude Code login runs only when nothing earlier matched. `--no-login` skips only those two helpers. |
| `xai`, `grok`, `api.x.ai`, `x.ai` | `https://api.x.ai/v1` | `--api-key`, else `XAI_API_KEY`, else `GROK_API_KEY`, else Grok login. Ignores `OPENAI_API_KEY`. | `~/.grok/auth.json`. A named xAI provider still loads it when `OPENAI_API_KEY` is set. |
| `grok-build`, `xai-grok-build`, `cli-chat-proxy.grok.com`, and the `-messages` pair | `https://cli-chat-proxy.grok.com/v1` | Same xAI pack | Same Grok login |
| `claude`, `anthropic`, `api.anthropic.com` | `https://api.anthropic.com/v1` | `--api-key`, else `ANTHROPIC_AUTH_TOKEN`, else `ANTHROPIC_API_KEY`, else Claude Code. Ignores OpenAI and xAI. | Claude Code login |
| `openrouter`, `openrouter.ai` | `https://openrouter.ai/api/v1` | `--api-key`, else `OPENAI_API_KEY`, else `OPENROUTER_API_KEY`. No stored login. | none |
| `groq`, `api.groq.com` | `https://api.groq.com/openai/v1` | `--api-key`, else `GROQ_API_KEY`. No stored login. | none |
| `amazon-bedrock`, `bedrock` | `https://bedrock-runtime.us-east-1.amazonaws.com` | `--api-key`, else `AWS_BEARER_TOKEN_BEDROCK`. No stored login. | none |
| `openai-codex`, `codex` | `https://api.openai.com/v1` | `--api-key`, else `OPENAI_API_KEY`. No stored login. | none |
| `ollama`, `localhost`, `127.0.0.1`, `::1`, `0.0.0.0` | `http://127.0.0.1:11434/v1` (this constant, not an environment variable) | none | none |
| `lmstudio` | `http://127.0.0.1:1234/v1` | none | none |
| `vllm` | `http://127.0.0.1:8000/v1` | none | none |

Cache list, matrix, and export treat the labels in one row as one
card. On the grok-build row, the chat labels share a card and the
messages labels share a different card.

Auth, a missing model, and connect failures abort
the suite.

`--json` prints the host-policy envelope. Field definitions and
the rest of that object are in [Read the card](read-the-card.md).
Dry runs that do not call a model live in the repo
[`examples/`](https://github.com/canact/canact/tree/main/examples)
directory.

## Local proxy

Cursor, Continue, and Cline already speak Chat Completions. This command runs the probe suite, prints tools, vision, context, prompt cache, and any encode-loss line on stderr, then listens.

```bash
canact proxy --profile <wiremux-profile>
```

Set `OPENAI_BASE_URL` to `http://127.0.0.1:8787/v1`. If tools fail or are skipped, canact exits and does not open the port. `--listen` changes the address (loopback only, default `127.0.0.1:8787`). The profile endpoint must list exactly one model. This command does not choose among several, and it does not listen when the list is empty or has more than one. That error names the profile `id`, including when `--profile` is a file path.
