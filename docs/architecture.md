# Architecture

canact is one crate: a library plus an optional `canact` binary.

```text
src/lib.rs          public types and re-exports
  cache             probes.json (30-day TTL, not the CLI envelope)
  endpoint          provider URL and host-family hints
  types             CapabilityProfile, levels, host-policy fields
  error             Auth / NotFound / rate limit abort; Transient stays session-local
                    a window rejection keeps the last ladder rung
                    a rate-limit string is not a larger window
                    a safety stop is Transient and is not cached
                    a malformed tool call is a completed Weak
  runtime           ProbeClient, ProbeRunner, graders
                    streaming probe wall clock 180 seconds; named Ollama model shows only that id
  adapters/openai   OpenAI-compat, Anthropic, Ollama, xAI
src/bin/canact.rs   CLI, export, `canact mcp`, and `canact proxy` (feature `cli`)
  export            Aider / Cline overlays
```

Default features are empty. A library pin uses `default-features =
false` plus `runtime`. The binary needs `--features cli`.

The host-policy card is the product: `max_tools`, edit-format
ladder, XML fallback, and JSON repair. Graders live next to the
probes they score. Types and CLI goldens are the source of truth.

Tests: `cargo test --locked --features runtime --lib`. Local gate:
`make check`.
