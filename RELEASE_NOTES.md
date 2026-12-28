# canact 0.13.2

## Highlights

A rate limit stops the rest of the suite. The runner returns that error and does not send the later probes.

Probe results keep encode-loss lines from the host client. An empty list stays empty and is not part of the printed card.

## Bug fixes

- **A rate limit still started later probes.** `run_detailed` now returns the rate-limit error and does not wait out `retry_after`. `canact probe` prints `error: rate limited` and exits 1. It does not print a card. The context ladder, the max-output probe, and the XML tool probe do not start after that error ([#520](https://github.com/canact/canact/pull/520)).

- **A streaming tool probe could run until the stream ended.** A stream that keeps sending bytes stops after 180 seconds. That probe is `Probe failed:` and is not stored. The rest of the suite can still finish ([#520](https://github.com/canact/canact/pull/520)).

- **Naming one local Ollama model listed every installed model.** On `http://127.0.0.1:11434`, `http://localhost:11434`, or `http://[::1]:11434`, `--model` is one `POST /api/show` for that id. Context and vision come from that reply ([#520](https://github.com/canact/canact/pull/520)).

- **A non-tool probe was saved as "does not support tools".** When the error text said that, and the probe was not a tool probe, the suite stored a Weak row. That row is not stored now. The result is `Probe failed:` and the next run asks again ([#519](https://github.com/canact/canact/pull/519)).

- **Encode-loss lines disappeared after the suite run.** When the host ProbeClient sets encode_loss, or yields an EncodeLoss stream chunk, ProbeRunner keeps those lines on that probe result. The score does not change. An empty list stays empty and is not part of the printed card ([#510](https://github.com/canact/canact/pull/510)).

## New features

- **Opt in to a short prompt cache for the suite.** ProbeRunner::prompt_cache copies that setting onto each suite request. Suite requests stay uncached unless the host calls ProbeRunner::prompt_cache. That call does not set cache_breakpoint ([#510](https://github.com/canact/canact/pull/510)).

## Upgrading

A runtime-only host that only calls `.suite()` then `run_detailed` still leaves prompt cache off. A rate limit now ends the suite. A named model on the built-in Ollama URL is one show call.

`ProbeResult` grew `encode_loss`. A struct literal in another crate must set it. A host that only reads the profile still compiles. `PROBE_SUITE_VERSION` stays 97. The cache key does not include the lines or the prompt-cache knob. No other public field was added in this release.

```bash
cargo install canact --locked --features cli
```

A library dependency `version = "0.13"` selects this release.

## Full changelog

https://github.com/canact/canact/compare/v0.13.1...v0.13.2
