# canact 0.13.2

## Highlights

ProbeRunner keeps encode_loss when the host ProbeClient sets it. An empty list stays empty and is not part of the printed card.

Suite requests stay uncached unless the host calls ProbeRunner::prompt_cache. That call does not set cache_breakpoint.

## Bug fixes

- **Encode-loss lines disappeared after the suite run.** When the host ProbeClient sets encode_loss, or yields an EncodeLoss stream chunk, ProbeRunner keeps those lines on that probe result. The score does not change. An empty list stays empty and is not part of the printed card ([#510](https://github.com/canact/canact/pull/510)).

## New features

- **Opt in to a short prompt cache for the suite.** ProbeRunner::prompt_cache copies that setting onto each suite request. Suite requests stay uncached unless the host calls ProbeRunner::prompt_cache. That call does not set cache_breakpoint ([#510](https://github.com/canact/canact/pull/510)).

## Upgrading

A runtime-only host that only calls .suite() then run_detailed sends the same requests and reads the same card as 0.13.1.

ProbeResult grew encode_loss. A struct literal in another crate must set it. A host that only reads the profile still compiles. PROBE_SUITE_VERSION stays 97. The cache key does not include the lines or the prompt-cache knob.

```bash
cargo install canact --locked --features cli
```

A library dependency `version = "0.13"` selects this release.

## Full changelog

https://github.com/canact/canact/compare/v0.13.1...v0.13.2
