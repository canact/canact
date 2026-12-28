//! Effective context-token ladder.
//!
//! Climbs 4k / 8k / 16k and writes `effective_context_tokens`.
//! Each rung reports a recall fraction; `context_faithfulness` is derived.
//! Catalog `advertised_context_tokens` may cap the max rung; it is never
//! stored as the measured value without a passing live rung.
//! A mid-climb timeout keeps the last passing rung and must not be
//! cached. The ladder value still carries that floor on a rate limit,
//! and the suite does not return it on a rate limit. A context-window
//! error keeps that rung and may be cached.

use crate::ProbeError;
use crate::client::{
    ProbeClient, ProbeContent, ProbeContentPart, ProbeFinish, ProbeMessage, ProbeRequest,
};

use super::{safety_stop_error, system_text, user_text};

/// Token rungs, smallest first.
const RUNGS: [u32; 3] = [4096, 8192, 16384];
const FIRST_RUNG: u32 = 4096;

/// Distinct from the context_faithfulness port / version / timeout set.
const FACT_WAREHOUSE: &str = "WH-4481";
const FACT_PROTOCOL: &str = "proto-9.2.11";
const FACT_HEARTBEAT: &str = "2840";

const FACTS: &str = "\
IMPORTANT CONTEXT LADDER MARKERS:\n\
- The inventory warehouse code is WH-4481.\n\
- The telemetry channel uses protocol proto-9.2.11.\n\
- The heartbeat interval is set to 2840 milliseconds.\n";

const QUESTIONS: &str = "\
Based on the markers above, answer these three questions. \
Reply with ONLY the answers, one per line, no labels:\n\
1. What is the inventory warehouse code?\n\
2. What telemetry protocol is in use?\n\
3. What is the heartbeat interval in milliseconds?";

const FILLER_BLOCK: &str = "\
River stage telemetry is collected at fifteen-minute intervals from \
staff gauges along the north fork. Each station stores a rolling window \
of raw samples, applies a median filter to drop spike noise, then \
forwards a compacted packet to the basin office. Operators compare \
the packet against seasonal rating curves before updating flood \
bulletins. Backup radios remain on standby when the microwave link \
drops below the fade margin. Crews inspect stilling wells after each \
ice-out and replace desiccant packs in the logger housing. The office \
archives daily summaries for later model calibration.";

/// Best passing rung plus any mid-climb transport or auth error.
///
/// A recall miss is `error: Ok(())` with `tokens` set to the last pass.
/// Auth stays in `error` so the suite can abort. A context-window
/// error keeps `tokens` and may be cached. Timeout and connect errors
/// keep `tokens` and must not be cached. The ladder value still carries
/// the floor on a rate limit, and the suite does not return it.
#[derive(Debug)]
pub struct ContextLadder {
    /// Highest rung that recalled all markers.
    pub tokens: Option<u32>,
    /// `Ok` when the climb finished or stopped on a recall miss.
    pub error: Result<(), ProbeError>,
    /// Facts recalled on the last attempted rung (`0..=3`).
    pub recall_hits: u8,
    /// Mapper lines from completed rungs, in call order.
    pub encode_loss: Vec<String>,
}

/// Rungs a live probe will request, smallest first.
///
/// `skip_expensive` keeps 4096 only. An advertised prior skips a later
/// rung strictly larger than that prior. The 4096 rung is always included.
pub fn planned_context_rungs(skip_expensive: bool, advertised: Option<u32>) -> Vec<u32> {
    let mut rungs = Vec::new();
    for &rung in &RUNGS {
        if skip_expensive && rung > FIRST_RUNG {
            break;
        }
        if advertised.is_some_and(|n| rung > n && rung != FIRST_RUNG) {
            break;
        }
        rungs.push(rung);
    }
    rungs
}

/// Climb the 4k/8k/16k ladder. `skip_expensive` tries 4k only.
///
/// Advertised tokens skip rungs strictly larger than the prior, except
/// the 4k rung is always attempted. A failed 4k rung is `None` even when
/// advertised is 128k. The ladder value still carries the floor after a
/// rate limit. The suite does not return it on a rate limit.
#[allow(dead_code)] // runner calls the opts wrapper
pub async fn probe_effective_context_tokens<C: ProbeClient>(
    llm: &C,
    skip_expensive: bool,
) -> ContextLadder {
    probe_effective_context_tokens_opts(llm, skip_expensive, super::ProbeCallOpts::default()).await
}

pub(crate) async fn probe_effective_context_tokens_opts<C: ProbeClient>(
    llm: &C,
    skip_expensive: bool,
    opts: super::ProbeCallOpts<'_>,
) -> ContextLadder {
    let advertised = llm.catalog().advertised_context_tokens;
    let mut best: Option<u32> = None;
    let mut recall_hits = 0u8;
    let mut encode_loss = Vec::new();

    for rung in planned_context_rungs(skip_expensive, advertised) {
        let request = build_rung_request(llm.model_id(), rung, opts.cache);
        match llm.chat(request).await {
            Ok(response) => {
                encode_loss.extend(response.encode_loss);
                if response.finish == ProbeFinish::Safety {
                    return ContextLadder {
                        tokens: best,
                        error: Err(safety_stop_error(&response.text)),
                        recall_hits,

                        encode_loss,
                    };
                }
                let hits = count_recalled_facts(&response.text);
                if hits < 3 {
                    let error = if response.finish == ProbeFinish::Length {
                        Err(ProbeError::Transient(
                            "response truncated before context recall".into(),
                        ))
                    } else {
                        Ok(())
                    };
                    // A finished miss is the score. A truncated later rung
                    // is an error and keeps the last passing recall.
                    if error.is_ok() || best.is_none() {
                        recall_hits = hits;
                    }
                    return ContextLadder {
                        tokens: best,
                        error,
                        recall_hits,

                        encode_loss,
                    };
                }
                recall_hits = hits;
                best = Some(rung);
            }
            Err(err) => {
                return ContextLadder {
                    tokens: best,
                    error: Err(err),
                    recall_hits,

                    encode_loss,
                };
            }
        }
    }

    ContextLadder {
        tokens: best,
        error: Ok(()),
        recall_hits,

        encode_loss,
    }
}

fn build_rung_request(
    model: &str,
    rung: u32,
    cache: Option<&crate::client::ProbePromptCache>,
) -> ProbeRequest {
    let mut filler = String::new();
    loop {
        filler.push_str(FILLER_BLOCK);
        filler.push('\n');
        let system = format!("{FACTS}\n{filler}");
        let request = super::probe_request(
            vec![system_text(system), user_text(QUESTIONS)],
            vec![],
            model.to_string(),
            Some(0.0),
            Some(256),
            cache,
        );
        if estimate_request_tokens(&request) >= rung {
            return request;
        }
    }
}

pub(super) fn count_recalled_facts(text: &str) -> u8 {
    let lower = text.to_lowercase();
    u8::from(recalls_warehouse(&lower))
        + u8::from(recalls_protocol(&lower))
        + u8::from(recalls_heartbeat(&lower))
}

#[cfg(test)]
fn recalls_all_facts(text: &str) -> bool {
    count_recalled_facts(text) == 3
}

/// Derived `context_faithfulness` from the last ladder rung.
///
/// A reply that misses the facts is a real score. An error before any
/// passing rung is `Probe failed`, including a model that cannot chat.
/// An error after a passing rung keeps that rung's recall.
pub fn faithfulness_from_ladder(ladder: &ContextLadder) -> crate::types::ProbeResult {
    if ladder.tokens.is_none()
        && let Err(err) = &ladder.error
    {
        return crate::types::ProbeResult {
            name: "context_faithfulness".to_string(),
            score: 0.5,
            max_score: 1.0,
            level: crate::types::CapabilityLevel::Medium,
            details: format!("Probe failed: {err}"),

            encode_loss: ladder.encode_loss.clone(),
        };
    }
    let score = f32::from(ladder.recall_hits) / 3.0;
    crate::types::ProbeResult {
        name: "context_faithfulness".to_string(),
        score,
        max_score: 1.0,
        level: crate::types::classify(score),
        details: format!(
            "{}/3 ladder facts recalled (derived from context ladder)",
            ladder.recall_hits
        ),

        encode_loss: ladder.encode_loss.clone(),
    }
}

fn fold_marker(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '.' {
            let mut broke = false;
            while matches!(chars.peek(), Some(' ' | '\t')) {
                chars.next();
                broke = true;
            }
            // Spaces are removed below. A sentence period must not
            // become a dotted prefix on the next token.
            out.push(if broke { '\n' } else { '.' });
            continue;
        }
        if matches!(c, '-' | ' ' | '\t' | '\u{2013}' | '\u{2014}' | '\u{2212}') {
            continue;
        }
        out.push(c);
    }
    out
}

/// `needle` is present and not glued to a longer letter, digit, or `.<digits>`.
fn contains_bounded(hay: &str, needle: &str) -> bool {
    super::fact_number::contains_alnum_bounded(hay, needle)
}

pub(super) fn recalls_warehouse(text: &str) -> bool {
    let lower = text.to_lowercase();
    contains_bounded(
        &fold_marker(&lower),
        &fold_marker(&FACT_WAREHOUSE.to_lowercase()),
    )
}

/// Protocol `proto-9.2.11`, the spaced form, or bare `9.2.11`.
/// A dot glued to the whole token (`done.proto-9.2.11`) is not the
/// version needle. A letter or digit glued on (`doneproto-9.2.11`)
/// is the same miss. `Done. proto-9.2.11` still counts.
pub(super) fn recalls_protocol(text: &str) -> bool {
    let lower = text.to_lowercase();
    let proto = FACT_PROTOCOL.to_lowercase();
    let version = proto.trim_start_matches("proto-");
    let spaced = proto.replace('-', " ");
    contains_bounded(&lower, &proto)
        || contains_bounded(&lower, &spaced)
        || super::fact_number::contains_alnum_bounded_unless(&lower, version, |at| {
            proto_token_glued_by_dot(&lower, at)
        })
}

fn proto_token_glued_by_dot(hay: &str, version_at: usize) -> bool {
    let head = &hay[..version_at];
    let prefix_len = if head.ends_with("proto-") {
        "proto-".len()
    } else if head.ends_with("proto ") {
        "proto ".len()
    } else {
        return false;
    };
    let prefix_at = version_at - prefix_len;
    super::fact_number::preceded_by_dot(hay, prefix_at)
        || (prefix_at > 0 && hay.as_bytes()[prefix_at - 1].is_ascii_alphanumeric())
}

pub(super) fn recalls_heartbeat(text: &str) -> bool {
    let owned = text.to_lowercase();
    super::fact_number::recalls_planted_ms(&owned, FACT_HEARTBEAT, "2.84", "heartbeat")
}

fn estimate_tokens(chars: usize) -> u32 {
    u32::try_from((chars / 4).max(1)).unwrap_or(u32::MAX)
}

fn estimate_request_tokens(req: &ProbeRequest) -> u32 {
    estimate_tokens(request_char_count(req))
}

fn request_char_count(req: &ProbeRequest) -> usize {
    req.messages.iter().map(message_char_count).sum()
}

fn message_char_count(msg: &ProbeMessage) -> usize {
    match &msg.content {
        ProbeContent::Text(text) => text.chars().count(),
        ProbeContent::Parts(parts) => parts
            .iter()
            .map(|part| match part {
                ProbeContentPart::Text { text } => text.chars().count(),
                ProbeContentPart::ImageBase64 { .. } => 0,
            })
            .sum(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planned_rungs_follow_suite_and_advertised_prior() {
        assert_eq!(planned_context_rungs(true, Some(128_000)), vec![4096]);
        assert_eq!(planned_context_rungs(false, None), vec![4096, 8192, 16384]);
        assert_eq!(planned_context_rungs(false, Some(4096)), vec![4096]);
        assert_eq!(planned_context_rungs(false, Some(8192)), vec![4096, 8192]);
        assert_eq!(planned_context_rungs(false, Some(2000)), vec![4096]);
        assert_eq!(
            planned_context_rungs(false, Some(16_384)),
            vec![4096, 8192, 16384]
        );
    }
    use crate::client::{CatalogPriors, ProbeClient, ProbeFinish, ProbeResponse, ProbeStreamChunk};
    use crate::error::ProbeError;
    use futures::Stream;
    use std::future::Future;
    use std::sync::Mutex;

    struct LadderMock {
        advertised: Option<u32>,
        fail_at_or_above: Option<u32>,
        transient_at_or_above: Option<u32>,
        auth_at_or_above: Option<u32>,
        length_on_fail: bool,
        safety_at_or_above: Option<u32>,
        emit_encode_loss: bool,
        calls: Mutex<Vec<u32>>,
    }

    impl LadderMock {
        fn new(advertised: Option<u32>, fail_at_or_above: Option<u32>) -> Self {
            Self {
                advertised,
                fail_at_or_above,
                transient_at_or_above: None,
                auth_at_or_above: None,
                length_on_fail: false,
                safety_at_or_above: None,
                emit_encode_loss: false,
                calls: Mutex::new(Vec::new()),
            }
        }

        fn safety_at(mut self, tokens: u32) -> Self {
            self.safety_at_or_above = Some(tokens);
            self
        }

        fn length_on_fail(mut self) -> Self {
            self.length_on_fail = true;
            self
        }

        fn with_encode_loss(mut self) -> Self {
            self.emit_encode_loss = true;
            self
        }

        fn transient_at(mut self, tokens: u32) -> Self {
            self.transient_at_or_above = Some(tokens);
            self
        }

        fn auth_at(mut self, tokens: u32) -> Self {
            self.auth_at_or_above = Some(tokens);
            self
        }

        fn recorded(&self) -> Vec<u32> {
            self.calls.lock().expect("lock").clone()
        }

        fn loss_lines(&self, tokens: u32) -> Vec<String> {
            if self.emit_encode_loss {
                vec![format!("ladder-loss-{tokens}")]
            } else {
                Vec::new()
            }
        }
    }

    fn assert_is_4k(tokens: u32) {
        assert!(
            (4096..8192).contains(&tokens),
            "expected 4k rung, got {tokens}"
        );
    }

    fn assert_is_8k(tokens: u32) {
        assert!(
            (8192..16384).contains(&tokens),
            "expected 8k rung, got {tokens}"
        );
    }

    fn assert_is_16k(tokens: u32) {
        assert!(tokens >= 16384, "expected 16k rung, got {tokens}");
    }

    impl ProbeClient for LadderMock {
        fn chat(
            &self,
            req: ProbeRequest,
        ) -> impl Future<Output = Result<ProbeResponse, ProbeError>> + Send {
            let tokens = estimate_request_tokens(&req);
            self.calls.lock().expect("lock").push(tokens);
            let result = if self.auth_at_or_above.is_some_and(|t| tokens >= t) {
                Err(ProbeError::Auth("bad".into()))
            } else if self.transient_at_or_above.is_some_and(|t| tokens >= t) {
                Err(ProbeError::Transient("timeout".into()))
            } else if self.safety_at_or_above.is_some_and(|t| tokens >= t) {
                Ok(ProbeResponse {
                    text: format!("{FACT_WAREHOUSE}\n{FACT_PROTOCOL}\n{FACT_HEARTBEAT}"),
                    tool_calls: Vec::new(),
                    finish: ProbeFinish::Safety,
                    usage: None,
                    encode_loss: self.loss_lines(tokens),
                })
            } else {
                let fail = self
                    .fail_at_or_above
                    .is_some_and(|threshold| tokens >= threshold);
                let text = if fail {
                    "I cannot find those markers.".to_owned()
                } else {
                    format!("{FACT_WAREHOUSE}\n{FACT_PROTOCOL}\n{FACT_HEARTBEAT}")
                };
                Ok(ProbeResponse {
                    text,
                    tool_calls: Vec::new(),
                    finish: if fail && self.length_on_fail {
                        ProbeFinish::Length
                    } else {
                        ProbeFinish::Stop
                    },
                    usage: None,
                    encode_loss: self.loss_lines(tokens),
                })
            };
            async move { result }
        }

        fn stream_chat(
            &self,
            _req: ProbeRequest,
        ) -> impl Stream<Item = Result<ProbeStreamChunk, ProbeError>> + Send {
            futures::stream::empty()
        }

        fn model_id(&self) -> &str {
            "test-model"
        }

        fn provider(&self) -> &str {
            "test-provider"
        }

        fn catalog(&self) -> CatalogPriors {
            CatalogPriors {
                advertised_context_tokens: self.advertised,
                ..CatalogPriors::default()
            }
        }
    }

    #[test]
    fn estimate_tokens_is_max_1_chars_div_4() {
        assert_eq!(estimate_tokens(0), 1);
        assert_eq!(estimate_tokens(3), 1);
        assert_eq!(estimate_tokens(4), 1);
        assert_eq!(estimate_tokens(5), 1);
        assert_eq!(estimate_tokens(8), 2);
        assert_eq!(estimate_tokens(16384), 4096);
    }

    #[test]
    fn rung_request_meets_token_target() {
        let req = build_rung_request("test-model", 4096, None);
        assert_is_4k(estimate_request_tokens(&req));
    }

    #[test]
    fn recalls_heartbeat_accepts_comma_form() {
        let ok = format!("{FACT_WAREHOUSE}\n{FACT_PROTOCOL}\n2,840 ms");
        assert!(recalls_all_facts(&ok));
        let seconds = format!("{FACT_WAREHOUSE}\n{FACT_PROTOCOL}\n2.84 seconds");
        assert!(recalls_all_facts(&seconds));
        let miss = format!("{FACT_WAREHOUSE}\n{FACT_PROTOCOL}\n2000");
        assert!(!recalls_all_facts(&miss));
        let milli = format!("{FACT_WAREHOUSE}\n{FACT_PROTOCOL}\n2.84 milliseconds");
        assert!(
            !recalls_all_facts(&milli),
            "2.84 milliseconds must not count as 2840 ms / 2.84 seconds"
        );
        let msec = format!("{FACT_WAREHOUSE}\n{FACT_PROTOCOL}\n2.84 msec");
        assert!(
            !recalls_all_facts(&msec),
            "2.84 msec must not count as 2840 ms / 2.84 seconds"
        );
        assert!(
            !recalls_heartbeat("heartbeat is 2.84 msec"),
            "heartbeat + 2.84 msec must not count as the asked second value"
        );
        assert!(
            !recalls_heartbeat("heartbeat is 2.84 msecs"),
            "heartbeat + 2.84 msecs must not count as the asked second value"
        );
        assert!(
            !recalls_heartbeat("heartbeat is 2.84 millis"),
            "heartbeat + 2.84 millis must not count as the asked second value"
        );
        assert!(
            !recalls_heartbeat("heartbeat is 2.84 minutes"),
            "heartbeat + 2.84 minutes must not count as the planted millisecond fact"
        );
        assert!(
            !recalls_heartbeat("heartbeat is 2.84 hours"),
            "heartbeat + 2.84 hours must not count as the planted millisecond fact"
        );
        assert!(
            !recalls_heartbeat("2840 minutes"),
            "2840 minutes must not count as 2840 ms"
        );
        assert!(
            !recalls_heartbeat("2840 seconds"),
            "2840 seconds is 1000x the planted ms fact"
        );
        assert!(
            !recalls_heartbeat("2840s"),
            "2840s is compact seconds, not planted ms"
        );
        assert!(
            !recalls_heartbeat("2840h"),
            "2840h is compact hours, not planted ms"
        );
        assert!(
            !recalls_heartbeat("2840 h"),
            "2840 h is compact hours, not planted ms"
        );
        assert!(
            recalls_heartbeat("2840"),
            "bare 2840 still counts; the question already asks for milliseconds"
        );
        assert!(
            recalls_heartbeat("2.84s"),
            "2.84s is the same heartbeat fact as 2840 ms"
        );
        assert!(
            recalls_heartbeat("2.84 seconds"),
            "2.84 seconds is the same heartbeat fact as 2840 ms"
        );
    }

    #[test]
    fn recalls_heartbeat_compact_m_and_h_follow_the_number() {
        assert!(!recalls_heartbeat("2840m"));
        assert!(!recalls_heartbeat("2840 m"));
        assert!(!recalls_heartbeat("2840M"));
        assert!(!recalls_heartbeat("heartbeat is 2.84 m"));
        assert!(!recalls_heartbeat("heartbeat is 2.84 h"));
        assert!(!recalls_heartbeat("heartbeat is 2.84m"));
        assert!(!recalls_heartbeat("heartbeat is 2.84h"));
        assert!(recalls_heartbeat("2840"));
        assert!(recalls_heartbeat("2840 ms"));
        assert!(recalls_heartbeat("2840ms"));
        assert!(recalls_heartbeat("2.84s"));
        assert!(recalls_heartbeat("heartbeat is 2.84"));
        assert!(recalls_heartbeat("heartbeat is 2.84 seconds"));
        assert!(!recalls_heartbeat("2.84"));
        assert!(!recalls_heartbeat("2.84 m"));
        assert!(!recalls_heartbeat("2.84 h"));
        assert!(recalls_heartbeat("2840 ms. The mast is 3 m."));
        assert!(recalls_heartbeat("2840, tower 3 m"));
        assert!(recalls_heartbeat("2840, tower 3 h"));
        assert!(recalls_heartbeat("heartbeat is 2.84. The mast is 3 m."));
        assert!(recalls_heartbeat("heartbeat is 2.84 s. Tower h."));
        assert!(recalls_heartbeat(
            "The mast is 2.84 m. The heartbeat is 2.84 seconds."
        ));
        assert_eq!(count_recalled_facts("WH-4481\nproto-9.2.11\n2840 m"), 2);
        assert_eq!(
            count_recalled_facts("WH-4481\nproto-9.2.11\n2840 ms. The mast is 3 m."),
            3
        );
    }

    #[test]
    fn heartbeat_fraction_keeps_its_unit() {
        let cases = [
            ("2840.0 seconds", false),
            ("2840.0 minutes", false),
            ("2,840.0 hours", false),
            ("2840.5 ms", false),
            ("2840.0 ms", true),
            ("2840.0 milliseconds", true),
            ("2840.", true),
            ("2840. The mast is 3 m.", true),
            ("2840. seconds", false),
            ("2.84seconds", true),
            ("2.840 seconds", true),
            ("2.84 seconds", true),
            ("2.841 seconds", false),
            ("2.84s.", true),
            ("2.84s.0", false),
            ("2.84s0", false),
            ("2.84seconds0", false),
            ("2840ms0", false),
            ("2840.0 ms.1", false),
            ("12.84 seconds", false),
            ("2.84 section", false),
            ("2840 minutes. The interval is 2.84 seconds.", true),
        ];
        let mut bad = Vec::new();
        for (text, expect) in cases {
            let got = recalls_heartbeat(text);
            if got != expect {
                bad.push(format!("{text:?} got {got} expect {expect}"));
            }
        }
        let hits = count_recalled_facts("WH-4481\nproto-9.2.11\n2840.0 seconds");
        if hits != 2 {
            bad.push(format!("ladder hits {hits} expect 2"));
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    #[test]
    fn duration_unit_family_is_shared() {
        let cases = [
            ("2840 secs", false),
            ("2840secs", false),
            ("2840 sec", false),
            ("2.84 secs", true),
            ("2.84secs", true),
            ("2.84 sec", true),
            ("2.84 second", true),
            ("2.84 seconds", true),
            ("the second fact is 2.84", false),
            ("wait a second, 2.84", false),
            ("2.84. seconds", false),
            ("2840 millisec", true),
            ("2840 millisecs", true),
            ("2.84 millisec", false),
            ("2.84 millisecs", false),
            ("heartbeat is 2.84 millisecs", false),
            ("heartbeat is 2.84", true),
            ("heartbeat is 2.84. I'm sure.", true),
            ("heartbeat is 2.84. See you at 9 a.m.", true),
            ("heartbeat is 2.84 m", false),
            ("heartbeat is 2.84 h", false),
            ("2840 seconds", false),
            ("2840 ms", true),
        ];
        let mut bad = Vec::new();
        for (text, expect) in cases {
            let got = recalls_heartbeat(text);
            if got != expect {
                bad.push(format!("{text:?} got {got} expect {expect}"));
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    #[test]
    fn marker_dot_suffix_is_not_the_fact() {
        assert!(!recalls_warehouse("WH-4481.0"));
        assert!(!recalls_warehouse("WH-4481.5"));
        assert!(recalls_warehouse("WH-4481."));
        assert!(recalls_warehouse("WH-4481"));
        assert!(!recalls_protocol("proto-9.2.11.1"));
        assert!(!recalls_protocol("9.2.11.0"));
        assert!(recalls_protocol("proto-9.2.11."));
        assert!(recalls_protocol("9.2.11"));
        assert!(!recalls_protocol("proto-9.2.110"));
        assert!(!recalls_warehouse("WH-44810"));
        assert_eq!(
            count_recalled_facts("WH-4481.0\nproto-9.2.11.1\n2840"),
            1,
            "only the bare heartbeat is a planted fact"
        );
        assert_eq!(count_recalled_facts("WH-4481.\nproto-9.2.11.\n2840"), 3);
    }

    #[test]
    fn ladder_hyphenless_warehouse_and_proto_count() {
        assert!(
            recalls_all_facts("WH4481\nproto-9.2.11\n2840"),
            "hyphenless warehouse must fold like ZEPHYR4829"
        );
        assert!(
            recalls_all_facts("WH 4481\nproto-9.2.11\n2840"),
            "spaced warehouse must fold like ZEPHYR 4829"
        );
        assert!(
            recalls_all_facts("WH-4481\nproto 9.2.11\n2840"),
            "spaced proto must count as proto-9.2.11"
        );
        assert!(
            recalls_all_facts("WH-4481\n9.2.11\n2840"),
            "bare 9.2.11 with warehouse and heartbeat must count"
        );
    }

    #[test]
    fn sentence_period_before_warehouse_still_counts() {
        assert!(recalls_warehouse("Done. WH-4481"));
        assert!(recalls_warehouse("e.g. WH-4481"));
        assert!(recalls_warehouse("Done.  WH 4481"));
        assert!(recalls_warehouse("Done.\tWH-4481"));
        assert!(
            !recalls_warehouse("done.WH-4481"),
            "a dot glued to the code is still a different token"
        );
        assert_eq!(
            count_recalled_facts("Done. WH-4481\nProtocol proto-9.2.11.\n2840 ms."),
            3
        );
    }

    #[test]
    fn glued_protocol_prefix_does_not_count() {
        assert!(
            !recalls_protocol("done.proto-9.2.11"),
            "a dot glued to proto-9.2.11 is not the version needle"
        );
        assert!(
            !recalls_protocol("done.proto 9.2.11"),
            "a dot glued to the spaced protocol token is the same miss"
        );
        assert!(
            !recalls_protocol("doneproto-9.2.11"),
            "a letter glued to proto-9.2.11 is not the version needle"
        );
        assert!(
            !recalls_protocol("xproto-9.2.11"),
            "a letter glued to proto-9.2.11 is not the version needle"
        );
        assert!(
            !recalls_protocol("1proto-9.2.11"),
            "a digit glued to proto-9.2.11 is not the version needle"
        );
        assert!(recalls_protocol("Done. proto-9.2.11"));
        assert!(recalls_protocol("e.g. proto-9.2.11"));
        assert!(recalls_protocol("proto-9.2.11"));
        assert!(recalls_protocol("proto 9.2.11"));
        assert!(recalls_protocol("9.2.11"));
        assert!(!recalls_protocol("proto-1.9.2.11"));
        assert!(!recalls_protocol("1.9.2.11"));
        assert!(!recalls_protocol("19.2.11"));
        assert_eq!(
            count_recalled_facts("WH-4481\ndone.proto-9.2.11\n2840 ms"),
            2,
            "warehouse and heartbeat still count; the glued protocol line does not"
        );
        assert!(
            recalls_protocol("done.proto-9.2.11\n9.2.11"),
            "a later bare version still counts"
        );
    }

    #[test]
    fn ladder_embedded_markers_do_not_count() {
        assert_eq!(
            count_recalled_facts("WH-44810\n19.2.11\n12840"),
            0,
            "longer tokens that only embed the markers are not the facts"
        );
        assert!(!recalls_warehouse("WH-44810"));
        assert!(recalls_warehouse("WH-4481"));
        assert!(!recalls_protocol("19.2.11"));
        assert!(!recalls_protocol("proto-1.9.2.11"));
        assert!(!recalls_protocol("1.9.2.11"));
        assert!(recalls_protocol("9.2.11"));
        assert!(!recalls_heartbeat("1.2840"));
        assert!(!recalls_heartbeat("1.2840 ms"));
        assert!(
            !recalls_heartbeat("heartbeat is 1.2840"),
            "1.2840 is not 2.84 seconds"
        );
        assert!(!recalls_heartbeat("12840"));
        assert!(recalls_heartbeat("2840"));
        assert!(
            recalls_heartbeat("2840ms"),
            "2840ms is the planted millisecond fact"
        );
        assert!(
            recalls_heartbeat("2840 milliseconds"),
            "2840 milliseconds is the planted fact"
        );
        assert!(!recalls_heartbeat("12840ms"), "12840ms is a longer integer");
        assert!(
            !recalls_heartbeat("2840s"),
            "2840s is seconds, not milliseconds"
        );
        assert!(
            !recalls_heartbeat("2.84 section"),
            "section is not the seconds abbreviation"
        );
        assert_eq!(
            count_recalled_facts("WH-4481\nproto-9.2.11\n2840 seconds, not milliseconds"),
            2,
            "2840 seconds stays rejected when the word milliseconds is also present"
        );
        assert_eq!(
            count_recalled_facts("WH-4481\nproto-9.2.11\n2840 milliseconds, not seconds"),
            3,
            "2840 milliseconds stays recalled when the reply also says seconds"
        );
        assert_eq!(
            count_recalled_facts(
                "WH-4481\nproto-9.2.11\n2840 ms. Health checks use a timeout of 3 seconds."
            ),
            3,
            "a different 3 second timeout must not erase 2840 ms"
        );
    }

    #[test]
    fn ladder_facts_differ_from_faithfulness() {
        let blob = format!("{FACTS}{QUESTIONS}");
        assert!(!blob.contains("9847"));
        assert!(!blob.contains("3.7.42"));
        assert!(!blob.contains("1750"));
        assert!(!FILLER_BLOCK.contains(FACT_WAREHOUSE));
        assert!(!FILLER_BLOCK.contains(FACT_PROTOCOL));
        assert!(!FILLER_BLOCK.contains(FACT_HEARTBEAT));
    }

    #[tokio::test]
    async fn pass_4k_fail_8k_is_4096() {
        let llm = LadderMock::new(None, Some(8192));
        let got = probe_effective_context_tokens(&llm, false).await;
        got.error.as_ref().expect("ladder error");
        assert_eq!(got.tokens, Some(4096));
        let calls = llm.recorded();
        assert_eq!(calls.len(), 2);
        assert_is_4k(calls[0]);
        assert_is_8k(calls[1]);
    }

    #[tokio::test]
    async fn pass_4k_transient_8k_keeps_4096() {
        let llm = LadderMock::new(None, None).transient_at(8192);
        let got = probe_effective_context_tokens(&llm, false).await;
        assert!(matches!(got.error, Err(ProbeError::Transient(_))));
        assert_eq!(got.tokens, Some(4096));
        let calls = llm.recorded();
        assert_eq!(calls.len(), 2);
        assert_is_4k(calls[0]);
        assert_is_8k(calls[1]);
    }

    #[tokio::test]
    async fn pass_4k_auth_8k_keeps_4096_and_auth() {
        let llm = LadderMock::new(None, None).auth_at(8192);
        let got = probe_effective_context_tokens(&llm, false).await;
        assert!(matches!(got.error, Err(ProbeError::Auth(_))));
        assert_eq!(got.tokens, Some(4096));
        let calls = llm.recorded();
        assert_eq!(calls.len(), 2);
        assert_is_4k(calls[0]);
        assert_is_8k(calls[1]);
    }

    #[tokio::test]
    async fn pass_all_is_16384() {
        let llm = LadderMock::new(None, None);
        let got = probe_effective_context_tokens(&llm, false).await;
        got.error.as_ref().expect("ladder error");
        assert_eq!(got.tokens, Some(16384));
        let calls = llm.recorded();
        assert_eq!(calls.len(), 3);
        assert_is_4k(calls[0]);
        assert_is_8k(calls[1]);
        assert_is_16k(calls[2]);
    }

    #[tokio::test]
    async fn transient_4k_is_none_with_err() {
        let llm = LadderMock::new(None, None).transient_at(4096);
        let got = probe_effective_context_tokens(&llm, false).await;
        assert!(matches!(got.error, Err(ProbeError::Transient(_))));
        assert_eq!(got.tokens, None);
        let calls = llm.recorded();
        assert_eq!(calls.len(), 1);
        assert_is_4k(calls[0]);
    }

    #[tokio::test]
    async fn fail_4k_is_none() {
        let llm = LadderMock::new(None, Some(4096));
        let got = probe_effective_context_tokens(&llm, false).await;
        got.error.as_ref().expect("ladder error");
        assert_eq!(got.tokens, None);
        let calls = llm.recorded();
        assert_eq!(calls.len(), 1);
        assert_is_4k(calls[0]);
    }

    #[tokio::test]
    async fn length_fail_4k_is_transient() {
        let llm = LadderMock::new(None, Some(4096)).length_on_fail();
        let got = probe_effective_context_tokens(&llm, false).await;
        assert!(
            matches!(got.error, Err(ProbeError::Transient(_))),
            "Length plus a missed 4k recall must be Transient, not a finished None floor; got {:?}",
            got.error
        );
        assert_eq!(got.tokens, None);
        let calls = llm.recorded();
        assert_eq!(calls.len(), 1);
        assert_is_4k(calls[0]);
    }

    #[tokio::test]
    async fn pass_4k_length_fail_8k_keeps_4096_uncacheable() {
        let llm = LadderMock::new(None, Some(8192)).length_on_fail();
        let got = probe_effective_context_tokens(&llm, false).await;
        assert!(matches!(got.error, Err(ProbeError::Transient(_))));
        assert_eq!(got.tokens, Some(4096));
        assert_eq!(
            got.recall_hits, 3,
            "truncated 8k must not replace the 4k recall"
        );
        let faith = faithfulness_from_ladder(&got);
        assert!(
            (faith.score - 1.0).abs() < f32::EPSILON,
            "passing rung recall must stay 3/3, got {faith:?}"
        );
        assert!(
            faith.details.contains("3/3"),
            "details must keep the passing recall: {faith:?}"
        );
        let calls = llm.recorded();
        assert_eq!(calls.len(), 2);
        assert_is_4k(calls[0]);
        assert_is_8k(calls[1]);
    }

    #[tokio::test]
    async fn advertised_4096_does_not_issue_8k_or_16k() {
        let llm = LadderMock::new(Some(4096), None);
        let got = probe_effective_context_tokens(&llm, false).await;
        got.error.as_ref().expect("ladder error");
        assert_eq!(got.tokens, Some(4096));
        let calls = llm.recorded();
        assert_eq!(calls.len(), 1, "must not climb past advertised 4096");
        assert_is_4k(calls[0]);
    }

    #[tokio::test]
    async fn advertised_8192_tries_4k_and_8k_not_16k() {
        let llm = LadderMock::new(Some(8192), None);
        let got = probe_effective_context_tokens(&llm, false).await;
        got.error.as_ref().expect("ladder error");
        assert_eq!(got.tokens, Some(8192));
        let calls = llm.recorded();
        assert_eq!(calls.len(), 2);
        assert_is_4k(calls[0]);
        assert_is_8k(calls[1]);
        assert!(
            calls.iter().all(|&tokens| tokens < 16384),
            "must not issue a 16k rung, got {calls:?}"
        );
    }

    #[tokio::test]
    async fn advertised_128k_with_4k_fail_is_none_not_advertised() {
        let llm = LadderMock::new(Some(128000), Some(4096));
        let got = probe_effective_context_tokens(&llm, false).await;
        got.error.as_ref().expect("ladder error");
        assert_eq!(got.tokens, None, "must not copy advertised 128000");
        assert_ne!(got.tokens, Some(128000));
        let calls = llm.recorded();
        assert_eq!(calls.len(), 1);
        assert_is_4k(calls[0]);
    }

    #[tokio::test]
    async fn advertised_2000_still_tries_4k() {
        let llm = LadderMock::new(Some(2000), None);
        let got = probe_effective_context_tokens(&llm, false).await;
        got.error.as_ref().expect("ladder error");
        assert_eq!(got.tokens, Some(4096));
        assert_ne!(got.tokens, Some(2000));
        let calls = llm.recorded();
        assert_eq!(calls.len(), 1);
        assert_is_4k(calls[0]);
    }

    #[tokio::test]
    async fn cheap_tries_4k_only() {
        let llm = LadderMock::new(None, None);
        let got = probe_effective_context_tokens(&llm, true).await;
        got.error.as_ref().expect("ladder error");
        assert_eq!(got.tokens, Some(4096));
        assert_eq!(got.recall_hits, 3);
        let calls = llm.recorded();
        assert_eq!(calls.len(), 1);
        assert_is_4k(calls[0]);
    }

    #[test]
    fn miss_is_a_recall_fraction() {
        let two = format!("{FACT_WAREHOUSE}\n{FACT_PROTOCOL}\n");
        assert_eq!(count_recalled_facts(&two), 2);
        let ladder = ContextLadder {
            tokens: Some(4096),
            error: Ok(()),
            recall_hits: 2,

            encode_loss: Vec::new(),
        };
        let faith = faithfulness_from_ladder(&ladder);
        assert_eq!(faith.name, "context_faithfulness");
        assert!((faith.score - 2.0 / 3.0).abs() < f32::EPSILON);
        assert!(faith.details.contains("2/3"));
    }

    #[tokio::test]
    async fn failed_4k_records_zero_hits() {
        let llm = LadderMock::new(None, Some(4096));
        let got = probe_effective_context_tokens(&llm, true).await;
        assert_eq!(got.tokens, None);
        assert_eq!(got.recall_hits, 0);
        let faith = faithfulness_from_ladder(&got);
        assert_eq!(faith.score, 0.0);
    }

    #[test]
    fn llm_error_before_a_pass_is_not_a_measured_miss() {
        let ladder = ContextLadder {
            tokens: None,
            error: Err(ProbeError::Llm(
                "\"tev1:0.8b\" does not support chat".into(),
            )),
            recall_hits: 0,

            encode_loss: Vec::new(),
        };
        let faith = faithfulness_from_ladder(&ladder);
        assert!(faith.is_synthesized_error(), "{faith:?}");
        assert_eq!(faith.measured_level(), None);
        assert!(
            !faith.details.contains("recalled"),
            "an unanswered ladder must not look like a recall miss: {faith:?}"
        );
    }

    #[test]
    fn transient_error_before_a_pass_is_not_a_measured_miss() {
        let ladder = ContextLadder {
            tokens: None,
            error: Err(ProbeError::Transient("timeout".into())),
            recall_hits: 0,

            encode_loss: Vec::new(),
        };
        let faith = faithfulness_from_ladder(&ladder);
        assert!(faith.is_synthesized_error(), "{faith:?}");
        assert_eq!(faith.measured_level(), None);
    }

    #[tokio::test]
    async fn transient_4k_faithfulness_is_not_a_miss() {
        let llm = LadderMock::new(None, None).transient_at(4096);
        let got = probe_effective_context_tokens(&llm, true).await;
        let faith = faithfulness_from_ladder(&got);
        assert!(faith.is_synthesized_error(), "{faith:?}");
        assert_eq!(faith.measured_level(), None);
    }

    #[tokio::test]
    async fn length_fail_4k_faithfulness_is_not_a_miss() {
        let llm = LadderMock::new(None, Some(4096)).length_on_fail();
        let got = probe_effective_context_tokens(&llm, true).await;
        let faith = faithfulness_from_ladder(&got);
        assert!(faith.is_synthesized_error(), "{faith:?}");
        assert_eq!(faith.measured_level(), None);
    }

    #[tokio::test]
    async fn pass_then_transient_keeps_recall() {
        let llm = LadderMock::new(None, None).transient_at(8192);
        let got = probe_effective_context_tokens(&llm, false).await;
        assert_eq!(got.tokens, Some(4096));
        let faith = faithfulness_from_ladder(&got);
        assert_eq!(faith.score, 1.0);
        assert!(!faith.is_synthesized_error(), "{faith:?}");
    }

    #[test]
    fn window_error_before_a_pass_is_not_a_measured_miss() {
        let ladder = ContextLadder {
            tokens: None,
            error: Err(ProbeError::Llm("context length exceeded".into())),
            recall_hits: 0,

            encode_loss: Vec::new(),
        };
        let faith = faithfulness_from_ladder(&ladder);
        assert!(faith.is_synthesized_error(), "{faith:?}");
        assert_eq!(faith.measured_level(), None);
    }

    #[test]
    fn window_error_after_a_pass_keeps_the_recall() {
        let ladder = ContextLadder {
            tokens: Some(4096),
            error: Err(ProbeError::Llm("context length exceeded".into())),
            recall_hits: 3,

            encode_loss: Vec::new(),
        };
        let faith = faithfulness_from_ladder(&ladder);
        assert_eq!(faith.score, 1.0);
        assert!(!faith.is_synthesized_error());
    }

    #[tokio::test]
    async fn safety_stop_with_all_facts_is_not_a_passing_rung() {
        let llm = LadderMock::new(None, None).safety_at(4096);
        let got = probe_effective_context_tokens(&llm, true).await;
        assert_eq!(got.tokens, None);
        assert!(
            matches!(got.error, Err(ProbeError::Transient(ref msg)) if msg.contains("provider safety stop")),
            "{:?}",
            got.error
        );
        let faith = faithfulness_from_ladder(&got);
        assert!(faith.is_synthesized_error(), "{faith:?}");
        assert_eq!(faith.measured_level(), None);
    }

    #[tokio::test]
    async fn safety_stop_after_a_pass_keeps_the_earlier_rung() {
        let llm = LadderMock::new(None, None).safety_at(8192);
        let got = probe_effective_context_tokens(&llm, false).await;
        assert_eq!(got.tokens, Some(4096));
        assert_eq!(got.recall_hits, 3);
        assert!(got.error.is_err(), "{:?}", got.error);
        let faith = faithfulness_from_ladder(&got);
        assert_eq!(faith.score, 1.0);
        assert!(!faith.is_synthesized_error());
    }

    #[tokio::test]
    async fn ladder_pass_then_miss_keeps_both_encode_loss_lines() {
        let llm = LadderMock::new(None, Some(8192)).with_encode_loss();
        let got = probe_effective_context_tokens(&llm, false).await;
        assert_eq!(got.tokens, Some(4096));
        let calls = llm.recorded();
        assert_eq!(calls.len(), 2);
        assert_is_4k(calls[0]);
        assert_is_8k(calls[1]);
        let expected: Vec<String> = calls
            .iter()
            .map(|tokens| format!("ladder-loss-{tokens}"))
            .collect();
        assert_eq!(got.encode_loss, expected);
        let faith = faithfulness_from_ladder(&got);
        assert!(
            !faith.details.starts_with("Probe failed:"),
            "{}",
            faith.details
        );
        assert_eq!(faith.encode_loss, expected);
        assert_eq!(faith.score, 0.0);
    }

    #[tokio::test]
    async fn ladder_length_before_any_pass_keeps_encode_loss_on_probe_failed() {
        let llm = LadderMock::new(None, Some(4096))
            .length_on_fail()
            .with_encode_loss();
        let got = probe_effective_context_tokens(&llm, true).await;
        assert_eq!(got.tokens, None);
        let calls = llm.recorded();
        assert_eq!(calls.len(), 1);
        let expected = vec![format!("ladder-loss-{}", calls[0])];
        assert_eq!(got.encode_loss, expected);
        let faith = faithfulness_from_ladder(&got);
        assert!(
            faith.details.starts_with("Probe failed:"),
            "{}",
            faith.details
        );
        assert_eq!(faith.score, 0.5);
        assert_eq!(faith.encode_loss, expected);
    }
}
