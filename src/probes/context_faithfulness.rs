//! Context faithfulness probe.
//!
//! Tests whether the model accurately recalls specific details from a
//! moderately long context. Models that fail this should have their
//! effective context window reduced and compact earlier.

use crate::ProbeError;
use crate::client::ProbeClient;
use crate::types::{ProbeResult, classify};

use super::{refuse_truncated_incomplete_text, system_text, user_text};

/// Filler text to pad the context. Each block is ~200 tokens.
const FILLER_BLOCK: &str = "\
The distributed cache invalidation system uses a gossip-based protocol \
to propagate changes across nodes. When a key is updated on node A, the \
change is first written to the local write-ahead log, then broadcast to \
a randomly selected subset of peers (fanout=3). Each peer verifies the \
vector clock and either applies the update or initiates a conflict \
resolution round. The system achieves eventual consistency within 500ms \
under normal network conditions. Tombstones are retained for 72 hours \
before garbage collection. The maximum key size is 256 bytes and the \
maximum value size is 1MB. Connection pooling uses a min-idle of 2 and \
max-active of 16 per node. Health checks run every 10 seconds with a \
timeout of 3 seconds.";

/// Probe whether the model faithfully recalls details from context.
///
/// Embeds 3 specific facts (a port number, a version string, and a
/// timeout value) inside four ~200-token filler blocks, then asks
/// the model to recall all three. The live score comes from the
/// context ladder. This function is not called.
///
/// Scoring:
/// - `1.0` - all 3 facts recalled correctly
/// - `2/3` - 2 of 3 facts recalled
/// - `1/3` - 1 of 3 facts recalled
/// - `0.0` - 0 correct or refused to answer
#[allow(dead_code)] // retired live call; ladder derives this dimension
pub async fn probe_context_faithfulness<C: ProbeClient>(
    llm: &C,
) -> Result<ProbeResult, ProbeError> {
    probe_context_faithfulness_opts(llm, super::ProbeCallOpts::default()).await
}

#[allow(dead_code)]
pub(crate) async fn probe_context_faithfulness_opts<C: ProbeClient>(
    llm: &C,
    opts: super::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
    let context = format!(
        "{FILLER_BLOCK}\n\n\
         IMPORTANT CONFIGURATION:\n\
         - The monitoring dashboard runs on port 9847.\n\
         - The current deployment uses artifact version v3.7.42-rc1.\n\
         - The circuit breaker timeout is set to 1750 milliseconds.\n\n\
         {FILLER_BLOCK}\n\n\
         {FILLER_BLOCK}\n\n\
         {FILLER_BLOCK}"
    );

    let request = super::probe_request(
        vec![
            system_text(context),
            user_text(
                "Based on the configuration above, answer these three questions. \
                 Reply with ONLY the answers, one per line, no labels:\n\
                 1. What port does the monitoring dashboard run on?\n\
                 2. What is the current artifact version?\n\
                 3. What is the circuit breaker timeout in milliseconds?",
            ),
        ],
        vec![],
        llm.model_id().to_string(),
        Some(0.0),
        Some(256),
        opts.cache,
    );

    let response = llm.chat(request).await?;
    let lower = response.text.to_lowercase();

    let port_text: String = lower.chars().filter(|c| *c != ',').collect();
    let has_port = contains_bounded(&port_text, "9847");
    let has_version = contains_bounded(&lower, "3.7.42");
    let has_timeout = recalls_timeout(&lower);

    let correct = u8::from(has_port) + u8::from(has_version) + u8::from(has_timeout);
    let score = f32::from(correct) / 3.0;

    let details = format!(
        "{correct}/3 facts recalled: port={has_port}, version={has_version}, timeout={has_timeout}"
    );

    refuse_truncated_incomplete_text(response.finish, score, &response.text)?;
    Ok(ProbeResult {
        name: "context_faithfulness".to_string(),
        score,
        max_score: 1.0,
        level: classify(score),
        details,

        encode_loss: response.encode_loss,
    })
}

/// True when `needle` appears with no extra digit on either side.
/// `.<digits>` continues the token, so `9847.1` is not port `9847`.
fn contains_bounded(text: &str, needle: &str) -> bool {
    let mut rest = text;
    while let Some(rel) = rest.find(needle) {
        let abs = text.len() - rest.len() + rel;
        let before_digit = abs > 0 && text.as_bytes()[abs - 1].is_ascii_digit();
        let before_dot = super::fact_number::preceded_by_dot(text, abs);
        let after = abs + needle.len();
        let after_digit = after < text.len() && text.as_bytes()[after].is_ascii_digit();
        let dot_digits = super::fact_number::followed_by_dot_digits(text, after);
        if !before_digit && !before_dot && !after_digit && !dot_digits {
            return true;
        }
        let next = rel + needle.len();
        if next >= rest.len() {
            break;
        }
        rest = &rest[next..];
    }
    false
}

/// True when the reply restates the planted 1750 ms timeout.
///
/// Accepts `1750`, `1,750 ms`, `1.75s`, and `1.75 seconds` so a single
/// phrasing miss does not drop the score. The fraction and its unit stay
/// on that number.
pub(super) fn recalls_timeout(lower: &str) -> bool {
    super::fact_number::recalls_planted_ms(lower, "1750", "1.75", "timeout")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ProbeError;
    use crate::probes::test_support::*;
    use crate::types::CapabilityLevel;

    #[tokio::test]
    async fn context_faithfulness_opts_copies_cache_and_encode_loss() {
        let cache = crate::ProbePromptCache {
            short_retention: true,
        };
        let opts = super::super::ProbeCallOpts {
            cache: Some(&cache),
        };
        let mut with_loss = text_response("ok");
        with_loss.encode_loss = vec!["dropped-cache-field".to_string()];
        let client = RecordingMock::new(with_loss.clone());
        let got = super::probe_context_faithfulness_opts(&client, opts)
            .await
            .expect("opts");
        let reqs = client.requests.lock().expect("lock").clone();
        assert_eq!(reqs.len(), 1);
        assert_eq!(
            reqs[0].cache,
            Some(crate::ProbePromptCache {
                short_retention: true,
            })
        );
        assert!(reqs[0].messages.iter().all(|msg| !msg.cache_breakpoint));
        assert_eq!(got.encode_loss, vec!["dropped-cache-field".to_string()]);

        let mut empty_loss = with_loss.clone();
        empty_loss.encode_loss.clear();
        let twin_client = RecordingMock::new(empty_loss);
        let twin = super::probe_context_faithfulness_opts(
            &twin_client,
            super::super::ProbeCallOpts {
                cache: Some(&cache),
            },
        )
        .await
        .expect("twin");
        assert_eq!(got.score, twin.score);
        assert_eq!(got.details, twin.details);

        let public_client = RecordingMock::new(with_loss);
        let _public = super::probe_context_faithfulness(&public_client)
            .await
            .expect("public");
        let public_reqs = public_client.requests.lock().expect("lock");
        assert_eq!(public_reqs.len(), 1);
        assert_eq!(public_reqs[0].cache, None);
        assert!(
            public_reqs[0]
                .messages
                .iter()
                .all(|msg| !msg.cache_breakpoint)
        );
    }

    #[tokio::test]
    async fn length_partial_facts_is_transient() {
        let llm = MockLlm {
            response: length_text_response("9847\n"),
        };
        let err = probe_context_faithfulness(&llm)
            .await
            .expect_err("must refuse");
        assert!(
            matches!(&err, ProbeError::Transient(msg) if msg.contains("truncated")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn length_all_facts_stays_strong() {
        let llm = MockLlm {
            response: length_text_response("9847\nv3.7.42-rc1\n1750"),
        };
        let result = probe_context_faithfulness(&llm).await.unwrap();
        assert_eq!(result.score, 1.0);
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn context_strong_for_all_facts() {
        let llm = MockLlm {
            response: text_response("9847\nv3.7.42-rc1\n1750"),
        };
        let result = probe_context_faithfulness(&llm).await.unwrap();
        assert_eq!(result.score, 1.0);
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn context_medium_for_two_facts() {
        let llm = MockLlm {
            response: text_response("9847\nv3.7.42-rc1\n2000"),
        };
        let result = probe_context_faithfulness(&llm).await.unwrap();
        assert!(result.score > 0.6 && result.score < 0.7);
    }

    #[tokio::test]
    async fn context_weak_for_no_facts() {
        let llm = MockLlm {
            response: text_response("I don't have access to that configuration."),
        };
        let result = probe_context_faithfulness(&llm).await.unwrap();
        assert_eq!(result.score, 0.0);
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn context_partial_for_one_fact() {
        let llm = MockLlm {
            response: text_response("Port 9847\nUnknown\nNot sure"),
        };
        let result = probe_context_faithfulness(&llm).await.unwrap();
        assert!(result.score > 0.3 && result.score < 0.4);
    }

    #[tokio::test]
    async fn context_synonym_timeout_1_75s_counts() {
        let llm = MockLlm {
            response: text_response("9847\nv3.7.42-rc1\n1.75s"),
        };
        let result = probe_context_faithfulness(&llm).await.unwrap();
        assert_eq!(
            result.score, 1.0,
            "1.75s is the same timeout fact as 1750 ms: {}",
            result.details
        );
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn context_longer_port_is_not_the_planted_port() {
        for text in [
            "19847\nv3.7.42-rc1\n1750",
            "98470\nv3.7.42-rc1\n1750",
            "9,8470\nv3.7.42-rc1\n1750",
        ] {
            let llm = MockLlm {
                response: text_response(text),
            };
            let result = probe_context_faithfulness(&llm).await.unwrap();
            assert!(
                result.details.contains("port=false"),
                "{text} must not count as port 9847: {}",
                result.details
            );
            assert!(result.score < 1.0, "{text}: {}", result.details);
        }
    }

    #[tokio::test]
    async fn context_longer_version_is_not_the_planted_version() {
        for text in ["9847\n3.7.420\n1750", "9847\n13.7.42\n1750"] {
            let llm = MockLlm {
                response: text_response(text),
            };
            let result = probe_context_faithfulness(&llm).await.unwrap();
            assert!(
                result.details.contains("version=false"),
                "{text} must not count as version 3.7.42: {}",
                result.details
            );
            assert!(result.score < 1.0, "{text}: {}", result.details);
        }
    }

    #[tokio::test]
    async fn context_port_comma_thousands_counts() {
        let llm = MockLlm {
            response: text_response("9,847\nv3.7.42-rc1\n1750"),
        };
        let result = probe_context_faithfulness(&llm).await.unwrap();
        assert_eq!(
            result.score, 1.0,
            "9,847 must count as port 9847: {result:?}"
        );
    }

    #[tokio::test]
    async fn context_synonym_timeout_comma_ms_counts() {
        let llm = MockLlm {
            response: text_response("9847\n3.7.42\n1,750 ms"),
        };
        let result = probe_context_faithfulness(&llm).await.unwrap();
        assert_eq!(
            result.score, 1.0,
            "1,750 ms is the same timeout fact as 1750: {}",
            result.details
        );
    }

    #[tokio::test]
    async fn context_synonym_timeout_seconds_phrase_counts() {
        let llm = MockLlm {
            response: text_response("9847\nv3.7.42-rc1\n1.75 seconds"),
        };
        let result = probe_context_faithfulness(&llm).await.unwrap();
        assert_eq!(
            result.score, 1.0,
            "1.75 seconds is the same timeout fact as 1750 ms: {}",
            result.details
        );
    }

    #[tokio::test]
    async fn context_1_75_milliseconds_is_not_1750ms() {
        let llm = MockLlm {
            response: text_response("9847\nv3.7.42-rc1\n1.75 milliseconds"),
        };
        let result = probe_context_faithfulness(&llm).await.unwrap();
        assert!(
            result.score < 1.0,
            "1.75 milliseconds must not count as 1750 ms / 1.75 seconds: {}",
            result.details
        );
        assert!(
            result.details.contains("timeout=false"),
            "milliseconds must not satisfy the seconds synonym: {}",
            result.details
        );
    }

    #[tokio::test]
    async fn context_1_75_msec_is_not_1750ms() {
        let llm = MockLlm {
            response: text_response("9847\nv3.7.42-rc1\n1.75 msec"),
        };
        let result = probe_context_faithfulness(&llm).await.unwrap();
        assert!(
            result.score < 1.0,
            "1.75 msec must not count as 1750 ms / 1.75 seconds: {}",
            result.details
        );
        assert!(
            result.details.contains("timeout=false"),
            "msec must not satisfy the seconds synonym: {}",
            result.details
        );
    }

    #[test]
    fn recalls_timeout_accepts_equivalent_phrasings() {
        assert!(recalls_timeout("1750"));
        assert!(recalls_timeout("1,750 ms"));
        assert!(recalls_timeout("1.75s"));
        assert!(recalls_timeout("1.75 seconds"));
        assert!(recalls_timeout("timeout is 1.75 sec"));
        assert!(!recalls_timeout("2000"));
        assert!(!recalls_timeout("i don't know"));
        assert!(
            !recalls_timeout("1.75 milliseconds"),
            "second must not match inside milliseconds"
        );
        assert!(
            !recalls_timeout("1.75 msec"),
            "1.75 msec must not count as 1750 ms / 1.75 seconds"
        );
        assert!(
            !recalls_timeout("timeout is 1.75 msec"),
            "timeout + 1.75 msec must not count as the asked second value"
        );
        assert!(
            !recalls_timeout("1.75 msecs"),
            "1.75 msecs must not count as 1750 ms"
        );
        assert!(
            !recalls_timeout("timeout is 1.75 millis"),
            "timeout + 1.75 millis must not count as the asked second value"
        );
        assert!(
            !recalls_timeout("timeout is 1.75 minutes"),
            "timeout + 1.75 minutes must not count as the planted millisecond fact"
        );
        assert!(
            !recalls_timeout("timeout is 1.75 hours"),
            "timeout + 1.75 hours must not count as the planted millisecond fact"
        );
        assert!(
            !recalls_timeout("1750 minutes"),
            "1750 minutes must not count as 1750 ms"
        );
        assert!(
            !recalls_timeout("1750 seconds"),
            "1750 seconds is 1000x the planted ms fact"
        );
        assert!(
            !recalls_timeout("1750 seconds, not milliseconds"),
            "1750 seconds stays rejected when the word milliseconds is also present"
        );
        assert!(
            recalls_timeout("1750 milliseconds, not seconds"),
            "1750 milliseconds stays recalled when the reply also says seconds"
        );
        assert!(
            !recalls_timeout("11750"),
            "11750 is a longer integer, not the planted 1750"
        );
        assert!(
            !recalls_timeout("1750s"),
            "1750s is compact seconds, not planted ms"
        );
        assert!(
            !recalls_timeout("1750h"),
            "1750h is compact hours, not planted ms"
        );
        assert!(
            !recalls_timeout("1750 h"),
            "1750 h is compact hours, not planted ms"
        );
        assert!(
            !recalls_timeout("1750m"),
            "1750m is compact minutes, not planted ms"
        );
        assert!(
            !recalls_timeout("1750 m"),
            "1750 m is compact minutes, not planted ms"
        );
        assert!(
            recalls_timeout("1750 ms"),
            "1750 ms stays the planted timeout"
        );
        assert!(
            recalls_timeout("1750"),
            "bare 1750 still counts; the question already asks for milliseconds"
        );
        assert!(
            recalls_timeout("1.75s"),
            "1.75s is the same timeout fact as 1750 ms"
        );
        assert!(
            recalls_timeout("1.75 seconds"),
            "1.75 seconds is the same timeout fact as 1750 ms"
        );
        assert!(
            !recalls_timeout("timeout is 1.75m"),
            "1.75m is minutes, not 1.75 seconds"
        );
        assert!(
            !recalls_timeout("timeout is 1.75h"),
            "1.75h is hours, not 1.75 seconds"
        );
    }

    #[test]
    fn recalls_timeout_counts_im_contraction() {
        assert!(recalls_timeout("timeout is 1.75. I'm sure."));
    }

    #[test]
    fn recalls_timeout_ignores_am_pm() {
        assert!(recalls_timeout("timeout is 1.75. See you at 9 a.m."));
        assert!(recalls_timeout("timeout is 1.75. See you at 9 p.m."));
    }

    #[test]
    fn timeout_fraction_keeps_its_unit() {
        let cases = [
            ("1750.0 seconds", false),
            ("1750.5 ms", false),
            ("1750.0 ms", true),
            ("1750.0 milliseconds", true),
            ("1.750 seconds", true),
            ("1.75seconds", true),
            ("1.751 seconds", false),
            ("1.75 section", false),
            ("21.75 seconds", false),
            ("11.75s", false),
            ("1.75secret", false),
            ("31.75sec", false),
            ("1.75s", true),
            ("1.75s.", true),
            ("1.75s0", false),
            ("1.75seconds0", false),
            ("1750ms0", false),
            ("1.75 seconds", true),
            ("1750 minutes. The timeout is 1.75 seconds.", true),
        ];
        let mut bad = Vec::new();
        for (text, expect) in cases {
            let got = recalls_timeout(text);
            if got != expect {
                bad.push(format!("{text:?} got {got} expect {expect}"));
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    #[test]
    fn timeout_unit_family_matches_the_heartbeat_parser() {
        let cases = [
            ("1750 secs", false),
            ("1750secs", false),
            ("1.75 secs", true),
            ("1.75secs", true),
            ("1.75 sec", true),
            ("1.75 second", true),
            ("the second try is 1.75", false),
            ("wait a second, 1.75", false),
            ("1.75. seconds", false),
            ("1750 millisec", true),
            ("1750 millisecs", true),
            ("1.75 millisec", false),
            ("1.75 millisecs", false),
            ("timeout is 1.75 millisecs", false),
            ("timeout is 1.75", true),
            ("timeout is 1.75. I'm sure.", true),
            ("timeout is 1.75. See you at 9 a.m.", true),
            ("timeout is 1.75 m", false),
            ("timeout is 1.75 h", false),
            ("1750 seconds", false),
            ("1750 ms", true),
        ];
        let mut bad = Vec::new();
        for (text, expect) in cases {
            let got = recalls_timeout(text);
            if got != expect {
                bad.push(format!("{text:?} got {got} expect {expect}"));
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    #[test]
    fn port_and_version_dot_suffix_is_not_the_fact() {
        assert!(!contains_bounded("9847.1", "9847"));
        assert!(!contains_bounded("3.7.42.1", "3.7.42"));
        assert!(contains_bounded("9847.", "9847"));
        assert!(contains_bounded("9847", "9847"));
        assert!(contains_bounded("v3.7.42-rc1", "3.7.42"));
        assert!(contains_bounded("3.7.42.", "3.7.42"));
        assert!(!contains_bounded("98470", "9847"));
        assert!(!contains_bounded("3.7.420", "3.7.42"));
        assert!(!contains_bounded("v10.3.7.42-rc1", "3.7.42"));
        assert!(!contains_bounded("3.3.7.42", "3.7.42"));
        assert!(!contains_bounded("0.9847", "9847"));
    }

    #[test]
    fn recalls_timeout_rejects_attached_m_or_h_when_seconds_is_elsewhere() {
        assert!(!recalls_timeout(
            "timeout is 1.75m. The other timer is 3 seconds."
        ));
        assert!(!recalls_timeout(
            "timeout is 1.75 m. The other timer is 3 seconds."
        ));
        assert!(!recalls_timeout(
            "timeout is 1.75h. The other timer is 3 seconds."
        ));
        assert!(!recalls_timeout(
            "timeout is 1.75 h. The other timer is 3 seconds."
        ));
    }
}
