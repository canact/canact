//! Context faithfulness probe.
//!
//! Tests whether the model accurately recalls specific details from a
//! moderately long context. Models that fail this should have their
//! effective context window reduced and compact earlier.

use crate::ProbeError;
use crate::client::{ProbeClient, ProbeRequest};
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

    let request = ProbeRequest {
        messages: vec![
            system_text(context),
            user_text(
                "Based on the configuration above, answer these three questions. \
                 Reply with ONLY the answers, one per line, no labels:\n\
                 1. What port does the monitoring dashboard run on?\n\
                 2. What is the current artifact version?\n\
                 3. What is the circuit breaker timeout in milliseconds?",
            ),
        ],
        tools: vec![],
        model: llm.model_id().to_string(),
        temperature: Some(0.0),
        max_tokens: Some(256),
    };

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
    })
}

/// True when `needle` appears with no extra digit on either side.
fn contains_bounded(text: &str, needle: &str) -> bool {
    let mut rest = text;
    while let Some(rel) = rest.find(needle) {
        let abs = text.len() - rest.len() + rel;
        let before_digit = abs > 0 && text.as_bytes()[abs - 1].is_ascii_digit();
        let after = abs + needle.len();
        let after_digit = after < text.len() && text.as_bytes()[after].is_ascii_digit();
        if !before_digit && !after_digit {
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
/// phrasing miss does not drop the score.
fn recalls_timeout(lower: &str) -> bool {
    if lower.contains("1750") || lower.contains("1,750") {
        return integer_is_planted_ms(lower);
    }
    let compact: String = lower
        .chars()
        .filter(|c| !c.is_whitespace() && *c != ',')
        .collect();
    (compact.contains("1750") && integer_is_planted_ms(lower))
        || compact.contains("1.75s")
        || compact.contains("1.75sec")
        || decimal_timeout_counts(lower)
}

fn decimal_timeout_counts(lower: &str) -> bool {
    let mut saw_open = false;
    for word in unit_words_after(lower, "1.75") {
        match word.as_deref() {
            Some(token) if is_minute_or_hour_token(token) => {}
            Some(token) if is_seconds_token(token) => return true,
            _ => saw_open = true,
        }
    }
    saw_open
        && (has_seconds_unit(lower)
            || (lower.contains("timeout")
                && !has_milliseconds_unit(lower)
                && !has_minutes_unit(lower)
                && !has_hours_unit(lower)))
}

fn unit_words_after(text: &str, number: &str) -> Vec<Option<String>> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(rel) = rest.find(number) {
        let after = &rest[rel + number.len()..];
        let before_ok = rest[..rel]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_ascii_digit());
        let after_ok = after.chars().next().is_none_or(|c| !c.is_ascii_digit());
        if before_ok && after_ok {
            let tail = after.trim_start();
            let word: String = tail
                .chars()
                .take_while(|c| c.is_ascii_alphabetic())
                .collect();
            found.push(if word.is_empty() { None } else { Some(word) });
        }
        let next = rel + number.len();
        if next >= rest.len() {
            break;
        }
        rest = &rest[next..];
    }
    found
}

fn is_minute_or_hour_token(word: &str) -> bool {
    matches!(
        word,
        "m" | "h" | "min" | "mins" | "minute" | "minutes" | "hr" | "hrs" | "hour" | "hours"
    )
}

fn is_seconds_token(word: &str) -> bool {
    matches!(word, "s" | "sec" | "second" | "seconds")
}

fn integer_is_planted_ms(lower: &str) -> bool {
    // `1750 seconds` and compact `1750h` are not the planted fact.
    // `1750 ms` next to some other "3 seconds" still counts.
    planted_ms_integer_ok(lower, "1750")
}

fn planted_ms_integer_ok(lower: &str, digits: &str) -> bool {
    let folded: String = lower.chars().filter(|c| *c != ',').collect();
    let mut rest = folded.as_str();
    while let Some(rel) = rest.find(digits) {
        let abs = folded.len() - rest.len() + rel;
        let before_digit = abs > 0 && folded.as_bytes()[abs - 1].is_ascii_digit();
        let after = abs + digits.len();
        let after_digit = after < folded.len() && folded.as_bytes()[after].is_ascii_digit();
        if !before_digit && !after_digit {
            let tail = folded[after..].trim_start();
            let word: String = tail
                .chars()
                .take_while(|c| c.is_ascii_alphabetic())
                .collect();
            if !is_larger_time_unit(&word) {
                return true;
            }
        }
        let next = rel + digits.len();
        rest = &rest[next..];
    }
    false
}

fn is_larger_time_unit(word: &str) -> bool {
    matches!(
        word,
        "s" | "sec"
            | "second"
            | "seconds"
            | "h"
            | "min"
            | "mins"
            | "minute"
            | "minutes"
            | "hr"
            | "hrs"
            | "hour"
            | "hours"
            | "m"
    )
}

fn has_seconds_unit(lower: &str) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphabetic())
        .any(|w| matches!(w, "second" | "seconds" | "sec"))
}

fn has_milliseconds_unit(lower: &str) -> bool {
    lower.split(|c: char| !c.is_ascii_alphabetic()).any(|w| {
        matches!(
            w,
            "millisecond" | "milliseconds" | "ms" | "msec" | "msecs" | "millis"
        )
    })
}

fn has_minutes_unit(lower: &str) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphabetic())
        .any(|w| matches!(w, "minute" | "minutes" | "min" | "mins"))
}

fn has_hours_unit(lower: &str) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphabetic())
        .any(|w| matches!(w, "hour" | "hours" | "hr" | "hrs"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ProbeError;
    use crate::probes::test_support::*;
    use crate::types::CapabilityLevel;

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
