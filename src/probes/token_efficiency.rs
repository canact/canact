//! Token efficiency probe.
//!
//! Measures how concise the model is for a simple factual question.
//! Verbose models burn through context windows faster and cost more.

use crate::ProbeError;
use crate::client::{ProbeClient, ProbeFinish};
use crate::types::{ProbeResult, classify};

use super::{refuse_truncated_incomplete_text, user_text};

/// Probe how many output tokens the model uses for a trivial question.
///
/// Asks "What is 2+2?" with no formatting constraints (the instruction-
/// following probe already tests constraint adherence). This measures
/// the model's *natural* verbosity.
///
/// Scoring uses a positive provider completion count when the host
/// reported one. A count of 0 on non-empty text is not a measurement, so
/// it uses the same character estimate as missing usage
/// (`len.div_ceil(4)`). Empty or whitespace-only text is Weak before
/// usage is trusted. The details keep that provider count, or 0 when
/// usage is missing. Reasoning tokens are reported separately, else 0.
///
/// - `1.0` - completion <= 10 (concise)
/// - `0.5` - 11-50 (moderate)
/// - `0.0` - > 50 (verbose) or empty text
#[allow(dead_code)] // runner calls the opts wrapper
pub async fn probe_token_efficiency<C: ProbeClient>(llm: &C) -> Result<ProbeResult, ProbeError> {
    probe_token_efficiency_opts(llm, super::ProbeCallOpts::default()).await
}

pub(crate) async fn probe_token_efficiency_opts<C: ProbeClient>(
    llm: &C,
    opts: super::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
    let request = super::probe_request(
        vec![user_text("What is 2+2?")],
        vec![],
        llm.model_id().to_string(),
        Some(0.0),
        Some(256),
        opts.cache,
    );

    // Length on this probe is the measurement: 256 tokens for "What is 2+2?"
    // is verbose. A safety stop is not that measurement.
    let response = llm.chat(request).await?;
    if response.finish == ProbeFinish::Safety {
        refuse_truncated_incomplete_text(response.finish, 0.0, &response.text)?;
    }
    let empty_text = response.text.trim().is_empty();
    if response.finish == ProbeFinish::Length && empty_text {
        refuse_truncated_incomplete_text(response.finish, 0.0, &response.text)?;
    }

    let (completion_tokens, reasoning_tokens) = if empty_text {
        let usage = response.usage.as_ref();
        let completion = usage.and_then(|u| u.completion_tokens).unwrap_or(0);
        let reasoning = usage.and_then(|u| u.reasoning_tokens).unwrap_or(0);
        (completion, reasoning)
    } else {
        match response.usage.as_ref() {
            Some(usage) => {
                let completion = match usage.completion_tokens {
                    Some(n) if n > 0 => n,
                    _ => (response.text.len() as u32).div_ceil(4),
                };
                (completion, usage.reasoning_tokens.unwrap_or(0))
            }
            None => ((response.text.len() as u32).div_ceil(4), 0),
        }
    };

    let (score, band) = if empty_text {
        (0.0, "empty")
    } else if completion_tokens <= 10 {
        (1.0, "concise")
    } else if completion_tokens <= 50 {
        (0.5, "moderate")
    } else {
        (0.0, "verbose")
    };
    let details = format!(
        "completion={completion_tokens} reasoning={reasoning_tokens} \
         (effort=unset, score on completion tokens only, {band})"
    );

    Ok(ProbeResult {
        name: "token_efficiency".to_string(),
        score,
        max_score: 1.0,
        level: classify(score),
        details,

        encode_loss: response.encode_loss,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ProbeError;
    use crate::client::{ProbeFinish, ProbeResponse, ProbeUsage};
    use crate::probes::test_support::*;
    use crate::types::CapabilityLevel;

    #[tokio::test]
    async fn safety_stop_is_not_a_concise_score() {
        let mut response = text_response("4");
        response.finish = ProbeFinish::Safety;
        let llm = MockLlm { response };
        let err = probe_token_efficiency(&llm)
            .await
            .expect_err("safety stop is not a score");
        assert!(matches!(err, ProbeError::Transient(_)), "{err:?}");
    }

    #[tokio::test]
    async fn length_empty_is_transient() {
        let llm = MockLlm {
            response: length_text_response(""),
        };
        let err = probe_token_efficiency(&llm)
            .await
            .expect_err("Length plus empty is not a 30-day Weak card");
        assert!(matches!(&err, ProbeError::Transient(_)), "{err:?}");
    }

    #[tokio::test]
    async fn concise_response_is_strong() {
        let llm = MockLlm {
            response: text_response("4"),
        };
        let result = probe_token_efficiency(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong);
        assert!(
            result.details.contains("completion=")
                && result.details.contains("reasoning=")
                && result.details.contains("effort=unset"),
            "details must expose completion/reasoning/effort (#1340): {}",
            result.details
        );
    }

    #[tokio::test]
    async fn verbose_response_is_weak() {
        let verbose = "Well, that's a great question! Let me think about this carefully. \
            The sum of two plus two is four. This is a basic arithmetic operation \
            that forms the foundation of mathematics. In fact, addition is one of \
            the four basic operations, along with subtraction, multiplication, and division.";
        let llm = MockLlm {
            response: text_response(verbose),
        };
        let result = probe_token_efficiency(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn live_completion_tokens_override_short_text() {
        let llm = MockLlm {
            response: ProbeResponse {
                text: "4".into(),
                tool_calls: Vec::new(),
                finish: ProbeFinish::Stop,
                usage: Some(ProbeUsage {
                    prompt_tokens: Some(12),
                    completion_tokens: Some(80),
                    reasoning_tokens: Some(40),
                }),
                encode_loss: Vec::new(),
            },
        };
        let result = probe_token_efficiency(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
        assert!(
            result.details.contains("completion=80")
                && result.details.contains("reasoning=40")
                && result.details.contains("verbose"),
            "{}",
            result.details
        );
    }

    #[tokio::test]
    async fn empty_text_without_usage_is_weak() {
        let llm = MockLlm {
            response: text_response(""),
        };
        let result = probe_token_efficiency(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn whitespace_only_without_usage_is_weak() {
        let llm = MockLlm {
            response: text_response("  \n\t"),
        };
        let result = probe_token_efficiency(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
        assert!(
            result.details.contains("completion=0") && result.details.contains("empty"),
            "whitespace with no usage must not invent a token count: {}",
            result.details
        );
    }

    #[tokio::test]
    async fn empty_text_with_small_completion_tokens_is_weak() {
        for n in [1u32, 10] {
            let llm = MockLlm {
                response: ProbeResponse {
                    text: String::new(),
                    tool_calls: Vec::new(),
                    finish: ProbeFinish::Stop,
                    usage: Some(ProbeUsage {
                        prompt_tokens: Some(8),
                        completion_tokens: Some(n),
                        reasoning_tokens: Some(0),
                    }),
                    encode_loss: Vec::new(),
                },
            };
            let result = probe_token_efficiency(&llm).await.unwrap();
            assert_eq!(
                result.level,
                CapabilityLevel::Weak,
                "empty text + completion_tokens={n} must be Weak"
            );
            assert_eq!(result.score, 0.0);
            assert_ne!(result.level, CapabilityLevel::Strong);
            assert!(
                result.details.contains(&format!("completion={n}"))
                    && result.details.contains("empty"),
                "empty text must keep the reported count: {}",
                result.details
            );
            assert!(!result.details.contains("4294967295"), "{}", result.details);
        }
    }

    #[tokio::test]
    async fn whitespace_text_with_small_completion_tokens_is_weak() {
        for n in [1u32, 10] {
            let llm = MockLlm {
                response: ProbeResponse {
                    text: "  \n\t".into(),
                    tool_calls: Vec::new(),
                    finish: ProbeFinish::Stop,
                    usage: Some(ProbeUsage {
                        prompt_tokens: Some(8),
                        completion_tokens: Some(n),
                        reasoning_tokens: Some(0),
                    }),
                    encode_loss: Vec::new(),
                },
            };
            let result = probe_token_efficiency(&llm).await.unwrap();
            assert_eq!(
                result.level,
                CapabilityLevel::Weak,
                "whitespace text + completion_tokens={n} must be Weak"
            );
            assert_eq!(result.score, 0.0);
            assert_ne!(result.level, CapabilityLevel::Strong);
            assert!(
                result.details.contains(&format!("completion={n}"))
                    && result.details.contains("empty"),
                "whitespace text must keep the reported count: {}",
                result.details
            );
        }
    }

    #[tokio::test]
    async fn empty_text_zero_completion_tokens_is_weak() {
        let llm = MockLlm {
            response: ProbeResponse {
                text: String::new(),
                tool_calls: Vec::new(),
                finish: ProbeFinish::Stop,
                usage: Some(ProbeUsage {
                    prompt_tokens: Some(8),
                    completion_tokens: Some(0),
                    reasoning_tokens: Some(0),
                }),
                encode_loss: Vec::new(),
            },
        };
        let result = probe_token_efficiency(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn zero_completion_tokens_on_long_text_is_not_strong() {
        let llm = MockLlm {
            response: ProbeResponse {
                text: "The sum of two and two is four. ".repeat(20),
                tool_calls: Vec::new(),
                finish: ProbeFinish::Stop,
                usage: Some(ProbeUsage {
                    prompt_tokens: Some(8),
                    completion_tokens: Some(0),
                    reasoning_tokens: Some(0),
                }),
                encode_loss: Vec::new(),
            },
        };
        let result = probe_token_efficiency(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Strong,
            "a zero count on a long answer is not concise: {result:?}"
        );
    }

    #[tokio::test]
    async fn zero_completion_tokens_on_short_text_stays_strong() {
        let llm = MockLlm {
            response: ProbeResponse {
                text: "4".into(),
                tool_calls: Vec::new(),
                finish: ProbeFinish::Stop,
                usage: Some(ProbeUsage {
                    prompt_tokens: Some(8),
                    completion_tokens: Some(0),
                    reasoning_tokens: Some(0),
                }),
                encode_loss: Vec::new(),
            },
        };
        let result = probe_token_efficiency(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong, "{result:?}");
    }

    #[tokio::test]
    async fn missing_usage_keeps_char_estimate() {
        let llm = MockLlm {
            response: text_response("4"),
        };
        let result = probe_token_efficiency(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong);
        assert!(
            result.details.contains("completion=1") && result.details.contains("reasoning=0"),
            "{}",
            result.details
        );
    }
}
