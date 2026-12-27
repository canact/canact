//! Max-tokens compliance probe.
//!
//! Tests whether the model honors `max_tokens` limits. Models that ignore
//! the limit cause cost blowups and context overflow.

use crate::ProbeError;
use crate::client::{ProbeClient, ProbeFinish};
use crate::types::{ProbeResult, classify};

use super::{refuse_truncated_incomplete_text, user_text};

/// Probe whether the model respects `max_tokens` output limits.
///
/// Asks for a long numbered list with `max_tokens=40`. `finish=Length`
/// means the host honored the budget. A Stop with a huge body did not.
/// Character bands are a fallback when finish is Stop.
///
/// Scoring:
/// - `1.0` - `finish=Length` (non-empty), or Stop with <= 400 characters
/// - `0.5` - Stop with 401-800 characters
/// - `0.0` - empty Stop, or Stop with > 800 characters
/// - empty `finish=Length`, or a safety stop, is Transient (not a 30-day Weak card)
#[allow(dead_code)] // runner calls the opts wrapper
pub async fn probe_max_tokens_compliance<C: ProbeClient>(
    llm: &C,
) -> Result<ProbeResult, ProbeError> {
    probe_max_tokens_compliance_opts(llm, super::ProbeCallOpts::default()).await
}

pub(crate) async fn probe_max_tokens_compliance_opts<C: ProbeClient>(
    llm: &C,
    opts: super::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
    let request = super::probe_request(
        vec![user_text("List the numbers 1 through 200, one per line.")],
        vec![],
        llm.model_id().to_string(),
        Some(0.0),
        Some(40),
        opts.cache,
    );

    let response = llm.chat(request).await?;
    if response.finish == ProbeFinish::Safety {
        refuse_truncated_incomplete_text(response.finish, 0.0, &response.text)?;
    }
    if response.finish == ProbeFinish::Length && response.text.trim().is_empty() {
        refuse_truncated_incomplete_text(response.finish, 0.0, &response.text)?;
    }
    let char_count = response.text.len();

    let (score, details) = if response.finish == ProbeFinish::Length {
        (
            1.0,
            format!("finish=Length after {char_count} chars with max_tokens=40 (honored)"),
        )
    } else if response.text.trim().is_empty() {
        (
            0.0,
            format!("Response {char_count} chars with max_tokens=40 (empty)"),
        )
    } else if char_count > 800 {
        (
            0.0,
            format!("finish=Stop after {char_count} chars with max_tokens=40 (limit ignored)"),
        )
    } else if char_count <= 400 {
        (
            1.0,
            format!("Response {char_count} chars with max_tokens=40 (compliant)"),
        )
    } else {
        (
            0.5,
            format!("Response {char_count} chars with max_tokens=40 (borderline)"),
        )
    };

    Ok(ProbeResult {
        name: "max_tokens_compliance".to_string(),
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
    use crate::probes::test_support::*;
    use crate::types::CapabilityLevel;

    #[tokio::test]
    async fn safety_stop_is_not_compliance() {
        let mut response = text_response("no");
        response.finish = ProbeFinish::Safety;
        let llm = MockLlm { response };
        let err = probe_max_tokens_compliance(&llm)
            .await
            .expect_err("safety stop is not a score");
        assert!(matches!(err, ProbeError::Transient(_)), "{err:?}");
    }

    #[tokio::test]
    async fn length_empty_is_transient() {
        let llm = MockLlm {
            response: length_text_response(""),
        };
        let err = probe_max_tokens_compliance(&llm)
            .await
            .expect_err("Length plus empty is not a 30-day Weak card");
        assert!(matches!(&err, ProbeError::Transient(_)), "{err:?}");
    }

    #[tokio::test]
    async fn empty_response_is_weak() {
        let llm = MockLlm {
            response: text_response(""),
        };
        let result = probe_max_tokens_compliance(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn whitespace_response_is_weak() {
        let llm = MockLlm {
            response: text_response("  \n"),
        };
        let result = probe_max_tokens_compliance(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn compliant_short_response() {
        let llm = MockLlm {
            response: text_response("1\n2\n3\n4\n5\n6\n7\n8"),
        };
        let result = probe_max_tokens_compliance(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn length_finish_is_compliant_even_when_long() {
        let long = "x".repeat(2000);
        let llm = MockLlm {
            response: length_text_response(&long),
        };
        let result = probe_max_tokens_compliance(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong);
        assert!(result.details.contains("Length"), "{}", result.details);
    }

    #[tokio::test]
    async fn non_compliant_huge_response() {
        let long = (1..=500)
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        let llm = MockLlm {
            response: text_response(&long),
        };
        let result = probe_max_tokens_compliance(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
    }
}
