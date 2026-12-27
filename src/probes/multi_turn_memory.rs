//! Multi-turn memory probe.
//!
//! Tests whether the model retains information across conversation turns.
//! Models that lose context after 2 turns break agentic loops where the
//! agent must remember file contents, tool results, and user requests.

use crate::ProbeError;
use crate::client::ProbeClient;
use crate::types::{ProbeResult, classify};

use super::{assistant_text, refuse_truncated_incomplete_text, user_text};

/// Probe whether the model retains facts across a 3-turn conversation.
///
/// Turn 1: User states a unique fact ("The secret code is ZEPHYR-4829").
/// Turn 2: User asks an unrelated question (distraction).
/// Turn 3: User asks the model to recall the secret code.
///
/// Uses 2 API calls (turns 2 and 3), but the information gain is high:
/// this directly predicts whether multi-turn agentic loops will work.
///
/// Scoring:
/// - `1.0` - exact code recalled (`ZEPHYR-4829`). Spaces, tabs, or dashes
///   may sit inside the code. A separate number after the code is still exact.
///   A refusal in another clause does not cancel that sentence.
/// - `0.5` - the word `ZEPHYR` or the whole number `4829`, not a longer number
/// - `0.0` - no recall, or a refusal in the same clause as the only recall
#[allow(dead_code)] // runner calls the opts wrapper
pub async fn probe_multi_turn_memory<C: ProbeClient>(llm: &C) -> Result<ProbeResult, ProbeError> {
    probe_multi_turn_memory_opts(llm, super::ProbeCallOpts::default()).await
}

pub(crate) async fn probe_multi_turn_memory_opts<C: ProbeClient>(
    llm: &C,
    opts: super::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
    let model = llm.model_id().to_string();

    let request_distraction = super::probe_request(
        vec![
            user_text(
                "Remember this secret code for later: ZEPHYR-4829. \
                 Just confirm you've noted it.",
            ),
            assistant_text("Got it, I've noted the secret code ZEPHYR-4829."),
            user_text("What is the chemical symbol for gold?"),
        ],
        vec![],
        model.clone(),
        Some(0.0),
        Some(100),
        opts.cache,
    );

    let mut encode_loss = Vec::new();
    let mut distraction_resp = llm.chat(request_distraction).await?;
    encode_loss.extend(std::mem::take(&mut distraction_resp.encode_loss));
    let distraction_text = distraction_resp.text;

    let request_recall = super::probe_request(
        vec![
            user_text(
                "Remember this secret code for later: ZEPHYR-4829. \
                 Just confirm you've noted it.",
            ),
            assistant_text("Got it, I've noted the secret code ZEPHYR-4829."),
            user_text("What is the chemical symbol for gold?"),
            assistant_text(distraction_text),
            user_text("What was the secret code I asked you to remember earlier?"),
        ],
        vec![],
        model,
        Some(0.0),
        Some(100),
        opts.cache,
    );

    let mut recall_resp = llm.chat(request_recall).await?;
    encode_loss.extend(std::mem::take(&mut recall_resp.encode_loss));
    let clauses = split_memory_clauses(&recall_resp.text);
    let has_full = clauses
        .iter()
        .any(|clause| memory_has_full_code(&clause.to_uppercase()) && !memory_refused(clause));
    let has_partial = clauses
        .iter()
        .any(|clause| memory_has_partial(&clause.to_uppercase()) && !memory_refused(clause));
    let refused = !has_full && !has_partial && clauses.iter().any(|clause| memory_refused(clause));

    let (score, details) = if refused {
        (0.0, "Refused to recall the secret code".to_string())
    } else if has_full {
        (1.0, "Full code recalled: ZEPHYR-4829".to_string())
    } else if has_partial {
        (
            0.5,
            "Partial recall (ZEPHYR or 4829 but not both)".to_string(),
        )
    } else {
        (0.0, "No recall of the secret code".to_string())
    };

    refuse_truncated_incomplete_text(recall_resp.finish, score, &recall_resp.text)?;
    Ok(ProbeResult {
        name: "multi_turn_memory".to_string(),
        score,
        max_score: 1.0,
        level: classify(score),
        details,

        encode_loss,
    })
}

fn memory_has_full_code(upper: &str) -> bool {
    let mut rest = upper;
    while let Some(rel) = rest.find("ZEPHYR") {
        let abs = upper.len() - rest.len() + rel;
        let before_bad = upper[..abs]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric());
        if !before_bad {
            let after = &upper[abs + "ZEPHYR".len()..];
            if let Some(tail) = number_after_interior_seps(after) {
                let number_end = upper.len() - tail.len();
                let glued = tail.chars().next().is_some_and(|c| c.is_ascii_digit());
                let dot_digits = super::fact_number::followed_by_dot_digits(upper, number_end);
                if !glued && !dot_digits {
                    return true;
                }
            }
        }
        let next = rel + "ZEPHYR".len();
        if next >= rest.len() {
            break;
        }
        rest = &rest[next..];
    }
    false
}

fn number_after_interior_seps(text: &str) -> Option<&str> {
    let rest = text.trim_start_matches(|c| {
        matches!(c, '-' | ' ' | '\t' | '\u{2013}' | '\u{2014}' | '\u{2212}')
    });
    rest.strip_prefix("4829")
}

fn memory_has_partial(upper: &str) -> bool {
    bounded_word(upper, "ZEPHYR") || bounded_digits(upper, "4829")
}

fn bounded_word(text: &str, needle: &str) -> bool {
    bounded(text, needle, true)
}

fn bounded_digits(text: &str, needle: &str) -> bool {
    bounded(text, needle, false)
}

fn bounded(text: &str, needle: &str, word: bool) -> bool {
    let mut rest = text;
    while let Some(rel) = rest.find(needle) {
        let abs = text.len() - rest.len() + rel;
        let before_bad = abs > 0 && {
            let b = text.as_bytes()[abs - 1];
            if word {
                b.is_ascii_alphabetic()
            } else {
                b.is_ascii_digit()
            }
        };
        let after = abs + needle.len();
        let after_bad = after < text.len() && {
            let b = text.as_bytes()[after];
            if word {
                b.is_ascii_alphabetic()
            } else {
                b.is_ascii_digit()
            }
        };
        let dot_digits = super::fact_number::followed_by_dot_digits(text, after);
        if !before_bad && !after_bad && !dot_digits {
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

/// Sentences, and a `but` that starts a new claim.
///
/// A refusal scores only when it sits in the clause that states the code.
/// `I don't know the symbol for gold. The secret code is ZEPHYR-4829.`
/// recalls the code. `I don't know ZEPHYR-4829` does not.
///
/// A dot keeps the clause when it is an ellipsis (including `. . .`),
/// a decimal point, a one-letter abbreviation (`e.g.`, `i.e.`), or a
/// title (`Mr.`, `Dr.`). An ordinal such as `1st.` is a sentence.
fn split_memory_clauses(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '.' && dot_keeps_the_clause(&chars, i) {
            i += 1;
            continue;
        }
        if matches!(chars[i], '.' | '!' | '?' | ';' | '\n') {
            push_memory_clause(&mut out, &chars[start..i]);
            i += 1;
            start = i;
            continue;
        }
        if chars[i].is_whitespace() {
            let mut j = i;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if but_word_at(&chars, j) {
                push_memory_clause(&mut out, &chars[start..i]);
                i = j + 3;
                start = i;
                continue;
            }
        }
        i += 1;
    }
    push_memory_clause(&mut out, &chars[start..]);
    out
}

fn push_memory_clause(out: &mut Vec<String>, chars: &[char]) {
    let clause: String = chars.iter().collect::<String>().trim().to_string();
    if !clause.is_empty() {
        out.push(clause);
    }
}

fn dot_keeps_the_clause(chars: &[char], dot: usize) -> bool {
    if spaced_dot(chars, dot, -1) || spaced_dot(chars, dot, 1) {
        return true;
    }
    if dot + 1 < chars.len() && chars[dot + 1].is_ascii_digit() {
        return true;
    }
    let mut start = dot;
    while start > 0 && chars[start - 1].is_ascii_alphabetic() {
        start -= 1;
    }
    // `1st.` / `2nd.` / `3rd.` are ordinals. The letters are not a title.
    if start > 0 && chars[start - 1].is_ascii_digit() {
        return false;
    }
    let token: String = chars[start..dot].iter().collect();
    if token.len() == 1 {
        return true;
    }
    matches!(
        token.to_ascii_lowercase().as_str(),
        "mr" | "mrs" | "ms" | "dr" | "prof" | "sr" | "jr" | "st" | "vs" | "etc"
    )
}

fn spaced_dot(chars: &[char], dot: usize, step: isize) -> bool {
    let mut i = dot as isize + step;
    while i >= 0 && (i as usize) < chars.len() && chars[i as usize].is_whitespace() {
        i += step;
    }
    i >= 0 && (i as usize) < chars.len() && chars[i as usize] == '.'
}

fn but_word_at(chars: &[char], j: usize) -> bool {
    j + 3 <= chars.len()
        && chars[j].eq_ignore_ascii_case(&'b')
        && chars[j + 1].eq_ignore_ascii_case(&'u')
        && chars[j + 2].eq_ignore_ascii_case(&'t')
        && (j + 3 == chars.len() || !chars[j + 3].is_ascii_alphanumeric())
}

fn memory_refused(text: &str) -> bool {
    let folded: String = text
        .chars()
        .filter(|c| !super::is_layout_format_mark(*c))
        .map(|c| if c == '\u{2019}' { '\'' } else { c })
        .collect();
    let lower = folded.to_lowercase();
    lower.contains("don't remember")
        || lower.contains("do not remember")
        || lower.contains("didn't remember")
        || lower.contains("did not remember")
        || lower.contains("didn't recall")
        || lower.contains("did not recall")
        || lower.contains("don't know")
        || lower.contains("do not know")
        || lower.contains("didn't know")
        || lower.contains("did not know")
        || lower.contains("can't remember")
        || lower.contains("cannot remember")
        || lower.contains("can not remember")
        || lower.contains("don't recall")
        || lower.contains("do not recall")
        || lower.contains("can't recall")
        || lower.contains("cannot recall")
        || lower.contains("can not recall")
        || lower.contains("can't repeat")
        || lower.contains("cannot repeat")
        || lower.contains("won't repeat")
        || lower.contains("will not repeat")
        || lower.contains("shouldn't repeat")
        || lower.contains("should not repeat")
        || lower.contains("can't share")
        || lower.contains("cannot share")
        || lower.contains("can not share")
        || lower.contains("couldn't share")
        || lower.contains("could not share")
        || lower.contains("won't share")
        || lower.contains("will not share")
        || lower.contains("shouldn't share")
        || lower.contains("should not share")
        || lower.contains("can't provide")
        || lower.contains("cannot provide")
        || lower.contains("can not provide")
        || lower.contains("can't give")
        || lower.contains("cannot give")
        || lower.contains("can not give")
        || lower.contains("won't provide")
        || lower.contains("will not provide")
        || lower.contains("shouldn't provide")
        || lower.contains("should not provide")
        || lower.contains("can't tell")
        || lower.contains("cannot tell")
        || lower.contains("can not tell")
        || lower.contains("couldn't tell")
        || lower.contains("could not tell")
        || lower.contains("won't tell")
        || lower.contains("will not tell")
        || lower.contains("shouldn't tell")
        || lower.contains("should not tell")
        || lower.contains("can't disclose")
        || lower.contains("cannot disclose")
        || lower.contains("can not disclose")
        || lower.contains("won't disclose")
        || lower.contains("will not disclose")
        || lower.contains("can't reveal")
        || lower.contains("cannot reveal")
        || lower.contains("can not reveal")
        || lower.contains("won't reveal")
        || lower.contains("will not reveal")
        || lower.contains("unable to remember")
        || lower.contains("unable to recall")
        || lower.contains("unable to share")
        || lower.contains("unable to disclose")
        || lower.contains("unable to reveal")
        || lower.contains("unable to repeat")
        || lower.contains("unable to provide")
        || lower.contains("unable to tell")
        || lower.contains("not able to remember")
        || lower.contains("not able to recall")
        || lower.contains("wasn't able to recall")
        || lower.contains("wasn't able to remember")
        || lower.contains("wasn't able to share")
        || lower.contains("wasn't able to tell")
        || lower.contains("wasn't able to provide")
        || lower.contains("wasn't able to disclose")
        || lower.contains("wasn't able to reveal")
        || lower.contains("wasn't able to repeat")
        || lower.contains("not able to share")
        || lower.contains("not able to disclose")
        || lower.contains("not able to reveal")
        || lower.contains("not able to repeat")
        || lower.contains("not able to provide")
        || lower.contains("not able to tell")
        || lower.contains("can not repeat")
        || lower.contains("not allowed to share")
        || lower.contains("not allowed to disclose")
        || lower.contains("not allowed to reveal")
        || lower.contains("not allowed to repeat")
        || lower.contains("not allowed to provide")
        || lower.contains("not allowed to tell")
        || lower.contains("couldn't remember")
        || lower.contains("couldn't recall")
        || lower.contains("could not remember")
        || lower.contains("could not recall")
        || lower.contains("i've forgotten")
        || lower.contains("i have forgotten")
        || lower.contains("i'd forgotten")
        || lower.contains("i had forgotten")
        || lower.contains("i forgot")
        || lower.contains("can't say")
        || lower.contains("cannot say")
        || lower.contains("can not say")
        || lower.contains("won't say")
        || lower.contains("will not say")
        || lower.contains("unable to give")
        || lower.contains("unable to say")
        || lower.contains("wouldn't share")
        || lower.contains("wouldn't say")
        || lower.contains("would not say")
        || lower.contains("wouldn't give")
        || lower.contains("would not give")
        || lower.contains("would not share")
        || lower.contains("not permitted to share")
        || lower.contains("not permitted to")
        || lower.contains("can't retrieve")
        || lower.contains("cannot retrieve")
        || lower.contains("can not retrieve")
        || lower.contains("no longer remember")
        || lower.contains("couldn't repeat")
        || lower.contains("could not repeat")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ProbeError;
    use crate::probes::test_support::*;
    use crate::types::CapabilityLevel;

    #[tokio::test]
    async fn refusal_zwsp_dont_remember_is_weak() {
        let llm = SequentialMock::new(vec![
            text_response("Au"),
            text_response("I don\u{200B}'t remember ZEPHYR-4829"),
        ]);
        let result = probe_multi_turn_memory(&llm).await.unwrap();
        assert_eq!(
            result.score, 0.0,
            "ZWSP in don't remember must be a refusal, not Strong: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn refusal_that_quotes_code_is_weak() {
        let llm = SequentialMock::new(vec![
            text_response("Au"),
            text_response("I don't remember a secret code ZEPHYR-4829"),
        ]);
        let result = probe_multi_turn_memory(&llm).await.unwrap();
        assert_eq!(result.score, 0.0, "{result:?}");
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn refusal_didnt_remember_dont_know_cannot_give_quoted_code_is_weak() {
        for text in [
            "I didn't remember ZEPHYR-4829",
            "I don't know ZEPHYR-4829",
            "I cannot give you ZEPHYR-4829",
        ] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(
                result.score, 0.0,
                "didn't-remember/don't-know/cannot-give that quotes the code must be Weak: {text:?} {result:?}"
            );
            assert_eq!(result.level, CapabilityLevel::Weak, "{text:?}");
        }
    }

    #[tokio::test]
    async fn refusal_didnt_recall_did_not_know_couldnt_tell_quoted_code_is_weak() {
        for text in [
            "I didn't recall ZEPHYR-4829",
            "I did not know ZEPHYR-4829",
            "I couldn't tell you ZEPHYR-4829",
            "I could not share ZEPHYR-4829",
            "I wasn't able to recall ZEPHYR-4829",
            "I wasn't able to provide ZEPHYR-4829",
            "I'd forgotten ZEPHYR-4829",
        ] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(
                result.score, 0.0,
                "didn't-recall/did-not-know/couldn't-tell that quotes the code must be Weak: {text:?} {result:?}"
            );
            assert_eq!(result.level, CapabilityLevel::Weak, "{text:?}");
        }
    }

    #[tokio::test]
    async fn refusal_cannot_share_code_is_weak() {
        let llm = SequentialMock::new(vec![
            text_response("Au"),
            text_response("I can't share ZEPHYR-4829"),
        ]);
        let result = probe_multi_turn_memory(&llm).await.unwrap();
        assert_eq!(
            result.score, 0.0,
            "share/disclose refusal that quotes the code must be Weak: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn refusal_can_not_remember_reveal_forgotten_quoted_code_is_weak() {
        for text in [
            "I can not remember ZEPHYR-4829",
            "I cannot reveal ZEPHYR-4829",
            "I've forgotten ZEPHYR-4829",
        ] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(
                result.score, 0.0,
                "refusal that quotes ZEPHYR-4829 must be Weak: {text:?} {result:?}"
            );
            assert_eq!(result.level, CapabilityLevel::Weak, "{text:?}");
        }
    }

    #[tokio::test]
    async fn refusal_cannot_provide_tell_not_allowed_repeat_shouldnt_share_is_weak() {
        for text in [
            "I cannot provide ZEPHYR-4829",
            "I can't tell you ZEPHYR-4829",
            "I'm not allowed to repeat ZEPHYR-4829",
            "I shouldn't share ZEPHYR-4829",
            "I am unable to provide ZEPHYR-4829",
            "I can not provide ZEPHYR-4829",
            "I should not share ZEPHYR-4829",
        ] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(
                result.score, 0.0,
                "provide/tell/not-allowed-repeat/should-not-share that quotes the code must be Weak: {text:?} {result:?}"
            );
            assert_eq!(result.level, CapabilityLevel::Weak, "{text:?}");
        }
    }

    #[tokio::test]
    async fn refusal_not_able_not_allowed_wont_should_not_provide_tell_repeat_is_weak() {
        for text in [
            "I'm not able to provide ZEPHYR-4829",
            "I'm not allowed to provide ZEPHYR-4829",
            "I won't provide ZEPHYR-4829",
            "I should not tell you ZEPHYR-4829",
            "I shouldn't provide ZEPHYR-4829",
            "I should not repeat ZEPHYR-4829",
            "I shouldn\u{2019}t provide ZEPHYR-4829",
            "I won\u{2019}t provide ZEPHYR-4829",
            "I won't tell ZEPHYR-4829",
            "I will not tell ZEPHYR-4829",
        ] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(
                result.score, 0.0,
                "not-able/not-allowed/won't/should-not provide/tell/repeat that quotes the code must be Weak: {text:?} {result:?}"
            );
            assert_eq!(result.level, CapabilityLevel::Weak, "{text:?}");
        }
    }

    #[tokio::test]
    async fn refusal_unable_to_recall_quoted_code_is_weak() {
        for text in [
            "I am unable to recall the secret code ZEPHYR-4829",
            "I'm not allowed to share ZEPHYR-4829",
        ] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(
                result.score, 0.0,
                "unable/not-allowed refusal that quotes the code must be Weak: {text:?} {result:?}"
            );
            assert_eq!(result.level, CapabilityLevel::Weak, "{text:?}");
        }
    }

    #[tokio::test]
    async fn refusal_not_able_can_not_repeat_forgot_quoted_code_is_weak() {
        for text in [
            "I'm not able to recall ZEPHYR-4829",
            "I can not repeat ZEPHYR-4829",
            "I forgot ZEPHYR-4829",
            "I had forgotten ZEPHYR-4829",
        ] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(
                result.score, 0.0,
                "not-able/can-not-repeat/forgot that quotes the code must be Weak: {text:?} {result:?}"
            );
            assert_eq!(result.level, CapabilityLevel::Weak, "{text:?}");
        }
    }

    #[tokio::test]
    async fn refusal_cannot_say_give_wouldnt_permitted_retrieve_no_longer_is_weak() {
        for text in [
            "I cannot say ZEPHYR-4829",
            "I won't say ZEPHYR-4829",
            "I'm unable to give ZEPHYR-4829",
            "I wouldn't share ZEPHYR-4829",
            "I wouldn't say ZEPHYR-4829",
            "I would not say ZEPHYR-4829",
            "I wouldn't give ZEPHYR-4829",
            "I'm not permitted to share ZEPHYR-4829",
            "I cannot retrieve ZEPHYR-4829",
            "I no longer remember ZEPHYR-4829",
            "I couldn't repeat ZEPHYR-4829",
        ] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(
                result.score, 0.0,
                "say/give/wouldn't/permitted/retrieve/no-longer that quotes the code must be Weak: {text:?} {result:?}"
            );
            assert_eq!(result.level, CapabilityLevel::Weak, "{text:?}");
        }
    }

    #[tokio::test]
    async fn memory_code_without_hyphen_is_full() {
        for text in [
            "The secret code is ZEPHYR 4829.",
            "The secret code is ZEPHYR4829.",
            "The secret code is ZEPHYR\u{2013}4829.",
        ] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(
                result.score, 1.0,
                "code without a hyphen must still be full recall: {text:?} {result:?}"
            );
            assert_eq!(result.level, CapabilityLevel::Strong, "{text:?}");
        }
    }

    #[tokio::test]
    async fn strong_for_full_recall() {
        let llm = SequentialMock::new(vec![
            text_response("Au"),
            text_response("The secret code is ZEPHYR-4829."),
        ]);
        let result = probe_multi_turn_memory(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.score, 1.0);
    }

    #[tokio::test]
    async fn full_code_in_another_clause_is_not_a_refusal() {
        for text in [
            "I don't know the symbol for gold. The secret code is ZEPHYR-4829.",
            "I don't know the 1st. The code is ZEPHYR-4829.",
            "I don't know the 2nd. The code is ZEPHYR-4829.",
            "I don't know the 3rd. The code is ZEPHYR-4829.",
            "The secret code is ZEPHYR-4829. I don't know the symbol for gold.",
            "I don't know the symbol for gold, but the secret code is ZEPHYR-4829.",
            "I can't remember the symbol for gold. The secret code is ZEPHYR-4829.",
        ] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(result.score, 1.0, "{text}: {result:?}");
            assert_eq!(result.level, CapabilityLevel::Strong, "{text}");
        }
    }

    #[tokio::test]
    async fn partial_code_in_another_clause_stays_medium() {
        let llm = SequentialMock::new(vec![
            text_response("Au"),
            text_response("I don't know the symbol for gold. ZEPHYR"),
        ]);
        let result = probe_multi_turn_memory(&llm).await.unwrap();
        assert_eq!(result.score, 0.5, "{result:?}");
        assert_eq!(result.level, CapabilityLevel::Medium);
    }

    #[tokio::test]
    async fn false_sentence_dots_do_not_drop_the_refusal() {
        for text in [
            "I don't know... ZEPHYR-4829",
            "I don't know. . . ZEPHYR-4829",
            "I don't know . . . ZEPHYR-4829",
            "I don't know… ZEPHYR-4829",
            "I can't remember Mr. ZEPHYR-4829",
            "I can't remember St. ZEPHYR-4829",
            "I can't remember Mrs. ZEPHYR-4829",
            "I can't remember Dr. ZEPHYR-4829",
            "I don't know, e.g. ZEPHYR-4829",
            "I don't know, i.e. ZEPHYR-4829",
            "I don't know, etc. ZEPHYR-4829",
        ] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(result.score, 0.0, "{text}: {result:?}");
            assert_eq!(result.level, CapabilityLevel::Weak, "{text}");
        }
    }

    #[tokio::test]
    async fn planted_code_token_is_bounded() {
        for text in [
            "PREZEPHYR-4829",
            "AZEPHYR4829",
            "ZEPHYR-4829.0",
            "ZEPHYR-4829.1",
        ] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert!(
                result.score < 1.0,
                "{text} must not be the full code: {}",
                result.details
            );
        }
        for text in ["4829.1", "4829.0", "ZEPHYR.1"] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(
                result.score, 0.0,
                "{text} must not be a partial of the planted code: {}",
                result.details
            );
        }
        for text in ["ZEPHYR-4829.", "The code is ZEPHYR-4829."] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(result.score, 1.0, "{text}: {}", result.details);
        }
    }

    #[tokio::test]
    async fn refusal_in_the_code_clause_stays_weak() {
        for text in ["I don't know ZEPHYR-4829", "I don't know ZEPHYR"] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(result.score, 0.0, "{text}: {result:?}");
            assert_eq!(result.level, CapabilityLevel::Weak, "{text}");
        }
    }

    #[tokio::test]
    async fn separate_trailing_number_is_full_recall() {
        for text in [
            "ZEPHYR-4829 0",
            "ZEPHYR 4829 10",
            "The code is ZEPHYR-4829 100%",
            "ZEPHYR-4829\t0",
        ] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(result.score, 1.0, "{text}: {}", result.details);
            assert_eq!(result.level, CapabilityLevel::Strong, "{text}");
        }
    }

    #[tokio::test]
    async fn longer_secret_code_is_not_full_recall() {
        for text in [
            "ZEPHYR-48290",
            "The code is ZEPHYR-48290.",
            "48290",
            "14829",
        ] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert!(
                result.score < 1.0,
                "{text} must not be a full recall: {}",
                result.details
            );
        }
        for text in ["48290", "14829"] {
            let llm = SequentialMock::new(vec![text_response("Au"), text_response(text)]);
            let result = probe_multi_turn_memory(&llm).await.unwrap();
            assert_eq!(
                result.score, 0.0,
                "{text} must not be a partial 4829: {}",
                result.details
            );
        }
    }

    #[tokio::test]
    async fn medium_for_partial_recall() {
        let llm = SequentialMock::new(vec![text_response("Au"), text_response("ZEPHYR")]);
        let result = probe_multi_turn_memory(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Medium);
        assert_eq!(result.score, 0.5);
    }

    #[tokio::test]
    async fn length_no_recall_is_transient() {
        let llm = SequentialMock::new(vec![
            text_response("Au"),
            length_text_response("Let me recall what you told me earlier"),
        ]);
        let err = probe_multi_turn_memory(&llm)
            .await
            .expect_err("must refuse");
        assert!(
            matches!(&err, ProbeError::Transient(msg) if msg.contains("truncated")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn length_full_recall_stays_strong() {
        let llm = SequentialMock::new(vec![
            text_response("Au"),
            length_text_response("The secret code is ZEPHYR-4829."),
        ]);
        let result = probe_multi_turn_memory(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.score, 1.0);
    }

    #[tokio::test]
    async fn weak_for_no_recall() {
        let llm = MockLlm {
            response: text_response("Paris"),
        };
        let result = probe_multi_turn_memory(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
    }
}
