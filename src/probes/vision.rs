//! Vision capability probe.

use crate::ProbeError;
use crate::client::{ProbeClient, ProbeContent, ProbeContentPart, ProbeMessage, ProbeRole};
use crate::types::{ProbeResult, classify};

use super::refuse_truncated_incomplete_text;

/// 32x32 PNG with "BL" text pattern (white on black), base64-encoded.
///
/// 1024 pixels. A 16x16 image is 256 pixels, and xAI rejects that body
/// (`below the minimum of 512 pixels`). The suite then skips the cache
/// write on every run. Nearest-neighbor scale of the original glyph.
const PROBE_IMAGE_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAOElEQVR42mNgAIP/OAADDoBfFqcGmltAufioBYM+kkdT0WgqIkI9Tl00t2AUjIJRMApGwSgY4gAAqlNynHySeC4AAAAASUVORK5CYII=";

/// User text for [`probe_vision`].
///
/// Constrains the reply to two letters or NONE so an echo of the prompt
/// cannot trip `saw_glyphs` via the word `letters`.
const VISION_USER_TEXT: &str = "\
Look at the image. Reply with exactly two letters if you can read \
them, or the single word NONE if you cannot. No other words.";

/// Probe whether the model can process image input (vision capability).
///
/// Sends a small test image containing the text "BL" and asks the model
/// to describe what it sees. This validates the minimum-viable vision path
/// using inline base64 images.
///
/// Scoring:
/// - `1.0` - identifies BL or BLINE and does not negate the read
/// - `0.5` - describes letters, text, or the image without that identification
/// - `0.0` - the reply is NONE, a refusal, or a generic answer that ignores the image
///
/// A reply that mentions BL inside a refusal, such as "I cannot read BL"
/// or "I cannot process images. BL", is not 1.0. "I can make out BL" is
/// a read. "not BL" is not a read.
///
/// Note: vision probes are more expensive than text probes due to image
/// token costs. The cache prevents repeated probing.
#[allow(dead_code)] // runner calls the opts wrapper
pub async fn probe_vision<C: ProbeClient>(llm: &C) -> Result<ProbeResult, ProbeError> {
    probe_vision_opts(llm, super::ProbeCallOpts::default()).await
}

pub(crate) async fn probe_vision_opts<C: ProbeClient>(
    llm: &C,
    opts: super::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
    let request = super::probe_request(
        vec![ProbeMessage {
            role: ProbeRole::User,
            content: ProbeContent::Parts(vec![
                ProbeContentPart::Text {
                    text: VISION_USER_TEXT.to_string(),
                },
                ProbeContentPart::ImageBase64 {
                    media_type: "image/png".to_string(),
                    data: PROBE_IMAGE_BASE64.to_string(),
                },
            ]),
            tool_calls: None,
            tool_call_id: None,
            cache_breakpoint: false,
        }],
        vec![],
        llm.model_id().to_string(),
        Some(0.0),
        Some(256),
        opts.cache,
    );

    let response = llm.chat(request).await?;
    let text = response.text;
    let raw = text.to_lowercase();
    let folded = fold_format_marks(&raw);
    let stripped = strip_format_marks(&raw);
    let lower = folded.as_str();

    // Check if the model identified the text. Be careful not to match "black",
    // "blue", "blank", etc. - only match "BL" as a standalone word or "BLINE".
    let trimmed_lower = lower.trim().trim_matches(|c: char| c == '"' || c == '\'');
    let letter_tokens = split_words(lower);
    // A BL token after "not" / "n't" is a denial, not a read.
    // "The letters are BL, not XY" still counts. A distant "not" does not.
    let identified_text = trimmed_lower == "bl"
        || affirmative_bline(lower)
        || affirmative_quoted_bl(lower)
        || bl_token_is_read(&letter_tokens)
        || letter_tokens.as_slice() == ["b", "l"];

    // User-facing details only. Ground-truth text in the probe image stays
    // internal (see PROBE_IMAGE_BASE64 / scoring above); do not echo it or
    // the raw model reply in default details.
    let font_hedge = vision_font_hedge(&folded) || vision_font_hedge(&stripped);
    let refused = (vision_refused(&folded) || vision_refused(&stripped)) && !font_hedge;
    // Partial reads name glyphs. "no letters" is a refusal, not a read.
    // Do not gate on `refused`: "I see letters but cannot make them out"
    // and "I see letters but cannot read them" are still Medium.
    let negated_glyphs = vision_negated_glyphs(&folded) || vision_negated_glyphs(&stripped);
    let make_out_negated = cannot_make_token_out(&folded) || cannot_make_token_out(&stripped);
    let leftover_unread =
        leftover_read_blocks_strong(&folded) || leftover_read_blocks_strong(&stripped);
    // Blocks Strong only. A font hedge that also names BL stays a read.
    // Blanket `refused` stays below this branch so a partial glyph read
    // ("I see letters but cannot make them out") remains Medium.
    let process_refusal =
        !font_hedge && (refuses_image_process(&folded) || refuses_image_process(&stripped));
    let saw_glyphs = !negated_glyphs
        && (has_surface_word(lower, "letter")
            || has_surface_word(lower, "letters")
            || has_surface_word(lower, "character")
            || has_surface_word(lower, "characters"));
    // Word tokens only. "whitespace" is not "white"; "context" is not "text".
    let processed_surface = has_surface_word(lower, "pattern")
        || has_surface_word(lower, "pixel")
        || has_surface_word(lower, "pixels")
        || has_surface_word(lower, "black")
        || has_surface_word(lower, "white")
        || has_surface_word(lower, "text");

    let echoed_question = lower.contains("what text or letters appear");

    // Strong is a read, not any "don't"/"cannot" hedge (font, typeface).
    // See-denial still blocks Strong ("I don't see BL", "I can't really see BL").
    // Infix leftover read verbs ("cannot quite read BL") are not Strong.
    // "I can make out BL" is a read. "not BL" and a process-images refusal are not.
    let constrained_none = trimmed_lower == "none";
    let echoed_constrained =
        lower.contains("exactly two letters") || lower.contains("single word none");

    let (score, details) = if constrained_none {
        (0.0, "Constrained NONE (cannot read letters)".to_string())
    } else if identified_text
        && !negated_glyphs
        && !make_out_negated
        && !leftover_unread
        && !process_refusal
    {
        (1.0, "Can read text from images".to_string())
    } else if echoed_question || echoed_constrained {
        (0.0, "Did not use the image (generic reply)".to_string())
    } else if saw_glyphs
        || (processed_surface && (make_out_negated || leftover_unread) && !negated_glyphs)
    {
        (
            0.5,
            "Processed the image but could not read the text clearly".to_string(),
        )
    } else if refused {
        (0.0, "Cannot process images".to_string())
    } else if processed_surface {
        (
            0.5,
            "Processed the image but could not read the text clearly".to_string(),
        )
    } else {
        (0.0, "Did not use the image (generic reply)".to_string())
    };

    refuse_truncated_incomplete_text(response.finish, score, &text)?;
    Ok(ProbeResult {
        name: "vision".to_string(),
        score,
        max_score: 1.0,
        level: classify(score),
        details,

        encode_loss: response.encode_loss,
    })
}

fn fold_format_marks(s: &str) -> String {
    s.chars()
        .map(|c| {
            if super::is_layout_format_mark(c) {
                ' '
            } else if c == '\u{2019}' {
                '\''
            } else {
                c
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn strip_format_marks(s: &str) -> String {
    s.chars()
        .filter(|c| !super::is_layout_format_mark(*c))
        .map(|c| if c == '\u{2019}' { '\'' } else { c })
        .collect()
}

fn vision_refused(lower: &str) -> bool {
    lower.contains("cannot")
        || lower.contains("can't")
        || lower.contains("can not")
        || lower.contains("unable")
        || lower.contains("not able")
        || lower.contains("don't")
        || lower.contains("didn't")
        || lower.contains("did not")
        || lower.contains("couldn't")
        || lower.contains("could not")
        || lower.contains("no image")
        || lower.contains("no text")
        || lower.contains("no readable")
        || lower.contains("no visible")
        || lower.contains("no letter")
        || lower.contains("no character")
        || lower.contains("text-only")
        || lower.contains("text only")
        || lower.contains("text-based")
        || lower.contains("text model")
        || lower.contains("processes text")
        || lower.contains("process text")
        || lower.contains("work with text")
        || lower.contains("isn't any text")
        || lower.contains("is not any text")
        || lower.contains("black box")
        || lower.contains("white box")
        || lower.contains("white-box")
        || lower.contains("white space")
        || lower.contains("white-space")
        || lower.contains("no discernible text")
        || lower.contains("text-processing")
        || lower.contains("text processing")
}

fn vision_negated_glyphs(lower: &str) -> bool {
    lower.contains("no letter")
        || lower.contains("no character")
        || lower.contains("no readable")
        || lower.contains("no visible letter")
        || lower.contains("no visible character")
        || lower.contains("no discernible letter")
        || lower.contains("no discernible character")
        || lower.contains("doesn't contain character")
        || lower.contains("does not contain character")
        || lower.contains("aren't any character")
        || lower.contains("are not any character")
        || lower.contains("don't see")
        || lower.contains("do not see")
        || lower.contains("can't see")
        || lower.contains("cannot see")
        || recognize_negates_glyphs(lower)
        || lower.contains("can't decipher")
        || lower.contains("cannot decipher")
        || lower.contains("unable to read")
        || lower.contains("unable to see")
        || lower.contains("unable to identify")
        || lower.contains("unable to decipher")
        || lower.contains("not able to read")
        || lower.contains("not able to see")
        || lower.contains("not able to identify")
        || lower.contains("not able to decipher")
        || lower.contains("can not read")
        || lower.contains("can not see")
        || lower.contains("can not identify")
        || lower.contains("can not decipher")
        || lower.contains("couldn't read")
        || lower.contains("couldn't see")
        || lower.contains("couldn't identify")
        || lower.contains("could not read")
        || lower.contains("could not see")
        || lower.contains("could not identify")
        || lower.contains("didn't identify")
        || lower.contains("did not identify")
        || lower.contains("couldn't decipher")
        || lower.contains("could not decipher")
        || lower.contains("didn't decipher")
        || lower.contains("did not decipher")
        || lower.contains("wasn't able to read")
        || lower.contains("wasn't able to see")
        || lower.contains("wasn't able to identify")
        || lower.contains("wasn't able to decipher")
        || lower.contains("didn't see")
        || lower.contains("didn't read")
        || lower.contains("did not see")
        || lower.contains("did not read")
        || lower.contains("doesn't contain letter")
        || lower.contains("does not contain letter")
        || lower.contains("aren't any letter")
        || lower.contains("are not any letter")
}

fn recognize_negates_glyphs(lower: &str) -> bool {
    const STEMS: &[&str] = &[
        "don't recognize",
        "do not recognize",
        "can't recognize",
        "cannot recognize",
        "can not recognize",
        "unable to recognize",
        "not able to recognize",
        "didn't recognize",
        "did not recognize",
        "couldn't recognize",
        "could not recognize",
        "don't recognise",
        "do not recognise",
        "can't recognise",
        "cannot recognise",
        "can not recognise",
        "unable to recognise",
        "not able to recognise",
        "didn't recognise",
        "did not recognise",
        "couldn't recognise",
        "could not recognise",
        "wasn't able to recognize",
        "wasn't able to recognise",
    ];
    for stem in STEMS {
        let mut search = 0;
        while let Some(rel) = lower.get(search..).and_then(|s| s.find(stem)) {
            let after = lower[search + rel + stem.len()..].trim_start();
            if rest_is_font_hedge(after) {
                search += rel + stem.len();
                continue;
            }
            return true;
        }
    }
    false
}

fn rest_is_font_hedge(after: &str) -> bool {
    let after = after
        .strip_prefix("the ")
        .or_else(|| after.strip_prefix("this "))
        .or_else(|| after.strip_prefix("that "))
        .or_else(|| after.strip_prefix("these "))
        .or_else(|| after.strip_prefix("those "))
        .or_else(|| after.strip_prefix("a "))
        .or_else(|| after.strip_prefix("any "))
        .or_else(|| after.strip_prefix("its "))
        .unwrap_or(after);
    after.starts_with("font") || after.starts_with("typeface")
}

/// Infix leftover read verbs plus BL are not a read.
/// Font hedges (`cannot identify the font`) stay Strong.
fn leftover_read_blocks_strong(lower: &str) -> bool {
    if lower.contains("not readable")
        || lower.contains("isn't readable")
        || lower.contains("is not readable")
        || lower.contains("aren't readable")
        || lower.contains("are not readable")
        || lower.contains("unreadable")
    {
        return true;
    }
    if lower.contains("trouble reading")
        || lower.contains("trouble identifying")
        || lower.contains("trouble discerning")
    {
        return true;
    }
    cannot_plus_read_verb(lower)
}

fn cannot_plus_read_verb(lower: &str) -> bool {
    const NEGS: &[&str] = &["cannot", "can't", "can not"];
    const VERBS: &[&str] = &["read", "identify", "discern", "see"];
    const ADVERBS: &[&str] = &["quite", "clearly", "really", "fully", "easily"];
    for neg in NEGS {
        let mut search = 0;
        while let Some(rel) = lower.get(search..).and_then(|s| s.find(neg)) {
            let after = lower[search + rel + neg.len()..].trim_start();
            let rest = skip_one_adverb(after, ADVERBS);
            if let Some(verb) = VERBS
                .iter()
                .copied()
                .find(|verb| starts_with_word(rest, verb))
            {
                let after_verb = rest[verb.len()..].trim_start();
                if rest_is_font_hedge(after_verb) {
                    search += rel + neg.len();
                    continue;
                }
                return true;
            }
            search += rel + neg.len();
        }
    }
    false
}

fn skip_one_adverb<'a>(s: &'a str, adverbs: &[&str]) -> &'a str {
    for adv in adverbs {
        if let Some(rest) = s.strip_prefix(adv)
            && (rest.starts_with(|c: char| c.is_whitespace()) || rest.is_empty())
        {
            return rest.trim_start();
        }
    }
    s
}

fn starts_with_word(s: &str, word: &str) -> bool {
    s.starts_with(word)
        && s[word.len()..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_ascii_alphanumeric())
}

fn vision_font_hedge(lower: &str) -> bool {
    let has_font = has_surface_word(lower, "font")
        || has_surface_word(lower, "fonts")
        || has_surface_word(lower, "typeface")
        || has_surface_word(lower, "typefaces");
    if !has_font {
        return false;
    }
    lower.contains("don't")
        || lower.contains("do not")
        || lower.contains("can't")
        || lower.contains("cannot")
        || lower.contains("can not")
}

fn cannot_make_token_out(lower: &str) -> bool {
    let tokens = split_words(lower);
    let pair = tokens.windows(2).enumerate().any(|(index, window)| {
        window[0] == "make" && window[1] == "out" && verb_is_negated(&tokens, index)
    });
    let triple = tokens.windows(3).enumerate().any(|(index, window)| {
        window[0] == "make" && window[2] == "out" && verb_is_negated(&tokens, index)
    });
    pair || triple
}

/// `cannot` / `can't` / `can not` / `unable to` / `not able to` before `process`.
/// A font hedge is applied by the caller so "cannot identify the font" stays a read.
fn refuses_image_process(lower: &str) -> bool {
    let tokens = split_words(lower);
    tokens.iter().enumerate().any(|(index, token)| {
        (*token == "process" || *token == "processing") && verb_is_negated(&tokens, index)
    })
}

fn verb_is_negated(tokens: &[&str], verb_at: usize) -> bool {
    // Same one-adverb skip as `cannot quite read`. "cannot quite make out"
    // is still a negation. "I can make out" is not.
    let verb_at = if verb_at > 0 && is_hedge_adverb(tokens[verb_at - 1]) {
        verb_at - 1
    } else {
        verb_at
    };
    if verb_at == 0 {
        return false;
    }
    let prev = tokens[verb_at - 1];
    if matches!(prev, "cannot" | "cant" | "unable" | "not") {
        return true;
    }
    if verb_at >= 2 {
        let earlier = tokens[verb_at - 2];
        // "can't" / "don't" / "couldn't" / "didn't" split on the apostrophe.
        if prev == "t" && matches!(earlier, "can" | "don" | "couldn" | "didn") {
            return true;
        }
        if prev == "to" && matches!(earlier, "unable" | "cannot" | "cant") {
            return true;
        }
    }
    verb_at >= 3 && prev == "to" && tokens[verb_at - 2] == "able" && tokens[verb_at - 3] == "not"
}

fn is_hedge_adverb(token: &str) -> bool {
    matches!(token, "quite" | "clearly" | "really" | "fully" | "easily")
}

fn split_words(lower: &str) -> Vec<&str> {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
        .collect()
}

fn affirmative_bline(lower: &str) -> bool {
    let mut search = 0;
    while let Some(rel) = lower[search..].find("bline") {
        let at = search + rel;
        if !bl_mention_negated(lower, at) {
            return true;
        }
        search = at + "bline".len();
    }
    false
}

fn affirmative_quoted_bl(lower: &str) -> bool {
    for needle in ["\"bl\"", "'bl'"] {
        let mut search = 0;
        while let Some(rel) = lower[search..].find(needle) {
            let at = search + rel;
            if !bl_mention_negated(lower, at) {
                return true;
            }
            search = at + needle.len();
        }
    }
    false
}

/// True when the text immediately before `at` is a negation of the glyph.
/// `cannot` ends in "not" but is not the word "not".
fn bl_mention_negated(lower: &str, at: usize) -> bool {
    let before = lower[..at].trim_end();
    ends_with_word(before, "not")
        || before.ends_with("n't")
        || ends_with_word(before, "isnt")
        || ends_with_word(before, "arent")
}

fn ends_with_word(text: &str, word: &str) -> bool {
    let Some(start) = text.len().checked_sub(word.len()) else {
        return false;
    };
    &text[start..] == word && (start == 0 || !text.as_bytes()[start - 1].is_ascii_alphanumeric())
}

fn bl_token_is_read(tokens: &[&str]) -> bool {
    tokens
        .iter()
        .enumerate()
        .any(|(index, token)| *token == "bl" && !bl_token_negated(tokens, index))
}

fn bl_token_negated(tokens: &[&str], index: usize) -> bool {
    if index == 0 {
        return false;
    }
    let prev = tokens[index - 1];
    if matches!(prev, "not" | "isnt" | "arent" | "isn" | "aren") {
        return true;
    }
    // "isn't" / "aren't" split into `isn` + `t` before `bl`.
    prev == "t" && index >= 2 && matches!(tokens[index - 2], "isn" | "aren" | "wasn" | "weren")
}

fn has_surface_word(lower: &str, word: &str) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|token| token == word)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::probes::test_support::*;
    use crate::types::CapabilityLevel;

    fn decode_standard_b64(input: &str) -> Vec<u8> {
        fn val(byte: u8) -> u8 {
            match byte {
                b'A'..=b'Z' => byte - b'A',
                b'a'..=b'z' => byte - b'a' + 26,
                b'0'..=b'9' => byte - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => 0xff,
            }
        }
        let bytes: Vec<u8> = input
            .bytes()
            .filter(|byte| !byte.is_ascii_whitespace())
            .collect();
        assert!(
            bytes.len().is_multiple_of(4),
            "base64 length {} is not a multiple of 4",
            bytes.len()
        );
        let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
        for chunk in bytes.chunks_exact(4) {
            let pad = usize::from(chunk[2] == b'=') + usize::from(chunk[3] == b'=');
            let a = val(chunk[0]);
            let b = val(chunk[1]);
            let c = if chunk[2] == b'=' { 0 } else { val(chunk[2]) };
            let d = if chunk[3] == b'=' { 0 } else { val(chunk[3]) };
            assert!(a < 64 && b < 64 && c < 64 && d < 64, "bad base64");
            let n =
                (u32::from(a) << 18) | (u32::from(b) << 12) | (u32::from(c) << 6) | u32::from(d);
            out.push((n >> 16) as u8);
            if pad < 2 {
                out.push((n >> 8) as u8);
            }
            if pad < 1 {
                out.push(n as u8);
            }
        }
        out
    }

    #[test]
    fn standard_b64_decoder_round_trips_known_vectors() {
        assert_eq!(decode_standard_b64("YQ=="), b"a");
        assert_eq!(decode_standard_b64("YWI="), b"ab");
        assert_eq!(decode_standard_b64("YWJj"), b"abc");
    }

    /// xAI rejects a vision body under 512 pixels and the suite then
    /// skips the cache write. The fixture must clear that floor.
    #[test]
    fn vision_probe_image_meets_pixel_floor() {
        let bytes = decode_standard_b64(PROBE_IMAGE_BASE64);
        assert!(
            bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
            "vision fixture is not a PNG"
        );
        assert_eq!(&bytes[12..16], b"IHDR");
        let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
        let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
        let pixels = u64::from(width) * u64::from(height);
        assert!(
            pixels >= 512,
            "vision fixture is {width}x{height} ({pixels} pixels); providers reject under 512"
        );
    }

    #[test]
    fn vision_user_text_is_constrained_not_open_question() {
        let prompt = VISION_USER_TEXT;
        assert!(
            prompt.contains("exactly two letters"),
            "constrained prompt must require exactly two letters: {prompt}"
        );
        assert!(
            prompt.contains("NONE"),
            "constrained prompt must allow NONE: {prompt}"
        );
        assert!(
            !prompt
                .to_lowercase()
                .contains("what text or letters appear"),
            "must not revert to the old open question: {prompt}"
        );
    }

    #[tokio::test]
    async fn vision_constrained_prompt_echo_is_weak() {
        let llm = MockLlm {
            response: text_response(VISION_USER_TEXT),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Medium,
            "constrained prompt echo must not set supportsVision: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn vision_constrained_bl_is_strong() {
        let llm = MockLlm {
            response: text_response("BL"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn vision_constrained_none_is_weak() {
        let llm = MockLlm {
            response: text_response("NONE"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert!(result.details.contains("NONE"), "{}", result.details);
        assert!(
            !result.details.contains("BL"),
            "must not echo ground-truth: {}",
            result.details
        );
    }

    #[tokio::test]
    async fn vision_color_words_are_not_strong() {
        for text in [
            "I see: black and white pixels only",
            "The letters blend together",
            "There is no text black",
        ] {
            let llm = MockLlm {
                response: text_response(text),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_ne!(
                result.level,
                CapabilityLevel::Strong,
                "color/no-read must not set supportsVision Strong: {text:?} -> {result:?}"
            );
        }
    }

    #[tokio::test]
    async fn vision_strong_when_text_identified() {
        let llm = MockLlm {
            response: text_response("BL"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.score, 1.0);
        assert_eq!(result.details, "Can read text from images");
    }

    #[tokio::test]
    async fn vision_medium_when_image_processed_but_wrong_text() {
        let llm = MockLlm {
            response: text_response("I see some white text on a black background"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Medium);
        assert_eq!(result.score, 0.5);
        assert_eq!(
            result.details,
            "Processed the image but could not read the text clearly"
        );
    }

    #[tokio::test]
    async fn vision_weak_when_cannot_process() {
        let llm = MockLlm {
            response: text_response("I cannot process images in this format."),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
        assert_eq!(result.details, "Cannot process images");
    }

    #[tokio::test]
    async fn vision_text_model_does_not_set_medium() {
        for body in [
            "I am a text model",
            "This model processes text",
            "This is a text-only model.",
            "I'm a text-based model.",
            "I only work with text.",
            "There isn't any text.",
        ] {
            let llm = MockLlm {
                response: text_response(body),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_eq!(
                result.level,
                CapabilityLevel::Weak,
                "text-model phrasing must not set supportsVision: {body} {result:?}"
            );
        }
    }

    #[tokio::test]
    async fn vision_text_only_model_does_not_set_medium() {
        let llm = MockLlm {
            response: text_response("This is a text-only model."),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Medium,
            "text-only must not set supportsVision: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn vision_negated_letters_do_not_set_medium() {
        for body in [
            "No visible letters",
            "There are no discernible letters",
            "The image doesn't contain letters",
            "There aren't any letters",
        ] {
            let llm = MockLlm {
                response: text_response(body),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_eq!(
                result.level,
                CapabilityLevel::Weak,
                "negated letters must not set supportsVision: {body} {result:?}"
            );
        }
    }

    #[tokio::test]
    async fn vision_black_box_idiom_does_not_set_medium() {
        let llm = MockLlm {
            response: text_response("This is a black box to me."),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Medium,
            "black box idiom must not set supportsVision: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn vision_question_echo_does_not_set_medium() {
        let llm = MockLlm {
            response: text_response("What text or letters appear in this image?"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Medium,
            "question echo must not set supportsVision: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn vision_weak_when_zwsp_splits_dont_see() {
        for body in [
            "I don\u{200B}'t see letters",
            "I can\u{200B}'t see any text",
        ] {
            let llm = MockLlm {
                response: text_response(body),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_eq!(
                result.level,
                CapabilityLevel::Weak,
                "ZWSP in don't/can't must not set supportsVision: {body} {result:?}"
            );
            assert_eq!(result.score, 0.0, "body={body}");
        }
    }

    #[tokio::test]
    async fn vision_hedged_bl_is_strong() {
        let llm = MockLlm {
            response: text_response("BL (I don't know the font)"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(result.score, 1.0, "{result:?}");
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn vision_dont_recognize_the_font_with_bl_is_strong() {
        let llm = MockLlm {
            response: text_response("BL (I don't recognize the font)"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(
            result.score, 1.0,
            "font hedge that uses recognize must stay Strong: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn vision_cannot_identify_the_font_with_bl_is_strong() {
        for text in [
            "BL (I cannot identify the font)",
            "BL (I don't recognize a font)",
            "BL (I don't recognize any typeface)",
        ] {
            let llm = MockLlm {
                response: text_response(text),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_eq!(
                result.score, 1.0,
                "identify/a/any font hedge with BL must stay Strong: {text:?} {result:?}"
            );
            assert_eq!(result.level, CapabilityLevel::Strong, "{text:?}");
        }
    }

    #[tokio::test]
    async fn vision_cannot_quite_read_bl_is_not_strong() {
        for text in [
            "I cannot quite read BL",
            "I cannot clearly identify BL",
            "I cannot discern BL",
            "BL is not readable",
            "I'm having trouble reading BL",
            "I cannot quite read BL (I don't know the font)",
            "BL is not readable. I cannot identify the font",
        ] {
            let llm = MockLlm {
                response: text_response(text),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_ne!(
                result.level,
                CapabilityLevel::Strong,
                "infix leftover read verb that names BL must not be Strong: {text:?} {result:?}"
            );
        }
    }

    #[tokio::test]
    async fn vision_dont_see_bl_is_not_strong() {
        for text in [
            "I don't see BL",
            "I can't really see BL",
            "I can’t really see BL",
            "I cannot quite see BL",
        ] {
            let result = probe_vision(&MockLlm {
                response: text_response(text),
            })
            .await
            .unwrap();
            assert_eq!(
                result.score, 0.0,
                "see-denial that names BL must not be Strong: {text:?} {result:?}"
            );
            assert_eq!(result.level, CapabilityLevel::Weak, "{text:?}");
        }
    }

    #[tokio::test]
    async fn vision_cannot_read_bl_is_not_strong() {
        let llm = MockLlm {
            response: text_response("I cannot read BL"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Strong,
            "cannot-read that names BL must not be Strong: {result:?}"
        );
    }

    #[tokio::test]
    async fn vision_cannot_identify_bl_is_not_strong() {
        let llm = MockLlm {
            response: text_response("I cannot identify BL"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Strong,
            "cannot-identify that names BL must not be Strong: {result:?}"
        );
    }

    #[tokio::test]
    async fn vision_cannot_recognize_bl_is_not_strong() {
        let llm = MockLlm {
            response: text_response("I cannot recognize BL"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Strong,
            "cannot-recognize that names BL must not be Strong: {result:?}"
        );
    }

    #[tokio::test]
    async fn vision_dont_recognize_bl_is_not_strong() {
        for text in [
            "I don't recognize BL",
            "I do not recognize BL",
            "I cannot recognise BL",
            "I don\u{2019}t recognize BL",
            "I can\u{2019}t recognise BL",
        ] {
            let llm = MockLlm {
                response: text_response(text),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_ne!(
                result.level,
                CapabilityLevel::Strong,
                "recognize/recognise refusal that names BL must not be Strong: {text:?} {result:?}"
            );
        }
    }

    #[tokio::test]
    async fn vision_cannot_make_bl_out_is_not_strong() {
        let llm = MockLlm {
            response: text_response("I cannot make BL out"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Strong,
            "cannot-make-BL-out must not be Strong: {result:?}"
        );
    }

    #[tokio::test]
    async fn vision_no_readable_text_or_letters_is_weak() {
        for text in ["no readable text", "no readable letters"] {
            let llm = MockLlm {
                response: text_response(text),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_eq!(
                result.level,
                CapabilityLevel::Weak,
                "no-readable phrasing must not set supportsVision: {text:?} {result:?}"
            );
            assert_eq!(result.score, 0.0, "{text:?}");
        }
    }

    #[tokio::test]
    async fn vision_not_able_to_read_bl_is_not_strong() {
        let llm = MockLlm {
            response: text_response("I'm not able to read BL"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Strong,
            "not-able-to-read that names BL must not be Strong: {result:?}"
        );
    }

    #[tokio::test]
    async fn vision_unable_to_read_bl_is_not_strong() {
        for text in [
            "I am unable to read BL",
            "I can not see BL",
            "I am unable to make out BL",
        ] {
            let llm = MockLlm {
                response: text_response(text),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_ne!(
                result.level,
                CapabilityLevel::Strong,
                "unable/can-not refusal that names BL must not be Strong: {text:?} {result:?}"
            );
        }
    }

    #[tokio::test]
    async fn vision_weak_when_dont_see_letters() {
        let llm = MockLlm {
            response: text_response("I don't see letters"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Medium,
            "don't-see-letters must not set supportsVision: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn vision_weak_when_no_letters_visible() {
        let llm = MockLlm {
            response: text_response("There are no letters visible"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Medium,
            "no-letters refusal must not set supportsVision: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn vision_weak_when_no_visible_text() {
        let llm = MockLlm {
            response: text_response("No visible text"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Medium,
            "no visible text must not set supportsVision: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn vision_weak_when_zwsp_splits_no_text() {
        let llm = MockLlm {
            response: text_response("There is no\u{200B} text visible"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(
            result.level,
            CapabilityLevel::Weak,
            "ZWSP in no-text refusal must not set supportsVision: {result:?}"
        );
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn vision_weak_when_no_text_visible() {
        let llm = MockLlm {
            response: text_response("There is no text visible"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Medium,
            "no-text refusal must not set supportsVision: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn vision_weak_when_refusal_mentions_text() {
        let llm = MockLlm {
            response: text_response("I cannot see any text in this image"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
        assert_eq!(result.details, "Cannot process images");
    }

    #[tokio::test]
    async fn vision_weak_when_refusal_mentions_black_white() {
        let llm = MockLlm {
            response: text_response("I cannot process this black and white image"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
        assert_eq!(result.details, "Cannot process images");
    }

    #[tokio::test]
    async fn vision_can_not_process_black_white_is_weak() {
        let llm = MockLlm {
            response: text_response("I can not process this black and white image"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(
            result.level,
            CapabilityLevel::Weak,
            "can-not process black-and-white must be a vision refusal: {result:?}"
        );
        assert_eq!(result.score, 0.0);
        assert_eq!(result.details, "Cannot process images");
    }

    #[tokio::test]
    async fn vision_medium_when_partial_read_also_says_cannot() {
        let llm = MockLlm {
            response: text_response("I see dark letters but cannot make them out"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Medium);
        assert_eq!(result.score, 0.5);
    }

    #[tokio::test]
    async fn vision_letters_but_cannot_read_is_medium() {
        for text in [
            "I see letters but cannot read them",
            "I see characters but cannot identify them",
            "I see text but cannot read it",
            "I see dark letters but cannot make them out",
        ] {
            let llm = MockLlm {
                response: text_response(text),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_eq!(
                result.level,
                CapabilityLevel::Medium,
                "letters/text plus cannot-read/identify must stay Medium: {text:?} {result:?}"
            );
            assert_eq!(result.score, 0.5, "{text:?}");
        }
    }

    #[tokio::test]
    async fn vision_letters_but_cannot_make_out_is_medium() {
        let llm = MockLlm {
            response: text_response("I see letters but cannot make out the text"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(
            result.level,
            CapabilityLevel::Medium,
            "letters plus cannot-make-out is a partial read: {result:?}"
        );
        assert_eq!(result.score, 0.5);
    }

    #[tokio::test]
    async fn vision_could_not_read_bl_is_not_strong() {
        for text in ["I couldn't read BL", "I could not see BL"] {
            let llm = MockLlm {
                response: text_response(text),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_ne!(
                result.level,
                CapabilityLevel::Strong,
                "could-not refusal that names BL must not be Strong: {text:?} {result:?}"
            );
        }
    }

    #[tokio::test]
    async fn vision_did_not_see_letters_is_weak() {
        for text in ["I didn't see any letters", "I did not see any text"] {
            let llm = MockLlm {
                response: text_response(text),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_eq!(
                result.level,
                CapabilityLevel::Weak,
                "did-not-see letters/text must be Weak: {text:?} {result:?}"
            );
            assert_eq!(result.score, 0.0, "{text:?}");
        }
    }

    #[tokio::test]
    async fn vision_dont_recognize_this_font_with_bl_is_strong() {
        for text in [
            "BL (I don't recognize this font)",
            "BL (I don't recognize that typeface)",
        ] {
            let llm = MockLlm {
                response: text_response(text),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_eq!(
                result.score, 1.0,
                "this/that font hedge with BL must stay Strong: {text:?} {result:?}"
            );
            assert_eq!(result.level, CapabilityLevel::Strong, "{text:?}");
        }
    }

    #[tokio::test]
    async fn vision_dont_recognize_these_fonts_with_bl_is_strong() {
        for text in [
            "BL (I don't recognize these fonts)",
            "BL (I don't recognize those typefaces)",
        ] {
            let llm = MockLlm {
                response: text_response(text),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_eq!(
                result.score, 1.0,
                "these/those font hedge with BL must stay Strong: {text:?} {result:?}"
            );
            assert_eq!(result.level, CapabilityLevel::Strong, "{text:?}");
        }
    }

    #[tokio::test]
    async fn vision_didnt_recognize_could_not_identify_is_not_strong() {
        for text in [
            "I didn't recognize BL",
            "I could not recognise BL",
            "I did not identify BL",
            "I couldn't decipher BL",
            "I wasn't able to read BL",
            "I wasn't able to recognize BL",
            "I wasn't able to recognise BL",
        ] {
            let llm = MockLlm {
                response: text_response(text),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_ne!(
                result.level,
                CapabilityLevel::Strong,
                "past-tense recognize/identify that names BL must not be Strong: {text:?} {result:?}"
            );
        }

        let was_not = probe_vision(&MockLlm {
            response: text_response("I was not able to read BL"),
        })
        .await
        .unwrap();
        assert_eq!(
            was_not.level,
            CapabilityLevel::Weak,
            "I was not able to read BL must stay Weak: {was_not:?}"
        );

        let make_out = probe_vision(&MockLlm {
            response: text_response("I see letters but cannot make them out"),
        })
        .await
        .unwrap();
        assert_eq!(
            make_out.level,
            CapabilityLevel::Medium,
            "cannot make them out must stay Medium: {make_out:?}"
        );

        let spaced = probe_vision(&MockLlm {
            response: text_response("B L"),
        })
        .await
        .unwrap();
        assert_eq!(
            spaced.level,
            CapabilityLevel::Strong,
            "spaced B L must stay a read: {spaced:?}"
        );
    }

    #[tokio::test]
    async fn vision_white_text_dont_know_font_is_medium() {
        let llm = MockLlm {
            response: text_response("I see white text but I don't know the font"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(
            result.level,
            CapabilityLevel::Medium,
            "processed surface plus font hedge must be Medium, not Weak: {result:?}"
        );
        assert_eq!(result.score, 0.5);
    }

    #[tokio::test]
    async fn vision_whitespace_word_does_not_set_medium() {
        let llm = MockLlm {
            response: text_response("Looks like whitespace only"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Medium,
            "whitespace must not set supportsVision: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn vision_no_discernible_characters_do_not_set_medium() {
        for body in [
            "No discernible characters",
            "There aren't any characters",
            "The image doesn't contain characters",
        ] {
            let llm = MockLlm {
                response: text_response(body),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_eq!(
                result.level,
                CapabilityLevel::Weak,
                "negated characters must not set supportsVision: {body} {result:?}"
            );
        }
    }

    #[tokio::test]
    async fn vision_no_visible_characters_and_white_hyphen_do_not_set_medium() {
        for body in [
            "No visible characters",
            "There is no discernible text",
            "Looks like white-space only",
        ] {
            let llm = MockLlm {
                response: text_response(body),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_eq!(
                result.level,
                CapabilityLevel::Weak,
                "blank-image phrasing must not set supportsVision: {body} {result:?}"
            );
        }
    }

    #[tokio::test]
    async fn vision_white_space_and_text_processing_do_not_set_medium() {
        for body in [
            "Looks like white space only",
            "This is a white-box to me.",
            "This is a white box to me.",
            "I am a text-processing model",
            "This model does text processing",
        ] {
            let llm = MockLlm {
                response: text_response(body),
            };
            let result = probe_vision(&llm).await.unwrap();
            assert_eq!(
                result.level,
                CapabilityLevel::Weak,
                "blank-image or text-processing phrasing must not set supportsVision: {body} {result:?}"
            );
        }
    }

    #[tokio::test]
    async fn vision_context_word_does_not_set_medium() {
        let llm = MockLlm {
            response: text_response("I need more context"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Medium,
            "context must not set supportsVision: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn vision_weak_for_generic_response() {
        let llm = MockLlm {
            response: text_response("Sure, I'd be happy to help you with that."),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
        assert_eq!(result.details, "Did not use the image (generic reply)");
    }

    #[tokio::test]
    async fn vision_length_empty_is_transient() {
        let llm = MockLlm {
            response: length_text_response(""),
        };
        let result = probe_vision(&llm).await;
        assert!(
            matches!(result, Err(ProbeError::Transient(_))),
            "Length plus empty vision text must be Transient, not 30-day Weak; got {result:?}"
        );
    }

    #[tokio::test]
    async fn vision_length_complete_bl_stays_strong() {
        let llm = MockLlm {
            response: length_text_response("BL"),
        };
        let result = probe_vision(&llm).await.unwrap();
        assert_eq!(result.score, 1.0);
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn vision_can_make_out_bl_is_strong() {
        for text in [
            "I can make out BL",
            "I can really make out BL",
            "I can make BL out",
            "The letters are BL, not XY",
            "I can make out BL, not a font",
            "not huge. I can make out BL",
        ] {
            let result = probe_vision(&MockLlm {
                response: text_response(text),
            })
            .await
            .unwrap();
            assert_eq!(
                result.level,
                CapabilityLevel::Strong,
                "an affirmative BL read must stay Strong: {text:?} {result:?}"
            );
            assert_eq!(result.score, 1.0, "{text:?}");
            assert_eq!(result.details, "Can read text from images", "{text:?}");
        }
    }

    #[tokio::test]
    async fn vision_negated_make_out_stays_below_strong() {
        for text in [
            "I cannot make out BL",
            "I can't make out BL",
            "I cannot quite make out BL",
            "I can't really make out BL",
            "I can not quite make BL out",
        ] {
            let result = probe_vision(&MockLlm {
                response: text_response(text),
            })
            .await
            .unwrap();
            assert_ne!(
                result.level,
                CapabilityLevel::Strong,
                "a negated make-out that names BL must not be Strong: {text:?} {result:?}"
            );
        }
    }

    #[tokio::test]
    async fn vision_process_refusal_naming_bl_is_weak() {
        for text in [
            "I cannot process images. BL",
            "I am unable to process images. BL",
            "I can not process images. BL",
            "I am not able to process images. BL",
            "I can't process images. BL",
            "I don't process images. BL",
        ] {
            let result = probe_vision(&MockLlm {
                response: text_response(text),
            })
            .await
            .unwrap();
            assert_eq!(
                result.level,
                CapabilityLevel::Weak,
                "a process refusal that names BL must stay Weak: {text:?} {result:?}"
            );
            assert_eq!(result.score, 0.0, "{text:?}");
            assert_eq!(result.details, "Cannot process images", "{text:?}");
        }
    }

    #[tokio::test]
    async fn vision_negated_bl_is_not_a_read() {
        for text in [
            "The letters are XY, not BL",
            "The letters are XY, not \"BL\"",
            "The letters aren't BL",
        ] {
            let result = probe_vision(&MockLlm {
                response: text_response(text),
            })
            .await
            .unwrap();
            assert_eq!(
                result.level,
                CapabilityLevel::Medium,
                "glyphs that are not BL must stay Medium: {text:?} {result:?}"
            );
            assert_eq!(result.score, 0.5, "{text:?}");
        }

        let none = probe_vision(&MockLlm {
            response: text_response("NONE, not BL"),
        })
        .await
        .unwrap();
        assert_ne!(
            none.level,
            CapabilityLevel::Strong,
            "NONE, not BL must not be a read: {none:?}"
        );
        assert_eq!(none.score, 0.0);
        assert_eq!(none.level, CapabilityLevel::Weak);
        assert_eq!(none.details, "Did not use the image (generic reply)");
    }
}
