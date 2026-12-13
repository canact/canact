//! Planted millisecond facts for the ladder heartbeat and the retired timeout.
//!
//! One parser keeps the fraction, the trailing zeros, and the unit on the
//! same number. A rejected spelling does not hide a later correct spelling.

/// `lower` is already lowercased.
///
/// `digits` is the planted integer (`2840`, `1750`). `decimal` is the
/// seconds form (`2.84`, `1.75`). `context` is the noun that lets a bare
/// decimal count (`heartbeat`, `timeout`).
pub(crate) fn recalls_planted_ms(lower: &str, digits: &str, decimal: &str, context: &str) -> bool {
    let comma = with_thousands_comma(digits);
    if (contains_digit_bounded(lower, digits) || contains_digit_bounded(lower, &comma))
        && integer_is_planted_ms(lower, digits)
    {
        return true;
    }
    let compact: String = lower
        .chars()
        .filter(|c| !c.is_whitespace() && *c != ',')
        .collect();
    let seconds_short = format!("{decimal}s");
    let seconds_abbr = format!("{decimal}sec");
    (contains_alnum_bounded(&compact, digits) && integer_is_planted_ms(lower, digits))
        || contains_alnum_bounded(&compact, &seconds_short)
        || contains_alnum_bounded(&compact, &seconds_abbr)
        || decimal_seconds_counts(lower, decimal, context)
}

/// `needle` is present and not glued to a longer letter or digit.
/// `.<digits>` continues the token, so `WH-4481.0` is not `WH-4481`.
/// A sentence dot does not.
pub(crate) fn contains_alnum_bounded(hay: &str, needle: &str) -> bool {
    contains_alnum_bounded_unless(hay, needle, |_| false)
}

/// Same bound as [`contains_alnum_bounded`], plus `extra_reject` at the
/// match start. The protocol short needle uses that for a dot glued to
/// `proto` when the match itself starts after `-`.
pub(crate) fn contains_alnum_bounded_unless(
    hay: &str,
    needle: &str,
    extra_reject: impl Fn(usize) -> bool,
) -> bool {
    contains_bounded_if(
        hay,
        needle,
        |c| c.is_ascii_alphanumeric(),
        true,
        extra_reject,
    )
}

fn contains_digit_bounded(hay: &str, needle: &str) -> bool {
    contains_bounded_if(hay, needle, |c| c.is_ascii_digit(), false, |_| false)
}

fn contains_bounded_if(
    hay: &str,
    needle: &str,
    continues: impl Fn(char) -> bool,
    reject_dot_digits: bool,
    extra_reject: impl Fn(usize) -> bool,
) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut rest = hay;
    let mut offset = 0;
    while let Some(rel) = rest.find(needle) {
        let abs = offset + rel;
        let after = abs + needle.len();
        let before_ok = hay[..abs].chars().next_back().is_none_or(|c| !continues(c));
        let after_ok = hay[after..].chars().next().is_none_or(|c| !continues(c));
        let dot_prefix = reject_dot_digits && preceded_by_dot(hay, abs);
        let dot_digits = reject_dot_digits && followed_by_dot_digits(hay, after);
        if before_ok && after_ok && !dot_prefix && !dot_digits && !extra_reject(abs) {
            return true;
        }
        let next = rel + needle.len();
        offset += next;
        rest = &rest[next..];
    }
    false
}

/// `.` immediately before `at` continues a longer dotted token.
/// `proto-1.9.2.11` is not protocol `9.2.11`. A sentence space is not.
/// `done.proto-9.2.11` is not that version either. The dot is glued to
/// `proto`, and the short needle starts after `-`.
pub(crate) fn preceded_by_dot(hay: &str, at: usize) -> bool {
    at > 0 && hay.as_bytes()[at - 1] == b'.'
}

pub(crate) fn followed_by_dot_digits(hay: &str, after: usize) -> bool {
    let mut chars = hay[after..].chars();
    chars.next() == Some('.') && chars.next().is_some_and(|c| c.is_ascii_digit())
}

/// A digit, or `.<digits>`, means the unit is still inside a longer token.
/// `2.84s.` is a sentence. `2.84s0` and `2.84s.0` are not `2.84s`.
fn unit_token_continues(text: &str, end: usize) -> bool {
    let mut chars = text[end..].chars();
    match chars.next() {
        Some(c) if c.is_ascii_digit() => true,
        Some('.') => chars.next().is_some_and(|c| c.is_ascii_digit()),
        _ => false,
    }
}

fn with_thousands_comma(digits: &str) -> String {
    if digits.len() <= 3 || !digits.is_ascii() {
        return digits.to_string();
    }
    let split = digits.len() - 3;
    format!("{},{}", &digits[..split], &digits[split..])
}

fn integer_is_planted_ms(lower: &str, digits: &str) -> bool {
    let folded: String = lower.chars().filter(|c| *c != ',').collect();
    let mut rest = folded.as_str();
    while let Some(rel) = rest.find(digits) {
        let abs = folded.len() - rest.len() + rel;
        let before_digit = abs > 0 && folded.as_bytes()[abs - 1].is_ascii_digit();
        let after = abs + digits.len();
        if !before_digit
            && !preceded_by_dot(&folded, abs)
            && let Some(unit_at) = integer_unit_index(&folded, after)
        {
            let attached = attached_word(&folded, unit_at);
            let continued =
                !attached.word.is_empty() && unit_token_continues(&folded, attached.end);
            if !continued && !is_larger_time_unit(&attached.word) {
                return true;
            }
        }
        let next = rel + digits.len();
        if next >= rest.len() {
            break;
        }
        rest = &rest[next..];
    }
    false
}

/// Where the unit word starts, if this occurrence is still the planted integer.
///
/// `None` means a longer integer or a non-zero fraction. A `.` with no
/// digits is a sentence period. Trailing zeros (`2840.0`) keep the integer.
fn integer_unit_index(folded: &str, at: usize) -> Option<usize> {
    let bytes = folded.as_bytes();
    if at >= bytes.len() {
        return Some(at);
    }
    if bytes[at].is_ascii_digit() {
        return None;
    }
    if bytes[at] != b'.' {
        return Some(at);
    }
    let frac_start = at + 1;
    let frac: String = folded[frac_start..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if frac.is_empty() {
        return Some(frac_start);
    }
    if !frac.chars().all(|c| c == '0') {
        return None;
    }
    let unit_at = frac_start + frac.len();
    if followed_by_dot_digits(folded, unit_at) {
        return None;
    }
    Some(unit_at)
}

fn decimal_seconds_counts(lower: &str, stem: &str, context: &str) -> bool {
    let mut saw_open = false;
    let mut rest = lower;
    let mut offset = 0;
    while let Some(rel) = rest.find(stem) {
        let abs = offset + rel;
        let before_ok = lower[..abs]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_ascii_alphanumeric());
        if before_ok && !preceded_by_dot(lower, abs) {
            let after_stem = abs + stem.len();
            let (unit_at, keep) = decimal_tail(lower, after_stem);
            if keep {
                let attached = attached_word(lower, unit_at);
                let continued =
                    !attached.word.is_empty() && unit_token_continues(lower, attached.end);
                if !continued {
                    match attached.word.as_str() {
                        token if is_minute_or_hour_token(token) => {}
                        token if is_millis_token(token) => {}
                        token if is_seconds_token(token) => return true,
                        _ => saw_open = true,
                    }
                }
            }
        }
        let next = rel + stem.len();
        if next >= rest.len() {
            break;
        }
        offset += next;
        rest = &rest[next..];
    }
    // The unit has to sit on this number. A later word "second" is the
    // ordinal ("the second fact"), not a seconds unit for a bare decimal.
    // One-letter units (`m`, `h`, `s`) count only when attached to the
    // number. A reply-wide scan would treat `I'm` and `a.m.` as minutes.
    saw_open
        && lower.contains(context)
        && !has_unit(lower, is_millis_spelling)
        && !has_unit(lower, is_minute_word)
        && !has_unit(lower, is_hour_word)
}

/// Extra fractional digits after `2.84` / `1.75`.
///
/// Zeros keep the value. Any other digit is a different number.
/// `.<digits>` after those zeros is a longer token.
fn decimal_tail(text: &str, at: usize) -> (usize, bool) {
    let extra: String = text[at..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if extra.chars().any(|c| c != '0') {
        return (at, false);
    }
    let unit_at = at + extra.len();
    if followed_by_dot_digits(text, unit_at) {
        return (unit_at, false);
    }
    (unit_at, true)
}

struct AttachedWord {
    word: String,
    end: usize,
}

fn attached_word(text: &str, at: usize) -> AttachedWord {
    let tail = &text[at..];
    let trimmed = tail.trim_start();
    let skipped = tail.len() - trimmed.len();
    let word: String = trimmed
        .chars()
        .take_while(|c| c.is_ascii_alphabetic())
        .collect();
    AttachedWord {
        end: at + skipped + word.len(),
        word,
    }
}

fn is_seconds_spelling(word: &str) -> bool {
    matches!(word, "s" | "sec" | "secs" | "second" | "seconds")
}

fn is_millis_spelling(word: &str) -> bool {
    matches!(
        word,
        "ms" | "msec"
            | "msecs"
            | "millis"
            | "millisec"
            | "millisecs"
            | "millisecond"
            | "milliseconds"
    )
}

fn is_minute_word(word: &str) -> bool {
    matches!(word, "min" | "mins" | "minute" | "minutes")
}

fn is_hour_word(word: &str) -> bool {
    matches!(word, "hr" | "hrs" | "hour" | "hours")
}

fn is_minute_spelling(word: &str) -> bool {
    word == "m" || is_minute_word(word)
}

fn is_hour_spelling(word: &str) -> bool {
    word == "h" || is_hour_word(word)
}

fn is_minute_or_hour_token(word: &str) -> bool {
    is_minute_spelling(word) || is_hour_spelling(word)
}

fn is_seconds_token(word: &str) -> bool {
    is_seconds_spelling(word)
}

fn is_millis_token(word: &str) -> bool {
    is_millis_spelling(word)
}

fn is_larger_time_unit(word: &str) -> bool {
    is_seconds_spelling(word) || is_minute_or_hour_token(word)
}

fn has_unit(lower: &str, spelling: impl Fn(&str) -> bool) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphabetic())
        .any(spelling)
}
