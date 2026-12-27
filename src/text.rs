//! Host-facing text helpers used by the OpenAI-compat adapter.

/// Remove case-insensitive `<think>` / `</think>` blocks, including an
/// unclosed open tag (drop through end of string).
///
/// Hosts that implement [`crate::ProbeClient`] around their own HTTP
/// client should run this on collected assistant text before grading.
/// Typed `thinking` / `reasoning` parts are already dropped; this
/// strips the inline tag form so chain-of-thought is not scored as
/// the answer. The stream fold path must keep the same strip.
#[cfg_attr(not(feature = "runtime"), allow(dead_code))]
#[must_use]
pub fn strip_think_blocks(input: &str) -> String {
    const OPEN: &str = "<think>";
    const CLOSE: &str = "</think>";
    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        let Some(open_at) = lower.get(i..).and_then(|rest| rest.find(OPEN)) else {
            out.push_str(&input[i..]);
            break;
        };
        let open_at = i + open_at;
        out.push_str(&input[i..open_at]);
        let after_open = open_at + OPEN.len();
        match lower.get(after_open..).and_then(|rest| rest.find(CLOSE)) {
            Some(rel) => i = after_open + rel + CLOSE.len(),
            None => break,
        }
    }
    out
}

/// `Some` when `value` contains a newline, NUL, other control character,
/// or a Unicode line separator (`U+2028`, `U+2029`).
///
/// Model ids and provider labels are printed into cache-list rows and
/// Aider YAML. A line break splits those records. `U+2028` and `U+2029`
/// are not `char::is_control`.
#[must_use]
pub fn control_character_message(field: &str, value: &str) -> Option<String> {
    value
        .chars()
        .find(|c| c.is_control() || *c == '\u{2028}' || *c == '\u{2029}')
        .map(|_| format!("{field} must not contain a control character or line separator"))
}

/// Copy `value`, replacing each control character and each Unicode line
/// separator (`U+2028`, `U+2029`) with `?`.
///
/// Cache list, the multi-id `--model` error, and matrix JSON print model
/// ids and provider labels. A raw line break splits those records.
/// `U+2028` and `U+2029` are not `char::is_control`.
#[must_use]
pub fn replace_control_characters(value: &str) -> String {
    value
        .chars()
        .map(|c| {
            if c.is_control() || c == '\u{2028}' || c == '\u{2029}' {
                '?'
            } else {
                c
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{control_character_message, replace_control_characters, strip_think_blocks};

    #[test]
    fn strip_think_blocks_closed_pair() {
        assert_eq!(
            strip_think_blocks("<think>hidden chain</think>Paris"),
            "Paris"
        );
    }

    #[test]
    fn strip_think_blocks_unclosed_drops_through_end() {
        assert_eq!(strip_think_blocks("<think>partial"), "");
        assert_eq!(strip_think_blocks("keep<think>partial"), "keep");
    }

    #[test]
    fn strip_think_blocks_is_case_insensitive() {
        assert_eq!(strip_think_blocks("<THINK>hid</THINK>ok"), "ok");
        assert_eq!(strip_think_blocks("<Think>hid</think>ok"), "ok");
    }

    #[test]
    fn strip_think_blocks_multiple_and_plain() {
        assert_eq!(
            strip_think_blocks("<think>a</think>X<think>b</think>Y"),
            "XY"
        );
        assert_eq!(
            strip_think_blocks("Hello <think>hid</think>world"),
            "Hello world"
        );
        assert_eq!(strip_think_blocks("no tags"), "no tags");
        assert_eq!(strip_think_blocks(""), "");
    }

    #[test]
    fn control_character_message_rejects_newline_and_nul() {
        assert_eq!(control_character_message("model", "llama3.2:3b"), None);
        assert_eq!(
            control_character_message("model", "llama\n3"),
            Some("model must not contain a control character or line separator".to_owned())
        );
        assert_eq!(
            control_character_message("provider", "ollama\0"),
            Some("provider must not contain a control character or line separator".to_owned())
        );
        assert_eq!(
            control_character_message("model", "llama\u{2028}3"),
            Some("model must not contain a control character or line separator".to_owned())
        );
        assert_eq!(
            control_character_message("provider", "ollama\u{2029}x"),
            Some("provider must not contain a control character or line separator".to_owned())
        );
        assert_eq!(control_character_message("model", "  gpt-4o  "), None);
    }

    #[test]
    fn replace_control_characters_marks_line_breaks_and_keeps_plain_text() {
        assert_eq!(replace_control_characters("llama3.2:3b"), "llama3.2:3b");
        assert_eq!(replace_control_characters("llama\n3"), "llama?3");
        assert_eq!(replace_control_characters("ol\0lama"), "ol?lama");
        assert_eq!(replace_control_characters("\u{2028}"), "?");
        assert_eq!(replace_control_characters("a\u{2029}b"), "a?b");
        assert!(!replace_control_characters("\n").contains('\n'));
        assert!(!replace_control_characters("\u{2028}").contains('\u{2028}'));
        assert!(!replace_control_characters("\u{2029}").contains('\u{2029}'));
    }
}
