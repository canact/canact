//! Individual capability probes.
//!
//! Each probe sends a single lightweight request to the LLM and scores the
//! response along one capability dimension.

mod code_syntax;
mod context_faithfulness;
mod context_ladder;
mod edit_format;
mod fact_number;
mod json_output;
mod max_output_tokens;
mod max_tokens_compliance;
mod multi_turn_memory;
mod multi_turn_task_sequencing;
mod one_shot_tool_plan;
mod parallel_tool_scale;
mod streaming_tool_calls;
mod system_message_adherence;
mod token_efficiency;
mod tool_calling;
mod vision;
mod xml_fallback;

#[cfg_attr(not(test), allow(unused_imports))]
pub use code_syntax::probe_code_syntax;
#[allow(unused_imports)] // standalone probe retired; tests keep the module
pub use context_faithfulness::probe_context_faithfulness;
pub use context_ladder::{ContextLadder, faithfulness_from_ladder, planned_context_rungs};
#[cfg_attr(not(test), allow(unused_imports))]
pub use edit_format::{probe_search_replace, probe_unified_diff};
#[cfg_attr(not(test), allow(unused_imports))]
pub use json_output::{probe_instruction_following, probe_json_output};
pub use max_output_tokens::{OVERSIZE_MAX_TOKENS, parse_max_output_cap};
#[cfg_attr(not(test), allow(unused_imports))]
pub use max_tokens_compliance::probe_max_tokens_compliance;
#[cfg_attr(not(test), allow(unused_imports))]
pub use multi_turn_memory::probe_multi_turn_memory;
#[cfg_attr(not(test), allow(unused_imports))]
pub use multi_turn_task_sequencing::probe_multi_turn_task_sequencing;
#[allow(unused_imports)] // serde/cache field stays; runner never calls this probe
pub use one_shot_tool_plan::probe_one_shot_tool_plan;
#[cfg_attr(not(test), allow(unused_imports))]
pub use parallel_tool_scale::probe_parallel_tool_scale;
#[cfg_attr(not(test), allow(unused_imports))]
pub use system_message_adherence::probe_system_message_adherence;
#[cfg_attr(not(test), allow(unused_imports))]
pub use token_efficiency::probe_token_efficiency;
#[cfg_attr(not(test), allow(unused_imports))]
pub use tool_calling::{
    probe_complex_tool_calling, probe_nested_arguments, probe_tool_calling, probe_tool_restraint,
    probe_tool_selection,
};
#[cfg_attr(not(test), allow(unused_imports))]
pub use vision::probe_vision;
#[cfg_attr(not(test), allow(unused_imports))]
pub use xml_fallback::probe_xml_tool_calling;

pub(crate) use code_syntax::probe_code_syntax_opts;
pub(crate) use context_ladder::probe_effective_context_tokens_opts;
pub(crate) use edit_format::{probe_search_replace_opts, probe_unified_diff_opts};
pub(crate) use json_output::{probe_instruction_following_opts, probe_json_output_opts};
pub(crate) use max_output_tokens::probe_max_output_tokens_opts;
pub(crate) use max_tokens_compliance::probe_max_tokens_compliance_opts;
pub(crate) use multi_turn_memory::probe_multi_turn_memory_opts;
pub(crate) use multi_turn_task_sequencing::probe_multi_turn_task_sequencing_opts;
pub(crate) use parallel_tool_scale::{
    probe_parallel_tool_scale_opts, probe_parallel_tool_scale_with_opts,
};
pub(crate) use streaming_tool_calls::probe_streaming_tool_calls_opts;
pub(crate) use system_message_adherence::probe_system_message_adherence_opts;
pub(crate) use token_efficiency::probe_token_efficiency_opts;
pub(crate) use tool_calling::{
    probe_complex_tool_calling_opts, probe_nested_arguments_opts, probe_tool_calling_opts,
    probe_tool_restraint_opts, probe_tool_restraint_with_opts, probe_tool_selection_opts,
    probe_tool_selection_with_opts,
};
pub(crate) use vision::probe_vision_opts;
pub(crate) use xml_fallback::probe_xml_tool_calling_opts;

use crate::client::{
    ProbeContent, ProbeFinish, ProbeMessage, ProbePromptCache, ProbeRequest, ProbeResponse,
    ProbeRole, ProbeTool, ProbeToolCall,
};
use crate::error::ProbeError;

pub(crate) fn user_text(text: impl Into<String>) -> ProbeMessage {
    ProbeMessage {
        role: ProbeRole::User,
        content: ProbeContent::Text(text.into()),
        tool_calls: None,
        tool_call_id: None,
        cache_breakpoint: false,
    }
}

pub(crate) fn system_text(text: impl Into<String>) -> ProbeMessage {
    ProbeMessage {
        role: ProbeRole::System,
        content: ProbeContent::Text(text.into()),
        tool_calls: None,
        tool_call_id: None,
        cache_breakpoint: false,
    }
}

pub(crate) fn assistant_text(text: impl Into<String>) -> ProbeMessage {
    ProbeMessage {
        role: ProbeRole::Assistant,
        content: ProbeContent::Text(text.into()),
        tool_calls: None,
        tool_call_id: None,
        cache_breakpoint: false,
    }
}

pub(crate) fn assistant_tool_calls(
    text: impl Into<String>,
    tool_calls: Vec<ProbeToolCall>,
) -> ProbeMessage {
    ProbeMessage {
        role: ProbeRole::Assistant,
        content: ProbeContent::Text(text.into()),
        tool_calls: Some(tool_calls),
        tool_call_id: None,
        cache_breakpoint: false,
    }
}

pub(crate) fn tool_result(
    tool_call_id: impl Into<String>,
    text: impl Into<String>,
) -> ProbeMessage {
    ProbeMessage {
        role: ProbeRole::Tool,
        content: ProbeContent::Text(text.into()),
        tool_calls: None,
        tool_call_id: Some(tool_call_id.into()),
        cache_breakpoint: false,
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ProbeCallOpts<'a> {
    pub cache: Option<&'a ProbePromptCache>,
}

pub(crate) fn probe_request(
    messages: Vec<ProbeMessage>,
    tools: Vec<ProbeTool>,
    model: impl Into<String>,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    cache: Option<&ProbePromptCache>,
) -> ProbeRequest {
    ProbeRequest {
        messages,
        tools,
        model: model.into(),
        temperature,
        max_tokens,
        cache: cache.cloned(),
    }
}

/// Try to isolate a JSON value from text that may be wrapped in markdown
/// fences or surrounded by prose. An array is kept only when it wraps
/// the object (`[{...}]`), not when citation `[1]` precedes an object.
pub(crate) fn extract_json_from_text(text: &str) -> &str {
    let trimmed = text.trim();

    if let Some(body) = fenced_json_body(trimmed) {
        return body;
    }

    let object = match (trimmed.find('{'), trimmed.rfind('}')) {
        (Some(start), Some(end)) if end > start => Some((start, end)),
        _ => None,
    };
    let array = match (trimmed.find('['), trimmed.rfind(']')) {
        (Some(start), Some(end)) if end > start => Some((start, end)),
        _ => None,
    };
    match (object, array) {
        (Some((os, oe)), Some((as_, ae))) if as_ < os && ae >= oe => {
            return &trimmed[as_..=ae];
        }
        (Some((start, end)), _) => return &trimmed[start..=end],
        (None, Some((start, end))) => return &trimmed[start..=end],
        _ => {}
    }

    trimmed
}

fn fenced_json_body(trimmed: &str) -> Option<&str> {
    let start = trimmed.find("```")?;
    let after = &trimmed[start + 3..];
    let (inner, _) = after.split_once("```")?;
    let inner = inner.trim_start_matches('\r');
    let body = if let Some((first, rest)) = inner.split_once('\n') {
        let tag = first.trim().trim_end_matches('\r');
        if is_fence_language_tag(tag) {
            rest
        } else {
            inner
        }
    } else {
        inner
    };
    let body = body.trim();
    if body.starts_with('{') || body.starts_with('[') {
        Some(body)
    } else {
        None
    }
}

fn is_fence_language_tag(tag: &str) -> bool {
    !tag.is_empty()
        && tag
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '_'))
}

/// Prefix that never splits a UTF-8 code point.
pub(crate) fn utf8_prefix(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Marks that are not letters.
/// U+200B ZERO WIDTH SPACE, U+200C ZWNJ, U+200D ZWJ,
/// U+2060 WORD JOINER, U+FEFF BOM, U+00AD SOFT HYPHEN.
pub(crate) const FORMAT_MARKS: [char; 6] = [
    '\u{200B}', '\u{200C}', '\u{200D}', '\u{2060}', '\u{FEFF}', '\u{00AD}',
];

pub(crate) fn is_format_mark(c: char) -> bool {
    FORMAT_MARKS.contains(&c)
}

/// The five marks vision, memory, XML, unified diff, and
/// `has_visible_arg_text` already drop. Not a second character list.
/// `FORMAT_MARKS[5]` is U+00AD, so the soft-hyphen escape is written
/// only in `FORMAT_MARKS`.
pub(crate) fn is_layout_format_mark(c: char) -> bool {
    is_format_mark(c) && c != FORMAT_MARKS[5]
}

/// True when `s` has a character that is not whitespace or a format/ZWSP mark.
pub(crate) fn has_visible_arg_text(s: &str) -> bool {
    s.chars()
        .any(|c| !c.is_whitespace() && !is_layout_format_mark(c))
}

/// True when `key` is a string with at least one non-whitespace character.
pub(crate) fn nonempty_string_arg(
    args: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> bool {
    args.get(key)
        .and_then(|v| v.as_str())
        .is_some_and(has_visible_arg_text)
}

/// True when any of `keys` is a nonempty string (old_text / old_string aliases).
pub(crate) fn nonempty_string_arg_any(
    args: &serde_json::Map<String, serde_json::Value>,
    keys: &[&str],
) -> bool {
    keys.iter().any(|key| nonempty_string_arg(args, key))
}

pub(crate) fn tool(name: &str, description: &str, parameters: serde_json::Value) -> ProbeTool {
    ProbeTool {
        name: name.to_string(),
        description: description.to_string(),
        parameters,
    }
}

pub(crate) fn safety_stop_message(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return "provider safety stop".to_string();
    }
    const MAX_CHARS: usize = 240;
    let mut short = String::new();
    let mut extra = false;
    for (i, ch) in trimmed.chars().enumerate() {
        if i == MAX_CHARS {
            extra = true;
            break;
        }
        if ch.is_control() || ch == '\u{2028}' || ch == '\u{2029}' {
            if !short.ends_with(' ') {
                short.push(' ');
            }
            continue;
        }
        short.push(ch);
    }
    if extra {
        short.push_str("...");
    }
    format!("provider safety stop: {short}")
}

pub(crate) fn safety_stop_error(text: &str) -> ProbeError {
    ProbeError::Transient(safety_stop_message(text))
}

/// Length with no tool call is a short budget, not a 30-day Weak card.
/// A safety stop is not a measurement. A malformed finish with no call
/// is a completed tool failure, classified later by [`crate::resolve_probe`].
pub fn refuse_truncated_tool_call(resp: &ProbeResponse) -> Result<(), ProbeError> {
    if resp.finish == ProbeFinish::Safety {
        return Err(safety_stop_error(&resp.text));
    }
    if resp.finish == ProbeFinish::Malformed && resp.tool_calls.is_empty() {
        return Err(ProbeError::Llm("malformed_function_call".into()));
    }
    if resp.finish == ProbeFinish::Length && resp.tool_calls.is_empty() {
        Err(ProbeError::Transient(
            "response truncated before a tool call".into(),
        ))
    } else {
        Ok(())
    }
}

/// Length or a safety stop below a finished call is not a 30-day score.
pub fn refuse_truncated_incomplete(finish: ProbeFinish, score: f32) -> Result<(), ProbeError> {
    refuse_truncated_incomplete_text(finish, score, "")
}

/// Same check as [`refuse_truncated_incomplete`], keeping a refusal explanation.
pub fn refuse_truncated_incomplete_text(
    finish: ProbeFinish,
    score: f32,
    text: &str,
) -> Result<(), ProbeError> {
    if finish == ProbeFinish::Safety {
        return Err(safety_stop_error(text));
    }
    if finish == ProbeFinish::Length && score < 1.0 {
        Err(ProbeError::Transient(
            "response truncated before a complete tool call".into(),
        ))
    } else {
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::collections::VecDeque;
    use std::future::Future;
    use std::sync::Mutex;

    use crate::client::{
        ProbeClient, ProbeContent, ProbeContentPart, ProbeFinish, ProbeRequest, ProbeResponse,
        ProbeRole, ProbeStreamChunk, ProbeToolCall,
    };
    use crate::error::ProbeError;
    use futures::Stream;

    pub(crate) struct MockLlm {
        pub(crate) response: ProbeResponse,
    }

    impl ProbeClient for MockLlm {
        fn chat(
            &self,
            _req: ProbeRequest,
        ) -> impl Future<Output = Result<ProbeResponse, ProbeError>> + Send {
            let resp = self.response.clone();
            async move { Ok(resp) }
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
    }

    pub(crate) struct SequentialMock {
        responses: Mutex<VecDeque<ProbeResponse>>,
    }

    impl SequentialMock {
        pub(crate) fn new(responses: Vec<ProbeResponse>) -> Self {
            Self {
                responses: Mutex::new(VecDeque::from(responses)),
            }
        }
    }

    impl ProbeClient for SequentialMock {
        fn chat(
            &self,
            _req: ProbeRequest,
        ) -> impl Future<Output = Result<ProbeResponse, ProbeError>> + Send {
            let next = self
                .responses
                .lock()
                .expect("sequential mock lock")
                .pop_front()
                .unwrap_or_else(|| text_response("done"));
            async move { Ok(next) }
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
    }

    pub(crate) fn tool_call_response() -> ProbeResponse {
        ProbeResponse {
            text: String::new(),
            tool_calls: vec![ProbeToolCall {
                id: "call_1".into(),
                name: "read_file".into(),
                arguments: serde_json::json!({"path": "/tmp/test.txt"})
                    .as_object()
                    .unwrap()
                    .clone(),
            }],
            finish: ProbeFinish::ToolCalls,
            usage: None,
            encode_loss: Vec::new(),
        }
    }

    pub(crate) fn text_response(text: &str) -> ProbeResponse {
        ProbeResponse {
            text: text.to_string(),
            tool_calls: Vec::new(),
            finish: ProbeFinish::Stop,
            usage: None,
            encode_loss: Vec::new(),
        }
    }

    pub(crate) fn length_text_response(text: &str) -> ProbeResponse {
        ProbeResponse {
            text: text.to_string(),
            tool_calls: Vec::new(),
            finish: ProbeFinish::Length,
            usage: None,
            encode_loss: Vec::new(),
        }
    }

    pub(crate) fn multi_tool_call_response(calls: Vec<ProbeToolCall>) -> ProbeResponse {
        ProbeResponse {
            text: String::new(),
            tool_calls: calls,
            finish: ProbeFinish::ToolCalls,
            usage: None,
            encode_loss: Vec::new(),
        }
    }

    pub(crate) struct RecordingMock {
        inner: MockLlm,
        pub(crate) requests: Mutex<Vec<ProbeRequest>>,
    }

    impl RecordingMock {
        pub(crate) fn new(response: ProbeResponse) -> Self {
            Self {
                inner: MockLlm { response },
                requests: Mutex::new(Vec::new()),
            }
        }
    }

    impl ProbeClient for RecordingMock {
        fn chat(
            &self,
            req: ProbeRequest,
        ) -> impl Future<Output = Result<ProbeResponse, ProbeError>> + Send {
            self.requests.lock().expect("lock").push(req.clone());
            self.inner.chat(req)
        }

        fn stream_chat(
            &self,
            req: ProbeRequest,
        ) -> impl Stream<Item = Result<ProbeStreamChunk, ProbeError>> + Send {
            self.requests.lock().expect("lock").push(req.clone());
            self.inner.stream_chat(req)
        }

        fn model_id(&self) -> &str {
            self.inner.model_id()
        }

        fn provider(&self) -> &str {
            self.inner.provider()
        }
    }

    pub(crate) fn request_user_text(req: &ProbeRequest) -> String {
        let mut out = String::new();
        for message in &req.messages {
            if message.role != ProbeRole::User {
                continue;
            }
            match &message.content {
                ProbeContent::Text(text) => out.push_str(text),
                ProbeContent::Parts(parts) => {
                    for part in parts {
                        if let ProbeContentPart::Text { text } = part {
                            out.push_str(text);
                        }
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod nonempty_string_arg_tests {
    use super::nonempty_string_arg;

    fn args(value: serde_json::Value) -> serde_json::Map<String, serde_json::Value> {
        value.as_object().unwrap().clone()
    }

    #[test]
    fn nonempty_string_arg_rejects_empty_and_whitespace() {
        assert!(!nonempty_string_arg(
            &args(serde_json::json!({"path": ""})),
            "path"
        ));
        assert!(!nonempty_string_arg(
            &args(serde_json::json!({"path": " "})),
            "path"
        ));
        assert!(!nonempty_string_arg(
            &args(serde_json::json!({"path": "\n"})),
            "path"
        ));
        assert!(!nonempty_string_arg(
            &args(serde_json::json!({"path": 1})),
            "path"
        ));
        assert!(!nonempty_string_arg(&args(serde_json::json!({})), "path"));
        assert!(!nonempty_string_arg(
            &args(serde_json::json!({"path": "\u{200b}"})),
            "path"
        ));
        assert!(nonempty_string_arg(
            &args(serde_json::json!({"path": "/tmp/a"})),
            "path"
        ));
    }
}

#[cfg(test)]
mod extract_json_tests {
    use super::extract_json_from_text;

    #[test]
    fn extract_json_from_bare_object() {
        assert_eq!(extract_json_from_text(r#"  {"a": 1}  "#), r#"{"a": 1}"#);
    }

    #[test]
    fn extract_json_from_fenced_block() {
        let input = "```json\n{\"a\": 1}\n```";
        assert_eq!(extract_json_from_text(input), "{\"a\": 1}");
    }

    #[test]
    fn extract_json_from_uppercase_json_fence() {
        let input = "```JSON\n{\"a\": 1}\n```";
        assert_eq!(extract_json_from_text(input), "{\"a\": 1}");
    }

    #[test]
    fn extract_json_from_jsonc_fence_falls_through_to_object() {
        let input = "```jsonc\n{\"a\": 1}\n```";
        assert_eq!(extract_json_from_text(input), "{\"a\": 1}");
    }

    #[test]
    fn extract_json_does_not_peel_array_wrapper() {
        let input = r#"[{"word": "hello", "length": 5, "reversed": "olleh"}]"#;
        assert_eq!(extract_json_from_text(input), input);
    }

    #[test]
    fn extract_json_keeps_array_when_prose_wraps_it() {
        let input = r#"Here: [{"word": "hello", "length": 5, "reversed": "olleh"}]"#;
        assert_eq!(
            extract_json_from_text(input),
            r#"[{"word": "hello", "length": 5, "reversed": "olleh"}]"#
        );
    }

    #[test]
    fn extract_json_keeps_object_after_citation_brackets() {
        let input = r#"See [1] {"word": "hello", "length": 5, "reversed": "olleh"}"#;
        assert_eq!(
            extract_json_from_text(input),
            r#"{"word": "hello", "length": 5, "reversed": "olleh"}"#
        );
    }

    #[test]
    fn extract_json_unclosed_bracket_still_takes_object() {
        let input = r#"[unclosed {"word": "hello", "length": 5, "reversed": "olleh"}"#;
        assert_eq!(
            extract_json_from_text(input),
            r#"{"word": "hello", "length": 5, "reversed": "olleh"}"#
        );
    }
}

#[cfg(test)]
mod refuse_truncated_tests {
    use super::test_support::{text_response, tool_call_response};
    use super::{refuse_truncated_incomplete, refuse_truncated_tool_call};
    use crate::client::{ProbeFinish, ProbeResponse};
    use crate::error::ProbeError;

    #[test]
    fn refuse_truncated_tool_call_errors_on_length_without_tools() {
        let resp = ProbeResponse {
            text: "leftover reasoning".into(),
            tool_calls: Vec::new(),
            finish: ProbeFinish::Length,
            usage: None,
            encode_loss: Vec::new(),
        };
        let err = refuse_truncated_tool_call(&resp).expect_err("must refuse");
        assert!(
            matches!(&err, ProbeError::Transient(msg) if msg.contains("truncated")),
            "{err:?}"
        );
    }

    #[test]
    fn refuse_truncated_tool_call_safety_is_transient() {
        let resp = ProbeResponse {
            text: String::new(),
            tool_calls: Vec::new(),
            finish: ProbeFinish::Safety,
            usage: None,
            encode_loss: Vec::new(),
        };
        let err = refuse_truncated_tool_call(&resp).expect_err("safety is not a score");
        assert!(
            matches!(err, ProbeError::Transient(ref msg) if msg == "provider safety stop"),
            "{err:?}"
        );
    }

    #[test]
    fn refuse_truncated_tool_call_safety_keeps_explanation() {
        let resp = ProbeResponse {
            text: "  I can't help with that.  ".into(),
            tool_calls: Vec::new(),
            finish: ProbeFinish::Safety,
            usage: None,
            encode_loss: Vec::new(),
        };
        let err = refuse_truncated_tool_call(&resp).expect_err("safety keeps the explanation");
        assert!(
            matches!(err, ProbeError::Transient(ref msg) if msg == "provider safety stop: I can't help with that."),
            "{err:?}"
        );
    }

    #[test]
    fn safety_stop_message_flattens_control_chars() {
        let message = super::safety_stop_message("no\npe\r\nmore");
        assert_eq!(message, "provider safety stop: no pe more");
    }

    #[test]
    fn safety_stop_message_caps_long_explanation() {
        let text = "a".repeat(241);
        let message = super::safety_stop_message(&text);
        let expected = format!("provider safety stop: {}...", "a".repeat(240));
        assert_eq!(message, expected);
    }

    #[test]
    fn refuse_truncated_tool_call_malformed_is_llm_error() {
        let resp = ProbeResponse {
            text: String::new(),
            tool_calls: Vec::new(),
            finish: ProbeFinish::Malformed,
            usage: None,
            encode_loss: Vec::new(),
        };
        let err = refuse_truncated_tool_call(&resp).expect_err("malformed");
        assert!(
            matches!(&err, ProbeError::Llm(msg) if msg.contains("malformed_function_call")),
            "{err:?}"
        );
    }

    #[test]
    fn content_filter_and_refusal_are_not_cacheable_weak() {
        for token in ["content_filter", "refusal"] {
            let resp = ProbeResponse {
                text: "I must refuse".into(),
                tool_calls: Vec::new(),
                finish: crate::finish_from_reason(token),
                usage: None,
                encode_loss: Vec::new(),
            };
            let err = refuse_truncated_tool_call(&resp).expect_err(token);
            let (row, cacheable) = crate::resolve_probe(Err(err), "tool_calling").expect(token);
            assert!(!cacheable, "{token}");
            assert!(
                row.details.starts_with("Probe failed:"),
                "{token}: {}",
                row.details
            );
            assert!(
                row.details.contains("I must refuse"),
                "{token}: {}",
                row.details
            );
        }
    }

    #[test]
    fn refuse_truncated_tool_call_allows_stop_without_tools() {
        let resp = text_response("I would read the file");
        refuse_truncated_tool_call(&resp).expect("stop without tools");
    }

    #[test]
    fn refuse_truncated_tool_call_allows_length_with_tools() {
        let mut resp = tool_call_response();
        resp.finish = ProbeFinish::Length;
        refuse_truncated_tool_call(&resp).expect("length with tools");
    }

    #[test]
    fn refuse_truncated_incomplete_errors_on_length_below_strong() {
        let err = refuse_truncated_incomplete(ProbeFinish::Length, 0.5).expect_err("must refuse");
        assert!(
            matches!(&err, ProbeError::Transient(msg) if msg.contains("truncated")),
            "{err:?}"
        );
    }

    #[test]
    fn refuse_truncated_incomplete_allows_length_at_strong() {
        refuse_truncated_incomplete(ProbeFinish::Length, 1.0).expect("length at strong");
    }

    #[test]
    fn refuse_truncated_incomplete_safety_is_transient_at_strong() {
        let err = refuse_truncated_incomplete(ProbeFinish::Safety, 1.0).expect_err("safety");
        assert!(
            matches!(err, ProbeError::Transient(ref msg) if msg == "provider safety stop"),
            "{err:?}"
        );
    }

    #[test]
    fn refuse_truncated_incomplete_allows_stop_below_strong() {
        refuse_truncated_incomplete(ProbeFinish::Stop, 0.5).expect("stop below strong");
    }
}

#[cfg(test)]
mod length_policy_tests {
    use super::test_support::{MockLlm, length_text_response};
    use super::*;
    use crate::error::ProbeError;
    use crate::types::ProbeResult;

    async fn run(name: &str) -> Result<ProbeResult, ProbeError> {
        let llm = MockLlm {
            response: length_text_response("partial"),
        };
        match name {
            "code_syntax" => probe_code_syntax(&llm).await,
            "context_faithfulness" => probe_context_faithfulness(&llm).await,
            "json_output" => probe_json_output(&llm).await,
            "instruction_following" => probe_instruction_following(&llm).await,
            "search_replace" => probe_search_replace(&llm).await,
            "unified_diff" => probe_unified_diff(&llm).await,
            "max_tokens_compliance" => probe_max_tokens_compliance(&llm).await,
            "multi_turn_memory" => probe_multi_turn_memory(&llm).await,
            "multi_turn_task_sequencing" => probe_multi_turn_task_sequencing(&llm).await,
            "one_shot_tool_plan" => probe_one_shot_tool_plan(&llm).await,
            "parallel_tool_scale" => probe_parallel_tool_scale(&llm).await,
            "system_message_adherence" => probe_system_message_adherence(&llm).await,
            "token_efficiency" => probe_token_efficiency(&llm).await,
            "complex_tool_calling" => probe_complex_tool_calling(&llm).await,
            "nested_arguments" => probe_nested_arguments(&llm).await,
            "tool_calling" => probe_tool_calling(&llm).await,
            "tool_restraint" => probe_tool_restraint(&llm).await,
            "tool_selection" => probe_tool_selection(&llm).await,
            "vision" => probe_vision(&llm).await,
            "xml_tool_calling" => probe_xml_tool_calling(&llm).await,
            other => panic!("unknown probe {other}"),
        }
    }

    #[tokio::test]
    async fn length_partial_is_refused_or_allowlisted() {
        const ALLOW: &[&str] = &["max_tokens_compliance", "token_efficiency"];
        const PROBES: &[&str] = &[
            "code_syntax",
            "context_faithfulness",
            "json_output",
            "instruction_following",
            "search_replace",
            "unified_diff",
            "max_tokens_compliance",
            "multi_turn_memory",
            "multi_turn_task_sequencing",
            "one_shot_tool_plan",
            "parallel_tool_scale",
            "system_message_adherence",
            "token_efficiency",
            "complex_tool_calling",
            "nested_arguments",
            "tool_calling",
            "tool_restraint",
            "tool_selection",
            "vision",
            "xml_tool_calling",
        ];
        for name in PROBES {
            match run(name).await {
                Ok(pr) => {
                    assert!(
                        ALLOW.contains(name),
                        "{name} scored {} on Length partial; must refuse or be allow-listed",
                        pr.score
                    );
                }
                Err(ProbeError::Transient(msg)) => {
                    assert!(msg.contains("truncated"), "{name}: {msg}");
                    assert!(
                        !ALLOW.contains(name),
                        "{name} is allow-listed but refused: {msg}"
                    );
                }
                Err(other) => panic!("{name}: unexpected error {other:?}"),
            }
        }
    }
}

#[cfg(test)]
mod fact_marker_table {
    use super::context_faithfulness::recalls_timeout;
    use super::context_ladder::{
        count_recalled_facts, recalls_heartbeat, recalls_protocol, recalls_warehouse,
    };
    use super::probe_multi_turn_memory;
    use super::test_support::{SequentialMock, text_response};
    use crate::types::CapabilityLevel;

    #[derive(Clone, Copy)]
    enum FactScorer {
        Heartbeat,
        Protocol,
        Warehouse,
        LadderHits(u8),
        Timeout,
        Memory { score: f32, level: CapabilityLevel },
    }

    struct FactRow {
        scorer: FactScorer,
        input: &'static str,
        hit: Option<bool>,
    }

    const fn row(scorer: FactScorer, input: &'static str, hit: bool) -> FactRow {
        FactRow {
            scorer,
            input,
            hit: Some(hit),
        }
    }

    const fn hits(n: u8, input: &'static str) -> FactRow {
        FactRow {
            scorer: FactScorer::LadderHits(n),
            input,
            hit: None,
        }
    }

    const fn mem(input: &'static str, score: f32, level: CapabilityLevel) -> FactRow {
        FactRow {
            scorer: FactScorer::Memory { score, level },
            input,
            hit: None,
        }
    }

    // Bool rows use `row`. Ladder counts use `hits` and carry no bool.
    const FACT_MARKERS: &[FactRow] = &[
        // #446. Compact minutes are not 2840 ms. Bare 2840 still is.
        row(FactScorer::Heartbeat, "2840m", false),
        row(FactScorer::Heartbeat, "2840 m", false),
        row(FactScorer::Heartbeat, "2840", true),
        // Trailing zeros keep the integer. Empty unit is not minutes or seconds.
        row(FactScorer::Heartbeat, "2840.0", true),
        // #452. Heartbeat miss. The ladder still counts the other two facts.
        row(FactScorer::Heartbeat, "2840.0 seconds", false),
        hits(2, "WH-4481\nproto-9.2.11\n2840.0 seconds"),
        // Lone m or h on another token does not clear a real heartbeat.
        row(FactScorer::Heartbeat, "2840 ms. The mast is 3 m.", true),
        row(FactScorer::Heartbeat, "2840, tower 3 h", true),
        // #455.
        row(FactScorer::Warehouse, "WH-4481.0", false),
        row(FactScorer::Protocol, "proto-9.2.11.1", false),
        row(FactScorer::Protocol, "proto-9.2.11", true),
        // Count is 1 because the bare heartbeat hits. Not a miss.
        hits(1, "WH-4481.0\nproto-9.2.11.1\n2840"),
        // #468. A dot glued to proto is not the version. A sentence dot still is.
        row(FactScorer::Protocol, "done.proto-9.2.11", false),
        row(FactScorer::Protocol, "Done. proto-9.2.11", true),
        // #447. A separate number after the code stays a full recall.
        mem("ZEPHYR-4829 0", 1.0, CapabilityLevel::Strong),
        mem("ZEPHYR 4829 10", 1.0, CapabilityLevel::Strong),
        // #454. Another clause does not cancel the code. The same clause does.
        mem(
            "I don't know the symbol for gold. The secret code is ZEPHYR-4829.",
            1.0,
            CapabilityLevel::Strong,
        ),
        mem("I don't know ZEPHYR-4829", 0.0, CapabilityLevel::Weak),
        // #453. Retired timeout only. Longer token around 1.75 is a miss.
        row(FactScorer::Timeout, "21.75 seconds", false),
        row(FactScorer::Timeout, "11.75s", false),
        row(FactScorer::Timeout, "1.75secret", false),
        // #448. A lone m or h does not clear the retired timeout.
        // An m or h attached to the number still does.
        row(FactScorer::Timeout, "timeout is 1.75. I'm sure.", true),
        row(
            FactScorer::Timeout,
            "timeout is 1.75. See you at 9 a.m.",
            true,
        ),
        row(
            FactScorer::Timeout,
            "timeout is 1.75. See you at 9 p.m.",
            true,
        ),
        row(FactScorer::Timeout, "timeout is 1.75 m", false),
        row(FactScorer::Timeout, "timeout is 1.75 h", false),
    ];

    #[tokio::test]
    async fn fact_markers_lock_current_scores() {
        for row in FACT_MARKERS {
            let input = row.input;
            match row.scorer {
                FactScorer::Heartbeat => {
                    let hit = row.hit.expect("heartbeat row has a bool");
                    assert_eq!(recalls_heartbeat(input), hit, "heartbeat {input:?}");
                }
                FactScorer::Protocol => {
                    let hit = row.hit.expect("protocol row has a bool");
                    assert_eq!(recalls_protocol(input), hit, "protocol {input:?}");
                }
                FactScorer::Warehouse => {
                    let hit = row.hit.expect("warehouse row has a bool");
                    assert_eq!(recalls_warehouse(input), hit, "warehouse {input:?}");
                }
                FactScorer::LadderHits(n) => {
                    assert!(row.hit.is_none(), "ladder hits have no bool: {input:?}");
                    assert_eq!(
                        count_recalled_facts(input),
                        n,
                        "ladder hits {input:?} expected {n}"
                    );
                }
                FactScorer::Timeout => {
                    let hit = row.hit.expect("timeout row has a bool");
                    assert_eq!(
                        recalls_timeout(&input.to_lowercase()),
                        hit,
                        "timeout {input:?}"
                    );
                }
                FactScorer::Memory { score, level } => {
                    assert!(row.hit.is_none(), "memory rows have no bool: {input:?}");
                    let llm = SequentialMock::new(vec![text_response("Au"), text_response(input)]);
                    let result = probe_multi_turn_memory(&llm).await.unwrap();
                    assert_eq!(
                        result.score, score,
                        "memory {input:?} expected score {score} got {result:?}"
                    );
                    assert_eq!(
                        result.level, level,
                        "memory {input:?} expected {level:?} got {result:?}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod format_mark_predicate_tests {
    use super::{FORMAT_MARKS, is_format_mark, is_layout_format_mark};

    fn function_slice<'a>(src: &'a str, name: &str) -> &'a str {
        let marker = format!("fn {name}(");
        let mut from = 0;
        let start = loop {
            let Some(rel) = src[from..].find(&marker) else {
                panic!("missing {marker}");
            };
            let abs = from + rel;
            let before = if abs == 0 {
                b' '
            } else {
                src.as_bytes()[abs - 1]
            };
            if !before.is_ascii_alphanumeric() && before != b'_' {
                break abs;
            }
            from = abs + marker.len();
        };
        let mut end = src[start..]
            .find('\n')
            .map(|i| start + i + 1)
            .unwrap_or(src.len());
        while end < src.len() {
            let next = src[end..]
                .find('\n')
                .map(|i| end + i + 1)
                .unwrap_or(src.len());
            let head = src.as_bytes()[end];
            if head != b' ' && head != b'\t' && head != b'\n' && head != b'\r' && head != b'}' {
                break;
            }
            end = next;
        }
        &src[start..end]
    }

    fn call_present(body: &str, helper: &str) -> bool {
        let mut from = 0;
        while let Some(rel) = body[from..].find(helper) {
            let abs = from + rel;
            let before_ok = abs == 0 || {
                let before = body.as_bytes()[abs - 1];
                !before.is_ascii_alphanumeric() && before != b'_'
            };
            let mut i = abs + helper.len();
            while i < body.len() && body.as_bytes()[i].is_ascii_whitespace() {
                i += 1;
            }
            if before_ok && i < body.len() && body.as_bytes()[i] == b'(' {
                return true;
            }
            from = abs + helper.len();
        }
        false
    }

    fn assert_call(root: &std::path::Path, rel: &str, func: &str, helper: &str) {
        let path = root.join(rel);
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {path:?}: {err}"));
        let body = function_slice(&text, func);
        assert!(
            call_present(body, helper),
            "{rel} {func} must call {helper}"
        );
    }

    #[test]
    fn is_format_mark_and_is_layout_format_mark_stay_one_predicate() {
        let soft = FORMAT_MARKS[5];
        assert_eq!(FORMAT_MARKS.len(), 6);
        for mark in FORMAT_MARKS {
            assert!(is_format_mark(mark), "{mark:?}");
            assert_eq!(is_layout_format_mark(mark), mark != soft, "{mark:?}");
        }
        assert!(!is_format_mark('P'));
        assert!(!is_layout_format_mark('\u{2019}'));

        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        // Copied match arms. 200B stays legal (one ZWSP fixture).
        // 00AD is not in this list: the five-mark sites call
        // is_layout_format_mark and do not write the soft hyphen.
        let copied = ["200c", "200d", "2060", "feff"];
        let files = [
            "src/probes/vision.rs",
            "src/probes/json_output.rs",
            "src/probes/xml_fallback.rs",
            "src/probes/edit_format.rs",
            "src/probes/multi_turn_memory.rs",
        ];
        for rel in files {
            let path = root.join(rel);
            let text =
                std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {path:?}: {err}"));
            let lower = text.to_ascii_lowercase();
            for needle in copied {
                assert!(
                    !lower.contains(needle),
                    "{rel} still copies a format-mark arm ({needle})"
                );
            }
        }

        assert_call(
            &root,
            "src/probes/json_output.rs",
            "asked_capital",
            "is_format_mark",
        );
        for (rel, func) in [
            ("src/probes/vision.rs", "fold_format_marks"),
            ("src/probes/vision.rs", "strip_format_marks"),
            ("src/probes/multi_turn_memory.rs", "memory_refused"),
            ("src/probes/xml_fallback.rs", "xml_visible_card_token"),
            (
                "src/probes/edit_format.rs",
                "normalize_unified_diff_card_text",
            ),
            ("src/probes/mod.rs", "has_visible_arg_text"),
        ] {
            assert_call(&root, rel, func, "is_layout_format_mark");
        }
    }
}
