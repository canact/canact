//! Probe LLM client trait and wire types.

use std::future::Future;

use futures::Stream;
use serde::{Deserialize, Serialize};

use crate::error::ProbeError;

/// Chat role for a probe turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProbeRole {
    System,
    User,
    Assistant,
    Tool,
}

/// Message body: plain text or multimodal parts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ProbeContent {
    Text(String),
    Parts(Vec<ProbeContentPart>),
}

/// One content part (text or inline image).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProbeContentPart {
    Text { text: String },
    ImageBase64 { media_type: String, data: String },
}

/// One chat message in a probe request or replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProbeMessage {
    pub role: ProbeRole,
    pub content: ProbeContent,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ProbeToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Explicit wiremux cache breakpoint on this message. Default off.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cache_breakpoint: bool,
}

/// Opt-in cache for one probe. Absent means cache stays off.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ProbePromptCache {
    /// Messages short retention (`5m`). Does not enable a 1h TTL.
    pub short_retention: bool,
}

/// Why the model stopped generating.
///
/// This enum is `non_exhaustive`. A later release, including a patch,
/// may add a variant. A host outside this crate must keep a wildcard
/// arm and score it like [`ProbeFinish::Other`]: a completed reply
/// can be cached. Handle [`ProbeFinish::Safety`] on its own arm
/// (transient, not a capability score). Handle an empty
/// [`ProbeFinish::Malformed`] on its own arm (completed tool failure).
///
/// ```
/// # #![deny(unreachable_patterns)]
/// use canact::ProbeFinish;
///
/// fn is_length(finish: ProbeFinish) -> bool {
///     match finish {
///         ProbeFinish::Length => true,
///         ProbeFinish::Stop
///         | ProbeFinish::ToolCalls
///         | ProbeFinish::Safety
///         | ProbeFinish::Malformed
///         | ProbeFinish::Other => false,
///         _ => false,
///     }
/// }
///
/// assert!(!is_length(ProbeFinish::Stop));
/// assert!(is_length(ProbeFinish::Length));
/// ```
///
/// Listing every current variant, with no wildcard, does not compile
/// outside this crate:
///
/// ```compile_fail
/// # // When adding a variant, list it here. No wildcard arm.
/// use canact::ProbeFinish;
///
/// fn label(finish: ProbeFinish) -> &'static str {
///     match finish {
///         ProbeFinish::Stop => "stop",
///         ProbeFinish::ToolCalls => "tool_calls",
///         ProbeFinish::Length => "length",
///         ProbeFinish::Safety => "safety",
///         ProbeFinish::Malformed => "malformed",
///         ProbeFinish::Other => "other",
///     }
/// }
///
/// let _ = label(ProbeFinish::Stop);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProbeFinish {
    Stop,
    ToolCalls,
    Length,
    /// Provider refused for safety or policy. Not a capability score.
    Safety,
    /// The model emitted a broken tool call. A completed tool score.
    Malformed,
    Other,
}

/// Map a provider `finish_reason` / `stop_reason` string to
/// [`ProbeFinish`].
///
/// Hosts that implement [`ProbeClient`] around their own HTTP client
/// should run this on `StreamChunk::FinishReason` (or the non-stream
/// `finish_reason` field). Do not reimplement the table. A Length
/// cut must stay Transient instead of a cached Weak card.
///
/// | Reason | [`ProbeFinish`] |
/// | --- | --- |
/// | `stop`, `end_turn`, `eos` | [`ProbeFinish::Stop`] |
/// | `tool_calls`, `tool_use`, `function_call` | [`ProbeFinish::ToolCalls`] |
/// | `length`, `max_tokens`, `incomplete`, `model_context_window_exceeded` (any case) | [`ProbeFinish::Length`] |
/// | `content_filter`, `content_filtered`, `refusal`, `guardrail_intervened`, `safety`, `recitation`, `blocklist`, `prohibited_content`, `spii`, `image_safety`, `language` | [`ProbeFinish::Safety`] |
/// | `malformed_function_call` (any case) | [`ProbeFinish::Malformed`] |
/// | anything else, including `other` and `OTHER` | [`ProbeFinish::Other`] |
///
/// Safety tokens, `malformed_function_call`, and the length tokens
/// are matched without case, so Gemini `SAFETY`, `MALFORMED_FUNCTION_CALL`,
/// and `MAX_TOKENS` count. `incomplete` is the Responses context-window
/// status. `model_context_window_exceeded` is the Messages stop.
/// `stop` stays exact: `STOP` is still [`ProbeFinish::Other`].
#[must_use]
pub fn finish_from_reason(reason: &str) -> ProbeFinish {
    match reason {
        "stop" | "end_turn" | "eos" => ProbeFinish::Stop,
        "tool_calls" | "tool_use" | "function_call" => ProbeFinish::ToolCalls,
        "length" | "max_tokens" | "incomplete" | "model_context_window_exceeded" => {
            ProbeFinish::Length
        }
        _ => match reason.to_ascii_lowercase().as_str() {
            "length" | "max_tokens" | "incomplete" | "model_context_window_exceeded" => {
                ProbeFinish::Length
            }
            "malformed_function_call" => ProbeFinish::Malformed,
            "content_filter"
            | "content_filtered"
            | "refusal"
            | "guardrail_intervened"
            | "safety"
            | "recitation"
            | "blocklist"
            | "prohibited_content"
            | "spii"
            | "image_safety"
            | "language" => ProbeFinish::Safety,
            _ => ProbeFinish::Other,
        },
    }
}

/// Streamed token or tool-call fragment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProbeStreamChunk {
    TextDelta {
        text: String,
    },
    ToolCallStart {
        id: String,
        name: String,
        /// Parallel tool-call slot. Chat Completions `tool_calls[].index`.
        index: u32,
    },
    ToolCallArgDelta {
        delta: String,
        /// Same slot as the matching [`Self::ToolCallStart`].
        index: u32,
    },
    /// One output item finished.
    ///
    /// This chunk does not name an index. A caller that has another
    /// call open must keep that call's argument deltas. Clearing every
    /// slot drops the rest of a parallel call.
    ToolCallEnd,
    /// Encode loss from the request, before any provider token.
    /// Scoring ignores this chunk.
    EncodeLoss {
        lines: Vec<String>,
    },
    /// Terminal finish reason from the provider. Missing means Stop.
    Finished {
        finish: ProbeFinish,
    },
}

/// Host catalog priors. Never persist a catalog boolean as Strong.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CatalogPriors {
    pub advertised_context_tokens: Option<u32>,
    pub supports_vision: Option<bool>,
    pub supports_tools: Option<bool>,
}

/// JSON-schema tool offered to the model.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeTool {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

/// One chat completion request from a probe.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeRequest {
    pub messages: Vec<ProbeMessage>,
    pub tools: Vec<ProbeTool>,
    pub model: String,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    /// `None` leaves `IrCache` disabled and does not add a retention TTL.
    pub cache: Option<ProbePromptCache>,
}

/// Token usage reported by the host client, when the wire includes it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ProbeUsage {
    /// Prompt / input tokens, if the provider sent them.
    pub prompt_tokens: Option<u32>,
    /// Provider completion / output count (not a char estimate).
    pub completion_tokens: Option<u32>,
    /// Hidden reasoning tokens, if the provider sent them.
    pub reasoning_tokens: Option<u32>,
}

/// One chat completion response.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeResponse {
    pub text: String,
    pub tool_calls: Vec<ProbeToolCall>,
    pub finish: ProbeFinish,
    /// Live usage from the provider. `None` when the wire omitted it.
    pub usage: Option<ProbeUsage>,
    /// Encode loss lines. Empty when the wire kept every field.
    /// A drop or degrade does not change [`ProbeFinish`].
    pub encode_loss: Vec<String>,
}

impl ProbeResponse {
    /// Build a host [`ProbeResponse`] from raw completion text and a
    /// provider finish string.
    ///
    /// Strips inline `<think>` blocks via [`crate::strip_think_blocks`]
    /// and maps the finish string via [`finish_from_reason`]. Usage is
    /// `None` until [`Self::with_usage`]. Tool calls stay empty; hosts
    /// that received tools still fill `tool_calls` themselves.
    ///
    /// An empty or whitespace-only finish is [`ProbeFinish::Stop`],
    /// the same as a missing stream finish
    /// ([`ProbeStreamChunk::Finished`]).
    #[must_use]
    pub fn from_host_text(text: &str, finish: &str) -> Self {
        let finish = if finish.trim().is_empty() {
            ProbeFinish::Stop
        } else {
            finish_from_reason(finish)
        };
        Self {
            text: crate::text::strip_think_blocks(text),
            tool_calls: Vec::new(),
            finish,
            usage: None,
            encode_loss: Vec::new(),
        }
    }

    /// Attach provider usage reported on the wire.
    #[must_use]
    pub fn with_usage(mut self, usage: ProbeUsage) -> Self {
        self.usage = Some(usage);
        self
    }
}

/// A tool call returned by the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Map<String, serde_json::Value>,
}

/// Host-implemented LLM used by the probe suite.
pub trait ProbeClient: Send + Sync {
    fn chat(
        &self,
        req: ProbeRequest,
    ) -> impl Future<Output = Result<ProbeResponse, ProbeError>> + Send;

    fn stream_chat(
        &self,
        req: ProbeRequest,
    ) -> impl Stream<Item = Result<ProbeStreamChunk, ProbeError>> + Send;

    fn model_id(&self) -> &str;

    fn provider(&self) -> &str;

    /// Catalog flags are priors only. Never persist a catalog boolean as Strong.
    fn catalog(&self) -> CatalogPriors {
        CatalogPriors::default()
    }
}

/// In-memory client for corpus tests and later probe modules.
#[derive(Debug)]
pub struct MockLlm {
    model_id: String,
    provider: String,
    error: Option<ProbeError>,
    catalog: CatalogPriors,
    requests: std::sync::Mutex<Vec<ProbeRequest>>,
}

impl MockLlm {
    /// Construct a successful mock for `model_id` / `provider`.
    pub fn new(model_id: impl Into<String>, provider: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            provider: provider.into(),
            error: None,
            catalog: CatalogPriors::default(),
            requests: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// Requests passed to [`ProbeClient::chat`], in call order.
    pub fn recorded_requests(&self) -> Vec<ProbeRequest> {
        self.requests.lock().expect("mock llm request lock").clone()
    }

    /// Fail `chat` / `stream_chat` with this error.
    pub fn with_error(mut self, error: ProbeError) -> Self {
        self.error = Some(error);
        self
    }

    /// Override catalog priors (vision/tools advertisements).
    pub fn with_catalog(mut self, catalog: CatalogPriors) -> Self {
        self.catalog = catalog;
        self
    }

    fn injected_error(&self) -> Option<ProbeError> {
        self.error.as_ref().map(clone_probe_error)
    }
}

fn clone_probe_error(err: &ProbeError) -> ProbeError {
    match err {
        ProbeError::Auth(s) => ProbeError::Auth(s.clone()),
        ProbeError::NotFound(s) => ProbeError::NotFound(s.clone()),
        ProbeError::Llm(s) => ProbeError::Llm(s.clone()),
        ProbeError::Transient(s) => ProbeError::Transient(s.clone()),
        ProbeError::Unreachable(s) => ProbeError::Unreachable(s.clone()),
        ProbeError::RateLimit {
            retry_after,
            message,
        } => ProbeError::RateLimit {
            retry_after: *retry_after,
            message: message.clone(),
        },
        ProbeError::Io(e) => ProbeError::Io(std::io::Error::new(e.kind(), e.to_string())),
        ProbeError::Json(e) => ProbeError::Internal(format!("JSON error: {e}")),
        ProbeError::Internal(s) => ProbeError::Internal(s.clone()),
    }
}

impl ProbeClient for MockLlm {
    fn chat(
        &self,
        req: ProbeRequest,
    ) -> impl Future<Output = Result<ProbeResponse, ProbeError>> + Send {
        self.requests
            .lock()
            .expect("mock llm request lock")
            .push(req.clone());
        let err = self.injected_error();
        let resp = if req.tools.is_empty() {
            ProbeResponse {
                text: "ok".to_owned(),
                tool_calls: Vec::new(),
                finish: ProbeFinish::Stop,
                usage: None,
                encode_loss: Vec::new(),
            }
        } else {
            ProbeResponse {
                text: String::new(),
                tool_calls: vec![ProbeToolCall {
                    id: "call_1".to_owned(),
                    name: req.tools[0].name.clone(),
                    arguments: serde_json::json!({"path": "/tmp/test.txt"})
                        .as_object()
                        .unwrap()
                        .clone(),
                }],
                finish: ProbeFinish::ToolCalls,
                usage: None,
                encode_loss: Vec::new(),
            }
        };
        async move {
            if let Some(err) = err {
                return Err(err);
            }
            Ok(resp)
        }
    }

    fn stream_chat(
        &self,
        req: ProbeRequest,
    ) -> impl Stream<Item = Result<ProbeStreamChunk, ProbeError>> + Send {
        let items = if let Some(err) = self.injected_error() {
            vec![Err(err)]
        } else if req.tools.is_empty() {
            vec![Ok(ProbeStreamChunk::TextDelta {
                text: "ok".to_owned(),
            })]
        } else {
            vec![
                Ok(ProbeStreamChunk::ToolCallStart {
                    id: "call_1".to_owned(),
                    name: req.tools[0].name.clone(),
                    index: 0,
                }),
                Ok(ProbeStreamChunk::ToolCallArgDelta {
                    delta: "{}".to_owned(),
                    index: 0,
                }),
                Ok(ProbeStreamChunk::ToolCallEnd),
            ]
        };
        futures::stream::iter(items)
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn provider(&self) -> &str {
        &self.provider
    }

    fn catalog(&self) -> CatalogPriors {
        self.catalog.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::{ProbeFinish, ProbeResponse, ProbeUsage, finish_from_reason};

    #[test]
    fn finish_from_reason_stop_family() {
        assert_eq!(finish_from_reason("stop"), ProbeFinish::Stop);
        assert_eq!(finish_from_reason("end_turn"), ProbeFinish::Stop);
        assert_eq!(finish_from_reason("eos"), ProbeFinish::Stop);
    }

    #[test]
    fn finish_from_reason_tool_family() {
        assert_eq!(finish_from_reason("tool_calls"), ProbeFinish::ToolCalls);
        assert_eq!(finish_from_reason("tool_use"), ProbeFinish::ToolCalls);
        assert_eq!(finish_from_reason("function_call"), ProbeFinish::ToolCalls);
    }

    #[test]
    fn finish_from_reason_length_family() {
        assert_eq!(finish_from_reason("length"), ProbeFinish::Length);
        assert_eq!(finish_from_reason("max_tokens"), ProbeFinish::Length);
        assert_eq!(finish_from_reason("incomplete"), ProbeFinish::Length);
        assert_eq!(
            finish_from_reason("model_context_window_exceeded"),
            ProbeFinish::Length
        );
        assert_eq!(
            finish_from_reason("MODEL_CONTEXT_WINDOW_EXCEEDED"),
            ProbeFinish::Length
        );
    }

    #[test]
    fn finish_from_reason_length_any_case_keeps_stop_other() {
        assert_eq!(finish_from_reason("MAX_TOKENS"), ProbeFinish::Length);
        assert_eq!(finish_from_reason("Length"), ProbeFinish::Length);
        assert_eq!(finish_from_reason("STOP"), ProbeFinish::Other);
    }

    #[test]
    fn finish_from_reason_other_is_exact() {
        assert_eq!(finish_from_reason("other"), ProbeFinish::Other);
        assert_eq!(finish_from_reason("STOP"), ProbeFinish::Other);
        assert_eq!(finish_from_reason(""), ProbeFinish::Other);
        assert_eq!(finish_from_reason("OTHER"), ProbeFinish::Other);
        assert_eq!(finish_from_reason("stop_sequence"), ProbeFinish::Other);
        assert_eq!(
            finish_from_reason("malformed_function_call"),
            ProbeFinish::Malformed
        );
        assert_eq!(
            finish_from_reason("MALFORMED_FUNCTION_CALL"),
            ProbeFinish::Malformed
        );
    }

    #[test]
    fn finish_from_reason_safety_family_is_case_insensitive() {
        for token in [
            "content_filter",
            "content_filtered",
            "guardrail_intervened",
            "refusal",
            "SAFETY",
            "RECITATION",
            "BLOCKLIST",
            "PROHIBITED_CONTENT",
            "SPII",
            "IMAGE_SAFETY",
            "LANGUAGE",
        ] {
            assert_eq!(finish_from_reason(token), ProbeFinish::Safety, "{token}");
        }
    }

    #[test]
    fn from_host_text_strips_think_and_maps_finish() {
        let resp = ProbeResponse::from_host_text("<think>hid</think>Paris", "length");
        assert_eq!(resp.text, "Paris");
        assert_eq!(resp.finish, ProbeFinish::Length);
        assert!(resp.tool_calls.is_empty());
        assert_eq!(resp.usage, None);
    }

    #[test]
    fn from_host_text_empty_finish_is_stop() {
        let empty = ProbeResponse::from_host_text("ok", "");
        assert_eq!(empty.finish, ProbeFinish::Stop);
        let blank = ProbeResponse::from_host_text("ok", "   ");
        assert_eq!(blank.finish, ProbeFinish::Stop);
        let exact_other = ProbeResponse::from_host_text("ok", "STOP");
        assert_eq!(exact_other.finish, ProbeFinish::Other);
    }

    #[test]
    fn from_host_text_with_usage() {
        let usage = ProbeUsage {
            prompt_tokens: Some(3),
            completion_tokens: Some(7),
            reasoning_tokens: None,
        };
        let resp = ProbeResponse::from_host_text("ok", "stop").with_usage(usage.clone());
        assert_eq!(resp.finish, ProbeFinish::Stop);
        assert_eq!(resp.usage, Some(usage));
    }

    const FIELD_CLASSES: &[&str] = &[
        "suite writes it",
        "host-only",
        "copied onto ProbeResult",
        "consumed by one grader and not stored",
        "scoring input, not a card field",
    ];

    const REQUEST_FIELDS: &[(&str, &str)] = &[
        ("messages", "suite writes it"),
        ("tools", "suite writes it"),
        ("model", "suite writes it"),
        ("temperature", "suite writes it"),
        ("max_tokens", "suite writes it"),
        ("cache", "suite writes it"),
    ];

    const MESSAGE_FIELDS: &[(&str, &str)] = &[
        ("role", "suite writes it"),
        ("content", "suite writes it"),
        ("tool_calls", "suite writes it"),
        ("tool_call_id", "suite writes it"),
        ("cache_breakpoint", "host-only"),
    ];

    const RESPONSE_FIELDS: &[(&str, &str)] = &[
        ("text", "scoring input, not a card field"),
        ("tool_calls", "scoring input, not a card field"),
        ("finish", "scoring input, not a card field"),
        ("usage", "consumed by one grader and not stored"),
        ("encode_loss", "copied onto ProbeResult"),
    ];

    #[test]
    fn wire_fields_are_classified() {
        let client = include_str!("client.rs");
        assert_classified(
            "ProbeRequest",
            &struct_fields(client, "ProbeRequest"),
            REQUEST_FIELDS,
        );
        assert_classified(
            "ProbeMessage",
            &struct_fields(client, "ProbeMessage"),
            MESSAGE_FIELDS,
        );
        assert_classified(
            "ProbeResponse",
            &struct_fields(client, "ProbeResponse"),
            RESPONSE_FIELDS,
        );

        let decoy = "pub struct ProbeRequest {\n    // pub extra: bool,\n    pub messages: Vec<()>,\n    /* pub tools: Vec<()>, */\n}\n";
        assert_eq!(
            struct_fields(decoy, "ProbeRequest"),
            vec!["messages".to_string()],
            "a comment must not add or hide a field"
        );

        let probes = include_str!("probes/mod.rs")
            .split("#[cfg(test)]")
            .next()
            .expect("probe production");
        let request_fn = fn_until(probes, "fn probe_request(", "fn extract_json_from_text");
        assert_eq!(
            literal_fields(request_fn, "ProbeRequest"),
            REQUEST_FIELDS
                .iter()
                .map(|(name, _)| (*name).to_string())
                .collect::<Vec<_>>(),
            "probe_request must write every ProbeRequest field"
        );

        let vision = include_str!("probes/vision.rs")
            .split("#[cfg(test)]")
            .next()
            .expect("vision production");
        let mut breakpoints = field_assignments(probes, "cache_breakpoint");
        breakpoints.extend(field_assignments(vision, "cache_breakpoint"));
        assert!(
            !breakpoints.is_empty(),
            "suite message builders must set cache_breakpoint"
        );
        assert!(
            breakpoints
                .iter()
                .all(|line| line == "cache_breakpoint: false"),
            "suite must not turn cache_breakpoint on: {breakpoints:?}"
        );

        let result_fields = struct_fields(
            include_str!("types.rs")
                .split("#[cfg(test)]")
                .next()
                .expect("types production"),
            "ProbeResult",
        );
        assert!(result_fields.iter().any(|name| name == "encode_loss"));
        assert!(result_fields.iter().all(|name| name != "usage"));

        let efficiency = include_str!("probes/token_efficiency.rs")
            .split("#[cfg(test)]")
            .next()
            .expect("token_efficiency production");
        let efficiency_body = rust_code(fn_from(efficiency, "fn probe_token_efficiency_opts"));
        assert!(
            efficiency_body.contains("response.usage"),
            "token_efficiency must read usage and not store it"
        );
    }

    fn assert_classified(kind: &str, got: &[String], expected: &[(&str, &str)]) {
        assert_eq!(
            got.len(),
            expected.len(),
            "{kind} field count changed; classify the new field in the expected list"
        );
        for (got_name, (want, label)) in got.iter().zip(expected.iter().copied()) {
            assert_eq!(got_name, want, "{kind}");
            assert!(
                FIELD_CLASSES.contains(&label),
                "{kind}.{want} class {label:?} is not one of {FIELD_CLASSES:?}"
            );
        }
    }

    fn struct_fields(src: &str, name: &str) -> Vec<String> {
        field_names(&rust_code(struct_body(src, name)))
    }

    fn struct_body<'a>(src: &'a str, name: &str) -> &'a str {
        let marker = format!("pub struct {name} {{");
        let start = src.find(&marker).unwrap_or_else(|| panic!("struct {name}"));
        let rest = &src[start + marker.len()..];
        let end = rest.find("\n}").unwrap_or_else(|| panic!("end of {name}"));
        &rest[..end]
    }

    fn field_names(body: &str) -> Vec<String> {
        let mut names = Vec::new();
        for line in body.lines() {
            let Some(rest) = line.trim().strip_prefix("pub ") else {
                continue;
            };
            let name = rest.split(':').next().unwrap_or("").trim();
            if is_ident(name) {
                names.push(name.to_string());
            }
        }
        names
    }

    fn literal_fields(src: &str, struct_name: &str) -> Vec<String> {
        let code = rust_code(src);
        let marker = format!("{struct_name} {{");
        let start = code
            .find(&marker)
            .unwrap_or_else(|| panic!("literal {struct_name}"));
        let rest = &code[start + marker.len()..];
        let body = until_close(rest, struct_name);
        let mut names = Vec::new();
        for line in body.lines() {
            let trimmed = line.trim().trim_end_matches(',');
            if trimmed.is_empty() {
                continue;
            }
            let name = trimmed.split(':').next().unwrap_or("").trim();
            if is_ident(name) {
                names.push(name.to_string());
            }
        }
        names
    }

    fn field_assignments(src: &str, field: &str) -> Vec<String> {
        let mut found = Vec::new();
        let prefix = format!("{field}:");
        for line in rust_code(src).lines() {
            let trimmed = line.trim().trim_end_matches(',').trim();
            if trimmed.starts_with(&prefix) {
                found.push(trimmed.to_string());
            }
        }
        found
    }

    fn fn_until<'a>(src: &'a str, start_needle: &str, end_needle: &str) -> &'a str {
        let start = src
            .find(start_needle)
            .unwrap_or_else(|| panic!("{start_needle}"));
        let rest = &src[start..];
        let end = rest
            .find(end_needle)
            .unwrap_or_else(|| panic!("{end_needle}"));
        &rest[..end]
    }

    fn fn_from<'a>(src: &'a str, start_needle: &str) -> &'a str {
        let start = src
            .find(start_needle)
            .unwrap_or_else(|| panic!("{start_needle}"));
        &src[start..]
    }

    fn until_close<'a>(rest: &'a str, name: &str) -> &'a str {
        let mut offset = 0;
        for line in rest.split_inclusive('\n') {
            if line.trim() == "}" {
                return &rest[..offset];
            }
            offset += line.len();
        }
        panic!("no close brace for {name}");
    }

    fn is_ident(name: &str) -> bool {
        let mut chars = name.chars();
        let Some(first) = chars.next() else {
            return false;
        };
        (first == '_' || first.is_ascii_alphabetic())
            && chars.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
    }

    /// Comments are not fields. String text is blanked so a quote is not a field.
    fn rust_code(src: &str) -> String {
        let bytes = src.as_bytes();
        let mut out = String::with_capacity(src.len());
        let mut index = 0;
        while index < bytes.len() {
            if bytes[index] == b'/' && index + 1 < bytes.len() && bytes[index + 1] == b'/' {
                index += 2;
                while index < bytes.len() && bytes[index] != b'\n' {
                    index += 1;
                }
                continue;
            }
            if bytes[index] == b'/' && index + 1 < bytes.len() && bytes[index + 1] == b'*' {
                index += 2;
                while index + 1 < bytes.len() && !(bytes[index] == b'*' && bytes[index + 1] == b'/')
                {
                    index += 1;
                }
                index = if index + 1 < bytes.len() {
                    index + 2
                } else {
                    bytes.len()
                };
                continue;
            }
            if bytes[index] == b'"' {
                index += 1;
                while index < bytes.len() {
                    if bytes[index] == b'\\' {
                        index += 1;
                        if index < bytes.len() {
                            index += 1;
                        }
                        continue;
                    }
                    if bytes[index] == b'"' {
                        index += 1;
                        break;
                    }
                    index += 1;
                }
                out.push_str("\"\"");
                continue;
            }
            let ch = src[index..].chars().next().expect("char");
            out.push(ch);
            index += ch.len_utf8();
        }
        out
    }
}
