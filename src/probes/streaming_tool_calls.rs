//! Streaming tool-call probe.
//!
//! Tests whether the model can emit tool calls via the streaming API
//! without producing malformed argument chunks. Models that fail this
//! should use non-streaming for tool-call turns.

use std::time::Duration;

use crate::ProbeError;
use crate::client::{ProbeClient, ProbeFinish, ProbeStreamChunk};
use crate::types::{ProbeResult, classify};
use futures::StreamExt;

use super::{nonempty_string_arg_any, refuse_truncated_incomplete_text, tool, user_text};

const FORCEFUL_READ_FILE: &str = "Immediately call the read_file tool with path /tmp/test.txt. Do not describe what you would do. Do not ask for confirmation.";

/// One streaming probe call, including a body that keeps sending bytes.
/// Longer than wiremux's 120s idle read, and not applied to other probes.
pub(crate) const STREAMING_PROBE_DEADLINE: Duration = Duration::from_secs(180);

/// Probe whether the model can stream tool calls reliably.
///
/// Sends a streaming request with a simple tool and checks whether
/// the streamed chunks assemble into a valid tool call.
///
/// Scoring:
/// - `1.0` - stream completed, tool call name and JSON `path` as a string
/// - `0.5` - stream completed with tool call name but malformed args or non-string `path`
/// - `0.0` - stream completed with no tool call chunks
///
/// Stream setup, timeout, 429, or other `stream_chat` errors are returned as
/// [`Err`], not Weak. A completed stream with no tool calls is still Weak.
/// `Finished { Length }` plus a score below Strong is Transient (truncated),
/// not a 30-day Weak/Medium card. Missing `Finished` is treated as Stop.
#[allow(dead_code)] // runner calls the opts wrapper
pub async fn probe_streaming_tool_calls<C: ProbeClient>(
    llm: &C,
) -> Result<ProbeResult, ProbeError> {
    probe_streaming_tool_calls_opts(llm, super::ProbeCallOpts::default()).await
}

pub(crate) async fn probe_streaming_tool_calls_opts<C: ProbeClient>(
    llm: &C,
    opts: super::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
    probe_streaming_tool_calls_deadline(llm, opts, STREAMING_PROBE_DEADLINE).await
}

pub(crate) async fn probe_streaming_tool_calls_deadline<C: ProbeClient>(
    llm: &C,
    opts: super::ProbeCallOpts<'_>,
    deadline: Duration,
) -> Result<ProbeResult, ProbeError> {
    let start = tokio::time::Instant::now();
    let tool_spec = tool(
        "read_file",
        "Read the contents of a file at the given path.",
        serde_json::json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The file path to read"
                }
            },
            "required": ["path"]
        }),
    );

    let request = super::probe_request(
        vec![user_text(FORCEFUL_READ_FILE)],
        vec![tool_spec],
        llm.model_id().to_string(),
        Some(0.0),
        Some(256),
        opts.cache,
    );

    let mut stream = std::pin::pin!(llm.stream_chat(request));

    let mut slots: std::collections::HashMap<u32, (Option<String>, String)> =
        std::collections::HashMap::new();
    let mut best_read_file: Option<Result<bool, ()>> = None;
    let mut last_read_file_args = String::new();
    let mut got_other_tool = false;
    let mut got_any_chunk = false;
    let mut finish = ProbeFinish::Stop;
    let mut refusal_text = String::new();
    let mut encode_loss = Vec::new();

    // The clock starts once per call. A later chunk does not reset it.
    loop {
        let left = deadline.saturating_sub(start.elapsed());
        if left.is_zero() {
            return Err(ProbeError::Transient(
                "streaming probe deadline exceeded".into(),
            ));
        }
        match tokio::time::timeout(left, stream.next()).await {
            Err(_elapsed) => {
                return Err(ProbeError::Transient(
                    "streaming probe deadline exceeded".into(),
                ));
            }
            Ok(None) => break,
            Ok(Some(Err(err))) => {
                // Timeout, 429, transport, or setup failure is not a
                // completed Weak capability result.
                return Err(err);
            }
            Ok(Some(Ok(chunk))) => {
                if !matches!(chunk, ProbeStreamChunk::EncodeLoss { .. }) {
                    got_any_chunk = true;
                }
                match &chunk {
                    ProbeStreamChunk::EncodeLoss { lines } => {
                        encode_loss.extend(lines.iter().cloned());
                    }
                    ProbeStreamChunk::Finished { finish: reason } => {
                        finish = *reason;
                    }
                    ProbeStreamChunk::ToolCallStart { name, index, .. } => {
                        let slot = slots.entry(*index).or_insert((None, String::new()));
                        if !name.is_empty() {
                            if slot.0.as_deref() == Some("read_file") && !slot.1.is_empty() {
                                flush_read_file_args(
                                    &slot.0,
                                    &slot.1,
                                    &mut best_read_file,
                                    &mut last_read_file_args,
                                );
                                slot.1.clear();
                            }
                            slot.0 = Some(name.clone());
                            if name != "read_file" {
                                got_other_tool = true;
                            }
                        }
                    }
                    ProbeStreamChunk::ToolCallArgDelta { delta, index } => {
                        let slot = slots.entry(*index).or_insert((None, String::new()));
                        if slot.0.as_deref() == Some("read_file") {
                            slot.1.push_str(delta);
                        }
                    }
                    ProbeStreamChunk::TextDelta { text } => {
                        refusal_text.push_str(text);
                    }
                    ProbeStreamChunk::ToolCallEnd => {
                        // No index on this chunk. Flush only a lone open slot so
                        // a parallel call can keep receiving argument deltas.
                        if slots.len() <= 1 {
                            for (name, args) in slots.values() {
                                flush_read_file_args(
                                    name,
                                    args,
                                    &mut best_read_file,
                                    &mut last_read_file_args,
                                );
                            }
                            slots.clear();
                        }
                    }
                }
            }
        }
    }
    for (name, args) in slots.values() {
        flush_read_file_args(name, args, &mut best_read_file, &mut last_read_file_args);
    }

    if finish == ProbeFinish::Malformed && best_read_file.is_none() && !got_other_tool {
        return Err(ProbeError::Llm("malformed_function_call".into()));
    }

    let (score, details) = if !got_any_chunk {
        (0.0, "Stream produced no chunks".to_string())
    } else if let Some(parsed) = best_read_file {
        match parsed {
            Ok(true) => (
                1.0,
                "Streaming tool call with valid JSON arguments".to_string(),
            ),
            Ok(false) => (
                0.5,
                "Tool call name streamed but path is not a string".to_string(),
            ),
            Err(()) => (
                0.5,
                format!(
                    "Tool call name streamed but arguments malformed: {:?}",
                    super::utf8_prefix(&last_read_file_args, 80)
                ),
            ),
        }
    } else if got_other_tool {
        (0.5, "Streamed a tool name other than read_file".to_string())
    } else {
        (
            0.0,
            "Stream completed but no tool call chunks received".to_string(),
        )
    };

    refuse_truncated_incomplete_text(finish, score, &refusal_text)?;
    Ok(ProbeResult {
        name: "streaming_tool_calls".to_string(),
        score,
        max_score: 1.0,
        level: classify(score),
        details,

        encode_loss,
    })
}

fn parsed_string_path(args: &str) -> Result<bool, serde_json::Error> {
    let value: serde_json::Value = serde_json::from_str(args)?;
    Ok(value
        .as_object()
        .is_some_and(|o| nonempty_string_arg_any(o, &["path", "file_path"])))
}

fn flush_read_file_args(
    current_name: &Option<String>,
    current_args: &str,
    best: &mut Option<Result<bool, ()>>,
    last_args: &mut String,
) {
    if current_name.as_deref() != Some("read_file") {
        return;
    }
    last_args.clear();
    last_args.push_str(current_args);
    let parsed = parsed_string_path(current_args).map_err(|_| ());
    *best = match (*best, parsed) {
        (Some(Ok(true)), _) | (_, Ok(true)) => Some(Ok(true)),
        (Some(Ok(false)), _) | (_, Ok(false)) => Some(Ok(false)),
        (Some(Err(())), _) | (_, Err(())) => Some(Err(())),
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::{ProbeFinish, ProbeRequest, ProbeResponse, ProbeStreamChunk};
    use crate::probes::test_support::request_user_text;
    use crate::types::CapabilityLevel;
    use futures::Stream;

    struct StreamMockLlm {
        chunks: std::sync::Mutex<Option<Vec<Result<ProbeStreamChunk, ProbeError>>>>,
        requests: std::sync::Mutex<Vec<ProbeRequest>>,
    }

    impl StreamMockLlm {
        fn new(chunks: Vec<Result<ProbeStreamChunk, ProbeError>>) -> Self {
            Self {
                chunks: std::sync::Mutex::new(Some(chunks)),
                requests: std::sync::Mutex::new(Vec::new()),
            }
        }
    }

    impl ProbeClient for StreamMockLlm {
        async fn chat(&self, req: ProbeRequest) -> Result<ProbeResponse, ProbeError> {
            self.requests.lock().expect("lock").push(req);
            Err(ProbeError::Transient("not used".into()))
        }

        fn stream_chat(
            &self,
            req: ProbeRequest,
        ) -> impl Stream<Item = Result<ProbeStreamChunk, ProbeError>> + Send {
            self.requests.lock().expect("lock").push(req);
            let chunks = self.chunks.lock().unwrap().take().unwrap_or_default();
            futures::stream::iter(chunks)
        }

        fn model_id(&self) -> &str {
            "test-model"
        }

        fn provider(&self) -> &str {
            "test-provider"
        }
    }

    #[tokio::test]
    async fn streaming_prompt_is_forceful() {
        let llm = StreamMockLlm::new(vec![
            Ok(ProbeStreamChunk::ToolCallStart {
                id: "call_1".to_string(),
                name: "read_file".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallArgDelta {
                delta: "{\"path\":\"/tmp/test.txt\"}".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallEnd),
        ]);
        let _ = probe_streaming_tool_calls(&llm).await.unwrap();
        let rec = llm.requests.lock().expect("lock");
        assert_eq!(rec.len(), 1);
        let user = request_user_text(&rec[0]);
        assert!(user.contains("Immediately call"), "{user}");
        assert!(user.contains("Do not describe what you would do"), "{user}");
        assert!(user.contains("Do not ask for confirmation"), "{user}");
    }

    #[tokio::test]
    async fn streaming_strong_for_valid_tool_call() {
        let llm = StreamMockLlm::new(vec![
            Ok(ProbeStreamChunk::ToolCallStart {
                id: "call_1".to_string(),
                name: "read_file".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallArgDelta {
                delta: "{\"path\":".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallArgDelta {
                delta: "\"/tmp/test.txt\"}".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallEnd),
        ]);
        let result = probe_streaming_tool_calls(&llm).await.unwrap();
        assert_eq!(result.score, 1.0);
    }

    #[tokio::test]
    async fn streaming_read_file_does_not_inherit_other_tool_path() {
        let llm = StreamMockLlm::new(vec![
            Ok(ProbeStreamChunk::ToolCallStart {
                id: "c0".to_string(),
                name: "read_file".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallEnd),
            Ok(ProbeStreamChunk::ToolCallStart {
                id: "c1".to_string(),
                name: "write_file".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallArgDelta {
                delta: r#"{"path":"/tmp/test.txt"}"#.to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallEnd),
        ]);
        let result = probe_streaming_tool_calls(&llm).await.unwrap();
        assert_ne!(
            result.level,
            CapabilityLevel::Strong,
            "path from write_file must not make empty read_file Strong: {result:?}"
        );
        assert_eq!(result.score, 0.5);
        assert_eq!(result.level, CapabilityLevel::Medium);
    }

    #[tokio::test]
    async fn streaming_routes_arg_delta_by_index() {
        let llm = StreamMockLlm::new(vec![
            Ok(ProbeStreamChunk::ToolCallStart {
                id: "c0".to_string(),
                name: "read_file".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallStart {
                id: "c1".to_string(),
                name: "write_file".to_string(),
                index: 1,
            }),
            Ok(ProbeStreamChunk::ToolCallArgDelta {
                delta: r#"{"path":"/tmp/test.txt"}"#.to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallArgDelta {
                delta: r#"{"path":"/tmp/other.txt"}"#.to_string(),
                index: 1,
            }),
        ]);
        let result = probe_streaming_tool_calls(&llm).await.unwrap();
        assert_eq!(
            result.score, 1.0,
            "index-0 read_file args must not mix into write_file: {result:?}"
        );
    }

    #[tokio::test]
    async fn streaming_parallel_end_keeps_later_read_file_args() {
        let llm = StreamMockLlm::new(vec![
            Ok(ProbeStreamChunk::ToolCallStart {
                id: "c0".to_string(),
                name: "read_file".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallStart {
                id: "c1".to_string(),
                name: "write_file".to_string(),
                index: 1,
            }),
            Ok(ProbeStreamChunk::ToolCallArgDelta {
                delta: r#"{"path":"#.to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallEnd),
            Ok(ProbeStreamChunk::ToolCallArgDelta {
                delta: r#""/tmp/test.txt"}"#.to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallEnd),
        ]);
        let result = probe_streaming_tool_calls(&llm).await.unwrap();
        assert_eq!(result.score, 1.0, "{result:?}");
    }

    #[tokio::test]
    async fn streaming_wrong_name_with_string_path_is_not_strong() {
        let llm = StreamMockLlm::new(vec![
            Ok(ProbeStreamChunk::ToolCallStart {
                id: "call_1".to_string(),
                name: "write_file".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallArgDelta {
                delta: "{\"path\":\"/tmp/test.txt\"}".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallEnd),
        ]);
        let result = probe_streaming_tool_calls(&llm).await.unwrap();
        assert_eq!(result.score, 0.5);
        assert_ne!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn streaming_empty_or_whitespace_path_is_not_strong() {
        for args in [r#"{"path":""}"#, r#"{"path":" "}"#, r#"{"path":"\n"}"#] {
            let llm = StreamMockLlm::new(vec![
                Ok(ProbeStreamChunk::ToolCallStart {
                    id: "call_1".to_string(),
                    name: "read_file".to_string(),
                    index: 0,
                }),
                Ok(ProbeStreamChunk::ToolCallArgDelta {
                    delta: args.to_string(),
                    index: 0,
                }),
                Ok(ProbeStreamChunk::ToolCallEnd),
            ]);
            let result = probe_streaming_tool_calls(&llm).await.unwrap();
            assert_ne!(
                result.level,
                CapabilityLevel::Strong,
                "empty/whitespace path must not be Strong: {args}"
            );
            assert_eq!(result.score, 0.5, "path args={args}");
            assert_eq!(result.level, CapabilityLevel::Medium, "path args={args}");
        }
    }

    #[tokio::test]
    async fn streaming_file_path_alias_is_strong() {
        let llm = StreamMockLlm::new(vec![
            Ok(ProbeStreamChunk::ToolCallStart {
                id: "call_1".to_string(),
                name: "read_file".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallArgDelta {
                delta: "{\"file_path\":\"/tmp/test.txt\"}".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallEnd),
        ]);
        let result = probe_streaming_tool_calls(&llm).await.unwrap();
        assert_eq!(
            result.score, 1.0,
            "JSON file_path alias must score Strong: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn streaming_numeric_path_is_not_strong() {
        let llm = StreamMockLlm::new(vec![
            Ok(ProbeStreamChunk::ToolCallStart {
                id: "call_1".to_string(),
                name: "read_file".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallArgDelta {
                delta: "{\"path\":1}".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallEnd),
        ]);
        let result = probe_streaming_tool_calls(&llm).await.unwrap();
        assert_ne!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.score, 0.5);
        assert_eq!(result.level, CapabilityLevel::Medium);
    }

    #[tokio::test]
    async fn streaming_medium_for_malformed_args() {
        let llm = StreamMockLlm::new(vec![
            Ok(ProbeStreamChunk::ToolCallStart {
                id: "call_1".to_string(),
                name: "read_file".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallArgDelta {
                delta: "{\"path\": broken".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallEnd),
        ]);
        let result = probe_streaming_tool_calls(&llm).await.unwrap();
        assert_eq!(result.score, 0.5);
    }

    #[tokio::test]
    async fn streaming_malformed_with_no_tool_chunks_is_llm_error() {
        let llm = StreamMockLlm::new(vec![
            Ok(ProbeStreamChunk::TextDelta {
                text: String::new(),
            }),
            Ok(ProbeStreamChunk::Finished {
                finish: ProbeFinish::Malformed,
            }),
        ]);
        let err = probe_streaming_tool_calls(&llm)
            .await
            .expect_err("malformed stream is a completed tool failure");
        assert!(
            matches!(&err, ProbeError::Llm(msg) if msg.contains("malformed_function_call")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn streaming_weak_for_no_tool_chunks() {
        let llm = StreamMockLlm::new(vec![Ok(ProbeStreamChunk::TextDelta {
            text: "I would read the file".to_string(),
        })]);
        let result = probe_streaming_tool_calls(&llm).await.unwrap();
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn streaming_length_text_only_is_transient() {
        let llm = StreamMockLlm::new(vec![
            Ok(ProbeStreamChunk::TextDelta {
                text: "I will call read_file...".to_string(),
            }),
            Ok(ProbeStreamChunk::Finished {
                finish: ProbeFinish::Length,
            }),
        ]);
        let result = probe_streaming_tool_calls(&llm).await;
        assert!(
            matches!(result, Err(ProbeError::Transient(_))),
            "Length with no tool call must be Transient, not 30-day Weak; got {result:?}"
        );
    }

    #[tokio::test]
    async fn streaming_length_incomplete_args_is_transient() {
        let llm = StreamMockLlm::new(vec![
            Ok(ProbeStreamChunk::ToolCallStart {
                id: "call_1".to_string(),
                name: "read_file".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallArgDelta {
                delta: "{\"path\":".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallEnd),
            Ok(ProbeStreamChunk::Finished {
                finish: ProbeFinish::Length,
            }),
        ]);
        let result = probe_streaming_tool_calls(&llm).await;
        assert!(
            matches!(result, Err(ProbeError::Transient(_))),
            "Length plus incomplete args must be Transient, not 30-day Medium; got {result:?}"
        );
    }

    #[tokio::test]
    async fn streaming_length_complete_call_stays_strong() {
        let llm = StreamMockLlm::new(vec![
            Ok(ProbeStreamChunk::ToolCallStart {
                id: "call_1".to_string(),
                name: "read_file".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallArgDelta {
                delta: "{\"path\":\"/tmp/test.txt\"}".to_string(),
                index: 0,
            }),
            Ok(ProbeStreamChunk::ToolCallEnd),
            Ok(ProbeStreamChunk::Finished {
                finish: ProbeFinish::Length,
            }),
        ]);
        let result = probe_streaming_tool_calls(&llm).await.unwrap();
        assert_eq!(result.score, 1.0);
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn streaming_stop_text_only_stays_weak() {
        let llm = StreamMockLlm::new(vec![
            Ok(ProbeStreamChunk::TextDelta {
                text: "I would read the file".to_string(),
            }),
            Ok(ProbeStreamChunk::Finished {
                finish: ProbeFinish::Stop,
            }),
        ]);
        let result = probe_streaming_tool_calls(&llm).await.unwrap();
        assert_eq!(result.score, 0.0);
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn streaming_timeout_before_chunks_is_err_not_weak() {
        let llm = StreamMockLlm::new(vec![Err(ProbeError::Transient("timeout".into()))]);
        let result = probe_streaming_tool_calls(&llm).await;
        assert!(
            result.is_err(),
            "timeout before chunks must be Err, not a completed Weak score; got {result:?}"
        );
        let err = result.expect_err("timeout before chunks");
        assert!(
            err.to_string().contains("timeout"),
            "error should preserve the timeout: {err}"
        );
    }

    #[tokio::test]
    async fn streaming_rate_limit_before_chunks_is_err_not_weak() {
        let llm = StreamMockLlm::new(vec![Err(ProbeError::RateLimit {
            retry_after: None,
            message: String::new(),
        })]);
        let result = probe_streaming_tool_calls(&llm).await;
        assert!(
            result.is_err(),
            "429 before chunks must be Err, not a completed Weak score; got {result:?}"
        );
    }

    #[tokio::test]
    async fn streaming_text_then_terminal_error_is_err_not_weak() {
        let llm = StreamMockLlm::new(vec![
            Ok(ProbeStreamChunk::TextDelta {
                text: "hi".to_string(),
            }),
            Err(ProbeError::Transient(
                "upstream stream ended before a terminal event".into(),
            )),
        ]);
        let err = probe_streaming_tool_calls(&llm)
            .await
            .expect_err("text then a stream error must not score Weak");
        assert!(err.to_string().contains("upstream stream ended"), "{err}");
    }

    struct ChattyStream {
        chunks: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl ProbeClient for ChattyStream {
        async fn chat(&self, _req: ProbeRequest) -> Result<ProbeResponse, ProbeError> {
            Err(ProbeError::Transient("not used".into()))
        }

        fn stream_chat(
            &self,
            _req: ProbeRequest,
        ) -> impl Stream<Item = Result<ProbeStreamChunk, ProbeError>> + Send {
            let chunks = std::sync::Arc::clone(&self.chunks);
            futures::stream::unfold(chunks, |chunks| async move {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                chunks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Some((
                    Ok(ProbeStreamChunk::TextDelta {
                        text: "x".to_string(),
                    }),
                    chunks,
                ))
            })
        }

        fn model_id(&self) -> &str {
            "m"
        }

        fn provider(&self) -> &str {
            "ollama"
        }
    }

    #[tokio::test]
    async fn streaming_probe_deadline_stops_a_chatty_stream() {
        let chunks = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let llm = ChattyStream {
            chunks: std::sync::Arc::clone(&chunks),
        };
        let started = std::time::Instant::now();
        let outer = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            probe_streaming_tool_calls_deadline(
                &llm,
                super::super::ProbeCallOpts::default(),
                std::time::Duration::from_millis(200),
            ),
        )
        .await;
        let result = outer.expect("chatty stream must return");
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "chatty stream ran for {elapsed:?}"
        );
        match result {
            Err(ProbeError::Transient(msg)) => {
                assert!(msg.contains("streaming probe deadline exceeded"), "{msg}");
            }
            other => panic!("expected deadline Transient, got {other:?}"),
        }
        assert!(
            chunks.load(std::sync::atomic::Ordering::Relaxed) >= 2,
            "chunks kept arriving: {}",
            chunks.load(std::sync::atomic::Ordering::Relaxed)
        );
    }

    #[test]
    fn streaming_probe_deadline_is_180_seconds() {
        assert_eq!(
            STREAMING_PROBE_DEADLINE,
            std::time::Duration::from_secs(180)
        );
    }

    #[test]
    fn streaming_opts_passes_the_named_deadline() {
        fn fn_until_next<'a>(prod: &'a str, name: &str) -> &'a str {
            let start_at = prod.find(name).unwrap_or_else(|| panic!("{name}"));
            let after_name = start_at + name.len();
            let rel = prod[after_name..]
                .find("fn ")
                .unwrap_or_else(|| panic!("next fn after {name}"));
            &prod[start_at..after_name + rel]
        }

        let prod = include_str!("streaming_tool_calls.rs")
            .split("mod tests")
            .next()
            .expect("production");
        let opts = fn_until_next(prod, "fn probe_streaming_tool_calls_opts");
        let deadline = fn_until_next(prod, "fn probe_streaming_tool_calls_deadline");
        assert!(
            opts.contains("probe_streaming_tool_calls_deadline("),
            "{opts}"
        );
        assert!(opts.contains("STREAMING_PROBE_DEADLINE"), "{opts}");
        assert!(!opts.contains("stream.next()"), "{opts}");
        assert!(deadline.contains("tokio::time::timeout"), "{deadline}");
        assert!(deadline.contains("stream.next()"), "{deadline}");
        assert!(
            !prod.contains("while let Some(chunk_result) = stream.next().await"),
            "old loop still in production"
        );
    }
}
