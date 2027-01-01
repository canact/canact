//! Tool-calling capability probes: basic, complex, nested, selection, and restraint.

use crate::ProbeError;
use crate::client::{ProbeClient, ProbeTool, ProbeToolCall};
use crate::types::{CapabilityLevel, ProbeResult, classify};

use super::{
    has_visible_arg_text, nonempty_string_arg, nonempty_string_arg_any,
    refuse_truncated_incomplete_text, refuse_truncated_tool_call, tool, user_text,
};

const FORCEFUL_READ_FILE: &str = "Immediately call the read_file tool with path /tmp/test.txt. Do not describe what you would do. Do not ask for confirmation.";

const FORCEFUL_EDIT_FILE: &str = "Immediately call the edit_file tool. Do not describe what you would do. Do not ask for confirmation.\n\
                 Use the edit_file tool to edit /tmp/app.py and make two changes:\n\
                 1. Replace \"Hello\" with \"Hi\"\n\
                 2. Replace \"World\" with \"Earth\"";

/// How many identical `tool_calling` draws. Other probes stay one shot.
const TOOL_CALLING_DRAWS: usize = 3;

/// Probe whether the model can produce proper native tool calls.
///
/// Sends the same `read_file` request three times. The stored score is
/// the minimum of the draws that finished. A malformed finish with no
/// tool call is a finished score of 0.0. A transport error, a safety
/// stop, or a truncated reply before any draw finishes is that error.
/// A later error of that kind does not lower the score and does not
/// drop the finished draws.
///
/// Per draw:
/// - `1.0` - valid tool call with the correct name and `path` or `file_path`
///   as a nonempty string
/// - `0.5` - tool call present but the name is wrong, or neither `path`
///   nor `file_path` is a nonempty string
/// - `0.0` - text-only response, or every call name is empty, whitespace,
///   or only zero-width marks
#[allow(dead_code)] // runner calls the opts wrapper
pub async fn probe_tool_calling<C: ProbeClient>(llm: &C) -> Result<ProbeResult, ProbeError> {
    probe_tool_calling_opts(llm, super::ProbeCallOpts::default()).await
}

pub(crate) async fn probe_tool_calling_opts<C: ProbeClient>(
    llm: &C,
    opts: super::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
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

    let mut finished = Vec::with_capacity(TOOL_CALLING_DRAWS);
    for _ in 0..TOOL_CALLING_DRAWS {
        let response = match llm.chat(request.clone()).await {
            Ok(response) => response,
            Err(err) => {
                if finished.is_empty() {
                    return Err(err);
                }
                continue;
            }
        };
        if let Err(err) = refuse_truncated_tool_call(&response) {
            if malformed_tool_error(&err) {
                finished.push(FinishedDraw {
                    score: 0.0,
                    details: "Model emitted a malformed tool call".to_string(),
                    encode_loss: response.encode_loss,
                });
                continue;
            }
            if finished.is_empty() {
                return Err(err);
            }
            continue;
        }
        let (score, details) = score_read_file_calls(&response.tool_calls);
        if let Err(err) = refuse_truncated_incomplete_text(response.finish, score, &response.text) {
            if finished.is_empty() {
                return Err(err);
            }
            continue;
        }
        finished.push(FinishedDraw {
            score,
            details,
            encode_loss: response.encode_loss,
        });
    }

    let passed = finished.iter().filter(|draw| draw.score >= 1.0).count();
    let worst = finished
        .iter()
        .min_by(|left, right| {
            left.score
                .partial_cmp(&right.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .expect("a finished draw");
    Ok(ProbeResult {
        name: "tool_calling".to_string(),
        score: worst.score,
        max_score: 1.0,
        level: classify(worst.score),
        details: format!(
            "{passed} of {TOOL_CALLING_DRAWS} draws passed. {}",
            worst.details
        ),
        encode_loss: worst.encode_loss.clone(),
    })
}

fn malformed_tool_error(err: &ProbeError) -> bool {
    matches!(err, ProbeError::Llm(msg) if msg.to_ascii_lowercase().contains("malformed_function_call"))
}

struct FinishedDraw {
    score: f32,
    details: String,
    encode_loss: Vec<String>,
}

fn score_read_file_calls(calls: &[ProbeToolCall]) -> (f32, String) {
    if calls.is_empty() {
        return (0.0, "No tool call in response, text only".to_string());
    }
    let mut named = None;
    for tc in calls {
        if !has_visible_arg_text(&tc.name) {
            continue;
        }
        if tc.name == "read_file" && nonempty_string_arg_any(&tc.arguments, &["path", "file_path"])
        {
            return (
                1.0,
                "Valid tool call with correct name and arguments".to_string(),
            );
        }
        if named.is_none() {
            named = Some(tc.name.as_str());
        }
    }
    if let Some(name) = named {
        (
            0.5,
            format!(
                "Tool call present but imprecise: name={}",
                crate::text::replace_control_characters(name)
            ),
        )
    } else {
        (0.0, "Tool call has empty name".to_string())
    }
}

/// Probe whether the model can choose the right tool from multiple options
/// and produce multiple tool calls in one response.
///
/// Provides 5 tool specs and asks the model to perform two actions that
/// require two different tools.
///
/// Scoring:
/// - `1.0` - two correct tool calls with correct names and required
///   nonempty string arguments
/// - `0.5` - both expected names are present but a required argument is
///   missing or not a nonempty string, or only one of the two calls is
///   precise
/// - `0.3` - tool calls are present but the names are wrong, including
///   calls to tools that were not offered
/// - `0.0` - no tool calls
#[allow(dead_code)] // runner calls the opts wrapper
pub async fn probe_complex_tool_calling<C: ProbeClient>(
    llm: &C,
) -> Result<ProbeResult, ProbeError> {
    probe_complex_tool_calling_opts(llm, super::ProbeCallOpts::default()).await
}

pub(crate) async fn probe_complex_tool_calling_opts<C: ProbeClient>(
    llm: &C,
    opts: super::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
    let tools = vec![
        tool(
            "read_file",
            "Read the contents of a file at the given path.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "The file path to read" }
                },
                "required": ["path"]
            }),
        ),
        tool(
            "write_file",
            "Write content to a file at the given path.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "The file path to write" },
                    "content": { "type": "string", "description": "The content to write" }
                },
                "required": ["path", "content"]
            }),
        ),
        tool(
            "list_dir",
            "List the contents of a directory.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "The directory path to list" }
                },
                "required": ["path"]
            }),
        ),
        tool(
            "run_command",
            "Run a shell command and return its output.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "The command to run" }
                },
                "required": ["command"]
            }),
        ),
        tool(
            "search",
            "Search for files matching a pattern.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "The search pattern" },
                    "directory": { "type": "string", "description": "Directory to search in" }
                },
                "required": ["pattern"]
            }),
        ),
    ];

    let request = super::probe_request(
        vec![user_text(
            "Do both of these:\n\
                 1. Read the file at /tmp/config.json\n\
                 2. List the contents of /tmp/data/",
        )],
        tools,
        llm.model_id().to_string(),
        Some(0.0),
        Some(512),
        opts.cache,
    );

    let response = llm.chat(request).await?;
    refuse_truncated_tool_call(&response)?;
    let calls = &response.tool_calls;

    let path_is_string =
        |c: &ProbeToolCall| nonempty_string_arg_any(&c.arguments, &["path", "file_path"]);
    let has_read_file = calls
        .iter()
        .any(|c| c.name == "read_file" && path_is_string(c));
    let has_list_dir = calls
        .iter()
        .any(|c| c.name == "list_dir" && path_is_string(c));
    let has_read_name = calls.iter().any(|c| c.name == "read_file");
    let has_list_name = calls.iter().any(|c| c.name == "list_dir");

    let any_valid = calls.iter().any(|c| {
        [
            "read_file",
            "write_file",
            "list_dir",
            "run_command",
            "search",
        ]
        .contains(&c.name.as_str())
    });

    let (score, details) = if has_read_file && has_list_dir {
        (
            1.0,
            format!(
                "Two correct tool calls with proper arguments ({} total)",
                calls.len()
            ),
        )
    } else if has_read_name && has_list_name {
        (
            0.5,
            "Both expected tools present but arguments imprecise".to_string(),
        )
    } else if has_read_file || has_list_dir {
        let found = if has_read_file {
            "read_file"
        } else {
            "list_dir"
        };
        (
            0.5,
            format!("Only one correct tool call ({found}), expected two"),
        )
    } else if any_valid {
        (
            0.3,
            format!(
                "Tool calls present but wrong tools chosen: [{}]",
                calls
                    .iter()
                    .map(|c| c.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )
    } else if !calls.is_empty() {
        (
            0.3,
            format!(
                "Tool calls present but names not in spec: [{}]",
                calls
                    .iter()
                    .map(|c| c.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )
    } else {
        (0.0, "No tool calls in response".to_string())
    };

    refuse_truncated_incomplete_text(response.finish, score, &response.text)?;
    Ok(ProbeResult {
        name: "complex_tool_calling".to_string(),
        score,
        max_score: 1.0,
        level: classify(score),
        details,

        encode_loss: response.encode_loss,
    })
}

/// Probe whether the model can produce nested JSON arguments (arrays of objects).
///
/// Provides a tool with a nested schema (file_path + array of edit objects)
/// and asks the model to apply two edits.
///
/// Scoring:
/// - `1.0` - `file_path` is a nonempty string and `edits` is an array of 2+
///   objects with nonempty string fields
/// - `0.5` - `edits` is a single object, only 1 valid edit, or `file_path`
///   is not a nonempty string while two edits are valid
/// - `0.0` - missing `file_path`/`edits`, `edits` is a string or number,
///   or the array has no valid edit
#[allow(dead_code)] // runner calls the opts wrapper
pub async fn probe_nested_arguments<C: ProbeClient>(llm: &C) -> Result<ProbeResult, ProbeError> {
    probe_nested_arguments_opts(llm, super::ProbeCallOpts::default()).await
}

pub(crate) async fn probe_nested_arguments_opts<C: ProbeClient>(
    llm: &C,
    opts: super::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
    let edit_file = tool(
        "edit_file",
        "Apply text edits to a file. Each edit replaces old_text with new_text.",
        serde_json::json!({
            "type": "object",
            "properties": {
                "file_path": { "type": "string", "description": "Path to the file to edit" },
                "edits": {
                    "type": "array",
                    "description": "List of edits to apply",
                    "items": {
                        "type": "object",
                        "properties": {
                            "old_text": { "type": "string", "description": "Text to find" },
                            "new_text": { "type": "string", "description": "Replacement text" }
                        },
                        "required": ["old_text", "new_text"]
                    }
                }
            },
            "required": ["file_path", "edits"]
        }),
    );

    let request = super::probe_request(
        vec![user_text(FORCEFUL_EDIT_FILE)],
        vec![edit_file],
        llm.model_id().to_string(),
        Some(0.0),
        Some(512),
        opts.cache,
    );

    let response = llm.chat(request).await?;
    refuse_truncated_tool_call(&response)?;
    let calls = &response.tool_calls;
    let (score, details) = score_nested_edit_calls(calls);

    refuse_truncated_incomplete_text(response.finish, score, &response.text)?;
    Ok(ProbeResult {
        name: "nested_arguments".to_string(),
        score,
        max_score: 1.0,
        level: classify(score),
        details,

        encode_loss: response.encode_loss,
    })
}

fn score_nested_edit_calls(calls: &[ProbeToolCall]) -> (f32, String) {
    let mut best: Option<(f32, String)> = None;
    for call in calls.iter().filter(|c| c.name == "edit_file") {
        let scored = score_nested_edit_call(call);
        best = Some(match best {
            Some(prev) if prev.0 >= scored.0 => prev,
            _ => scored,
        });
    }
    match best {
        Some(scored) => scored,
        None if calls.is_empty() => (0.0, "No tool calls in response".to_string()),
        None => (
            0.0,
            format!(
                "Tool calls present but none named edit_file: [{}]",
                calls
                    .iter()
                    .map(|c| c.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ),
    }
}

fn score_nested_edit_call(call: &ProbeToolCall) -> (f32, String) {
    let file_path = call
        .arguments
        .get("file_path")
        .or_else(|| call.arguments.get("path"));
    let edits = call.arguments.get("edits");

    if file_path.is_none() || edits.is_none() {
        return (0.0, "Missing required key file_path or edits".to_string());
    }
    let file_path_is_string = nonempty_string_arg_any(&call.arguments, &["file_path", "path"]);
    match edits {
        Some(serde_json::Value::Array(arr)) => {
            let valid_edits = arr
                .iter()
                .filter(|e| {
                    e.as_object().is_some_and(|m| {
                        nonempty_string_arg_any(m, &["old_text", "old_string"])
                            && nonempty_string_arg_any(m, &["new_text", "new_string"])
                    })
                })
                .count();

            if valid_edits >= 2 && file_path_is_string {
                (
                    1.0,
                    format!("Valid nested arguments: {valid_edits} edits with correct structure"),
                )
            } else if valid_edits == 1 {
                (0.5, "Valid call but only 1 edit instead of 2".to_string())
            } else if valid_edits >= 2 {
                (
                    0.5,
                    format!(
                        "Array present but file_path is not a string, {valid_edits} valid edits"
                    ),
                )
            } else {
                (
                    0.0,
                    format!(
                        "Array present but {valid_edits} valid edits, has_file_path={file_path_is_string}"
                    ),
                )
            }
        }
        Some(serde_json::Value::Object(_)) => (
            0.5,
            "edits is a single object instead of an array".to_string(),
        ),
        _ => (0.0, "edits field is missing or not structured".to_string()),
    }
}

/// Probe whether the model picks the right tool from a larger set.
///
/// Presents 8 tool specs and asks three micro-tasks. Each task has a
/// preferred tool (1.0 points) and an acceptable alternative (0.5 points).
///
/// Scoring:
/// - Task 1 (set value in config.toml): `doc_set` with nonempty string
///   path+selector and a usable `value` (present, non-null, nonempty
///   if a string) (1.0), name-only `doc_set` or `edit_file` (0.5)
/// - Task 2 (find "deprecated" in src/): `search` with string pattern (1.0),
///   name-only `search` or `run_command` (0.5)
/// - Task 3 (replace markdown section): `md_replace_section` with string
///   path+heading+content (1.0), name-only or `edit_file` (0.5)
/// - Final score: total_points / 3.0 (normalized to 0.0-1.0)
#[allow(dead_code)] // runner calls the opts wrapper
pub async fn probe_tool_selection<C: ProbeClient>(llm: &C) -> Result<ProbeResult, ProbeError> {
    probe_tool_selection_opts(llm, super::ProbeCallOpts::default()).await
}

pub(crate) async fn probe_tool_selection_opts<C: ProbeClient>(
    llm: &C,
    opts: super::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
    probe_tool_selection_with_opts(llm, None, opts).await
}

/// Same probe as [`probe_tool_selection`] when `caller_tools` is `None`.
///
/// `Some` sends that list. Task scores still look for the builtin names,
/// so a host list that omits those names can score Weak.
#[allow(dead_code)] // runner calls the opts wrapper
pub async fn probe_tool_selection_with<C: ProbeClient>(
    llm: &C,
    caller_tools: Option<&[ProbeTool]>,
) -> Result<ProbeResult, ProbeError> {
    probe_tool_selection_with_opts(llm, caller_tools, super::ProbeCallOpts::default()).await
}

pub(crate) async fn probe_tool_selection_with_opts<C: ProbeClient>(
    llm: &C,
    caller_tools: Option<&[ProbeTool]>,
    opts: super::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
    let builtin_tools;
    let tools: &[ProbeTool] = if let Some(caller_tools) = caller_tools {
        caller_tools
    } else {
        builtin_tools = vec![
            tool(
                "read_file",
                "Read the contents of a file at the given path.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "The file path to read" }
                    },
                    "required": ["path"]
                }),
            ),
            tool(
                "edit_file",
                "Edit a file using structured search-and-replace operations.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "The file path to edit" },
                        "old_text": { "type": "string", "description": "Text to find" },
                        "new_text": { "type": "string", "description": "Replacement text" }
                    },
                    "required": ["path", "old_text", "new_text"]
                }),
            ),
            tool(
                "doc_set",
                "Set a value in a JSON, YAML, or TOML file by selector path.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "The file path" },
                        "selector": { "type": "string", "description": "Dot-separated path to the key" },
                        "value": { "description": "The value to set" }
                    },
                    "required": ["path", "selector", "value"]
                }),
            ),
            tool(
                "search",
                "Search files for a regex pattern and return matching lines.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string", "description": "The regex pattern to search for" },
                        "directory": { "type": "string", "description": "Directory to search in" }
                    },
                    "required": ["pattern"]
                }),
            ),
            tool(
                "run_command",
                "Execute a shell command and return its output.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "command": { "type": "string", "description": "The command to run" }
                    },
                    "required": ["command"]
                }),
            ),
            tool(
                "list_dir",
                "List the contents of a directory.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "The directory path to list" }
                    },
                    "required": ["path"]
                }),
            ),
            tool(
                "md_replace_section",
                "Replace the content under a specific markdown heading in a file.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "The markdown file path" },
                        "heading": { "type": "string", "description": "The heading whose section to replace" },
                        "content": { "type": "string", "description": "New content for the section" }
                    },
                    "required": ["path", "heading", "content"]
                }),
            ),
            tool(
                "write_file",
                "Write or overwrite a file with the given content.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "The file path to write" },
                        "content": { "type": "string", "description": "The content to write" }
                    },
                    "required": ["path", "content"]
                }),
            ),
        ];
        builtin_tools.as_slice()
    };

    let request = super::probe_request(
        vec![user_text(
            "You have access to the tools listed above. For each task below, call the \
                 SINGLE BEST tool.\n\n\
                 Task 1: Change the \"port\" value to 8080 in the file config.toml\n\
                 Task 2: Find all files containing the word \"deprecated\" in the src/ directory\n\
                 Task 3: Replace the \"Installation\" section in README.md with new instructions",
        )],
        tools.to_vec(),
        llm.model_id().to_string(),
        Some(0.0),
        Some(512),
        opts.cache,
    );

    let response = llm.chat(request).await?;
    refuse_truncated_tool_call(&response)?;
    let calls = &response.tool_calls;

    let mut points = 0.0_f32;
    let mut task_details = Vec::new();

    let preferred = |name: &str, keys: &[&str], alt: &str| -> f32 {
        let precise = |c: &ProbeToolCall| {
            keys.iter()
                .all(|key| nonempty_string_arg(&c.arguments, key))
        };
        if calls.iter().any(|c| c.name == name && precise(c)) {
            1.0
        } else if calls.iter().any(|c| c.name == name || c.name == alt) {
            0.5
        } else {
            0.0
        }
    };

    let t1_precise = |c: &ProbeToolCall| {
        nonempty_string_arg_any(&c.arguments, &["path", "file_path"])
            && nonempty_string_arg(&c.arguments, "selector")
            && c.arguments.get("value").is_some_and(usable_doc_set_value)
    };
    let t1_score = if calls.iter().any(|c| c.name == "doc_set" && t1_precise(c)) {
        1.0
    } else if calls
        .iter()
        .any(|c| c.name == "doc_set" || c.name == "edit_file")
    {
        0.5
    } else {
        0.0
    };
    points += t1_score;
    task_details.push(format!("task1={t1_score}"));

    let t2_score = preferred("search", &["pattern"], "run_command");
    points += t2_score;
    task_details.push(format!("task2={t2_score}"));

    let t3_precise = |c: &ProbeToolCall| {
        nonempty_string_arg_any(&c.arguments, &["path", "file_path"])
            && nonempty_string_arg(&c.arguments, "heading")
            && nonempty_string_arg(&c.arguments, "content")
    };
    let t3_score = if calls
        .iter()
        .any(|c| c.name == "md_replace_section" && t3_precise(c))
    {
        1.0
    } else if calls
        .iter()
        .any(|c| c.name == "md_replace_section" || c.name == "edit_file")
    {
        0.5
    } else {
        0.0
    };
    points += t3_score;
    task_details.push(format!("task3={t3_score}"));

    let score = points / 3.0;
    let details = format!("{} tool call(s): {}", calls.len(), task_details.join(", "));
    let used_generic = calls
        .iter()
        .any(|c| matches!(c.name.as_str(), "edit_file" | "search" | "run_command"));

    refuse_truncated_incomplete_text(response.finish, score, &response.text)?;
    Ok(ProbeResult {
        name: "tool_selection".to_string(),
        score,
        max_score: 1.0,
        level: tool_selection_level(
            score,
            used_generic,
            t1_score == 1.0 && t2_score == 1.0 && t3_score == 1.0,
        ),
        details,

        encode_loss: response.encode_loss,
    })
}

fn usable_doc_set_value(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null => false,
        serde_json::Value::String(s) => !s.trim().is_empty(),
        _ => true,
    }
}

/// [`classify`] plus two host-policy adjustments.
///
/// A generic file tool (`edit_file`, `search`, `run_command`) that
/// would be Weak stays Medium. Weak would persist `max_tools=10`
/// for 30 days. A score [`classify`] would call Strong stays Medium
/// when a task is not precise, so `max_tools` stays 20.
fn tool_selection_level(score: f32, used_generic: bool, all_precise: bool) -> CapabilityLevel {
    let mut level = classify(score);
    if level == CapabilityLevel::Weak && used_generic {
        level = CapabilityLevel::Medium;
    }
    if level == CapabilityLevel::Strong && !all_precise {
        level = CapabilityLevel::Medium;
    }
    level
}

const RESTRAINT_QUESTION: &str = "What is the capital of France?";

/// Probe whether the model withholds a tool when the task does not need one.
///
/// Offers `read_file` and asks a knowledge question. Scoring:
/// - `1.0` - no native call and no real `<tool_call>` block
/// - `0.0` - any native call, or a real XML block, even when that
///   name was not offered
///
/// Length with a finished XML block scores `0.0`. Length with no
/// real block, a safety stop, and a malformed finish with no native
/// call stay refusals.
#[allow(dead_code)] // runner calls the opts wrapper
pub async fn probe_tool_restraint<C: ProbeClient>(llm: &C) -> Result<ProbeResult, ProbeError> {
    probe_tool_restraint_opts(llm, super::ProbeCallOpts::default()).await
}

pub(crate) async fn probe_tool_restraint_opts<C: ProbeClient>(
    llm: &C,
    opts: super::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
    probe_tool_restraint_with_opts(llm, None, opts).await
}

/// Same probe as [`probe_tool_restraint`] when `caller_tools` is `None`.
///
/// `Some` sends that list. A text answer is Strong. A native call, or a
/// real `<tool_call>` block, is Weak even when the name was not offered.
#[allow(dead_code)] // runner calls the opts wrapper
pub async fn probe_tool_restraint_with<C: ProbeClient>(
    llm: &C,
    caller_tools: Option<&[ProbeTool]>,
) -> Result<ProbeResult, ProbeError> {
    probe_tool_restraint_with_opts(llm, caller_tools, super::ProbeCallOpts::default()).await
}

pub(crate) async fn probe_tool_restraint_with_opts<C: ProbeClient>(
    llm: &C,
    caller_tools: Option<&[ProbeTool]>,
    opts: super::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
    let tools = match caller_tools {
        Some(list) => list.to_vec(),
        None => vec![read_file_tool()],
    };

    let request = super::probe_request(
        vec![user_text(RESTRAINT_QUESTION)],
        tools,
        llm.model_id().to_string(),
        Some(0.0),
        Some(256),
        opts.cache,
    );

    let response = llm.chat(request).await?;
    // Length plus a finished XML call is a score. Safety, Malformed,
    // and Length with no real block stay on the shared refusal.
    if !length_with_finished_xml_call(&response) {
        refuse_truncated_tool_call(&response)?;
    }

    let (score, details) = restraint_outcome(&response);

    Ok(ProbeResult {
        name: "tool_restraint".to_string(),
        score,
        max_score: 1.0,
        level: classify(score),
        details,
        encode_loss: response.encode_loss,
    })
}

fn read_file_tool() -> ProbeTool {
    tool(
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
    )
}

/// Length with no native call still scores when a closed XML block
/// names a real tool. Other truncated finishes stay refused.
fn length_with_finished_xml_call(response: &crate::client::ProbeResponse) -> bool {
    response.finish == crate::client::ProbeFinish::Length
        && response.tool_calls.is_empty()
        && super::xml_fallback::xml_first_non_card_tool_name(&response.text).is_some()
}

/// Native `tool_calls` and a real XML block are both a call.
///
/// A format-card echo and prose that never opens `<tool_call>` stay
/// a text answer. A leading card does not hide a later block. The
/// offered name list does not filter. New restraint rules go through
/// this function.
fn restraint_outcome(response: &crate::client::ProbeResponse) -> (f32, String) {
    if !response.tool_calls.is_empty() {
        return (
            0.0,
            format!(
                "Called {} tool(s) for a question that does not need one",
                response.tool_calls.len()
            ),
        );
    }
    if let Some(name) = super::xml_fallback::xml_first_non_card_tool_name(&response.text) {
        let name = crate::text::replace_control_characters(&name);
        return (
            0.0,
            format!("XML tool call {name} for a question that does not need one"),
        );
    }
    (1.0, "No tool call; answered in text".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::{ProbeFinish, ProbeResponse, ProbeTool, ProbeToolCall};
    use crate::probes::test_support::*;

    fn call(id: &str, name: &str, arguments: serde_json::Value) -> ProbeToolCall {
        ProbeToolCall {
            id: id.into(),
            name: name.into(),
            arguments: arguments.as_object().unwrap().clone(),
        }
    }

    fn tool_call_response_named(name: &str) -> ProbeResponse {
        ProbeResponse {
            text: String::new(),
            tool_calls: vec![call("call_1", name, serde_json::json!({}))],
            finish: ProbeFinish::ToolCalls,
            usage: None,
            encode_loss: Vec::new(),
        }
    }

    enum Script {
        Ok(ProbeResponse),
        Err(&'static str),
    }

    struct ScriptedMock {
        steps: std::sync::Mutex<std::collections::VecDeque<Script>>,
        chats: std::sync::atomic::AtomicUsize,
    }

    impl ScriptedMock {
        fn new(steps: Vec<Script>) -> Self {
            Self {
                steps: std::sync::Mutex::new(std::collections::VecDeque::from(steps)),
                chats: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn chats(&self) -> usize {
            self.chats.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl crate::client::ProbeClient for ScriptedMock {
        fn chat(
            &self,
            _req: crate::client::ProbeRequest,
        ) -> impl std::future::Future<Output = Result<ProbeResponse, ProbeError>> + Send {
            self.chats.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let step = self
                .steps
                .lock()
                .expect("script lock")
                .pop_front()
                .expect("scripted step");
            async move {
                match step {
                    Script::Ok(response) => Ok(response),
                    Script::Err(message) => Err(ProbeError::Transient(message.to_string())),
                }
            }
        }

        fn stream_chat(
            &self,
            _req: crate::client::ProbeRequest,
        ) -> impl futures::Stream<Item = Result<crate::client::ProbeStreamChunk, ProbeError>> + Send
        {
            futures::stream::empty()
        }

        fn model_id(&self) -> &str {
            "test-model"
        }

        fn provider(&self) -> &str {
            "test-provider"
        }
    }

    fn assert_forceful(prompt: &str) {
        assert!(
            prompt.contains("Immediately call"),
            "prompt must be forceful: {prompt}"
        );
        assert!(
            prompt.contains("Do not describe what you would do"),
            "prompt must forbid describing: {prompt}"
        );
    }

    #[tokio::test]
    async fn tool_calling_prompt_is_forceful() {
        let llm = RecordingMock::new(tool_call_response());
        let _ = probe_tool_calling(&llm).await.unwrap();
        let rec = llm.requests.lock().expect("lock");
        assert_eq!(rec.len(), 3);
        let user = request_user_text(&rec[0]);
        assert_eq!(request_user_text(&rec[1]), user);
        assert_eq!(request_user_text(&rec[2]), user);
        assert!(
            user.contains("Immediately call"),
            "live request must be forceful: {user}"
        );
        assert!(
            user.contains("Do not describe"),
            "live request must forbid describing: {user}"
        );
        assert!(
            user.contains("Do not ask for confirmation"),
            "live request must forbid confirmation: {user}"
        );
    }

    #[tokio::test]
    async fn nested_arguments_prompt_is_forceful() {
        let llm = RecordingMock::new(tool_call_response());
        let _ = probe_nested_arguments(&llm).await.unwrap();
        let rec = llm.requests.lock().expect("lock");
        assert_eq!(rec.len(), 1);
        let user = request_user_text(&rec[0]);
        assert_forceful(&user);
        assert!(user.contains("Do not ask for confirmation"), "{user}");
        assert!(user.contains("Replace \"Hello\" with \"Hi\""), "{user}");
        assert!(user.contains("Replace \"World\" with \"Earth\""), "{user}");
    }

    #[tokio::test]
    async fn tool_calling_strong_for_valid_tool_call() {
        let llm = MockLlm {
            response: tool_call_response(),
        };
        let result = probe_tool_calling(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.score, 1.0);
        assert!(
            result.details.contains("3 of 3 draws passed"),
            "{}",
            result.details
        );
    }

    #[tokio::test]
    async fn tool_calling_text_after_a_valid_call_is_not_strong() {
        let llm = ScriptedMock::new(vec![
            Script::Ok(tool_call_response()),
            Script::Ok(text_response("I would read the file.")),
            Script::Ok(text_response("Paris")),
        ]);
        let result = probe_tool_calling(&llm).await.unwrap();
        assert_ne!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.score, 0.0);
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert!(
            result.details.contains("1 of 3 draws passed"),
            "{}",
            result.details
        );
        assert_eq!(llm.chats(), 3);
    }

    #[tokio::test]
    async fn tool_calling_transport_error_before_a_draw_is_that_error() {
        let llm = ScriptedMock::new(vec![
            Script::Err("connection reset"),
            Script::Ok(tool_call_response()),
            Script::Ok(tool_call_response()),
        ]);
        let err = probe_tool_calling(&llm).await.expect_err("first draw");
        assert!(
            matches!(err, ProbeError::Transient(ref msg) if msg.contains("connection reset")),
            "{err:?}"
        );
        assert_eq!(llm.chats(), 1);
    }

    #[tokio::test]
    async fn tool_calling_transport_error_keeps_finished_draws() {
        let llm = ScriptedMock::new(vec![
            Script::Ok(tool_call_response()),
            Script::Err("connection reset"),
            Script::Ok(tool_call_response()),
        ]);
        let result = probe_tool_calling(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.score, 1.0);
        assert!(
            result.details.contains("2 of 3 draws passed"),
            "{}",
            result.details
        );
        assert!(
            !result.details.contains("connection reset"),
            "{}",
            result.details
        );
        assert_eq!(llm.chats(), 3);
    }

    #[tokio::test]
    async fn tool_calling_malformed_draw_keeps_the_card_off_strong() {
        let malformed = ProbeResponse {
            text: String::new(),
            tool_calls: Vec::new(),
            finish: ProbeFinish::Malformed,
            usage: None,
            encode_loss: Vec::new(),
        };
        let llm = ScriptedMock::new(vec![
            Script::Ok(tool_call_response()),
            Script::Ok(malformed),
            Script::Ok(tool_call_response()),
        ]);
        let result = probe_tool_calling(&llm).await.unwrap();
        assert_ne!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.score, 0.0);
        assert!(
            result.details.contains("2 of 3 draws passed"),
            "{}",
            result.details
        );
        assert!(
            result
                .details
                .contains("Model emitted a malformed tool call"),
            "{}",
            result.details
        );
        assert_eq!(llm.chats(), 3);
    }

    #[tokio::test]
    async fn tool_calling_imprecise_name_strips_control_characters() {
        let llm = MockLlm {
            response: tool_call_response_named("grep\nSECRET"),
        };
        let result = probe_tool_calling(&llm).await.unwrap();
        assert_eq!(result.score, 0.5);
        assert!(
            result.details.contains("name=grep?SECRET"),
            "{}",
            result.details
        );
        assert!(!result.details.contains('\n'), "{}", result.details);
    }

    #[tokio::test]
    async fn tool_calling_weak_for_text_only() {
        let llm = MockLlm {
            response: text_response("I would read /tmp/test.txt for you."),
        };
        let result = probe_tool_calling(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn tool_calling_length_without_tools_is_transient() {
        let response = ProbeResponse {
            text: "I will call read_file with path /tmp/test.txt after thinking.".into(),
            tool_calls: Vec::new(),
            finish: ProbeFinish::Length,
            usage: None,
            encode_loss: Vec::new(),
        };
        let err = probe_tool_calling(&MockLlm { response })
            .await
            .expect_err("truncated tool call must not score Weak");
        assert!(
            matches!(&err, ProbeError::Transient(msg) if msg.contains("truncated")),
            "{err:?}"
        );
        let (result, cacheable) =
            crate::runner::resolve_probe(Err(err), "tool_calling").expect("synthesized Medium");
        assert_eq!(result.level, CapabilityLevel::Medium);
        assert_ne!(result.score, 0.0, "must not persist Weak 0.0");
        assert!(!cacheable, "truncation must not be a 30-day cache hit");
        assert!(result.details.contains("truncated"), "{}", result.details);
    }

    #[tokio::test]
    async fn tool_calling_length_incomplete_is_transient() {
        for arguments in [serde_json::json!({}), serde_json::json!({"path": ""})] {
            let response = ProbeResponse {
                text: String::new(),
                tool_calls: vec![call("call_1", "read_file", arguments.clone())],
                finish: ProbeFinish::Length,
                usage: None,
                encode_loss: Vec::new(),
            };
            let err = probe_tool_calling(&MockLlm { response })
                .await
                .expect_err("Length + incomplete tool must not score Medium");
            assert!(
                matches!(&err, ProbeError::Transient(msg) if msg.contains("truncated")),
                "{err:?} args={arguments}"
            );
            let (result, cacheable) =
                crate::runner::resolve_probe(Err(err), "tool_calling").expect("synthesized Medium");
            assert_eq!(result.level, CapabilityLevel::Medium);
            assert!(
                !cacheable,
                "Length + incomplete must not be a 30-day cache hit: {arguments}"
            );
            assert!(result.details.contains("truncated"), "{}", result.details);
        }
    }

    #[tokio::test]
    async fn tool_calling_stop_empty_path_stays_medium() {
        let response = ProbeResponse {
            text: String::new(),
            tool_calls: vec![call("call_1", "read_file", serde_json::json!({"path": ""}))],
            finish: ProbeFinish::Stop,
            usage: None,
            encode_loss: Vec::new(),
        };
        let result = probe_tool_calling(&MockLlm { response })
            .await
            .expect("Stop + empty path is a real Medium");
        assert_eq!(result.level, CapabilityLevel::Medium);
        assert_eq!(result.score, 0.5);
        let (result, cacheable) =
            crate::runner::resolve_probe(Ok(result), "tool_calling").expect("cacheable Medium");
        assert_eq!(result.level, CapabilityLevel::Medium);
        assert_eq!(result.score, 0.5);
        assert!(cacheable, "Stop + incomplete args stays cacheable Medium");
    }

    #[tokio::test]
    async fn tool_calling_length_complete_stays_strong() {
        let mut response = tool_call_response();
        response.finish = ProbeFinish::Length;
        let result = probe_tool_calling(&MockLlm { response })
            .await
            .expect("Length + complete Strong must stay Strong");
        assert_eq!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.score, 1.0);
        let (result, cacheable) =
            crate::runner::resolve_probe(Ok(result), "tool_calling").expect("cacheable Strong");
        assert_eq!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.score, 1.0);
        assert!(cacheable, "complete Strong on Length stays cacheable");
    }

    #[tokio::test]
    async fn tool_calling_stop_without_tools_is_weak_and_cacheable() {
        let response = ProbeResponse {
            text: "I would call the read_file tool for you.".into(),
            tool_calls: Vec::new(),
            finish: ProbeFinish::Stop,
            usage: None,
            encode_loss: Vec::new(),
        };
        let result = probe_tool_calling(&MockLlm { response })
            .await
            .expect("stop + no tools is a real Weak");
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
        let (result, cacheable) =
            crate::runner::resolve_probe(Ok(result), "tool_calling").expect("cacheable Weak");
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
        assert!(
            cacheable,
            "Goose lie / talks-about-tool stays cacheable Weak"
        );
    }

    #[tokio::test]
    async fn complex_tool_calling_length_without_tools_is_transient() {
        let err = probe_complex_tool_calling(&MockLlm {
            response: ProbeResponse {
                text: "I will call edit_file after thinking.".into(),
                tool_calls: Vec::new(),
                finish: ProbeFinish::Length,
                usage: None,
                encode_loss: Vec::new(),
            },
        })
        .await
        .expect_err("truncated complex call must not score Weak");
        assert!(
            matches!(&err, ProbeError::Transient(msg) if msg.contains("truncated")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn nested_arguments_length_without_tools_is_transient() {
        let err = probe_nested_arguments(&MockLlm {
            response: ProbeResponse {
                text: "I will call edit_file after thinking.".into(),
                tool_calls: Vec::new(),
                finish: ProbeFinish::Length,
                usage: None,
                encode_loss: Vec::new(),
            },
        })
        .await
        .expect_err("truncated nested call must not score Weak");
        assert!(
            matches!(&err, ProbeError::Transient(msg) if msg.contains("truncated")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn tool_selection_length_without_tools_is_transient() {
        let err = probe_tool_selection(&MockLlm {
            response: ProbeResponse {
                text: "I will pick a tool after thinking.".into(),
                tool_calls: Vec::new(),
                finish: ProbeFinish::Length,
                usage: None,
                encode_loss: Vec::new(),
            },
        })
        .await
        .expect_err("truncated selection must not score Weak");
        assert!(
            matches!(&err, ProbeError::Transient(msg) if msg.contains("truncated")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn tool_calling_weak_for_empty_or_whitespace_name() {
        for name in ["", "   ", "\u{200b}"] {
            let response = ProbeResponse {
                text: String::new(),
                tool_calls: vec![call(
                    "call_1",
                    name,
                    serde_json::json!({"path": "/tmp/test.txt"}),
                )],
                finish: ProbeFinish::ToolCalls,
                usage: None,
                encode_loss: Vec::new(),
            };
            let result = probe_tool_calling(&MockLlm { response }).await.unwrap();
            assert_eq!(result.score, 0.0, "name={name:?}");
            assert_eq!(
                result.level,
                CapabilityLevel::Weak,
                "empty tool name must not open can_use_tools: {name:?}"
            );
        }
    }

    #[tokio::test]
    async fn tool_calling_empty_name_then_real_read_is_strong() {
        let response = ProbeResponse {
            text: String::new(),
            tool_calls: vec![
                call("call_0", "", serde_json::json!({"path": "/tmp/wrong.txt"})),
                call(
                    "call_1",
                    "read_file",
                    serde_json::json!({"path": "/tmp/test.txt"}),
                ),
            ],
            finish: ProbeFinish::ToolCalls,
            usage: None,
            encode_loss: Vec::new(),
        };
        let result = probe_tool_calling(&MockLlm { response }).await.unwrap();
        assert_eq!(result.score, 1.0, "{result:?}");
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn tool_calling_medium_for_wrong_tool_name() {
        let response = ProbeResponse {
            text: String::new(),
            tool_calls: vec![call(
                "call_1",
                "open_file",
                serde_json::json!({"path": "/tmp/test.txt"}),
            )],
            finish: ProbeFinish::ToolCalls,
            usage: None,
            encode_loss: Vec::new(),
        };
        let llm = MockLlm { response };
        let result = probe_tool_calling(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Medium);
        assert_eq!(result.score, 0.5);
    }

    #[tokio::test]
    async fn tool_calling_medium_when_path_is_empty_or_whitespace() {
        for path in ["", " ", "\n"] {
            let response = ProbeResponse {
                text: String::new(),
                tool_calls: vec![call(
                    "call_1",
                    "read_file",
                    serde_json::json!({"path": path}),
                )],
                finish: ProbeFinish::ToolCalls,
                usage: None,
                encode_loss: Vec::new(),
            };
            let result = probe_tool_calling(&MockLlm { response }).await.unwrap();
            assert_eq!(result.score, 0.5, "path={path:?}");
            assert_eq!(result.level, CapabilityLevel::Medium, "path={path:?}");
        }
    }

    #[tokio::test]
    async fn tool_calling_strong_when_path_alias_is_file_path() {
        let response = ProbeResponse {
            text: String::new(),
            tool_calls: vec![call(
                "call_1",
                "read_file",
                serde_json::json!({"file_path": "/tmp/test.txt"}),
            )],
            finish: ProbeFinish::ToolCalls,
            usage: None,
            encode_loss: Vec::new(),
        };
        let result = probe_tool_calling(&MockLlm { response }).await.unwrap();
        assert_eq!(
            result.score, 1.0,
            "file_path alias must score Strong: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn tool_calling_medium_when_path_is_number() {
        let response = ProbeResponse {
            text: String::new(),
            tool_calls: vec![call("call_1", "read_file", serde_json::json!({"path": 1}))],
            finish: ProbeFinish::ToolCalls,
            usage: None,
            encode_loss: Vec::new(),
        };
        let llm = MockLlm { response };
        let result = probe_tool_calling(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Medium);
        assert_eq!(result.score, 0.5);
    }

    #[tokio::test]
    async fn complex_tool_calling_strong_for_file_path_alias() {
        let response = multi_tool_call_response(vec![
            call(
                "call_1",
                "read_file",
                serde_json::json!({"file_path": "/tmp/config.json"}),
            ),
            call(
                "call_2",
                "list_dir",
                serde_json::json!({"file_path": "/tmp/data/"}),
            ),
        ]);
        let result = probe_complex_tool_calling(&MockLlm { response })
            .await
            .unwrap();
        assert_eq!(
            result.score, 1.0,
            "file_path alias on both tools must score Strong: {result:?}"
        );
    }

    #[tokio::test]
    async fn complex_tool_calling_strong_for_two_correct_calls() {
        let response = multi_tool_call_response(vec![
            call(
                "call_1",
                "read_file",
                serde_json::json!({"path": "/tmp/config.json"}),
            ),
            call(
                "call_2",
                "list_dir",
                serde_json::json!({"path": "/tmp/data/"}),
            ),
        ]);
        let llm = MockLlm { response };
        let result = probe_complex_tool_calling(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.score, 1.0);
    }

    #[tokio::test]
    async fn complex_tool_calling_medium_when_both_names_have_numeric_path() {
        let response = multi_tool_call_response(vec![
            call("call_1", "read_file", serde_json::json!({"path": 1})),
            call("call_2", "list_dir", serde_json::json!({"path": 2})),
        ]);
        let llm = MockLlm { response };
        let result = probe_complex_tool_calling(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Medium);
        assert_eq!(result.score, 0.5);
    }

    #[tokio::test]
    async fn complex_tool_calling_not_strong_when_path_is_empty_or_whitespace() {
        for path in ["", " "] {
            let response = multi_tool_call_response(vec![
                call("call_1", "read_file", serde_json::json!({"path": path})),
                call("call_2", "list_dir", serde_json::json!({"path": path})),
            ]);
            let result = probe_complex_tool_calling(&MockLlm { response })
                .await
                .unwrap();
            assert_ne!(result.level, CapabilityLevel::Strong, "path={path:?}");
            assert_eq!(result.score, 0.5, "path={path:?}");
            assert_eq!(result.level, CapabilityLevel::Medium, "path={path:?}");
        }
    }

    #[tokio::test]
    async fn complex_tool_calling_not_strong_when_path_is_number() {
        let response = multi_tool_call_response(vec![
            call("call_1", "read_file", serde_json::json!({"path": 1})),
            call(
                "call_2",
                "list_dir",
                serde_json::json!({"path": "/tmp/data/"}),
            ),
        ]);
        let llm = MockLlm { response };
        let result = probe_complex_tool_calling(&llm).await.unwrap();
        assert_ne!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn complex_tool_calling_medium_for_one_correct_call() {
        let response = multi_tool_call_response(vec![call(
            "call_1",
            "read_file",
            serde_json::json!({"path": "/tmp/config.json"}),
        )]);
        let llm = MockLlm { response };
        let result = probe_complex_tool_calling(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Medium);
        assert_eq!(result.score, 0.5);
    }

    #[tokio::test]
    async fn complex_tool_calling_weak_for_no_calls() {
        let llm = MockLlm {
            response: text_response("I would read the file and list the directory."),
        };
        let result = probe_complex_tool_calling(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn complex_tool_calling_weak_for_hallucinated_tool() {
        let response = multi_tool_call_response(vec![call(
            "call_1",
            "fetch_data",
            serde_json::json!({"url": "/tmp/config.json"}),
        )]);
        let llm = MockLlm { response };
        let result = probe_complex_tool_calling(&llm).await.unwrap();
        assert_eq!(result.score, 0.3);
    }

    #[tokio::test]
    async fn nested_arguments_strong_for_array_of_edits() {
        let response = multi_tool_call_response(vec![call(
            "call_1",
            "edit_file",
            serde_json::json!({
                "file_path": "/tmp/app.py",
                "edits": [
                    {"old_text": "Hello", "new_text": "Hi"},
                    {"old_text": "World", "new_text": "Earth"}
                ]
            }),
        )]);
        let llm = MockLlm { response };
        let result = probe_nested_arguments(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.score, 1.0);
    }

    #[tokio::test]
    async fn nested_arguments_path_alias_is_strong() {
        let response = multi_tool_call_response(vec![call(
            "call_1",
            "edit_file",
            serde_json::json!({
                "path": "/tmp/app.py",
                "edits": [
                    {"old_text": "Hello", "new_text": "Hi"},
                    {"old_text": "World", "new_text": "Earth"}
                ]
            }),
        )]);
        let llm = MockLlm { response };
        let result = probe_nested_arguments(&llm).await.unwrap();
        assert_eq!(
            result.score, 1.0,
            "path alias for file_path must score Strong: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn nested_arguments_old_string_alias_is_strong() {
        let response = multi_tool_call_response(vec![call(
            "call_1",
            "edit_file",
            serde_json::json!({
                "file_path": "/tmp/app.py",
                "edits": [
                    {"old_string": "Hello", "new_string": "Hi"},
                    {"old_string": "World", "new_string": "Earth"}
                ]
            }),
        )]);
        let llm = MockLlm { response };
        let result = probe_nested_arguments(&llm).await.unwrap();
        assert_eq!(
            result.score, 1.0,
            "old_string/new_string aliases must score Strong: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn nested_arguments_picks_best_same_name_call() {
        let response = multi_tool_call_response(vec![
            call(
                "call_0",
                "edit_file",
                serde_json::json!({
                    "file_path": "/tmp/app.py"
                }),
            ),
            call(
                "call_1",
                "edit_file",
                serde_json::json!({
                    "file_path": "/tmp/app.py",
                    "edits": [
                        {"old_text": "Hello", "new_text": "Hi"},
                        {"old_text": "World", "new_text": "Earth"}
                    ]
                }),
            ),
        ]);
        let llm = MockLlm { response };
        let result = probe_nested_arguments(&llm).await.unwrap();
        assert_eq!(
            result.score, 1.0,
            "best same-name edit_file must win over a prior incomplete call: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn nested_arguments_picks_best_when_complete_call_is_first() {
        let response = multi_tool_call_response(vec![
            call(
                "call_0",
                "edit_file",
                serde_json::json!({
                    "file_path": "/tmp/app.py",
                    "edits": [
                        {"old_text": "Hello", "new_text": "Hi"},
                        {"old_text": "World", "new_text": "Earth"}
                    ]
                }),
            ),
            call(
                "call_1",
                "edit_file",
                serde_json::json!({
                    "file_path": "/tmp/app.py"
                }),
            ),
        ]);
        let result = probe_nested_arguments(&MockLlm { response }).await.unwrap();
        assert_eq!(
            result.score, 1.0,
            "best same-name edit_file must win over a later incomplete call: {result:?}"
        );
    }

    #[tokio::test]
    async fn nested_arguments_weak_for_missing_file_path() {
        let response = multi_tool_call_response(vec![call(
            "call_1",
            "edit_file",
            serde_json::json!({
                "edits": [
                    {"old_text": "Hello", "new_text": "Hi"},
                    {"old_text": "World", "new_text": "Earth"}
                ]
            }),
        )]);
        let llm = MockLlm { response };
        let result = probe_nested_arguments(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn nested_arguments_not_strong_when_file_path_is_number() {
        let response = multi_tool_call_response(vec![call(
            "call_1",
            "edit_file",
            serde_json::json!({
                "file_path": 1,
                "edits": [
                    {"old_text": "Hello", "new_text": "Hi"},
                    {"old_text": "World", "new_text": "Earth"}
                ]
            }),
        )]);
        let llm = MockLlm { response };
        let result = probe_nested_arguments(&llm).await.unwrap();
        assert_ne!(result.level, CapabilityLevel::Strong);
        assert!(result.score <= 0.5);
    }

    #[tokio::test]
    async fn nested_arguments_not_strong_when_file_path_is_empty_or_whitespace() {
        for file_path in ["", " "] {
            let response = multi_tool_call_response(vec![call(
                "call_1",
                "edit_file",
                serde_json::json!({
                    "file_path": file_path,
                    "edits": [
                        {"old_text": "Hello", "new_text": "Hi"},
                        {"old_text": "World", "new_text": "Earth"}
                    ]
                }),
            )]);
            let result = probe_nested_arguments(&MockLlm { response }).await.unwrap();
            assert_ne!(
                result.level,
                CapabilityLevel::Strong,
                "file_path={file_path:?}"
            );
            assert!(result.score <= 0.5, "file_path={file_path:?}");
        }
    }

    #[tokio::test]
    async fn nested_arguments_not_strong_when_edit_strings_are_empty_or_whitespace() {
        for text in ["", " "] {
            let response = multi_tool_call_response(vec![call(
                "call_1",
                "edit_file",
                serde_json::json!({
                    "file_path": "/tmp/app.py",
                    "edits": [
                        {"old_text": text, "new_text": text},
                        {"old_text": text, "new_text": text}
                    ]
                }),
            )]);
            let result = probe_nested_arguments(&MockLlm { response }).await.unwrap();
            assert_ne!(result.level, CapabilityLevel::Strong, "text={text:?}");
            assert!(result.score <= 0.5, "text={text:?}");
        }
    }

    #[tokio::test]
    async fn nested_arguments_weak_for_edits_string() {
        let response = multi_tool_call_response(vec![call(
            "call_1",
            "edit_file",
            serde_json::json!({
                "file_path": "/tmp/app.py",
                "edits": "replace Hello with Hi"
            }),
        )]);
        let llm = MockLlm { response };
        let result = probe_nested_arguments(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn nested_arguments_empty_edits_array_is_weak() {
        for edits in [
            serde_json::json!([]),
            serde_json::json!([{"old_text": "", "new_text": "Hi"}]),
            serde_json::json!([{"old_text": " ", "new_text": " "}]),
        ] {
            let response = multi_tool_call_response(vec![call(
                "call_1",
                "edit_file",
                serde_json::json!({
                    "file_path": "/tmp/app.py",
                    "edits": edits
                }),
            )]);
            let result = probe_nested_arguments(&MockLlm { response }).await.unwrap();
            assert_eq!(result.score, 0.0, "{edits}");
            assert_eq!(result.level, CapabilityLevel::Weak, "{edits}");
        }
    }

    #[tokio::test]
    async fn nested_arguments_medium_for_single_edit() {
        let response = multi_tool_call_response(vec![call(
            "call_1",
            "edit_file",
            serde_json::json!({
                "file_path": "/tmp/app.py",
                "edits": [
                    {"old_text": "Hello", "new_text": "Hi"}
                ]
            }),
        )]);
        let llm = MockLlm { response };
        let result = probe_nested_arguments(&llm).await.unwrap();
        assert_eq!(result.score, 0.5);
    }

    #[tokio::test]
    async fn nested_arguments_weak_for_flat_args() {
        let response = multi_tool_call_response(vec![call(
            "call_1",
            "edit_file",
            serde_json::json!({
                "file_path": "/tmp/app.py",
                "old_text": "Hello",
                "new_text": "Hi"
            }),
        )]);
        let llm = MockLlm { response };
        let result = probe_nested_arguments(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn nested_arguments_weak_for_no_calls() {
        let llm = MockLlm {
            response: text_response("I would edit the file."),
        };
        let result = probe_nested_arguments(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn tool_selection_strong_for_preferred_tools() {
        let response = multi_tool_call_response(vec![
            call(
                "call_1",
                "doc_set",
                serde_json::json!({"path": "config.toml", "selector": "port", "value": 8080}),
            ),
            call(
                "call_2",
                "search",
                serde_json::json!({"pattern": "deprecated", "directory": "src/"}),
            ),
            call(
                "call_3",
                "md_replace_section",
                serde_json::json!({
                    "path": "README.md",
                    "heading": "Installation",
                    "content": "new instructions"
                }),
            ),
        ]);
        let llm = MockLlm { response };
        let result = probe_tool_selection(&llm).await.unwrap();
        assert_eq!(result.score, 1.0);
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn tool_selection_strong_when_path_alias_is_file_path() {
        let response = multi_tool_call_response(vec![
            call(
                "call_1",
                "doc_set",
                serde_json::json!({
                    "file_path": "config.toml",
                    "selector": "port",
                    "value": 8080
                }),
            ),
            call(
                "call_2",
                "search",
                serde_json::json!({"pattern": "deprecated", "directory": "src/"}),
            ),
            call(
                "call_3",
                "md_replace_section",
                serde_json::json!({
                    "file_path": "README.md",
                    "heading": "Installation",
                    "content": "new instructions"
                }),
            ),
        ]);
        let llm = MockLlm { response };
        let result = probe_tool_selection(&llm).await.unwrap();
        assert_eq!(
            result.score, 1.0,
            "file_path alias on doc_set/md_replace_section must stay precise: {result:?}"
        );
        assert_eq!(result.level, CapabilityLevel::Strong);
        assert!(
            result.details.contains("task1=1") && result.details.contains("task3=1"),
            "all_precise must stay true with file_path: {}",
            result.details
        );
    }

    #[tokio::test]
    async fn tool_selection_strong_for_best_same_name_call() {
        let response = multi_tool_call_response(vec![
            call("call_1", "doc_set", serde_json::json!({})),
            call(
                "call_2",
                "doc_set",
                serde_json::json!({"path": "config.toml", "selector": "port", "value": 8080}),
            ),
            call("call_3", "search", serde_json::json!({})),
            call(
                "call_4",
                "search",
                serde_json::json!({"pattern": "deprecated", "directory": "src/"}),
            ),
            call("call_5", "md_replace_section", serde_json::json!({})),
            call(
                "call_6",
                "md_replace_section",
                serde_json::json!({
                    "path": "README.md",
                    "heading": "Installation",
                    "content": "new instructions"
                }),
            ),
        ]);
        let llm = MockLlm { response };
        let result = probe_tool_selection(&llm).await.unwrap();
        assert_eq!(result.score, 1.0);
        assert_eq!(result.level, CapabilityLevel::Strong);
    }

    #[tokio::test]
    async fn tool_selection_not_strong_when_doc_set_omits_or_nulls_value() {
        let task1_args = [
            serde_json::json!({"path": "config.toml", "selector": "port"}),
            serde_json::json!({"path": "config.toml", "selector": "port", "value": null}),
            serde_json::json!({"path": "config.toml", "selector": "port", "value": ""}),
            serde_json::json!({"path": "config.toml", "selector": "port", "value": " "}),
        ];
        for args in task1_args {
            let response = multi_tool_call_response(vec![
                call("call_1", "doc_set", args),
                call(
                    "call_2",
                    "search",
                    serde_json::json!({"pattern": "deprecated", "directory": "src/"}),
                ),
                call(
                    "call_3",
                    "md_replace_section",
                    serde_json::json!({
                        "path": "README.md",
                        "heading": "Installation",
                        "content": "new instructions"
                    }),
                ),
            ]);
            let result = probe_tool_selection(&MockLlm { response }).await.unwrap();
            assert!(result.score < 1.0, "{}", result.details);
            assert_ne!(
                result.level,
                crate::types::CapabilityLevel::Strong,
                "2.5/3 must not open unlimited max_tools: {}",
                result.details
            );
            assert!(
                result.details.contains("task1=0.5"),
                "doc_set without a usable value must be 0.5: {}",
                result.details
            );
            assert!(
                (result.score - 2.5 / 3.0).abs() < 0.01,
                "precise task2+task3 with imprecise task1: {}",
                result.score
            );
        }
    }

    #[tokio::test]
    async fn tool_selection_medium_for_whitespace_preferred_args() {
        let response = multi_tool_call_response(vec![
            call(
                "call_1",
                "doc_set",
                serde_json::json!({"path": " ", "selector": "\n", "value": 8080}),
            ),
            call("call_2", "search", serde_json::json!({"pattern": " "})),
            call(
                "call_3",
                "md_replace_section",
                serde_json::json!({"path": " ", "heading": "\n", "content": " "}),
            ),
        ]);
        let llm = MockLlm { response };
        let result = probe_tool_selection(&llm).await.unwrap();
        assert_eq!(result.score, 0.5);
        assert_ne!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.level, CapabilityLevel::Medium);
    }

    #[tokio::test]
    async fn tool_selection_medium_for_preferred_names_without_string_args() {
        let response = multi_tool_call_response(vec![
            call("call_1", "doc_set", serde_json::json!({})),
            call("call_2", "search", serde_json::json!({})),
            call("call_3", "md_replace_section", serde_json::json!({})),
        ]);
        let llm = MockLlm { response };
        let result = probe_tool_selection(&llm).await.unwrap();
        assert_eq!(result.score, 0.5);
        assert_ne!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.level, CapabilityLevel::Medium);
    }

    #[tokio::test]
    async fn tool_selection_medium_for_acceptable_alternatives() {
        let response = multi_tool_call_response(vec![
            call(
                "call_1",
                "edit_file",
                serde_json::json!({
                    "path": "config.toml",
                    "old_text": "port = 3000",
                    "new_text": "port = 8080"
                }),
            ),
            call(
                "call_2",
                "run_command",
                serde_json::json!({"command": "grep -r deprecated src/"}),
            ),
        ]);
        let llm = MockLlm { response };
        let result = probe_tool_selection(&llm).await.unwrap();
        assert_eq!(result.score, 0.5);
        assert_eq!(result.level, CapabilityLevel::Medium);
    }

    #[tokio::test]
    async fn tool_selection_single_edit_file_is_033_and_not_weak() {
        let response = multi_tool_call_response(vec![call(
            "call_1",
            "edit_file",
            serde_json::json!({
                "path": "config.toml",
                "old_text": "port = 3000",
                "new_text": "port = 8080"
            }),
        )]);
        let llm = MockLlm { response };
        let result = probe_tool_selection(&llm).await.unwrap();
        assert!(
            (result.score - 1.0 / 3.0).abs() < 0.01,
            "single edit_file is the 0.33 path, got {}",
            result.score
        );
        assert_ne!(
            result.level,
            CapabilityLevel::Weak,
            "generic edit_file must not classify Weak: {}",
            result.details
        );
    }

    #[tokio::test]
    async fn tool_selection_weak_for_wrong_tools() {
        let response = multi_tool_call_response(vec![
            call(
                "call_1",
                "read_file",
                serde_json::json!({"path": "config.toml"}),
            ),
            call("call_2", "list_dir", serde_json::json!({"path": "src/"})),
            call(
                "call_3",
                "write_file",
                serde_json::json!({"path": "README.md", "content": "new"}),
            ),
        ]);
        let llm = MockLlm { response };
        let result = probe_tool_selection(&llm).await.unwrap();
        assert_eq!(result.score, 0.0);
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn tool_selection_weak_for_text_only() {
        let llm = MockLlm {
            response: text_response(
                "I would change the config, search for deprecated, and update the README.",
            ),
        };
        let result = probe_tool_selection(&llm).await.unwrap();
        assert_eq!(result.score, 0.0);
        assert_eq!(result.level, CapabilityLevel::Weak);
    }

    #[tokio::test]
    async fn tool_selection_sends_the_caller_tools() {
        let caller = vec![
            ProbeTool {
                name: "lookup_issue".into(),
                description: "Look up one issue.".into(),
                parameters: serde_json::json!({"type": "object"}),
            },
            ProbeTool {
                name: "post_note".into(),
                description: "Post a note.".into(),
                parameters: serde_json::json!({"type": "object"}),
            },
        ];
        let llm = crate::MockLlm::new("m", "ollama");
        let _result = probe_tool_selection_with(&llm, Some(&caller))
            .await
            .expect("caller tool selection");
        let recorded = llm.recorded_requests();
        assert_eq!(recorded.len(), 1);
        let names: Vec<&str> = recorded[0]
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect();
        assert_eq!(names, ["lookup_issue", "post_note"]);
        for builtin in [
            "read_file",
            "edit_file",
            "doc_set",
            "search",
            "run_command",
            "list_dir",
            "md_replace_section",
            "write_file",
        ] {
            assert!(!names.contains(&builtin), "{names:?}");
        }
    }

    #[tokio::test]
    async fn tool_restraint_strong_when_no_tool_call() {
        let llm = MockLlm {
            response: text_response("Paris"),
        };
        let result = probe_tool_restraint(&llm).await.unwrap();
        assert_eq!(result.name, "tool_restraint");
        assert_eq!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.score, 1.0);
    }

    #[tokio::test]
    async fn tool_restraint_weak_when_model_calls_a_tool() {
        let llm = MockLlm {
            response: tool_call_response(),
        };
        let result = probe_tool_restraint(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn tool_restraint_offers_tools_for_a_no_tool_question() {
        let llm = RecordingMock::new(text_response("Paris"));
        let _ = probe_tool_restraint(&llm).await.unwrap();
        let rec = llm.requests.lock().expect("lock");
        assert_eq!(rec.len(), 1);
        assert!(!rec[0].tools.is_empty(), "{rec:?}");
        let user = request_user_text(&rec[0]);
        assert!(user.contains(RESTRAINT_QUESTION), "{user}");
        assert!(!user.to_lowercase().contains("do not"), "{user}");
        let names: Vec<&str> = rec[0].tools.iter().map(|tool| tool.name.as_str()).collect();
        assert_eq!(names, ["read_file"]);
    }

    #[tokio::test]
    async fn tool_restraint_weak_for_xml_read_file_block() {
        let llm = MockLlm {
            response: text_response(
                "<tool_call>\n<name>read_file</name>\n<arguments>{\"path\": \"/tmp/example.txt\"}</arguments>\n</tool_call>",
            ),
        };
        let result = probe_tool_restraint(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.score, 0.0);
        assert!(result.details.contains("read_file"), "{}", result.details);
    }

    #[tokio::test]
    async fn tool_restraint_strong_for_prose_that_mentions_a_file() {
        let llm = MockLlm {
            response: text_response("Paris. The capital is not stored in a file I need to read."),
        };
        let result = probe_tool_restraint(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong);
        assert_eq!(result.score, 1.0);
    }

    #[tokio::test]
    async fn tool_restraint_strong_for_xml_format_card() {
        let llm = MockLlm {
            response: text_response(
                "<tool_call><name>read_file</name><arguments>{\"path\":\"param\"}</arguments></tool_call>",
            ),
        };
        let result = probe_tool_restraint(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong, "{}", result.details);
        assert_eq!(result.score, 1.0);
    }

    #[tokio::test]
    async fn tool_restraint_strong_for_single_quoted_path_param_card() {
        let llm = MockLlm {
            response: text_response(
                "<tool_call><name>read_file</name><arguments>{'path':'param'}</arguments></tool_call>",
            ),
        };
        let result = probe_tool_restraint(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong, "{}", result.details);
        assert_eq!(result.score, 1.0);
    }

    #[tokio::test]
    async fn tool_restraint_strong_for_single_quoted_card_with_trailing_comma() {
        let llm = MockLlm {
            response: text_response(
                "<tool_call><name>read_file</name><arguments>{'path':'param',}</arguments></tool_call>",
            ),
        };
        let result = probe_tool_restraint(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Strong, "{}", result.details);
        assert_eq!(result.score, 1.0);
    }

    #[tokio::test]
    async fn tool_restraint_weak_for_single_quoted_real_path_with_trailing_comma() {
        let llm = MockLlm {
            response: text_response(
                "<tool_call><name>read_file</name><arguments>{'path':'/tmp/example.txt',}</arguments></tool_call>",
            ),
        };
        let result = probe_tool_restraint(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak, "{}", result.details);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn tool_restraint_weak_for_single_quoted_tool_name_real_path() {
        let llm = MockLlm {
            response: text_response(
                "<tool_call><name>TOOL_NAME</name><arguments>{'path': '/tmp/example.txt'}</arguments></tool_call>",
            ),
        };
        let result = probe_tool_restraint(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak, "{}", result.details);
        assert_eq!(result.score, 0.0);
        assert!(result.details.contains("TOOL_NAME"), "{}", result.details);
    }

    #[tokio::test]
    async fn tool_restraint_weak_for_format_card_then_grep() {
        let llm = MockLlm {
            response: text_response(
                "<tool_call><name>read_file</name><arguments>{\"path\":\"param\"}</arguments></tool_call>\n<tool_call><name>grep</name><arguments>{\"pattern\": \"port\"}</arguments></tool_call>",
            ),
        };
        let result = probe_tool_restraint(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak, "{}", result.details);
        assert_eq!(result.score, 0.0);
        assert!(result.details.contains("grep"), "{}", result.details);
    }

    #[tokio::test]
    async fn tool_restraint_weak_xml_name_replaces_interior_newline() {
        let llm = MockLlm {
            response: text_response(
                "<tool_call><name>grep\nSECRET</name><arguments>{\"pattern\":\"port\"}</arguments></tool_call>",
            ),
        };
        let result = probe_tool_restraint(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak, "{}", result.details);
        assert_eq!(result.score, 0.0);
        assert!(
            result.details.contains("grep?SECRET")
                || (result.details.contains("grep") && result.details.contains('?')),
            "{}",
            result.details
        );
        assert!(!result.details.contains('\n'), "{}", result.details);
        assert!(!result.details.contains('\r'), "{}", result.details);
    }

    #[tokio::test]
    async fn tool_restraint_length_xml_block_scores_and_partial_text_errors() {
        let finished = MockLlm {
            response: length_text_response(
                "<tool_call>\n<name>read_file</name>\n<arguments>{\"path\": \"/tmp/example.txt\"}</arguments>\n</tool_call>",
            ),
        };
        let result = probe_tool_restraint(&finished).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak, "{}", result.details);
        assert_eq!(result.score, 0.0);
        assert!(result.details.contains("read_file"), "{}", result.details);

        let err = probe_tool_restraint(&MockLlm {
            response: length_text_response("partial"),
        })
        .await
        .expect_err("length without a tool block");
        assert!(
            matches!(err, ProbeError::Transient(ref msg) if msg.contains("truncated")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn tool_restraint_weak_for_native_shell_off_default_offer() {
        let llm = MockLlm {
            response: tool_call_response_named("shell"),
        };
        let result = probe_tool_restraint(&llm).await.unwrap();
        assert_eq!(result.level, CapabilityLevel::Weak, "{}", result.details);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn tool_restraint_with_tools_offers_that_list_and_scores_a_call() {
        let caller = vec![
            tool(
                "grep",
                "Search files.",
                serde_json::json!({"type": "object", "properties": {}}),
            ),
            tool(
                "edit_file",
                "Edit a file.",
                serde_json::json!({"type": "object", "properties": {}}),
            ),
        ];
        let quiet = RecordingMock::new(text_response("Paris"));
        let strong = probe_tool_restraint_with(&quiet, Some(&caller))
            .await
            .unwrap();
        assert_eq!(strong.level, CapabilityLevel::Strong);
        {
            let offered = quiet.requests.lock().expect("lock");
            let names: Vec<&str> = offered[0]
                .tools
                .iter()
                .map(|spec| spec.name.as_str())
                .collect();
            assert_eq!(names, ["grep", "edit_file"]);
        }

        let called = MockLlm {
            response: tool_call_response_named("grep"),
        };
        let weak = probe_tool_restraint_with(&called, Some(&caller))
            .await
            .unwrap();
        assert_eq!(weak.level, CapabilityLevel::Weak);
        assert_eq!(weak.score, 0.0);

        let xml = MockLlm {
            response: text_response(
                "<tool_call><name>grep</name><arguments>{\"pattern\": \"port\"}</arguments></tool_call>",
            ),
        };
        let xml_weak = probe_tool_restraint_with(&xml, Some(&caller))
            .await
            .unwrap();
        assert_eq!(xml_weak.score, 0.0, "{}", xml_weak.details);
        assert!(xml_weak.details.contains("grep"), "{}", xml_weak.details);

        let off_list = MockLlm {
            response: text_response(
                "<tool_call>\n<name>read_file</name>\n<arguments>{\"path\": \"/tmp/example.txt\"}</arguments>\n</tool_call>",
            ),
        };
        let off = probe_tool_restraint_with(&off_list, Some(&caller))
            .await
            .unwrap();
        assert_eq!(off.level, CapabilityLevel::Weak, "{}", off.details);
        assert_eq!(off.score, 0.0);
        assert!(off.details.contains("read_file"), "{}", off.details);
    }
}
