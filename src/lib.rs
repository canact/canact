//! Probe an LLM and return host policy (`max_tools`, edit format, XML, JSON).

mod cache;
mod endpoint;
mod error;
mod matrix;
mod report;
mod text;
mod tool_digest;
mod types;

pub use cache::{
    CACHE_TTL_SECS, CacheEntry, CacheListRow, DEFAULT_PROBE_EFFORT, DEFAULT_SKIP_EXPENSIVE,
    DEFAULT_VISION, MatrixEntry, PROBE_SUITE_VERSION, ProbeCache,
};
pub use endpoint::{
    ANTHROPIC_BASE_URL, BEDROCK_BASE_URL, GROK_BUILD_BASE_URL, GROQ_BASE_URL, KeyRoute,
    LMSTUDIO_BASE_URL, OLLAMA_BASE_URL, VLLM_BASE_URL, XAI_BASE_URL, cloud_endpoint_requires_key,
    default_compat_base_url, finalize_key_route, invalid_explicit_base_url,
    is_anthropic_cloud_host, is_anthropic_provider_label, is_bedrock_cloud_host,
    is_bedrock_provider_label, is_grok_build_cloud_host, is_grok_build_messages_provider_label,
    is_grok_build_provider_label, is_groq_cloud_host, is_groq_provider_label,
    is_ollama_compat_base, is_openai_codex_provider_label, is_openai_provider_label,
    is_xai_provider_label, local_provider_base_url, looks_cheap, missing_cloud_key_message,
    openrouter_default_ok, present_base_url, present_secret, probe_endpoint_without_key,
    provider_from_base_url, redact_base_url, refuse_cloud_without_key, resolve_api_key_from,
    shipped_profile_base_conflict, should_load_claude_code_login, should_load_xai_oauth,
    uses_xai_credentials, with_route_error_label,
};
pub use error::ProbeError;
pub use matrix::{PlumbingCell, PlumbingMatrix, PlumbingRow};
pub use report::missing_model_message;
pub use types::{
    AgentLoop, CORE_DIMENSION_NAMES, CapabilityLevel, CapabilityProfile, ConstraintPlacement,
    DIAGNOSTIC_DIMENSION_NAMES, DIMENSION_NAMES, EditFormatRecommendation, FailOn, HostPolicyMeta,
    POLICY_DIMENSION_NAMES, ProbeResult, REQUIREMENT_DIMENSION_NAMES, SuiteTier, TOOL_PROBE_NAMES,
    classify,
};

#[cfg(feature = "runtime")]
mod client;
#[cfg(feature = "runtime")]
mod probes;
#[cfg(feature = "runtime")]
mod runner;

#[cfg(feature = "runtime")]
pub use client::{
    CatalogPriors, MockLlm, ProbeClient, ProbeContent, ProbeContentPart, ProbeFinish, ProbeMessage,
    ProbePromptCache, ProbeRequest, ProbeResponse, ProbeRole, ProbeStreamChunk, ProbeTool,
    ProbeToolCall, ProbeUsage, finish_from_reason,
};
#[cfg(feature = "runtime")]
pub use runner::{
    FREE_CONCURRENCY, PAID_CONCURRENCY, ProbeRun, ProbeRunner, is_unreachable_host,
    planned_probe_names, resolve_probe,
};
#[cfg(feature = "runtime")]
pub use text::{control_character_message, replace_control_characters, strip_think_blocks};
#[cfg(feature = "runtime")]
pub use tool_digest::probe_tools_digest;

#[cfg(feature = "runtime")]
pub use probes::{OVERSIZE_MAX_TOKENS, parse_max_output_cap, planned_context_rungs};

// Catalog parsers are on `runtime`. A host reads
// `advertised_context_tokens` and `supports_vision` from JSON it
// already fetched. `list_models` stays on `openai` (wiremux HTTP).
#[cfg(feature = "runtime")]
mod catalog;
#[cfg(feature = "runtime")]
pub use catalog::{
    ADVERTISED_CONTEXT_KEYS, ListedModel, advertised_context_for_model,
    advertised_context_from_model_object, advertised_context_from_ollama_show,
    listed_models_from_body, vision_from_model_object, vision_from_ollama_show,
};

#[cfg(all(feature = "runtime", feature = "openai"))]
mod adapters;
#[cfg(all(feature = "runtime", feature = "openai"))]
pub use adapters::openai::{
    HostCatalogHints, OpenAiCompatClient, host_hints_from_listed, list_model_ids, list_models,
    lookup_advertised_context, lookup_host_catalog, merge_advertised_context, merge_vision_catalog,
    resolve_advertised_context, resolve_host_catalog,
};

// Aider/Cline overlays and MCP stay off the Bline pin
// (`default-features = false`, optional `runtime`).
#[cfg(feature = "cli")]
mod export;
#[cfg(feature = "cli")]
pub use export::{
    AiderMetadataEntry, AiderOverlay, AiderSettingsRow, ClineModelInfo, HostOverlay, OverlayFiles,
    aider_edit_format, overlay_context_tokens, overlay_model_name,
};

#[cfg(feature = "cli")]
mod claude_code;
#[cfg(feature = "cli")]
pub use claude_code::{
    ClaudeCodeKeychainIsolation, claude_code_access_token, xai_oauth_access_token,
};

#[cfg(feature = "cli")]
mod user_path;
#[cfg(feature = "cli")]
pub use user_path::expand_tilde_with_home;

#[cfg(feature = "cli")]
mod mcp;
#[cfg(feature = "cli")]
pub use mcp::{McpServerOptions, run_mcp_stdio, run_mcp_stdio_with};

#[cfg(test)]
mod tests {
    #[test]
    fn crate_name() {
        assert_eq!(env!("CARGO_PKG_NAME"), "canact");
    }

    #[test]
    fn openai_adapter_keeps_encode_loss() {
        let prod = include_str!("adapters/openai.rs")
            .split("mod tests")
            .next()
            .expect("production");
        let chat_at = prod.find("fn chat(").expect("fn chat");
        let stream_at = prod[chat_at..]
            .find("fn stream_chat(")
            .expect("fn stream_chat");
        let chat = &prod[chat_at..chat_at + stream_at];
        let model_at = prod[chat_at + stream_at..]
            .find("fn model_id(")
            .expect("fn model_id");
        let stream = &prod[chat_at + stream_at..chat_at + stream_at + model_at];

        assert!(chat.contains("let (events, loss) ="), "{chat}");
        assert!(chat.contains(".send(ir_request(&req))"), "{chat}");
        assert!(
            chat.contains("response.encode_loss = loss_lines(&loss, quiet_loss)"),
            "{chat}"
        );
        assert!(!binds_loss_ident(chat), "{chat}");

        assert!(stream.contains("self.wire.stream_with_loss("), "{stream}");
        assert!(
            stream.contains("encode_loss_chunk(&loss, quiet_loss)"),
            "{stream}"
        );
        assert!(!stream.contains("self.wire.stream("), "{stream}");
        assert!(!binds_loss_ident(stream), "{stream}");
    }

    // Alphanumeric is the only join, so `encode_loss` is not `_loss`.
    fn binds_loss_ident(window: &str) -> bool {
        let needle = "_loss";
        let bytes = window.as_bytes();
        let mut from = 0;
        while let Some(rel) = window[from..].find(needle) {
            let at = from + rel;
            let before_ok = at == 0 || !bytes[at - 1].is_ascii_alphanumeric();
            let after = at + needle.len();
            let after_ok = bytes.get(after).is_none_or(|b| !b.is_ascii_alphanumeric());
            if before_ok && after_ok {
                return true;
            }
            from = at + 1;
        }
        false
    }

    #[cfg(feature = "cli")]
    #[test]
    fn cli_exports_host_overlay() {
        let _ = crate::HostOverlay::aider;
        let _ = crate::run_mcp_stdio;
    }
}
