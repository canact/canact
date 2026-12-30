//! Host overlay files for products that will not embed canact.
//!
//! Aider reads `.aider.model.settings.yml` plus
//! `.aider.model.metadata.json`. Cline's `ModelInfo` is a JSON object
//! the user pastes into an OpenAI-compatible model entry.

mod aider;
mod cline;

pub use aider::{AiderMetadataEntry, AiderOverlay, AiderSettingsRow};
pub use cline::ClineModelInfo;

use crate::endpoint::{
    is_bedrock_provider_label, is_groq_provider_label, is_openai_codex_provider_label,
};
use crate::types::{CapabilityProfile, EditFormatRecommendation};

/// Files written by [`HostOverlay::write_to`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayFiles {
    /// Relative file name (for example `.aider.model.settings.yml`).
    pub name: &'static str,
    /// File body.
    pub body: String,
}

/// One host's overlay, built from a live [`CapabilityProfile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostOverlay {
    /// Aider user overlay (settings YAML + metadata JSON).
    Aider(AiderOverlay),
    /// Cline `ModelInfo` JSON object.
    Cline(ClineModelInfo),
}

impl HostOverlay {
    /// Build the Aider overlay for `profile`.
    pub fn aider(profile: &CapabilityProfile, advertised: Option<u32>) -> Self {
        Self::Aider(AiderOverlay::from_profile(profile, advertised))
    }

    /// Build the Cline overlay for `profile`.
    pub fn cline(profile: &CapabilityProfile, advertised: Option<u32>) -> Self {
        Self::Cline(ClineModelInfo::from_profile(profile, advertised))
    }

    /// Serialize every file this overlay writes.
    pub fn files(&self) -> Vec<OverlayFiles> {
        match self {
            Self::Aider(o) => o.files(),
            Self::Cline(o) => o.files(),
        }
    }

    /// Write every file under `dir`. Returns the paths written.
    pub fn write_to(
        &self,
        dir: &std::path::Path,
    ) -> Result<Vec<std::path::PathBuf>, std::io::Error> {
        std::fs::create_dir_all(dir)?;
        let files = self.files();
        for file in &files {
            let path = dir.join(file.name);
            if path
                .symlink_metadata()
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false)
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("refusing to write through symlink {}", path.display()),
                ));
            }
        }
        let mut paths = Vec::new();
        for file in files {
            let path = dir.join(file.name);
            if path
                .symlink_metadata()
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false)
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("refusing to write through symlink {}", path.display()),
                ));
            }
            let body = match self {
                Self::Aider(_) if path.exists() => merge_overlay_file(&path, &file)?,
                _ => file.body,
            };
            std::fs::write(&path, body.as_bytes())?;
            paths.push(path);
        }
        Ok(paths)
    }
}

/// Map the canact edit ladder onto Aider's `edit_format` tokens.
pub fn aider_edit_format(rec: EditFormatRecommendation) -> &'static str {
    match rec {
        EditFormatRecommendation::SearchReplace => "diff",
        EditFormatRecommendation::UnifiedDiff => "udiff",
        EditFormatRecommendation::WholeFile => "whole",
        EditFormatRecommendation::DiffFenced => "diff-fenced",
    }
}

/// Aider / LiteLLM style `provider/model` name.
pub fn overlay_model_name(profile: &CapabilityProfile) -> String {
    let lowered = profile.provider.to_ascii_lowercase();
    let provider = normalize_overlay_provider(&lowered);
    let model_id = profile.model_id.trim();
    if let Some(rest) = strip_overlay_model_prefix(model_id, provider, &lowered) {
        format!("{provider}/{rest}")
    } else {
        format!("{provider}/{model_id}")
    }
}

fn strip_overlay_model_prefix<'a>(
    model_id: &'a str,
    normalized: &str,
    raw_lower: &str,
) -> Option<&'a str> {
    let model_lower = model_id.to_ascii_lowercase();
    // Only strip this overlay's own provider (normalized family or raw host).
    // Do not strip openai/ from OpenRouter models such as openai/gpt-4o.
    for prefix in [normalized, raw_lower] {
        if prefix.is_empty() {
            continue;
        }
        let with_slash = format!("{prefix}/");
        if model_lower.starts_with(&with_slash) {
            let rest = model_id.get(with_slash.len()..).unwrap_or("");
            if !rest.is_empty() {
                return Some(rest);
            }
        }
    }
    None
}

pub(crate) fn normalize_overlay_provider(provider: &str) -> &str {
    let lowered = provider.to_ascii_lowercase();
    if is_groq_provider_label(&lowered) || lowered == "groq.com" {
        return "groq";
    }
    if is_bedrock_provider_label(&lowered) {
        return "bedrock";
    }
    if is_openai_codex_provider_label(&lowered) {
        return "openai-codex";
    }
    match lowered.as_str() {
        "openrouter.ai" | "openrouter" => "openrouter",
        "api.openai.com" | "openai" => "openai",
        "api.x.ai" | "x.ai" | "xai" | "grok" => "xai",
        "api.anthropic.com" | "anthropic" | "claude" => "anthropic",
        "lmstudio" | "lm_studio" => "lm_studio",
        "vllm" | "hosted_vllm" => "hosted_vllm",
        p if overlay_loopback_host(p) => "ollama",
        _ => provider,
    }
}

fn overlay_loopback_host(provider: &str) -> bool {
    matches!(
        provider,
        "localhost" | "127.0.0.1" | "::1" | "[::1]" | "0.0.0.0"
    ) || provider.starts_with("localhost:")
        || provider.starts_with("127.0.0.1:")
        || provider.starts_with("0.0.0.0:")
        || provider.starts_with("::1:")
        || provider.starts_with("[::1]:")
}

/// Catalog advertised window for Cline `contextWindow` / Aider `max_input_tokens`.
///
/// `profile` is unused (kept so the `cli` signature stays source-compatible).
/// This is not the measured floor ([`CapabilityProfile::recommended_context_tokens`]).
pub fn overlay_context_tokens(
    _profile: &CapabilityProfile,
    advertised: Option<u32>,
) -> Option<u32> {
    advertised
}

fn merge_overlay_file(path: &std::path::Path, file: &OverlayFiles) -> std::io::Result<String> {
    let existing = std::fs::read_to_string(path)?;
    match file.name {
        ".aider.model.settings.yml" => Ok(merge_aider_settings_yaml(&existing, &file.body)),
        ".aider.model.metadata.json" => merge_aider_metadata_json(&existing, &file.body),
        _ => Ok(file.body.clone()),
    }
}

/// First `/` only: `openrouter/anthropic/claude` is not `anthropic/claude`.
fn overlay_ids_same_model(left: &str, right: &str) -> bool {
    let Some((left_prefix, left_suffix)) = left.split_once('/') else {
        return left == right;
    };
    let Some((right_prefix, right_suffix)) = right.split_once('/') else {
        return false;
    };
    left_suffix == right_suffix
        && normalize_overlay_provider(left_prefix) == normalize_overlay_provider(right_prefix)
}

fn merge_aider_settings_yaml(existing: &str, incoming: &str) -> String {
    let Some(name_line) = incoming.lines().find(|l| l.starts_with("- name: ")) else {
        return incoming.to_owned();
    };
    let incoming_name = name_line.strip_prefix("- name: ").unwrap_or(name_line);
    let mut out = String::new();
    let mut skipping = false;
    let mut replaced = false;
    for line in existing.lines() {
        if line.starts_with("- name: ") {
            let existing_name = line.strip_prefix("- name: ").unwrap_or(line);
            if overlay_ids_same_model(existing_name, incoming_name) {
                skipping = true;
                if !replaced {
                    out.push_str(incoming);
                    if !incoming.ends_with('\n') {
                        out.push('\n');
                    }
                    replaced = true;
                }
                continue;
            }
            skipping = false;
        }
        if skipping {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    if !replaced {
        if !out.ends_with('\n') && !out.is_empty() {
            out.push('\n');
        }
        out.push_str(incoming);
        if !incoming.ends_with('\n') {
            out.push('\n');
        }
    }
    out
}

fn merge_aider_metadata_json(existing: &str, incoming: &str) -> std::io::Result<String> {
    let mut dest: serde_json::Map<String, serde_json::Value> = serde_json::from_str(existing)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let src: serde_json::Map<String, serde_json::Value> = serde_json::from_str(incoming)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    dest.retain(|dest_key, _| {
        !src.keys()
            .any(|incoming_key| overlay_ids_same_model(dest_key, incoming_key))
    });
    for (k, v) in src {
        dest.insert(k, v);
    }
    Ok(format!(
        "{}\n",
        serde_json::to_string_pretty(&dest)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{CapabilityLevel, CapabilityProfile, ProbeResult};

    pub(crate) fn sample_profile(
        search: CapabilityLevel,
        unified: CapabilityLevel,
        vision: CapabilityLevel,
    ) -> CapabilityProfile {
        let pr = |name: &str, level: CapabilityLevel| ProbeResult {
            name: name.to_owned(),
            score: match level {
                CapabilityLevel::Strong => 1.0,
                CapabilityLevel::Medium => 0.5,
                CapabilityLevel::Weak => 0.1,
            },
            max_score: 1.0,
            level,
            details: "test".to_owned(),

            encode_loss: Vec::new(),
        };
        let mut p = CapabilityProfile::unprobed("qwen2.5-coder", "ollama");
        p.tool_calling = pr("tool_calling", CapabilityLevel::Strong);
        p.json_output = pr("json_output", CapabilityLevel::Strong);
        p.instruction_following = pr("instruction_following", CapabilityLevel::Strong);
        p.search_replace = pr("search_replace", search);
        p.unified_diff = pr("unified_diff", unified);
        p.xml_tool_calling = pr("xml_tool_calling", CapabilityLevel::Medium);
        p.complex_tool_calling = pr("complex_tool_calling", CapabilityLevel::Strong);
        p.nested_arguments = pr("nested_arguments", CapabilityLevel::Strong);
        p.vision = pr("vision", vision);
        p.tool_selection = pr("tool_selection", CapabilityLevel::Medium);
        p.tool_restraint = pr("tool_restraint", CapabilityLevel::Strong);
        p.streaming_tool_calls = pr("streaming_tool_calls", CapabilityLevel::Strong);
        p.one_shot_tool_plan = pr("one_shot_tool_plan", CapabilityLevel::Strong);
        p.multi_turn_task_sequencing = pr("multi_turn_task_sequencing", CapabilityLevel::Strong);
        p.context_faithfulness = pr("context_faithfulness", CapabilityLevel::Strong);
        p.code_syntax = pr("code_syntax", CapabilityLevel::Strong);
        p.max_tokens_compliance = pr("max_tokens_compliance", CapabilityLevel::Strong);
        p.multi_turn_memory = pr("multi_turn_memory", CapabilityLevel::Strong);
        p.system_message_adherence = pr("system_message_adherence", CapabilityLevel::Strong);
        p.token_efficiency = pr("token_efficiency", CapabilityLevel::Strong);
        p.parallel_tool_scale = pr("parallel_tool_scale", CapabilityLevel::Strong);
        p.probed_at = 1_700_000_000;
        p.effective_context_tokens = Some(8192);
        p.probed_context_floor = Some(8192);
        p
    }

    #[test]
    fn overlay_name_maps_loopback_host_to_ollama() {
        let mut p = sample_profile(
            CapabilityLevel::Strong,
            CapabilityLevel::Medium,
            CapabilityLevel::Weak,
        );
        for host in ["localhost", "127.0.0.1", "::1", "[::1]", "0.0.0.0"] {
            p.provider = host.to_owned();
            assert_eq!(
                overlay_model_name(&p),
                "ollama/qwen2.5-coder",
                "loopback provider {host} must export as ollama"
            );
        }
    }

    #[test]
    fn overlay_name_prefixes_provider_when_model_has_no_slash() {
        let p = sample_profile(
            CapabilityLevel::Strong,
            CapabilityLevel::Medium,
            CapabilityLevel::Weak,
        );
        assert_eq!(overlay_model_name(&p), "ollama/qwen2.5-coder");
    }

    #[test]
    fn overlay_name_prefixes_openrouter_for_slash_model() {
        let mut p = sample_profile(
            CapabilityLevel::Strong,
            CapabilityLevel::Medium,
            CapabilityLevel::Weak,
        );
        p.model_id = "anthropic/claude-3.5-sonnet".to_owned();
        p.provider = "openrouter.ai".to_owned();
        assert_eq!(
            overlay_model_name(&p),
            "openrouter/anthropic/claude-3.5-sonnet"
        );
    }

    #[test]
    fn overlay_name_keeps_already_namespaced_model() {
        let mut p = sample_profile(
            CapabilityLevel::Strong,
            CapabilityLevel::Medium,
            CapabilityLevel::Weak,
        );
        p.provider = "openai".to_owned();
        p.model_id = "openai/gpt-4o".to_owned();
        assert_eq!(overlay_model_name(&p), "openai/gpt-4o");
    }

    #[test]
    fn overlay_name_keeps_openrouter_openai_model() {
        let mut p = sample_profile(
            CapabilityLevel::Strong,
            CapabilityLevel::Medium,
            CapabilityLevel::Weak,
        );
        p.model_id = "openai/gpt-4o".to_owned();
        p.provider = "openrouter".to_owned();
        assert_eq!(
            overlay_model_name(&p),
            "openrouter/openai/gpt-4o",
            "Aider/LiteLLM expect openrouter/openai/gpt-4o, not openrouter/gpt-4o"
        );
        p.provider = "openrouter.ai".to_owned();
        assert_eq!(
            overlay_model_name(&p),
            "openrouter/openai/gpt-4o",
            "openrouter.ai must not strip the openai/ vendor prefix"
        );
    }

    #[test]
    fn overlay_name_strips_mixed_case_provider_prefix() {
        let mut p = sample_profile(
            CapabilityLevel::Strong,
            CapabilityLevel::Medium,
            CapabilityLevel::Weak,
        );
        p.provider = "openai".to_owned();
        p.model_id = "OpenAI/gpt-4o".to_owned();
        assert_eq!(
            overlay_model_name(&p),
            "openai/gpt-4o",
            "mixed-case OpenAI/ prefix must not become openai/OpenAI/gpt-4o"
        );
    }

    #[test]
    fn overlay_name_prefixes_slash_model_unless_already_prefixed() {
        let mut p = sample_profile(
            CapabilityLevel::Strong,
            CapabilityLevel::Medium,
            CapabilityLevel::Weak,
        );
        p.model_id = "library/qwen".to_owned();
        assert_eq!(
            overlay_model_name(&p),
            "ollama/library/qwen",
            "ollama + library/qwen must keep the provider prefix"
        );
    }

    #[test]
    fn overlay_name_maps_lmstudio_to_lm_studio() {
        let mut p = sample_profile(
            CapabilityLevel::Strong,
            CapabilityLevel::Medium,
            CapabilityLevel::Weak,
        );
        p.provider = "lmstudio".to_owned();
        assert_eq!(
            overlay_model_name(&p),
            "lm_studio/qwen2.5-coder",
            "Aider/LiteLLM expect lm_studio/, not lmstudio/"
        );
        p.provider = "LMStudio".to_owned();
        assert_eq!(
            overlay_model_name(&p),
            "lm_studio/qwen2.5-coder",
            "mixed-case LMStudio must export as lm_studio/"
        );
        p.provider = "lm_studio".to_owned();
        assert_eq!(
            overlay_model_name(&p),
            "lm_studio/qwen2.5-coder",
            "already-normalized lm_studio must stay lm_studio"
        );
    }

    #[test]
    fn overlay_name_maps_vllm_to_hosted_vllm() {
        let mut p = sample_profile(
            CapabilityLevel::Strong,
            CapabilityLevel::Medium,
            CapabilityLevel::Weak,
        );
        p.provider = "vllm".to_owned();
        assert_eq!(
            overlay_model_name(&p),
            "hosted_vllm/qwen2.5-coder",
            "LiteLLM OpenAI-compat expects hosted_vllm/, not vllm/"
        );
        p.provider = "hosted_vllm".to_owned();
        assert_eq!(
            overlay_model_name(&p),
            "hosted_vllm/qwen2.5-coder",
            "already-normalized hosted_vllm must stay hosted_vllm"
        );
    }

    #[test]
    fn overlay_name_keeps_grok_build_off_xai() {
        let mut p = sample_profile(
            CapabilityLevel::Strong,
            CapabilityLevel::Medium,
            CapabilityLevel::Weak,
        );
        p.model_id = "grok-4".to_owned();
        for provider in [
            "grok-build",
            "xai-grok-build",
            "cli-chat-proxy.grok.com",
            "grok-build-messages",
        ] {
            p.provider = provider.to_owned();
            assert_eq!(
                overlay_model_name(&p),
                format!("{provider}/grok-4"),
                "{provider} must not map to xai (wrong host)"
            );
            assert_eq!(
                normalize_overlay_provider(provider),
                provider,
                "{provider} must stay {provider}, not xai"
            );
        }
        p.provider = "grok".to_owned();
        assert_eq!(
            overlay_model_name(&p),
            "xai/grok-4",
            "plain grok still maps to xai"
        );
    }

    #[test]
    fn aider_edit_format_maps_ladder() {
        assert_eq!(
            aider_edit_format(EditFormatRecommendation::SearchReplace),
            "diff"
        );
        assert_eq!(
            aider_edit_format(EditFormatRecommendation::UnifiedDiff),
            "udiff"
        );
        assert_eq!(
            aider_edit_format(EditFormatRecommendation::WholeFile),
            "whole"
        );
        assert_eq!(
            aider_edit_format(EditFormatRecommendation::DiffFenced),
            "diff-fenced"
        );
    }

    #[test]
    fn merge_aider_overlay_ids_same_model_matches_family_aliases_only() {
        assert!(overlay_ids_same_model(
            "groq/llama-3.1-8b-instant",
            "api.groq.com/llama-3.1-8b-instant"
        ));
        assert!(overlay_ids_same_model(
            "groq/llama-3.1-8b-instant",
            "groq.com/llama-3.1-8b-instant"
        ));
        assert!(overlay_ids_same_model(
            "bedrock/amazon.nova-lite-v1:0",
            "amazon-bedrock/amazon.nova-lite-v1:0"
        ));
        assert!(overlay_ids_same_model(
            "bedrock/amazon.nova-lite-v1:0",
            "bedrock-runtime.us-east-1.amazonaws.com/amazon.nova-lite-v1:0"
        ));
        assert!(!overlay_ids_same_model("groq/a", "groq/b"));
        assert!(!overlay_ids_same_model("groq/foo", "openai/foo"));
        assert!(!overlay_ids_same_model(
            "openrouter/anthropic/claude",
            "anthropic/claude"
        ));
        assert!(overlay_ids_same_model(
            "lm_studio/qwen2.5-coder",
            "lmstudio/qwen2.5-coder"
        ));
        assert!(overlay_ids_same_model(
            "hosted_vllm/qwen2.5-coder",
            "vllm/qwen2.5-coder"
        ));
        assert!(!overlay_ids_same_model("grok-build/grok-4", "xai/grok-4"));
        assert!(overlay_ids_same_model("openai-codex/gpt-5", "codex/gpt-5"));
        assert!(!overlay_ids_same_model(
            "openai-codex/gpt-5",
            "openai/gpt-5"
        ));
    }

    #[test]
    fn merge_aider_settings_appends_other_model() {
        let existing = "- name: other/m\n  edit_format: whole\n  use_repo_map: false\n";
        let incoming = "- name: ollama/qwen2.5-coder\n  edit_format: diff\n  use_repo_map: true\n";
        let merged = merge_aider_settings_yaml(existing, incoming);
        assert!(merged.contains("other/m"), "{merged}");
        assert!(merged.contains("ollama/qwen2.5-coder"), "{merged}");
    }

    #[test]
    fn merge_aider_settings_replaces_same_model() {
        let existing =
            "- name: ollama/qwen2.5-coder\n  edit_format: whole\n  use_repo_map: false\n";
        let incoming = "- name: ollama/qwen2.5-coder\n  edit_format: diff\n  use_repo_map: true\n";
        let merged = merge_aider_settings_yaml(existing, incoming);
        assert_eq!(merged.matches("- name:").count(), 1);
        assert!(merged.contains("edit_format: diff"), "{merged}");
        assert!(!merged.contains("whole"), "{merged}");
    }

    #[test]
    fn merge_aider_settings_replaces_groq_host_alias() {
        let existing = "- name: api.groq.com/llama-3.1-8b-instant\n  edit_format: whole\n  use_repo_map: false\n";
        let incoming =
            "- name: groq/llama-3.1-8b-instant\n  edit_format: diff\n  use_repo_map: true\n";
        let merged = merge_aider_settings_yaml(existing, incoming);
        assert!(merged.contains("groq/llama-3.1-8b-instant"), "{merged}");
        assert!(!merged.contains("api.groq.com/"), "{merged}");
    }

    #[test]
    fn merge_aider_settings_replaces_bedrock_alias() {
        let existing = "- name: amazon-bedrock/amazon.nova-lite-v1:0\n  edit_format: whole\n  use_repo_map: false\n";
        let incoming =
            "- name: bedrock/amazon.nova-lite-v1:0\n  edit_format: diff\n  use_repo_map: true\n";
        let merged = merge_aider_settings_yaml(existing, incoming);
        assert!(merged.contains("bedrock/amazon.nova-lite-v1:0"), "{merged}");
        assert!(!merged.contains("amazon-bedrock/"), "{merged}");
        assert_eq!(merged.matches("- name:").count(), 1);
    }

    #[test]
    fn merge_aider_metadata_replaces_groq_host_alias() {
        let existing =
            "{\n  \"api.groq.com/m\": { \"litellm_provider\": \"groq\", \"mode\": \"chat\" }\n}\n";
        let incoming =
            "{\n  \"groq/m\": { \"litellm_provider\": \"groq\", \"mode\": \"chat\" }\n}\n";
        let merged = merge_aider_metadata_json(existing, incoming).expect("merge");
        let dest: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&merged).expect("json");
        assert!(dest.contains_key("groq/m"), "{merged}");
        assert!(!dest.contains_key("api.groq.com/m"), "{merged}");
        assert_eq!(dest.len(), 1, "{merged}");
    }

    #[test]
    fn merge_aider_settings_appends_other_groq_model() {
        let existing = "- name: api.groq.com/a\n  edit_format: whole\n  use_repo_map: false\n";
        let incoming = "- name: groq/b\n  edit_format: diff\n  use_repo_map: true\n";
        let merged = merge_aider_settings_yaml(existing, incoming);
        assert!(merged.contains("api.groq.com/a"), "{merged}");
        assert!(merged.contains("groq/b"), "{merged}");
    }

    #[test]
    #[cfg(unix)]
    fn write_to_refuses_symlink_dest() {
        let dir = tempfile::tempdir().expect("temp");
        let target = dir.path().join("real.yml");
        std::fs::write(&target, b"keep\n").expect("target");
        let dest = dir.path().join(".aider.model.settings.yml");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&target, &dest).expect("symlink");
            let overlay = HostOverlay::aider(
                &sample_profile(
                    CapabilityLevel::Strong,
                    CapabilityLevel::Medium,
                    CapabilityLevel::Weak,
                ),
                None,
            );
            let err = overlay.write_to(dir.path()).expect_err("symlink");
            assert!(err.to_string().contains("symlink"), "{err}");
            assert_eq!(std::fs::read_to_string(&target).expect("read"), "keep\n");
        }
    }
}
