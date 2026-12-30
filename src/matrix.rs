//! Plumbing conformance table. Pass / degraded / fail / skipped. No composite score.

use serde::{Deserialize, Serialize};

use crate::cache::ProbeCache;
use crate::text::replace_control_characters;
use crate::types::{CapabilityLevel, CapabilityProfile, EditFormatRecommendation, SuiteTier};

/// One plumbing cell. Not a rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlumbingCell {
    /// Host can use the capability as-is.
    Pass,
    /// Works with a host workaround (XML, JSON repair, unified diff).
    Degraded,
    /// Missing or unusable after a completed measurement.
    Fail,
    /// Dimension was not measured (policy/full skip or unprobed default).
    Skipped,
}

/// One cached model's plumbing cells.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlumbingRow {
    /// Model id from the cache row.
    pub model: String,
    /// Provider label from the cache row.
    pub provider: String,
    /// Native tool calling completed Medium or stronger. Unmeasured is skipped.
    pub native_tools: PlumbingCell,
    /// Native Strong or Medium is pass. XML Strong or Medium is degraded.
    /// Both unmeasured is skipped. Measured Weak native with unmeasured XML is fail.
    pub xml_fallback: PlumbingCell,
    /// Streaming tool-call probe completed Medium or stronger. Unmeasured is skipped.
    pub streaming_tool_calls: PlumbingCell,
    /// Nested-argument probe completed Medium or stronger. Unmeasured is skipped.
    pub nested_args: PlumbingCell,
    /// Complex / multi-tool probe completed Medium or stronger. Unmeasured is skipped.
    pub complex_tools: PlumbingCell,
    /// Parallel floor: at least 2 pass, 1 degraded, else fail. Unmeasured is skipped.
    pub parallel_floor: PlumbingCell,
    /// JSON Strong pass, Medium (repair) degraded, Weak fail. Unmeasured is skipped.
    pub json_output: PlumbingCell,
    /// Search/replace pass, unified diff degraded, whole file fail.
    /// Both unmeasured is skipped.
    pub edit_format: PlumbingCell,
    /// A measured context floor exists.
    ///
    /// Skipped when faithfulness was not measured and both token fields
    /// are empty. A completed probe with no floor is fail.
    pub measured_context_floor: PlumbingCell,
    /// A measured provider output cap exists.
    pub max_output_tokens: PlumbingCell,
    /// `constraintPlacement` was measured (`system` or `user`).
    ///
    /// Skipped when the diagnostic was not run or the probe failed.
    /// A measured Weak row is `user`, so it is pass. Never invent `system`.
    pub constraint_placement: PlumbingCell,
}

/// Compatibility table for one provider. No overall score.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlumbingMatrix {
    /// Provider filter used to build the table. Empty when unfiltered.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub provider: String,
    /// One row per model, sorted by model id.
    pub rows: Vec<PlumbingRow>,
}

impl PlumbingRow {
    /// Score one profile. Semantic probes stay out.
    ///
    /// Unspecified suite treats an omitted output cap as fail (completed
    /// measurement with no parsed ceiling).
    pub fn from_profile(profile: &CapabilityProfile) -> Self {
        Self::from_profile_with_suite(profile, None)
    }

    /// Score one profile with the cache-row suite (policy / full / all).
    pub fn from_profile_with_suite(profile: &CapabilityProfile, suite: Option<SuiteTier>) -> Self {
        Self {
            model: replace_control_characters(&profile.model_id),
            provider: replace_control_characters(&profile.provider),
            native_tools: measured_medium_pass(&profile.tool_calling),
            xml_fallback: xml_cell(profile),
            streaming_tool_calls: measured_medium_pass(&profile.streaming_tool_calls),
            nested_args: measured_medium_pass(&profile.nested_arguments),
            complex_tools: measured_medium_pass(&profile.complex_tool_calling),
            parallel_floor: parallel_cell(profile),
            json_output: json_cell(profile),
            edit_format: edit_cell(profile),
            measured_context_floor: context_floor_cell(profile),
            max_output_tokens: output_cap_cell(profile, suite),
            constraint_placement: constraint_cell(profile),
        }
    }
}

impl PlumbingMatrix {
    /// Build a table from cached profiles for `provider`.
    ///
    /// Reads the cache only. Does not call a model. When the same model
    /// has several suite rows, the richest suite wins (all, then full,
    /// then policy).
    pub fn from_cache(cache: &ProbeCache, provider: &str) -> Self {
        Self::from_cache_filter(cache, Some(provider))
    }

    /// Build a table, optionally filtered by provider.
    ///
    /// `None` includes every current-suite row. Empty `provider` in the
    /// JSON object is omitted.
    pub fn from_cache_filter(cache: &ProbeCache, provider: Option<&str>) -> Self {
        let filter = provider.map(str::trim).filter(|s| !s.is_empty());
        let rows = cache
            .matrix_entries(filter)
            .into_iter()
            .map(|entry| PlumbingRow::from_profile_with_suite(entry.profile, Some(entry.suite)))
            .collect();
        Self {
            provider: filter.unwrap_or("").to_owned(),
            rows,
        }
    }
}

fn context_floor_cell(profile: &CapabilityProfile) -> PlumbingCell {
    if profile.effective_context_tokens.is_some() || profile.probed_context_floor.is_some() {
        return PlumbingCell::Pass;
    }
    let faith = &profile.context_faithfulness;
    if faith.is_skipped() || faith.is_unprobed_default() || faith.is_synthesized_error() {
        PlumbingCell::Skipped
    } else {
        PlumbingCell::Fail
    }
}

fn output_cap_cell(profile: &CapabilityProfile, suite: Option<SuiteTier>) -> PlumbingCell {
    if profile.max_output_tokens.is_some() {
        return PlumbingCell::Pass;
    }
    match suite {
        Some(SuiteTier::Policy) => PlumbingCell::Skipped,
        Some(SuiteTier::All | SuiteTier::Full) | None => PlumbingCell::Fail,
    }
}

fn constraint_cell(profile: &CapabilityProfile) -> PlumbingCell {
    if profile.constraint_placement().is_some() {
        return PlumbingCell::Pass;
    }
    if profile.system_message_adherence.is_skipped()
        || profile.system_message_adherence.is_unprobed_default()
        || profile.system_message_adherence.is_synthesized_error()
    {
        return PlumbingCell::Skipped;
    }
    PlumbingCell::Fail
}

fn measured_medium_pass(pr: &crate::types::ProbeResult) -> PlumbingCell {
    match pr.measured_level() {
        Some(CapabilityLevel::Strong | CapabilityLevel::Medium) => PlumbingCell::Pass,
        Some(CapabilityLevel::Weak) => PlumbingCell::Fail,
        None => PlumbingCell::Skipped,
    }
}

fn xml_cell(profile: &CapabilityProfile) -> PlumbingCell {
    match (
        profile.tool_calling.measured_level(),
        profile.xml_tool_calling.measured_level(),
    ) {
        (Some(CapabilityLevel::Strong | CapabilityLevel::Medium), _) => PlumbingCell::Pass,
        (_, Some(CapabilityLevel::Strong | CapabilityLevel::Medium)) => PlumbingCell::Degraded,
        (None, None) => PlumbingCell::Skipped,
        _ => PlumbingCell::Fail,
    }
}

fn parallel_cell(profile: &CapabilityProfile) -> PlumbingCell {
    match profile.verified_parallel_tool_calls() {
        None => PlumbingCell::Skipped,
        Some(n) if n >= 2 => PlumbingCell::Pass,
        Some(1) => PlumbingCell::Degraded,
        Some(_) => PlumbingCell::Fail,
    }
}

fn json_cell(profile: &CapabilityProfile) -> PlumbingCell {
    match profile.json_output.measured_level() {
        Some(CapabilityLevel::Strong) => PlumbingCell::Pass,
        Some(CapabilityLevel::Medium) => PlumbingCell::Degraded,
        Some(CapabilityLevel::Weak) => PlumbingCell::Fail,
        None => PlumbingCell::Skipped,
    }
}

fn edit_cell(profile: &CapabilityProfile) -> PlumbingCell {
    if profile.search_replace.measured_level().is_none()
        && profile.unified_diff.measured_level().is_none()
    {
        return PlumbingCell::Skipped;
    }
    match profile.best_edit_format() {
        EditFormatRecommendation::SearchReplace => PlumbingCell::Pass,
        EditFormatRecommendation::UnifiedDiff | EditFormatRecommendation::DiffFenced => {
            PlumbingCell::Degraded
        }
        EditFormatRecommendation::WholeFile => PlumbingCell::Fail,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ProbeResult;

    fn probe(name: &str, level: CapabilityLevel) -> ProbeResult {
        ProbeResult {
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
        }
    }

    fn profile() -> CapabilityProfile {
        let mut p = CapabilityProfile::unprobed("m", "ollama");
        p.tool_calling = probe("tool_calling", CapabilityLevel::Strong);
        p.json_output = probe("json_output", CapabilityLevel::Strong);
        p.instruction_following = probe("instruction_following", CapabilityLevel::Strong);
        p.search_replace = probe("search_replace", CapabilityLevel::Strong);
        p.unified_diff = probe("unified_diff", CapabilityLevel::Medium);
        p.xml_tool_calling = probe("xml_tool_calling", CapabilityLevel::Weak);
        p.complex_tool_calling = probe("complex_tool_calling", CapabilityLevel::Strong);
        p.nested_arguments = probe("nested_arguments", CapabilityLevel::Strong);
        p.vision = probe("vision", CapabilityLevel::Weak);
        p.tool_selection = probe("tool_selection", CapabilityLevel::Medium);
        p.tool_restraint = probe("tool_restraint", CapabilityLevel::Strong);
        p.streaming_tool_calls = probe("streaming_tool_calls", CapabilityLevel::Strong);
        p.one_shot_tool_plan = probe("one_shot_tool_plan", CapabilityLevel::Strong);
        p.multi_turn_task_sequencing = probe("multi_turn_task_sequencing", CapabilityLevel::Strong);
        p.context_faithfulness = probe("context_faithfulness", CapabilityLevel::Strong);
        p.code_syntax = probe("code_syntax", CapabilityLevel::Strong);
        p.max_tokens_compliance = probe("max_tokens_compliance", CapabilityLevel::Strong);
        p.multi_turn_memory = probe("multi_turn_memory", CapabilityLevel::Strong);
        p.system_message_adherence = probe("system_message_adherence", CapabilityLevel::Strong);
        p.token_efficiency = probe("token_efficiency", CapabilityLevel::Strong);
        p.parallel_tool_scale = probe("parallel_tool_scale", CapabilityLevel::Strong);
        p.probed_at = 1;
        p.effective_context_tokens = Some(8192);
        p.probed_context_floor = Some(8192);
        p
    }

    #[test]
    fn line_separator_model_id_prints_as_question_mark() {
        let profile = CapabilityProfile::unprobed("\u{2028}", "\u{2029}");
        let row = PlumbingRow::from_profile(&profile);
        assert_eq!(row.model, "?");
        assert_eq!(row.provider, "?");
        assert!(!row.model.contains('\u{2028}'));
        let via_suite = PlumbingRow::from_profile_with_suite(&profile, Some(SuiteTier::Policy));
        assert_eq!(via_suite.model, "?");
        assert_eq!(via_suite.provider, "?");
        let json = serde_json::to_string(&row).expect("row json");
        assert!(!json.contains('\u{2028}'), "{json:?}");
        assert!(!json.contains('\u{2029}'), "{json:?}");
    }

    #[test]
    fn strong_plumbing_is_pass() {
        let row = PlumbingRow::from_profile(&profile());
        assert_eq!(row.native_tools, PlumbingCell::Pass);
        assert_eq!(row.xml_fallback, PlumbingCell::Pass);
        assert_eq!(row.streaming_tool_calls, PlumbingCell::Pass);
        assert_eq!(row.nested_args, PlumbingCell::Pass);
        assert_eq!(row.complex_tools, PlumbingCell::Pass);
        assert_eq!(row.parallel_floor, PlumbingCell::Pass);
        assert_eq!(row.json_output, PlumbingCell::Pass);
        assert_eq!(row.edit_format, PlumbingCell::Pass);
        assert_eq!(row.measured_context_floor, PlumbingCell::Pass);
        assert_eq!(row.max_output_tokens, PlumbingCell::Fail);
        assert_eq!(row.constraint_placement, PlumbingCell::Pass);
    }

    #[test]
    fn measured_output_cap_is_pass() {
        let mut p = profile();
        p.max_output_tokens = Some(4096);
        let row = PlumbingRow::from_profile(&p);
        assert_eq!(row.max_output_tokens, PlumbingCell::Pass);
    }

    #[test]
    fn omitted_output_cap_is_fail() {
        let p = profile();
        assert!(p.max_output_tokens.is_none());
        let row = PlumbingRow::from_profile(&p);
        assert_eq!(row.max_output_tokens, PlumbingCell::Fail);
    }

    #[test]
    fn unmeasured_context_floor_is_skipped() {
        for details in [
            "Not probed (cached before this probe existed)",
            "Skipped: free-tier model, conserving API budget",
            "Probe failed: timeout",
        ] {
            let mut p = profile();
            p.context_faithfulness.details = details.to_owned();
            p.effective_context_tokens = None;
            p.probed_context_floor = None;
            let row = PlumbingRow::from_profile(&p);
            assert_eq!(
                row.measured_context_floor,
                PlumbingCell::Skipped,
                "{details}"
            );
        }
    }

    #[test]
    fn completed_context_probe_without_floor_is_fail() {
        let mut p = profile();
        p.context_faithfulness.details = "no rung passed".to_owned();
        p.effective_context_tokens = None;
        p.probed_context_floor = None;
        let row = PlumbingRow::from_profile(&p);
        assert_eq!(row.measured_context_floor, PlumbingCell::Fail);
    }

    #[test]
    fn skipped_constraint_placement_is_skipped() {
        let mut p = profile();
        p.system_message_adherence = ProbeResult {
            name: "system_message_adherence".into(),
            score: 0.5,
            max_score: 1.0,
            level: CapabilityLevel::Medium,
            details: "Skipped: policy suite (use --suite=full or --suite=all)".into(),

            encode_loss: Vec::new(),
        };
        assert!(p.constraint_placement().is_none());
        let row = PlumbingRow::from_profile(&p);
        assert_eq!(row.constraint_placement, PlumbingCell::Skipped);
    }

    #[test]
    fn probe_failed_constraint_placement_is_skipped() {
        let mut p = profile();
        p.system_message_adherence = ProbeResult {
            name: "system_message_adherence".into(),
            score: 0.5,
            max_score: 1.0,
            level: CapabilityLevel::Medium,
            details: "Probe failed: timeout".into(),

            encode_loss: Vec::new(),
        };
        assert!(p.constraint_placement().is_none());
        let row = PlumbingRow::from_profile(&p);
        assert_eq!(row.constraint_placement, PlumbingCell::Skipped);
    }

    #[test]
    fn policy_omitted_output_cap_is_skipped() {
        let p = profile();
        assert!(p.max_output_tokens.is_none());
        let row = PlumbingRow::from_profile_with_suite(&p, Some(SuiteTier::Policy));
        assert_eq!(row.max_output_tokens, PlumbingCell::Skipped);
    }

    #[test]
    fn all_suite_omitted_output_cap_is_fail() {
        let p = profile();
        let row = PlumbingRow::from_profile_with_suite(&p, Some(SuiteTier::All));
        assert_eq!(row.max_output_tokens, PlumbingCell::Fail);
    }

    #[test]
    fn full_suite_omitted_output_cap_is_fail() {
        let p = profile();
        let row = PlumbingRow::from_profile_with_suite(&p, Some(SuiteTier::Full));
        assert_eq!(row.max_output_tokens, PlumbingCell::Fail);
    }

    #[test]
    fn xml_only_is_degraded() {
        let mut p = profile();
        p.tool_calling = probe("tool_calling", CapabilityLevel::Weak);
        p.xml_tool_calling = probe("xml_tool_calling", CapabilityLevel::Medium);
        let row = PlumbingRow::from_profile(&p);
        assert_eq!(row.native_tools, PlumbingCell::Fail);
        assert_eq!(row.xml_fallback, PlumbingCell::Degraded);
    }

    #[test]
    fn json_medium_is_degraded() {
        let mut p = profile();
        p.json_output = probe("json_output", CapabilityLevel::Medium);
        let row = PlumbingRow::from_profile(&p);
        assert_eq!(row.json_output, PlumbingCell::Degraded);
    }

    #[test]
    fn unified_diff_only_is_degraded_edit() {
        let mut p = profile();
        p.search_replace = probe("search_replace", CapabilityLevel::Weak);
        p.unified_diff = probe("unified_diff", CapabilityLevel::Medium);
        let row = PlumbingRow::from_profile(&p);
        assert_eq!(row.edit_format, PlumbingCell::Degraded);
    }

    #[test]
    fn parallel_one_is_degraded() {
        let mut p = profile();
        p.parallel_tool_scale = ProbeResult {
            name: "parallel_tool_scale".into(),
            score: 0.2,
            max_score: 1.0,
            level: CapabilityLevel::Weak,
            details: "one call".into(),

            encode_loss: Vec::new(),
        };
        let row = PlumbingRow::from_profile(&p);
        assert_eq!(row.parallel_floor, PlumbingCell::Degraded);
    }

    #[test]
    fn skipped_native_is_skipped_measured_weak_is_fail() {
        let mut skipped = profile();
        skipped.tool_calling = ProbeResult {
            name: "tool_calling".into(),
            score: 0.5,
            max_score: 1.0,
            level: CapabilityLevel::Medium,
            details: "Skipped: policy suite (use --suite=full or --suite=all)".into(),

            encode_loss: Vec::new(),
        };
        let skipped_row = PlumbingRow::from_profile(&skipped);
        assert_eq!(skipped_row.native_tools, PlumbingCell::Skipped);

        let mut weak = profile();
        weak.tool_calling = probe("tool_calling", CapabilityLevel::Weak);
        let weak_row = PlumbingRow::from_profile(&weak);
        assert_eq!(weak_row.native_tools, PlumbingCell::Fail);
    }

    #[test]
    fn probe_failed_json_is_skipped_measured_weak_is_fail() {
        let mut failed = profile();
        failed.json_output = ProbeResult {
            name: "json_output".into(),
            score: 0.5,
            max_score: 1.0,
            level: CapabilityLevel::Medium,
            details: "Probe failed: timeout".into(),

            encode_loss: Vec::new(),
        };
        assert!(failed.json_output.details.starts_with("Probe failed:"));
        let failed_row = PlumbingRow::from_profile(&failed);
        assert_eq!(failed_row.json_output, PlumbingCell::Skipped);

        let mut weak = profile();
        weak.json_output = probe("json_output", CapabilityLevel::Weak);
        let weak_row = PlumbingRow::from_profile(&weak);
        assert_eq!(weak_row.json_output, PlumbingCell::Fail);
    }

    #[test]
    fn unprobed_parallel_floor_is_skipped_measured_weak_is_fail() {
        let mut card = CapabilityProfile::unprobed("m", "ollama");
        if card.parallel_tool_scale.measured_level().is_some() {
            card.parallel_tool_scale.level = CapabilityLevel::Medium;
            card.parallel_tool_scale.details = "Skipped: not measured".into();
        }
        let row = PlumbingRow::from_profile(&card);
        assert_eq!(row.parallel_floor, PlumbingCell::Skipped);

        let mut weak = profile();
        weak.parallel_tool_scale = probe("parallel_tool_scale", CapabilityLevel::Weak);
        let weak_row = PlumbingRow::from_profile(&weak);
        assert_eq!(weak_row.parallel_floor, PlumbingCell::Fail);
    }

    #[test]
    fn matrix_json_has_no_composite() {
        let mut cache = ProbeCache::default();
        cache.put(profile()).expect("cache id");
        let matrix = PlumbingMatrix::from_cache(&cache, "ollama");
        let value = serde_json::to_value(&matrix).unwrap();
        assert!(value.get("score").is_none(), "{value}");
        assert!(value.get("overall").is_none(), "{value}");
        assert!(value.get("rank").is_none(), "{value}");
        assert_eq!(value["rows"].as_array().unwrap().len(), 1);
        assert!(value["rows"][0].get("score").is_none(), "{value}");
    }

    #[test]
    fn empty_cache_has_no_rows() {
        let cache = ProbeCache::default();
        let matrix = PlumbingMatrix::from_cache(&cache, "ollama");
        assert!(matrix.rows.is_empty());
    }

    #[test]
    fn blank_provider_lists_every_cached_row() {
        let mut cache = ProbeCache::default();
        cache.put(profile()).expect("cache id");
        for provider in ["", "  ", "\t"] {
            let matrix = PlumbingMatrix::from_cache(&cache, provider);
            assert!(matrix.provider.is_empty(), "{provider:?} {matrix:?}");
            assert_eq!(matrix.rows.len(), 1, "{provider:?}");
        }
    }

    #[test]
    fn unfiltered_cache_omits_provider_field() {
        let mut cache = ProbeCache::default();
        cache.put(profile()).expect("cache id");
        let matrix = PlumbingMatrix::from_cache_filter(&cache, None);
        assert!(matrix.provider.is_empty());
        let value = serde_json::to_value(&matrix).unwrap();
        assert!(value.get("provider").is_none(), "{value}");
        assert_eq!(value["rows"].as_array().unwrap().len(), 1);
    }
}
