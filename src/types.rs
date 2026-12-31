//! Capability probe results and host policy methods.
//!
//! canact owns [`CapabilityLevel`], [`CapabilityProfile`], [`classify`],
//! and the policy methods on the profile (`max_tools`, `best_edit_format`,
//! `needs_xml_fallback`, `meets`, and related getters).
//!
//! Bline will `pub use` these types from `bline-types` and add a
//! `CapabilityProfileExt` trait for `meets_requirements`,
//! `tool_eligibility`, and `tool_selection_level` if it keeps those
//! Bline-only wrappers. [`CapabilityProfile::meets`] takes caller-supplied
//! `(name, level)` pairs. Bline must zip [`REQUIREMENT_DIMENSION_NAMES`]
//! ([`DIMENSION_NAMES`]`[0..9]`), not [`CORE_DIMENSION_NAMES`].
//! Re-exporting the types is not enough for `tool_filter.rs` to compile;
//! every call site must import `CapabilityProfileExt`.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};

/// Individual probe result.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProbeResult {
    /// Name of the probe (e.g. `"tool_calling"`).
    pub name: String,
    /// Achieved score in the range `0.0..=1.0`.
    pub score: f32,
    /// Maximum achievable score (always `1.0` for the built-in probes).
    pub max_score: f32,
    /// Classified capability level derived from the score.
    /// `tool_selection` may store Medium when [`classify`] would not,
    /// so `max_tools` is neither 10 nor unlimited.
    pub level: CapabilityLevel,
    /// Human-readable explanation of how the score was determined.
    pub details: String,
    /// Mapper diagnostics for this probe call. Empty when the host sent none.
    /// Not a score. `classify`, `details`, and `measured_level` ignore it.
    /// The host-policy JSON card copies a non-empty list to `encodeLoss`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub encode_loss: Vec<String>,
}

impl ProbeResult {
    /// Synthesized `resolve_probe` error (timeout / 429 / 5xx), not a
    /// completed score. Details always start with `Probe failed:`.
    pub fn is_synthesized_error(&self) -> bool {
        self.details.starts_with("Probe failed:")
    }

    /// Serde default for a dimension that was missing from an old cache.
    pub fn is_unprobed_default(&self) -> bool {
        self.details
            .starts_with("Not probed (cached before this probe existed)")
    }

    /// Cheap or vision skip (`Skipped:` prefix). XML inferred Strong is not skipped.
    pub fn is_skipped(&self) -> bool {
        self.details.starts_with("Skipped:")
    }

    /// Level host policy uses. Skips, unprobed defaults, and synthesized
    /// errors are Weak even when the stored `level` is Medium.
    pub fn completed_level(&self) -> CapabilityLevel {
        self.measured_level().unwrap_or(CapabilityLevel::Weak)
    }

    /// Completed score only. Transient / skip / unprobed are `None`.
    pub fn measured_level(&self) -> Option<CapabilityLevel> {
        if self.is_synthesized_error() || self.is_unprobed_default() || self.is_skipped() {
            None
        } else {
            Some(self.level)
        }
    }
}

/// Recommended edit format based on probe results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditFormatRecommendation {
    /// Targeted search/replace blocks. For strong models.
    SearchReplace,
    /// Unified diff format. Middle ground.
    UnifiedDiff,
    /// Rewrite the entire file. For weak models.
    WholeFile,
    /// Search/replace blocks wrapped in fenced code blocks. For Gemini models.
    DiffFenced,
}

/// Where a host should put hard constraints.
///
/// Medium or stronger [`CapabilityProfile::system_message_adherence`]
/// means the system prompt is enough. Weak means repeat critical
/// constraints in the user turn. Not a capability rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintPlacement {
    /// Constraints can live in the system prompt.
    System,
    /// Repeat critical constraints in the user turn.
    User,
}

/// How far a host should run an agent loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentLoop {
    /// Sequencing completed Strong: full multi-turn loop.
    Full,
    /// Sequencing completed Medium: host-assisted loop.
    Assisted,
    /// Sequencing completed Weak: single shot.
    Single,
}

/// Capability level for a probe dimension.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityLevel {
    /// Score below 0.4.
    #[default]
    Weak,
    /// Score in `0.4..0.8`.
    Medium,
    /// Score at or above 0.8.
    Strong,
}

/// Exit bar for `canact probe --fail-on`.
///
/// Skipped probes, unprobed defaults, and synthesized errors are not measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailOn {
    /// A completed dimension measured [`CapabilityLevel::Weak`].
    Weak,
    /// A completed dimension measured below [`CapabilityLevel::Strong`].
    Degraded,
}

impl FailOn {
    /// Parse `weak` or `degraded`. Surrounding spaces are ignored.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "weak" => Some(Self::Weak),
            "degraded" => Some(Self::Degraded),
            _ => None,
        }
    }

    /// CLI token (`weak` or `degraded`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Weak => "weak",
            Self::Degraded => "degraded",
        }
    }
}

/// Suite cost tier (`--suite=policy|full|all`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SuiteTier {
    /// Host-policy fields only. Alias: `--cheap`.
    #[default]
    Policy,
    /// Policy plus sequencing and the full context ladder. Alias: `--full`.
    Full,
    /// Full plus diagnostics (`token_efficiency`, system-message, `code_syntax`).
    All,
}

impl SuiteTier {
    /// Cache-key and envelope token.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Policy => "policy",
            Self::Full => "full",
            Self::All => "all",
        }
    }

    /// Parse `policy` / `full` / `all`.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "policy" | "cheap" => Some(Self::Policy),
            "full" => Some(Self::Full),
            "all" => Some(Self::All),
            _ => None,
        }
    }

    /// Policy is the cheap/skip-expensive tier.
    pub fn skip_expensive(self) -> bool {
        matches!(self, Self::Policy)
    }

    /// Sequencing and the 8k/16k ladder run on full and all.
    pub fn run_promoted_expensive(self) -> bool {
        !matches!(self, Self::Policy)
    }

    /// Diagnostic probes run only on all.
    pub fn run_diagnostics(self) -> bool {
        matches!(self, Self::All)
    }
}

/// Session knobs for [`CapabilityProfile::host_policy_envelope_with`].
///
/// [`CapabilityProfile::host_policy_envelope`] uses [`HostPolicyMeta::default`]:
/// cacheable, full suite, no advertised prior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostPolicyMeta {
    /// False when a required probe hit a transient error (timeout, 429, 5xx).
    /// This is persist permission, not "this JSON came from disk."
    pub cacheable: bool,
    /// True only when this envelope was served from the on-disk cache.
    /// Independent of [`Self::cacheable`]. Default is live (`false`).
    pub from_cache: bool,
    /// Whether expensive dimensions were skipped (`--cheap` / policy).
    pub skip_expensive: bool,
    /// Catalog advertised context window. Not a measured ladder result.
    pub advertised_context_tokens: Option<u32>,
    /// Suite tier that produced this envelope.
    pub suite: SuiteTier,
    /// Digest of a caller tool list. `None` is the builtin probe tools.
    pub tool_digest: Option<[u8; 32]>,
}

impl Default for HostPolicyMeta {
    fn default() -> Self {
        Self {
            cacheable: true,
            from_cache: false,
            skip_expensive: false,
            advertised_context_tokens: None,
            suite: SuiteTier::Full,
            tool_digest: None,
        }
    }
}

impl HostPolicyMeta {
    /// Session flags for a live or cached envelope.
    pub fn for_suite(
        cacheable: bool,
        from_cache: bool,
        suite: SuiteTier,
        advertised_context_tokens: Option<u32>,
    ) -> Self {
        Self {
            cacheable,
            from_cache,
            skip_expensive: suite.skip_expensive(),
            advertised_context_tokens,
            suite,
            tool_digest: None,
        }
    }

    /// Attach the digest of a caller tool list.
    pub fn with_tool_digest(mut self, digest: [u8; 32]) -> Self {
        self.tool_digest = Some(digest);
        self
    }
}

/// Default probe result for deserialization when the field is absent.
pub(crate) fn default_probe() -> ProbeResult {
    default_probe_named("unknown")
}

/// Unprobed placeholder for a named dimension (stale grader or missing field).
pub(crate) fn default_probe_named(name: &str) -> ProbeResult {
    ProbeResult {
        name: name.to_string(),
        score: 0.5,
        max_score: 1.0,
        level: CapabilityLevel::Medium,
        details: "Not probed (cached before this probe existed)".to_string(),

        encode_loss: Vec::new(),
    }
}

/// Generates [`CapabilityProfile`], [`DIMENSION_NAMES`], and the
/// `dimension_level` / `dimension_result` lookups from one field list.
///
/// Adding a new probe dimension only requires adding one entry here.
/// Fields in the `required` group have no serde default (they must be
/// present when deserializing). Fields in the `defaulted` group get
/// `#[serde(default = "default_probe")]` so older caches that lack
/// the field still deserialize.
macro_rules! define_probe_dimensions {
    (
        required {
            $(
                $(#[$req_meta:meta])*
                $req_field:ident,
            )*
        }
        defaulted {
            $(
                $(#[$def_meta:meta])*
                $def_field:ident,
            )*
        }
    ) => {
        /// Complete capability profile for a model.
        ///
        /// Hosts and tests should start from [`Self::unprobed`] instead of
        /// listing every probe field.
        #[derive(Debug, Clone, Serialize, Deserialize)]
        #[serde(rename_all = "camelCase")]
        pub struct CapabilityProfile {
            /// Model identifier (e.g. `"gpt-4o"`).
            pub model_id: String,
            /// Provider name (e.g. `"openai"`).
            pub provider: String,
            $(
                $(#[$req_meta])*
                pub $req_field: ProbeResult,
            )*
            $(
                $(#[$def_meta])*
                #[serde(default = "default_probe")]
                pub $def_field: ProbeResult,
            )*
            /// Unix epoch seconds when the profile was created.
            pub probed_at: u64,
            /// Measured usable context, in tokens. `None` until a suite writes it.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub effective_context_tokens: Option<u32>,
            /// Highest passing ladder rung when the climb is incomplete (cheap 4k).
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub probed_context_floor: Option<u32>,
            /// Measured provider output cap, in tokens. Never the input window.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub max_output_tokens: Option<u32>,
        }

        /// All probed dimension names, in the order they appear on the struct.
        ///
        /// Used by `dimension_level` and `dimension_result` so there is
        /// exactly one place to update when a new probe is added.
        pub const DIMENSION_NAMES: &[&str] = &[
            $(stringify!($req_field),)*
            $(stringify!($def_field),)*
        ];

        impl CapabilityProfile {
            /// Unprobed card for `model_id` / `provider`.
            ///
            /// Every probe dimension is the unprobed default. Context floors
            /// and [`Self::max_output_tokens`] stay `None`.
            pub fn unprobed(
                model_id: impl Into<String>,
                provider: impl Into<String>,
            ) -> Self {
                Self {
                    model_id: model_id.into(),
                    provider: provider.into(),
                    $($req_field: default_probe_named(stringify!($req_field)),)*
                    $($def_field: default_probe_named(stringify!($def_field)),)*
                    probed_at: 0,
                    effective_context_tokens: None,
                    probed_context_floor: None,
                    max_output_tokens: None,
                }
            }

            /// Look up the completed capability level for a named probe dimension.
            ///
            /// Accepts snake_case (`tool_calling`) and host-envelope camelCase
            /// (`toolCalling`). Returns `None` for unrecognised names.
            /// Skipped, unprobed, and synthesized-error results are Weak.
            pub fn dimension_level(&self, dimension: &str) -> Option<CapabilityLevel> {
                self.dimension_result(dimension).map(completed_level)
            }

            /// Look up the full [`ProbeResult`] for a named dimension.
            ///
            /// Accepts snake_case and host-envelope camelCase. Returns `None`
            /// for unrecognised names.
            pub fn dimension_result(&self, dimension: &str) -> Option<&ProbeResult> {
                match normalize_dimension_name(dimension).as_ref() {
                    $(stringify!($req_field) => Some(&self.$req_field),)*
                    $(stringify!($def_field) => Some(&self.$def_field),)*
                    _ => None,
                }
            }

            /// Mutable lookup for a named dimension (cache migration).
            pub fn dimension_result_mut(&mut self, dimension: &str) -> Option<&mut ProbeResult> {
                match normalize_dimension_name(dimension).as_ref() {
                    $(stringify!($req_field) => Some(&mut self.$req_field),)*
                    $(stringify!($def_field) => Some(&mut self.$def_field),)*
                    _ => None,
                }
            }
        }
    };
}

define_probe_dimensions! {
    required {
        /// Result of the tool-calling probe.
        tool_calling,
        /// Result of the JSON output probe.
        json_output,
        /// Result of the instruction-following probe.
        instruction_following,
    }
    defaulted {
        /// Result of the SEARCH/REPLACE edit format probe.
        search_replace,
        /// Result of the unified diff edit format probe.
        unified_diff,
        /// Result of the complex (multi-tool) tool-calling probe.
        complex_tool_calling,
        /// Result of the nested-arguments probe.
        nested_arguments,
        /// Result of the vision capability probe.
        vision,
        /// Result of the tool-selection probe (picking the right tool from a set).
        tool_selection,
        /// Result of the tool-restraint probe (withhold a tool when none is needed).
        tool_restraint,
        /// Result of the XML fallback tool-calling probe.
        xml_tool_calling,
        /// Result of the streaming tool-call probe.
        streaming_tool_calls,
        /// One-shot ordered multi-tool plan (not multi-turn agent sequencing).
        /// Serde alias keeps older probe caches readable (#1336).
        #[serde(alias = "multiStepReasoning")]
        one_shot_tool_plan,
        /// Multi-turn agent-loop task sequencing (read, act, verify).
        multi_turn_task_sequencing,
        /// Result of the context faithfulness probe.
        context_faithfulness,
        /// Result of the code syntax accuracy probe.
        code_syntax,
        /// Result of the max-tokens compliance probe.
        max_tokens_compliance,
        /// Result of the multi-turn memory probe.
        multi_turn_memory,
        /// Result of the system message adherence probe.
        system_message_adherence,
        /// Result of the token efficiency probe.
        token_efficiency,
        /// Result of the parallel tool-call scaling probe.
        parallel_tool_scale,
    }
}

/// Probe names scored Weak when the provider reports "does not support tools".
/// Shared by `resolve_probe` and stale-cache migration.
pub const TOOL_PROBE_NAMES: &[&str] = &[
    "tool_calling",
    "complex_tool_calling",
    "nested_arguments",
    "tool_selection",
    "tool_restraint",
    "streaming_tool_calls",
    "parallel_tool_scale",
    "one_shot_tool_plan",
    "multi_turn_task_sequencing",
];

/// Completed-Weak detail for a tool probe that refused tools.
///
/// Must not start with `Probe failed:`. That prefix is an unfinished
/// error and is omitted from `overall`.
pub(crate) const NO_TOOLS_DETAILS: &str = "Model does not support tools";

/// Dimensions a host may branch on. Shown under envelope `"probes"`.
///
/// Sequencing is skipped on [`SuiteTier::Policy`] but still a policy field
/// (`agentLoop`). `one_shot_tool_plan` is serde-only and omitted here.
pub const POLICY_DIMENSION_NAMES: &[&str] = &[
    "tool_calling",
    "json_output",
    "instruction_following",
    "search_replace",
    "unified_diff",
    "complex_tool_calling",
    "nested_arguments",
    "vision",
    "tool_selection",
    "tool_restraint",
    "xml_tool_calling",
    "streaming_tool_calls",
    "multi_turn_task_sequencing",
    "parallel_tool_scale",
    "context_faithfulness",
];

/// Diagnostics shown under envelope `"diagnostics"` on [`SuiteTier::All`].
pub const DIAGNOSTIC_DIMENSION_NAMES: &[&str] = &[
    "token_efficiency",
    "system_message_adherence",
    "code_syntax",
    "max_tokens_compliance",
    "multi_turn_memory",
];

/// First 9 of [`DIMENSION_NAMES`]. Zips 1:1 with Bline `ToolRequirements::as_slice()`.
/// Do not zip [`CORE_DIMENSION_NAMES`] against that slice.
pub const REQUIREMENT_DIMENSION_NAMES: &[&str] = &[
    "tool_calling",
    "json_output",
    "instruction_following",
    "search_replace",
    "unified_diff",
    "complex_tool_calling",
    "nested_arguments",
    "vision",
    "tool_selection",
];

/// Policy names left off the default human table.
///
/// Every [`POLICY_DIMENSION_NAMES`] entry is either here or in
/// [`CORE_DIMENSION_NAMES`]. Diagnostics stay off both lists.
const DEFAULT_TABLE_OMIT: &[&str] = &[
    "tool_selection",
    "streaming_tool_calls",
    "multi_turn_task_sequencing",
    "parallel_tool_scale",
    "context_faithfulness",
];

/// Default human table, in [`POLICY_DIMENSION_NAMES`] order, minus
/// the explicit omit list next to this constant.
///
/// Includes `xml_tool_calling` and `tool_restraint`. Omits
/// `tool_selection`, so `tool_restraint` prints between `vision` and
/// `xml_tool_calling`. Not a `ToolRequirements` zip.
pub const CORE_DIMENSION_NAMES: &[&str] = &[
    "tool_calling",
    "json_output",
    "instruction_following",
    "search_replace",
    "unified_diff",
    "complex_tool_calling",
    "nested_arguments",
    "vision",
    "tool_restraint",
    "xml_tool_calling",
];

/// Policy names on the default human table, in policy order.
pub(crate) fn default_table_dimension_names() -> Vec<&'static str> {
    POLICY_DIMENSION_NAMES
        .iter()
        .copied()
        .filter(|name| !DEFAULT_TABLE_OMIT.contains(name))
        .collect()
}

impl CapabilityProfile {
    /// Minimum of completed tool calling, JSON output, and instruction following.
    ///
    /// Nested arguments, vision, and the edit-format rows are not part of
    /// this minimum. Transient, skipped, and unprobed rows are omitted. A
    /// 5xx/overload on JSON must not collapse a Strong tools+instruction
    /// card to Weak. If none of the three finished, Weak.
    pub fn overall_level(&self) -> CapabilityLevel {
        [
            self.tool_calling.measured_level(),
            self.json_output.measured_level(),
            self.instruction_following.measured_level(),
        ]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(CapabilityLevel::Weak)
    }

    /// Whether the host should use XML-tag fallback for tool calls.
    ///
    /// True only when native tool calling completed Weak. An unfinished
    /// `Probe failed:` row is not a Weak measurement.
    pub fn needs_xml_fallback(&self) -> bool {
        self.tool_calling.measured_level() == Some(CapabilityLevel::Weak)
    }

    /// Whether JSON output should be wrapped in a repair layer.
    ///
    /// Transient / skipped JSON does not turn repair on.
    pub fn needs_json_repair(&self) -> bool {
        self.json_output
            .measured_level()
            .is_some_and(|level| level <= CapabilityLevel::Medium)
    }

    /// Whether the model can be used for agentic work (tool calling).
    ///
    /// Returns `false` if both native and XML failed to complete at
    /// Medium or above. A synthesized error Medium (timeout / 429)
    /// does not count.
    pub fn can_use_tools(&self) -> bool {
        completed_usable_tools(&self.tool_calling) || completed_usable_tools(&self.xml_tool_calling)
    }

    /// How well the model picks the right tool from a set.
    pub fn tool_selection_level(&self) -> CapabilityLevel {
        completed_level(&self.tool_selection)
    }

    /// Recommended maximum number of tools to send to the model.
    ///
    /// Strong: no limit. Medium: 20. Weak: 10. A stored Medium that
    /// did not complete still returns 10.
    pub fn max_tools(&self) -> Option<usize> {
        match completed_level(&self.tool_selection) {
            CapabilityLevel::Strong => None,
            CapabilityLevel::Medium => Some(20),
            CapabilityLevel::Weak => Some(10),
        }
    }

    /// Whether the model supports vision (image input).
    ///
    /// Returns `true` if the vision probe scored Medium or higher.
    /// A synthesized error Medium (timeout / 429) does not count.
    pub fn supports_vision(&self) -> bool {
        completed_usable_tools(&self.vision)
    }

    /// Recommend the best edit format from the probe ladder.
    ///
    /// Strong `search_replace` yields
    /// [`EditFormatRecommendation::SearchReplace`]. Otherwise `unified_diff`
    /// at Medium or above yields [`EditFormatRecommendation::UnifiedDiff`].
    /// Else [`EditFormatRecommendation::WholeFile`]. Does not apply a Gemini
    /// [`EditFormatRecommendation::DiffFenced`] override.
    pub fn best_edit_format(&self) -> EditFormatRecommendation {
        if completed_level(&self.search_replace) == CapabilityLevel::Strong {
            EditFormatRecommendation::SearchReplace
        } else if completed_level(&self.unified_diff) >= CapabilityLevel::Medium {
            EditFormatRecommendation::UnifiedDiff
        } else {
            EditFormatRecommendation::WholeFile
        }
    }

    /// Ladder format only after a rung finished.
    ///
    /// [`Self::best_edit_format`] is `WholeFile` when neither rung was
    /// measured. The envelope must not publish that fallback as a result.
    pub fn measured_probe_ladder_edit_format(&self) -> Option<EditFormatRecommendation> {
        if self.search_replace.measured_level().is_none()
            && self.unified_diff.measured_level().is_none()
        {
            None
        } else {
            Some(self.best_edit_format())
        }
    }

    /// Use streaming for native tool calls (completed Medium or stronger).
    pub fn use_streaming_for_tool_calls(&self) -> bool {
        completed_level(&self.streaming_tool_calls) >= CapabilityLevel::Medium
    }

    /// Nested tool-argument schemas completed Medium or stronger.
    pub fn supports_nested_tool_args(&self) -> bool {
        completed_level(&self.nested_arguments) >= CapabilityLevel::Medium
    }

    /// Verified parallel tool-call floor ("at least N"). The probe asks for 5.
    ///
    /// Skipped, unprobed, and synthesized-error rows return `None`.
    pub fn verified_parallel_tool_calls(&self) -> Option<u32> {
        self.parallel_tool_scale.measured_level()?;
        Some(parallel_floor_from_score(self.parallel_tool_scale.score))
    }

    /// Where to put hard constraints. `None` when unmeasured.
    ///
    /// Medium or stronger system-message adherence is [`ConstraintPlacement::System`].
    /// Weak is [`ConstraintPlacement::User`].
    pub fn constraint_placement(&self) -> Option<ConstraintPlacement> {
        match self.system_message_adherence.measured_level()? {
            CapabilityLevel::Strong | CapabilityLevel::Medium => Some(ConstraintPlacement::System),
            CapabilityLevel::Weak => Some(ConstraintPlacement::User),
        }
    }

    /// Agent-loop recommendation from sequencing. `None` when unmeasured.
    pub fn agent_loop(&self) -> Option<AgentLoop> {
        match self.multi_turn_task_sequencing.measured_level()? {
            CapabilityLevel::Strong => Some(AgentLoop::Full),
            CapabilityLevel::Medium => Some(AgentLoop::Assisted),
            CapabilityLevel::Weak => Some(AgentLoop::Single),
        }
    }

    /// Verified context floor: `min(advertised, measured)`.
    ///
    /// Measured is [`Self::effective_context_tokens`] or else
    /// [`Self::probed_context_floor`]. Advertised alone is never returned.
    /// This is not a production window to copy into Cline or Aider.
    pub fn recommended_context_tokens(&self, advertised: Option<u32>) -> Option<u32> {
        let measured = self.effective_context_tokens.or(self.probed_context_floor);
        let advertised = advertised.filter(|&n| n > 0);
        match (advertised, measured) {
            (Some(a), Some(m)) => Some(a.min(m)),
            (None, Some(m)) => Some(m),
            (Some(_), None) | (None, None) => None,
        }
    }

    /// Returns true when every named dimension is at least the required level.
    ///
    /// Unknown dimension names are skipped. Hosts zip their own pairs.
    /// Bline zips [`REQUIREMENT_DIMENSION_NAMES`] (the first 9 of
    /// [`DIMENSION_NAMES`]), not [`CORE_DIMENSION_NAMES`].
    pub fn meets(&self, reqs: &[(&str, CapabilityLevel)]) -> bool {
        for &(name, required) in reqs {
            match self.dimension_result(name) {
                Some(pr) if completed_level(pr) < required => return false,
                _ => {}
            }
        }
        true
    }

    /// Completed dimensions below `bar`, in [`DIMENSION_NAMES`] order.
    ///
    /// [`FailOn::Weak`] matches measured Weak. [`FailOn::Degraded`] matches
    /// measured Weak or Medium. Skipped, unprobed, and `Probe failed:` rows
    /// are omitted.
    pub fn fail_on_hits(&self, bar: FailOn) -> Vec<(&'static str, CapabilityLevel)> {
        let mut hits = Vec::new();
        for &name in DIMENSION_NAMES {
            let Some(level) = self
                .dimension_result(name)
                .and_then(ProbeResult::measured_level)
            else {
                continue;
            };
            let below = match bar {
                FailOn::Weak => level == CapabilityLevel::Weak,
                FailOn::Degraded => level < CapabilityLevel::Strong,
            };
            if below {
                hits.push((name, level));
            }
        }
        hits
    }

    /// canact CLI `--json` host-policy envelope.
    ///
    /// Not Bline `build_probe_json`. Does not emit `bestEditFormat`.
    /// Default meta is cacheable, full suite, no advertised prior.
    pub fn host_policy_envelope(&self) -> serde_json::Value {
        self.host_policy_envelope_with(HostPolicyMeta::default())
    }

    /// Host-policy envelope with session flags (`cacheable`, cheap, advertised).
    pub fn host_policy_envelope_with(&self, meta: HostPolicyMeta) -> serde_json::Value {
        let mut probes = serde_json::Map::new();
        for &dim in POLICY_DIMENSION_NAMES {
            if let Some(probe) = self.dimension_result(dim) {
                probes.insert(snake_to_camel(dim), probe_envelope_json(probe));
            }
        }
        let mut diagnostics = serde_json::Map::new();
        if meta.suite.run_diagnostics() {
            for &dim in DIAGNOSTIC_DIMENSION_NAMES {
                if let Some(probe) = self.dimension_result(dim) {
                    diagnostics.insert(snake_to_camel(dim), probe_envelope_json(probe));
                }
            }
        }
        let tool_selection_status = self
            .dimension_result("tool_selection")
            .map(probe_envelope_status)
            .unwrap_or("unprobed");
        let tool_schema = match meta.tool_digest {
            Some(digest) => crate::tool_digest::hex32(&digest),
            None => "builtin".to_owned(),
        };
        let mut value = serde_json::json!({
            "model": self.model_id,
            "provider": self.provider,
            "overall": self.overall_level(),
            "probeLadderEditFormat": self.measured_probe_ladder_edit_format(),
            "canUseTools": self.can_use_tools(),
            "supportsVision": self.supports_vision(),
            "maxTools": self.max_tools(),
            "toolSelectionStatus": tool_selection_status,
            "toolSchema": tool_schema,
            "needsXmlFallback": self.needs_xml_fallback(),
            "needsJsonRepair": self.needs_json_repair(),
            "useStreamingForToolCalls": self.use_streaming_for_tool_calls(),
            "supportsNestedToolArgs": self.supports_nested_tool_args(),
            "verifiedParallelToolCalls": self.verified_parallel_tool_calls(),
            "agentLoop": self.agent_loop(),
            "effectiveContextTokens": self.effective_context_tokens,
            "probedContextFloor": self.probed_context_floor,
            "recommendedContextTokens": self.recommended_context_tokens(meta.advertised_context_tokens),
            "cacheable": meta.cacheable,
            "fromCache": meta.from_cache,
            "skipExpensive": meta.skip_expensive,
            "suite": meta.suite.as_str(),
            "advertisedContextTokens": meta.advertised_context_tokens,
            "probedAt": self.probed_at,
            "scoreScale": {
                "min": 0.0,
                "max": 1.0,
                "strongMin": 0.8,
                "mediumMin": 0.4,
            },
            "probes": probes,
            "diagnostics": diagnostics,
        });
        if let Some(obj) = value.as_object_mut() {
            if let Some(max_output) = self.max_output_tokens {
                obj.insert("maxOutputTokens".to_owned(), serde_json::json!(max_output));
            }
            if meta.suite.run_diagnostics()
                && let Some(placement) = self.constraint_placement()
            {
                obj.insert(
                    "constraintPlacement".to_owned(),
                    serde_json::json!(placement),
                );
            }
        }
        value
    }
}

fn parallel_floor_from_score(score: f32) -> u32 {
    if score >= 1.0 {
        5
    } else if score >= 0.8 {
        4
    } else if score >= 0.6 {
        3
    } else if score >= 0.4 {
        2
    } else if score >= 0.2 {
        1
    } else {
        0
    }
}

fn completed_usable_tools(pr: &ProbeResult) -> bool {
    completed_level(pr) >= CapabilityLevel::Medium
}

fn completed_level(pr: &ProbeResult) -> CapabilityLevel {
    pr.completed_level()
}

fn normalize_dimension_name(dimension: &str) -> Cow<'_, str> {
    if dimension.bytes().any(|b| b.is_ascii_uppercase()) {
        Cow::Owned(camel_to_snake(dimension))
    } else {
        Cow::Borrowed(dimension)
    }
}

fn camel_to_snake(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for (i, ch) in s.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.extend(ch.to_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

fn snake_to_camel(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut cap_next = false;
    for (i, ch) in s.chars().enumerate() {
        if ch == '_' {
            cap_next = true;
            continue;
        }
        if cap_next {
            out.extend(ch.to_uppercase());
            cap_next = false;
        } else if i == 0 {
            out.extend(ch.to_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

fn probe_envelope_status(probe: &ProbeResult) -> &'static str {
    if probe.is_synthesized_error() {
        "error"
    } else if probe.is_unprobed_default() {
        "unprobed"
    } else if probe.is_skipped() {
        "skipped"
    } else {
        "completed"
    }
}

fn probe_envelope_json(probe: &ProbeResult) -> serde_json::Value {
    let mut value = serde_json::json!({
        "level": probe.level,
        "score": probe.score,
        "maxScore": probe.max_score,
        "details": probe.details,
        "status": probe_envelope_status(probe),
    });
    if !probe.encode_loss.is_empty()
        && let Some(obj) = value.as_object_mut()
    {
        obj.insert(
            "encodeLoss".to_owned(),
            serde_json::json!(probe.encode_loss),
        );
    }
    value
}

/// Classify a normalized score (`0.0..=1.0`) into a capability level.
///
/// Thresholds: `>= 0.8` → Strong, `>= 0.4` → Medium, else Weak.
pub fn classify(score: f32) -> CapabilityLevel {
    if score >= 0.8 {
        CapabilityLevel::Strong
    } else if score >= 0.4 {
        CapabilityLevel::Medium
    } else {
        CapabilityLevel::Weak
    }
}

#[cfg(test)]
mod recommended_context_tests {
    use super::*;

    fn probe(name: &str) -> ProbeResult {
        ProbeResult {
            name: name.to_string(),
            score: 1.0,
            max_score: 1.0,
            level: CapabilityLevel::Strong,
            details: "test".to_string(),

            encode_loss: Vec::new(),
        }
    }

    fn profile() -> CapabilityProfile {
        let mut p = CapabilityProfile::unprobed("m", "p");
        p.tool_calling = probe("tool_calling");
        p.json_output = probe("json_output");
        p.instruction_following = probe("instruction_following");
        p.search_replace = probe("search_replace");
        p.unified_diff = probe("unified_diff");
        p.complex_tool_calling = probe("complex_tool_calling");
        p.nested_arguments = probe("nested_arguments");
        p.vision = probe("vision");
        p.tool_selection = probe("tool_selection");
        p.tool_restraint = probe("tool_restraint");
        p.xml_tool_calling = probe("xml_tool_calling");
        p.streaming_tool_calls = probe("streaming_tool_calls");
        p.one_shot_tool_plan = probe("one_shot_tool_plan");
        p.multi_turn_task_sequencing = probe("multi_turn_task_sequencing");
        p.context_faithfulness = probe("context_faithfulness");
        p.code_syntax = probe("code_syntax");
        p.max_tokens_compliance = probe("max_tokens_compliance");
        p.multi_turn_memory = probe("multi_turn_memory");
        p.system_message_adherence = probe("system_message_adherence");
        p.token_efficiency = probe("token_efficiency");
        p.parallel_tool_scale = probe("parallel_tool_scale");
        p.probed_at = 1;
        p
    }

    #[test]
    fn unprobed_fills_every_dimension_without_a_struct_literal() {
        let p = CapabilityProfile::unprobed("qwen2.5-coder", "ollama");
        assert_eq!(p.model_id, "qwen2.5-coder");
        assert_eq!(p.provider, "ollama");
        assert_eq!(p.probed_at, 0);
        assert_eq!(p.effective_context_tokens, None);
        assert_eq!(p.probed_context_floor, None);
        assert_eq!(p.max_output_tokens, None);
        assert!(p.constraint_placement().is_none());
        for &name in DIMENSION_NAMES {
            let result = p
                .dimension_result(name)
                .unwrap_or_else(|| panic!("unprobed missing {name}"));
            assert!(
                result.is_unprobed_default(),
                "{name} must be the unprobed default: {result:?}"
            );
            assert_eq!(result.name, name);
        }
        let value = p.host_policy_envelope();
        assert!(value.get("maxOutputTokens").is_none(), "{value}");
    }

    #[test]
    fn recommended_context_caps_catalog_lie() {
        let mut p = profile();
        p.probed_context_floor = Some(4096);
        assert_eq!(p.recommended_context_tokens(Some(40960)), Some(4096));
    }

    #[test]
    fn recommended_context_honors_smaller_advertised() {
        let mut p = profile();
        p.probed_context_floor = Some(4096);
        assert_eq!(p.recommended_context_tokens(Some(2000)), Some(2000));
    }

    #[test]
    fn recommended_context_never_advertised_alone() {
        let p = profile();
        assert!(p.effective_context_tokens.is_none());
        assert!(p.probed_context_floor.is_none());
        assert_eq!(p.recommended_context_tokens(Some(8192)), None);
    }

    #[test]
    fn recommended_context_uses_floor_when_unadvertised() {
        let mut p = profile();
        p.probed_context_floor = Some(4096);
        assert_eq!(p.recommended_context_tokens(None), Some(4096));
    }

    #[test]
    fn recommended_context_tokens_in_host_policy_envelope() {
        let mut p = profile();
        p.probed_context_floor = Some(4096);
        let value = p.host_policy_envelope_with(HostPolicyMeta::for_suite(
            true,
            false,
            SuiteTier::Policy,
            Some(40960),
        ));
        assert_eq!(value["fromCache"], false, "{value}");
        assert_eq!(value["suite"], "policy", "{value}");
        assert_eq!(value["toolSchema"], "builtin", "{value}");
        assert_eq!(value["recommendedContextTokens"], 4096, "{value}");
        assert_eq!(value["advertisedContextTokens"], 40960, "{value}");
        assert_eq!(value["probedContextFloor"], 4096, "{value}");
    }

    #[test]
    fn recommended_context_tokens_ignores_zero_advertised() {
        let mut p = profile();
        p.probed_context_floor = Some(4096);
        assert_eq!(p.recommended_context_tokens(Some(0)), Some(4096));
    }

    #[test]
    fn recommended_context_tokens_null_when_unmeasured() {
        let p = profile();
        let value = p.host_policy_envelope_with(HostPolicyMeta::for_suite(
            true,
            false,
            SuiteTier::Full,
            Some(8192),
        ));
        assert!(value["recommendedContextTokens"].is_null(), "{value}");
        assert_eq!(value["suite"], "full", "{value}");
    }

    #[test]
    fn policy_envelope_is_byte_identical_when_diagnostics_are_weak() {
        let strong = profile();
        let mut weak = profile();
        weak.one_shot_tool_plan = ProbeResult {
            name: "one_shot_tool_plan".into(),
            score: 0.0,
            max_score: 1.0,
            level: CapabilityLevel::Weak,
            details: "weak diagnostic".into(),

            encode_loss: Vec::new(),
        };
        weak.token_efficiency = ProbeResult {
            name: "token_efficiency".into(),
            score: 0.0,
            max_score: 1.0,
            level: CapabilityLevel::Weak,
            details: "weak diagnostic".into(),

            encode_loss: Vec::new(),
        };
        weak.system_message_adherence = ProbeResult {
            name: "system_message_adherence".into(),
            score: 0.0,
            max_score: 1.0,
            level: CapabilityLevel::Weak,
            details: "weak diagnostic".into(),

            encode_loss: Vec::new(),
        };
        weak.code_syntax = ProbeResult {
            name: "code_syntax".into(),
            score: 0.0,
            max_score: 1.0,
            level: CapabilityLevel::Weak,
            details: "weak diagnostic".into(),

            encode_loss: Vec::new(),
        };
        weak.max_tokens_compliance = ProbeResult {
            name: "max_tokens_compliance".into(),
            score: 0.0,
            max_score: 1.0,
            level: CapabilityLevel::Weak,
            details: "weak diagnostic".into(),

            encode_loss: Vec::new(),
        };
        weak.multi_turn_memory = ProbeResult {
            name: "multi_turn_memory".into(),
            score: 0.0,
            max_score: 1.0,
            level: CapabilityLevel::Weak,
            details: "weak diagnostic".into(),

            encode_loss: Vec::new(),
        };
        let meta = HostPolicyMeta::for_suite(true, false, SuiteTier::Policy, None);
        let a = serde_json::to_vec(&strong.host_policy_envelope_with(meta)).unwrap();
        let b = serde_json::to_vec(&weak.host_policy_envelope_with(meta)).unwrap();
        assert_eq!(a, b, "diagnostics must not leak into the policy envelope");
        let env = strong.host_policy_envelope_with(meta);
        assert!(env["probes"].get("oneShotToolPlan").is_none(), "{env}");
        assert!(env["probes"].get("codeSyntax").is_none(), "{env}");
        assert!(env["diagnostics"].as_object().unwrap().is_empty(), "{env}");
        assert!(
            env.get("constraintPlacement").is_none(),
            "constraintPlacement stays off the policy tier: {env}"
        );
    }

    #[test]
    fn envelope_omits_unmeasured_max_output_tokens() {
        let p = profile();
        let value = p.host_policy_envelope();
        assert!(value.get("maxOutputTokens").is_none(), "{value}");
    }

    #[test]
    fn envelope_writes_measured_max_output_tokens() {
        let mut p = profile();
        p.max_output_tokens = Some(4096);
        p.probed_context_floor = Some(16384);
        let value = p.host_policy_envelope();
        assert_eq!(value["maxOutputTokens"], 4096, "{value}");
        assert_ne!(value["maxOutputTokens"], value["advertisedContextTokens"]);
        assert_ne!(value["maxOutputTokens"], value["probedContextFloor"]);
    }

    #[test]
    fn constraint_placement_weak_is_user_on_all_suite() {
        let mut p = profile();
        p.system_message_adherence = ProbeResult {
            name: "system_message_adherence".into(),
            score: 0.1,
            max_score: 1.0,
            level: CapabilityLevel::Weak,
            details: "ignored the system prompt".into(),

            encode_loss: Vec::new(),
        };
        let all = p.host_policy_envelope_with(HostPolicyMeta::for_suite(
            true,
            false,
            SuiteTier::All,
            None,
        ));
        assert_eq!(all["constraintPlacement"], "user", "{all}");
        assert_ne!(
            all["constraintPlacement"],
            all["diagnostics"]["systemMessageAdherence"]["score"]
        );
        let policy = p.host_policy_envelope_with(HostPolicyMeta::for_suite(
            true,
            false,
            SuiteTier::Policy,
            None,
        ));
        assert!(policy.get("constraintPlacement").is_none(), "{policy}");
    }

    #[test]
    fn constraint_placement_medium_is_system() {
        let mut p = profile();
        p.system_message_adherence = ProbeResult {
            name: "system_message_adherence".into(),
            score: 0.5,
            max_score: 1.0,
            level: CapabilityLevel::Medium,
            details: "followed the system prompt".into(),

            encode_loss: Vec::new(),
        };
        let all = p.host_policy_envelope_with(HostPolicyMeta::for_suite(
            true,
            false,
            SuiteTier::All,
            None,
        ));
        assert_eq!(all["constraintPlacement"], "system", "{all}");
    }

    #[test]
    fn constraint_placement_omits_unmeasured() {
        let mut p = profile();
        p.system_message_adherence = ProbeResult {
            name: "system_message_adherence".into(),
            score: 0.5,
            max_score: 1.0,
            level: CapabilityLevel::Medium,
            details: "Skipped: diagnostic suite (use --suite=all)".into(),

            encode_loss: Vec::new(),
        };
        let all = p.host_policy_envelope_with(HostPolicyMeta::for_suite(
            true,
            false,
            SuiteTier::All,
            None,
        ));
        assert!(all.get("constraintPlacement").is_none(), "{all}");
        assert_eq!(p.constraint_placement(), None);
    }

    #[test]
    fn envelope_includes_encode_loss_without_changing_score() {
        let lines = [
            "drop sampling.temperature: model rejects temperature",
            "degrade sampling.max_tokens: messages requires max_tokens",
        ];
        let quiet = profile();
        let mut with_loss = profile();
        let measured = quiet.tool_calling.measured_level();
        with_loss.tool_calling.encode_loss = lines.iter().map(|line| line.to_string()).collect();

        assert_eq!(with_loss.tool_calling.measured_level(), measured);
        assert_eq!(with_loss.tool_calling.score, quiet.tool_calling.score);
        assert_eq!(
            with_loss.tool_calling.max_score,
            quiet.tool_calling.max_score
        );
        assert_eq!(with_loss.tool_calling.level, quiet.tool_calling.level);
        assert_eq!(with_loss.tool_calling.details, quiet.tool_calling.details);

        let quiet_env = quiet.host_policy_envelope();
        let value = with_loss.host_policy_envelope();
        let card = &value["probes"]["toolCalling"];
        let before = &quiet_env["probes"]["toolCalling"];
        assert_eq!(card["encodeLoss"], serde_json::json!(lines));
        assert_eq!(card["level"], before["level"]);
        assert_eq!(card["score"], before["score"]);
        assert_eq!(card["maxScore"], before["maxScore"]);
        assert_eq!(card["details"], before["details"]);
        assert_eq!(card["status"], before["status"]);
        assert!(before.get("encodeLoss").is_none(), "{before}");

        let empty = &value["probes"]["jsonOutput"];
        assert!(empty.get("encodeLoss").is_none(), "{empty}");
        assert_eq!(empty["score"], quiet_env["probes"]["jsonOutput"]["score"]);
        assert_eq!(
            empty["maxScore"],
            quiet_env["probes"]["jsonOutput"]["maxScore"]
        );
        assert_eq!(empty["level"], quiet_env["probes"]["jsonOutput"]["level"]);
        assert_eq!(
            empty["details"],
            quiet_env["probes"]["jsonOutput"]["details"]
        );
        assert_eq!(empty["status"], quiet_env["probes"]["jsonOutput"]["status"]);

        let table = with_loss.format_human_table(false);
        let verbose = with_loss.format_human_table(true);
        let with_prior = with_loss.format_human_table_with(true, Some(4096));
        for line in lines {
            assert!(!table.contains(line), "{table}");
            assert!(!verbose.contains(line), "{verbose}");
            assert!(!with_prior.contains(line), "{with_prior}");
        }
    }

    #[test]
    fn envelope_includes_encode_loss_on_all_suite_diagnostics() {
        let lines = [
            "drop sampling.temperature: model rejects temperature",
            "degrade sampling.max_tokens: messages requires max_tokens",
        ];
        let quiet = profile();
        let mut with_loss = profile();
        with_loss.token_efficiency.encode_loss =
            lines.iter().map(|line| line.to_string()).collect();
        with_loss.tool_calling.encode_loss = vec!["dropped-policy-field".to_string()];

        assert_eq!(
            with_loss.token_efficiency.score,
            quiet.token_efficiency.score
        );
        assert_eq!(
            with_loss.token_efficiency.max_score,
            quiet.token_efficiency.max_score
        );
        assert_eq!(
            with_loss.token_efficiency.level,
            quiet.token_efficiency.level
        );
        assert_eq!(
            with_loss.token_efficiency.details,
            quiet.token_efficiency.details
        );
        assert_eq!(with_loss.tool_calling.score, quiet.tool_calling.score);
        assert_eq!(with_loss.tool_calling.level, quiet.tool_calling.level);
        assert_eq!(with_loss.tool_calling.details, quiet.tool_calling.details);

        let meta = HostPolicyMeta::for_suite(true, false, SuiteTier::All, None);
        let quiet_env = quiet.host_policy_envelope_with(meta);
        let value = with_loss.host_policy_envelope_with(meta);
        let card = &value["diagnostics"]["tokenEfficiency"];
        let before = &quiet_env["diagnostics"]["tokenEfficiency"];
        assert_eq!(card["encodeLoss"], serde_json::json!(lines));
        assert_eq!(card["level"], before["level"]);
        assert_eq!(card["score"], before["score"]);
        assert_eq!(card["maxScore"], before["maxScore"]);
        assert_eq!(card["details"], before["details"]);
        assert_eq!(card["status"], before["status"]);
        assert!(before.get("encodeLoss").is_none(), "{before}");

        let empty = &value["diagnostics"]["codeSyntax"];
        assert!(empty.get("encodeLoss").is_none(), "{empty}");
        assert_eq!(
            empty["score"],
            quiet_env["diagnostics"]["codeSyntax"]["score"]
        );
        assert_eq!(
            empty["level"],
            quiet_env["diagnostics"]["codeSyntax"]["level"]
        );
        assert_eq!(
            empty["details"],
            quiet_env["diagnostics"]["codeSyntax"]["details"]
        );

        assert_eq!(
            value["probes"]["toolCalling"]["encodeLoss"],
            serde_json::json!(["dropped-policy-field"])
        );
        assert!(
            quiet_env["probes"]["toolCalling"]
                .get("encodeLoss")
                .is_none(),
            "{quiet_env}"
        );
    }
}

#[cfg(test)]
mod default_table_tests {
    use super::{
        CORE_DIMENSION_NAMES, DEFAULT_TABLE_OMIT, DIAGNOSTIC_DIMENSION_NAMES,
        POLICY_DIMENSION_NAMES,
    };

    #[test]
    fn default_table_is_the_policy_list_minus_an_explicit_omit() {
        let expected = super::default_table_dimension_names();
        assert_eq!(CORE_DIMENSION_NAMES, expected.as_slice());
        for name in DEFAULT_TABLE_OMIT {
            assert!(
                POLICY_DIMENSION_NAMES.contains(name),
                "{name} is not a policy dimension"
            );
            assert!(
                !CORE_DIMENSION_NAMES.contains(name),
                "{name} is both shown and omitted"
            );
        }
        for name in DIAGNOSTIC_DIMENSION_NAMES {
            assert!(
                !CORE_DIMENSION_NAMES.contains(name),
                "{name} is a diagnostic and must stay off the default table"
            );
        }
        let vision = expected.iter().position(|name| *name == "vision").unwrap();
        let restraint = expected
            .iter()
            .position(|name| *name == "tool_restraint")
            .unwrap();
        let xml = expected
            .iter()
            .position(|name| *name == "xml_tool_calling")
            .unwrap();
        assert_eq!(restraint, vision + 1);
        assert_eq!(xml, restraint + 1);
    }
}

#[cfg(test)]
mod suite_tier_tests {
    use super::SuiteTier;

    #[test]
    fn suite_tier_parse_trims_whitespace() {
        assert_eq!(SuiteTier::parse(" full "), Some(SuiteTier::Full));
        assert_eq!(SuiteTier::parse("policy "), Some(SuiteTier::Policy));
        assert_eq!(SuiteTier::parse(" cheap"), Some(SuiteTier::Policy));
        assert_eq!(SuiteTier::parse(" all "), Some(SuiteTier::All));
        assert_eq!(SuiteTier::parse("full"), Some(SuiteTier::Full));
        assert_eq!(SuiteTier::parse(""), None);
        assert_eq!(SuiteTier::parse("   "), None);
        assert_eq!(SuiteTier::parse("unknown"), None);
    }
}

#[cfg(test)]
mod fail_on_tests {
    use super::{CapabilityLevel, CapabilityProfile, FailOn, ProbeResult};

    fn set_dimension(
        profile: &mut CapabilityProfile,
        name: &str,
        level: CapabilityLevel,
        details: &str,
    ) {
        let slot = profile
            .dimension_result_mut(name)
            .unwrap_or_else(|| panic!("missing {name}"));
        *slot = ProbeResult {
            name: name.to_owned(),
            score: match level {
                CapabilityLevel::Strong => 1.0,
                CapabilityLevel::Medium => 0.5,
                CapabilityLevel::Weak => 0.1,
            },
            max_score: 1.0,
            level,
            details: details.to_owned(),

            encode_loss: Vec::new(),
        };
    }

    #[test]
    fn fail_on_measured_weak_hits_both_bars() {
        let mut profile = CapabilityProfile::unprobed("m", "p");
        set_dimension(&mut profile, "json_output", CapabilityLevel::Weak, "done");
        assert_eq!(
            profile.fail_on_hits(FailOn::Weak),
            vec![("json_output", CapabilityLevel::Weak)]
        );
        assert_eq!(
            profile.fail_on_hits(FailOn::Degraded),
            vec![("json_output", CapabilityLevel::Weak)]
        );
    }

    #[test]
    fn fail_on_measured_medium_hits_only_degraded() {
        let mut profile = CapabilityProfile::unprobed("m", "p");
        set_dimension(&mut profile, "json_output", CapabilityLevel::Medium, "done");
        assert!(
            profile.fail_on_hits(FailOn::Weak).is_empty(),
            "medium is not below the weak bar"
        );
        assert_eq!(
            profile.fail_on_hits(FailOn::Degraded),
            vec![("json_output", CapabilityLevel::Medium)]
        );
    }

    #[test]
    fn fail_on_measured_strong_hits_neither() {
        let mut profile = CapabilityProfile::unprobed("m", "p");
        set_dimension(&mut profile, "json_output", CapabilityLevel::Strong, "done");
        assert!(profile.fail_on_hits(FailOn::Weak).is_empty());
        assert!(profile.fail_on_hits(FailOn::Degraded).is_empty());
    }

    #[test]
    fn fail_on_skipped_medium_is_not_a_hit() {
        let mut profile = CapabilityProfile::unprobed("m", "p");
        set_dimension(
            &mut profile,
            "instruction_following",
            CapabilityLevel::Medium,
            "Skipped: policy suite (use --suite=full or --suite=all)",
        );
        assert!(profile.fail_on_hits(FailOn::Weak).is_empty());
        assert!(profile.fail_on_hits(FailOn::Degraded).is_empty());
    }

    #[test]
    fn fail_on_synthesized_error_is_not_a_hit() {
        let mut profile = CapabilityProfile::unprobed("m", "p");
        set_dimension(
            &mut profile,
            "json_output",
            CapabilityLevel::Medium,
            "Probe failed: timeout",
        );
        assert!(profile.fail_on_hits(FailOn::Weak).is_empty());
        assert!(profile.fail_on_hits(FailOn::Degraded).is_empty());
    }

    #[test]
    fn fail_on_hits_follow_dimension_names_order() {
        let mut profile = CapabilityProfile::unprobed("m", "p");
        set_dimension(
            &mut profile,
            "instruction_following",
            CapabilityLevel::Weak,
            "done",
        );
        set_dimension(&mut profile, "json_output", CapabilityLevel::Medium, "done");
        assert_eq!(
            profile.fail_on_hits(FailOn::Degraded),
            vec![
                ("json_output", CapabilityLevel::Medium),
                ("instruction_following", CapabilityLevel::Weak),
            ]
        );
        assert_eq!(
            profile.fail_on_hits(FailOn::Weak),
            vec![("instruction_following", CapabilityLevel::Weak)]
        );
    }

    #[test]
    fn fail_on_parse_accepts_bars_with_spaces_and_rejects_unknown() {
        assert_eq!(FailOn::parse(" weak "), Some(FailOn::Weak));
        assert_eq!(FailOn::parse(" degraded "), Some(FailOn::Degraded));
        assert_eq!(FailOn::parse("weak"), Some(FailOn::Weak));
        assert_eq!(FailOn::parse("degraded"), Some(FailOn::Degraded));
        assert_eq!(FailOn::parse("foo"), None);
        assert_eq!(FailOn::parse(""), None);
        assert_eq!(FailOn::as_str(FailOn::Weak), "weak");
        assert_eq!(FailOn::as_str(FailOn::Degraded), "degraded");
    }
}

#[cfg(test)]
mod encode_loss_serde_tests {
    use super::{CapabilityLevel, ProbeResult};

    #[test]
    fn encode_loss_round_trips_without_changing_score() {
        let probe = ProbeResult {
            name: "tool_calling".to_string(),
            score: 0.25,
            max_score: 1.0,
            level: CapabilityLevel::Weak,
            details: "kept".to_string(),
            encode_loss: vec!["dropped-cache-field".to_string()],
        };
        let json = serde_json::to_string(&probe).expect("serialize");
        assert!(json.contains("encodeLoss"), "{json}");
        let back: ProbeResult = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.score, probe.score);
        assert_eq!(back.encode_loss, probe.encode_loss);
        assert_eq!(back.details, probe.details);

        let empty = ProbeResult {
            encode_loss: Vec::new(),
            ..probe
        };
        let empty_json = serde_json::to_string(&empty).expect("serialize empty");
        assert!(!empty_json.contains("encodeLoss"), "{empty_json}");
        let empty_back: ProbeResult = serde_json::from_str(&empty_json).expect("deserialize empty");
        assert_eq!(empty_back.score, empty.score);
        assert!(empty_back.encode_loss.is_empty());
    }
}
