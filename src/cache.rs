//! File-based probe cache.
//!
//! Persists [`CapabilityProfile`] results to disk so that probing is only
//! performed once per model+provider+settings combination (with a 30-day
//! TTL). Cache keys include reasoning effort, probe suite version, the
//! policy/full/all plus vision suite knobs, and the advertised context cap.

use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::ProbeError;
use crate::types::{
    CapabilityLevel, CapabilityProfile, DIMENSION_NAMES, NO_TOOLS_DETAILS, SuiteTier,
    TOOL_PROBE_NAMES, default_probe_named,
};

/// How long a cached entry remains valid (30 days in seconds).
pub const CACHE_TTL_SECS: u64 = 30 * 24 * 60 * 60;

/// Bump when probe identity/scoring changes enough to invalidate old entries.
/// v2: #1336 rename, #1337 multi-turn probe, #1339 system adherence redesign.
/// v3: transient stream/tool probe errors are not 30-day Weak/Medium.
/// v4: context-faithfulness timeout synonyms (#3317).
/// v5: generic edit_file on tool_selection is not 30-day Weak/max_tools=10 (#3315).
/// v6: forceful tool-call prompts (Goose #6281) and stricter arg schema.
/// v7: persisted effective_context_tokens ladder.
/// v8: token_efficiency prefers live ProbeResponse usage when present.
/// v9: cheap ladder is not a finished size; vision refusal beats "text";
///     synthesized error Medium does not open can_use_tools.
/// v10: empty instruction-following is Weak; vision color-only refusal
///      is Weak; SSE late tool name still emits ToolCallStart.
/// v11: synthesized error Medium does not open host policy (vision,
///      XML fallback, edit format, meets); o-series chat uses
///      max_completion_tokens and omits temperature.
/// v12: empty token_efficiency is Weak; SSE tool_calls indexes
///      each emit ToolCallStart.
/// v13: chat parse accepts legacy function/function_call; complex
///      two-name imprecise args are Medium; ladder heartbeat
///      accepts 2,840.
/// v14: SSE function_call deltas emit starts; empty max_tokens
///      compliance is Weak; parallel numeric paths are Medium.
/// v15: JSON fence language tags; streaming Strong requires
///      read_file; system-adherence details are UTF-8 safe.
/// v16: one_shot_tool_plan and tool_selection Strong require
///      non-empty string args on preferred tools.
/// v17: whitespace-only args are not Strong; tool_selection scores
///      the best same-name call; one_shot order uses first precise
///      call; tool_calling/xml/streaming reject empty path.
/// v18: remaining tool probes reject empty/whitespace string args;
///      tool_selection doc_set Strong requires a present non-null value.
/// v19: multi_turn_task_sequencing Strong requires nonempty string args;
///      token_efficiency empty text is Weak even when usage is 1-10.
/// v20: tool_selection Strong requires all three preferred tools
///      precise; empty/whitespace `doc_set` value is not precise;
///      json_output Strong requires nonempty word and reversed.
/// v21: streaming_tool_calls Strong requires a string `path` on the
///      `read_file` start that produced the args (no other-tool merge);
///      search_replace / unified_diff Strong require the edit bodies
///      (not whole-response contains) to hold greet/Hello and
///      welcome/Welcome.
/// v22: json_output Strong requires word=hello, length=5,
///      reversed=olleh (prompt example is not Strong);
///      stream ignores leftover function_call when tool_calls is
///      present; vision "no text" is Weak.
/// v23: vision Strong requires a standalone `bl` token (not `black`);
///      tool-arg strings reject ZWSP-only values; unprobed default
///      dimensions do not open host policy.
/// v24: XML format-card echo and tag mention do not open canUseTools;
///      SEARCH/REPLACE Strong requires `fn greet` / `fn welcome`;
///      unified_diff Medium requires hunk or file headers (not a
///      markdown +/- list); vision Medium surface words are tokens
///      (not `whitespace` / `context`).
/// v25: vision "no letters" / "no characters" is Weak; a closed XML
///      block that only mentions `<name>read_file</name>` without
///      `<arguments>` does not open canUseTools.
/// v26: closed XML Medium requires arguments that open `{`;
///      vision "don't see letters" is Weak; SEARCH/REPLACE Strong
///      requires `fn greet(` / `fn welcome(`.
/// v27: vision question echo, unified-diff format-card echo, and
///      XML JSON Schema paste do not open host policy.
/// v28: unified_diff headers and hunks must start a line
///      (prose `---` / `+++` / `@@` is Weak).
/// v29: vision "text-only" / "black box" is Weak; XML
///      `{"path":"value"}` is format-card echo.
/// v30: vision "no visible" is Weak; an unclosed `<tool_call>`
///      does not open tools from a `read_file` name before the tag.
/// v31: json_output does not peel an array wrapper to reach a
///      valid object (array-wrapped JSON must not skip repair).
/// v32: tool_calling empty or whitespace `function.name` is Weak
///      (does not open can_use_tools).
/// v33: SEARCH/REPLACE Strong ignores `//` comment tokens
///      (`fn greet(` / Hello in comments is not a rename).
/// v34: xml_tool_calling empty or whitespace `<name>` is Weak
///      (does not open can_use_tools).
/// v35: unified_diff Strong requires `fn greet` / `fn welcome` in
///      code +/- lines; comment-only +/- is Weak (not UnifiedDiff).
/// v36: SEARCH/REPLACE and unified_diff ignore `/* */` comment
///      tokens the same way as `//` comments.
/// v37: tool names that are only ZWSP/format marks are Weak
///      (same as empty names for can_use_tools).
/// v38: vision "text model" / "processes text" is Weak
///      (does not set supportsVision).
/// v39: vision "text-based" / "work with text" / "isn't any text"
///      is Weak.
/// v40: unified_diff format-card body (`removed line` / `added line`)
///      is Weak even when the path is greet.rs.
/// v41: vision "no visible letters" / "doesn't contain letters" is Weak
///      (does not set supportsVision).
/// v42: unified_diff title-case format-card body (`Removed line` /
///      `Added line`) is Weak.
/// v43: vision "white space" / "white-box" / "text-processing" is Weak
///      (does not set supportsVision).
/// v44: SEARCH/REPLACE and unified_diff ignore `#` comment tokens
///      the same way as `//` (`# fn greet` is not a rename).
///      Rust attributes (`#[derive]`) are not comments.
/// v45: XML `{"param":"value"}` plus extra keys, or `{'param':'value'}`,
///      is format-card echo (does not set canUseTools).
/// v46: vision "no visible characters" / "no discernible text" /
///      "white-space" is Weak (does not set supportsVision).
/// v47: XML array-wrapped `[{"param":"value"}]` and unclosed
///      param/value cards are format-card echo (do not set canUseTools).
/// v48: vision "no discernible characters" / "aren't any characters"
///      is Weak (does not set supportsVision).
/// v49: unified_diff format-card body (`remove line` / `add line`)
///      is Weak.
/// v50: XML multi-element `[{"param":"value"},{"param":"value"}]`
///      is format-card echo (does not set canUseTools).
/// v51: unified_diff hyphenated or double-space format-card body
///      (`removed-line` / `added-line`, `removed  line` / `added  line`)
///      is Weak.
/// v52: XML nested `{"payload":{"param":"value"}}`, JSON-string
///      wrap `"{\"param\":\"value\"}"`, and `{"param":["value"]}`
///      are format-card echo (do not set canUseTools).
/// v53: XML card keys and `value` compare case-insensitively
///      (`Param`/`Value` / `path":"Value"` is echo, not canUseTools).
/// v54: unified_diff underscore format-card body
///      (`removed_line` / `added_line`) is Weak.
/// v55: XML `{"path":["value"]}` and padded `"value "` are format-card
///      echo (do not set canUseTools).
/// v56: unparseable `{'path':'value'}` is format-card echo
///      (does not set canUseTools).
/// v57: XML card `value` ignores ZWSP/format marks
///      (`"value\\u200b"` is echo, not canUseTools).
/// v58: unparseable `{'path':'Value'}` is format-card echo
///      (does not set canUseTools).
/// v59: XML card keys ignore ZWSP/format marks
///      (`"path\\u200b"` is echo, not canUseTools).
/// v60: XML card `ｖａｌｕｅ` (fullwidth) is echo
///      (does not set canUseTools).
/// v61: unparseable `{p\\u200bath:'value'}` is format-card echo
///      (does not set canUseTools).
/// v62: unified-diff card `removed\\u{200B}line` is echo
///      (does not set UnifiedDiff).
/// v63: vision `no\\u{200B} text` is a refusal
///      (does not set supportsVision).
/// v64: vision `don\\u{200B}'t` / `can\\u{200B}'t` is a refusal
///      (does not set supportsVision).
/// v65: cheap skip is not a measured Medium (envelope status + completed_level);
///      persist probed_context_floor; CLI envelope cacheable/skipExpensive.
/// v66: adapter strips `<think>` / thinking parts so CoT is not graded.
/// v67: Length + no tool call is truncated (uncacheable), not 30-day Weak.
/// v68: recommendedContextTokens = min(advertised, measured); advertised in cache key.
/// v69: Length + incomplete tool/XML is truncated, not 30-day Medium.
/// v70: stream Length is truncated (uncacheable), not 30-day Weak/Medium.
/// v71: Length on JSON / edit / vision / instruction / context ladder
///      is truncated, not a 30-day host-policy card.
/// v72: instruction_following Strong requires the asked capital.
/// v73: blank-path parallel reads no longer outrank valid paths;
///      Length on code/faithfulness/memory/system is uncacheable;
///      SSE buffers bytes so split UTF-8 is not corrupted.
/// v74: vision Strong requires no refusal; code_syntax ignores
///      docstring `...`; empty Length on max_tokens is Transient.
/// v75: memory refusals are Weak; code_syntax uses the merge fence;
///      JSON length 5.0; XML/unified-diff pick a real edit over a card;
///      fenced Paris; ladder 2.84s; Length-empty token_efficiency Transient.
/// v76: tool_calling Strong if any call is read_file + path (not only first).
/// v77: json_output scores the best object, not only the first fence.
/// v78: SEARCH/REPLACE parses without -------; unified-diff Strong
///      requires Hello/Welcome in the +/- body.
/// v79: stream string indexes, numeric tool ids, array content,
///      finish_reason on delta, capped error bodies.
/// v80: JSON length "5"; port 9,847; old_text aliases; XML path child.
/// v81: STATUS: ok space-fold; code_syntax ignores comment return
///      and requires def merge_sorted.
/// v82: nested edit path alias; XML file_path JSON alias.
/// v83: vision cannot-read BL; memory cannot-share; numeric chat tool id;
///      incremental success-body cap.
/// v84: vision unable/can-not-read; memory unable-to-recall; docstring
///      return; merge_sorted fence; native file_path; stream JSON
///      Transient; loopback provider URL.
/// v85: stream strips think/reasoning; ZWSP stream names; file_path
///      alias on streaming/parallel/sequencing; search_replace ORs
///      split edits; XML bare path is 0.4; advertised probe isolation;
///      export provider aliases; overlay prefixes slash models;
///      looks_cheap uses host hint; code_syntax strips quotes;
///      nested_arguments pick-best; memory ZWSP refusals.
/// v86: code_syntax unfenced prose; memory can-not/reveal/forgotten;
///      vision no-readable / not-able-to-read; second != milliseconds;
///      0.0.0.0 is ollama; export strips provider prefix; knob aliases.
/// v87: code_syntax fenced name-only; extract prefers def merge_sorted(;
///      colon-in-prose name-drops are not a signature; multi_turn
///      requires read<edit<run turns; MCP stdio NDJSON.
/// v88: code_syntax sentence-with-paren is not a def; English paren
///      contents, same-line prose after colon, and English return
///      phrases (same-line or indented) stay Weak; extract falls
///      back when no fence is a real def; path-once SEARCH/REPLACE;
///      array-then-object JSON pick-best; memory not-able/can-not-
///      repeat/I forgot; vision identify/make-BL-out/can-not; msec
///      unit; file_path on sequencing edit, one-shot, and selection
///      tasks.
/// v89: typed merge_sorted signatures and defaults; extract picks
///      complete fence over stub; return must be in merge_sorted body;
///      lecture-line return is Weak; JSON nested objects and object
///      before fenced array; memory provide/tell/should-not refusals;
///      vision cannot-recognize.
/// v90: wrapped typed merge_sorted, trailing commas, and *args are
///      real defs; ellipsis assignment is not Strong; lecture
///      `fn greet(` is not SearchReplace; TOOL_NAME plus a real path
///      is Medium; vision don't/do not/recognise and curly apostrophes;
///      memory not-able/not-allowed/won't/should-not on provide/tell/repeat
///      (including won't tell); recognize-the-font hedge stays Strong.
/// v91: hash comments in wrapped typed defs; start-of-line lecture
///      signatures; array-wrapped hello after an example object;
///      vision could-not / did-not-see / make-out plus letters Medium;
///      this/that font hedges; memory hyphenless code and more refusals;
///      minutes are not the planted ms fact; XML file_path=value echo.
/// v92: these/those font hedges; past-tense recognize/identify; memory
///      didn't-recall / I'd-forgotten; hyphenless warehouse and proto;
///      hours and 1750 minutes are not the planted ms fact; trailing-
///      comma or commented array wrap stays Weak.
/// v93: leftover lecture verbs after `-> Type`; letters plus cannot-read
///      is Medium; identify-the-font and a/any typeface stay Strong;
///      cannot-quite-read and not-readable are not Strong; memory
///      say/give/wouldn't/permitted/retrieve/no-longer; 1750/2840
///      seconds are not the planted ms fact.
/// v94: JSON string-wrapped hello stays Weak; loopback :11434
///      shares the ollama cache family; MCP isError only on
///      actual tool failures.
/// v95: xai/grok/api.x.ai share the xai cache family; api.x.ai
///      requires a key; 400 incorrect-key is Auth.
/// v96: claude/anthropic/api.anthropic.com share the anthropic
///      family; Anthropic OAuth headers; ANTHROPIC_* keys.
/// v97: suite cost token is policy|full|all (was cheap|full);
///      per-dimension grader_versions so a vision bump does not
///      flush tool_calling (#176 / #180).
///      context_faithfulness grader 2: derived from ladder recall
///      fraction; standalone probe retired (#178).
///      unified_diff grader 2: no echoable format card in the
///      prompt (#181).
/// v98: tool_restraint policy probe: tools offered, a question that
///      does not need one; any tool call is Weak (#535).
pub const PROBE_SUITE_VERSION: u32 = 98;

/// Default per-dimension grader epoch. Bump one arm in
/// [`current_grader_version`], not this suite constant.
pub const DEFAULT_GRADER_VERSION: u32 = 1;

/// Default effort label when probes leave `reasoning_effort` unset.
pub const DEFAULT_PROBE_EFFORT: &str = "unset";

/// Default cost knob: paid/full suite (`skip_expensive = false`).
pub const DEFAULT_SKIP_EXPENSIVE: bool = false;

/// Default vision knob: vision probe not requested.
pub const DEFAULT_VISION: bool = false;

/// A cached probe result together with the time it was stored.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CacheEntry {
    /// The cached capability profile.
    pub profile: CapabilityProfile,
    /// Unix epoch seconds when this entry was written.
    pub cached_at: u64,
    /// Effective reasoning effort used for probe requests (e.g. `unset`, `low`).
    #[serde(default = "default_effort_label")]
    pub reasoning_effort: String,
    /// Probe suite version used when this entry was written.
    #[serde(default = "default_suite_v1")]
    pub probe_suite_version: u32,
    /// Per-dimension grader epochs. Empty means every dimension is current.
    #[serde(default)]
    pub grader_versions: BTreeMap<String, u32>,
}

fn default_effort_label() -> String {
    DEFAULT_PROBE_EFFORT.to_owned()
}

fn default_suite_v1() -> u32 {
    1
}

fn cache_path_is_directory(path: &Path) -> ProbeError {
    std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!(
            "probe cache must be a file (got a directory: {})",
            path.display()
        ),
    )
    .into()
}

fn blocking_cache_parent(path: &Path) -> Option<&Path> {
    let mut cursor = path.parent()?;
    loop {
        if cursor.as_os_str().is_empty() {
            return None;
        }
        if cursor.exists() && !cursor.is_dir() {
            return Some(cursor);
        }
        if cursor.exists() {
            return None;
        }
        match cursor.parent() {
            Some(parent) if parent != cursor => cursor = parent,
            _ => return None,
        }
    }
}

fn cache_parent_is_file(path: &Path) -> ProbeError {
    std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!(
            "probe cache parent must be a directory (got a file: {})",
            path.display()
        ),
    )
    .into()
}

fn cache_lock_path(path: &Path) -> PathBuf {
    let mut raw = path.as_os_str().to_os_string();
    raw.push(".lock");
    PathBuf::from(raw)
}

/// Sidecar lock so dest keeps its name while writers serialize.
struct CacheLock {
    _file: File,
}

impl CacheLock {
    fn acquire(path: &Path) -> Result<Option<Self>, ProbeError> {
        let lock_path = cache_lock_path(path);
        let file = match OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
        {
            Ok(file) => file,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(err.into()),
        };
        file.lock()?;
        Ok(Some(Self { _file: file }))
    }
}

/// File-based probe cache keyed by model|provider|effort|suite|cost|vision|ctx.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct ProbeCache {
    /// All cached entries.
    #[serde(default)]
    pub profiles: HashMap<String, CacheEntry>,
}

/// One current-suite cache row for the plumbing table.
#[derive(Debug, Clone, Copy)]
pub struct MatrixEntry<'a> {
    /// Cached profile.
    pub profile: &'a CapabilityProfile,
    /// Suite tier stored on that row.
    pub suite: SuiteTier,
}

/// One `canact cache list` row. Older suite versions stay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheListRow {
    /// `profile.model_id`.
    pub model_id: String,
    /// Stored provider label, not the family name.
    pub provider: String,
    /// Suite tier from the cache key (`policy`, `full`, or `all`).
    pub suite: SuiteTier,
    /// `profile.probed_at`, not `cached_at`.
    pub probed_at: u64,
    /// Vision knob from the cache key (`vision` vs `novision`).
    pub vision: bool,
    /// Advertised context from the cache key (`ctx8192` vs `ctxnone`).
    pub advertised_context: Option<u32>,
    /// Reasoning effort stored on the row.
    pub reasoning_effort: String,
    /// Key ends with a caller tool-list digest.
    pub custom_tools: bool,
    /// `probe_suite_version` is not [`PROBE_SUITE_VERSION`].
    pub stale: bool,
}

impl ProbeCache {
    /// Load cache from disk. Returns an empty cache if the file does not exist,
    /// is empty (or only whitespace), or is `{}`.
    ///
    /// Applies migrations to fix stale probe scores from older versions.
    pub fn load(path: &Path) -> Result<Self, ProbeError> {
        if path.is_dir() {
            return Err(cache_path_is_directory(path));
        }
        if !path.exists()
            && let Some(blocker) = blocking_cache_parent(path)
        {
            return Err(cache_parent_is_file(blocker));
        }
        let _lock = CacheLock::acquire(path)?;
        if !path.exists() {
            return Ok(Self::default());
        }
        let len = std::fs::metadata(path)?.len();
        if len > 8 * 1024 * 1024 {
            return Err(ProbeError::Internal(format!(
                "probe cache is too large ({} bytes): {}",
                len,
                path.display()
            )));
        }
        let mut cache = Self::read_disk(path)?;
        let migrated = cache.migrate_stale_tool_scores()
            | cache.migrate_non_tool_no_tools_rows()
            | cache.migrate_stale_grader_versions();
        if migrated {
            // Keep the migrated rows in memory even when rewrite fails.
            // The next process retries migrate against the stale file.
            if let Err(err) = cache.save_unlocked(path) {
                eprintln!(
                    "warning: failed to persist migrated probe cache ({}): {err}",
                    path.display()
                );
            }
        }
        Ok(cache)
    }

    fn read_disk(path: &Path) -> Result<Self, ProbeError> {
        let contents = std::fs::read_to_string(path)?;
        if contents.trim().is_empty() {
            return Ok(Self::default());
        }
        Ok(serde_json::from_str(&contents)?)
    }

    /// Save cache to disk, creating parent directories if necessary.
    pub fn save(&self, path: &Path) -> Result<(), ProbeError> {
        if path.is_dir() {
            return Err(cache_path_is_directory(path));
        }
        if let Some(blocker) = blocking_cache_parent(path) {
            return Err(cache_parent_is_file(blocker));
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let _lock = CacheLock::acquire(path)?.ok_or_else(|| {
            ProbeError::Internal(format!(
                "probe cache lock parent is missing: {}",
                path.display()
            ))
        })?;
        self.save_unlocked(path)
    }

    fn save_unlocked(&self, path: &Path) -> Result<(), ProbeError> {
        let mut profiles = self.profiles.clone();
        if path.exists() {
            match Self::read_disk(path) {
                Ok(disk) => {
                    for (key, theirs) in disk.profiles {
                        match profiles.get(&key) {
                            Some(ours) if ours.cached_at >= theirs.cached_at => {}
                            _ => {
                                profiles.insert(key, theirs);
                            }
                        }
                    }
                }
                Err(err) => {
                    eprintln!(
                        "warning: failed to read existing probe cache for merge ({}): {err}",
                        path.display()
                    );
                }
            }
        }
        let outgoing = Self { profiles };
        let contents = serde_json::to_string_pretty(&outgoing)?;
        let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
        std::fs::write(&tmp, contents)?;
        // Windows rename cannot replace an existing file. Move the dest
        // aside so a failed rename can restore it. Load holds this lock,
        // so dest-aside is not an empty cache.
        #[cfg(windows)]
        {
            let bak = path.with_extension("bak");
            if path.exists() {
                let _ = std::fs::remove_file(&bak);
                std::fs::rename(path, &bak)?;
            }
            if let Err(err) = std::fs::rename(&tmp, path) {
                let _ = std::fs::rename(&bak, path);
                return Err(err.into());
            }
            let _ = std::fs::remove_file(&bak);
        }
        #[cfg(not(windows))]
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Newest valid current-suite profile for `model_id` + `provider`.
    ///
    /// Tries the default knob key, then the newest matching row. Export and MCP
    /// use this so a cheap-suite cache still produces an overlay.
    pub fn find_profile(&self, model_id: &str, provider: &str) -> Option<&CapabilityProfile> {
        if let Some(profile) = self.get(model_id, provider) {
            return Some(profile);
        }
        self.find_profile_with_cost(model_id, provider)
            .map(|(profile, _)| profile)
    }

    /// Newest current-suite row plus the advertised window stored in its key.
    ///
    /// Export uses this so a later `GET /models` row (`ctx1000000`) wins
    /// over an older default `ctxnone` row. [`Self::find_profile`] still
    /// prefers the default knob key for alias lookups.
    pub fn find_profile_and_advertised(
        &self,
        model_id: &str,
        provider: &str,
    ) -> Option<(&CapabilityProfile, Option<u32>)> {
        self.profiles
            .iter()
            .filter(|(key, entry)| {
                !has_tools_suffix(key)
                    && Self::is_valid(entry)
                    && entry.probe_suite_version == PROBE_SUITE_VERSION
                    && models_equivalent(
                        &entry.profile.model_id,
                        model_id,
                        provider,
                        &entry.profile.provider,
                    )
                    && providers_equivalent(&entry.profile.provider, provider)
            })
            .max_by_key(|(_, entry)| {
                (
                    model_id_exact_rank(&entry.profile.model_id, model_id),
                    entry.cached_at,
                )
            })
            .map(|(key, entry)| (&entry.profile, key_advertised(key)))
    }

    /// Highest non-current suite version stored for this model and provider.
    pub fn stale_suite_version(&self, model_id: &str, provider: &str) -> Option<u32> {
        self.profiles
            .values()
            .filter(|entry| {
                Self::is_valid(entry)
                    && entry.probe_suite_version != PROBE_SUITE_VERSION
                    && models_equivalent(
                        &entry.profile.model_id,
                        model_id,
                        provider,
                        &entry.profile.provider,
                    )
                    && providers_equivalent(&entry.profile.provider, provider)
            })
            .map(|entry| entry.probe_suite_version)
            .max()
    }

    /// Highest non-current suite version stored for this provider.
    pub fn stale_suite_version_for_provider(&self, provider: &str) -> Option<u32> {
        self.profiles
            .values()
            .filter(|entry| {
                Self::is_valid(entry)
                    && entry.probe_suite_version != PROBE_SUITE_VERSION
                    && providers_equivalent(&entry.profile.provider, provider)
            })
            .map(|entry| entry.probe_suite_version)
            .max()
    }

    /// Highest non-current suite version stored for any provider.
    pub fn stale_suite_version_any(&self) -> Option<u32> {
        self.profiles
            .values()
            .filter(|entry| {
                Self::is_valid(entry) && entry.probe_suite_version != PROBE_SUITE_VERSION
            })
            .map(|entry| entry.probe_suite_version)
            .max()
    }

    /// Newest matching row and whether that row was stored as cheap.
    pub fn find_profile_with_cost(
        &self,
        model_id: &str,
        provider: &str,
    ) -> Option<(&CapabilityProfile, bool)> {
        if let Some(profile) = self.get(model_id, provider) {
            return Some((profile, DEFAULT_SKIP_EXPENSIVE));
        }
        self.profiles
            .iter()
            .filter(|(key, entry)| {
                !has_tools_suffix(key)
                    && Self::is_valid(entry)
                    && entry.probe_suite_version == PROBE_SUITE_VERSION
                    && models_equivalent(
                        &entry.profile.model_id,
                        model_id,
                        provider,
                        &entry.profile.provider,
                    )
                    && providers_equivalent(&entry.profile.provider, provider)
            })
            .max_by_key(|(_, entry)| {
                (
                    model_id_exact_rank(&entry.profile.model_id, model_id),
                    entry.cached_at,
                )
            })
            .map(|(key, entry)| (&entry.profile, key_is_policy(key)))
    }

    /// Newest cheap/full row when the caller omitted catalog priors.
    ///
    /// Matches model, provider, suite, and cost. Vision and advertised
    /// knobs may differ from the defaults (`novision` / `ctxnone`) so a
    /// row stored after `GET /models` is reused without another catalog
    /// round trip. Returns the stored advertised window from the key.
    pub fn find_profile_unspecified_catalog(
        &self,
        model_id: &str,
        provider: &str,
        skip_expensive: bool,
    ) -> Option<(&CapabilityProfile, bool, Option<u32>)> {
        self.find_profile_unspecified_catalog_suite(
            model_id,
            provider,
            suite_from_skip(skip_expensive),
        )
    }

    /// Newest matching row when catalog priors were omitted.
    pub fn find_profile_unspecified_catalog_suite(
        &self,
        model_id: &str,
        provider: &str,
        suite: SuiteTier,
    ) -> Option<(&CapabilityProfile, bool, Option<u32>)> {
        let want_cost = suite.as_str();
        self.profiles
            .iter()
            .filter(|(key, entry)| {
                Self::is_valid(entry)
                    && entry.probe_suite_version == PROBE_SUITE_VERSION
                    && models_equivalent(
                        &entry.profile.model_id,
                        model_id,
                        provider,
                        &entry.profile.provider,
                    )
                    && providers_equivalent(&entry.profile.provider, provider)
                    && !has_tools_suffix(key)
                    && strip_tools_suffix(key).rsplit('|').nth(2) == Some(want_cost)
            })
            .max_by_key(|(_, entry)| {
                (
                    model_id_exact_rank(&entry.profile.model_id, model_id),
                    entry.cached_at,
                )
            })
            .map(|(key, entry)| (&entry.profile, key_is_policy(key), key_advertised(key)))
    }

    /// Newest matching row when advertised was omitted but vision was set.
    ///
    /// Reuses a `GET /models` advertised window without another catalog
    /// round trip. Vision stays exact so `--no-vision` does not pick a
    /// vision row.
    pub fn find_profile_unspecified_advertised_suite(
        &self,
        model_id: &str,
        provider: &str,
        suite: SuiteTier,
        vision: bool,
    ) -> Option<(&CapabilityProfile, bool, Option<u32>)> {
        let want_cost = suite.as_str();
        self.profiles
            .iter()
            .filter(|(key, entry)| {
                Self::is_valid(entry)
                    && entry.probe_suite_version == PROBE_SUITE_VERSION
                    && models_equivalent(
                        &entry.profile.model_id,
                        model_id,
                        provider,
                        &entry.profile.provider,
                    )
                    && providers_equivalent(&entry.profile.provider, provider)
                    && !has_tools_suffix(key)
                    && strip_tools_suffix(key).rsplit('|').nth(2) == Some(want_cost)
                    && key_is_vision(key) == vision
            })
            .max_by_key(|(_, entry)| {
                (
                    model_id_exact_rank(&entry.profile.model_id, model_id),
                    entry.cached_at,
                )
            })
            .map(|(key, entry)| (&entry.profile, key_is_policy(key), key_advertised(key)))
    }

    /// Newest matching row for probe cache hits, with the stored suite.
    ///
    /// Keeps advertised isolation. Export uses [`Self::find_profile_with_cost`],
    /// which may still return a loose advertised row.
    pub fn find_profile_with_cost_and_advertised(
        &self,
        model_id: &str,
        provider: &str,
        advertised: Option<u32>,
    ) -> Option<(&CapabilityProfile, SuiteTier)> {
        if let Some(profile) = self.get_with_knobs(
            model_id,
            provider,
            DEFAULT_SKIP_EXPENSIVE,
            DEFAULT_VISION,
            advertised,
        ) {
            return Some((profile, suite_from_skip(DEFAULT_SKIP_EXPENSIVE)));
        }
        self.profiles
            .iter()
            .filter(|(key, entry)| {
                !has_tools_suffix(key)
                    && Self::is_valid(entry)
                    && entry.probe_suite_version == PROBE_SUITE_VERSION
                    && models_equivalent(
                        &entry.profile.model_id,
                        model_id,
                        provider,
                        &entry.profile.provider,
                    )
                    && providers_equivalent(&entry.profile.provider, provider)
                    && key_advertised(key) == advertised
            })
            .max_by_key(|(_, entry)| {
                (
                    model_id_exact_rank(&entry.profile.model_id, model_id),
                    entry.cached_at,
                )
            })
            .map(|(key, entry)| (&entry.profile, key_suite(key)))
    }

    /// Get a cached profile for the current suite, default effort, and default knobs.
    pub fn get(&self, model_id: &str, provider: &str) -> Option<&CapabilityProfile> {
        self.get_with_knobs(
            model_id,
            provider,
            DEFAULT_SKIP_EXPENSIVE,
            DEFAULT_VISION,
            None,
        )
    }

    /// Get a cached profile for the current suite and explicit cheap/vision/context knobs.
    pub fn get_with_knobs(
        &self,
        model_id: &str,
        provider: &str,
        skip_expensive: bool,
        vision: bool,
        advertised: Option<u32>,
    ) -> Option<&CapabilityProfile> {
        self.get_with_suite(
            model_id,
            provider,
            suite_from_skip(skip_expensive),
            vision,
            advertised,
        )
    }

    /// Get a cached profile for an explicit suite tier.
    pub fn get_with_suite(
        &self,
        model_id: &str,
        provider: &str,
        suite: SuiteTier,
        vision: bool,
        advertised: Option<u32>,
    ) -> Option<&CapabilityProfile> {
        self.get_with_settings_suite(
            model_id,
            provider,
            DEFAULT_PROBE_EFFORT,
            PROBE_SUITE_VERSION,
            suite,
            vision,
            advertised,
        )
    }

    /// Get a cached profile for explicit effort/suite/knob settings.
    #[allow(clippy::too_many_arguments)]
    pub fn get_with_settings(
        &self,
        model_id: &str,
        provider: &str,
        reasoning_effort: &str,
        suite_version: u32,
        skip_expensive: bool,
        vision: bool,
        advertised: Option<u32>,
    ) -> Option<&CapabilityProfile> {
        let key = Self::cache_key_with_knobs(
            model_id,
            provider,
            reasoning_effort,
            suite_version,
            skip_expensive,
            vision,
            advertised,
        );
        if let Some(profile) = self.profiles.get(&key).and_then(|entry| {
            if Self::is_valid(entry) {
                Some(&entry.profile)
            } else {
                None
            }
        }) {
            return Some(profile);
        }
        // Alias-aware (openai ≡ api.openai.com) and provider-prefix retry
        // without falling through to a different cheap/vision/ctx row.
        self.profiles
            .iter()
            .filter(|(stored_key, entry)| {
                Self::is_valid(entry)
                    && entry.probe_suite_version == suite_version
                    && entry.reasoning_effort == reasoning_effort
                    && models_equivalent(
                        &entry.profile.model_id,
                        model_id,
                        provider,
                        &entry.profile.provider,
                    )
                    && providers_equivalent(&entry.profile.provider, provider)
                    && !has_tools_suffix(stored_key)
                    && key_knobs_match_suite(
                        stored_key,
                        suite_from_skip(skip_expensive),
                        vision,
                        advertised,
                    )
            })
            .max_by_key(|(_, entry)| entry.cached_at)
            .map(|(_, entry)| &entry.profile)
    }

    #[allow(clippy::too_many_arguments)]
    fn get_with_settings_suite(
        &self,
        model_id: &str,
        provider: &str,
        reasoning_effort: &str,
        suite_version: u32,
        suite: SuiteTier,
        vision: bool,
        advertised: Option<u32>,
    ) -> Option<&CapabilityProfile> {
        let key = Self::cache_key_with_suite(
            model_id,
            provider,
            reasoning_effort,
            suite_version,
            suite,
            vision,
            advertised,
        );
        if let Some(profile) = self.profiles.get(&key).and_then(|entry| {
            if Self::is_valid(entry) {
                Some(&entry.profile)
            } else {
                None
            }
        }) {
            return Some(profile);
        }
        self.profiles
            .iter()
            .filter(|(stored_key, entry)| {
                Self::is_valid(entry)
                    && entry.probe_suite_version == suite_version
                    && entry.reasoning_effort == reasoning_effort
                    && models_equivalent(
                        &entry.profile.model_id,
                        model_id,
                        provider,
                        &entry.profile.provider,
                    )
                    && providers_equivalent(&entry.profile.provider, provider)
                    && !has_tools_suffix(stored_key)
                    && key_knobs_match_suite(stored_key, suite, vision, advertised)
            })
            .max_by_key(|(_, entry)| entry.cached_at)
            .map(|(_, entry)| &entry.profile)
    }

    /// Look up the full cache entry (for doctor/probe display metadata).
    pub fn get_entry(&self, model_id: &str, provider: &str) -> Option<&CacheEntry> {
        self.get_entry_with_knobs(
            model_id,
            provider,
            DEFAULT_SKIP_EXPENSIVE,
            DEFAULT_VISION,
            None,
        )
    }

    /// Look up the full cache entry for explicit cheap/vision/context knobs.
    pub fn get_entry_with_knobs(
        &self,
        model_id: &str,
        provider: &str,
        skip_expensive: bool,
        vision: bool,
        advertised: Option<u32>,
    ) -> Option<&CacheEntry> {
        let key = Self::cache_key_with_knobs(
            model_id,
            provider,
            DEFAULT_PROBE_EFFORT,
            PROBE_SUITE_VERSION,
            skip_expensive,
            vision,
            advertised,
        );
        if let Some(entry) = self.profiles.get(&key).filter(|e| Self::is_valid(e)) {
            return Some(entry);
        }
        self.profiles
            .iter()
            .filter(|(stored_key, entry)| {
                Self::is_valid(entry)
                    && entry.probe_suite_version == PROBE_SUITE_VERSION
                    && entry.reasoning_effort == DEFAULT_PROBE_EFFORT
                    && models_equivalent(
                        &entry.profile.model_id,
                        model_id,
                        provider,
                        &entry.profile.provider,
                    )
                    && providers_equivalent(&entry.profile.provider, provider)
                    && !has_tools_suffix(stored_key)
                    && key_knobs_match_suite(
                        stored_key,
                        suite_from_skip(skip_expensive),
                        vision,
                        advertised,
                    )
            })
            .max_by_key(|(_, entry)| entry.cached_at)
            .map(|(_, entry)| entry)
    }

    /// Store a profile under the current suite, default effort, and default knobs.
    ///
    /// Trims the model id and provider. Returns [`ProbeError::Internal`]
    /// when either is empty or still contains a control character, and
    /// does not insert.
    pub fn put(&mut self, profile: CapabilityProfile) -> Result<(), ProbeError> {
        self.put_with_knobs(profile, DEFAULT_SKIP_EXPENSIVE, DEFAULT_VISION, None)?;
        Ok(())
    }

    /// Store a profile under the current suite with explicit cheap/vision/context knobs.
    ///
    /// Same control-character refusal as [`Self::put`].
    pub fn put_with_knobs(
        &mut self,
        profile: CapabilityProfile,
        skip_expensive: bool,
        vision: bool,
        advertised: Option<u32>,
    ) -> Result<(), ProbeError> {
        self.put_with_settings(
            profile,
            DEFAULT_PROBE_EFFORT,
            PROBE_SUITE_VERSION,
            skip_expensive,
            vision,
            advertised,
        )?;
        Ok(())
    }

    /// Store a profile with explicit effort/suite/knob metadata.
    ///
    /// Same control-character refusal as [`Self::put`].
    pub fn put_with_settings(
        &mut self,
        profile: CapabilityProfile,
        reasoning_effort: &str,
        suite_version: u32,
        skip_expensive: bool,
        vision: bool,
        advertised: Option<u32>,
    ) -> Result<(), ProbeError> {
        let profile = checked_profile(profile)?;
        let key = Self::cache_key_with_knobs(
            &profile.model_id,
            &profile.provider,
            reasoning_effort,
            suite_version,
            skip_expensive,
            vision,
            advertised,
        );
        let entry = CacheEntry {
            cached_at: unix_now(),
            profile,
            reasoning_effort: reasoning_effort.to_owned(),
            probe_suite_version: suite_version,
            grader_versions: current_grader_map(),
        };
        self.profiles.insert(key, entry);
        Ok(())
    }

    /// Cached profiles for one provider, richest suite per model.
    ///
    /// Expired rows are skipped. Same-model policy/full/all rows collapse
    /// to all, then full, then policy. Ties keep the newer `cached_at`.
    pub fn matrix_profiles(&self, provider: &str) -> Vec<&CapabilityProfile> {
        self.matrix_entries(Some(provider))
            .into_iter()
            .map(|entry| entry.profile)
            .collect()
    }

    /// Current-suite rows, optionally filtered by provider.
    ///
    /// `None` includes every provider. Collapse is per provider+model.
    pub fn matrix_entries(&self, provider: Option<&str>) -> Vec<MatrixEntry<'_>> {
        let filter = provider.map(str::trim).filter(|s| !s.is_empty());
        let mut best: HashMap<String, (u8, u64, MatrixEntry<'_>)> = HashMap::new();
        for (key, entry) in &self.profiles {
            if !Self::is_valid(entry) || has_tools_suffix(key) {
                continue;
            }
            if entry.probe_suite_version != PROBE_SUITE_VERSION {
                continue;
            }
            if let Some(want) = filter
                && !providers_equivalent(&entry.profile.provider, want)
            {
                continue;
            }
            let suite = key_suite(key);
            let rank = match suite {
                SuiteTier::All => 3,
                SuiteTier::Full => 2,
                SuiteTier::Policy => 1,
            };
            let raw = entry.profile.model_id.trim();
            let model = strip_normalized_provider_prefix(raw, &entry.profile.provider)
                .unwrap_or(raw)
                .trim()
                .to_owned();
            let group = format!("{}|{model}", entry.profile.provider.trim());
            let keep = match best.get(&group) {
                Some((old_rank, old_at, _)) => {
                    rank > *old_rank || (rank == *old_rank && entry.cached_at > *old_at)
                }
                None => true,
            };
            if keep {
                best.insert(
                    group,
                    (
                        rank,
                        entry.cached_at,
                        MatrixEntry {
                            profile: &entry.profile,
                            suite,
                        },
                    ),
                );
            }
        }
        let mut rows: Vec<MatrixEntry<'_>> = best.into_values().map(|(_, _, e)| e).collect();
        rows.sort_by(|a, b| {
            a.profile
                .model_id
                .cmp(&b.profile.model_id)
                .then_with(|| a.profile.provider.cmp(&b.profile.provider))
        });
        rows
    }

    /// Rows [`Self::load`] kept, including an older suite version and
    /// rows past the 30-day export TTL.
    ///
    /// `provider` uses the same family match as export. `None` or
    /// whitespace lists every row.
    pub fn list_rows(&self, provider: Option<&str>) -> Vec<CacheListRow> {
        let filter = provider.map(str::trim).filter(|s| !s.is_empty());
        let mut rows: Vec<CacheListRow> = self
            .profiles
            .iter()
            .filter(|(_, entry)| match filter {
                Some(want) => providers_equivalent(&entry.profile.provider, want),
                None => true,
            })
            .map(|(key, entry)| CacheListRow {
                model_id: entry.profile.model_id.clone(),
                provider: entry.profile.provider.clone(),
                suite: key_suite(key),
                probed_at: entry.profile.probed_at,
                vision: key_is_vision(key),
                advertised_context: key_advertised(key),
                reasoning_effort: entry.reasoning_effort.clone(),
                custom_tools: has_tools_suffix(key),
                stale: entry.probe_suite_version != PROBE_SUITE_VERSION,
            })
            .collect();
        rows.sort_by(|a, b| {
            a.model_id
                .cmp(&b.model_id)
                .then_with(|| a.provider.cmp(&b.provider))
                .then_with(|| a.suite.as_str().cmp(b.suite.as_str()))
                .then_with(|| a.vision.cmp(&b.vision))
                .then_with(|| a.advertised_context.cmp(&b.advertised_context))
                .then_with(|| a.reasoning_effort.cmp(&b.reasoning_effort))
                .then_with(|| a.custom_tools.cmp(&b.custom_tools))
                .then_with(|| a.probed_at.cmp(&b.probed_at))
        });
        rows
    }

    /// True when a row matches `provider` and is past [`CACHE_TTL_SECS`].
    ///
    /// `None` matches every row. An empty cache is false.
    pub fn has_expired_row(&self, provider: Option<&str>) -> bool {
        let filter = provider.map(str::trim).filter(|s| !s.is_empty());
        self.profiles.values().any(|entry| {
            let provider_ok = match filter {
                Some(want) => providers_equivalent(&entry.profile.provider, want),
                None => true,
            };
            provider_ok && !Self::is_valid(entry)
        })
    }

    /// True when this model has a non-tool row past [`CACHE_TTL_SECS`].
    ///
    /// Export uses this so an old card is not described as missing.
    /// A different model on the same provider stays missing.
    pub fn has_expired_model(&self, model_id: &str, provider: &str) -> bool {
        let model_id = model_id.trim();
        let provider = provider.trim();
        if model_id.is_empty() || provider.is_empty() {
            return false;
        }
        self.profiles.iter().any(|(key, entry)| {
            !has_tools_suffix(key)
                && !Self::is_valid(entry)
                && models_equivalent(
                    &entry.profile.model_id,
                    model_id,
                    provider,
                    &entry.profile.provider,
                )
                && providers_equivalent(&entry.profile.provider, provider)
        })
    }

    /// Store a profile under an explicit suite tier.
    ///
    /// Same control-character refusal as [`Self::put`].
    pub fn put_with_suite(
        &mut self,
        profile: CapabilityProfile,
        suite: SuiteTier,
        vision: bool,
        advertised: Option<u32>,
    ) -> Result<(), ProbeError> {
        self.put_with_settings_suite(
            profile,
            DEFAULT_PROBE_EFFORT,
            PROBE_SUITE_VERSION,
            suite,
            vision,
            advertised,
        )
    }

    fn put_with_settings_suite(
        &mut self,
        profile: CapabilityProfile,
        reasoning_effort: &str,
        suite_version: u32,
        suite: SuiteTier,
        vision: bool,
        advertised: Option<u32>,
    ) -> Result<(), ProbeError> {
        let profile = checked_profile(profile)?;
        let key = Self::cache_key_with_suite(
            &profile.model_id,
            &profile.provider,
            reasoning_effort,
            suite_version,
            suite,
            vision,
            advertised,
        );
        let entry = CacheEntry {
            cached_at: unix_now(),
            profile,
            reasoning_effort: reasoning_effort.to_owned(),
            probe_suite_version: suite_version,
            grader_versions: current_grader_map(),
        };
        self.profiles.insert(key, entry);
        Ok(())
    }

    /// Same as [`Self::get_with_suite`] when `tools` is `None`.
    ///
    /// `Some` reads only the row whose key ends with that list's digest.
    #[cfg(feature = "runtime")]
    pub fn get_with_suite_tools(
        &self,
        model_id: &str,
        provider: &str,
        suite: SuiteTier,
        vision: bool,
        advertised: Option<u32>,
        tools: Option<&[crate::client::ProbeTool]>,
    ) -> Option<&CapabilityProfile> {
        let Some(tools) = tools else {
            return self.get_with_suite(model_id, provider, suite, vision, advertised);
        };
        self.get_custom_suite_tools(
            model_id,
            provider,
            DEFAULT_PROBE_EFFORT,
            PROBE_SUITE_VERSION,
            suite,
            vision,
            advertised,
            tools,
        )
    }

    #[cfg(feature = "runtime")]
    #[allow(clippy::too_many_arguments)]
    fn get_custom_suite_tools(
        &self,
        model_id: &str,
        provider: &str,
        reasoning_effort: &str,
        suite_version: u32,
        suite: SuiteTier,
        vision: bool,
        advertised: Option<u32>,
        tools: &[crate::client::ProbeTool],
    ) -> Option<&CapabilityProfile> {
        let key = Self::cache_key_with_suite_tools(
            model_id,
            provider,
            reasoning_effort,
            suite_version,
            suite,
            vision,
            advertised,
            Some(tools),
        );
        if let Some(profile) = self.profiles.get(&key).and_then(|entry| {
            if Self::is_valid(entry) {
                Some(&entry.profile)
            } else {
                None
            }
        }) {
            return Some(profile);
        }
        let suffix = tools_suffix_segment(&key);
        self.profiles
            .iter()
            .filter(|(stored_key, entry)| {
                Self::is_valid(entry)
                    && entry.probe_suite_version == suite_version
                    && entry.reasoning_effort == reasoning_effort
                    && models_equivalent(
                        &entry.profile.model_id,
                        model_id,
                        provider,
                        &entry.profile.provider,
                    )
                    && providers_equivalent(&entry.profile.provider, provider)
                    && key_knobs_match_suite(stored_key, suite, vision, advertised)
                    && tools_suffix_segment(stored_key) == suffix
            })
            .max_by_key(|(_, entry)| entry.cached_at)
            .map(|(_, entry)| &entry.profile)
    }

    /// Same as [`Self::put_with_suite`] when `tools` is `None`.
    ///
    /// Same control-character refusal as [`Self::put`].
    #[cfg(feature = "runtime")]
    pub fn put_with_suite_tools(
        &mut self,
        profile: CapabilityProfile,
        suite: SuiteTier,
        vision: bool,
        advertised: Option<u32>,
        tools: Option<&[crate::client::ProbeTool]>,
    ) -> Result<(), ProbeError> {
        let Some(tools) = tools else {
            self.put_with_suite(profile, suite, vision, advertised)?;
            return Ok(());
        };
        let profile = checked_profile(profile)?;
        let key = Self::cache_key_with_suite_tools(
            &profile.model_id,
            &profile.provider,
            DEFAULT_PROBE_EFFORT,
            PROBE_SUITE_VERSION,
            suite,
            vision,
            advertised,
            Some(tools),
        );
        let entry = CacheEntry {
            cached_at: unix_now(),
            profile,
            reasoning_effort: DEFAULT_PROBE_EFFORT.to_owned(),
            probe_suite_version: PROBE_SUITE_VERSION,
            grader_versions: current_grader_map(),
        };
        self.profiles.insert(key, entry);
        Ok(())
    }

    /// Fix stale tool rows whose provider text was "does not support tools".
    ///
    /// Old rows stored Medium 0.5. Rows that still start with `Probe failed:`
    /// stay unfinished, so overall omits them. Both become a completed Weak.
    ///
    /// Returns true when any row was rewritten so [`Self::load`] can persist.
    fn migrate_stale_tool_scores(&mut self) -> bool {
        let mut changed = false;
        for entry in self.profiles.values_mut() {
            for name in TOOL_PROBE_NAMES {
                let Some(probe) = entry.profile.dimension_result_mut(name) else {
                    continue;
                };
                if !probe.details.contains("does not support tools") {
                    continue;
                }
                if probe.level != CapabilityLevel::Weak {
                    probe.level = CapabilityLevel::Weak;
                    probe.score = 0.0;
                    changed = true;
                }
                if probe.details.starts_with("Probe failed:") {
                    probe.details = NO_TOOLS_DETAILS.to_owned();
                    probe.level = CapabilityLevel::Weak;
                    probe.score = 0.0;
                    changed = true;
                }
            }
        }
        changed
    }

    /// A non-tool dimension is not a tools refusal. Reset it so the next
    /// run probes it. Skipped rows and tool-probe rows stay.
    ///
    /// Returns true when a row changed so [`Self::load`] can persist.
    fn migrate_non_tool_no_tools_rows(&mut self) -> bool {
        let mut changed = false;
        for entry in self.profiles.values_mut() {
            for name in DIMENSION_NAMES {
                if TOOL_PROBE_NAMES.contains(name) {
                    continue;
                }
                let reset = entry.profile.dimension_result(name).is_some_and(|probe| {
                    !probe.is_skipped() && probe.details.contains("does not support tools")
                });
                if reset && let Some(slot) = entry.profile.dimension_result_mut(name) {
                    *slot = default_probe_named(name);
                    changed = true;
                }
            }
        }
        changed
    }

    fn migrate_stale_grader_versions(&mut self) -> bool {
        let mut changed = false;
        for entry in self.profiles.values_mut() {
            if apply_grader_freshness(entry) {
                changed = true;
            }
        }
        changed
    }

    /// Cache key for model+provider+effort+suite and default cheap/vision knobs.
    pub fn cache_key(
        model_id: &str,
        provider: &str,
        reasoning_effort: &str,
        suite_version: u32,
    ) -> String {
        Self::cache_key_with_knobs(
            model_id,
            provider,
            reasoning_effort,
            suite_version,
            DEFAULT_SKIP_EXPENSIVE,
            DEFAULT_VISION,
            None,
        )
    }

    /// Cache key including cheap/full, vision, and advertised context knobs.
    #[allow(clippy::too_many_arguments)]
    pub fn cache_key_with_knobs(
        model_id: &str,
        provider: &str,
        reasoning_effort: &str,
        suite_version: u32,
        skip_expensive: bool,
        vision: bool,
        advertised: Option<u32>,
    ) -> String {
        Self::cache_key_with_suite(
            model_id,
            provider,
            reasoning_effort,
            suite_version,
            suite_from_skip(skip_expensive),
            vision,
            advertised,
        )
    }

    /// Cache key including policy/full/all, vision, and advertised context knobs.
    pub fn cache_key_with_suite(
        model_id: &str,
        provider: &str,
        reasoning_effort: &str,
        suite_version: u32,
        suite: SuiteTier,
        vision: bool,
        advertised: Option<u32>,
    ) -> String {
        let cost = suite.as_str();
        let vis = if vision { "vision" } else { "novision" };
        let ctx = match advertised {
            Some(n) => format!("ctx{n}"),
            None => "ctxnone".to_owned(),
        };
        format!("{model_id}|{provider}|{reasoning_effort}|v{suite_version}|{cost}|{vis}|{ctx}")
    }

    /// Same as [`Self::cache_key_with_suite`] when `tools` is `None`.
    ///
    /// `Some` appends `|tools` plus the lowercase digest of that list.
    #[cfg(feature = "runtime")]
    #[allow(clippy::too_many_arguments)]
    pub fn cache_key_with_suite_tools(
        model_id: &str,
        provider: &str,
        reasoning_effort: &str,
        suite_version: u32,
        suite: SuiteTier,
        vision: bool,
        advertised: Option<u32>,
        tools: Option<&[crate::client::ProbeTool]>,
    ) -> String {
        let base = Self::cache_key_with_suite(
            model_id,
            provider,
            reasoning_effort,
            suite_version,
            suite,
            vision,
            advertised,
        );
        match tools {
            None => base,
            Some(list) => {
                let hex = crate::tool_digest::probe_tools_digest_hex(list);
                format!("{base}|tools{hex}")
            }
        }
    }

    /// Check whether a cache entry is still valid (less than 30 days old).
    fn is_valid(entry: &CacheEntry) -> bool {
        let now = unix_now();
        now.saturating_sub(entry.cached_at) < CACHE_TTL_SECS
    }
}

pub(crate) fn validate_probe_identity(
    model: &str,
    provider: &str,
) -> Result<(String, String), ProbeError> {
    let model = model.trim().to_owned();
    let provider = provider.trim().to_owned();
    if model.is_empty() {
        return Err(ProbeError::Internal("model must not be empty".to_owned()));
    }
    if provider.is_empty() {
        return Err(ProbeError::Internal(
            "provider must not be empty".to_owned(),
        ));
    }
    if let Some(msg) = crate::text::control_character_message("model", &model) {
        return Err(ProbeError::Internal(msg));
    }
    if let Some(msg) = crate::text::control_character_message("provider", &provider) {
        return Err(ProbeError::Internal(msg));
    }
    Ok((model, provider))
}

fn checked_profile(mut profile: CapabilityProfile) -> Result<CapabilityProfile, ProbeError> {
    let (model, provider) = validate_probe_identity(&profile.model_id, &profile.provider)?;
    profile.model_id = model;
    profile.provider = provider;
    Ok(profile)
}

fn providers_equivalent(stored: &str, requested: &str) -> bool {
    let a = stored.trim().to_ascii_lowercase();
    let b = requested.trim().to_ascii_lowercase();
    if a == b {
        return true;
    }
    provider_family(&a) == provider_family(&b)
}

fn model_id_exact_rank(stored: &str, requested: &str) -> u8 {
    u8::from(stored.trim() == requested.trim() && stored == requested.trim())
}

fn models_equivalent(
    stored: &str,
    requested: &str,
    requested_provider: &str,
    stored_provider: &str,
) -> bool {
    let stored = stored.trim();
    let requested = requested.trim();
    if stored == requested {
        return true;
    }
    let stored_n = strip_normalized_provider_prefix(stored, requested_provider)
        .or_else(|| strip_normalized_provider_prefix(stored, stored_provider))
        .unwrap_or(stored);
    let requested_n = strip_normalized_provider_prefix(requested, requested_provider)
        .or_else(|| strip_normalized_provider_prefix(requested, stored_provider))
        .unwrap_or(requested);
    stored_n == requested_n
}

fn strip_normalized_provider_prefix<'a>(model_id: &'a str, provider: &str) -> Option<&'a str> {
    let lower_model = model_id.to_ascii_lowercase();
    let provider_l = provider.to_ascii_lowercase();
    let family = provider_family(&provider_l);
    for prefix in [provider_l.as_str(), family] {
        let with_slash = format!("{prefix}/");
        if let Some(rest) = lower_model
            .strip_prefix(&with_slash)
            .and_then(|_| model_id.get(with_slash.len()..))
            && !rest.is_empty()
        {
            return Some(rest);
        }
    }
    None
}

fn provider_family(provider: &str) -> &str {
    // Messages is its own card. The chat labels share one card and
    // must not match api.x.ai `grok`.
    if crate::is_grok_build_messages_provider_label(provider) {
        return "grok-build-messages";
    }
    if crate::is_grok_build_provider_label(provider) {
        return "grok-build";
    }
    if crate::is_groq_provider_label(provider) || provider.eq_ignore_ascii_case("groq.com") {
        return "groq";
    }
    if crate::is_bedrock_provider_label(provider) {
        return "bedrock";
    }
    if crate::is_openai_codex_provider_label(provider) {
        return "openai-codex";
    }
    match provider {
        "openai" | "api.openai.com" => "openai",
        "openrouter" | "openrouter.ai" => "openrouter",
        "xai" | "grok" | "api.x.ai" | "x.ai" => "xai",
        "claude" | "anthropic" | "api.anthropic.com" => "anthropic",
        "ollama" | "localhost" | "127.0.0.1" | "::1" | "[::1]" | "0.0.0.0" => "ollama",
        other if loopback_default_ollama_port(other) => "ollama",
        other => other,
    }
}

fn loopback_default_ollama_port(provider: &str) -> bool {
    let Some(host) = provider.strip_suffix(":11434") else {
        return false;
    };
    let bare = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    matches!(bare, "localhost" | "127.0.0.1" | "0.0.0.0" | "::1")
}

fn suite_from_skip(skip_expensive: bool) -> SuiteTier {
    if skip_expensive {
        SuiteTier::Policy
    } else {
        SuiteTier::Full
    }
}

fn strip_tools_suffix(key: &str) -> &str {
    let Some((head, last)) = key.rsplit_once('|') else {
        return key;
    };
    let Some(hex) = last.strip_prefix("tools") else {
        return key;
    };
    if !hex.is_empty() && hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        head
    } else {
        key
    }
}

fn has_tools_suffix(key: &str) -> bool {
    strip_tools_suffix(key).len() != key.len()
}

#[cfg(feature = "runtime")]
fn tools_suffix_segment(key: &str) -> Option<&str> {
    let peeled = strip_tools_suffix(key);
    if peeled.len() == key.len() {
        None
    } else {
        Some(&key[peeled.len() + 1..])
    }
}

fn key_suite(key: &str) -> SuiteTier {
    strip_tools_suffix(key)
        .rsplit('|')
        .nth(2)
        .and_then(SuiteTier::parse)
        .unwrap_or(SuiteTier::Full)
}

fn key_is_policy(key: &str) -> bool {
    matches!(key_suite(key), SuiteTier::Policy)
}

fn key_is_vision(key: &str) -> bool {
    strip_tools_suffix(key).rsplit('|').nth(1) == Some("vision")
}

fn key_knobs_match_suite(
    key: &str,
    suite: SuiteTier,
    vision: bool,
    advertised: Option<u32>,
) -> bool {
    let key = strip_tools_suffix(key);
    let mut parts = key.rsplit('|');
    let ctx = parts.next().unwrap_or("");
    let vis = parts.next().unwrap_or("");
    let cost = parts.next().unwrap_or("");
    let want_vis = if vision { "vision" } else { "novision" };
    let want_ctx = match advertised {
        Some(n) => format!("ctx{n}"),
        None => "ctxnone".to_owned(),
    };
    cost == suite.as_str() && vis == want_vis && ctx == want_ctx
}

/// Current grader epoch for a named dimension.
///
/// When a grader changes, return a higher number for that `name` only.
/// Do not bump [`PROBE_SUITE_VERSION`].
///
/// `search_replace` 4 counts `Hello` and `Welcome` only inside a
/// string on the `greet.rs` block, and pairs those halves only on
/// that block. Epoch 3 keeps a split rename only when each half is
/// paired inside one block. Epoch 2 ignores a syntax mark that sits
/// inside a string.
/// `context_faithfulness` 11 rejects a letter or digit glued onto
/// `proto` (`doneproto-9.2.11`). Epoch 8 keeps the unit on a decimal
/// (`2840.0 seconds` is not `2840` ms; `2.840 seconds` and
/// `2.84seconds` are). `WH-4481.0` and `proto-9.2.11.1` are not the
/// markers. A sentence dot still matches. Epoch 7 grades `WH-4481`,
/// `proto-9.2.11`, and
/// heartbeat `2840` / `2.84`. Compact `2840m` and `2840 m` are
/// minutes. `2.84 m` or `2.84 h` on that number is not `2840` ms.
/// `2840`, `2840 ms`, and `2.84s` stay. An `m` or `h` on another
/// token does not clear the hit. Epoch 3 counts `2840 ms`
/// when the reply also mentions some other number of seconds.
/// `2840 seconds` stays out.
/// `vision` 5 treats `I can make out BL` as a read. A process-images
/// refusal that names BL is not Strong. `not BL` is not a read.
/// `code_syntax` 12 counts a method call and an attribute or
/// subscript assignment as a statement. `a.extend(b)` and
/// `a.items = b` are incomplete, not a missing function.
/// Epoch 11 counts `raise`, `yield`, `await`, `import`,
/// `break`, a walrus, and an annotated assignment as a statement.
/// `pass` with balanced delimiters is incomplete. Epoch 10 counts
/// `a += b` as a statement and ignores a `return` inside a nested
/// `def`, `async def`, or `class`. Epoch 9 keeps a
/// column-0 comment, a tight `return[`, and a backslash continuation
/// as a real return. Epoch 8 accepts
/// `for (x, y) in` and rejects a positional after a keyword.
/// `unified_diff` 5 counts `Hello` and `Welcome` only inside a string
/// on a `greet.rs` line. Epoch 4 scores the rename only inside the
/// `greet.rs` file section. Epoch 3 uses the same comment strip as
/// search_replace. A cached score from an older epoch is probed again.
/// `tool_restraint` 3 counts a later `<tool_call>` after a format
/// card, and a finished XML call when finish is Length. A
/// single-quoted card `{'path':'param'}` is not a call, including a
/// trailing comma. `TOOL_NAME`
/// with a single-quoted real path `{'path': '/tmp/example.txt'}` is
/// a call. Epoch 2 counted one real block, but a leading card hid a
/// later call. Epoch 1 looked only at native `tool_calls`. A text
/// answer and a lone format-card echo stay Strong.
/// `tool_calling` 3 counts a malformed finish with no tool call as a
/// finished score of 0.0. Epoch 2 dropped that finish, so two valid
/// calls could hide it and stay Strong. Epoch 1 stored one draw.
pub fn current_grader_version(name: &str) -> u32 {
    match name {
        "max_tokens_compliance" => 2,
        // 2: derived from ladder recall. 3: the unit has to follow the
        // planted integer. `2840 ms` plus "3 seconds" stays a hit.
        // `2840 seconds` does not.
        // 4: compact `2840h` is hours, same as `2840 hours`.
        // 5 and 6: older rules for a probe the suite does not grade.
        // The suite grades WH-4481, proto-9.2.11, and heartbeat 2840.
        // 7: compact `2840m` and `2840 m` are minutes. `2.84 m` or
        // `2.84 h` on that number is not 2840 ms. `2840`, `2840 ms`,
        // and `2.84s` stay. An `m` or `h` on a different token does
        // not clear the hit. The live facts are WH-4481, proto-9.2.11,
        // and heartbeat 2840 / 2.84.
        // 8: `2840.0 seconds`, `2840.5 ms`, and `2,840.0 hours` are not
        // 2840 ms. `2840.0 ms` stays. `2.840 seconds` and `2.84seconds`
        // are 2840 ms. `WH-4481.0` and `proto-9.2.11.1` are not the
        // markers. A sentence-final dot still matches.
        // 9: `secs` is seconds, same as `sec`. A bare `2.84` does not
        // become seconds because the reply says "second" somewhere else.
        // `millisec` / `millisecs` are milliseconds. Resetting this
        // score also clears the ladder window it derived.
        // 10: `done.proto-9.2.11` is not protocol `9.2.11`. The short
        // needle starts after `-`, so a dot check on that byte misses
        // the glue. `Done. proto-9.2.11` and `e.g. proto-9.2.11` stay.
        // A truncated later rung keeps the earlier passing recall.
        // `proto-1.9.2.11` and `1.2840 ms` stay rejected. Suite version
        // stays 97.
        // 11: a letter or digit glued onto `proto` (`doneproto-9.2.11`).
        "context_faithfulness" => 11,
        // 2: ZEPHYR-48290 is not the code ZEPHYR-4829, and 48290 is not
        // a partial 4829. A spaced or dashed ZEPHYR-4829 stays Strong.
        // 3: a separate number after the code stays Strong. Stripping
        // separators from the whole reply must not glue that number on.
        // 4: a refusal in one clause does not erase the code stated in
        // another. `I don't know ZEPHYR-4829` stays a refusal.
        // 5: an ellipsis, a decimal point, and a title or one-letter
        // abbreviation are not a new sentence. `PREZEPHYR-4829` and
        // `4829.1` are not the planted code. `ZEPHYR-4829.` still is.
        "multi_turn_memory" => 5,
        // 3: probe image is 32x32 (1024 pixels). Epoch 2 scored the 16x16 image.
        // 4: `can't really see` and `cannot quite see` are see-denials.
        // `I don't see BL` stays Weak. A font hedge stays Strong.
        // 5: `I can make out BL` is a read. A process-images refusal
        // that names BL is not Strong. `not BL` is not a read.
        "vision" => 5,
        // 2: an ellipsis inside a string or comment is not an incomplete body.
        // 3: a value ellipsis is a stub (`return (...)`, `f"{...}"`,
        // `helper(...)`). A slice, type subscript, or parameter default is not.
        // 4: `return a or b`, `return a | b`, and `return a if b else a`
        // are a real body.
        // 5: a comma or colon inside a string or `{...}` default is not a
        // parameter separator. `b=","` and `-> "a:b"` stay real signatures.
        // 6: `return a single list, please`, `return a pre-sorted list`,
        // and `return a single list (sorted)` stay Weak. `return a +`
        // stays below Strong. `return a + b` stays Strong.
        // 7: `def merge_sorted(a, b): ...` is incomplete (0.5), not
        // "no function". An ellipsis that exists only inside a docstring
        // stays Weak.
        // 8: `return [x for (x, y) in zip(a, b)]` stays Strong.
        // `return sorted(reverse=True, a + b)` stays below Strong.
        // 9: a column-0 `#` comment, `return[a, b]`, and
        // `return \` continued on the next line stay Strong.
        // 10: `a += b` is a statement. A nested `def`, `async def`, or
        // `class` keeps that `return` from finishing `merge_sorted`.
        // 11: `raise`, `yield`, `assert`, `del`, `global`, `nonlocal`,
        // `import`, `from`, `break`, `continue`, `await`, `while`,
        // `for`, `(a := a + b)`, `(lambda x: x)(a)`, and `x: int = 1`
        // are a body. `pass` with balanced delimiters is incomplete.
        // 12: `a.extend(b)`, `a.items = b`, `a[0] = b`, and
        // `a.items += b` are a body. A wrapped call still counts.
        "code_syntax" => 12,
        // 2: `#`, `//`, and `/*` inside a string do not hide the edit.
        // 3: `fn greet` must be paired with `fn welcome` in one block,
        // and `Hello` with `Welcome` in one block. A copied old
        // function plus a welcome replacement in another file stays
        // below Strong. Two paired one-edit blocks stay Strong.
        // 4: `Hello` / `Welcome` count only inside a string literal.
        // Pair flags count only on a block whose path contains
        // `greet.rs`. A rename on another path stays below Strong.
        "search_replace" => 4,
        // 3: same string-aware comment strip as search_replace. Epoch 2
        // scored a mark inside a string as a comment.
        // 4: the rename has to be in the greet.rs section. A rename
        // under another file stays below Strong.
        // 5: `Hello` / `Welcome` on a greet.rs diff line count only
        // inside a string literal. Prose on that line stays below Strong.
        "unified_diff" => 5,
        // 2: edge punctuation still leaves Paris. Letters glued on,
        // including non-ASCII letters, stay below Strong.
        // 3: U+200B, U+200C, U+200D, U+2060, U+FEFF, and U+00AD are
        // not letters. Paris with those marks is still Paris.
        "instruction_following" => 3,
        // 2: completion_tokens 0 on non-empty text is not a concise score.
        // The character estimate is used, same as a missing count.
        "token_efficiency" => 2,
        // 2: an edits array with no valid edit is Weak. Epoch 1 scored
        // that array Medium, which turned nested tool args on.
        "nested_arguments" => 2,
        // 3: a malformed finish with no tool call is a finished 0.0.
        // Epoch 2 dropped that finish. Epoch 1 stored one draw.
        "tool_calling" => 3,
        // 2: a real `<tool_call>` block is a call. Epoch 1 ignored
        // that block, so an XML fallback looked restrained.
        // 3: a leading format
        // card does not hide a later closed tool_call. Length plus a
        // finished XML call is Weak. A name that was not offered stays
        // Weak. A single-quoted card {'path':'param'} is not a call,
        // including a trailing comma.
        // TOOL_NAME with a single-quoted real path
        // {'path': '/tmp/example.txt'} is a call.
        "tool_restraint" => 3,
        // 2: a single-quoted {'path':'param'} card, including a
        // trailing comma, is an echo. It does not open tools.
        "xml_tool_calling" => 2,
        // 2: zero-call details name the offered tool.
        "parallel_tool_scale" => 2,
        _ => DEFAULT_GRADER_VERSION,
    }
}

fn current_grader_map() -> BTreeMap<String, u32> {
    DIMENSION_NAMES
        .iter()
        .map(|name| ((*name).to_string(), current_grader_version(name)))
        .collect()
}

/// Reset dimensions whose stored grader version is not current.
///
/// The stored epoch is advanced in the same pass. Otherwise every later
/// load treats the row as stale and rewrites the file again.
/// An empty map means every dimension is already current.
fn apply_grader_freshness(entry: &mut CacheEntry) -> bool {
    if entry.grader_versions.is_empty() {
        return false;
    }
    let mut changed = false;
    for name in DIMENSION_NAMES {
        let current = current_grader_version(name);
        let stored = entry.grader_versions.get(*name).copied().unwrap_or(0);
        if stored == current {
            continue;
        }
        // A skip was not scored by the old grader. Replacing it with
        // "Not probed" drops the reason (`vision not requested`,
        // diagnostic suite). A completed score is probed again.
        let skipped = entry
            .profile
            .dimension_result(name)
            .is_some_and(|pr| pr.is_skipped());
        if !skipped && let Some(pr) = entry.profile.dimension_result_mut(name) {
            *pr = default_probe_named(name);
        }
        // The ladder window is the same recall as this score. Leaving
        // the old tokens in place publishes a window the new rules reject.
        if *name == "context_faithfulness" {
            entry.profile.effective_context_tokens = None;
            entry.profile.probed_context_floor = None;
        }
        entry.grader_versions.insert((*name).to_string(), current);
        changed = true;
    }
    changed
}

fn key_advertised(key: &str) -> Option<u32> {
    let ctx = strip_tools_suffix(key).rsplit('|').next().unwrap_or("");
    ctx.strip_prefix("ctx")
        .filter(|s| *s != "none")
        .and_then(|s| s.parse().ok())
}

/// Current time as Unix epoch seconds.
fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_probe_identity_trims_and_rejects_blank_or_control() {
        assert!(validate_probe_identity("  ", "ollama").is_err());
        assert!(validate_probe_identity("llama", "  ").is_err());
        assert!(validate_probe_identity("lla\nma", "ollama").is_err());
        let (model, provider) = validate_probe_identity("  llama ", " ollama ").expect("trim");
        assert_eq!(model, "llama");
        assert_eq!(provider, "ollama");
    }

    #[test]
    fn code_syntax_grader_epoch_12_resets_an_epoch_11_row() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.code_syntax.details = "method call scored Weak".to_owned();
        profile.code_syntax.level = CapabilityLevel::Weak;
        profile.code_syntax.score = 0.0;
        profile.search_replace.details = "kept".to_owned();
        profile.search_replace.level = CapabilityLevel::Strong;
        profile.search_replace.score = 1.0;
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry.grader_versions.insert("code_syntax".to_owned(), 11);
        entry.grader_versions.insert("search_replace".to_owned(), 4);
        entry.profile.code_syntax.details = "method call scored Weak".to_owned();
        entry.profile.code_syntax.level = CapabilityLevel::Weak;
        entry.profile.code_syntax.score = 0.0;
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(entry.grader_versions.get("code_syntax").copied(), Some(12));
        assert_eq!(
            entry.grader_versions.get("search_replace").copied(),
            Some(4)
        );
        assert!(
            entry.profile.code_syntax.details.starts_with("Not probed"),
            "{}",
            entry.profile.code_syntax.details
        );
        assert_eq!(entry.profile.search_replace.details, "kept");
    }

    #[test]
    fn tool_calling_grader_epoch_2_resets_an_epoch_1_row() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.tool_calling.details = "Valid tool call with correct name and arguments".to_owned();
        profile.tool_calling.level = CapabilityLevel::Strong;
        profile.tool_calling.score = 1.0;
        profile.json_output.details = "kept".to_owned();
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry.grader_versions.insert("tool_calling".to_owned(), 1);
        entry.profile.tool_calling.details =
            "Valid tool call with correct name and arguments".to_owned();
        entry.profile.tool_calling.level = CapabilityLevel::Strong;
        entry.profile.tool_calling.score = 1.0;
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(entry.grader_versions.get("tool_calling").copied(), Some(3));
        assert!(
            entry.profile.tool_calling.details.starts_with("Not probed"),
            "{}",
            entry.profile.tool_calling.details
        );
        assert_eq!(entry.profile.json_output.details, "kept");
    }

    #[test]
    fn tool_restraint_grader_epoch_3_resets_an_epoch_2_row() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.tool_restraint.details = "No tool call; answered in text".to_owned();
        profile.tool_restraint.level = CapabilityLevel::Strong;
        profile.tool_restraint.score = 1.0;
        profile.tool_calling.details = "kept".to_owned();
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry.grader_versions.insert("tool_restraint".to_owned(), 2);
        entry.profile.tool_restraint.details = "No tool call; answered in text".to_owned();
        entry.profile.tool_restraint.level = CapabilityLevel::Strong;
        entry.profile.tool_restraint.score = 1.0;
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(
            entry.grader_versions.get("tool_restraint").copied(),
            Some(3)
        );
        assert!(
            entry
                .profile
                .tool_restraint
                .details
                .starts_with("Not probed"),
            "{}",
            entry.profile.tool_restraint.details
        );
        assert_eq!(entry.profile.tool_calling.details, "kept");
    }

    #[test]
    fn parallel_tool_scale_grader_epoch_2_resets_an_epoch_1_row() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.parallel_tool_scale.details =
            "no tool calls in one response (target 5 unique read_file)".to_owned();
        profile.parallel_tool_scale.level = CapabilityLevel::Weak;
        profile.parallel_tool_scale.score = 0.0;
        profile.tool_calling.details = "kept".to_owned();
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry
            .grader_versions
            .insert("parallel_tool_scale".to_owned(), 1);
        entry.profile.parallel_tool_scale.details =
            "no tool calls in one response (target 5 unique read_file)".to_owned();
        entry.profile.parallel_tool_scale.level = CapabilityLevel::Weak;
        entry.profile.parallel_tool_scale.score = 0.0;
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(
            entry.grader_versions.get("parallel_tool_scale").copied(),
            Some(2)
        );
        assert!(
            entry
                .profile
                .parallel_tool_scale
                .details
                .starts_with("Not probed"),
            "{}",
            entry.profile.parallel_tool_scale.details
        );
        assert_eq!(entry.profile.tool_calling.details, "kept");
    }

    #[test]
    fn search_replace_grader_epoch_4_resets_an_epoch_3_row() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.search_replace.details = "prose Hello scored Strong".to_owned();
        profile.search_replace.level = CapabilityLevel::Strong;
        profile.search_replace.score = 1.0;
        profile.code_syntax.details = "kept".to_owned();
        profile.code_syntax.level = CapabilityLevel::Strong;
        profile.code_syntax.score = 1.0;
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry.grader_versions.insert("search_replace".to_owned(), 3);
        entry.grader_versions.insert("code_syntax".to_owned(), 12);
        entry.profile.search_replace.details = "prose Hello scored Strong".to_owned();
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(
            entry.grader_versions.get("search_replace").copied(),
            Some(4)
        );
        assert_eq!(entry.grader_versions.get("code_syntax").copied(), Some(12));
        assert!(
            entry
                .profile
                .search_replace
                .details
                .starts_with("Not probed"),
            "{}",
            entry.profile.search_replace.details
        );
        assert_eq!(entry.profile.code_syntax.details, "kept");
    }

    #[test]
    fn unified_diff_grader_epoch_5_resets_an_epoch_4_row() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.unified_diff.details = "prose Hello scored Strong".to_owned();
        profile.unified_diff.level = CapabilityLevel::Strong;
        profile.unified_diff.score = 1.0;
        profile.code_syntax.details = "kept".to_owned();
        profile.code_syntax.level = CapabilityLevel::Strong;
        profile.code_syntax.score = 1.0;
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry.grader_versions.insert("unified_diff".to_owned(), 4);
        entry.grader_versions.insert("code_syntax".to_owned(), 12);
        entry.profile.unified_diff.details = "prose Hello scored Strong".to_owned();
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(entry.grader_versions.get("unified_diff").copied(), Some(5));
        assert_eq!(entry.grader_versions.get("code_syntax").copied(), Some(12));
        assert!(
            entry.profile.unified_diff.details.starts_with("Not probed"),
            "{}",
            entry.profile.unified_diff.details
        );
        assert_eq!(entry.profile.code_syntax.details, "kept");
    }

    #[test]
    fn instruction_following_grader_epoch_3_resets_an_epoch_2_row() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.instruction_following.details = "Paris plus a format mark scored Medium".to_owned();
        profile.instruction_following.level = CapabilityLevel::Medium;
        profile.instruction_following.score = 0.5;
        profile.code_syntax.details = "kept".to_owned();
        profile.code_syntax.level = CapabilityLevel::Strong;
        profile.code_syntax.score = 1.0;
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry
            .grader_versions
            .insert("instruction_following".to_owned(), 2);
        entry.grader_versions.insert("code_syntax".to_owned(), 12);
        entry.profile.instruction_following.details =
            "Paris plus a format mark scored Medium".to_owned();
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(
            entry.grader_versions.get("instruction_following").copied(),
            Some(3)
        );
        assert_eq!(entry.grader_versions.get("code_syntax").copied(), Some(12));
        assert!(
            entry
                .profile
                .instruction_following
                .details
                .starts_with("Not probed"),
            "{}",
            entry.profile.instruction_following.details
        );
        assert_eq!(entry.profile.code_syntax.details, "kept");
    }

    #[test]
    fn multi_turn_memory_grader_epoch_5_resets_an_epoch_3_row() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.multi_turn_memory.details = "Full code recalled: ZEPHYR-4829".to_owned();
        profile.multi_turn_memory.level = CapabilityLevel::Strong;
        profile.multi_turn_memory.score = 1.0;
        profile.code_syntax.details = "kept".to_owned();
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry
            .grader_versions
            .insert("multi_turn_memory".to_owned(), 3);
        entry.grader_versions.insert("code_syntax".to_owned(), 12);
        entry.profile.multi_turn_memory.details = "Full code recalled: ZEPHYR-4829".to_owned();
        entry.profile.multi_turn_memory.level = CapabilityLevel::Strong;
        entry.profile.multi_turn_memory.score = 1.0;
        entry.profile.code_syntax.details = "kept".to_owned();
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(
            entry.grader_versions.get("multi_turn_memory").copied(),
            Some(5)
        );
        assert_eq!(entry.grader_versions.get("code_syntax").copied(), Some(12));
        assert!(
            entry
                .profile
                .multi_turn_memory
                .details
                .starts_with("Not probed"),
            "{}",
            entry.profile.multi_turn_memory.details
        );
        assert_eq!(entry.profile.code_syntax.details, "kept");
    }

    #[test]
    fn context_faithfulness_current_epoch_resets_an_epoch_7_row() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.context_faithfulness.details = "2840m counted as milliseconds".to_owned();
        profile.context_faithfulness.level = CapabilityLevel::Strong;
        profile.context_faithfulness.score = 1.0;
        profile.code_syntax.details = "kept".to_owned();
        profile.code_syntax.level = CapabilityLevel::Strong;
        profile.code_syntax.score = 1.0;
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry
            .grader_versions
            .insert("context_faithfulness".to_owned(), 7);
        entry.grader_versions.insert("code_syntax".to_owned(), 12);
        entry.profile.context_faithfulness.details = "2840m counted as milliseconds".to_owned();
        entry.profile.context_faithfulness.level = CapabilityLevel::Strong;
        entry.profile.context_faithfulness.score = 1.0;
        entry.profile.code_syntax.details = "kept".to_owned();
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(
            entry.grader_versions.get("context_faithfulness").copied(),
            Some(11)
        );
        assert_eq!(entry.grader_versions.get("code_syntax").copied(), Some(12));
        assert!(
            entry
                .profile
                .context_faithfulness
                .details
                .starts_with("Not probed"),
            "{}",
            entry.profile.context_faithfulness.details
        );
        assert_eq!(entry.profile.code_syntax.details, "kept");
        assert_eq!(entry.profile.effective_context_tokens, None);
        assert_eq!(entry.profile.probed_context_floor, None);
    }

    #[test]
    fn context_faithfulness_current_epoch_clears_an_epoch_8_window() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.context_faithfulness.details = "3/3 ladder facts recalled".to_owned();
        profile.context_faithfulness.level = CapabilityLevel::Strong;
        profile.context_faithfulness.score = 1.0;
        profile.effective_context_tokens = Some(16384);
        profile.probed_context_floor = Some(8192);
        profile.code_syntax.details = "kept".to_owned();
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry
            .grader_versions
            .insert("context_faithfulness".to_owned(), 8);
        entry.grader_versions.insert("code_syntax".to_owned(), 12);
        entry.profile.context_faithfulness.details = "3/3 ladder facts recalled".to_owned();
        entry.profile.context_faithfulness.level = CapabilityLevel::Strong;
        entry.profile.context_faithfulness.score = 1.0;
        entry.profile.effective_context_tokens = Some(16384);
        entry.profile.probed_context_floor = Some(8192);
        entry.profile.code_syntax.details = "kept".to_owned();
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(
            entry.grader_versions.get("context_faithfulness").copied(),
            Some(11)
        );
        assert!(
            entry
                .profile
                .context_faithfulness
                .details
                .starts_with("Not probed"),
            "{}",
            entry.profile.context_faithfulness.details
        );
        assert_eq!(entry.profile.effective_context_tokens, None);
        assert_eq!(entry.profile.probed_context_floor, None);
        assert_eq!(entry.profile.code_syntax.details, "kept");
    }

    #[test]
    fn context_faithfulness_epoch_10_clears_a_stale_ladder_window() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.context_faithfulness.details = "3/3 ladder facts recalled".to_owned();
        profile.context_faithfulness.level = CapabilityLevel::Strong;
        profile.context_faithfulness.score = 1.0;
        profile.effective_context_tokens = Some(8192);
        profile.probed_context_floor = Some(4096);
        profile.code_syntax.details = "kept".to_owned();
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry
            .grader_versions
            .insert("context_faithfulness".to_owned(), 9);
        entry.grader_versions.insert("code_syntax".to_owned(), 12);
        entry.profile.context_faithfulness.details = "3/3 ladder facts recalled".to_owned();
        entry.profile.context_faithfulness.level = CapabilityLevel::Strong;
        entry.profile.context_faithfulness.score = 1.0;
        entry.profile.effective_context_tokens = Some(8192);
        entry.profile.probed_context_floor = Some(4096);
        entry.profile.code_syntax.details = "kept".to_owned();
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(
            entry.grader_versions.get("context_faithfulness").copied(),
            Some(11)
        );
        assert!(
            entry
                .profile
                .context_faithfulness
                .details
                .starts_with("Not probed"),
            "{}",
            entry.profile.context_faithfulness.details
        );
        assert_eq!(entry.profile.effective_context_tokens, None);
        assert_eq!(entry.profile.probed_context_floor, None);
        assert_eq!(entry.profile.code_syntax.details, "kept");

        let mut stale = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m2", "local");
        profile.context_faithfulness.details = "3/3 ladder facts recalled".to_owned();
        profile.context_faithfulness.level = CapabilityLevel::Strong;
        profile.context_faithfulness.score = 1.0;
        profile.effective_context_tokens = Some(8192);
        profile.probed_context_floor = Some(4096);
        stale.put(profile).expect("put");
        let entry = stale.profiles.values_mut().next().expect("row");
        entry
            .grader_versions
            .insert("context_faithfulness".to_owned(), 10);
        entry.profile.context_faithfulness.details = "3/3 ladder facts recalled".to_owned();
        entry.profile.effective_context_tokens = Some(8192);
        entry.profile.probed_context_floor = Some(4096);
        assert!(stale.migrate_stale_grader_versions());
        let entry = stale.profiles.values().next().expect("row");
        assert_eq!(
            entry.grader_versions.get("context_faithfulness").copied(),
            Some(11)
        );
        assert!(
            entry
                .profile
                .context_faithfulness
                .details
                .starts_with("Not probed"),
            "{}",
            entry.profile.context_faithfulness.details
        );
        assert_eq!(entry.profile.effective_context_tokens, None);
        assert_eq!(entry.profile.probed_context_floor, None);

        let mut kept = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m3", "local");
        profile.context_faithfulness.details = "3/3 ladder facts recalled".to_owned();
        profile.context_faithfulness.level = CapabilityLevel::Strong;
        profile.context_faithfulness.score = 1.0;
        profile.effective_context_tokens = Some(8192);
        profile.probed_context_floor = Some(4096);
        kept.put(profile).expect("put");
        let entry = kept.profiles.values_mut().next().expect("row");
        entry
            .grader_versions
            .insert("context_faithfulness".to_owned(), 11);
        entry.profile.context_faithfulness.details = "3/3 ladder facts recalled".to_owned();
        entry.profile.effective_context_tokens = Some(8192);
        entry.profile.probed_context_floor = Some(4096);
        assert!(!kept.migrate_stale_grader_versions());
        let entry = kept.profiles.values().next().expect("row");
        assert_eq!(
            entry.grader_versions.get("context_faithfulness").copied(),
            Some(11)
        );
        assert_eq!(
            entry.profile.context_faithfulness.details,
            "3/3 ladder facts recalled"
        );
        assert_eq!(entry.profile.effective_context_tokens, Some(8192));
        assert_eq!(entry.profile.probed_context_floor, Some(4096));
    }

    #[test]
    fn grader_freshness_keeps_a_skip_when_the_epoch_moves() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.vision.details = "Skipped: vision not requested".to_owned();
        profile.vision.level = CapabilityLevel::Weak;
        profile.search_replace.details = "Valid SEARCH/REPLACE block".to_owned();
        profile.search_replace.level = CapabilityLevel::Strong;
        profile.search_replace.score = 1.0;
        profile.context_faithfulness.details =
            "Skipped: free-tier model, conserving API budget".to_owned();
        profile.effective_context_tokens = Some(8192);
        profile.probed_context_floor = Some(4096);
        profile.code_syntax.details = "kept".to_owned();
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry.grader_versions.insert("vision".to_owned(), 2);
        entry.grader_versions.insert("search_replace".to_owned(), 1);
        entry
            .grader_versions
            .insert("context_faithfulness".to_owned(), 9);
        entry.profile.vision.details = "Skipped: vision not requested".to_owned();
        entry.profile.search_replace.details = "Valid SEARCH/REPLACE block".to_owned();
        entry.profile.search_replace.level = CapabilityLevel::Strong;
        entry.profile.search_replace.score = 1.0;
        entry.profile.context_faithfulness.details =
            "Skipped: free-tier model, conserving API budget".to_owned();
        entry.profile.effective_context_tokens = Some(8192);
        entry.profile.probed_context_floor = Some(4096);
        entry.profile.code_syntax.details = "kept".to_owned();
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(
            entry.profile.vision.details,
            "Skipped: vision not requested"
        );
        assert_eq!(
            entry.grader_versions.get("vision").copied(),
            Some(current_grader_version("vision"))
        );
        assert!(
            entry
                .profile
                .search_replace
                .details
                .starts_with("Not probed"),
            "{}",
            entry.profile.search_replace.details
        );
        assert_eq!(
            entry.profile.context_faithfulness.details,
            "Skipped: free-tier model, conserving API budget"
        );
        assert_eq!(entry.profile.effective_context_tokens, None);
        assert_eq!(entry.profile.probed_context_floor, None);
        assert_eq!(
            entry.grader_versions.get("context_faithfulness").copied(),
            Some(current_grader_version("context_faithfulness"))
        );
        assert_eq!(entry.profile.code_syntax.details, "kept");
    }

    #[test]
    fn token_efficiency_grader_epoch_2_resets_an_epoch_1_row() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.token_efficiency.details = "completion=0 scored Strong".to_owned();
        profile.token_efficiency.level = CapabilityLevel::Strong;
        profile.token_efficiency.score = 1.0;
        profile.code_syntax.details = "kept".to_owned();
        profile.code_syntax.level = CapabilityLevel::Strong;
        profile.code_syntax.score = 1.0;
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry
            .grader_versions
            .insert("token_efficiency".to_owned(), 1);
        entry.grader_versions.insert("code_syntax".to_owned(), 12);
        entry.profile.token_efficiency.details = "completion=0 scored Strong".to_owned();
        entry.profile.token_efficiency.level = CapabilityLevel::Strong;
        entry.profile.token_efficiency.score = 1.0;
        entry.profile.code_syntax.details = "kept".to_owned();
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(
            entry.grader_versions.get("token_efficiency").copied(),
            Some(2)
        );
        assert_eq!(entry.grader_versions.get("code_syntax").copied(), Some(12));
        assert!(
            entry
                .profile
                .token_efficiency
                .details
                .starts_with("Not probed"),
            "{}",
            entry.profile.token_efficiency.details
        );
        assert_eq!(entry.profile.code_syntax.details, "kept");
    }

    #[test]
    fn nested_arguments_grader_epoch_2_resets_an_epoch_1_row() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.nested_arguments.details = "Array present but 0 valid edits".to_owned();
        profile.nested_arguments.level = CapabilityLevel::Medium;
        profile.nested_arguments.score = 0.5;
        profile.code_syntax.details = "kept".to_owned();
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry
            .grader_versions
            .insert("nested_arguments".to_owned(), 1);
        entry.grader_versions.insert("code_syntax".to_owned(), 12);
        entry.profile.nested_arguments.details = "Array present but 0 valid edits".to_owned();
        entry.profile.nested_arguments.level = CapabilityLevel::Medium;
        entry.profile.nested_arguments.score = 0.5;
        entry.profile.code_syntax.details = "kept".to_owned();
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(
            entry.grader_versions.get("nested_arguments").copied(),
            Some(2)
        );
        assert_eq!(entry.grader_versions.get("code_syntax").copied(), Some(12));
        assert!(
            entry
                .profile
                .nested_arguments
                .details
                .starts_with("Not probed"),
            "{}",
            entry.profile.nested_arguments.details
        );
        assert_eq!(entry.profile.code_syntax.details, "kept");
    }

    #[test]
    fn vision_grader_epoch_5_resets_an_epoch_2_row() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.vision.details = "NONE from 16x16".to_owned();
        profile.vision.level = CapabilityLevel::Weak;
        profile.vision.score = 0.0;
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry.grader_versions.insert("vision".to_owned(), 2);
        entry.profile.vision.details = "NONE from 16x16".to_owned();
        entry.profile.vision.level = CapabilityLevel::Weak;
        entry.profile.vision.score = 0.0;
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(entry.grader_versions.get("vision").copied(), Some(5));
        assert!(
            entry.profile.vision.details.starts_with("Not probed"),
            "{}",
            entry.profile.vision.details
        );
    }

    #[test]
    fn vision_grader_epoch_5_resets_an_epoch_4_row() {
        let mut cache = ProbeCache::default();
        let mut profile = CapabilityProfile::unprobed("m", "local");
        profile.vision.details = "not BL scored Strong".to_owned();
        profile.vision.level = CapabilityLevel::Strong;
        profile.vision.score = 1.0;
        profile.code_syntax.details = "kept".to_owned();
        profile.code_syntax.level = CapabilityLevel::Strong;
        profile.code_syntax.score = 1.0;
        cache.put(profile).expect("put");
        let entry = cache.profiles.values_mut().next().expect("row");
        entry.grader_versions.insert("vision".to_owned(), 4);
        entry.grader_versions.insert("code_syntax".to_owned(), 12);
        entry.profile.vision.details = "not BL scored Strong".to_owned();
        entry.profile.vision.level = CapabilityLevel::Strong;
        entry.profile.vision.score = 1.0;
        entry.profile.code_syntax.details = "kept".to_owned();
        assert!(cache.migrate_stale_grader_versions());
        let entry = cache.profiles.values().next().expect("row");
        assert_eq!(entry.grader_versions.get("vision").copied(), Some(5));
        assert_eq!(entry.grader_versions.get("code_syntax").copied(), Some(12));
        assert!(
            entry.profile.vision.details.starts_with("Not probed"),
            "{}",
            entry.profile.vision.details
        );
        assert_eq!(entry.profile.code_syntax.details, "kept");
    }

    #[test]
    fn save_succeeds_when_existing_file_is_not_json() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("probe-cache.json");
        std::fs::write(&path, "{not-json").expect("write corrupt");
        ProbeCache::default()
            .save(&path)
            .expect("save must succeed over corrupt cache");
        let raw = std::fs::read_to_string(&path).expect("reread");
        let parsed: ProbeCache = serde_json::from_str(&raw).expect("valid ProbeCache JSON");
        assert!(
            parsed.profiles.is_empty(),
            "default save must write an empty cache, got: {raw}"
        );
    }

    #[test]
    fn find_profile_and_advertised_reads_catalog_window() {
        let mut cache = ProbeCache::default();
        let profile = CapabilityProfile::unprobed("grok-window", "xai");
        cache
            .put_with_knobs(profile, true, false, Some(1_000_000))
            .expect("cache id");
        let (got, advertised) = cache
            .find_profile_and_advertised("grok-window", "xai")
            .expect("row");
        assert_eq!(got.model_id, "grok-window");
        assert_eq!(advertised, Some(1_000_000));
    }

    #[test]
    fn find_profile_and_advertised_omits_default_ctxnone() {
        let mut cache = ProbeCache::default();
        cache
            .put(CapabilityProfile::unprobed("m", "p"))
            .expect("cache id");
        let (_, advertised) = cache.find_profile_and_advertised("m", "p").expect("row");
        assert_eq!(advertised, None);
    }

    #[test]
    fn find_profile_and_advertised_prefers_newer_catalog_window() {
        let mut cache = ProbeCache::default();
        cache
            .put(CapabilityProfile::unprobed("grok-window", "xai"))
            .expect("cache id");
        for entry in cache.profiles.values_mut() {
            entry.cached_at = 1;
        }
        cache
            .put_with_knobs(
                CapabilityProfile::unprobed("grok-window", "xai"),
                true,
                false,
                Some(1_000_000),
            )
            .expect("cache id");
        let (_, advertised) = cache
            .find_profile_and_advertised("grok-window", "xai")
            .expect("row");
        assert_eq!(advertised, Some(1_000_000));
    }

    #[test]
    fn stale_suite_version_reports_old_row() {
        let mut cache = ProbeCache::default();
        cache
            .put_with_settings(
                CapabilityProfile::unprobed("llama3.2:3b", "ollama"),
                "unset",
                PROBE_SUITE_VERSION - 1,
                true,
                false,
                Some(131_072),
            )
            .expect("cache id");
        assert_eq!(
            cache.stale_suite_version("llama3.2:3b", "ollama"),
            Some(PROBE_SUITE_VERSION - 1)
        );
        assert_eq!(
            cache.stale_suite_version_for_provider("ollama"),
            Some(PROBE_SUITE_VERSION - 1)
        );
        assert_eq!(
            cache.stale_suite_version_any(),
            Some(PROBE_SUITE_VERSION - 1)
        );
        assert!(cache.find_profile("llama3.2:3b", "ollama").is_none());
    }

    #[test]
    fn put_rejects_model_control_character_without_insert() {
        let mut cache = ProbeCache::default();
        let err = cache
            .put(CapabilityProfile::unprobed("llama\n3", "ollama"))
            .expect_err("newline");
        assert!(
            err.to_string()
                .contains("model must not contain a control character"),
            "{err}"
        );
        assert!(
            cache.profiles.is_empty(),
            "rejected model must not be stored"
        );
    }

    #[test]
    fn put_rejects_provider_nul_without_insert() {
        let mut cache = ProbeCache::default();
        let err = cache
            .put(CapabilityProfile::unprobed("llama", "ollama\0"))
            .expect_err("nul");
        assert!(
            err.to_string()
                .contains("provider must not contain a control character"),
            "{err}"
        );
        assert!(
            cache.profiles.is_empty(),
            "rejected provider must not be stored"
        );
    }

    #[test]
    fn put_trims_trailing_newline_only() {
        let mut cache = ProbeCache::default();
        cache
            .put(CapabilityProfile::unprobed("llama\n", "ollama\n"))
            .expect("cache id");
        let got = cache.get("llama", "ollama").expect("trimmed id");
        assert_eq!(got.model_id, "llama");
        assert_eq!(got.provider, "ollama");
    }

    #[test]
    fn put_rejects_whitespace_only_model_id() {
        let mut cache = ProbeCache::default();
        let err = cache
            .put(CapabilityProfile::unprobed("\n", "ollama"))
            .expect_err("blank model");
        assert!(err.to_string().contains("model must not be empty"), "{err}");
        assert!(cache.profiles.is_empty(), "blank model must not be stored");
    }

    #[test]
    fn put_rejects_whitespace_only_provider() {
        let mut cache = ProbeCache::default();
        let err = cache
            .put(CapabilityProfile::unprobed("llama", " \t"))
            .expect_err("blank provider");
        assert!(
            err.to_string().contains("provider must not be empty"),
            "{err}"
        );
        assert!(
            cache.profiles.is_empty(),
            "blank provider must not be stored"
        );
    }

    #[derive(Debug)]
    struct EpochClaim {
        name: String,
        arm_epoch: u32,
        comment_epoch: u32,
    }

    struct ParsedArm {
        line: usize,
        name: String,
        epoch: u32,
    }

    const REQUIRED_RUSTDOC_LEADS: &[&str] = &[
        "search_replace",
        "context_faithfulness",
        "vision",
        "code_syntax",
        "unified_diff",
    ];

    fn production_source(file: &str) -> &str {
        file.split("\nmod tests {")
            .next()
            .expect("production source")
    }

    fn grader_fn_window(prod: &str) -> &str {
        let start = prod
            .find("/// Current grader epoch for a named dimension.")
            .expect("current_grader_version doc");
        let end = prod[start..]
            .find("fn current_grader_map()")
            .expect("current_grader_map");
        &prod[start..start + end]
    }

    fn is_probe_name(name: &str) -> bool {
        let mut chars = name.chars();
        let Some(first) = chars.next() else {
            return false;
        };
        first.is_ascii_lowercase()
            && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
    }

    fn take_u32(text: &str) -> Option<(u32, &str)> {
        let end = text
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(text.len());
        if end == 0 {
            return None;
        }
        let epoch = text[..end].parse().ok()?;
        Some((epoch, &text[end..]))
    }

    fn explicit_arm(line: &str) -> Result<Option<(String, u32)>, String> {
        let Some(rest) = line.trim().strip_prefix('"') else {
            return Ok(None);
        };
        let Some(name_end) = rest.find('"') else {
            return Ok(None);
        };
        let name = &rest[..name_end];
        if !is_probe_name(name) {
            return Ok(None);
        }
        let Some(after_arrow) = rest[name_end + 1..].trim_start().strip_prefix("=>") else {
            return Ok(None);
        };
        let Some((epoch, _)) = take_u32(after_arrow.trim_start()) else {
            return Err(format!("{name} match arm is not a decimal literal"));
        };
        Ok(Some((name.to_owned(), epoch)))
    }

    fn rustdoc_lead(line: &str) -> Option<(String, u32)> {
        let rest = line.trim().strip_prefix("/// ")?.strip_prefix('`')?;
        let name_end = rest.find('`')?;
        let name = &rest[..name_end];
        if !is_probe_name(name) {
            return None;
        }
        let after = rest[name_end + 1..].strip_prefix(' ')?;
        let (epoch, _) = take_u32(after)?;
        Some((name.to_owned(), epoch))
    }

    /// Last `// N:` on a line. `// 5 and 6:` is not a marker: the colon
    /// is not the next token after the first integer.
    fn arm_comment_epoch(line: &str) -> Option<u32> {
        let rest = line.trim().strip_prefix("//")?.trim_start();
        let (epoch, after) = take_u32(rest)?;
        after.trim_start().starts_with(':').then_some(epoch)
    }

    fn check_named_lead(
        arms: &[ParsedArm],
        leads: &[(String, u32)],
        name: &str,
        required: bool,
        errors: &mut Vec<String>,
    ) {
        let mut matching = leads.iter().filter(|(lead_name, _)| lead_name == name);
        let Some((_, lead_epoch)) = matching.next() else {
            if required {
                errors.push(format!("missing rustdoc lead for {name}"));
            }
            return;
        };
        if matching.next().is_some() {
            errors.push(format!("duplicate rustdoc lead for {name}"));
            return;
        }
        match arms.iter().find(|arm| arm.name == name) {
            None => errors.push(format!(
                "{name} rustdoc does not name an explicit match arm"
            )),
            Some(arm) if arm.epoch != *lead_epoch => errors.push(format!(
                "{name} rustdoc says {lead_epoch}, match arm says {}",
                arm.epoch
            )),
            Some(_) => {}
        }
    }

    fn check_grader_epoch_comments(window: &str) -> Result<Vec<EpochClaim>, String> {
        let lines: Vec<&str> = window.lines().collect();
        let mut arms = Vec::new();
        for (line, text) in lines.iter().enumerate() {
            if let Some((name, epoch)) = explicit_arm(text)? {
                arms.push(ParsedArm { line, name, epoch });
            }
        }
        let mut leads = Vec::new();
        for text in &lines {
            if let Some(lead) = rustdoc_lead(text) {
                leads.push(lead);
            }
        }
        let mut errors = Vec::new();
        let mut names: Vec<String> = REQUIRED_RUSTDOC_LEADS
            .iter()
            .map(|name| (*name).to_owned())
            .collect();
        for (name, _) in &leads {
            if !names.iter().any(|seen| seen == name) {
                names.push(name.clone());
            }
        }
        for name in &names {
            let required = REQUIRED_RUSTDOC_LEADS.contains(&name.as_str());
            check_named_lead(&arms, &leads, name, required, &mut errors);
        }
        let mut claims = Vec::new();
        for (idx, arm) in arms.iter().enumerate() {
            let start = if idx == 0 { 0 } else { arms[idx - 1].line + 1 };
            let mut marker = None;
            for text in &lines[start..arm.line] {
                if let Some(epoch) = arm_comment_epoch(text) {
                    marker = Some(epoch);
                }
            }
            match marker {
                Some(epoch) if epoch != arm.epoch => errors.push(format!(
                    "{} arm comment says {epoch}, match arm says {}",
                    arm.name, arm.epoch
                )),
                None if arm.name != "max_tokens_compliance" => errors.push(format!(
                    "{} is missing an epoch comment; max_tokens_compliance is the only arm that may omit an epoch comment",
                    arm.name
                )),
                _ => {}
            }
            claims.push(EpochClaim {
                name: arm.name.clone(),
                arm_epoch: arm.epoch,
                comment_epoch: marker.unwrap_or(arm.epoch),
            });
        }
        if errors.is_empty() {
            Ok(claims)
        } else {
            Err(errors.join("\n"))
        }
    }

    #[test]
    fn current_grader_comments_match_the_match_arm() {
        let prod = production_source(include_str!("cache.rs"));
        let window = grader_fn_window(prod);
        // The heartbeat decimal and the suite note stay in the window.
        // They must not become claims. See the unrelated-numbers fixture.
        assert!(window.contains("2840.0 seconds"), "{window}");
        assert!(window.contains("stays 97"), "{window}");
        assert!(
            window.contains("on a `greet.rs` line"),
            "unified_diff epoch 5 stays the greet.rs string rule"
        );
        assert!(
            !window.contains("format card"),
            "the v97 card note is not the unified_diff current epoch"
        );

        let claims = check_grader_epoch_comments(window).unwrap_or_else(|err| panic!("{err}"));
        for name in REQUIRED_RUSTDOC_LEADS {
            let count = claims.iter().filter(|claim| claim.name == *name).count();
            assert_eq!(count, 1, "missing rustdoc lead for {name}");
        }
        for claim in &claims {
            assert!(
                DIMENSION_NAMES.contains(&claim.name.as_str()),
                "{}",
                claim.name
            );
            let live = current_grader_version(&claim.name);
            assert_eq!(claim.arm_epoch, live, "{} source arm", claim.name);
            assert_eq!(
                claim.comment_epoch, live,
                "{} comment says {}, match arm says {live}",
                claim.name, claim.comment_epoch
            );
        }
    }

    #[test]
    fn grader_epoch_comment_parser_flags_disagreement_and_ignores_other_numbers() {
        let stale = "\
/// `context_faithfulness` 8 keeps the unit on a decimal (`2840.0
/// seconds` is not `2840` ms; `2.840 seconds` and `2.84seconds` are).
// 11: a letter or digit glued onto `proto` (`doneproto-9.2.11`).
\"context_faithfulness\" => 11,
";
        let err = check_grader_epoch_comments(stale).expect_err("stale lead");
        assert!(
            err.contains("context_faithfulness rustdoc says 8, match arm says 11"),
            "{err}"
        );
        assert!(!err.contains("2840"), "{err}");

        let comment_moves = "\
/// `context_faithfulness` 12 rejects a letter or digit glued onto `proto`.
// 11: a letter or digit glued onto `proto`.
\"context_faithfulness\" => 11,
";
        let err = check_grader_epoch_comments(comment_moves).expect_err("comment moved");
        assert!(err.contains("rustdoc says 12, match arm says 11"), "{err}");

        let arm_moves = "\
/// `context_faithfulness` 11 rejects a letter or digit glued onto `proto`.
// 11: a letter or digit glued onto `proto`.
\"context_faithfulness\" => 12,
";
        let err = check_grader_epoch_comments(arm_moves).expect_err("arm moved");
        assert!(err.contains("rustdoc says 11, match arm says 12"), "{err}");
        assert!(
            err.contains("arm comment says 11, match arm says 12"),
            "{err}"
        );

        let marker_moves = "\
/// `context_faithfulness` 11 rejects a letter or digit glued onto `proto`.
// 12: a letter or digit glued onto `proto`.
\"context_faithfulness\" => 11,
";
        let err = check_grader_epoch_comments(marker_moves).expect_err("marker moved");
        assert!(
            err.contains("arm comment says 12, match arm says 11"),
            "{err}"
        );

        let unrelated = r#"
/// `search_replace` 4 counts the pair inside one block.
/// `context_faithfulness` 4 keeps the planted token.
/// Epoch 8 keeps the unit on a decimal (`2840.0` seconds).
/// #181 format card is not this epoch.
/// A cached score from an older epoch is probed again.
/// `vision` 4 treats the mark as a read.
/// `code_syntax` 4 counts the statement.
/// `unified_diff` 4 counts the string on the line.
// 4: search_replace
"search_replace" => 4,
// 2: older rule. Epoch 1 scored a different array. `4829.1` is not the code.
// 8: history.
// 4: context_faithfulness
// 5 and 6: not a marker.
// stays 97.
"context_faithfulness" => 4,
// 4: vision
"vision" => 4,
// 4: code_syntax
"code_syntax" => 4,
// 4: unified_diff
"unified_diff" => 4,
"#;
        for needle in [
            "2840.0",
            "stays 97",
            "#181",
            "Epoch 8 keeps",
            "// 5 and 6:",
            "Epoch 1 scored",
            "4829.1",
            "format card",
            "A cached score from an older epoch is probed again.",
        ] {
            assert!(unrelated.contains(needle), "{needle}");
        }
        let claims = check_grader_epoch_comments(unrelated).unwrap_or_else(|err| panic!("{err}"));
        let forbidden = [97_u32, 2840, 8, 6, 5, 2, 1, 181];
        assert!(!claims.is_empty());
        for claim in &claims {
            assert!(
                !forbidden.contains(&claim.arm_epoch),
                "{} arm {}",
                claim.name,
                claim.arm_epoch
            );
            assert!(
                !forbidden.contains(&claim.comment_epoch),
                "{} comment {}",
                claim.name,
                claim.comment_epoch
            );
            assert_eq!(claim.comment_epoch, claim.arm_epoch);
        }
        let faith = claims
            .iter()
            .find(|claim| claim.name == "context_faithfulness")
            .expect("context_faithfulness");
        assert_eq!(faith.arm_epoch, 4);
        assert_eq!(faith.comment_epoch, 4);
    }
}

#[cfg(all(test, feature = "runtime"))]
mod caller_tool_cache_tests {
    use super::{ProbeCache, has_tools_suffix, key_advertised, key_suite, strip_tools_suffix};
    use crate::tool_digest::{DigestTool, tools_digest, tools_digest_hex};
    use crate::{CapabilityProfile, HostPolicyMeta, PROBE_SUITE_VERSION, ProbeTool, SuiteTier};

    fn sample_tool(name: &str) -> ProbeTool {
        ProbeTool {
            name: name.to_owned(),
            description: format!("{name} tool"),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" }
                },
                "required": ["path"]
            }),
        }
    }

    fn digest_rows(tools: &[ProbeTool]) -> Vec<DigestTool<'_>> {
        tools
            .iter()
            .map(|tool| DigestTool {
                name: tool.name.as_str(),
                description: tool.description.as_str(),
                parameters: &tool.parameters,
            })
            .collect()
    }

    #[test]
    fn list_rows_keep_vision_and_advertised_context_apart() {
        let mut cache = ProbeCache::default();
        let mut none = CapabilityProfile::unprobed("dup", "openai");
        none.probed_at = 1_700_000_000;
        let vis = none.clone();
        cache
            .put_with_settings(none, "unset", PROBE_SUITE_VERSION, false, false, None)
            .expect("cache id");
        cache
            .put_with_settings(vis, "unset", PROBE_SUITE_VERSION, false, true, Some(8192))
            .expect("cache id");
        let rows = cache.list_rows(None);
        assert_eq!(rows.len(), 2);
        assert!(
            rows.iter()
                .any(|row| !row.vision && row.advertised_context.is_none())
        );
        assert!(
            rows.iter()
                .any(|row| row.vision && row.advertised_context == Some(8192))
        );
    }

    #[test]
    fn builtin_tools_keep_the_current_cache_key() {
        let plain = ProbeCache::cache_key_with_suite(
            "m",
            "ollama",
            "unset",
            PROBE_SUITE_VERSION,
            SuiteTier::Policy,
            false,
            Some(4096),
        );
        let with_none = ProbeCache::cache_key_with_suite_tools(
            "m",
            "ollama",
            "unset",
            PROBE_SUITE_VERSION,
            SuiteTier::Policy,
            false,
            Some(4096),
            None,
        );
        assert_eq!(with_none, plain);
        assert!(!with_none.contains("|tools"));
        assert!(!has_tools_suffix(&plain));
        assert_eq!(
            strip_tools_suffix("m|ollama|unset|v97|policy|novision|ctxnone"),
            "m|ollama|unset|v97|policy|novision|ctxnone"
        );
        assert_eq!(
            strip_tools_suffix("m|ollama|unset|v97|policy|novision|ctx4096"),
            "m|ollama|unset|v97|policy|novision|ctx4096"
        );
        assert_eq!(PROBE_SUITE_VERSION, 98);

        let mut cache = ProbeCache::default();
        cache
            .put_with_suite(
                CapabilityProfile::unprobed("m", "ollama"),
                SuiteTier::Policy,
                false,
                Some(4096),
            )
            .expect("cache id");
        assert!(
            cache
                .get_with_suite("m", "ollama", SuiteTier::Policy, false, Some(4096))
                .is_some()
        );
        assert!(
            cache
                .get_with_suite_tools("m", "ollama", SuiteTier::Policy, false, Some(4096), None)
                .is_some()
        );

        let envelope = CapabilityProfile::unprobed("m", "ollama").host_policy_envelope_with(
            HostPolicyMeta::for_suite(true, false, SuiteTier::Policy, Some(4096)),
        );
        assert_eq!(envelope["toolSchema"], "builtin");
    }

    #[test]
    fn encode_loss_lines_do_not_change_the_cache_key() {
        let mut empty = CapabilityProfile::unprobed("m", "ollama");
        empty.tool_calling.score = 1.0;
        let mut lined = CapabilityProfile::unprobed("m", "ollama");
        lined.tool_calling.score = 1.0;
        lined.tool_calling.encode_loss = vec!["dropped-cache-field".to_string()];
        let mut cache = ProbeCache::default();
        cache.put(empty).expect("put empty");
        cache.put(lined).expect("put lines");
        assert_eq!(cache.profiles.len(), 1);
        let stored = cache.get("m", "ollama").expect("stored");
        assert_eq!(stored.tool_calling.score, 1.0);
        assert_eq!(
            stored.tool_calling.encode_loss,
            vec!["dropped-cache-field".to_string()]
        );
    }

    #[test]
    fn custom_tools_change_the_cache_key() {
        let list = vec![sample_tool("alpha")];
        let other = vec![sample_tool("beta")];
        let plain = ProbeCache::cache_key_with_suite(
            "m",
            "p",
            "unset",
            PROBE_SUITE_VERSION,
            SuiteTier::Policy,
            false,
            Some(4096),
        );
        let custom = ProbeCache::cache_key_with_suite_tools(
            "m",
            "p",
            "unset",
            PROBE_SUITE_VERSION,
            SuiteTier::Policy,
            false,
            Some(4096),
            Some(&list),
        );
        let custom_other = ProbeCache::cache_key_with_suite_tools(
            "m",
            "p",
            "unset",
            PROBE_SUITE_VERSION,
            SuiteTier::Policy,
            false,
            Some(4096),
            Some(&other),
        );
        let rows = digest_rows(&list);
        let hex = tools_digest_hex(&rows);
        assert_ne!(custom, plain);
        assert_ne!(custom, custom_other);
        assert_eq!(custom, format!("{plain}|tools{hex}"));
        assert!(custom.contains("|policy|novision|ctx4096|tools"));
        assert_eq!(key_suite(&custom), SuiteTier::Policy);
        assert_eq!(key_advertised(&custom), Some(4096));
        assert_eq!(
            strip_tools_suffix(&custom).rsplit('|').nth(2),
            Some("policy")
        );

        let mut cache = ProbeCache::default();
        cache
            .put_with_suite_tools(
                CapabilityProfile::unprobed("m", "p"),
                SuiteTier::Policy,
                false,
                Some(4096),
                Some(&list),
            )
            .expect("cache id");
        assert!(
            cache
                .get_with_suite_tools("m", "p", SuiteTier::Policy, false, Some(4096), Some(&list))
                .is_some()
        );
        assert!(
            cache
                .get_with_suite("m", "p", SuiteTier::Policy, false, Some(4096))
                .is_none()
        );
        assert!(
            cache
                .get_with_suite_tools("m", "p", SuiteTier::Policy, false, Some(4096), Some(&other))
                .is_none()
        );
        assert!(cache.find_profile("m", "p").is_none());
        assert!(
            cache
                .find_profile_unspecified_catalog_suite("m", "p", SuiteTier::Policy)
                .is_none()
        );
        assert!(
            cache
                .find_profile_with_cost_and_advertised("m", "p", Some(4096))
                .is_none()
        );

        let envelope = CapabilityProfile::unprobed("m", "p").host_policy_envelope_with(
            HostPolicyMeta::for_suite(true, false, SuiteTier::Policy, Some(4096))
                .with_tool_digest(tools_digest(&rows)),
        );
        assert_eq!(envelope["toolSchema"], hex);
    }

    #[test]
    fn put_with_suite_tools_rejects_model_control_character() {
        let mut cache = ProbeCache::default();
        let list = vec![sample_tool("alpha")];
        let err = cache
            .put_with_suite_tools(
                CapabilityProfile::unprobed("llama\n3", "ollama"),
                SuiteTier::Policy,
                false,
                None,
                Some(&list),
            )
            .expect_err("newline");
        assert!(
            err.to_string()
                .contains("model must not contain a control character"),
            "{err}"
        );
        assert!(
            cache.profiles.is_empty(),
            "rejected tools row must not be stored"
        );
    }
}
