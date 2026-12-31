//! Probe orchestrator.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use tokio::sync::Semaphore;
use tracing::warn;

use crate::cache::ProbeCache;
use crate::client::{ProbeClient, ProbePromptCache, ProbeTool};
use crate::error::ProbeError;
use crate::probes;
use crate::types::{
    CapabilityLevel, CapabilityProfile, HostPolicyMeta, NO_TOOLS_DETAILS, ProbeResult, SuiteTier,
    TOOL_PROBE_NAMES,
};

/// Default concurrency for paid providers (effectively unlimited).
pub const PAID_CONCURRENCY: usize = 64;

/// Concurrency limit for free-tier models to avoid rate limit exhaustion.
pub const FREE_CONCURRENCY: usize = 3;

const VISION_SKIP_NOT_REQUESTED: &str = "Skipped: vision not requested";
const VISION_SKIP_FLAG: &str = "Skipped: --no-vision";
const XML_INFERRED: &str =
    "Inferred Strong because native tool calling is Strong; XML fallback unused";
const PROMOTED_SKIP: &str = "Skipped: policy suite (use --suite=full or --suite=all)";
const DIAGNOSTIC_SKIP: &str = "Skipped: diagnostic suite (use --suite=all)";
const ONE_SHOT_SKIP: &str = "Skipped: one_shot_tool_plan is not a host-policy signal";

#[derive(Clone)]
struct StoredRateLimit {
    retry_after: Option<u64>,
    message: String,
}

type RateStop = Arc<Mutex<Option<StoredRateLimit>>>;

/// Planner order for this suite, not join completion order.
///
/// `vision` is the caller's decision.
pub fn planned_probe_names(suite: SuiteTier, vision: bool) -> Vec<&'static str> {
    let mut names = vec![
        "tool_calling",
        "json_output",
        "instruction_following",
        "search_replace",
        "unified_diff",
        "complex_tool_calling",
        "nested_arguments",
        "tool_selection",
        "tool_restraint",
        "streaming_tool_calls",
        "parallel_tool_scale",
        "context_faithfulness",
    ];
    if suite.run_promoted_expensive() {
        names.push("multi_turn_task_sequencing");
    }
    if suite.run_diagnostics() {
        names.extend([
            "code_syntax",
            "max_tokens_compliance",
            "system_message_adherence",
            "token_efficiency",
            "multi_turn_memory",
        ]);
    }
    if vision {
        names.push("vision");
    }
    names
}

/// Outcome of a probe suite run, including whether the profile is cacheable.
#[derive(Debug, Clone)]
pub struct ProbeRun {
    /// Assembled capability profile (session-local even when uncacheable).
    pub profile: CapabilityProfile,
    /// False when a required probe is not a completed cacheable result.
    /// That includes a transient error and a scored `Probe failed:` row.
    /// Callers must not persist this profile for 30 days.
    pub cacheable: bool,
    /// Whether this run skipped the expensive suite (`--cheap` / policy).
    pub skip_expensive: bool,
    /// Suite tier that produced this run.
    pub suite: SuiteTier,
    /// Whether this run requested the vision probe (`--vision`).
    pub vision: bool,
    /// Catalog advertised context prior for this run, if any.
    pub advertised_context_tokens: Option<u32>,
    /// Caller tool list for `tool_selection`, `tool_restraint`, and
    /// `parallel_tool_scale`. `None` keeps the builtin probe tools.
    pub tools: Option<Vec<ProbeTool>>,
}

impl ProbeRun {
    /// Host-policy JSON using this run's cacheable / cheap / advertised knobs.
    pub fn host_policy_envelope(&self) -> serde_json::Value {
        let mut meta = HostPolicyMeta::for_suite(
            self.cacheable,
            false,
            self.suite,
            self.advertised_context_tokens,
        );
        if let Some(tools) = &self.tools {
            meta = meta.with_tool_digest(crate::tool_digest::probe_tools_digest(tools));
        }
        self.profile.host_policy_envelope_with(meta)
    }

    /// Persist the profile when [`Self::cacheable`] is true.
    ///
    /// Returns `Ok(true)` when the 30-day cache was written, `Ok(false)`
    /// when persist was skipped because the run is not cacheable.
    /// A control character in the model id or provider is
    /// [`ProbeError::Internal`] and the cache file is left untouched.
    pub fn persist(&self, cache: &mut ProbeCache, path: &Path) -> Result<bool, ProbeError> {
        if !self.cacheable {
            warn!("skipping probe cache persist: transient probe error");
            return Ok(false);
        }
        cache.put_with_suite_tools(
            self.profile.clone(),
            self.suite,
            self.vision,
            self.advertised_context_tokens,
            self.tools.as_deref(),
        )?;
        cache.save(path)?;
        Ok(true)
    }
}

/// Orchestrates running capability probes against an LLM.
pub struct ProbeRunner<C: ProbeClient> {
    client: C,
    concurrency: usize,
    suite: SuiteTier,
    last_run: Mutex<Option<ProbeRun>>,
    tools: Option<Vec<ProbeTool>>,
    prompt_cache: Option<ProbePromptCache>,
}

impl<C: ProbeClient> ProbeRunner<C> {
    /// Full suite and paid concurrency (64).
    ///
    /// `.suite()` changes the suite only. `.throttled()` changes
    /// concurrency only. `.cheap()` and `.full()` set both.
    ///
    /// ```
    /// use canact::{MockLlm, ProbeRunner};
    ///
    /// let _runner = ProbeRunner::new(MockLlm::new("m", "ollama"));
    /// ```
    pub fn new(client: C) -> Self {
        Self {
            client,
            concurrency: PAID_CONCURRENCY,
            suite: SuiteTier::Full,
            last_run: Mutex::new(None),
            tools: None,
            prompt_cache: None,
        }
    }

    /// Policy suite and free concurrency (3).
    ///
    /// ```
    /// use canact::{MockLlm, ProbeRunner};
    ///
    /// let _runner = ProbeRunner::new_throttled(MockLlm::new("m", "ollama"));
    /// ```
    pub fn new_throttled(client: C) -> Self {
        Self {
            client,
            concurrency: FREE_CONCURRENCY,
            suite: SuiteTier::Policy,
            last_run: Mutex::new(None),
            tools: None,
            prompt_cache: None,
        }
    }

    /// Builder alias of [`Self::new_throttled`] knobs (`--cheap` / policy).
    pub fn cheap(self) -> Self {
        Self {
            client: self.client,
            concurrency: FREE_CONCURRENCY,
            suite: SuiteTier::Policy,
            last_run: self.last_run,
            tools: self.tools,
            prompt_cache: self.prompt_cache,
        }
    }

    /// Builder alias of [`Self::new`] knobs (`--full`).
    pub fn full(self) -> Self {
        Self {
            client: self.client,
            concurrency: PAID_CONCURRENCY,
            suite: SuiteTier::Full,
            last_run: self.last_run,
            tools: self.tools,
            prompt_cache: self.prompt_cache,
        }
    }

    /// Set the suite tier. Does not change concurrency.
    pub fn suite(self, suite: SuiteTier) -> Self {
        Self {
            client: self.client,
            concurrency: self.concurrency,
            suite,
            last_run: self.last_run,
            tools: self.tools,
            prompt_cache: self.prompt_cache,
        }
    }

    /// Cap in-flight probes. `0` stays `1` so the semaphore cannot deadlock.
    ///
    /// Test-only. There is no CLI flag. `cfg(test)` keeps it out of the
    /// integration-test build, where this crate is not `cfg(test)`.
    #[cfg(test)]
    fn with_concurrency(self, n: usize) -> Self {
        Self {
            client: self.client,
            concurrency: n.max(1),
            suite: self.suite,
            last_run: self.last_run,
            tools: self.tools,
            prompt_cache: self.prompt_cache,
        }
    }

    /// Throttle concurrency for local or free-tier hosts.
    pub fn throttled(self) -> Self {
        Self {
            client: self.client,
            concurrency: FREE_CONCURRENCY,
            suite: self.suite,
            last_run: self.last_run,
            tools: self.tools,
            prompt_cache: self.prompt_cache,
        }
    }

    /// Use this caller tool list for `tool_selection`, `tool_restraint`,
    /// and `parallel_tool_scale`.
    pub fn with_tools(self, tools: Vec<ProbeTool>) -> Self {
        Self {
            client: self.client,
            concurrency: self.concurrency,
            suite: self.suite,
            last_run: self.last_run,
            tools: Some(tools),
            prompt_cache: self.prompt_cache,
        }
    }

    /// Copy `cache` onto every `ProbeRequest` this suite builds.
    ///
    /// Default is unset (`None`), which leaves provider prompt cache off.
    /// This does not set `ProbeMessage.cache_breakpoint`.
    pub fn prompt_cache(self, cache: ProbePromptCache) -> Self {
        Self {
            client: self.client,
            concurrency: self.concurrency,
            suite: self.suite,
            last_run: self.last_run,
            tools: self.tools,
            prompt_cache: Some(cache),
        }
    }

    /// Persist the last run when it was cacheable.
    ///
    /// Returns `Ok(false)` when there is no last run or it was not cacheable.
    /// Transient results must not be written.
    pub fn persist(&self, cache: &mut ProbeCache, path: &Path) -> Result<bool, ProbeError> {
        let guard = self
            .last_run
            .lock()
            .map_err(|_| ProbeError::Internal("probe runner lock poisoned".into()))?;
        match guard.as_ref() {
            Some(run) => run.persist(cache, path),
            None => Ok(false),
        }
    }

    /// Run all probes and return a [`CapabilityProfile`].
    ///
    /// `Err` on auth, not-found, unreachable, and rate limit. Other probe
    /// errors still synthesize.
    pub async fn run(&self) -> Result<CapabilityProfile, ProbeError> {
        Ok(self.run_detailed().await?.profile)
    }

    /// Run all probes and report whether the profile is safe to cache.
    pub async fn run_detailed(&self) -> Result<ProbeRun, ProbeError> {
        crate::cache::validate_probe_identity(self.client.model_id(), self.client.provider())?;
        let opts = probes::ProbeCallOpts {
            cache: self.prompt_cache.as_ref(),
        };
        let sem = Arc::new(Semaphore::new(self.concurrency));
        let stop = Arc::new(Mutex::new(None));

        let tool_fut = Self::gated(
            &sem,
            &stop,
            probes::probe_tool_calling_opts(&self.client, opts),
        );
        let json_fut = Self::gated(
            &sem,
            &stop,
            probes::probe_json_output_opts(&self.client, opts),
        );
        let instr_fut = Self::gated(
            &sem,
            &stop,
            probes::probe_instruction_following_opts(&self.client, opts),
        );
        let sr_fut = Self::gated(
            &sem,
            &stop,
            probes::probe_search_replace_opts(&self.client, opts),
        );
        let diff_fut = Self::gated(
            &sem,
            &stop,
            probes::probe_unified_diff_opts(&self.client, opts),
        );
        let complex_fut = Self::gated(
            &sem,
            &stop,
            probes::probe_complex_tool_calling_opts(&self.client, opts),
        );
        let nested_fut = Self::gated(
            &sem,
            &stop,
            probes::probe_nested_arguments_opts(&self.client, opts),
        );
        let caller_tools = self.tools.as_deref();
        let tool_sel_fut = Self::gated(
            &sem,
            &stop,
            run_tool_selection(&self.client, caller_tools, opts),
        );
        let tool_restraint_fut = Self::gated(
            &sem,
            &stop,
            run_tool_restraint(&self.client, caller_tools, opts),
        );
        let streaming_fut = Self::gated(
            &sem,
            &stop,
            probes::probe_streaming_tool_calls_opts(&self.client, opts),
        );
        let code_syntax_fut = Self::gated_or_skip_named(
            !self.suite.run_diagnostics(),
            &sem,
            &stop,
            "code_syntax",
            DIAGNOSTIC_SKIP,
            probes::probe_code_syntax_opts(&self.client, opts),
        );
        let max_tok_fut = Self::gated_or_skip_named(
            !self.suite.run_diagnostics(),
            &sem,
            &stop,
            "max_tokens_compliance",
            DIAGNOSTIC_SKIP,
            probes::probe_max_tokens_compliance_opts(&self.client, opts),
        );
        let sys_msg_fut = Self::gated_or_skip_named(
            !self.suite.run_diagnostics(),
            &sem,
            &stop,
            "system_message_adherence",
            DIAGNOSTIC_SKIP,
            probes::probe_system_message_adherence_opts(&self.client, opts),
        );
        let efficiency_fut = Self::gated_or_skip_named(
            !self.suite.run_diagnostics(),
            &sem,
            &stop,
            "token_efficiency",
            DIAGNOSTIC_SKIP,
            probes::probe_token_efficiency_opts(&self.client, opts),
        );
        let par_scale_fut = Self::gated(
            &sem,
            &stop,
            run_parallel_tool_scale(&self.client, caller_tools, opts),
        );
        let vision_flag = self.client.catalog().supports_vision;
        let vision_enabled = vision_flag == Some(true);
        let vision_fut = async {
            match vision_flag {
                Some(true) => {
                    Self::gated(&sem, &stop, probes::probe_vision_opts(&self.client, opts)).await
                }
                Some(false) => Ok(vision_skip(VISION_SKIP_FLAG)),
                None => Ok(vision_skip(VISION_SKIP_NOT_REQUESTED)),
            }
        };

        let (
            tool_result,
            json_result,
            instr_result,
            sr_result,
            diff_result,
            complex_result,
            nested_result,
            tool_sel_result,
            tool_restraint_result,
            streaming_tc_result,
            code_syntax_result,
            max_tok_result,
            sys_msg_result,
            efficiency_result,
            par_scale_result,
            vision_result,
        ) = tokio::join!(
            tool_fut,
            json_fut,
            instr_fut,
            sr_fut,
            diff_fut,
            complex_fut,
            nested_fut,
            tool_sel_fut,
            tool_restraint_fut,
            streaming_fut,
            code_syntax_fut,
            max_tok_fut,
            sys_msg_fut,
            efficiency_fut,
            par_scale_fut,
            vision_fut,
        );

        let mut wave_a = reject_suite_aborts(vec![
            tool_result,
            json_result,
            instr_result,
            sr_result,
            diff_result,
            complex_result,
            nested_result,
            tool_sel_result,
            tool_restraint_result,
            streaming_tc_result,
            code_syntax_result,
            max_tok_result,
            sys_msg_result,
            efficiency_result,
            par_scale_result,
            vision_result,
        ])?
        .into_iter();
        let mut cacheable = true;
        let tool_calling = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("tool_calling"))?,
            "tool_calling",
        )?;
        let json_output = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("json_output"))?,
            "json_output",
        )?;
        let instruction_following = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("instruction_following"))?,
            "instruction_following",
        )?;
        let search_replace = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("search_replace"))?,
            "search_replace",
        )?;
        let unified_diff = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("unified_diff"))?,
            "unified_diff",
        )?;
        let complex_tool_calling = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("complex_tool_calling"))?,
            "complex_tool_calling",
        )?;
        let nested_arguments = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("nested_arguments"))?,
            "nested_arguments",
        )?;
        let tool_selection = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("tool_selection"))?,
            "tool_selection",
        )?;
        let tool_restraint = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("tool_restraint"))?,
            "tool_restraint",
        )?;
        let streaming_tool_calls = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("streaming_tool_calls"))?,
            "streaming_tool_calls",
        )?;
        let code_syntax = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("code_syntax"))?,
            "code_syntax",
        )?;
        let max_tokens_compliance = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("max_tokens_compliance"))?,
            "max_tokens_compliance",
        )?;
        let system_message_adherence = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("system_message_adherence"))?,
            "system_message_adherence",
        )?;
        let token_efficiency = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("token_efficiency"))?,
            "token_efficiency",
        )?;
        let parallel_tool_scale = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("parallel_tool_scale"))?,
            "parallel_tool_scale",
        )?;
        let vision = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_a.next().expect("vision"))?,
            "vision",
        )?;

        let skip_promoted = !self.suite.run_promoted_expensive();
        let skip_diag = !self.suite.run_diagnostics();
        let (plan_r, seq_r, mem_r) = tokio::join!(
            async { Ok(named_skip("one_shot_tool_plan", ONE_SHOT_SKIP)) },
            Self::gated_or_skip_named(
                skip_promoted,
                &sem,
                &stop,
                "multi_turn_task_sequencing",
                PROMOTED_SKIP,
                probes::probe_multi_turn_task_sequencing_opts(&self.client, opts),
            ),
            Self::gated_or_skip_named(
                skip_diag,
                &sem,
                &stop,
                "multi_turn_memory",
                DIAGNOSTIC_SKIP,
                probes::probe_multi_turn_memory_opts(&self.client, opts),
            ),
        );
        let mut wave_b = reject_suite_aborts(vec![plan_r, seq_r, mem_r])?.into_iter();
        let one_shot_tool_plan = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_b.next().expect("one_shot_tool_plan"))?,
            "one_shot_tool_plan",
        )?;
        let multi_turn_task_sequencing = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_b.next().expect("multi_turn_task_sequencing"))?,
            "multi_turn_task_sequencing",
        )?;
        let multi_turn_memory = take_probe(
            &mut cacheable,
            reject_rate_limit(wave_b.next().expect("multi_turn_memory"))?,
            "multi_turn_memory",
        )?;

        let mut ladder = {
            let _permit = sem
                .acquire()
                .await
                .map_err(|_| ProbeError::Internal("probe semaphore closed unexpectedly".into()))?;
            probes::probe_effective_context_tokens_opts(
                &self.client,
                self.suite.skip_expensive(),
                opts,
            )
            .await
        };
        let context_faithfulness;
        let ladder_tokens = take_ladder(&mut cacheable, {
            ladder.error = reject_rate_limit(std::mem::replace(&mut ladder.error, Ok(())))?;
            context_faithfulness = probes::faithfulness_from_ladder(&ladder);
            ladder
        })?;
        // Cheap / auto-cheap stops after 4k. That pass is not a finished
        // 4k/8k/16k climb, so do not publish it as effectiveContextTokens.
        let effective_context_tokens = if self.suite.skip_expensive() {
            None
        } else {
            ladder_tokens
        };
        let probed_context_floor = ladder_tokens;

        let max_output_result = {
            let _permit = sem
                .acquire()
                .await
                .map_err(|_| ProbeError::Internal("probe semaphore closed unexpectedly".into()))?;
            probes::probe_max_output_tokens_opts(&self.client, opts).await
        };
        let max_output_tokens =
            take_max_output(&mut cacheable, reject_rate_limit(max_output_result)?)?;

        let xml_tool_calling = if tool_calling.level == CapabilityLevel::Strong {
            ProbeResult {
                name: "xml_tool_calling".to_string(),
                score: 1.0,
                max_score: 1.0,
                level: CapabilityLevel::Strong,
                details: XML_INFERRED.to_string(),

                encode_loss: Vec::new(),
            }
        } else {
            let xml_result = Self::gated(
                &sem,
                &stop,
                probes::probe_xml_tool_calling_opts(&self.client, opts),
            )
            .await;
            take_probe(
                &mut cacheable,
                reject_rate_limit(xml_result)?,
                "xml_tool_calling",
            )?
        };

        let run = ProbeRun {
            profile: CapabilityProfile {
                model_id: self.client.model_id().to_string(),
                provider: self.client.provider().to_string(),
                tool_calling,
                json_output,
                instruction_following,
                search_replace,
                unified_diff,
                complex_tool_calling,
                nested_arguments,
                vision,
                tool_selection,
                tool_restraint,
                xml_tool_calling,
                streaming_tool_calls,
                one_shot_tool_plan,
                multi_turn_task_sequencing,
                context_faithfulness,
                code_syntax,
                max_tokens_compliance,
                multi_turn_memory,
                system_message_adherence,
                token_efficiency,
                parallel_tool_scale,
                probed_at: unix_now(),
                effective_context_tokens,
                probed_context_floor,
                max_output_tokens,
            },
            cacheable,
            skip_expensive: self.suite.skip_expensive(),
            suite: self.suite,
            vision: vision_enabled,
            advertised_context_tokens: self.client.catalog().advertised_context_tokens,
            tools: self.tools.clone(),
        };

        {
            let mut guard = self
                .last_run
                .lock()
                .map_err(|_| ProbeError::Internal("probe runner lock poisoned".into()))?;
            *guard = Some(run.clone());
        }

        Ok(run)
    }

    async fn gated<F>(
        sem: &Arc<Semaphore>,
        stop: &RateStop,
        fut: F,
    ) -> Result<ProbeResult, ProbeError>
    where
        F: std::future::Future<Output = Result<ProbeResult, ProbeError>>,
    {
        let _permit = sem
            .acquire()
            .await
            .map_err(|_| ProbeError::Internal("probe semaphore closed unexpectedly".into()))?;
        // A queued permit must not start another model call after a rate
        // limit. Dropping `fut` without polling it does not call chat.
        if let Some(err) = stored_rate_limit(stop) {
            return Err(err);
        }
        let result = fut.await;
        if let Err(ProbeError::RateLimit {
            retry_after,
            message,
        }) = &result
        {
            remember_rate_limit(stop, *retry_after, message);
        }
        result
    }

    async fn gated_or_skip_named<F>(
        skip: bool,
        sem: &Arc<Semaphore>,
        stop: &RateStop,
        name: &'static str,
        details: &'static str,
        fut: F,
    ) -> Result<ProbeResult, ProbeError>
    where
        F: std::future::Future<Output = Result<ProbeResult, ProbeError>>,
    {
        if skip {
            Ok(named_skip(name, details))
        } else {
            Self::gated(sem, stop, fut).await
        }
    }
}

async fn run_tool_restraint<C: ProbeClient>(
    client: &C,
    tools: Option<&[ProbeTool]>,
    opts: probes::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
    match tools {
        None => probes::probe_tool_restraint_opts(client, opts).await,
        Some(list) => probes::probe_tool_restraint_with_opts(client, Some(list), opts).await,
    }
}

async fn run_tool_selection<C: ProbeClient>(
    client: &C,
    tools: Option<&[ProbeTool]>,
    opts: probes::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
    match tools {
        None => probes::probe_tool_selection_opts(client, opts).await,
        Some(list) => probes::probe_tool_selection_with_opts(client, Some(list), opts).await,
    }
}

async fn run_parallel_tool_scale<C: ProbeClient>(
    client: &C,
    tools: Option<&[ProbeTool]>,
    opts: probes::ProbeCallOpts<'_>,
) -> Result<ProbeResult, ProbeError> {
    match tools {
        None => probes::probe_parallel_tool_scale_opts(client, opts).await,
        Some(list) => probes::probe_parallel_tool_scale_with_opts(client, Some(list), opts).await,
    }
}

fn lock_rate_stop(stop: &RateStop) -> std::sync::MutexGuard<'_, Option<StoredRateLimit>> {
    stop.lock().unwrap_or_else(|poison| poison.into_inner())
}

fn remember_rate_limit(stop: &RateStop, retry_after: Option<u64>, message: &str) {
    let mut guard = lock_rate_stop(stop);
    if guard.is_some() {
        return;
    }
    warn!(
        phase = "wave",
        retry_after, "probe rate limit; later calls will not start"
    );
    *guard = Some(StoredRateLimit {
        retry_after,
        message: message.to_owned(),
    });
}

fn stored_rate_limit(stop: &RateStop) -> Option<ProbeError> {
    lock_rate_stop(stop)
        .as_ref()
        .map(|stored| ProbeError::RateLimit {
            retry_after: stored.retry_after,
            message: stored.message.clone(),
        })
}

fn reject_suite_aborts(
    results: Vec<Result<ProbeResult, ProbeError>>,
) -> Result<Vec<Result<ProbeResult, ProbeError>>, ProbeError> {
    if let Some(index) = results
        .iter()
        .position(|result| matches!(result, Err(err) if is_hard_suite_abort(err)))
    {
        return Err(take_result_err(results, index));
    }
    if let Some(index) = results
        .iter()
        .position(|result| matches!(result, Err(ProbeError::RateLimit { .. })))
    {
        return Err(take_result_err(results, index));
    }
    Ok(results)
}

fn is_hard_suite_abort(err: &ProbeError) -> bool {
    matches!(err, ProbeError::Auth(_) | ProbeError::NotFound(_)) || is_unreachable_host(err)
}

fn take_result_err(mut results: Vec<Result<ProbeResult, ProbeError>>, index: usize) -> ProbeError {
    match results.swap_remove(index) {
        Err(err) => err,
        Ok(_) => ProbeError::Internal("suite abort index was not an error".into()),
    }
}

/// `RateLimit` ends the suite before a later probe. Other errors are
/// still scored. This does not sleep or log the vendor text.
fn reject_rate_limit<T>(
    result: Result<T, ProbeError>,
) -> Result<Result<T, ProbeError>, ProbeError> {
    match result {
        Err(err @ ProbeError::RateLimit { .. }) => Err(err),
        other => Ok(other),
    }
}

fn take_probe(
    cacheable: &mut bool,
    result: Result<ProbeResult, ProbeError>,
    name: &str,
) -> Result<ProbeResult, ProbeError> {
    let (probe, ok_to_cache) = resolve_probe(result, name)?;
    *cacheable &= ok_to_cache;
    Ok(probe)
}

fn take_max_output(
    cacheable: &mut bool,
    result: Result<Option<u32>, ProbeError>,
) -> Result<Option<u32>, ProbeError> {
    match result {
        Ok(n) => Ok(n),
        Err(err @ ProbeError::Auth(_)) | Err(err @ ProbeError::NotFound(_)) => Err(err),
        Err(err) if is_unreachable_host(&err) => Err(err),
        Err(err) => {
            let (_, ok_to_cache) = resolve_probe(Err(err), "max_output_tokens")?;
            *cacheable &= ok_to_cache;
            Ok(None)
        }
    }
}

fn take_ladder(
    cacheable: &mut bool,
    ladder: probes::ContextLadder,
) -> Result<Option<u32>, ProbeError> {
    match ladder.error {
        Ok(()) => Ok(ladder.tokens),
        Err(err) => {
            let blocks_window = matches!(
                err,
                ProbeError::Auth(_)
                    | ProbeError::NotFound(_)
                    | ProbeError::Unreachable(_)
                    | ProbeError::RateLimit { .. }
            );
            if !blocks_window && ProbeError::is_context_window_message(&err.to_string()) {
                return Ok(ladder.tokens);
            }
            let (_, ok_to_cache) = resolve_probe(Err(err), "effective_context_tokens")?;
            *cacheable &= ok_to_cache;
            Ok(ladder.tokens)
        }
    }
}

fn named_skip(name: &str, details: &str) -> ProbeResult {
    ProbeResult {
        name: name.to_string(),
        score: 0.5,
        max_score: 1.0,
        level: CapabilityLevel::Medium,
        details: details.to_string(),

        encode_loss: Vec::new(),
    }
}

fn vision_skip(details: &'static str) -> ProbeResult {
    ProbeResult {
        name: "vision".to_string(),
        score: 0.0,
        max_score: 1.0,
        level: CapabilityLevel::Weak,
        details: details.to_string(),

        encode_loss: Vec::new(),
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// True when the host never answered (TCP/DNS/connect), not a scored reply.
///
/// Matches [`ProbeError::Unreachable`] only. A `Transient` message that
/// still contains `failed to connect:` is scored Medium. Timeout and
/// reset stay scored. Do not scrape Display.
pub fn is_unreachable_host(err: &ProbeError) -> bool {
    err.is_connect()
}

fn no_multimodal_message(err: &str) -> bool {
    let t = err.to_ascii_lowercase();
    t.contains("does not support multimodal")
        || t.contains("does not support image")
        || t.contains("vision is not supported")
}

fn image_too_large_message(err: &str) -> bool {
    let t = err.to_ascii_lowercase();
    t.contains("image is too large") || t.contains("image too large")
}

const MALFORMED_TOOL_DETAILS: &str = "Model emitted a malformed tool call";

fn is_provider_safety_stop(err: &ProbeError) -> bool {
    match err {
        ProbeError::Transient(msg) => {
            msg == "provider safety stop" || msg.starts_with("provider safety stop:")
        }
        _ => false,
    }
}

/// Resolve a probe result and whether it is safe to write into the 30-day cache.
///
/// Auth, not-found, and unreachable hosts still abort from this function.
/// `RateLimit` is still a non-cacheable Medium `Probe failed:` row here,
/// so the ladder test can keep its floor. `run_detailed` does not start
/// a later call after that error and does not sleep on `retry_after`.
/// Definitive "does not support tools" on a tool-named probe is a
/// completed Weak and cacheable. Other errors store Medium with
/// `Probe failed:` details.
/// That prefix is unfinished and is omitted from overall. Transient
/// errors must not be persisted as a capability score.
pub fn resolve_probe(
    result: Result<ProbeResult, ProbeError>,
    name: &str,
) -> Result<(ProbeResult, bool), ProbeError> {
    match result {
        Ok(pr) => Ok((pr, true)),
        Err(err @ ProbeError::Auth(_)) | Err(err @ ProbeError::NotFound(_)) => Err(err),
        Err(err) if is_unreachable_host(&err) => Err(err),
        Err(err) => {
            let err_msg = err.to_string();
            let is_tool_probe = TOOL_PROBE_NAMES.contains(&name);
            // Refusal text is inside the safety-stop message. Do not let
            // that prose match "does not support tools" or "image too large"
            // and become a cached Weak card.
            let safety_stop = is_provider_safety_stop(&err);
            let tools_not_supported = !safety_stop && err_msg.contains("does not support tools");
            let vision_not_supported =
                !safety_stop && name == "vision" && no_multimodal_message(&err_msg);
            let image_too_large =
                !safety_stop && name == "vision" && image_too_large_message(&err_msg);
            let malformed_tool = !safety_stop
                && is_tool_probe
                && err_msg
                    .to_ascii_lowercase()
                    .contains("malformed_function_call");

            if image_too_large {
                warn!(probe = name, error = %err, "Image exceeds the model size limit");
                return Ok((
                    ProbeResult {
                        name: name.to_string(),
                        score: 0.0,
                        max_score: 1.0,
                        level: CapabilityLevel::Weak,
                        details: "Image exceeds the model size limit".to_string(),

                        encode_loss: Vec::new(),
                    },
                    true,
                ));
            }

            if malformed_tool {
                warn!(probe = name, error = %err, "Model emitted a malformed tool call");
                return Ok((
                    ProbeResult {
                        name: name.to_string(),
                        score: 0.0,
                        max_score: 1.0,
                        level: CapabilityLevel::Weak,
                        details: MALFORMED_TOOL_DETAILS.to_string(),

                        encode_loss: Vec::new(),
                    },
                    true,
                ));
            }

            if vision_not_supported {
                warn!(
                    probe = name,
                    error = %err,
                    "Model does not support multimodal, scoring as Weak"
                );
                return Ok((
                    ProbeResult {
                        name: name.to_string(),
                        score: 0.0,
                        max_score: 1.0,
                        level: CapabilityLevel::Weak,
                        details: "Model does not support multimodal requests".to_string(),

                        encode_loss: Vec::new(),
                    },
                    true,
                ));
            }

            if is_tool_probe && tools_not_supported {
                warn!(probe = name, error = %err, "Model does not support tools, scoring as Weak");
                Ok((
                    ProbeResult {
                        name: name.to_string(),
                        score: 0.0,
                        max_score: 1.0,
                        level: CapabilityLevel::Weak,
                        details: NO_TOOLS_DETAILS.to_owned(),

                        encode_loss: Vec::new(),
                    },
                    true,
                ))
            } else {
                warn!(probe = name, error = %err, "Probe failed, defaulting to Medium");
                Ok((
                    ProbeResult {
                        name: name.to_string(),
                        score: 0.5,
                        max_score: 1.0,
                        level: CapabilityLevel::Medium,
                        details: format!("Probe failed: {err}"),

                        encode_loss: Vec::new(),
                    },
                    false,
                ))
            }
        }
    }
}

#[cfg(test)]
mod planned_probe_names_tests {
    use super::planned_probe_names;
    use crate::types::SuiteTier;

    const POLICY: &[&str] = &[
        "tool_calling",
        "json_output",
        "instruction_following",
        "search_replace",
        "unified_diff",
        "complex_tool_calling",
        "nested_arguments",
        "tool_selection",
        "tool_restraint",
        "streaming_tool_calls",
        "parallel_tool_scale",
        "context_faithfulness",
    ];

    #[test]
    fn planned_probe_names_policy_matches_runner_order() {
        let names = planned_probe_names(SuiteTier::Policy, false);
        assert_eq!(names, POLICY);
        assert!(!names.contains(&"vision"));
        assert!(!names.contains(&"one_shot_tool_plan"));
        assert!(!names.contains(&"multi_turn_task_sequencing"));
        assert!(!names.contains(&"token_efficiency"));
    }

    #[test]
    fn planned_probe_names_policy_vision_includes_vision() {
        let names = planned_probe_names(SuiteTier::Policy, true);
        assert!(names.contains(&"vision"));
        assert_eq!(&names[..POLICY.len()], POLICY);
    }

    #[test]
    fn planned_probe_names_all_includes_diagnostics_not_one_shot() {
        let names = planned_probe_names(SuiteTier::All, false);
        assert!(names.contains(&"token_efficiency"));
        assert!(names.contains(&"system_message_adherence"));
        assert!(names.contains(&"code_syntax"));
        assert!(names.contains(&"max_tokens_compliance"));
        assert!(names.contains(&"multi_turn_memory"));
        assert!(names.contains(&"multi_turn_task_sequencing"));
        assert!(!names.contains(&"one_shot_tool_plan"));
        assert!(!names.contains(&"vision"));
        assert!(!names.contains(&"xml_tool_calling"));
    }
}

#[cfg(test)]
mod window_cache_tests {
    use super::take_ladder;
    use crate::error::ProbeError;
    use crate::probes::ContextLadder;

    #[test]
    fn window_rejection_keeps_floor_and_cache() {
        let mut cacheable = true;
        let ladder = ContextLadder {
            tokens: Some(4096),
            error: Err(ProbeError::Llm("context length exceeded".into())),
            recall_hits: 3,

            encode_loss: Vec::new(),
        };
        let floor = take_ladder(&mut cacheable, ladder).expect("floor");
        assert_eq!(floor, Some(4096));
        assert!(cacheable);
    }

    #[test]
    fn transient_ladder_error_clears_cache() {
        let mut cacheable = true;
        let ladder = ContextLadder {
            tokens: Some(4096),
            error: Err(ProbeError::Transient("timed out".into())),
            recall_hits: 3,

            encode_loss: Vec::new(),
        };
        let floor = take_ladder(&mut cacheable, ladder).expect("floor");
        assert_eq!(floor, Some(4096));
        assert!(!cacheable);
    }

    #[test]
    fn max_tokens_parameter_error_is_not_a_window_rejection() {
        let mut cacheable = true;
        let ladder = ContextLadder {
            tokens: Some(4096),
            error: Err(ProbeError::Llm(
                "Unsupported parameter: 'max_tokens'".into(),
            )),
            recall_hits: 3,

            encode_loss: Vec::new(),
        };
        let floor = take_ladder(&mut cacheable, ladder).expect("floor");
        assert_eq!(floor, Some(4096));
        assert!(!cacheable);
    }

    #[test]
    fn rate_limit_with_request_too_large_clears_cache() {
        let mut cacheable = true;
        let ladder = ContextLadder {
            tokens: Some(4096),
            error: Err(ProbeError::RateLimit {
                retry_after: Some(1),
                message: "Request too large for gpt-4o on tokens per min (TPM): Limit 10000, Requested 12000".into(),
            }),
            recall_hits: 3,

            encode_loss: Vec::new(),};
        let floor = take_ladder(&mut cacheable, ladder).expect("floor");
        assert_eq!(floor, Some(4096));
        assert!(!cacheable);
    }

    #[test]
    fn tpm_llm_copy_is_not_a_window_rejection() {
        let mut cacheable = true;
        let ladder = ContextLadder {
            tokens: Some(4096),
            error: Err(ProbeError::Llm(
                "Request too large for gpt-4o on tokens per min (TPM): Limit 10000, Requested 12000"
                    .into(),
            )),
            recall_hits: 3,

            encode_loss: Vec::new(),};
        let floor = take_ladder(&mut cacheable, ladder).expect("floor");
        assert_eq!(floor, Some(4096));
        assert!(!cacheable);
    }
}

#[cfg(test)]
mod safety_stop_cache_tests {
    use super::resolve_probe;
    use crate::error::ProbeError;
    use crate::types::CapabilityLevel;

    #[test]
    fn safety_stop_prose_is_not_a_cached_no_tools_score() {
        let err = ProbeError::Transient(
            "provider safety stop: this model does not support tools for that request".into(),
        );
        let (result, cacheable) = resolve_probe(Err(err), "tool_calling").expect("scored row");
        assert!(result.is_synthesized_error(), "{}", result.details);
        assert!(!cacheable);
        assert_ne!(result.details, "Model does not support tools");
    }

    #[test]
    fn safety_stop_prose_is_not_a_cached_image_limit() {
        let err =
            ProbeError::Transient("provider safety stop: the image is too large to accept".into());
        let (result, cacheable) = resolve_probe(Err(err), "vision").expect("scored row");
        assert!(result.is_synthesized_error(), "{}", result.details);
        assert!(!cacheable);
    }

    #[test]
    fn plain_no_tools_error_stays_a_cached_weak() {
        let err = ProbeError::Llm("model does not support tools".into());
        let (result, cacheable) = resolve_probe(Err(err), "tool_calling").expect("scored row");
        assert!(cacheable);
        assert_eq!(result.level, CapabilityLevel::Weak);
        assert_eq!(result.details, "Model does not support tools");
    }

    #[test]
    fn resolve_probe_non_tool_no_tools_phrase_is_not_cacheable() {
        let err = ProbeError::Llm("model does not support tools".into());
        let (result, cacheable) = resolve_probe(Err(err), "json_output").expect("scored row");
        assert_eq!(result.level, CapabilityLevel::Medium);
        assert!(
            result.details.starts_with("Probe failed:"),
            "{}",
            result.details
        );
        assert!(!cacheable);
    }
}

#[cfg(test)]
mod probe_runner_loss_tests {
    use std::future::Future;
    use std::sync::{Arc, Mutex};

    use futures::Stream;

    use crate::client::{
        CatalogPriors, ProbeClient, ProbeContent, ProbeContentPart, ProbeFinish, ProbeRequest,
        ProbeResponse, ProbeRole, ProbeStreamChunk, ProbeTool, ProbeToolCall,
    };
    use crate::error::ProbeError;
    use crate::types::{CapabilityProfile, DIMENSION_NAMES, SuiteTier};
    use crate::{MockLlm, ProbeCache, ProbePromptCache, ProbeRunner};

    use super::XML_INFERRED;

    const CHAT_LINE: &str = "dropped-cache-field";
    const STREAM_LINE: &str = "stream-dropped-cache-field";

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum CallKind {
        Chat,
        Stream,
    }

    #[derive(Clone)]
    struct Recorded {
        kind: CallKind,
        request: ProbeRequest,
    }

    struct SuiteInner {
        strong_tools: bool,
        chat_loss: Vec<String>,
        stream_loss: Option<Vec<String>>,
        catalog: CatalogPriors,
        requests: Mutex<Vec<Recorded>>,
    }

    #[derive(Clone)]
    struct SuiteClient {
        inner: Arc<SuiteInner>,
    }

    impl SuiteClient {
        fn new(
            strong_tools: bool,
            chat_loss: Vec<String>,
            stream_loss: Option<Vec<String>>,
            vision: Option<bool>,
        ) -> Self {
            Self {
                inner: Arc::new(SuiteInner {
                    strong_tools,
                    chat_loss,
                    stream_loss,
                    catalog: CatalogPriors {
                        supports_vision: vision,
                        ..CatalogPriors::default()
                    },
                    requests: Mutex::new(Vec::new()),
                }),
            }
        }

        fn recorded(&self) -> Vec<Recorded> {
            self.inner.requests.lock().expect("request lock").clone()
        }

        fn record(&self, kind: CallKind, req: &ProbeRequest) {
            self.inner
                .requests
                .lock()
                .expect("request lock")
                .push(Recorded {
                    kind,
                    request: req.clone(),
                });
        }

        fn chat_response(&self, req: &ProbeRequest) -> ProbeResponse {
            let encode_loss = self.inner.chat_loss.clone();
            if self.inner.strong_tools && !req.tools.is_empty() {
                ProbeResponse {
                    text: String::new(),
                    tool_calls: vec![ProbeToolCall {
                        id: "call_1".to_string(),
                        name: req.tools[0].name.clone(),
                        arguments: serde_json::json!({"path": "/tmp/test.txt"})
                            .as_object()
                            .expect("path")
                            .clone(),
                    }],
                    finish: ProbeFinish::ToolCalls,
                    usage: None,
                    encode_loss,
                }
            } else {
                ProbeResponse {
                    text: "ok".to_string(),
                    tool_calls: Vec::new(),
                    finish: ProbeFinish::Stop,
                    usage: None,
                    encode_loss,
                }
            }
        }

        fn stream_items(&self, req: &ProbeRequest) -> Vec<Result<ProbeStreamChunk, ProbeError>> {
            let mut items = Vec::new();
            if let Some(lines) = &self.inner.stream_loss {
                items.push(Ok(ProbeStreamChunk::EncodeLoss {
                    lines: lines.clone(),
                }));
            }
            if req.tools.is_empty() {
                items.push(Ok(ProbeStreamChunk::TextDelta {
                    text: "ok".to_string(),
                }));
            } else {
                items.push(Ok(ProbeStreamChunk::ToolCallStart {
                    id: "call_1".to_string(),
                    name: req.tools[0].name.clone(),
                    index: 0,
                }));
                items.push(Ok(ProbeStreamChunk::ToolCallArgDelta {
                    delta: "{}".to_string(),
                    index: 0,
                }));
                items.push(Ok(ProbeStreamChunk::ToolCallEnd));
            }
            items
        }
    }

    impl ProbeClient for SuiteClient {
        fn chat(
            &self,
            req: ProbeRequest,
        ) -> impl Future<Output = Result<ProbeResponse, ProbeError>> + Send {
            self.record(CallKind::Chat, &req);
            let response = self.chat_response(&req);
            async move { Ok(response) }
        }

        fn stream_chat(
            &self,
            req: ProbeRequest,
        ) -> impl Stream<Item = Result<ProbeStreamChunk, ProbeError>> + Send {
            self.record(CallKind::Stream, &req);
            futures::stream::iter(self.stream_items(&req))
        }

        fn model_id(&self) -> &str {
            "m"
        }

        fn provider(&self) -> &str {
            "ollama"
        }

        fn catalog(&self) -> CatalogPriors {
            self.inner.catalog.clone()
        }
    }

    fn chat_lines() -> Vec<String> {
        vec![CHAT_LINE.to_string()]
    }

    fn stream_lines() -> Vec<String> {
        vec![STREAM_LINE.to_string()]
    }

    fn repeated(times: usize) -> Vec<String> {
        vec![CHAT_LINE.to_string(); times]
    }

    fn message_text(req: &ProbeRequest) -> String {
        let mut out = String::new();
        for message in &req.messages {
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

    fn has_image(req: &ProbeRequest) -> bool {
        req.messages.iter().any(|message| match &message.content {
            ProbeContent::Parts(parts) => parts
                .iter()
                .any(|part| matches!(part, ProbeContentPart::ImageBase64 { .. })),
            ProbeContent::Text(_) => false,
        })
    }

    fn count_text(reqs: &[Recorded], marker: &str) -> usize {
        reqs.iter()
            .filter(|rec| message_text(&rec.request).contains(marker))
            .count()
    }

    fn assert_cache(reqs: &[Recorded], cache: Option<ProbePromptCache>) {
        assert!(!reqs.is_empty(), "suite sent no requests");
        for rec in reqs {
            assert_eq!(rec.request.cache, cache);
            assert!(rec.request.messages.iter().all(|msg| !msg.cache_breakpoint));
        }
    }

    fn assert_loss(profile: &CapabilityProfile, name: &str, lines: &[String]) {
        assert_eq!(
            &profile.dimension_result(name).expect(name).encode_loss,
            lines,
            "{name}"
        );
    }

    fn assert_same_scores(left: &CapabilityProfile, right: &CapabilityProfile) {
        for name in DIMENSION_NAMES {
            let a = left.dimension_result(name).expect(name);
            let b = right.dimension_result(name).expect(name);
            assert_eq!(a.score, b.score, "{name}");
            assert_eq!(a.max_score, b.max_score, "{name}");
            assert_eq!(a.level, b.level, "{name}");
            assert_eq!(a.details, b.details, "{name}");
        }
        assert_eq!(
            left.effective_context_tokens,
            right.effective_context_tokens
        );
        assert_eq!(left.probed_context_floor, right.probed_context_floor);
        assert_eq!(left.max_output_tokens, right.max_output_tokens);
    }

    fn assert_same_profile(left: &CapabilityProfile, right: &CapabilityProfile) {
        assert_same_scores(left, right);
        for name in DIMENSION_NAMES {
            assert_eq!(
                left.dimension_result(name).expect(name).encode_loss,
                right.dimension_result(name).expect(name).encode_loss,
                "{name}"
            );
        }
    }

    fn short_cache() -> ProbePromptCache {
        ProbePromptCache {
            short_retention: true,
        }
    }

    fn lookup_tool() -> Vec<ProbeTool> {
        vec![ProbeTool {
            name: "lookup_issue".to_string(),
            description: "Look up an issue".to_string(),
            parameters: serde_json::json!({"type": "object", "properties": {}}),
        }]
    }

    fn lookup_requests(reqs: &[Recorded]) -> Vec<&Recorded> {
        reqs.iter()
            .filter(|rec| {
                rec.request
                    .tools
                    .iter()
                    .any(|tool| tool.name == "lookup_issue")
            })
            .collect()
    }

    async fn run_suite(client: SuiteClient, suite: SuiteTier) -> CapabilityProfile {
        ProbeRunner::new(client)
            .suite(suite)
            .run()
            .await
            .expect("probe run")
    }

    #[tokio::test]
    async fn probe_runner_keeps_host_encode_loss() {
        let client = SuiteClient::new(true, chat_lines(), None, None);
        let profile = run_suite(client.clone(), SuiteTier::All).await;
        let all_reqs = client.recorded();
        let detailed = ProbeRunner::new(SuiteClient::new(true, chat_lines(), None, None))
            .suite(SuiteTier::All)
            .run_detailed()
            .await
            .expect("detailed");
        assert_same_profile(&profile, &detailed.profile);

        for name in [
            "tool_calling",
            "json_output",
            "instruction_following",
            "search_replace",
            "unified_diff",
            "complex_tool_calling",
            "nested_arguments",
            "tool_selection",
            "tool_restraint",
            "parallel_tool_scale",
            "code_syntax",
            "max_tokens_compliance",
            "system_message_adherence",
            "token_efficiency",
            "context_faithfulness",
        ] {
            assert_loss(&profile, name, &chat_lines());
        }
        let memory_n = count_text(&all_reqs, "ZEPHYR-4829");
        assert!(memory_n >= 1);
        assert_loss(&profile, "multi_turn_memory", &repeated(memory_n));
        let seq_n = count_text(&all_reqs, "You will receive tool results between turns");
        assert!(seq_n >= 1);
        assert_loss(&profile, "multi_turn_task_sequencing", &repeated(seq_n));
        assert_loss(&profile, "streaming_tool_calls", &[]);
        assert_loss(&profile, "xml_tool_calling", &[]);
        assert_eq!(profile.xml_tool_calling.details, XML_INFERRED);
        assert_loss(&profile, "one_shot_tool_plan", &[]);
        assert_loss(&profile, "vision", &[]);
        assert!(!profile.format_human_table(false).contains(CHAT_LINE));
        assert!(!profile.format_human_table(true).contains(CHAT_LINE));
        let envelope = detailed.host_policy_envelope();
        let lines = serde_json::json!(chat_lines());
        assert_eq!(envelope["probes"]["toolCalling"]["encodeLoss"], lines);
        assert_eq!(
            envelope["diagnostics"]["tokenEfficiency"]["encodeLoss"],
            lines
        );

        let empty = SuiteClient::new(true, Vec::new(), None, None);
        let empty_profile = run_suite(empty, SuiteTier::All).await;
        assert_same_scores(&profile, &empty_profile);

        let policy_at = all_reqs.len();
        let policy = run_suite(client.clone(), SuiteTier::Policy).await;
        let recorded = client.recorded();
        let policy_reqs = &recorded[policy_at..];
        for marker in [
            "ZEPHYR-4829",
            "You will receive tool results between turns",
            "What is 2+2?",
            "merge_sorted",
            "STATUS:ok",
            "List the numbers 1 through 200",
            "Call the appropriate tools in the right order",
            "Look at the image",
            "9847",
        ] {
            assert_eq!(count_text(policy_reqs, marker), 0, "{marker}");
        }
        assert!(count_text(policy_reqs, "What is the capital of France?") >= 1);
        for name in [
            "tool_calling",
            "json_output",
            "instruction_following",
            "search_replace",
            "unified_diff",
            "complex_tool_calling",
            "nested_arguments",
            "tool_selection",
            "tool_restraint",
            "parallel_tool_scale",
            "context_faithfulness",
        ] {
            assert_loss(&policy, name, &chat_lines());
        }
        for name in [
            "multi_turn_memory",
            "multi_turn_task_sequencing",
            "token_efficiency",
            "code_syntax",
            "system_message_adherence",
            "max_tokens_compliance",
            "one_shot_tool_plan",
            "vision",
            "streaming_tool_calls",
            "xml_tool_calling",
        ] {
            assert_loss(&policy, name, &[]);
        }
        assert_eq!(policy.xml_tool_calling.details, XML_INFERRED);
        assert_eq!(
            count_text(policy_reqs, "IMPORTANT CONTEXT LADDER MARKERS"),
            1
        );
        assert!(count_text(policy_reqs, "Analyze the word") >= 1);
        assert!(policy_reqs.iter().any(|rec| {
            message_text(&rec.request).contains("Reply with the single word ok.")
                && rec.request.max_tokens == Some(crate::OVERSIZE_MAX_TOKENS)
        }));
        assert!(policy_reqs.iter().any(|rec| rec.kind == CallKind::Stream));
    }

    #[tokio::test]
    async fn probe_runner_collects_stream_encode_loss() {
        let with_stream = SuiteClient::new(true, Vec::new(), Some(stream_lines()), None);
        let without = SuiteClient::new(true, Vec::new(), None, None);
        let profile = run_suite(with_stream, SuiteTier::Policy).await;
        let twin = run_suite(without, SuiteTier::Policy).await;
        assert_eq!(profile.streaming_tool_calls.encode_loss, stream_lines());
        assert!(profile.tool_calling.encode_loss.is_empty());
        assert_eq!(
            profile.streaming_tool_calls.score,
            twin.streaming_tool_calls.score
        );
        assert_eq!(
            profile.streaming_tool_calls.max_score,
            twin.streaming_tool_calls.max_score
        );
        assert_eq!(
            profile.streaming_tool_calls.level,
            twin.streaming_tool_calls.level
        );
        assert_eq!(
            profile.streaming_tool_calls.details,
            twin.streaming_tool_calls.details
        );
        assert!(!profile.streaming_tool_calls.details.contains(STREAM_LINE));
        assert!(!profile.format_human_table(false).contains(STREAM_LINE));
        assert!(!profile.format_human_table(true).contains(STREAM_LINE));
        assert!(
            profile
                .host_policy_envelope()
                .to_string()
                .contains(STREAM_LINE)
        );
    }

    #[tokio::test]
    async fn probe_runner_empty_encode_loss_stays_empty() {
        let client = SuiteClient::new(true, Vec::new(), None, None);
        let profile = run_suite(client, SuiteTier::All).await;
        for name in DIMENSION_NAMES {
            assert!(
                profile
                    .dimension_result(name)
                    .expect(name)
                    .encode_loss
                    .is_empty(),
                "{name}"
            );
        }
        assert!(!profile.format_human_table(false).contains("encode loss"));
        assert!(!profile.format_human_table(true).contains("encode loss"));
        assert!(
            !profile
                .host_policy_envelope()
                .to_string()
                .contains("encodeLoss")
        );
        let json = serde_json::to_string(&profile.tool_calling).expect("json");
        assert!(!json.contains("encodeLoss"), "{json}");
    }

    #[tokio::test]
    async fn probe_runner_default_leaves_cache_unset() {
        let all_client = SuiteClient::new(false, Vec::new(), None, None);
        let _all = run_suite(all_client.clone(), SuiteTier::All).await;
        assert_cache(&all_client.recorded(), None);

        let vision_client = SuiteClient::new(false, Vec::new(), None, Some(true));
        let _vision = run_suite(vision_client.clone(), SuiteTier::Policy).await;
        let vision_reqs = vision_client.recorded();
        assert_cache(&vision_reqs, None);
        let vision = vision_reqs
            .iter()
            .find(|rec| message_text(&rec.request).contains("Look at the image"))
            .expect("vision request");
        assert!(has_image(&vision.request));
        assert!(count_text(&vision_reqs, "To call a tool, emit an XML block") >= 1);

        let tools_client = SuiteClient::new(true, Vec::new(), None, None);
        let _tools = ProbeRunner::new(tools_client.clone())
            .suite(SuiteTier::Policy)
            .with_tools(lookup_tool())
            .run()
            .await
            .expect("caller tools");
        let recorded = tools_client.recorded();
        let lookups = lookup_requests(&recorded);
        assert!(lookups.len() >= 2, "{}", lookups.len());
        for rec in lookups {
            assert_eq!(rec.request.cache, None);
            assert!(rec.request.messages.iter().all(|msg| !msg.cache_breakpoint));
        }
        assert_caller_tool_offers(&recorded);
    }

    /// User text for probes that must send [`ProbeRunner::with_tools`].
    /// Builtin tool probes stay on their own offer.
    ///
    /// Restraint matches the whole question. JSON output contains the
    /// same sentence inside a longer prompt and must not count.
    const CALLER_TOOL_REQUESTS: &[&str] = &[
        "SINGLE BEST tool",
        "Read ALL FIVE of these files",
    ];

    fn assert_caller_tool_offers(recorded: &[Recorded]) {
        for marker in CALLER_TOOL_REQUESTS {
            let hits: Vec<_> = recorded
                .iter()
                .filter(|rec| message_text(&rec.request).contains(marker))
                .collect();
            assert!(!hits.is_empty(), "{marker}");
            for rec in hits {
                let names: Vec<_> = rec
                    .request
                    .tools
                    .iter()
                    .map(|tool| tool.name.as_str())
                    .collect();
                assert_eq!(names, ["lookup_issue"], "{marker} {names:?}");
            }
        }
        let restraint: Vec<_> = recorded
            .iter()
            .filter(|rec| message_text(&rec.request).trim() == "What is the capital of France?")
            .collect();
        assert_eq!(restraint.len(), 1, "restraint request");
        let names: Vec<_> = restraint[0]
            .request
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect();
        assert_eq!(names, ["lookup_issue"], "{names:?}");
        let builtins: Vec<_> = recorded
            .iter()
            .filter(|rec| {
                message_text(&rec.request)
                    .contains("Immediately call the read_file tool with path /tmp/test.txt")
            })
            .collect();
        assert!(!builtins.is_empty(), "builtin read_file prompt");
        for rec in builtins {
            let names: Vec<_> = rec
                .request
                .tools
                .iter()
                .map(|tool| tool.name.as_str())
                .collect();
            assert_eq!(names, ["read_file"], "{names:?}");
        }
    }

    #[tokio::test]
    async fn probe_runner_short_retention_sets_request_cache() {
        let cache = short_cache();
        let all_client = SuiteClient::new(false, Vec::new(), None, None);
        let _all = ProbeRunner::new(all_client.clone())
            .suite(SuiteTier::All)
            .prompt_cache(cache.clone())
            .run()
            .await
            .expect("all");
        let all_reqs = all_client.recorded();
        assert_cache(&all_reqs, Some(cache.clone()));
        for marker in [
            "IMPORTANT CONTEXT LADDER MARKERS",
            "Analyze the word",
            "What is 2+2?",
            "ZEPHYR-4829",
            "You will receive tool results between turns",
        ] {
            assert!(count_text(&all_reqs, marker) >= 1, "{marker}");
        }
        assert!(all_reqs.iter().any(|rec| rec.kind == CallKind::Stream));
        assert_eq!(
            count_text(&all_reqs, "Call the appropriate tools in the right order"),
            0
        );
        assert_eq!(count_text(&all_reqs, "9847"), 0);

        let vision_client = SuiteClient::new(false, Vec::new(), None, Some(true));
        let _vision = ProbeRunner::new(vision_client.clone())
            .prompt_cache(cache.clone())
            .suite(SuiteTier::Policy)
            .run()
            .await
            .expect("vision");
        let vision_reqs = vision_client.recorded();
        assert_cache(&vision_reqs, Some(cache.clone()));
        let vision = vision_reqs
            .iter()
            .find(|rec| message_text(&rec.request).contains("Look at the image"))
            .expect("vision request");
        assert!(has_image(&vision.request));
        assert!(
            vision
                .request
                .messages
                .iter()
                .all(|msg| !msg.cache_breakpoint)
        );
        assert!(count_text(&vision_reqs, "To call a tool, emit an XML block") >= 1);
        assert_eq!(
            count_text(
                &vision_reqs,
                "Call the appropriate tools in the right order"
            ),
            0
        );
        assert_eq!(count_text(&vision_reqs, "9847"), 0);

        let tools_client = SuiteClient::new(true, Vec::new(), None, None);
        let _tools = ProbeRunner::new(tools_client.clone())
            .suite(SuiteTier::Policy)
            .prompt_cache(cache.clone())
            .with_tools(lookup_tool())
            .run()
            .await
            .expect("caller tools");
        let recorded = tools_client.recorded();
        let lookups = lookup_requests(&recorded);
        assert!(lookups.len() >= 2, "{}", lookups.len());
        for rec in lookups {
            assert_eq!(rec.request.cache, Some(cache.clone()));
            assert!(rec.request.messages.iter().all(|msg| !msg.cache_breakpoint));
        }
    }

    /// Turn 3 of `probe_multi_turn_memory`. The distraction turn does not include it.
    const MEMORY_RECALL_PROMPT: &str = "What was the secret code I asked you to remember earlier?";

    struct ScoredLossClient;

    fn request_user_text(req: &ProbeRequest) -> String {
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

    impl ProbeClient for ScoredLossClient {
        fn chat(
            &self,
            req: ProbeRequest,
        ) -> impl Future<Output = Result<ProbeResponse, ProbeError>> + Send {
            let recall = request_user_text(&req).contains(MEMORY_RECALL_PROMPT);
            async move {
                if recall {
                    Err(ProbeError::Transient("timed out".into()))
                } else {
                    Ok(ProbeResponse {
                        text: "ok".to_string(),
                        tool_calls: Vec::new(),
                        finish: ProbeFinish::Stop,
                        usage: None,
                        encode_loss: vec!["dropped-chat-field".into()],
                    })
                }
            }
        }

        fn stream_chat(
            &self,
            _req: ProbeRequest,
        ) -> impl Stream<Item = Result<ProbeStreamChunk, ProbeError>> + Send {
            futures::stream::iter([
                Ok(ProbeStreamChunk::EncodeLoss {
                    lines: vec!["dropped-stream-field".into()],
                }),
                Err(ProbeError::Transient("timed out".into())),
            ])
        }

        fn model_id(&self) -> &str {
            "m"
        }

        fn provider(&self) -> &str {
            "ollama"
        }
    }

    fn assert_persist_skips(result: Result<bool, ProbeError>, path: &std::path::Path) {
        assert!(!result.expect("persist"));
        assert!(!path.exists(), "{}", path.display());
    }

    async fn assert_runner_aborts(err: ProbeError, same: fn(&ProbeError) -> bool) {
        let runner = ProbeRunner::new(MockLlm::new("m", "ollama").with_error(err));
        let run_err = runner.run().await.expect_err("run aborts");
        assert!(same(&run_err), "{run_err:?}");
        let detailed_err = runner.run_detailed().await.expect_err("detailed aborts");
        assert!(same(&detailed_err), "{detailed_err:?}");
        let dir = tempfile::tempdir().expect("temp");
        let path = dir.path().join("profile.json");
        assert_persist_skips(runner.persist(&mut ProbeCache::default(), &path), &path);
    }

    fn is_auth(err: &ProbeError) -> bool {
        matches!(err, ProbeError::Auth(msg) if msg == "no")
    }

    fn is_not_found(err: &ProbeError) -> bool {
        matches!(err, ProbeError::NotFound(msg) if msg == "missing")
    }

    fn is_unreachable(err: &ProbeError) -> bool {
        super::is_unreachable_host(err)
            && matches!(err, ProbeError::Unreachable(msg) if msg == "connection refused")
    }

    #[tokio::test]
    async fn probe_runner_scored_error_drops_encode_loss() {
        // Full skips diagnostics, so memory never reaches the scored-error arm.
        let run = ProbeRunner::new(ScoredLossClient)
            .suite(SuiteTier::All)
            .run_detailed()
            .await
            .expect("scored");
        assert!(run.profile.streaming_tool_calls.encode_loss.is_empty());
        assert!(
            run.profile
                .streaming_tool_calls
                .details
                .starts_with("Probe failed:")
        );
        assert!(run.profile.multi_turn_memory.encode_loss.is_empty());
        assert!(
            run.profile
                .multi_turn_memory
                .details
                .starts_with("Probe failed:")
        );
        assert!(!run.cacheable);
        let dir = tempfile::tempdir().expect("temp");
        let path = dir.path().join("profile.json");
        assert_persist_skips(run.persist(&mut ProbeCache::default(), &path), &path);
    }

    #[tokio::test]
    async fn probe_runner_auth_not_found_and_unreachable_abort() {
        assert_runner_aborts(ProbeError::Auth("no".into()), is_auth).await;
        assert_runner_aborts(ProbeError::NotFound("missing".into()), is_not_found).await;
        assert_runner_aborts(
            ProbeError::Unreachable("connection refused".into()),
            is_unreachable,
        )
        .await;

        let runner = ProbeRunner::new(
            MockLlm::new("m", "ollama").with_error(ProbeError::Transient("timed out".into())),
        );
        let run = runner.run_detailed().await.expect("scored transient");
        assert!(!run.cacheable);
        assert!(
            run.profile
                .tool_calling
                .details
                .starts_with("Probe failed:")
        );
        let dir = tempfile::tempdir().expect("temp");
        let path = dir.path().join("profile.json");
        assert_persist_skips(run.persist(&mut ProbeCache::default(), &path), &path);
    }

    #[derive(Clone, Copy)]
    enum SelectiveMode {
        Ladder,
        MaxOutput,
        Xml,
    }

    struct SelectiveClient {
        requests: Mutex<Vec<ProbeRequest>>,
        mode: SelectiveMode,
    }

    impl SelectiveClient {
        fn new(mode: SelectiveMode) -> Self {
            Self {
                requests: Mutex::new(Vec::new()),
                mode,
            }
        }

        fn recorded(&self) -> Vec<ProbeRequest> {
            self.requests.lock().expect("requests").clone()
        }
    }

    fn text_ok() -> ProbeResponse {
        ProbeResponse {
            text: "ok".to_string(),
            tool_calls: Vec::new(),
            finish: ProbeFinish::Stop,
            usage: None,
            encode_loss: Vec::new(),
        }
    }

    fn mock_success(req: &ProbeRequest) -> ProbeResponse {
        if req.tools.is_empty() {
            text_ok()
        } else {
            ProbeResponse {
                text: String::new(),
                tool_calls: vec![ProbeToolCall {
                    id: "call_1".to_string(),
                    name: req.tools[0].name.clone(),
                    arguments: serde_json::json!({"path": "/tmp/test.txt"})
                        .as_object()
                        .expect("object")
                        .clone(),
                }],
                finish: ProbeFinish::ToolCalls,
                usage: None,
                encode_loss: Vec::new(),
            }
        }
    }

    impl ProbeClient for SelectiveClient {
        fn chat(
            &self,
            req: ProbeRequest,
        ) -> impl Future<Output = Result<ProbeResponse, ProbeError>> + Send {
            let rate_limit = match self.mode {
                SelectiveMode::Ladder => {
                    message_text(&req).contains("IMPORTANT CONTEXT LADDER MARKERS")
                }
                SelectiveMode::MaxOutput => req.max_tokens == Some(crate::OVERSIZE_MAX_TOKENS),
                SelectiveMode::Xml => message_text(&req).contains("emit an XML block"),
            };
            let response = if rate_limit {
                None
            } else if matches!(self.mode, SelectiveMode::MaxOutput | SelectiveMode::Xml) {
                Some(text_ok())
            } else {
                Some(mock_success(&req))
            };
            self.requests.lock().expect("requests").push(req);
            async move {
                if rate_limit {
                    Err(ProbeError::RateLimit {
                        retry_after: Some(1),
                        message: "slow down".into(),
                    })
                } else {
                    Ok(response.expect("success response"))
                }
            }
        }

        fn stream_chat(
            &self,
            _req: ProbeRequest,
        ) -> impl Stream<Item = Result<ProbeStreamChunk, ProbeError>> + Send {
            futures::stream::iter(Vec::<Result<ProbeStreamChunk, ProbeError>>::new())
        }

        fn model_id(&self) -> &str {
            "m"
        }

        fn provider(&self) -> &str {
            "ollama"
        }
    }

    fn assert_rate_limit(err: ProbeError) {
        match err {
            ProbeError::RateLimit {
                retry_after,
                message,
            } => {
                assert_eq!(retry_after, Some(1));
                assert_eq!(message, "slow down");
            }
            other => panic!("expected RateLimit, got {other:?}"),
        }
    }

    fn assert_under_one_second(started: std::time::Instant) {
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(1),
            "slept on retry_after: {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn probe_runner_rate_limit_skips_later_waves() {
        let runner = ProbeRunner::new(MockLlm::new("m", "ollama").with_error(
            ProbeError::RateLimit {
                retry_after: Some(1),
                message: "slow down".into(),
            },
        ))
        .suite(SuiteTier::All)
        .with_concurrency(1);
        let started = std::time::Instant::now();
        let err = runner.run_detailed().await.expect_err("rate limit");
        assert_under_one_second(started);
        assert_rate_limit(err);
        let recorded = runner.client.recorded_requests();
        assert_eq!(recorded.len(), 1, "queued siblings must not chat");
        assert!(
            recorded
                .iter()
                .all(|req| { !message_text(req).contains("IMPORTANT CONTEXT LADDER MARKERS") })
        );
        assert!(recorded.iter().all(|req| {
            !(message_text(req).contains("Reply with the single word ok.")
                && req.max_tokens == Some(crate::OVERSIZE_MAX_TOKENS))
        }));
        assert!(recorded.iter().all(|req| {
            !message_text(req).contains("You will receive tool results between turns")
        }));
        assert!(
            recorded
                .iter()
                .all(|req| !message_text(req).contains("ZEPHYR-4829"))
        );
    }

    #[tokio::test]
    async fn probe_runner_ladder_rate_limit_skips_max_output() {
        let runner =
            ProbeRunner::new(SelectiveClient::new(SelectiveMode::Ladder)).suite(SuiteTier::Full);
        let started = std::time::Instant::now();
        let err = runner.run_detailed().await.expect_err("ladder rate limit");
        assert_under_one_second(started);
        assert_rate_limit(err);
        let recorded = runner.client.recorded();
        let markers = recorded
            .iter()
            .filter(|req| message_text(req).contains("IMPORTANT CONTEXT LADDER MARKERS"))
            .count();
        assert_eq!(markers, 1, "a second rung must not run after 429");
        assert!(recorded.iter().all(|req| {
            !(message_text(req).contains("Reply with the single word ok.")
                && req.max_tokens == Some(crate::OVERSIZE_MAX_TOKENS))
        }));
    }

    #[tokio::test]
    async fn probe_runner_max_output_rate_limit_skips_xml() {
        let runner = ProbeRunner::new(SelectiveClient::new(SelectiveMode::MaxOutput));
        let started = std::time::Instant::now();
        let err = runner
            .run_detailed()
            .await
            .expect_err("max output rate limit");
        assert_under_one_second(started);
        assert_rate_limit(err);
        let recorded = runner.client.recorded();
        assert!(
            recorded
                .iter()
                .all(|req| !message_text(req).contains("emit an XML block"))
        );
    }

    #[tokio::test]
    async fn probe_runner_xml_rate_limit_aborts() {
        let runner = ProbeRunner::new(SelectiveClient::new(SelectiveMode::Xml));
        let err = runner.run_detailed().await.expect_err("xml rate limit");
        assert_rate_limit(err);
        let recorded = runner.client.recorded();
        assert_eq!(
            recorded
                .iter()
                .filter(|req| message_text(req).contains("emit an XML block"))
                .count(),
            1,
            "xml chat must be the rate-limited call"
        );
        let dir = tempfile::tempdir().expect("temp");
        let path = dir.path().join("profile.json");
        assert_persist_skips(runner.persist(&mut ProbeCache::default(), &path), &path);
    }
}

#[cfg(test)]
mod rate_limit_source_tests {
    #[test]
    fn run_detailed_passes_every_take_through_reject_rate_limit() {
        let prod = include_str!("runner.rs")
            .split("mod tests")
            .next()
            .expect("production")
            .split("mod planned_probe_names_tests")
            .next()
            .expect("production");
        let body = run_detailed_body(prod);
        assert!(!body.contains("fn take_probe"), "{body}");
        assert!(!body.contains("fn reject_rate_limit"));
        let code = strip_rust_comments(body);
        assert!(code.contains("take_probe("), "{code}");
        assert!(code.contains("take_ladder("), "{code}");
        assert!(code.contains("take_max_output("), "{code}");
        assert!(
            !code.contains("RateLimit"),
            "run_detailed must use reject_rate_limit, not another match: {code}"
        );
        let missing = take_calls_missing_helper(&code, "reject_rate_limit");
        assert!(missing.is_empty(), "{missing:?}");

        let commented = "\
fn run_detailed() {
    let a = take_probe(x)?; // reject_rate_limit(
    probes::probe_later();
}
";
        assert!(
            !take_calls_missing_helper(commented, "reject_rate_limit").is_empty(),
            "a line comment must not satisfy the helper"
        );
        let blocked = "\
fn run_detailed() {
    let a = take_probe(x)?; /* reject_rate_limit( */
    probes::probe_later();
}
";
        assert!(
            !take_calls_missing_helper(blocked, "reject_rate_limit").is_empty(),
            "a block comment must not satisfy the helper"
        );
        let quoted = "\
fn run_detailed() {
    let a = take_probe(x)?;
    let _s = \"reject_rate_limit(\";
    probes::probe_later();
}
";
        assert!(
            !take_calls_missing_helper(quoted, "reject_rate_limit").is_empty(),
            "a string must not satisfy the helper"
        );
        let good = "\
fn run_detailed() {
    let a = take_probe(reject_rate_limit(x)?)?;
    let b = take_ladder(reject_rate_limit(y)?)?;
    let c = take_max_output(reject_rate_limit(z)?)?;
    probes::probe_later();
}
";
        let missing = take_calls_missing_helper(good, "reject_rate_limit");
        assert!(missing.is_empty(), "{missing:?}");
    }

    fn run_detailed_body(prod: &str) -> &str {
        let start = prod.find("fn run_detailed(").expect("run_detailed");
        let rest = &prod[start..];
        let end = rest.find("\n    async fn gated").expect("gated");
        &rest[..end]
    }

    fn take_calls_missing_helper(code: &str, helper: &str) -> Vec<String> {
        let code = strip_rust_comments(code);
        let helper_call = format!("{helper}(");
        let needles = ["take_ladder(", "take_max_output(", "take_probe("];
        let mut starts = Vec::new();
        for needle in needles {
            let mut from = 0;
            while let Some(rel) = code[from..].find(needle) {
                let at = from + rel;
                let preceded_by_fn = code[..at].trim_end().ends_with("fn");
                if !preceded_by_fn {
                    starts.push((at, needle));
                }
                from = at + needle.len();
            }
        }
        starts.sort_by_key(|(at, _)| *at);
        let mut missing = Vec::new();
        for (idx, (at, needle)) in starts.iter().enumerate() {
            let from = at + needle.len();
            let next_take = starts
                .get(idx + 1)
                .map(|(next, _)| *next)
                .unwrap_or(code.len());
            let next_probe = code[from..]
                .find("probes::probe_")
                .map(|rel| from + rel)
                .unwrap_or(code.len());
            let end = next_take.min(next_probe);
            if !code[from..end].contains(&helper_call) {
                let preview: String = code[from..end].chars().take(160).collect();
                missing.push(format!("{needle} missing {helper_call}: {preview}"));
            }
        }
        missing
    }

    /// Comments are not calls. String text is blanked so a quote is not a call.
    fn strip_rust_comments(src: &str) -> String {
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
