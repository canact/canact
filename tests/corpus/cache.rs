use canact::{
    CACHE_TTL_SECS, CacheEntry, CapabilityLevel, CapabilityProfile, DEFAULT_PROBE_EFFORT,
    DEFAULT_SKIP_EXPENSIVE, DEFAULT_VISION, HostPolicyMeta, PROBE_SUITE_VERSION, ProbeCache,
    ProbeResult, SuiteTier, classify, provider_from_base_url,
};

fn sample_profile() -> CapabilityProfile {
    let pr = |name: &str| ProbeResult {
        name: name.to_owned(),
        score: 0.9,
        max_score: 1.0,
        level: classify(0.9),
        details: "test".to_owned(),

        encode_loss: Vec::new(),
    };
    let mut p = CapabilityProfile::unprobed("m", "p");
    p.tool_calling = pr("tool_calling");
    p.json_output = pr("json_output");
    p.instruction_following = pr("instruction_following");
    p.search_replace = pr("search_replace");
    p.unified_diff = pr("unified_diff");
    p.complex_tool_calling = pr("complex_tool_calling");
    p.nested_arguments = pr("nested_arguments");
    p.vision = pr("vision");
    p.tool_selection = pr("tool_selection");
    p.tool_restraint = pr("tool_restraint");
    p.xml_tool_calling = pr("xml_tool_calling");
    p.streaming_tool_calls = pr("streaming_tool_calls");
    p.one_shot_tool_plan = pr("one_shot_tool_plan");
    p.multi_turn_task_sequencing = pr("multi_turn_task_sequencing");
    p.context_faithfulness = pr("context_faithfulness");
    p.code_syntax = pr("code_syntax");
    p.max_tokens_compliance = pr("max_tokens_compliance");
    p.multi_turn_memory = pr("multi_turn_memory");
    p.system_message_adherence = pr("system_message_adherence");
    p.token_efficiency = pr("token_efficiency");
    p.parallel_tool_scale = pr("parallel_tool_scale");
    p.probed_at = 1;
    p
}

#[test]
fn cache_key_includes_effort_and_suite() {
    let k = ProbeCache::cache_key("gpt", "openai", "unset", 2);
    assert_eq!(k, "gpt|openai|unset|v2|full|novision|ctxnone");
}

#[test]
fn cache_key_format_is_model_provider_unset_v98() {
    assert_eq!(PROBE_SUITE_VERSION, 98);
    assert_eq!(CACHE_TTL_SECS, 30 * 24 * 60 * 60);
    let k = ProbeCache::cache_key(
        "model",
        "provider",
        DEFAULT_PROBE_EFFORT,
        PROBE_SUITE_VERSION,
    );
    assert_eq!(k, "model|provider|unset|v98|full|novision|ctxnone");
}

#[test]
fn cache_key_includes_cheap_and_vision_knobs() {
    let cheap = ProbeCache::cache_key_with_knobs("m", "p", "unset", 7, true, false, None);
    let full = ProbeCache::cache_key_with_knobs("m", "p", "unset", 7, false, false, None);
    let vision = ProbeCache::cache_key_with_knobs("m", "p", "unset", 7, false, true, None);
    assert_ne!(cheap, full);
    assert_ne!(full, vision);
    assert_eq!(cheap, "m|p|unset|v7|policy|novision|ctxnone");
    assert_eq!(full, "m|p|unset|v7|full|novision|ctxnone");
    assert_eq!(vision, "m|p|unset|v7|full|vision|ctxnone");
}

#[test]
fn unspecified_catalog_reuses_ctx_and_vision_row() {
    let mut cache = ProbeCache::default();
    let mut profile = sample_profile();
    profile.effective_context_tokens = Some(8192);
    cache
        .put_with_knobs(profile, false, true, Some(200_000))
        .expect("cache id");
    assert!(
        cache.get_with_knobs("m", "p", false, false, None).is_none(),
        "default knobs must miss a catalog-filled key"
    );
    let (found, cheap, advertised) = cache
        .find_profile_unspecified_catalog("m", "p", false)
        .expect("catalog-filled row");
    assert!(!cheap);
    assert_eq!(advertised, Some(200_000));
    assert_eq!(found.effective_context_tokens, Some(8192));
}

#[test]
fn unspecified_catalog_keeps_cheap_full_isolation() {
    let mut cache = ProbeCache::default();
    cache
        .put_with_knobs(sample_profile(), true, true, Some(200_000))
        .expect("cache id");
    assert!(
        cache
            .find_profile_unspecified_catalog("m", "p", false)
            .is_none(),
        "full lookup must not reuse a cheap catalog row"
    );
    let mut full = ProbeCache::default();
    full.put_with_knobs(sample_profile(), false, true, Some(200_000))
        .expect("cache id");
    assert!(
        full.find_profile_unspecified_catalog("m", "p", true)
            .is_none(),
        "cheap lookup must not reuse a full catalog row"
    );
}

#[test]
fn unspecified_advertised_reuses_ctx_and_keeps_vision() {
    let mut cache = ProbeCache::default();
    cache
        .put_with_suite(sample_profile(), SuiteTier::Policy, false, Some(8192))
        .expect("novision ctx");
    let (found, policy, advertised) = cache
        .find_profile_unspecified_advertised_suite("m", "p", SuiteTier::Policy, false)
        .expect("novision advertised");
    assert!(policy);
    assert_eq!(advertised, Some(8192));
    assert_eq!(found.model_id, "m");
    assert!(
        cache
            .find_profile_unspecified_advertised_suite("m", "p", SuiteTier::Policy, true)
            .is_none(),
        "vision lookup must not reuse a novision catalog row"
    );
}

#[test]
fn cache_key_includes_advertised_context() {
    let none = ProbeCache::cache_key_with_knobs("m", "p", "unset", 7, false, false, None);
    let cap = ProbeCache::cache_key_with_knobs("m", "p", "unset", 7, false, false, Some(2000));
    assert_ne!(none, cap);
    assert_eq!(none, "m|p|unset|v7|full|novision|ctxnone");
    assert_eq!(cap, "m|p|unset|v7|full|novision|ctx2000");
}

#[test]
fn different_effort_is_different_key() {
    let a = ProbeCache::cache_key("m", "p", "unset", 2);
    let b = ProbeCache::cache_key("m", "p", "xhigh", 2);
    assert_ne!(a, b);
}

#[test]
fn put_get_round_trip() {
    let mut cache = ProbeCache::default();
    cache.put(sample_profile()).expect("cache id");
    let profile = cache
        .get("m", "p")
        .expect("profile under current suite/effort");
    assert_eq!(profile.model_id, "m");
    let entry = cache.get_entry("m", "p").expect("entry metadata");
    assert_eq!(entry.reasoning_effort, "unset");
    assert_eq!(entry.probe_suite_version, PROBE_SUITE_VERSION);
}

#[test]
fn find_profile_sees_cheap_row() {
    let mut cache = ProbeCache::default();
    let mut profile = sample_profile();
    profile.effective_context_tokens = Some(8192);
    cache
        .put_with_knobs(profile, true, false, None)
        .expect("cache id");
    let found = cache.find_profile("m", "p").expect("cheap row");
    assert_eq!(found.effective_context_tokens, Some(8192));
}

#[test]
fn find_profile_prefers_newer_cached_at() {
    let mut cache = ProbeCache::default();
    let mut old = sample_profile();
    old.effective_context_tokens = Some(1024);
    let mut new = sample_profile();
    new.effective_context_tokens = Some(8192);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_secs();
    cache.profiles.insert(
        "old".into(),
        CacheEntry {
            profile: old,
            cached_at: now.saturating_sub(60),
            reasoning_effort: DEFAULT_PROBE_EFFORT.into(),
            probe_suite_version: PROBE_SUITE_VERSION,
            grader_versions: Default::default(),
        },
    );
    cache.profiles.insert(
        "new".into(),
        CacheEntry {
            profile: new,
            cached_at: now,
            reasoning_effort: DEFAULT_PROBE_EFFORT.into(),
            probe_suite_version: PROBE_SUITE_VERSION,
            grader_versions: Default::default(),
        },
    );
    let found = cache.find_profile("m", "p").expect("row");
    assert_eq!(found.effective_context_tokens, Some(8192));
}

#[test]
fn find_profile_with_cost_reports_cheap_row() {
    let mut cache = ProbeCache::default();
    cache
        .put_with_knobs(sample_profile(), true, false, None)
        .expect("cache id");
    let (_, cheap) = cache.find_profile_with_cost("m", "p").expect("cheap row");
    assert!(cheap, "fallback row must report cheap");
}

#[test]
fn get_misses_when_effort_differs() {
    let mut cache = ProbeCache::default();
    cache
        .put_with_settings(
            sample_profile(),
            "unset",
            PROBE_SUITE_VERSION,
            DEFAULT_SKIP_EXPENSIVE,
            DEFAULT_VISION,
            None,
        )
        .expect("cache id");
    assert!(
        cache
            .get_with_settings(
                "m",
                "p",
                "xhigh",
                PROBE_SUITE_VERSION,
                DEFAULT_SKIP_EXPENSIVE,
                DEFAULT_VISION,
                None,
            )
            .is_none(),
        "xhigh must not hit unset cache entry"
    );
    assert!(
        cache
            .get_with_settings(
                "m",
                "p",
                "unset",
                PROBE_SUITE_VERSION,
                DEFAULT_SKIP_EXPENSIVE,
                DEFAULT_VISION,
                None,
            )
            .is_some()
    );
}

#[test]
fn get_misses_when_suite_differs() {
    let mut cache = ProbeCache::default();
    cache
        .put_with_settings(
            sample_profile(),
            "unset",
            6,
            DEFAULT_SKIP_EXPENSIVE,
            DEFAULT_VISION,
            None,
        )
        .expect("cache id");
    assert!(
        cache
            .get_with_settings(
                "m",
                "p",
                "unset",
                PROBE_SUITE_VERSION,
                DEFAULT_SKIP_EXPENSIVE,
                DEFAULT_VISION,
                None,
            )
            .is_none(),
        "suite v73 must not hit v6 cache entry"
    );
}

#[test]
fn find_profile_with_cost_and_advertised_reports_all_suite() {
    let mut cache = ProbeCache::default();
    let mut profile = sample_profile();
    profile.system_message_adherence = ProbeResult {
        name: "system_message_adherence".into(),
        score: 1.0,
        max_score: 1.0,
        level: CapabilityLevel::Strong,
        details: "followed the system prompt".into(),

        encode_loss: Vec::new(),
    };
    cache
        .put_with_suite(profile, SuiteTier::All, false, None)
        .expect("cache id");
    let (found, suite) = cache
        .find_profile_with_cost_and_advertised("m", "p", None)
        .expect("all-suite row");
    assert_eq!(
        suite,
        SuiteTier::All,
        "stored all must not collapse to full"
    );
    let env = found.host_policy_envelope_with(HostPolicyMeta::for_suite(true, true, suite, None));
    assert_eq!(env["suite"], "all", "{env}");
    assert_eq!(env["constraintPlacement"], "system", "{env}");
}

#[test]
fn find_profile_with_cost_and_advertised_policy_omits_placement() {
    let mut cache = ProbeCache::default();
    cache
        .put_with_suite(sample_profile(), SuiteTier::Policy, false, None)
        .expect("cache id");
    let (found, suite) = cache
        .find_profile_with_cost_and_advertised("m", "p", None)
        .expect("policy row");
    assert_eq!(suite, SuiteTier::Policy);
    let env = found.host_policy_envelope_with(HostPolicyMeta::for_suite(true, true, suite, None));
    assert_eq!(env["suite"], "policy", "{env}");
    assert!(
        env.get("constraintPlacement").is_none(),
        "policy-only row must omit constraintPlacement: {env}"
    );
}

#[test]
fn find_profile_with_cost_and_advertised_keeps_isolation() {
    let mut cache = ProbeCache::default();
    cache
        .put_with_knobs(sample_profile(), false, false, Some(2000))
        .expect("cache id");
    assert!(
        cache.find_profile("m", "p").is_some(),
        "export may still use a loose advertised row"
    );
    assert!(
        cache
            .find_profile_with_cost_and_advertised("m", "p", None)
            .is_none(),
        "advertised-capped row must not satisfy an uncapped probe"
    );
    assert!(
        cache
            .find_profile_with_cost_and_advertised("m", "p", Some(2000))
            .is_some(),
        "same advertised cap must still hit"
    );

    let mut uncapped = ProbeCache::default();
    uncapped
        .put_with_knobs(sample_profile(), false, false, None)
        .expect("cache id");
    assert!(
        uncapped
            .find_profile_with_cost_and_advertised("m", "p", Some(2000))
            .is_none(),
        "uncapped row must not satisfy an advertised-capped probe"
    );
    assert!(
        uncapped
            .find_profile_with_cost_and_advertised("m", "p", None)
            .is_some(),
        "uncapped probe must still hit an uncapped row"
    );
}

#[test]
fn find_profile_accepts_overlay_provider_aliases() {
    let mut cache = ProbeCache::default();
    let mut openai = sample_profile();
    openai.model_id = "gpt-4o".into();
    openai.provider = "api.openai.com".into();
    cache.put(openai).expect("cache id");
    let hit = cache
        .find_profile("gpt-4o", "openai")
        .expect("--provider openai must find a row stored as api.openai.com");
    assert_eq!(hit.model_id, "gpt-4o");
    assert_eq!(hit.provider, "api.openai.com");
    let hit = cache
        .find_profile("gpt-4o", "OpenAI")
        .expect("provider aliases must compare case-insensitively");
    assert_eq!(hit.model_id, "gpt-4o");
    assert_eq!(hit.provider, "api.openai.com");

    let mut openrouter = sample_profile();
    openrouter.model_id = "claude".into();
    openrouter.provider = "openrouter.ai".into();
    cache.put(openrouter).expect("cache id");
    let hit = cache
        .find_profile("claude", "openrouter")
        .expect("openrouter alias");
    assert_eq!(hit.model_id, "claude");
    assert_eq!(hit.provider, "openrouter.ai");

    let mut ollama = sample_profile();
    ollama.model_id = "qwen".into();
    ollama.provider = "127.0.0.1".into();
    cache.put(ollama).expect("cache id");
    let hit = cache.find_profile("qwen", "ollama").expect("ollama alias");
    assert_eq!(hit.model_id, "qwen");
    assert_eq!(hit.provider, "127.0.0.1");
    let hit = cache
        .find_profile("qwen", "localhost")
        .expect("localhost alias");
    assert_eq!(hit.model_id, "qwen");
    assert_eq!(hit.provider, "127.0.0.1");
    let hit = cache.find_profile("qwen", "::1").expect("::1 alias");
    assert_eq!(hit.model_id, "qwen");
    assert_eq!(hit.provider, "127.0.0.1");
    assert!(
        cache.find_profile("gpt-4o", "openrouter").is_none(),
        "openai must not share the openrouter family"
    );
    assert!(
        cache.find_profile("qwen", "openai").is_none(),
        "ollama must not share the openai family"
    );
}

#[test]
fn find_profile_hits_across_ollama_and_default_port() {
    let mut cache = ProbeCache::default();
    let mut ollama = sample_profile();
    ollama.model_id = "qwen".into();
    ollama.provider = "ollama".into();
    cache.put(ollama).expect("cache id");
    for requested in [
        "127.0.0.1:11434",
        "localhost:11434",
        "[::1]:11434",
        "::1:11434",
    ] {
        assert!(
            cache.find_profile("qwen", requested).is_some(),
            "probe --provider ollama must hit export --provider {requested}"
        );
    }

    let mut ported = ProbeCache::default();
    let mut stored = sample_profile();
    stored.model_id = "qwen".into();
    stored.provider = "127.0.0.1:11434".into();
    ported.put(stored).expect("cache id");
    assert!(
        ported.find_profile("qwen", "ollama").is_some(),
        "row stored as 127.0.0.1:11434 must hit --provider ollama"
    );
    assert!(
        ported.find_profile("qwen", "localhost:11434").is_some(),
        "127.0.0.1:11434 and localhost:11434 share the ollama family"
    );
    assert!(
        ported.find_profile("qwen", "127.0.0.1:1234").is_none(),
        "127.0.0.1:1234 must not share the ollama :11434 row"
    );
}

#[test]
fn find_profile_hits_across_xai_aliases() {
    let mut cache = ProbeCache::default();
    let mut stored = sample_profile();
    stored.model_id = "grok-4".into();
    stored.provider = "xai".into();
    cache.put(stored).expect("cache id");
    for requested in ["api.x.ai", "grok", "x.ai"] {
        assert!(
            cache.find_profile("grok-4", requested).is_some(),
            "probe --provider xai must hit export --provider {requested}"
        );
    }
    assert!(
        cache.find_profile("grok-4", "openai").is_none(),
        "xai must not share the openai family"
    );
}

#[test]
fn find_profile_hits_across_grok_build_aliases() {
    let mut cache = ProbeCache::default();
    let mut stored = sample_profile();
    stored.model_id = "grok-4.7".into();
    stored.provider = "grok-build".into();
    cache.put(stored).expect("cache id");
    for requested in [
        "xai-grok-build",
        "cli-chat-proxy.grok.com",
        "Grok-Build",
        " xai-grok-build ",
    ] {
        assert!(
            cache.find_profile("grok-4.7", requested).is_some(),
            "probe --provider grok-build must hit export --provider {requested}"
        );
        assert_eq!(
            cache.list_rows(Some(requested)).len(),
            1,
            "cache list --provider {requested}"
        );
    }
    for requested in [
        "grok",
        "xai",
        "api.x.ai",
        "grok-build-messages",
        "xai-grok-build-messages",
    ] {
        assert!(
            cache.find_profile("grok-4.7", requested).is_none(),
            "{requested} must not see the grok-build card"
        );
        assert!(
            cache.list_rows(Some(requested)).is_empty(),
            "cache list --provider {requested}"
        );
    }

    let mut messages = ProbeCache::default();
    let mut stored = sample_profile();
    stored.model_id = "grok-4.7".into();
    stored.provider = "grok-build-messages".into();
    messages.put(stored).expect("cache id");
    assert!(
        messages
            .find_profile("grok-4.7", "xai-grok-build-messages")
            .is_some()
    );
    assert!(messages.find_profile("grok-4.7", "grok-build").is_none());
    assert!(
        messages
            .find_profile("grok-4.7", "cli-chat-proxy.grok.com")
            .is_none()
    );
}

#[test]
fn find_profile_hits_across_anthropic_aliases() {
    let mut cache = ProbeCache::default();
    let mut stored = sample_profile();
    stored.model_id = "claude-haiku-4-5-20251001".into();
    stored.provider = "claude".into();
    cache.put(stored).expect("cache id");
    for requested in ["anthropic", "api.anthropic.com", "claude"] {
        assert!(
            cache
                .find_profile("claude-haiku-4-5-20251001", requested)
                .is_some(),
            "probe --provider claude must hit export --provider {requested}"
        );
    }
    assert!(
        cache
            .find_profile("claude-haiku-4-5-20251001", "openai")
            .is_none(),
        "anthropic must not share the openai family"
    );
    assert!(
        cache
            .find_profile("claude-haiku-4-5-20251001", "xai")
            .is_none(),
        "anthropic must not share the xai family"
    );
}

#[test]
fn find_profile_hits_across_groq_aliases() {
    let mut cache = ProbeCache::default();
    let mut stored = sample_profile();
    stored.model_id = "llama-3.1-8b-instant".into();
    stored.provider = "groq".into();
    cache.put(stored).expect("cache id");
    for requested in ["api.groq.com", "groq"] {
        assert!(
            cache
                .find_profile("llama-3.1-8b-instant", requested)
                .is_some(),
            "probe --provider groq must hit export --provider {requested}"
        );
    }
    assert!(
        cache
            .find_profile("llama-3.1-8b-instant", "openai")
            .is_none(),
        "groq must not share the openai family"
    );
}

#[test]
fn find_profile_hits_across_openai_codex_aliases() {
    let mut cache = ProbeCache::default();
    let mut stored = sample_profile();
    stored.model_id = "gpt-5".into();
    stored.provider = "openai-codex".into();
    cache.put(stored).expect("cache id");
    for requested in ["codex", "OpenAI-Codex", "openai-codex"] {
        assert!(
            cache.find_profile("gpt-5", requested).is_some(),
            "probe --provider openai-codex must hit --provider {requested}"
        );
    }
    assert!(
        cache.find_profile("gpt-5", "openai").is_none(),
        "openai-codex must not share the Chat Completions openai family"
    );
    let rows = cache.matrix_profiles("codex");
    assert_eq!(
        rows.len(),
        1,
        "matrix --provider codex must list the openai-codex row"
    );
}

#[test]
fn find_profile_hits_across_bedrock_aliases() {
    let mut cache = ProbeCache::default();
    let mut stored = sample_profile();
    stored.model_id = "amazon.nova-lite-v1:0".into();
    stored.provider = "amazon-bedrock".into();
    cache.put(stored).expect("cache id");
    for requested in ["bedrock", "bedrock-runtime.us-east-1.amazonaws.com"] {
        assert!(
            cache
                .find_profile("amazon.nova-lite-v1:0", requested)
                .is_some(),
            "probe --provider amazon-bedrock must hit export --provider {requested}"
        );
    }
    assert!(
        cache
            .find_profile("amazon.nova-lite-v1:0", "openai")
            .is_none(),
        "bedrock must not share the openai family"
    );
}

#[test]
fn loopback_url_port_does_not_share_ollama_row() {
    let mut cache = ProbeCache::default();
    let mut ollama = sample_profile();
    ollama.model_id = "qwen".into();
    ollama.provider = "ollama".into();
    cache.put(ollama).expect("cache id");

    let derived = provider_from_base_url("http://127.0.0.1:1234/v1");
    assert_eq!(
        derived, "127.0.0.1:1234",
        "URL-derived identity must keep host:port"
    );
    assert!(
        cache.find_profile("qwen", &derived).is_none(),
        "127.0.0.1:1234 must miss the ollama card for the same model"
    );
    assert!(
        cache
            .get_with_knobs("qwen", &derived, false, false, None)
            .is_none(),
        "exact-knob lookup must also miss the ollama row"
    );

    let mut lmstudio = sample_profile();
    lmstudio.model_id = "qwen".into();
    lmstudio.provider = "lmstudio".into();
    cache.put(lmstudio).expect("cache id");
    assert!(
        cache.find_profile("qwen", "lmstudio").is_some(),
        "--provider lmstudio isolation stays"
    );
    assert!(
        cache.find_profile("qwen", &derived).is_none(),
        "URL 127.0.0.1:1234 must not share the lmstudio row"
    );
}

#[test]
fn find_profile_treats_all_zeros_as_ollama() {
    let mut cache = ProbeCache::default();
    let mut zeros = sample_profile();
    zeros.model_id = "qwen".into();
    zeros.provider = "0.0.0.0".into();
    cache.put(zeros).expect("cache id");
    assert!(
        cache.find_profile("qwen", "ollama").is_some(),
        "--provider ollama must find a row stored as 0.0.0.0"
    );
}

#[test]
fn find_profile_strips_normalized_provider_prefix() {
    let mut cache = ProbeCache::default();
    let mut profile = sample_profile();
    profile.model_id = "anthropic/claude-3.5-sonnet".into();
    profile.provider = "openrouter".into();
    cache.put(profile).expect("cache id");
    assert!(
        cache
            .find_profile("openrouter/anthropic/claude-3.5-sonnet", "openrouter")
            .is_some(),
        "export openrouter/anthropic/claude-3.5-sonnet must hit probed anthropic/claude-3.5-sonnet"
    );
    assert!(
        cache
            .get_with_knobs(
                "openrouter/anthropic/claude-3.5-sonnet",
                "openrouter",
                false,
                false,
                None,
            )
            .is_some(),
        "MCP exact-knob lookup must retry after stripping openrouter/"
    );
}

#[test]
fn find_profile_strips_stored_host_prefix_via_stored_family() {
    let mut cache = ProbeCache::default();
    let mut ollama = sample_profile();
    ollama.model_id = "localhost/qwen".into();
    ollama.provider = "localhost".into();
    cache.put(ollama).expect("cache id");
    assert!(
        cache.find_profile("qwen", "ollama").is_some(),
        "stored localhost/qwen under localhost must hit --model qwen --provider ollama"
    );

    let mut openai = sample_profile();
    openai.model_id = "api.openai.com/gpt-4o".into();
    openai.provider = "api.openai.com".into();
    cache.put(openai).expect("cache id");
    assert!(
        cache.find_profile("gpt-4o", "openai").is_some(),
        "stored api.openai.com/gpt-4o under api.openai.com must hit --model gpt-4o --provider openai"
    );
}

#[test]
fn find_profile_matches_when_stored_has_provider_prefix() {
    let mut cache = ProbeCache::default();
    let mut profile = sample_profile();
    profile.model_id = "openrouter/anthropic/claude-3.5-sonnet".into();
    profile.provider = "openrouter".into();
    cache.put(profile).expect("cache id");
    assert!(
        cache
            .find_profile("anthropic/claude-3.5-sonnet", "openrouter")
            .is_some(),
        "export anthropic/claude-3.5-sonnet must hit probed openrouter/anthropic/claude-3.5-sonnet"
    );
    assert!(
        cache
            .get_with_knobs(
                "anthropic/claude-3.5-sonnet",
                "openrouter",
                false,
                false,
                None,
            )
            .is_some(),
        "MCP exact-knob lookup must match after stripping stored openrouter/"
    );
}

#[test]
fn get_with_knobs_accepts_provider_aliases_without_cheap_fallback() {
    let mut cache = ProbeCache::default();
    let mut vision = sample_profile();
    vision.model_id = "gpt-4o".into();
    vision.provider = "api.openai.com".into();
    vision.effective_context_tokens = Some(128000);
    cache
        .put_with_knobs(vision, false, true, None)
        .expect("cache id");

    let mut cheap = sample_profile();
    cheap.model_id = "gpt-4o".into();
    cheap.provider = "api.openai.com".into();
    cheap.effective_context_tokens = Some(4096);
    cache
        .put_with_knobs(cheap, true, false, None)
        .expect("cache id");

    let hit = cache
        .get_with_knobs("gpt-4o", "openai", false, true, None)
        .expect("--vision must find api.openai.com via openai alias");
    assert_eq!(
        hit.effective_context_tokens,
        Some(128000),
        "alias-aware knob lookup must not fall through to the cheap/novision row"
    );
    assert!(
        cache
            .get_with_knobs("gpt-4o", "openai", false, false, None)
            .is_none(),
        "full/novision must not hit a vision or cheap row"
    );
}

#[test]
fn advertised_cache_misses_on_different_cap() {
    let mut cache = ProbeCache::default();
    cache
        .put_with_knobs(sample_profile(), false, false, None)
        .expect("cache id");
    assert!(
        cache.get_with_knobs("m", "p", false, false, None).is_some(),
        "uncapped put must hit uncapped get"
    );
    assert!(
        cache
            .get_with_knobs("m", "p", false, false, Some(2000))
            .is_none(),
        "advertised 2000 must not reuse an uncapped climb"
    );
}

#[test]
fn cheap_cache_misses_on_full_and_vision() {
    let mut cache = ProbeCache::default();
    cache
        .put_with_knobs(sample_profile(), true, false, None)
        .expect("cache id");
    assert!(
        cache.get_with_knobs("m", "p", true, false, None).is_some(),
        "cheap/novision must hit its own entry"
    );
    assert!(
        cache.get_with_knobs("m", "p", false, false, None).is_none(),
        "full must not return a cheap-cached profile"
    );
    assert!(
        cache.get_with_knobs("m", "p", true, true, None).is_none(),
        "vision must not return a no-vision cheap-cached profile"
    );
    assert!(
        cache.get("m", "p").is_none(),
        "default get is full/novision and must miss cheap"
    );
}

#[test]
fn get_entry_returns_metadata() {
    let mut cache = ProbeCache::default();
    cache.put(sample_profile()).expect("cache id");
    let entry = cache.get_entry("m", "p").expect("entry");
    assert_eq!(entry.reasoning_effort, DEFAULT_PROBE_EFFORT);
    assert_eq!(entry.probe_suite_version, PROBE_SUITE_VERSION);
    assert_eq!(entry.profile.model_id, "m");
    assert_eq!(entry.profile.provider, "p");
    assert!(entry.cached_at > 0);
}

#[test]
fn get_misses_when_ttl_expired() {
    let mut cache = ProbeCache::default();
    let key = ProbeCache::cache_key("m", "p", DEFAULT_PROBE_EFFORT, PROBE_SUITE_VERSION);
    cache.profiles.insert(
        key,
        CacheEntry {
            profile: sample_profile(),
            cached_at: 0,
            reasoning_effort: DEFAULT_PROBE_EFFORT.to_owned(),
            probe_suite_version: PROBE_SUITE_VERSION,
            grader_versions: Default::default(),
        },
    );
    assert!(cache.get("m", "p").is_none(), "expired TTL must miss");
    assert!(cache.get_entry("m", "p").is_none());
}

#[test]
fn put_then_load_round_trip() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("probe-cache.json");
    let mut cache = ProbeCache::default();
    cache.put(sample_profile()).expect("cache id");
    cache.save(&path).expect("save");
    let loaded = ProbeCache::load(&path).expect("load");
    let profile = loaded.get("m", "p").expect("hit after reload");
    assert_eq!(profile.model_id, "m");
    assert_eq!(profile.provider, "p");
    assert_eq!(profile.effective_context_tokens, None);
    cache.save(&path).expect("overwrite existing cache file");
    let reloaded = ProbeCache::load(&path).expect("load after overwrite");
    assert_eq!(reloaded.get("m", "p").expect("hit").model_id, "m");
}

#[test]
fn save_overwrites_existing_file_and_leaves_no_bak() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("probes.json");
    let mut first = ProbeCache::default();
    let mut a = sample_profile();
    a.model_id = "first".into();
    first.put(a).expect("cache id");
    first.save(&path).expect("first save");
    let mut second = ProbeCache::default();
    let mut b = sample_profile();
    b.model_id = "second".into();
    second.put(b).expect("cache id");
    second.save(&path).expect("overwrite existing dest");
    let bak = path.with_extension("bak");
    assert!(
        !bak.exists(),
        "Windows rename-with-backup must remove the bak after success"
    );
    let loaded = ProbeCache::load(&path).expect("load after overwrite");
    assert!(
        loaded.find_profile("second", "p").is_some(),
        "second save must replace the dest file"
    );
}

#[test]
fn save_keeps_distinct_keys_from_concurrent_writers() {
    const ROLE: &str = "CANACT_CACHE_CONCURRENT_ROLE";
    const PATH: &str = "CANACT_CACHE_CONCURRENT_FILE";
    const GO: &str = "CANACT_CACHE_CONCURRENT_GO";

    if let Ok(role) = std::env::var(ROLE) {
        let path = std::env::var(PATH).expect("path");
        let go = std::env::var(GO).expect("go");
        let dest = std::path::Path::new(&path);
        let ready = dest.with_file_name(format!("{role}.ready"));
        std::fs::write(&ready, b"1").expect("ready");
        let go = std::path::Path::new(&go);
        let start = std::time::Instant::now();
        while !go.exists() {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(10),
                "timed out waiting for go"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let mut cache = ProbeCache::default();
        let mut profile = sample_profile();
        profile.model_id = format!("model-{role}");
        cache.put(profile).expect("put");
        cache.save(dest).expect("save");
        return;
    }

    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("probes.json");
    let go = dir.path().join("go");
    ProbeCache::default().save(&path).expect("seed");

    let exe = std::env::current_exe().expect("exe");
    let filter = "cache::save_keeps_distinct_keys_from_concurrent_writers";
    let mut kids = Vec::new();
    for role in ["alpha", "beta"] {
        let child = std::process::Command::new(&exe)
            .args([filter, "--exact"])
            .env(ROLE, role)
            .env(PATH, &path)
            .env(GO, &go)
            .spawn()
            .expect("spawn");
        kids.push(child);
    }
    let ready_a = path.with_file_name("alpha.ready");
    let ready_b = path.with_file_name("beta.ready");
    let start = std::time::Instant::now();
    while !ready_a.exists() || !ready_b.exists() {
        assert!(
            start.elapsed() < std::time::Duration::from_secs(10),
            "timed out waiting for ready files"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    std::fs::write(&go, b"1").expect("go");
    for mut child in kids {
        let status = child.wait().expect("wait");
        assert!(status.success(), "{status}");
    }
    let loaded = ProbeCache::load(&path).expect("load");
    assert!(
        loaded.find_profile("model-alpha", "p").is_some(),
        "alpha key dropped"
    );
    assert!(
        loaded.find_profile("model-beta", "p").is_some(),
        "beta key dropped"
    );
}

#[test]
fn put_then_load_preserves_effective_context_tokens() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("probe-cache.json");
    let mut cache = ProbeCache::default();
    let mut profile = sample_profile();
    profile.effective_context_tokens = Some(8192);
    cache.put(profile).expect("cache id");
    cache.save(&path).expect("save");
    let loaded = ProbeCache::load(&path).expect("load");
    let got = loaded.get("m", "p").expect("hit after reload");
    assert_eq!(got.effective_context_tokens, Some(8192));
}

#[test]
fn put_then_load_preserves_probed_context_floor() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("probe-cache.json");
    let mut cache = ProbeCache::default();
    let mut profile = sample_profile();
    profile.effective_context_tokens = None;
    profile.probed_context_floor = Some(4096);
    cache.put(profile).expect("cache id");
    cache.save(&path).expect("save");
    let loaded = ProbeCache::load(&path).expect("load");
    let got = loaded.get("m", "p").expect("hit after reload");
    assert_eq!(got.effective_context_tokens, None);
    assert_eq!(got.probed_context_floor, Some(4096));
}

#[test]
fn load_migrates_stale_no_tools_v7_to_weak_and_persists() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("probe-cache.json");
    let mut profile = sample_profile();
    let stale = |name: &str| ProbeResult {
        name: name.to_owned(),
        score: 0.5,
        max_score: 1.0,
        level: CapabilityLevel::Medium,
        details: "Probe failed: LLM error: does not support tools".to_owned(),

        encode_loss: Vec::new(),
    };
    profile.tool_calling = stale("tool_calling");
    profile.one_shot_tool_plan = stale("one_shot_tool_plan");
    profile.multi_turn_task_sequencing = stale("multi_turn_task_sequencing");
    profile.json_output = stale("json_output");
    let mut cache = ProbeCache::default();
    cache.put(profile).expect("cache id");
    cache.save(&path).expect("save stale v7");

    let loaded = ProbeCache::load(&path).expect("load migrates");
    let got = loaded.get("m", "p").expect("v7 hit after load");
    assert_eq!(got.tool_calling.level, CapabilityLevel::Weak);
    assert_eq!(got.tool_calling.score, 0.0);
    assert_eq!(got.tool_calling.details, "Model does not support tools");
    assert_eq!(
        got.tool_calling.measured_level(),
        Some(CapabilityLevel::Weak)
    );
    assert_eq!(got.one_shot_tool_plan.level, CapabilityLevel::Weak);
    assert_eq!(got.one_shot_tool_plan.score, 0.0);
    assert_eq!(got.multi_turn_task_sequencing.level, CapabilityLevel::Weak);
    assert_eq!(got.multi_turn_task_sequencing.score, 0.0);
    assert!(
        got.json_output.is_unprobed_default(),
        "{}",
        got.json_output.details
    );
    assert_eq!(got.json_output.name, "json_output");
    assert_eq!(got.json_output.level, CapabilityLevel::Medium);
    assert_eq!(got.json_output.score, 0.5);

    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("reread")).expect("json");
    let key = ProbeCache::cache_key("m", "p", DEFAULT_PROBE_EFFORT, PROBE_SUITE_VERSION);
    let stored = &raw["profiles"][&key]["profile"];
    assert_eq!(stored["toolCalling"]["level"], "weak");
    assert_eq!(stored["toolCalling"]["score"].as_f64(), Some(0.0));
    assert_eq!(stored["oneShotToolPlan"]["level"], "weak");
    assert_eq!(stored["multiTurnTaskSequencing"]["level"], "weak");
    assert_eq!(stored["jsonOutput"]["level"], "medium");
    let json_details = stored["jsonOutput"]["details"]
        .as_str()
        .expect("json details");
    assert!(json_details.starts_with("Not probed"), "{json_details}");
}

#[test]
fn load_resets_non_tool_rows_that_mention_no_tools() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("probe-cache.json");
    let row = |name: &str, level: CapabilityLevel, score: f32, details: &str| ProbeResult {
        name: name.to_owned(),
        score,
        max_score: 1.0,
        level,
        details: details.to_owned(),

        encode_loss: Vec::new(),
    };

    let mut kept = sample_profile();
    kept.json_output = row(
        "json_output",
        CapabilityLevel::Weak,
        0.0,
        "Model does not support tools",
    );
    kept.tool_calling = row(
        "tool_calling",
        CapabilityLevel::Weak,
        0.0,
        "Model does not support tools",
    );
    kept.vision = row(
        "vision",
        CapabilityLevel::Weak,
        0.0,
        "Skipped: vision not requested",
    );
    kept.search_replace = row(
        "search_replace",
        CapabilityLevel::Weak,
        0.0,
        "Skipped: host does not support tools",
    );

    let mut phrased = sample_profile();
    phrased.model_id = "phrased".into();
    phrased.instruction_following = row(
        "instruction_following",
        CapabilityLevel::Medium,
        0.5,
        "Probe failed: the server said does not support tools",
    );
    phrased.complex_tool_calling = row(
        "complex_tool_calling",
        CapabilityLevel::Medium,
        0.5,
        "Probe failed: does not support tools",
    );

    let mut cache = ProbeCache::default();
    cache.put(kept).expect("cache id");
    cache.put(phrased).expect("cache id");
    cache.save(&path).expect("save");

    let loaded = ProbeCache::load(&path).expect("load");
    let got = loaded.get("m", "p").expect("kept model");
    assert!(
        got.json_output.is_unprobed_default(),
        "{}",
        got.json_output.details
    );
    assert_eq!(got.json_output.name, "json_output");
    assert_eq!(got.tool_calling.level, CapabilityLevel::Weak);
    assert_eq!(got.tool_calling.score, 0.0);
    assert_eq!(got.tool_calling.details, "Model does not support tools");
    assert!(!got.tool_calling.is_unprobed_default());
    assert_eq!(got.vision.details, "Skipped: vision not requested");
    assert_eq!(
        got.search_replace.details,
        "Skipped: host does not support tools"
    );
    assert_eq!(got.unified_diff.details, "test");

    let phrased_got = loaded.get("phrased", "p").expect("phrased model");
    assert!(
        phrased_got.instruction_following.is_unprobed_default(),
        "{}",
        phrased_got.instruction_following.details
    );
    assert_eq!(
        phrased_got.instruction_following.name,
        "instruction_following"
    );
    assert_eq!(
        phrased_got.complex_tool_calling.level,
        CapabilityLevel::Weak
    );
    assert_eq!(phrased_got.complex_tool_calling.score, 0.0);
    assert_eq!(
        phrased_got.complex_tool_calling.details,
        "Model does not support tools"
    );
    assert!(!phrased_got.complex_tool_calling.is_unprobed_default());
    assert_eq!(phrased_got.json_output.details, "test");

    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("reread")).expect("json");
    let key = ProbeCache::cache_key("m", "p", DEFAULT_PROBE_EFFORT, PROBE_SUITE_VERSION);
    let stored = &raw["profiles"][&key]["profile"];
    assert!(
        stored["jsonOutput"]["details"]
            .as_str()
            .unwrap_or("")
            .starts_with("Not probed"),
        "{}",
        stored["jsonOutput"]["details"]
    );
    assert_eq!(
        stored["toolCalling"]["details"],
        "Model does not support tools"
    );
    assert_eq!(stored["toolCalling"]["level"], "weak");
    let phrased_key =
        ProbeCache::cache_key("phrased", "p", DEFAULT_PROBE_EFFORT, PROBE_SUITE_VERSION);
    let stored_phrased = &raw["profiles"][&phrased_key]["profile"];
    assert!(
        stored_phrased["instructionFollowing"]["details"]
            .as_str()
            .unwrap_or("")
            .starts_with("Not probed"),
        "{}",
        stored_phrased["instructionFollowing"]["details"]
    );
    assert_eq!(
        stored_phrased["complexToolCalling"]["details"],
        "Model does not support tools"
    );
    assert_eq!(stored_phrased["complexToolCalling"]["level"], "weak");
    assert_eq!(
        raw["profiles"][&key]["probeSuiteVersion"].as_u64(),
        Some(u64::from(PROBE_SUITE_VERSION))
    );
}

#[test]
fn save_keeps_newer_other_model_row() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("probes.json");
    let mut a = ProbeCache::default();
    let mut pa = sample_profile();
    pa.model_id = "a".into();
    a.put(pa).expect("cache id");
    a.save(&path).expect("save a");
    let mut b = ProbeCache::default();
    let mut pb = sample_profile();
    pb.model_id = "b".into();
    b.put(pb).expect("cache id");
    b.save(&path).expect("save b merges a");
    let loaded = ProbeCache::load(&path).expect("load");
    assert!(
        loaded.find_profile("a", "p").is_some(),
        "a must survive b save"
    );
    assert!(loaded.find_profile("b", "p").is_some(), "b must be stored");
}

#[test]
fn load_rejects_oversized_file() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("huge.json");
    let blob = vec![b'x'; 8 * 1024 * 1024 + 1];
    std::fs::write(&path, blob).expect("write");
    let err = ProbeCache::load(&path).expect_err("oversized");
    assert!(err.to_string().contains("too large"), "{err}");
}

#[test]
fn load_missing_file_is_empty() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("missing.json");
    let loaded = ProbeCache::load(&path).expect("missing file");
    assert!(loaded.profiles.is_empty());
}

#[test]
fn load_directory_is_error() {
    let dir = tempfile::tempdir().expect("temp dir");
    let err = ProbeCache::load(dir.path()).expect_err("directory");
    let msg = err.to_string();
    assert!(msg.contains("directory"), "{msg}");
    assert!(
        !msg.contains("os error 21") && !msg.contains("internal error"),
        "must not dump raw Is a directory or Internal: {msg}"
    );
    let err = ProbeCache::default()
        .save(dir.path())
        .expect_err("save directory");
    let msg = err.to_string();
    assert!(msg.contains("directory"), "{msg}");
    assert!(
        !msg.contains("os error 21") && !msg.contains("internal error"),
        "{msg}"
    );
}

#[test]
fn save_under_file_parent_names_the_file() {
    let dir = tempfile::tempdir().expect("temp dir");
    let as_file = dir.path().join("notadir");
    std::fs::write(&as_file, b"nope").expect("file");
    let cache_path = as_file.join("probes.json");
    let err = ProbeCache::default()
        .save(&cache_path)
        .expect_err("parent file");
    let msg = err.to_string();
    assert!(msg.contains("got a file"), "{msg}");
    assert!(msg.contains("notadir"), "{msg}");
    assert!(!msg.contains("os error"), "{msg}");
    let err = ProbeCache::load(&cache_path).expect_err("load parent file");
    let msg = err.to_string();
    assert!(msg.contains("got a file"), "{msg}");
    assert!(!msg.contains("os error"), "{msg}");
}

#[test]
fn load_empty_file_is_empty() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("empty.json");
    std::fs::write(&path, "").expect("write");
    let loaded = ProbeCache::load(&path).expect("empty file");
    assert!(loaded.profiles.is_empty());
    std::fs::write(&path, "  \n").expect("write whitespace");
    let loaded = ProbeCache::load(&path).expect("whitespace file");
    assert!(loaded.profiles.is_empty());
}

#[test]
fn load_empty_object_is_empty() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("empty-object.json");
    std::fs::write(&path, "{}").expect("write");
    let loaded = ProbeCache::load(&path).expect("empty object");
    assert!(loaded.profiles.is_empty());
}

#[test]
fn load_keeps_migrated_profile_when_save_fails() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("probe-cache.json");
    let mut profile = sample_profile();
    profile.tool_calling = ProbeResult {
        name: "tool_calling".to_owned(),
        score: 0.5,
        max_score: 1.0,
        level: CapabilityLevel::Medium,
        details: "Probe failed: LLM error: does not support tools".to_owned(),

        encode_loss: Vec::new(),
    };
    let mut cache = ProbeCache::default();
    cache.put(profile).expect("cache id");
    cache.save(&path).expect("save stale");

    // save() writes path.with_extension("tmp-<pid>"); a directory there blocks rewrite.
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    std::fs::create_dir(tmp).expect("block save tmp");

    let loaded = ProbeCache::load(&path).expect("load still returns migrated rows");
    let got = loaded.get("m", "p").expect("session-correct migrated hit");
    assert_eq!(got.tool_calling.level, CapabilityLevel::Weak);
    assert_eq!(got.tool_calling.score, 0.0);
    assert_eq!(
        got.tool_calling.measured_level(),
        Some(CapabilityLevel::Weak)
    );

    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("reread")).expect("json");
    let key = ProbeCache::cache_key("m", "p", DEFAULT_PROBE_EFFORT, PROBE_SUITE_VERSION);
    let stored = &raw["profiles"][&key]["profile"];
    assert_eq!(
        stored["toolCalling"]["level"], "medium",
        "disk stays unmigrated when save fails"
    );
    assert_eq!(stored["toolCalling"]["score"].as_f64(), Some(0.5));
}

#[test]
fn legacy_json_deserializes_with_defaults() {
    let entry_json = serde_json::json!({
        "profile": sample_profile(),
        "cachedAt": 1,
    });
    let entry: CacheEntry = serde_json::from_value(entry_json).unwrap();
    assert_eq!(entry.reasoning_effort, "unset");
    assert_eq!(entry.probe_suite_version, 1);
    assert!(entry.grader_versions.is_empty());
}

#[test]
fn stale_vision_grader_keeps_tool_calling() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("probe-cache.json");
    let mut cache = ProbeCache::default();
    cache.put(sample_profile()).expect("cache id");
    for entry in cache.profiles.values_mut() {
        entry.grader_versions.insert("vision".into(), 0);
    }
    cache.save(&path).expect("save mixed versions");
    let loaded = ProbeCache::load(&path).expect("load");
    let got = loaded.get("m", "p").expect("hit");
    assert_eq!(got.tool_calling.level, CapabilityLevel::Strong);
    assert_eq!(got.tool_calling.score, 0.9);
    assert!(
        got.vision.is_unprobed_default(),
        "stale vision must reset: {:?}",
        got.vision
    );
    assert_eq!(got.vision.name, "vision");
}

#[test]
fn stale_grader_version_is_current_after_load() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("probe-cache.json");
    let mut cache = ProbeCache::default();
    cache.put(sample_profile()).expect("cache id");
    for entry in cache.profiles.values_mut() {
        entry.grader_versions.insert("vision".into(), 0);
    }
    cache.save(&path).expect("save");
    let loaded = ProbeCache::load(&path).expect("load");
    let entry = loaded.profiles.values().next().expect("entry");
    assert_eq!(
        entry.grader_versions.get("vision").copied(),
        Some(5),
        "migrated vision grader must stay at the current epoch"
    );
    let again = ProbeCache::load(&path).expect("second load");
    let again_entry = again.profiles.values().next().expect("entry");
    assert_eq!(again_entry.grader_versions.get("vision").copied(), Some(5));
    assert!(
        again
            .get("m", "p")
            .expect("hit")
            .vision
            .is_unprobed_default(),
        "second load must not bring back the stale vision score"
    );
}

#[test]
fn stale_vision_grader_v1_resets_only_vision() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("probe-cache.json");
    let mut cache = ProbeCache::default();
    cache.put(sample_profile()).expect("cache id");
    for entry in cache.profiles.values_mut() {
        entry.grader_versions.insert("vision".into(), 1);
    }
    cache.save(&path).expect("save");
    let loaded = ProbeCache::load(&path).expect("load");
    let got = loaded.get("m", "p").expect("hit");
    assert_eq!(got.tool_calling.level, CapabilityLevel::Strong);
    assert!(got.vision.is_unprobed_default(), "{:?}", got.vision);
}

#[test]
fn stale_string_mark_graders_reset_only_those_dims() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("probe-cache.json");
    let mut cache = ProbeCache::default();
    cache.put(sample_profile()).expect("cache id");
    for entry in cache.profiles.values_mut() {
        entry.grader_versions.insert("code_syntax".into(), 1);
        entry.grader_versions.insert("search_replace".into(), 1);
        entry.grader_versions.insert("unified_diff".into(), 2);
    }
    cache.save(&path).expect("save");
    let loaded = ProbeCache::load(&path).expect("load");
    let got = loaded.get("m", "p").expect("hit");
    assert_eq!(got.tool_calling.level, CapabilityLevel::Strong);
    assert!(
        got.code_syntax.is_unprobed_default(),
        "code_syntax epoch 1 must reset: {:?}",
        got.code_syntax
    );
    assert!(
        got.search_replace.is_unprobed_default(),
        "search_replace epoch 1 must reset: {:?}",
        got.search_replace
    );
    assert!(
        got.unified_diff.is_unprobed_default(),
        "unified_diff epoch 2 must reset: {:?}",
        got.unified_diff
    );
    assert_eq!(got.json_output.level, CapabilityLevel::Strong);
}

#[test]
fn stale_unified_diff_grader_v1_resets_only_that_dim() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("probe-cache.json");
    let mut cache = ProbeCache::default();
    cache.put(sample_profile()).expect("cache id");
    for entry in cache.profiles.values_mut() {
        entry.grader_versions.insert("unified_diff".into(), 1);
    }
    cache.save(&path).expect("save");
    let loaded = ProbeCache::load(&path).expect("load");
    let got = loaded.get("m", "p").expect("hit");
    assert_eq!(got.tool_calling.level, CapabilityLevel::Strong);
    assert!(
        got.unified_diff.is_unprobed_default(),
        "{:?}",
        got.unified_diff
    );
}

#[test]
fn stale_max_tokens_compliance_grader_resets_only_that_dim() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("probe-cache.json");
    let mut cache = ProbeCache::default();
    cache.put(sample_profile()).expect("cache id");
    for entry in cache.profiles.values_mut() {
        entry
            .grader_versions
            .insert("max_tokens_compliance".into(), 1);
    }
    cache.save(&path).expect("save");
    let loaded = ProbeCache::load(&path).expect("load");
    let got = loaded.get("m", "p").expect("hit");
    assert_eq!(got.tool_calling.level, CapabilityLevel::Strong);
    assert!(
        got.max_tokens_compliance.is_unprobed_default(),
        "{:?}",
        got.max_tokens_compliance
    );
}

#[test]
fn matrix_profiles_skips_stale_suite_version() {
    let mut cache = ProbeCache::default();
    let mut stale = sample_profile();
    stale.tool_calling.details = "v96".into();
    cache
        .put_with_settings(
            stale,
            "unset",
            PROBE_SUITE_VERSION - 1,
            DEFAULT_SKIP_EXPENSIVE,
            DEFAULT_VISION,
            None,
        )
        .expect("cache id");
    let rows = cache.matrix_profiles("p");
    assert!(
        rows.is_empty(),
        "stale-only suite must not appear: {:?}",
        rows.iter()
            .map(|p| &p.tool_calling.details)
            .collect::<Vec<_>>()
    );
}

#[test]
fn matrix_profiles_skips_stale_full_when_current_policy_exists() {
    let mut cache = ProbeCache::default();
    let mut stale = sample_profile();
    stale.tool_calling.details = "v96".into();
    cache
        .put_with_settings(
            stale,
            "unset",
            PROBE_SUITE_VERSION - 1,
            false,
            DEFAULT_VISION,
            None,
        )
        .expect("cache id");
    let mut current = sample_profile();
    current.tool_calling.details = "policy".into();
    cache
        .put_with_suite(current, canact::SuiteTier::Policy, false, None)
        .expect("cache id");
    let rows = cache.matrix_profiles("p");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].tool_calling.details, "policy");
}

#[test]
fn matrix_profiles_prefers_all_suite() {
    let mut cache = ProbeCache::default();
    let mut policy = sample_profile();
    policy.tool_calling.details = "policy".into();
    cache
        .put_with_suite(policy, canact::SuiteTier::Policy, false, None)
        .expect("cache id");
    let mut all = sample_profile();
    all.tool_calling.details = "all".into();
    cache
        .put_with_suite(all, canact::SuiteTier::All, false, None)
        .expect("cache id");
    let rows = cache.matrix_profiles("p");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].tool_calling.details, "all");
}

#[test]
fn matrix_profiles_collapses_provider_prefixed_model_id() {
    let mut cache = ProbeCache::default();
    let mut policy = sample_profile();
    policy.model_id = "qwen".into();
    policy.provider = "localhost".into();
    policy.tool_calling.details = "policy".into();
    cache
        .put_with_suite(policy, canact::SuiteTier::Policy, false, None)
        .expect("cache id");
    let mut all = sample_profile();
    all.model_id = "localhost/qwen".into();
    all.provider = "localhost".into();
    all.tool_calling.details = "all".into();
    cache
        .put_with_suite(all, canact::SuiteTier::All, false, None)
        .expect("cache id");
    let rows = cache.matrix_profiles("ollama");
    assert_eq!(
        rows.len(),
        1,
        "qwen and localhost/qwen must collapse: {:?}",
        rows.iter().map(|p| &p.model_id).collect::<Vec<_>>()
    );
    assert_eq!(rows[0].tool_calling.details, "all");
}

#[test]
fn matrix_profiles_collapses_openrouter_vendor_prefix() {
    let mut cache = ProbeCache::default();
    let mut policy = sample_profile();
    policy.model_id = "anthropic/claude-3.5-sonnet".into();
    policy.provider = "openrouter".into();
    policy.tool_calling.details = "policy".into();
    cache
        .put_with_suite(policy, canact::SuiteTier::Policy, false, None)
        .expect("cache id");
    let mut all = sample_profile();
    all.model_id = "openrouter/anthropic/claude-3.5-sonnet".into();
    all.provider = "openrouter".into();
    all.tool_calling.details = "all".into();
    cache
        .put_with_suite(all, canact::SuiteTier::All, false, None)
        .expect("cache id");
    let rows = cache.matrix_profiles("openrouter");
    assert_eq!(
        rows.len(),
        1,
        "vendor and openrouter/vendor prefixes must collapse: {:?}",
        rows.iter().map(|p| &p.model_id).collect::<Vec<_>>()
    );
    assert_eq!(rows[0].tool_calling.details, "all");
}

#[test]
fn matrix_profiles_collapses_trailing_space_model_id() {
    let mut cache = ProbeCache::default();
    let mut policy = sample_profile();
    policy.model_id = "llama3.2:3b ".into();
    policy.provider = "ollama".into();
    policy.tool_calling.details = "policy".into();
    cache
        .put_with_suite(policy, canact::SuiteTier::Policy, false, None)
        .expect("cache id");
    let mut all = sample_profile();
    all.model_id = "llama3.2:3b".into();
    all.provider = "ollama".into();
    all.tool_calling.details = "all".into();
    cache
        .put_with_suite(all, canact::SuiteTier::All, false, None)
        .expect("cache id");
    let rows = cache.matrix_profiles("ollama");
    assert_eq!(
        rows.len(),
        1,
        "trailing-space model ids must collapse: {:?}",
        rows.iter().map(|p| &p.model_id).collect::<Vec<_>>()
    );
    assert_eq!(rows[0].tool_calling.details, "all");
}

#[test]
fn matrix_entries_none_includes_every_provider() {
    let mut cache = ProbeCache::default();
    let mut grok = sample_profile();
    grok.model_id = "grok-4".into();
    grok.provider = "grok".into();
    cache
        .put_with_suite(grok, canact::SuiteTier::Policy, false, None)
        .expect("cache id");
    let mut ollama = sample_profile();
    ollama.model_id = "llama3.2:3b".into();
    ollama.provider = "ollama".into();
    cache
        .put_with_suite(ollama, canact::SuiteTier::Policy, false, None)
        .expect("cache id");
    let all = cache.matrix_entries(None);
    assert_eq!(all.len(), 2, "{all:?}");
    assert_eq!(cache.matrix_entries(Some("grok")).len(), 1);
    assert_eq!(cache.matrix_profiles("grok").len(), 1);
}

#[test]
fn find_profile_matches_trailing_space_model_id() {
    let mut cache = ProbeCache::default();
    let mut stored = sample_profile();
    stored.model_id = "llama3.2:3b ".into();
    stored.provider = "ollama".into();
    cache.put(stored).expect("cache id");
    assert!(
        cache.find_profile("llama3.2:3b", "ollama").is_some(),
        "export --model llama3.2:3b must hit a stored trailing-space row"
    );
}

#[test]
fn find_profile_and_advertised_prefers_exact_model_id() {
    let mut cache = ProbeCache::default();
    let mut spaced = sample_profile();
    spaced.model_id = "llama3.2:3b ".into();
    spaced.provider = "ollama".into();
    spaced.tool_calling.details = "spaced".into();
    cache
        .put_with_suite(spaced, canact::SuiteTier::Policy, false, None)
        .expect("cache id");
    // `put` trims. Old cache files can still hold the trailing space.
    {
        let entry = cache.profiles.values_mut().next().expect("spaced row");
        entry.profile.model_id = "llama3.2:3b ".into();
        entry.cached_at = entry.cached_at.saturating_add(60);
    }
    let mut exact = sample_profile();
    exact.model_id = "llama3.2:3b".into();
    exact.provider = "ollama".into();
    exact.tool_calling.details = "exact".into();
    cache
        .put_with_suite(exact, canact::SuiteTier::All, false, None)
        .expect("cache id");
    let (got, _) = cache
        .find_profile_and_advertised("llama3.2:3b", "ollama")
        .expect("row");
    assert_eq!(
        got.tool_calling.details, "exact",
        "trimmed --model must not lose the exact-id row to a newer spaced alias"
    );
}

#[test]
fn suite_all_key_is_isolated_from_full() {
    let mut cache = ProbeCache::default();
    cache
        .put_with_suite(sample_profile(), canact::SuiteTier::All, false, None)
        .expect("cache id");
    assert!(
        cache
            .get_with_suite("m", "p", canact::SuiteTier::All, false, None)
            .is_some()
    );
    assert!(
        cache.get("m", "p").is_none(),
        "full default must not return an all-suite row"
    );
    assert!(
        cache.get_with_knobs("m", "p", true, false, None).is_none(),
        "policy must not return an all-suite row"
    );
}
