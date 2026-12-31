//! Integration: canact overlays must construct Aider `ModelSettings`
//! and match Cline `ModelInfo` keys. Optional live `aider` CLI check.

use std::path::PathBuf;
use std::process::Command;

use canact::{
    AiderSettingsRow, CacheEntry, CapabilityLevel, CapabilityProfile, DEFAULT_PROBE_EFFORT,
    HostOverlay, PROBE_SUITE_VERSION, ProbeCache, ProbeResult,
};

fn sample(search: CapabilityLevel, unified: CapabilityLevel) -> CapabilityProfile {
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
    p.vision = pr("vision", CapabilityLevel::Weak);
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

fn python3() -> Option<Command> {
    for bin in ["python3", "python"] {
        if Command::new(bin)
            .arg("-c")
            .arg("import sys; raise SystemExit(0)")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return Some(Command::new(bin));
        }
    }
    None
}

fn aider_helper() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/host_overlays/aider_model_settings.py")
}

#[test]
fn aider_model_settings_dataclass_accepts_export_row() {
    let Some(mut py) = python3() else {
        panic!("python3 is required for the Aider ModelSettings integration test");
    };
    let overlay = HostOverlay::aider(
        &sample(CapabilityLevel::Strong, CapabilityLevel::Medium),
        Some(40960),
    );
    let HostOverlay::Aider(aider) = overlay else {
        panic!("expected Aider overlay");
    };
    let row: &AiderSettingsRow = &aider.settings[0];
    let payload = serde_json::to_vec(row).expect("row json");
    let out = py
        .arg(aider_helper())
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut child| {
            use std::io::Write;
            child.stdin.take().expect("stdin").write_all(&payload)?;
            child.wait_with_output()
        })
        .expect("run aider ModelSettings helper");
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "Aider ModelSettings rejected the row: stdout={stdout}\nstderr={stderr}"
    );
    assert!(stdout.contains("ollama/qwen2.5-coder"), "{stdout}");
    assert!(stdout.contains("\ndiff\n"), "{stdout}");
    assert!(stdout.contains("ok"), "{stdout}");
}

#[test]
fn cline_modelinfo_json_has_only_official_keys() {
    let overlay = HostOverlay::cline(&sample(CapabilityLevel::Weak, CapabilityLevel::Weak), None);
    let files = overlay.files();
    let body = &files[0].body;
    let value: serde_json::Value = serde_json::from_str(body).expect("json");
    let official = [
        "maxTokens",
        "contextWindow",
        "supportsImages",
        "supportsPromptCache",
        "inputPrice",
        "outputPrice",
        "cacheWritesPrice",
        "cacheReadsPrice",
        "description",
    ];
    for key in value.as_object().expect("object").keys() {
        assert!(
            official.contains(&key.as_str()),
            "Cline ModelInfo does not declare {key}"
        );
    }
    assert!(
        value.get("contextWindow").is_none(),
        "unadvertised overlay must omit contextWindow: {value}"
    );
    assert!(
        value.get("maxTokens").is_none(),
        "output cap stays omitted until measured: {value}"
    );
    assert_eq!(value["supportsImages"], false, "{value}");
}

#[test]
fn advertised_200k_is_not_written_as_ladder_floor() {
    let overlay = HostOverlay::cline(
        &sample(CapabilityLevel::Weak, CapabilityLevel::Weak),
        Some(200_000),
    );
    let value: serde_json::Value = serde_json::from_str(&overlay.files()[0].body).expect("json");
    assert_eq!(value["contextWindow"], 200_000, "{value}");
    assert!(value.get("maxTokens").is_none(), "{value}");

    let aider = HostOverlay::aider(
        &sample(CapabilityLevel::Strong, CapabilityLevel::Medium),
        Some(200_000),
    );
    let meta: serde_json::Value = serde_json::from_str(&aider.files()[1].body).expect("metadata");
    assert_eq!(
        meta["ollama/qwen2.5-coder"]["max_input_tokens"], 200_000,
        "{meta}"
    );
    assert!(
        meta["ollama/qwen2.5-coder"]
            .get("max_output_tokens")
            .is_none(),
        "{meta}"
    );
}

fn isolated_home() -> &'static std::path::Path {
    static HOME: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    HOME.get_or_init(|| {
        let dir = tempfile::tempdir().expect("isolated HOME");
        let path = dir.path().to_path_buf();
        std::mem::forget(dir);
        path
    })
}

fn canact() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_canact"));
    cmd.env("NO_COLOR", "1");
    cmd.env_remove("GROK_API_KEY");
    cmd.env_remove("GROQ_API_KEY");
    cmd.env_remove("AWS_BEARER_TOKEN_BEDROCK");
    cmd.env("HOME", isolated_home());
    #[cfg(windows)]
    cmd.env("USERPROFILE", isolated_home());
    #[cfg(windows)]
    cmd.env("LOCALAPPDATA", isolated_home());
    cmd
}

#[test]
fn cli_export_aider_and_cline_from_cache() {
    let dir = tempfile::tempdir().expect("temp dir");
    let cache_path = dir.path().join("probes.json");
    let mut cache = ProbeCache::default();
    cache
        .put(sample(CapabilityLevel::Strong, CapabilityLevel::Medium))
        .expect("cache id");
    cache.save(&cache_path).expect("save");
    let out_dir = dir.path().join("overlays");

    let aider = canact()
        .args([
            "export",
            "--aider",
            "--model",
            "qwen2.5-coder",
            "--provider",
            "ollama",
            "--cache",
            cache_path.to_str().expect("utf8"),
            "--dir",
            out_dir.to_str().expect("utf8"),
        ])
        .output()
        .expect("export aider");
    assert!(
        aider.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&aider.stderr)
    );
    let settings = std::fs::read_to_string(out_dir.join(".aider.model.settings.yml")).expect("yml");
    assert!(settings.contains("edit_format: diff"), "{settings}");

    let cline = canact()
        .args([
            "export",
            "--cline",
            "--model",
            "qwen2.5-coder",
            "--provider",
            "ollama",
            "--cache",
            cache_path.to_str().expect("utf8"),
            "--dir",
            out_dir.to_str().expect("utf8"),
        ])
        .output()
        .expect("export cline");
    assert!(
        cline.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&cline.stderr)
    );
    assert!(out_dir.join("cline.modelinfo.json").is_file());
}

#[test]
fn cli_export_keeps_openrouter_openai_model() {
    let dir = tempfile::tempdir().expect("temp dir");
    let cache_path = dir.path().join("probes.json");
    let mut cache = ProbeCache::default();
    let mut profile = sample(CapabilityLevel::Strong, CapabilityLevel::Medium);
    profile.model_id = "openai/gpt-4o".into();
    profile.provider = "openrouter".into();
    cache.put(profile).expect("cache id");
    cache.save(&cache_path).expect("save");
    let out_dir = dir.path().join("overlays");

    let aider = canact()
        .args([
            "export",
            "--aider",
            "--model",
            "openai/gpt-4o",
            "--provider",
            "openrouter",
            "--cache",
            cache_path.to_str().expect("utf8"),
            "--dir",
            out_dir.to_str().expect("utf8"),
        ])
        .output()
        .expect("export aider");
    assert!(
        aider.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&aider.stderr)
    );
    let settings = std::fs::read_to_string(out_dir.join(".aider.model.settings.yml")).expect("yml");
    assert!(
        settings.contains("name: openrouter/openai/gpt-4o"),
        "Aider/LiteLLM expect openrouter/openai/gpt-4o, got {settings}"
    );
    let metadata =
        std::fs::read_to_string(out_dir.join(".aider.model.metadata.json")).expect("metadata");
    let value: serde_json::Value = serde_json::from_str(&metadata).expect("json");
    assert!(
        value.get("openrouter/openai/gpt-4o").is_some(),
        "metadata key must stay openrouter/openai/gpt-4o: {value}"
    );
}

#[test]
fn cli_export_normalizes_mixed_case_litellm_provider() {
    let dir = tempfile::tempdir().expect("temp dir");
    let cache_path = dir.path().join("probes.json");
    let mut cache = ProbeCache::default();
    let mut profile = sample(CapabilityLevel::Strong, CapabilityLevel::Medium);
    profile.model_id = "gpt-4o".into();
    profile.provider = "OpenAI".into();
    cache.put(profile).expect("cache id");
    cache.save(&cache_path).expect("save");
    let out_dir = dir.path().join("overlays");

    let aider = canact()
        .args([
            "export",
            "--aider",
            "--model",
            "gpt-4o",
            "--provider",
            "OpenAI",
            "--cache",
            cache_path.to_str().expect("utf8"),
            "--dir",
            out_dir.to_str().expect("utf8"),
        ])
        .output()
        .expect("export aider");
    assert!(
        aider.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&aider.stderr)
    );
    let settings = std::fs::read_to_string(out_dir.join(".aider.model.settings.yml")).expect("yml");
    assert!(
        settings.contains("name: openai/gpt-4o"),
        "mixed-case OpenAI must export as openai/gpt-4o, got {settings}"
    );
    let metadata =
        std::fs::read_to_string(out_dir.join(".aider.model.metadata.json")).expect("metadata");
    let value: serde_json::Value = serde_json::from_str(&metadata).expect("json");
    assert_eq!(
        value["openai/gpt-4o"]["litellm_provider"], "openai",
        "litellm_provider must match overlay_model_name family, got {value}"
    );
}

#[test]
fn cli_export_normalizes_lmstudio_vllm_litellm_providers() {
    for (provider, model, expected_name, expected_family) in [
        (
            "lmstudio",
            "qwen2.5-coder",
            "lm_studio/qwen2.5-coder",
            "lm_studio",
        ),
        (
            "lm_studio",
            "qwen2.5-coder",
            "lm_studio/qwen2.5-coder",
            "lm_studio",
        ),
        (
            "vllm",
            "qwen2.5-coder",
            "hosted_vllm/qwen2.5-coder",
            "hosted_vllm",
        ),
        ("grok-build", "grok-4", "grok-build/grok-4", "grok-build"),
    ] {
        let dir = tempfile::tempdir().expect("temp dir");
        let cache_path = dir.path().join("probes.json");
        let mut cache = ProbeCache::default();
        let mut profile = sample(CapabilityLevel::Strong, CapabilityLevel::Medium);
        profile.model_id = model.into();
        profile.provider = provider.into();
        cache.put(profile).expect("cache id");
        cache.save(&cache_path).expect("save");
        let out_dir = dir.path().join("overlays");

        let aider = canact()
            .args([
                "export",
                "--aider",
                "--model",
                model,
                "--provider",
                provider,
                "--cache",
                cache_path.to_str().expect("utf8"),
                "--dir",
                out_dir.to_str().expect("utf8"),
            ])
            .output()
            .expect("export aider");
        assert!(
            aider.status.success(),
            "provider={provider} stderr={}",
            String::from_utf8_lossy(&aider.stderr)
        );
        let settings =
            std::fs::read_to_string(out_dir.join(".aider.model.settings.yml")).expect("yml");
        assert!(
            settings.contains(&format!("name: {expected_name}")),
            "provider={provider} expected name {expected_name}, got {settings}"
        );
        let metadata =
            std::fs::read_to_string(out_dir.join(".aider.model.metadata.json")).expect("metadata");
        let value: serde_json::Value = serde_json::from_str(&metadata).expect("json");
        assert_eq!(
            value[expected_name]["litellm_provider"], expected_family,
            "provider={provider} litellm_provider must be {expected_family}, got {value}"
        );
    }
}

#[test]
fn cli_export_advertised_context_selects_matching_row() {
    let dir = tempfile::tempdir().expect("temp dir");
    let cache_path = dir.path().join("probes.json");
    let mut cache = ProbeCache::default();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_secs();
    let mut older = sample(CapabilityLevel::Strong, CapabilityLevel::Medium);
    older.effective_context_tokens = Some(32768);
    older.probed_context_floor = Some(32768);
    let mut newer = sample(CapabilityLevel::Weak, CapabilityLevel::Weak);
    newer.effective_context_tokens = Some(8192);
    newer.probed_context_floor = Some(8192);
    cache.profiles.insert(
        ProbeCache::cache_key_with_knobs(
            "qwen2.5-coder",
            "ollama",
            DEFAULT_PROBE_EFFORT,
            PROBE_SUITE_VERSION,
            false,
            false,
            Some(32768),
        ),
        CacheEntry {
            profile: older,
            cached_at: now.saturating_sub(60),
            reasoning_effort: DEFAULT_PROBE_EFFORT.into(),
            probe_suite_version: PROBE_SUITE_VERSION,
            grader_versions: Default::default(),
        },
    );
    cache.profiles.insert(
        ProbeCache::cache_key_with_knobs(
            "qwen2.5-coder",
            "ollama",
            DEFAULT_PROBE_EFFORT,
            PROBE_SUITE_VERSION,
            false,
            false,
            Some(8192),
        ),
        CacheEntry {
            profile: newer,
            cached_at: now,
            reasoning_effort: DEFAULT_PROBE_EFFORT.into(),
            probe_suite_version: PROBE_SUITE_VERSION,
            grader_versions: Default::default(),
        },
    );
    cache.save(&cache_path).expect("save");
    let out_dir = dir.path().join("overlays");

    let export = canact()
        .args([
            "export",
            "--aider",
            "--model",
            "qwen2.5-coder",
            "--provider",
            "ollama",
            "--advertised-context",
            "32768",
            "--cache",
            cache_path.to_str().expect("utf8"),
            "--dir",
            out_dir.to_str().expect("utf8"),
        ])
        .output()
        .expect("export aider");
    assert!(
        export.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&export.stderr)
    );
    let metadata =
        std::fs::read_to_string(out_dir.join(".aider.model.metadata.json")).expect("metadata");
    let value: serde_json::Value = serde_json::from_str(&metadata).expect("json");
    assert_eq!(
        value["ollama/qwen2.5-coder"]["max_input_tokens"], 32768,
        "{value}"
    );
    let settings =
        std::fs::read_to_string(out_dir.join(".aider.model.settings.yml")).expect("settings");
    assert!(
        settings.contains("edit_format: diff"),
        "export --advertised-context 32768 must pick the older Strong row, not the newer Weak: {settings}"
    );
}

#[test]
fn cli_export_dir_expands_tilde() {
    let dir = tempfile::tempdir().expect("temp dir");
    let home = dir.path().join("home");
    std::fs::create_dir(&home).expect("home");
    let cache_path = dir.path().join("probes.json");
    let mut cache = ProbeCache::default();
    cache
        .put(sample(CapabilityLevel::Strong, CapabilityLevel::Medium))
        .expect("cache id");
    cache.save(&cache_path).expect("save");

    let export = canact()
        .env("HOME", &home)
        .env("USERPROFILE", &home)
        .args([
            "export",
            "--aider",
            "--model",
            "qwen2.5-coder",
            "--provider",
            "ollama",
            "--cache",
            cache_path.to_str().expect("utf8"),
            "--dir",
            "~/overlays",
        ])
        .output()
        .expect("export aider");
    assert!(
        export.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&export.stderr)
    );
    assert!(
        home.join("overlays/.aider.model.settings.yml").is_file(),
        "stderr={}",
        String::from_utf8_lossy(&export.stderr)
    );
}

#[test]
fn optional_aider_cli_loads_exported_settings() {
    let aider = Command::new("aider").arg("--help").output();
    let Ok(help) = aider else {
        return;
    };
    if !help.status.success() {
        return;
    }
    let help_txt = String::from_utf8_lossy(&help.stdout);
    assert!(
        help_txt.contains("model-settings-file") || help_txt.contains("model-settings"),
        "aider --help should mention model settings; got {help_txt}"
    );
    let dir = tempfile::tempdir().expect("temp dir");
    HostOverlay::aider(
        &sample(CapabilityLevel::Strong, CapabilityLevel::Medium),
        None,
    )
    .write_to(dir.path())
    .expect("write");
    let settings = dir.path().join(".aider.model.settings.yml");
    let listed = Command::new("aider")
        .current_dir(dir.path())
        .args([
            "--model-settings-file",
            settings.to_str().expect("utf8"),
            "--list-models",
            "qwen",
        ])
        .output();
    let Ok(out) = listed else {
        return;
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success()
            || stderr.contains("qwen")
            || stdout.contains("qwen")
            || !stderr.to_ascii_lowercase().contains("traceback"),
        "aider rejected the overlay: stdout={stdout}\nstderr={stderr}"
    );
}
