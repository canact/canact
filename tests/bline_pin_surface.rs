//! Compile surface for Bline's pin: `default-features = false`
//! plus optional `runtime`. Overlay / MCP types must not be named here.
//! `cargo test --locked` (no `cli`) is the proof.
//! Catalog parsers are proved by `cargo test --locked --features runtime`,
//! which does not enable `openai`.

use canact::{CapabilityProfile, ProbeCache, ProbeError};

#[test]
fn bline_pin_sees_profile_and_cache() {
    let cache = ProbeCache::default();
    assert!(cache.find_profile("missing", "none").is_none());
    assert_eq!(
        std::any::type_name::<CapabilityProfile>(),
        "canact::types::CapabilityProfile"
    );
    let p = CapabilityProfile::unprobed("m", "p");
    assert_eq!(p.model_id, "m");
    assert_eq!(p.max_output_tokens, None);
}

#[test]
fn bline_pin_sees_not_found_classifier() {
    assert!(matches!(
        ProbeError::from_http(404, "missing"),
        Some(ProbeError::NotFound(_))
    ));
    assert!(ProbeError::not_found_from_body("invalid json schema").is_none());
    assert!(matches!(
        ProbeError::not_found_from_message("provider: unknown model"),
        Some(ProbeError::NotFound(_))
    ));
    assert!(matches!(
        ProbeError::not_found_from_message(
            "Model not found. Pull it first with: ollama pull llama3"
        ),
        Some(ProbeError::NotFound(_))
    ));
    assert!(matches!(
        ProbeError::not_found_from_message("HTTP 404 Not Found: not found"),
        Some(ProbeError::NotFound(_))
    ));
    assert!(ProbeError::not_found_from_message("invalid json schema").is_none());
    assert!(ProbeError::not_found_from_message("HTTP 400 Bad Request: bad json").is_none());
    let connect = ProbeError::unreachable("failed to connect: tcp");
    assert!(connect.is_connect());
    assert!(connect.to_string().contains("failed to connect:"));
    assert!(!ProbeError::Transient("failed to connect: tcp".into()).is_connect());
}

#[cfg(feature = "runtime")]
#[test]
fn bline_pin_sees_runtime_host_helpers() {
    let _ = canact::strip_think_blocks;
    let _ = canact::finish_from_reason;
    assert_eq!(canact::strip_think_blocks("<think>hid</think>ok"), "ok");
    assert_eq!(
        canact::finish_from_reason("length"),
        canact::ProbeFinish::Length
    );
    let resp = canact::ProbeResponse::from_host_text("<think>hid</think>ok", "length");
    assert_eq!(resp.text, "ok");
    assert_eq!(resp.finish, canact::ProbeFinish::Length);
    assert_eq!(resp.usage, None);
}

#[cfg(all(feature = "runtime", not(feature = "openai")))]
#[test]
fn bline_pin_parses_catalog_json_without_openai() {
    let model = serde_json::json!({
        "id": "grok-4.6",
        "context_window": "500000",
        "architecture": { "input_modalities": ["text", "image"] }
    });
    assert_eq!(
        canact::advertised_context_from_model_object(&model),
        Some(500_000)
    );
    assert_eq!(canact::vision_from_model_object(&model), Some(true));
    let text_only = serde_json::json!({
        "architecture": { "input_modalities": ["text"] }
    });
    assert_eq!(canact::vision_from_model_object(&text_only), None);

    let show = serde_json::json!({
        "model_info": { "llama.context_length": 8192 },
        "details": { "families": ["clip"] }
    });
    assert_eq!(
        canact::advertised_context_from_ollama_show(&show),
        Some(8192)
    );
    assert_eq!(canact::vision_from_ollama_show(&show), Some(true));

    let body = serde_json::json!({
        "data": [
            { "id": "a", "context_length": 4096 },
            { "id": "b", "max_input_tokens": 0 },
            { "context_length": 100 }
        ]
    });
    let listed = canact::listed_models_from_body(&body);
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0].id, "a");
    assert_eq!(listed[0].advertised_context_tokens, Some(4096));
    assert_eq!(listed[0].supports_vision, None);
    assert_eq!(listed[1].id, "b");
    assert_eq!(listed[1].advertised_context_tokens, None);
}
