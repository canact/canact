//! Catalog JSON parsers. Feature `runtime`. No HTTP client.
//!
//! A host that already fetched a model object reads
//! `advertised_context_tokens` and `supports_vision` here.
//! `list_models` stays on feature `openai`.

use serde_json::Value;

/// One row from a `/models` body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListedModel {
    /// Provider model id.
    pub id: String,
    /// Catalog window when the host sent one.
    pub advertised_context_tokens: Option<u32>,
    /// `Some(true)` when the host lists image input. Absence stays `None`.
    pub supports_vision: Option<bool>,
}

/// Key order for [`advertised_context_from_model_object`].
///
/// Earlier keys win. This slice is the only copy of the order.
pub const ADVERTISED_CONTEXT_KEYS: &[&str] = &[
    "max_model_len",
    "context_length",
    "n_ctx_train",
    "max_context_length",
    "max_input_tokens",
    "context_window",
    "inputTokenLimit",
];

/// Catalog window from a `/models` object.
///
/// First positive `u32` in [`ADVERTISED_CONTEXT_KEYS`] wins.
/// Zero and other non-positive values fall through.
pub fn advertised_context_from_model_object(model: &Value) -> Option<u32> {
    ADVERTISED_CONTEXT_KEYS
        .iter()
        .copied()
        .find_map(|key| json_positive_u32(model.get(key)))
        .or_else(|| json_positive_u32(model.pointer("/meta/n_ctx")))
        .or_else(|| json_positive_u32(model.pointer("/meta/n_ctx_train")))
}

/// `Some(true)` when `/models` lists image input. Never `Some(false)`.
pub fn vision_from_model_object(model: &Value) -> Option<bool> {
    let modalities = model
        .pointer("/architecture/input_modalities")
        .and_then(Value::as_array)?;
    modalities
        .iter()
        .any(|m| {
            matches!(
                m.as_str().map(str::to_ascii_lowercase).as_deref(),
                Some("image" | "vision")
            )
        })
        .then_some(true)
}

/// Catalog window from Ollama `/api/show`.
pub fn advertised_context_from_ollama_show(show: &Value) -> Option<u32> {
    json_positive_u32(show.get("context_length")).or_else(|| {
        let info = show.get("model_info")?.as_object()?;
        info.iter().find_map(|(key, val)| {
            key.ends_with("context_length")
                .then(|| json_positive_u32(Some(val)))
                .flatten()
        })
    })
}

/// Vision prior from Ollama `/api/show`. Never `Some(false)`.
///
/// A `capabilities` entry that is exactly `vision` after ASCII
/// lowercase wins. Otherwise a `details.families` substring of
/// `vision` or `clip`.
pub fn vision_from_ollama_show(show: &Value) -> Option<bool> {
    capabilities_vision(show).or_else(|| families_vision(show))
}

fn capabilities_vision(show: &Value) -> Option<bool> {
    let capabilities = show.get("capabilities").and_then(Value::as_array)?;
    capabilities
        .iter()
        .any(|cap| {
            matches!(
                cap.as_str().map(str::to_ascii_lowercase).as_deref(),
                Some("vision")
            )
        })
        .then_some(true)
}

fn families_vision(show: &Value) -> Option<bool> {
    show.pointer("/details/families")
        .and_then(Value::as_array)
        .and_then(|families| {
            families
                .iter()
                .any(|f| {
                    matches!(
                        f.as_str().map(str::to_ascii_lowercase).as_deref(),
                        Some(name) if name.contains("vision") || name.contains("clip")
                    )
                })
                .then_some(true)
        })
}

/// Match a listed row to the probe model id.
pub fn advertised_context_for_model(models: &[ListedModel], model_id: &str) -> Option<u32> {
    models
        .iter()
        .find(|model| model.id == model_id)
        .and_then(|model| model.advertised_context_tokens)
}

/// Rows from a `/models` JSON body the host already fetched.
///
/// A `data` array, else a `models` array, else one object with `id`.
/// This does not dial HTTP.
pub fn listed_models_from_body(body: &Value) -> Vec<ListedModel> {
    if let Some(rows) = body.get("data").and_then(Value::as_array) {
        return rows.iter().filter_map(listed_model_from_object).collect();
    }
    if let Some(rows) = body.get("models").and_then(Value::as_array) {
        return rows
            .iter()
            .filter_map(listed_model_from_models_row)
            .collect();
    }
    listed_model_from_object(body).into_iter().collect()
}

fn listed_model(model: &Value, id: String) -> ListedModel {
    ListedModel {
        id,
        advertised_context_tokens: advertised_context_from_model_object(model),
        supports_vision: vision_from_model_object(model),
    }
}

fn listed_model_from_object(model: &Value) -> Option<ListedModel> {
    let id = model
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())?;
    Some(listed_model(model, id.to_owned()))
}

fn listed_model_from_models_row(model: &Value) -> Option<ListedModel> {
    let id = models_row_id(model.get("id")).or_else(|| models_row_id(model.get("name")))?;
    Some(listed_model(model, id))
}

fn models_row_id(value: Option<&Value>) -> Option<String> {
    let raw = value.and_then(Value::as_str).filter(|id| !id.is_empty())?;
    let id = raw.strip_prefix("models/").unwrap_or(raw);
    (!id.is_empty()).then(|| id.to_owned())
}

fn json_positive_u32(value: Option<&Value>) -> Option<u32> {
    let n = match value? {
        Value::Number(num) => num.as_u64().or_else(|| {
            num.as_f64()
                .filter(|f| f.is_finite() && *f > 0.0)
                .map(|f| f as u64)
        })?,
        Value::String(s) => s.parse().ok()?,
        _ => return None,
    };
    u32::try_from(n).ok().filter(|n| *n > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advertised_context_reads_string_window_and_drops_zero() {
        let model = serde_json::json!({"id": "grok-4.6", "context_window": "500000"});
        assert_eq!(advertised_context_from_model_object(&model), Some(500_000));
        let anthropic = serde_json::json!({"id": "claude", "max_input_tokens": 200_000});
        assert_eq!(
            advertised_context_from_model_object(&anthropic),
            Some(200_000)
        );
        let zero = serde_json::json!({"max_input_tokens": 0, "context_length": "0"});
        assert_eq!(advertised_context_from_model_object(&zero), None);
    }

    #[test]
    fn vision_is_true_only_for_image_or_vision() {
        let image = serde_json::json!({
            "architecture": { "input_modalities": ["text", "Image"] }
        });
        assert_eq!(vision_from_model_object(&image), Some(true));
        let text = serde_json::json!({
            "architecture": { "input_modalities": ["text"] }
        });
        assert_eq!(vision_from_model_object(&text), None);
        assert_eq!(vision_from_model_object(&serde_json::json!({})), None);
    }

    #[test]
    fn ollama_show_reads_model_info_and_family_substring() {
        let show = serde_json::json!({
            "model_info": { "llama.context_length": 8192 },
            "details": { "families": ["llava-vision"] }
        });
        assert_eq!(advertised_context_from_ollama_show(&show), Some(8192));
        assert_eq!(vision_from_ollama_show(&show), Some(true));
        let top = serde_json::json!({"context_length": 4096, "details": {"families": ["llama"]}});
        assert_eq!(advertised_context_from_ollama_show(&top), Some(4096));
        assert_eq!(vision_from_ollama_show(&top), None);
    }

    #[test]
    fn listed_models_from_body_skips_blank_ids() {
        let body = serde_json::json!({
            "data": [
                { "id": "a", "context_length": 4096, "architecture": { "input_modalities": ["vision"] } },
                { "id": "", "context_length": 100 },
                { "context_length": 100 }
            ]
        });
        let listed = listed_models_from_body(&body);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, "a");
        assert_eq!(listed[0].advertised_context_tokens, Some(4096));
        assert_eq!(listed[0].supports_vision, Some(true));
        assert_eq!(advertised_context_for_model(&listed, "a"), Some(4096));
        let one = serde_json::json!({"id": "solo", "context_length": 1024});
        assert_eq!(listed_models_from_body(&one)[0].id, "solo");
        assert!(listed_models_from_body(&serde_json::json!({"data": []})).is_empty());
    }

    #[test]
    fn advertised_context_reads_vllm_and_llamacpp() {
        let cases: &[(&str, Option<u32>)] = &[
            (
                r#"{"id":"Qwen/Qwen3-0.6B","max_model_len":8192}"#,
                Some(8192),
            ),
            (r#"{"id":"llama","n_ctx_train":131072}"#, Some(131_072)),
            (r#"{"id":"m","max_context_length":32768}"#, Some(32_768)),
            (r#"{"max_model_len":0,"context_length":8192}"#, Some(8192)),
            (
                r#"{"max_model_len":8192,"context_length":32768}"#,
                Some(8192),
            ),
            (
                r#"{"max_model_len":"0","n_ctx_train":"131072"}"#,
                Some(131_072),
            ),
            (r#"{"max_model_len":"8192"}"#, Some(8192)),
            (r#"{"max_model_len":-1,"context_window":4096}"#, Some(4096)),
            (r#"{"max_model_len":8192.9}"#, Some(8192)),
            (
                r#"{"max_model_len":0.5,"inputTokenLimit":1024}"#,
                Some(1024),
            ),
            (
                r#"{"max_model_len":5000000000,"context_length":8192}"#,
                Some(8192),
            ),
            (r#"{"max_model_len":null,"context_length":100}"#, Some(100)),
            (r#"{"inputTokenLimit":1048576}"#, Some(1_048_576)),
            (
                r#"{"context_length":4096,"inputTokenLimit":1048576}"#,
                Some(4096),
            ),
            (
                r#"{"context_length":4096,"max_input_tokens":200000}"#,
                Some(4096),
            ),
            (
                r#"{"context_length":4096,"context_window":128000}"#,
                Some(4096),
            ),
            (
                r#"{"context_length":4096,"n_ctx_train":131072}"#,
                Some(4096),
            ),
            (
                r#"{"max_input_tokens":200000,"context_window":128000}"#,
                Some(200_000),
            ),
            (
                r#"{"max_model_len":8192,"max_input_tokens":200000}"#,
                Some(8192),
            ),
            (
                r#"{"max_model_len":8192,"context_window":128000}"#,
                Some(8192),
            ),
            (
                r#"{"n_ctx_train":131072,"context_window":8192}"#,
                Some(131_072),
            ),
            (
                r#"{"n_ctx_train":131072,"max_input_tokens":200000}"#,
                Some(131_072),
            ),
            (
                r#"{"max_context_length":32768,"context_window":8192}"#,
                Some(32_768),
            ),
            (
                r#"{"max_context_length":32768,"max_input_tokens":200000}"#,
                Some(32_768),
            ),
            (r#"{"n_ctx":4096}"#, None),
            (r#"{"n_ctx":4096,"context_window":8192}"#, Some(8192)),
            (r#"{"meta":{"n_ctx":4096}}"#, Some(4096)),
            (r#"{"meta":{"n_ctx_train":131072}}"#, Some(131_072)),
            (r#"{"meta":{"n_ctx":0},"n_ctx_train":8192}"#, Some(8192)),
            (
                r#"{"context_window":8192,"meta":{"n_ctx":4096}}"#,
                Some(8192),
            ),
            (r#"{"meta":{"n_ctx":-1,"n_ctx_train":2048}}"#, Some(2048)),
            (r#"{"outputTokenLimit":65536}"#, None),
        ];
        for &(body, want) in cases {
            let model = serde_json::from_str(body).expect("json");
            assert_eq!(advertised_context_from_model_object(&model), want, "{body}");
        }
        let listed = listed_models_from_body(
            &serde_json::json!({"data":[{"id":"Qwen/Qwen3-0.6B","max_model_len":8192}]}),
        );
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, "Qwen/Qwen3-0.6B");
        assert_eq!(listed[0].advertised_context_tokens, Some(8192));
        assert_eq!(listed[0].supports_vision, None);
    }

    #[test]
    fn advertised_context_key_order_is_the_walk_list() {
        let expected: &[&str] = &[
            "max_model_len",
            "context_length",
            "n_ctx_train",
            "max_context_length",
            "max_input_tokens",
            "context_window",
            "inputTokenLimit",
        ];
        assert_eq!(ADVERTISED_CONTEXT_KEYS, expected);

        let mut fields = serde_json::Map::new();
        for (i, key) in expected.iter().copied().enumerate() {
            assert!(
                fields
                    .insert(key.to_owned(), serde_json::json!(i + 1))
                    .is_none(),
                "{key}"
            );
        }
        assert!(
            fields
                .insert("n_ctx".to_owned(), serde_json::json!(99))
                .is_none()
        );
        let mut model = serde_json::Value::Object(fields);
        for (i, key) in expected.iter().copied().enumerate() {
            assert_eq!(
                advertised_context_from_model_object(&model),
                Some((i + 1) as u32),
                "{key}"
            );
            assert!(
                model.as_object_mut().expect("object").remove(key).is_some(),
                "{key}"
            );
        }
        assert_eq!(advertised_context_from_model_object(&model), None);
        assert_eq!(model["n_ctx"], serde_json::json!(99));

        let prod = include_str!("catalog.rs")
            .split("mod tests")
            .next()
            .expect("production");
        let const_at = prod.find("const ADVERTISED_CONTEXT_KEYS").expect("const");
        assert!(
            !prod[..const_at].contains("max_model_len"),
            "key names must not linger above the const"
        );
        let fn_at = prod
            .find("fn advertised_context_from_model_object")
            .expect("fn");
        let body_end = prod[fn_at..]
            .find("fn vision_from_model_object")
            .expect("vision fn");
        let body = &prod[fn_at..fn_at + body_end];
        assert!(
            body.contains("ADVERTISED_CONTEXT_KEYS"),
            "walk must use the const, got {body}"
        );
        assert_eq!(body.matches("model.get(").count(), 1, "{body}");
        let slice_end = prod[const_at..].find("];").expect("slice");
        let slice = &prod[const_at..const_at + slice_end];
        for key in expected {
            let needle = format!("\"{key}\"");
            assert_eq!(
                slice.matches(needle.as_str()).count(),
                1,
                "{key} in {slice}"
            );
        }
    }

    #[test]
    fn listed_models_reads_gemini_and_ollama_tags() {
        let cases: &[(&str, Option<&str>, Option<u32>)] = &[
            (
                r#"{"models":[{"name":"models/gemini-2.5-flash","inputTokenLimit":1048576}]}"#,
                Some("gemini-2.5-flash"),
                Some(1_048_576),
            ),
            (
                r#"{"models":[{"name":"qwen3:8b"}]}"#,
                Some("qwen3:8b"),
                None,
            ),
            (
                r#"{"models":[{"name":"models/foo/bar"}]}"#,
                Some("foo/bar"),
                None,
            ),
            (
                r#"{"models":[{"name":"models/models/gemini-2.5-flash"}]}"#,
                Some("models/gemini-2.5-flash"),
                None,
            ),
            (
                r#"{"models":[{"name":"library/qwen3:8b"}]}"#,
                Some("library/qwen3:8b"),
                None,
            ),
            (
                r#"{"models":[{"name":"Models/Gemini"}]}"#,
                Some("Models/Gemini"),
                None,
            ),
            (r#"{"models":[{"name":"models/"}]}"#, None, None),
            (
                r#"{"models":[{"id":"custom","name":"models/gemini-2.5-flash"}]}"#,
                Some("custom"),
                None,
            ),
            (
                r#"{"models":[{"id":"models/gemini-2.5-flash"}]}"#,
                Some("gemini-2.5-flash"),
                None,
            ),
            (
                r#"{"models":[{"id":"","name":"qwen3:8b"}]}"#,
                Some("qwen3:8b"),
                None,
            ),
            (
                r#"{"models":[{"id":"models/","name":"qwen3:8b"}]}"#,
                Some("qwen3:8b"),
                None,
            ),
            (
                r#"{"data":[{"id":"from-data","context_length":10},{"id":""},{"id":"","name":"qwen3:8b"}],"models":[{"name":"from-models"}]}"#,
                Some("from-data"),
                Some(10),
            ),
            (r#"{"data":[],"models":[{"name":"qwen3:8b"}]}"#, None, None),
            (
                r#"{"id":"solo","context_length":1024}"#,
                Some("solo"),
                Some(1024),
            ),
            (
                r#"{"data":[{"id":"models/gemini-2.5-flash"}]}"#,
                Some("models/gemini-2.5-flash"),
                None,
            ),
            (
                r#"{"id":"models/gemini-2.5-flash"}"#,
                Some("models/gemini-2.5-flash"),
                None,
            ),
            (r#"{"name":"qwen3:8b"}"#, None, None),
            (r#"{"models":[],"id":"solo"}"#, None, None),
            (
                r#"{"data":{"id":"not-a-list"},"models":[{"name":"qwen3:8b"}]}"#,
                Some("qwen3:8b"),
                None,
            ),
            (
                r#"{"models":[{"name":"models/gemini-2.5-flash","outputTokenLimit":65536}]}"#,
                Some("gemini-2.5-flash"),
                None,
            ),
        ];
        for &(body, id, window) in cases {
            let listed = listed_models_from_body(&serde_json::from_str(body).expect("json"));
            let Some(id) = id else {
                assert!(listed.is_empty(), "{body}");
                continue;
            };
            assert_eq!(listed.len(), 1, "{body}");
            assert_eq!(listed[0].id, id, "{body}");
            assert_eq!(listed[0].advertised_context_tokens, window, "{body}");
            assert_eq!(listed[0].supports_vision, None, "{body}");
        }
        let showish = serde_json::json!({
            "models": [{
                "name": "gemma3",
                "capabilities": ["vision"],
                "details": {"families": ["clip"]}
            }]
        });
        let listed = listed_models_from_body(&showish);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, "gemma3");
        assert_eq!(listed[0].advertised_context_tokens, None);
        assert_eq!(listed[0].supports_vision, None);
        assert_eq!(vision_from_ollama_show(&showish["models"][0]), Some(true));
    }

    #[test]
    fn ollama_show_vision_reads_capabilities() {
        let cases: &[(&str, Option<bool>)] = &[
            (
                r#"{"capabilities":["completion","vision"],"details":{"families":["qwen2"]}}"#,
                Some(true),
            ),
            (r#"{"details":{"families":["clip"]}}"#, Some(true)),
            (
                r#"{"capabilities":["completion"],"details":{"families":["qwen2"]}}"#,
                None,
            ),
            (r#"{"capabilities":["completion"]}"#, None),
            (r#"{}"#, None),
            (
                r#"{"capabilities":["completion"],"details":{"families":["llava-vision"]}}"#,
                Some(true),
            ),
            (r#"{"capabilities":["Vision"]}"#, Some(true)),
            (r#"{"capabilities":["envision"]}"#, None),
            (r#"{"capabilities":[1,"vision"]}"#, Some(true)),
        ];
        for &(body, want) in cases {
            let show = serde_json::from_str(body).expect("json");
            assert_eq!(vision_from_ollama_show(&show), want, "{body}");
        }
        let both = serde_json::json!({
            "model_info": {"llama.context_length": 8192},
            "capabilities": ["vision"]
        });
        assert_eq!(vision_from_ollama_show(&both), Some(true));
        assert_eq!(advertised_context_from_ollama_show(&both), Some(8192));
    }
}
