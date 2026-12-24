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

/// Catalog window from a `/models` object.
pub fn advertised_context_from_model_object(model: &Value) -> Option<u32> {
    json_positive_u32(model.get("context_length"))
        .or_else(|| json_positive_u32(model.get("max_input_tokens")))
        .or_else(|| json_positive_u32(model.get("context_window")))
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

/// Vision prior from Ollama `/api/show`.
pub fn vision_from_ollama_show(show: &Value) -> Option<bool> {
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
/// `data` is the OpenAI-compat array. A single model object is one row.
/// This does not dial HTTP.
pub fn listed_models_from_body(body: &Value) -> Vec<ListedModel> {
    if let Some(rows) = body.get("data").and_then(Value::as_array) {
        return rows.iter().filter_map(listed_model_from_object).collect();
    }
    listed_model_from_object(body).into_iter().collect()
}

fn listed_model_from_object(model: &Value) -> Option<ListedModel> {
    let id = model
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())?;
    Some(ListedModel {
        id: id.to_owned(),
        advertised_context_tokens: advertised_context_from_model_object(model),
        supports_vision: vision_from_model_object(model),
    })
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
}
