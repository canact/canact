//! Probe adapter over `wiremux` `WireClient`.
//!
//! HTTP, SSE, catalog, and vendor error classes live in wiremux 0.11.7.
//! This module maps [`ProbeRequest`] to IR and [`wiremux::ClientError`] to
//! [`ProbeError`]. Never log `Authorization`.

#[cfg(test)]
use std::cell::{Cell, RefCell};

use futures::Stream;
use futures::StreamExt;
use serde_json::Value;
use wiremux::ir::{IrCache, IrItem, IrPart, IrRequest, IrSampling, IrStreamEvent, IrTool};
use wiremux::{ClientError, ListedModel as WireListed, LossReport, TransientKind, WireClient};
use wiremux_auth::{AnyTokenProvider, LoadOptions, StaticToken, parse_profile_str};

use crate::catalog::ListedModel;
use crate::client::{
    CatalogPriors, ProbeClient, ProbeContent, ProbeContentPart, ProbeFinish, ProbeRequest,
    ProbeResponse, ProbeRole, ProbeStreamChunk, ProbeToolCall, ProbeUsage,
};
use crate::endpoint::{
    is_anthropic_cloud_host, is_bedrock_cloud_host, is_bedrock_provider_label,
    is_grok_build_cloud_host, is_grok_build_messages_provider_label, is_groq_cloud_host,
    is_groq_provider_label, is_openai_codex_provider_label,
};
use crate::error::ProbeError;
use crate::{finish_from_reason, strip_think_blocks};

/// OpenAI-compatible chat client backed by [`WireClient`].
#[derive(Clone)]
pub struct OpenAiCompatClient {
    wire: WireClient,
    base_url: String,
    model_id: String,
    provider: String,
    catalog: CatalogPriors,
}

impl std::fmt::Debug for OpenAiCompatClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiCompatClient")
            .field("base_url", &self.base_url)
            .field("model_id", &self.model_id)
            .field("provider", &self.provider)
            .finish()
    }
}

impl OpenAiCompatClient {
    /// Bind a wiremux client to `{base}` (OpenAI-compat `/v1` or a mock).
    ///
    /// This type needs crate features `runtime` and `openai`.
    ///
    /// ```
    /// use canact::{CatalogPriors, OpenAiCompatClient};
    ///
    /// let _client = OpenAiCompatClient::new(
    ///     "http://127.0.0.1:11434/v1",
    ///     None,
    ///     "llama3.2:3b",
    ///     "ollama",
    ///     CatalogPriors::default(),
    /// )
    /// .expect("client");
    /// ```
    pub fn new(
        base_url: impl Into<String>,
        api_key: Option<String>,
        model_id: impl Into<String>,
        provider: impl Into<String>,
        catalog: CatalogPriors,
    ) -> Result<Self, ProbeError> {
        let base_url = trim_slash(base_url.into());
        let (model_id, provider) =
            crate::cache::validate_probe_identity(&model_id.into(), &provider.into())?;
        let wire = wire_client_for(&base_url, api_key.as_deref(), &provider)?;
        Ok(Self {
            wire,
            base_url,
            model_id,
            provider,
            catalog,
        })
    }
}

impl ProbeClient for OpenAiCompatClient {
    fn chat(
        &self,
        req: ProbeRequest,
    ) -> impl std::future::Future<Output = Result<ProbeResponse, ProbeError>> + Send {
        let this = self.clone();
        async move {
            let (events, loss) = this
                .wire
                .send(ir_request(&req))
                .await
                .map_err(map_client_error)?;
            let mut response = scored_completion(events)?;
            response.encode_loss = loss_lines(&loss);
            Ok(response)
        }
    }

    fn stream_chat(
        &self,
        req: ProbeRequest,
    ) -> impl Stream<Item = Result<ProbeStreamChunk, ProbeError>> + Send {
        match self.wire.stream_with_loss(ir_request(&req)) {
            Err(err) => {
                let err = map_client_error(err);
                futures::stream::once(async move { Err(err) }).boxed()
            }
            Ok((loss, events)) => {
                let head = encode_loss_chunk(&loss).into_iter().map(Ok);
                futures::stream::iter(head)
                    .chain(events.filter_map(|item| async move {
                        match item {
                            Ok(event) => map_stream_event(event).transpose(),
                            Err(err) => Some(Err(map_client_error(err))),
                        }
                    }))
                    .boxed()
            }
        }
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn provider(&self) -> &str {
        &self.provider
    }

    fn catalog(&self) -> CatalogPriors {
        self.catalog.clone()
    }
}

/// Catalog hints from `/models` and, on Ollama, native `/api/show`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HostCatalogHints {
    /// Catalog window when the host sent one.
    pub advertised_context_tokens: Option<u32>,
    /// `Some(true)` only when the host lists image input.
    pub supports_vision: Option<bool>,
}

/// `GET {base}/models`. 404 yields an empty list so the CLI can require `--model`.
pub async fn list_models(
    base_url: &str,
    api_key: Option<&str>,
) -> Result<Vec<ListedModel>, ProbeError> {
    let client = wire_client_for(base_url, api_key, "openai-compat")?;
    let models = client.list_models().await.map_err(map_client_error)?;
    Ok(models.into_iter().map(from_wire_listed).collect())
}

/// `GET {base}/models` ids only.
pub async fn list_model_ids(
    base_url: &str,
    api_key: Option<&str>,
) -> Result<Vec<String>, ProbeError> {
    Ok(list_models(base_url, api_key)
        .await?
        .into_iter()
        .map(|model| model.id)
        .collect())
}

/// Catalog window for `model_id`, if `/models` listed one.
pub async fn lookup_advertised_context(
    base_url: &str,
    api_key: Option<&str>,
    model_id: &str,
) -> Result<Option<u32>, ProbeError> {
    Ok(lookup_host_catalog(base_url, api_key, model_id)
        .await?
        .advertised_context_tokens)
}

/// `/models` row plus Ollama `/api/show` when the OpenAI-compat list
/// omitted a window or vision flag.
pub async fn lookup_host_catalog(
    base_url: &str,
    api_key: Option<&str>,
    model_id: &str,
) -> Result<HostCatalogHints, ProbeError> {
    let models = list_models(base_url, api_key).await?;
    let listed = models.iter().find(|model| model.id == model_id);
    Ok(HostCatalogHints {
        advertised_context_tokens: listed.and_then(|model| model.advertised_context_tokens),
        supports_vision: listed.and_then(|model| model.supports_vision),
    })
}

/// Merge a CLI `--advertised-context` flag over a catalog lookup.
pub fn merge_advertised_context(
    advertised_flag: Option<u32>,
    catalog: Result<Option<u32>, ProbeError>,
) -> Option<u32> {
    advertised_flag.or_else(|| catalog.ok().flatten())
}

/// CLI vision flag wins over a catalog prior.
pub fn merge_vision_catalog(vision_flag: Option<bool>, catalog: Option<bool>) -> Option<bool> {
    vision_flag.or(catalog)
}

/// Hints from a `/models` row already fetched. CLI flags win over the row.
pub fn host_hints_from_listed(
    advertised_flag: Option<u32>,
    vision_flag: Option<bool>,
    listed: &ListedModel,
) -> HostCatalogHints {
    HostCatalogHints {
        advertised_context_tokens: merge_advertised_context(
            advertised_flag,
            Ok(listed.advertised_context_tokens),
        ),
        supports_vision: merge_vision_catalog(vision_flag, listed.supports_vision),
    }
}

/// Resolve advertised context: flag, else catalog, else none.
pub async fn resolve_advertised_context(
    advertised_flag: Option<u32>,
    base_url: &str,
    api_key: Option<&str>,
    model_id: &str,
) -> Option<u32> {
    resolve_host_catalog(advertised_flag, None, base_url, api_key, model_id)
        .await
        .advertised_context_tokens
}

/// Resolve catalog hints. Flags win. Catalog errors stay `None`.
pub async fn resolve_host_catalog(
    advertised_flag: Option<u32>,
    vision_flag: Option<bool>,
    base_url: &str,
    api_key: Option<&str>,
    model_id: &str,
) -> HostCatalogHints {
    if advertised_flag.is_some() && vision_flag.is_some() {
        return HostCatalogHints {
            advertised_context_tokens: advertised_flag,
            supports_vision: vision_flag,
        };
    }
    #[cfg(test)]
    {
        CATALOG_LOOKUPS.with(|lookups| lookups.borrow_mut().push(base_url.to_owned()));
        if CATALOG_SKIP_HTTP.with(|flag| flag.get()) {
            return HostCatalogHints {
                advertised_context_tokens: advertised_flag,
                supports_vision: vision_flag,
            };
        }
    }
    let catalog = lookup_host_catalog(base_url, api_key, model_id)
        .await
        .unwrap_or_default();
    HostCatalogHints {
        advertised_context_tokens: merge_advertised_context(
            advertised_flag,
            Ok(catalog.advertised_context_tokens),
        ),
        supports_vision: merge_vision_catalog(vision_flag, catalog.supports_vision),
    }
}

#[cfg(test)]
thread_local! {
    static CATALOG_SKIP_HTTP: Cell<bool> = const { Cell::new(false) };
    static CATALOG_LOOKUPS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Test hook: skip catalog HTTP and record attempted bases.
#[cfg(test)]
pub(crate) struct CatalogSkipHttp;

#[cfg(test)]
impl CatalogSkipHttp {
    pub(crate) fn enable() -> Self {
        CATALOG_SKIP_HTTP.with(|flag| flag.set(true));
        CATALOG_LOOKUPS.with(|lookups| lookups.borrow_mut().clear());
        Self
    }
}

#[cfg(test)]
impl Drop for CatalogSkipHttp {
    fn drop(&mut self) {
        CATALOG_SKIP_HTTP.with(|flag| flag.set(false));
    }
}

/// Bases `resolve_host_catalog` would have called (tests).
#[cfg(test)]
pub(crate) fn take_catalog_lookups() -> Vec<String> {
    CATALOG_LOOKUPS.with(|lookups| lookups.replace(Vec::new()))
}

fn wire_client_for(
    base_url: &str,
    api_key: Option<&str>,
    provider: &str,
) -> Result<WireClient, ProbeError> {
    if is_anthropic_cloud_host(base_url) {
        return anthropic_client(api_key);
    }
    if is_openai_codex_provider_label(provider) {
        return shipped_client("openai-codex", api_key);
    }
    if is_grok_build_messages_provider_label(provider) {
        return shipped_client("xai-grok-build-messages", api_key);
    }
    if is_grok_build_cloud_host(base_url) {
        return shipped_client("xai-grok-build", api_key);
    }
    if is_groq_provider_label(provider) && is_groq_cloud_host(base_url) {
        return shipped_client("groq", api_key);
    }
    if is_bedrock_provider_label(provider) && is_bedrock_cloud_host(base_url) {
        return shipped_client("amazon-bedrock", api_key);
    }
    let (origin, chat_path) = split_compat_base(base_url);
    let scheme = if api_key.is_some_and(|k| !k.trim().is_empty()) {
        "bearer"
    } else {
        "none"
    };
    let toml = format!(
        "schema_version = 1\nid = \"canact-compat\"\nwire = \"chat-completions\"\nbase_url = \"{}\"\nchat_path = \"{chat_path}\"\nauth_scheme = \"{scheme}\"\n",
        escape_toml_basic(&origin),
    );
    let profile = parse_profile_str(&toml).map_err(|err| ProbeError::Internal(err.to_string()))?;
    let token = StaticToken::new(api_key.unwrap_or(""));
    WireClient::from_resolved(profile, AnyTokenProvider::Static(token)).map_err(map_client_error)
}

fn anthropic_client(api_key: Option<&str>) -> Result<WireClient, ProbeError> {
    let oat = api_key.is_some_and(|k| k.starts_with("sk-ant-oat"));
    let id = if oat { "anthropic-oauth" } else { "anthropic" };
    shipped_client(id, api_key)
}

fn shipped_client(id: &str, api_key: Option<&str>) -> Result<WireClient, ProbeError> {
    let opts = LoadOptions {
        include_user_config: true,
        include_shipped: true,
        ..LoadOptions::default()
    };
    let profile =
        wiremux::load_profile(id, &opts).map_err(|err| ProbeError::Internal(err.to_string()))?;
    let provider = match api_key {
        Some(key) if !key.trim().is_empty() => AnyTokenProvider::Static(StaticToken::new(key)),
        _ => wiremux_auth::provider_for_profile_opts(id, &opts)
            .map_err(|err| ProbeError::Auth(err.to_string()))?,
    };
    WireClient::from_resolved(profile, provider).map_err(map_client_error)
}

fn split_compat_base(base_url: &str) -> (String, &'static str) {
    let trimmed = trim_slash(base_url.to_owned());
    if let Some(root) = trimmed.strip_suffix("/v1") {
        (root.to_owned(), "/v1/chat/completions")
    } else {
        (trimmed, "/chat/completions")
    }
}

fn escape_toml_basic(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn trim_slash(url: String) -> String {
    url.trim_end_matches('/').to_owned()
}

fn from_wire_listed(model: WireListed) -> ListedModel {
    ListedModel {
        id: model.id,
        advertised_context_tokens: model.context_tokens,
        // Catalog may only promote true. Wiremux `false` (no image
        // modality) must not look like the user passed `--no-vision`.
        supports_vision: model.vision.filter(|v| *v),
    }
}

fn ir_request(req: &ProbeRequest) -> IrRequest {
    let mut items = Vec::new();
    for msg in &req.messages {
        let mark = msg.cache_breakpoint;
        match msg.role {
            ProbeRole::System => items.push(IrItem::System {
                text: content_text(&msg.content),
                prompt_cache_breakpoint: cache_mode(mark),
                content_parts: Vec::new(),
            }),
            ProbeRole::User => items.push(IrItem::User {
                parts: marked_parts(&msg.content, mark),
            }),
            ProbeRole::Assistant => {
                if let Some(calls) = &msg.tool_calls {
                    for call in calls {
                        items.push(IrItem::FunctionCall {
                            call_id: call.id.clone(),
                            name: call.name.clone(),
                            arguments: serde_json::to_string(&call.arguments)
                                .unwrap_or_else(|_| "{}".into()),
                            thought_signature: None,
                        });
                    }
                }
                let parts = marked_parts(&msg.content, mark);
                if !parts.is_empty() {
                    items.push(IrItem::Assistant { parts, phase: None });
                }
            }
            ProbeRole::Tool => {
                // Unmarked text stays on `output` so a Messages tool_result
                // does not repeat it. A breakpoint wraps that text as a part
                // and clears `output`.
                let call_id = msg.tool_call_id.clone().unwrap_or_default();
                if mark {
                    let parts = marked_parts(&msg.content, true);
                    let output = if parts
                        .iter()
                        .any(|part| matches!(part, IrPart::PromptCacheBreakpoint { .. }))
                    {
                        String::new()
                    } else {
                        content_text(&msg.content)
                    };
                    items.push(IrItem::FunctionOutput {
                        call_id,
                        output,
                        parts,
                        is_error: false,
                    });
                } else {
                    let parts = content_parts(&msg.content)
                        .into_iter()
                        .filter(|part| !matches!(part, IrPart::Text(_)))
                        .collect();
                    items.push(IrItem::FunctionOutput {
                        call_id,
                        output: content_text(&msg.content),
                        parts,
                        is_error: false,
                    });
                }
            }
        }
    }
    let mut sampling = IrSampling::default();
    sampling.temperature = req.temperature;
    sampling.max_tokens = req.max_tokens;
    if req
        .cache
        .as_ref()
        .is_some_and(|cache| cache.short_retention)
    {
        sampling.cache = IrCache::enabled().with_retention("5m");
    }
    IrRequest::new(req.model.clone(), items)
        .with_tools(
            req.tools
                .iter()
                .map(|tool| IrTool::Function {
                    name: tool.name.clone(),
                    description: tool.description.clone(),
                    parameters: tool.parameters.clone(),
                    // Probe schemas do not ask for json_schema strict.
                    strict: None,
                })
                .collect(),
        )
        .with_sampling(sampling)
}

fn cache_mode(mark: bool) -> Option<String> {
    mark.then(|| "explicit".to_owned())
}

fn marked_parts(content: &ProbeContent, mark: bool) -> Vec<IrPart> {
    content_parts(content)
        .into_iter()
        .map(|part| {
            if mark && matches!(part, IrPart::Text(_)) {
                IrPart::PromptCacheBreakpoint {
                    mode: "explicit".into(),
                    inner: Box::new(part),
                }
            } else {
                part
            }
        })
        .collect()
}

/// Drop and degrade lines. Preserve lines stay off the probe.
fn loss_lines(report: &LossReport) -> Vec<String> {
    let lines: Vec<String> = report.lossy().iter().map(ToString::to_string).collect();
    for line in &lines {
        eprintln!("encode loss: {line}");
    }
    lines
}

fn encode_loss_chunk(report: &LossReport) -> Option<ProbeStreamChunk> {
    let lines = loss_lines(report);
    if lines.is_empty() {
        None
    } else {
        Some(ProbeStreamChunk::EncodeLoss { lines })
    }
}

fn content_text(content: &ProbeContent) -> String {
    match content {
        ProbeContent::Text(text) => text.clone(),
        ProbeContent::Parts(parts) => parts
            .iter()
            .filter_map(|part| match part {
                ProbeContentPart::Text { text } => Some(text.as_str()),
                ProbeContentPart::ImageBase64 { .. } => None,
            })
            .collect::<Vec<_>>()
            .join(""),
    }
}

fn content_parts(content: &ProbeContent) -> Vec<IrPart> {
    match content {
        ProbeContent::Text(text) if text.is_empty() => Vec::new(),
        ProbeContent::Text(text) => vec![IrPart::Text(text.clone())],
        ProbeContent::Parts(parts) => parts
            .iter()
            .map(|part| match part {
                ProbeContentPart::Text { text } => IrPart::Text(text.clone()),
                ProbeContentPart::ImageBase64 { media_type, data } => IrPart::ImageBase64 {
                    media_type: media_type.clone(),
                    data: data.clone(),
                },
            })
            .collect(),
    }
}

/// A Responses `failed` turn is not a capability score.
///
/// Wiremux keeps encrypted reasoning on that turn and omits the vendor
/// message. Those protocol events are not probe text.
fn scored_completion(events: Vec<IrStreamEvent>) -> Result<ProbeResponse, ProbeError> {
    if events.iter().any(finish_is_failed) {
        return Err(ProbeError::Transient("response failed".into()));
    }
    Ok(fold_events(events))
}

fn map_stream_event(event: IrStreamEvent) -> Result<Option<ProbeStreamChunk>, ProbeError> {
    if finish_is_failed(&event) {
        return Err(ProbeError::Transient("response failed".into()));
    }
    Ok(stream_chunk(event))
}

fn finish_is_failed(event: &IrStreamEvent) -> bool {
    matches!(
        event,
        IrStreamEvent::FinishReason { reason, .. } if reason.eq_ignore_ascii_case("failed")
    )
}

fn fold_events(events: Vec<IrStreamEvent>) -> ProbeResponse {
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    let mut slots: std::collections::BTreeMap<u32, (String, String, String)> =
        std::collections::BTreeMap::new();
    let mut order: Vec<u32> = Vec::new();
    let mut finish = ProbeFinish::Stop;
    let mut usage = None;
    for event in events {
        match event {
            IrStreamEvent::TextDelta { text: delta }
            | IrStreamEvent::RefusalDelta { text: delta } => text.push_str(&delta),
            IrStreamEvent::ToolCallStart {
                id, name, index, ..
            } => match slots.entry(index) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    order.push(index);
                    slot.insert((id, name, String::new()));
                }
                std::collections::btree_map::Entry::Occupied(mut slot) => {
                    let call = slot.get_mut();
                    if !id.is_empty() {
                        call.0 = id;
                    }
                    if !name.is_empty() {
                        call.1 = name;
                    }
                }
            },
            IrStreamEvent::ToolCallArgDelta { delta, index } => {
                if let Some((_, _, args)) = slots.get_mut(&index) {
                    args.push_str(&delta);
                }
            }
            IrStreamEvent::ToolCallEnd => {
                flush_tool_slots(&mut tool_calls, &mut slots, &mut order);
            }
            IrStreamEvent::FinishReason { reason, .. } => {
                finish = finish_from_reason(&reason);
            }
            IrStreamEvent::Usage {
                prompt_tokens,
                completion_tokens,
                reasoning_tokens,
                ..
            } => {
                usage = Some(ProbeUsage {
                    prompt_tokens: Some(prompt_tokens),
                    completion_tokens: Some(completion_tokens),
                    reasoning_tokens: Some(reasoning_tokens),
                });
            }
            IrStreamEvent::ReasoningDelta { .. }
            | IrStreamEvent::ReasoningSignature { .. }
            | IrStreamEvent::Protocol { .. }
            | IrStreamEvent::Unknown { .. }
            | IrStreamEvent::Done => {}
            _ => {}
        }
    }
    flush_tool_slots(&mut tool_calls, &mut slots, &mut order);
    if !tool_calls.is_empty() && matches!(finish, ProbeFinish::Stop) {
        finish = ProbeFinish::ToolCalls;
    }
    let text = strip_think_blocks(&text);
    ProbeResponse {
        text,
        tool_calls,
        finish,
        usage,
        encode_loss: Vec::new(),
    }
}

fn flush_tool_slots(
    tool_calls: &mut Vec<ProbeToolCall>,
    slots: &mut std::collections::BTreeMap<u32, (String, String, String)>,
    order: &mut Vec<u32>,
) {
    for index in order.drain(..) {
        if let Some(call) = slots.remove(&index) {
            push_call(tool_calls, call);
        }
    }
    slots.clear();
}

fn push_call(out: &mut Vec<ProbeToolCall>, (id, name, args): (String, String, String)) {
    if name.trim().is_empty() {
        return;
    }
    let arguments = serde_json::from_str(&args)
        .ok()
        .and_then(|value: Value| value.as_object().cloned())
        .unwrap_or_default();
    out.push(ProbeToolCall {
        id,
        name,
        arguments,
    });
}

fn stream_chunk(event: IrStreamEvent) -> Option<ProbeStreamChunk> {
    match event {
        IrStreamEvent::TextDelta { text } | IrStreamEvent::RefusalDelta { text }
            if !text.is_empty() =>
        {
            Some(ProbeStreamChunk::TextDelta { text })
        }
        IrStreamEvent::ToolCallStart {
            id, name, index, ..
        } => Some(ProbeStreamChunk::ToolCallStart { id, name, index }),
        IrStreamEvent::ToolCallArgDelta { delta, index } => {
            Some(ProbeStreamChunk::ToolCallArgDelta { delta, index })
        }
        IrStreamEvent::ToolCallEnd => Some(ProbeStreamChunk::ToolCallEnd),
        IrStreamEvent::FinishReason { reason, .. } => Some(ProbeStreamChunk::Finished {
            finish: finish_from_reason(&reason),
        }),
        _ => None,
    }
}

fn map_client_error(err: ClientError) -> ProbeError {
    match err {
        ClientError::Auth { message, .. } => ProbeError::Auth(redact_secrets(&message)),
        ClientError::NotFound { message, .. } => ProbeError::NotFound(redact_secrets(&message)),
        ClientError::RateLimit {
            retry_after,
            message,
            ..
        } => ProbeError::RateLimit {
            retry_after,
            message: redact_secrets(&message),
        },
        ClientError::Transient { message, kind, .. } => {
            let message = redact_secrets(&message);
            if kind == TransientKind::Connect {
                ProbeError::unreachable(message)
            } else {
                ProbeError::Transient(message)
            }
        }
        ClientError::Vendor { message, .. } => llm_or_not_found(message),
        // A map failure is local encode or decode. It never reached the model.
        ClientError::Map(err) => {
            let message = redact_secrets(&err.to_string());
            ProbeError::not_found_from_message(&message).unwrap_or(ProbeError::Internal(message))
        }
        ClientError::Transport(message) => ProbeError::Transient(redact_secrets(&message)),
        other => ProbeError::Transient(redact_secrets(&other.to_string())),
    }
}

fn llm_or_not_found(message: String) -> ProbeError {
    let message = redact_secrets(&message);
    ProbeError::not_found_from_message(&message).unwrap_or(ProbeError::Llm(message))
}

/// Strip Bearer tokens, `sk-` / `gsk_` / `ghp_` / `xai-` keys, and values after Authorization / api-key / api_key.
fn redact_secrets(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let lower = input.to_ascii_lowercase();
    let mut i = 0;
    while i < input.len() {
        if let Some(n) = secret_header_len(&lower, input, i) {
            out.push_str(&input[i..i + n]);
            i += n;
            i = copy_separators(input, i, &mut out);
            if starts_at(&lower, i, "bearer") && is_ascii_word_at(input, i, 6) {
                continue;
            }
            if i < input.len() {
                out.push_str("[REDACTED]");
                i = skip_token(input, i);
            }
            continue;
        }
        if starts_at(&lower, i, "bearer") && is_ascii_word_at(input, i, 6) {
            out.push_str(&input[i..i + 6]);
            i += 6;
            i = copy_whitespace(input, i, &mut out);
            if i < input.len() {
                out.push_str("[REDACTED]");
                i = skip_token(input, i);
            }
            continue;
        }
        if input[i..].starts_with("sk-") {
            out.push_str("sk-[REDACTED]");
            i = skip_secret_key(input, i + 3);
            continue;
        }
        if input[i..].starts_with("gsk_") {
            out.push_str("gsk_[REDACTED]");
            i = skip_secret_key(input, i + 4);
            continue;
        }
        if input[i..].starts_with("ghp_") {
            out.push_str("ghp_[REDACTED]");
            i = skip_secret_key(input, i + 4);
            continue;
        }
        if input[i..].starts_with("xai-") {
            out.push_str("xai-[REDACTED]");
            i = skip_secret_key(input, i + 4);
            continue;
        }
        let ch = input[i..].chars().next().expect("i is a char boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn secret_header_len(lower: &str, input: &str, i: usize) -> Option<usize> {
    if starts_at(lower, i, "x-api-key") && is_ascii_word_at(input, i, 9) {
        Some(9)
    } else if starts_at(lower, i, "authorization") && is_ascii_word_at(input, i, 13) {
        Some(13)
    } else if (starts_at(lower, i, "api-key") || starts_at(lower, i, "api_key"))
        && is_ascii_word_at(input, i, 7)
    {
        Some(7)
    } else if starts_at(lower, i, "apikey") && is_ascii_word_at(input, i, 6) {
        Some(6)
    } else {
        None
    }
}

fn starts_at(lower: &str, i: usize, needle: &str) -> bool {
    lower.get(i..).is_some_and(|s| s.starts_with(needle))
}

fn is_ascii_word_at(input: &str, i: usize, len: usize) -> bool {
    let before_ok = i == 0 || !input.as_bytes()[i - 1].is_ascii_alphanumeric();
    let after = i + len;
    let after_ok = input
        .as_bytes()
        .get(after)
        .is_none_or(|b| !b.is_ascii_alphanumeric());
    before_ok && after_ok
}

fn copy_separators(input: &str, mut i: usize, out: &mut String) -> usize {
    while i < input.len() {
        let ch = input[i..].chars().next().expect("i is a char boundary");
        if ch == ':'
            || ch == '='
            || ch == '\\'
            || ch == '"'
            || ch == '\''
            || ch.is_ascii_whitespace()
        {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    i
}

fn copy_whitespace(input: &str, mut i: usize, out: &mut String) -> usize {
    while i < input.len() {
        let ch = input[i..].chars().next().expect("i is a char boundary");
        if ch.is_ascii_whitespace() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    i
}

fn skip_token(input: &str, mut i: usize) -> usize {
    while i < input.len() {
        let ch = input[i..].chars().next().expect("i is a char boundary");
        if ch.is_ascii_whitespace() || matches!(ch, '"' | '\'' | ',' | '}' | ']' | '&') {
            break;
        }
        i += ch.len_utf8();
    }
    i
}

fn skip_secret_key(input: &str, mut i: usize) -> usize {
    while i < input.len() {
        let ch = input[i..].chars().next().expect("i is a char boundary");
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CapabilityLevel;
    use crate::catalog::advertised_context_for_model;
    use crate::client::ProbeMessage;
    use crate::client::ProbePromptCache;
    use crate::client::ProbeTool;
    use crate::runner::resolve_probe;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;
    use wiremux::{Wire, encode};

    const SECRET: &str = "sk-test-secret";

    #[test]
    fn rate_limit_keeps_retry_after_and_vendor_text() {
        let err = map_client_error(ClientError::RateLimit {
            status: Some(429),
            retry_after: Some(3),
            message: format!("slow down {SECRET}"),
        });
        let text = err.to_string();
        assert!(text.contains("retry after 3s"), "{text}");
        assert!(text.contains("slow down"), "{text}");
        assert!(!text.contains(SECRET), "{text}");
    }

    fn empty_req() -> ProbeRequest {
        ProbeRequest {
            messages: Vec::new(),
            tools: Vec::new(),
            model: "m".into(),
            temperature: None,
            max_tokens: None,
            cache: None,
        }
    }

    fn spawn_http(status: u16, reason: &'static str, body: Vec<u8>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let _ = read_http(&mut stream);
                let head = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&body);
            }
        });
        format!("http://{addr}/v1")
    }

    fn spawn_http_seq(replies: Vec<(u16, Vec<u8>)>) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_thread = Arc::clone(&seen);
        thread::spawn(move || {
            for (status, body) in replies {
                if let Ok((mut stream, _)) = listener.accept() {
                    let req = read_http(&mut stream);
                    if let Ok(mut log) = seen_thread.lock() {
                        log.push(req.lines().next().unwrap_or("").to_owned());
                    }
                    let head = format!(
                        "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(&body);
                }
            }
        });
        (format!("http://{addr}/v1"), seen)
    }

    fn read_http(stream: &mut std::net::TcpStream) -> String {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        loop {
            match stream.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(_) => break,
            }
            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                break;
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    fn client(base: &str) -> OpenAiCompatClient {
        OpenAiCompatClient::new(
            base,
            Some(SECRET.into()),
            "m",
            "test",
            CatalogPriors::default(),
        )
        .expect("client")
    }

    fn chat_ok(text: &str) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "choices": [{
                "message": { "role": "assistant", "content": text },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 3, "completion_tokens": 2 }
        }))
        .expect("json")
    }

    #[tokio::test]
    async fn chat_closed_port_is_connect_abort() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        drop(listener);
        let err = client(&format!("http://{addr}/v1"))
            .chat(empty_req())
            .await
            .expect_err("closed port");
        match &err {
            ProbeError::Unreachable(msg) => {
                assert!(
                    !msg.starts_with("failed to connect:"),
                    "prefix lives on Display, not the payload: {msg}"
                );
                assert!(
                    err.to_string().contains("failed to connect:"),
                    "CLI text must still see the prefix: {err}"
                );
            }
            other => panic!("expected Unreachable connect, got {other:?}"),
        }
        match resolve_probe(Err(err), "tool_calling") {
            Err(ProbeError::Unreachable(_)) => {}
            other => panic!("expected Unreachable abort, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn groq_provider_on_loopback_uses_that_base() {
        let body = chat_ok("ok");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_thread = Arc::clone(&seen);
        thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let req = read_http(&mut stream);
                if let Ok(mut log) = seen_thread.lock() {
                    log.push(req.lines().next().unwrap_or("").to_owned());
                }
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&body);
            }
        });
        let base = format!("http://{addr}/openai/v1");
        let client = OpenAiCompatClient::new(
            &base,
            Some(SECRET.into()),
            "m",
            "groq",
            CatalogPriors::default(),
        )
        .expect("client");
        let resp = client.chat(empty_req()).await.expect("chat");
        assert_eq!(resp.text, "ok");
        let seen = seen.lock().expect("seen").clone();
        assert!(
            seen.iter()
                .any(|line| line.contains("/openai/v1/chat/completions")),
            "named groq plus an explicit loopback base must hit that host, got {seen:?}"
        );
    }

    #[tokio::test]
    async fn chat_401_is_auth() {
        let base = spawn_http(
            401,
            "Unauthorized",
            br#"{"error":{"message":"bad key"}}"#.to_vec(),
        );
        let err = client(&base).chat(empty_req()).await.expect_err("401");
        match err {
            ProbeError::Auth(msg) => assert!(msg.to_ascii_lowercase().contains("bad key"), "{msg}"),
            other => panic!("expected Auth, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn chat_400_unknown_model_is_not_found() {
        let base = spawn_http(
            400,
            "Bad Request",
            br#"{"error":{"message":"The model `foo` does not exist"}}"#.to_vec(),
        );
        match client(&base).chat(empty_req()).await.expect_err("400") {
            ProbeError::NotFound(msg) => {
                assert!(msg.contains("does not exist"), "{msg}");
            }
            other => panic!("expected NotFound, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn chat_400_vendor_model_not_found_aborts() {
        // Live xAI imagine ids: GET /models lists them, chat returns this
        // Vendor body. Wiremux keeps it Vendor; canact must still abort.
        let base = spawn_http(
            400,
            "Bad Request",
            br#"{"code":"invalid-argument","error":"Model not found: grok-imagine-image"}"#
                .to_vec(),
        );
        match client(&base).chat(empty_req()).await.expect_err("400") {
            ProbeError::NotFound(msg) => {
                assert!(
                    msg.to_ascii_lowercase().contains("model not found"),
                    "{msg}"
                );
            }
            other => panic!("expected NotFound, got {other:?}"),
        }
    }

    #[test]
    fn map_encode_failure_is_not_an_llm_error() {
        let err = map_client_error(ClientError::Map(wiremux::MapError::HardError {
            path: "tools[0]".into(),
            detail: "function tool name is empty".into(),
        }));
        let text = err.to_string();
        assert!(text.starts_with("internal error:"), "{text}");
        assert!(text.contains("function tool name is empty"), "{text}");
        assert!(!text.contains("LLM error"), "{text}");
        match err {
            ProbeError::Internal(msg) => {
                assert!(!msg.to_ascii_lowercase().contains("llm"), "{msg}");
            }
            other => panic!("expected Internal, got {other}"),
        }
    }

    #[test]
    fn vendor_validation_stays_llm() {
        let err = map_client_error(ClientError::Vendor {
            status: Some(400),
            message: "invalid json schema for tools".into(),
        });
        match err {
            ProbeError::Llm(msg) => assert!(msg.contains("invalid json schema"), "{msg}"),
            other => panic!("expected Llm, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn chat_200_error_overload_is_transient() {
        let base = spawn_http(
            200,
            "OK",
            br#"{"error":{"message":"Upstream error: Service temporarily overloaded","code":502}}"#
                .to_vec(),
        );
        match client(&base).chat(empty_req()).await.expect_err("overload") {
            ProbeError::Transient(_) => {}
            other => panic!("expected Transient, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn chat_200_empty_choice_with_vendor_error_is_not_success() {
        // OpenRouter returns HTTP 200 with an error object beside an empty choice.
        let base = spawn_http(
            200,
            "OK",
            br#"{"choices":[{"message":{"role":"assistant","content":""},"finish_reason":"stop"}],"error":{"message":"Provider returned error","code":502}}"#
                .to_vec(),
        );
        let err = client(&base)
            .chat(empty_req())
            .await
            .expect_err("empty choice with a vendor error");
        let text = err.to_string();
        assert!(text.contains("Provider returned error"), "{text}");
        assert!(
            matches!(err, ProbeError::Transient(_)),
            "numeric code 502 stays transient, got {err:?}"
        );
    }

    #[tokio::test]
    async fn chat_200_empty_text_parts_with_vendor_error_is_not_success() {
        let base = spawn_http(
            200,
            "OK",
            br#"{"choices":[{"message":{"role":"assistant","content":[{"type":"text","text":""}]},"finish_reason":"stop"}],"error":{"message":"Provider returned error","code":502}}"#
                .to_vec(),
        );
        let err = client(&base)
            .chat(empty_req())
            .await
            .expect_err("empty text parts with a vendor error");
        let text = err.to_string();
        assert!(text.contains("Provider returned error"), "{text}");
        assert!(
            matches!(err, ProbeError::Transient(_)),
            "numeric code 502 stays transient, got {err:?}"
        );
    }

    #[tokio::test]
    async fn chat_200_finished_empty_choice_is_success() {
        let base = spawn_http(
            200,
            "OK",
            br#"{"choices":[{"message":{"role":"assistant","content":""},"finish_reason":"stop"}]}"#
                .to_vec(),
        );
        let resp = client(&base)
            .chat(empty_req())
            .await
            .expect("finished empty choice");
        assert_eq!(resp.text, "");
        assert_eq!(resp.finish, ProbeFinish::Stop);
    }

    #[tokio::test]
    async fn chat_parses_text_and_usage() {
        let base = spawn_http(200, "OK", chat_ok("hello"));
        let resp = client(&base).chat(empty_req()).await.expect("ok");
        assert_eq!(resp.text, "hello");
        assert_eq!(resp.finish, ProbeFinish::Stop);
        let usage = resp.usage.expect("usage");
        assert_eq!(usage.prompt_tokens, Some(3));
        assert_eq!(usage.completion_tokens, Some(2));
    }

    #[tokio::test]
    async fn chat_ignores_reasoning_delta() {
        let body = serde_json::to_vec(&serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "visible",
                    "reasoning_content": "hidden chain"
                },
                "finish_reason": "stop"
            }]
        }))
        .expect("json");
        let base = spawn_http(200, "OK", body);
        let resp = client(&base).chat(empty_req()).await.expect("ok");
        assert_eq!(resp.text, "visible");
        assert!(!resp.text.contains("hidden"));
    }

    #[tokio::test]
    async fn chat_strips_think_tags() {
        let base = spawn_http(200, "OK", chat_ok("<think>hidden chain</think>Paris"));
        let resp = client(&base).chat(empty_req()).await.expect("ok");
        assert_eq!(resp.text, "Paris");
        assert!(!resp.text.contains("hidden"));

        let base = spawn_http(200, "OK", chat_ok("<think>partial"));
        let resp = client(&base).chat(empty_req()).await.expect("ok");
        assert_eq!(resp.text, "");
    }

    fn transient(message: &str, kind: TransientKind) -> ClientError {
        ClientError::Transient {
            status: None,
            message: message.into(),
            kind,
        }
    }

    fn assert_connect_abort(err: ProbeError) {
        match &err {
            ProbeError::Unreachable(msg) => {
                assert!(!msg.is_empty(), "connect payload must keep the cause");
                assert!(err.is_connect());
                assert!(
                    err.to_string().contains("failed to connect:"),
                    "CLI text must still see the prefix: {err}"
                );
            }
            other => panic!("expected Unreachable connect, got {other:?}"),
        }
        match resolve_probe(Err(err), "tool_calling") {
            Err(ProbeError::Unreachable(msg)) => {
                assert!(!msg.is_empty(), "{msg}");
            }
            other => panic!("expected Unreachable abort, got {other:?}"),
        }
    }

    fn assert_scored_timeout(err: ProbeError) {
        match &err {
            ProbeError::Transient(msg) => {
                assert!(
                    !msg.starts_with("failed to connect:"),
                    "timeout must not look like connect abort: {msg}"
                );
            }
            other => panic!("expected Transient, got {other:?}"),
        }
        let (result, cacheable) =
            resolve_probe(Err(err), "tool_calling").expect("timeout stays scored");
        assert_eq!(result.level, CapabilityLevel::Medium);
        assert!(!cacheable, "timeout must not persist");
    }

    #[test]
    fn send_timeout_is_not_connect_abort() {
        assert_scored_timeout(map_client_error(transient(
            "error sending request for url (http://127.0.0.1:11434/v1/chat/completions): operation timed out",
            TransientKind::Timeout,
        )));
        assert_connect_abort(map_client_error(transient(
            "error trying to connect: tcp connect error: Connection refused",
            TransientKind::Connect,
        )));
        assert_connect_abort(map_client_error(transient(
            "error sending request for url (http://192.0.2.1:11434/v1/chat/completions): error trying to connect: tcp connect error: Operation timed out",
            TransientKind::Connect,
        )));
        assert_connect_abort(map_client_error(transient(
            "error sending request for url (http://127.0.0.1:11434/v1/chat/completions)",
            TransientKind::Connect,
        )));
        assert_scored_timeout(map_client_error(transient(
            "error sending request for url (http://127.0.0.1:11434/v1/chat/completions): timed out",
            TransientKind::Timeout,
        )));
        assert_connect_abort(map_client_error(transient(
            "error sending request for url (http://127.0.0.1:11434/v1/chat/completions): error trying to connect",
            TransientKind::Connect,
        )));
    }

    #[test]
    fn transient_kind_wins_over_display() {
        assert_scored_timeout(map_client_error(transient(
            "error sending request for url (http://127.0.0.1:11434/v1/chat/completions)",
            TransientKind::Timeout,
        )));
        let reset_err = transient(
            "error sending request for url (http://127.0.0.1:11434/v1/chat/completions): connection reset",
            TransientKind::Reset,
        );
        assert!(reset_err.is_reset());
        assert!(!reset_err.is_connect());
        assert!(!reset_err.is_timeout());
        let reset = map_client_error(reset_err);
        match &reset {
            ProbeError::Transient(msg) => {
                assert!(
                    !msg.starts_with("failed to connect:"),
                    "reset after connect must stay scored: {msg}"
                );
            }
            other => panic!("expected Transient reset, got {other:?}"),
        }
        let (result, cacheable) =
            resolve_probe(Err(reset), "tool_calling").expect("reset stays scored");
        assert_eq!(result.level, CapabilityLevel::Medium);
        assert!(!cacheable);

        assert_scored_timeout(map_client_error(transient(
            "error sending request for url (http://127.0.0.1:11434/v1/chat/completions): HTTP 503",
            TransientKind::Http,
        )));
    }

    #[tokio::test]
    async fn list_models_404_is_empty() {
        let base = spawn_http(404, "Not Found", b"missing".to_vec());
        let ids = list_model_ids(&base, Some(SECRET)).await.expect("404");
        assert!(ids.is_empty());
    }

    #[tokio::test]
    async fn list_models_401_is_auth() {
        let base = spawn_http(
            401,
            "Unauthorized",
            br#"{"error":{"message":"bad key"}}"#.to_vec(),
        );
        match list_models(&base, Some(SECRET)).await {
            Ok(models) => panic!("401 must stay Auth, not empty catalog: {models:?}"),
            Err(ProbeError::Auth(_)) => {}
            other => panic!("expected Auth, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn list_models_on_openai_v1_prefix_hits_openai_v1_models() {
        let body = serde_json::to_vec(&serde_json::json!({
            "data": [{ "id": "llama-3.1-8b-instant" }]
        }))
        .expect("json");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_thread = Arc::clone(&seen);
        thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let req = read_http(&mut stream);
                if let Ok(mut log) = seen_thread.lock() {
                    log.push(req.lines().next().unwrap_or("").to_owned());
                }
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&body);
            }
        });
        let base = format!("http://{addr}/openai/v1");
        let ids = list_model_ids(&base, Some(SECRET)).await.expect("200");
        assert_eq!(ids, ["llama-3.1-8b-instant"]);
        let seen = seen.lock().expect("seen").clone();
        assert!(
            seen.iter().any(|line| line.contains("/openai/v1/models")),
            "Groq-style /openai/v1 base must list /openai/v1/models, got {seen:?}"
        );
        assert!(
            seen.iter()
                .all(|line| !line.contains("GET /models ") && !line.starts_with("GET /models\r")),
            "must not GET /models at the origin, got {seen:?}"
        );
    }

    #[tokio::test]
    async fn list_models_keeps_context_length() {
        let body = serde_json::to_vec(&serde_json::json!({
            "data": [{
                "id": "grok-4",
                "context_length": 1_000_000
            }]
        }))
        .expect("json");
        let base = spawn_http(200, "OK", body);
        let models = list_models(&base, Some(SECRET)).await.expect("200");
        assert_eq!(
            advertised_context_for_model(&models, "grok-4"),
            Some(1_000_000)
        );
    }

    #[tokio::test]
    async fn list_models_keeps_grok_build_context_window() {
        let body = serde_json::to_vec(&serde_json::json!({
            "data": [{
                "id": "grok-4.6",
                "context_window": 500_000
            }]
        }))
        .expect("json");
        let base = spawn_http(200, "OK", body);
        let models = list_models(&base, Some(SECRET)).await.expect("200");
        assert_eq!(
            advertised_context_for_model(&models, "grok-4.6"),
            Some(500_000),
            "wiremux 0.10.0 list_models must read context_window"
        );
    }

    #[tokio::test]
    async fn lookup_host_catalog_skips_show_off_11434() {
        let body = serde_json::to_vec(&serde_json::json!({
            "data": [{ "id": "llama3.2:3b" }]
        }))
        .expect("json");
        let (base, seen) = spawn_http_seq(vec![(200, body)]);
        let hints = lookup_host_catalog(&base, None, "llama3.2:3b")
            .await
            .expect("models");
        assert_eq!(hints.advertised_context_tokens, None);
        let seen = seen.lock().expect("seen").clone();
        assert_eq!(
            seen.len(),
            1,
            "must not POST /api/show off :11434, got {seen:?}"
        );
        assert!(
            seen[0].contains("GET") && seen[0].contains("/models"),
            "first request must be GET /models, got {}",
            seen[0]
        );
    }

    #[test]
    fn merge_advertised_catalog_error_stays_none() {
        assert_eq!(
            merge_advertised_context(None, Err(ProbeError::Auth("x".into()))),
            None
        );
        assert_eq!(
            merge_advertised_context(Some(8), Err(ProbeError::Auth("x".into()))),
            Some(8)
        );
    }

    #[test]
    fn host_hints_from_listed_flags_win_and_none_keeps_row() {
        let listed = ListedModel {
            id: "llama3.2:3b".into(),
            advertised_context_tokens: Some(32_768),
            supports_vision: Some(true),
        };
        let both = host_hints_from_listed(Some(4_096), Some(false), &listed);
        assert_eq!(both.advertised_context_tokens, Some(4_096));
        assert_eq!(both.supports_vision, Some(false));
        let context_only = host_hints_from_listed(Some(4_096), None, &listed);
        assert_eq!(context_only.advertised_context_tokens, Some(4_096));
        assert_eq!(context_only.supports_vision, Some(true));
        let vision_only = host_hints_from_listed(None, Some(false), &listed);
        assert_eq!(vision_only.advertised_context_tokens, Some(32_768));
        assert_eq!(vision_only.supports_vision, Some(false));
        let from_row = host_hints_from_listed(None, None, &listed);
        assert_eq!(from_row.advertised_context_tokens, Some(32_768));
        assert_eq!(from_row.supports_vision, Some(true));
    }

    #[tokio::test]
    async fn stream_emits_text_and_finish() {
        let body = b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n".to_vec();
        let base = spawn_http(200, "OK", body);
        let chunks: Vec<_> = client(&base).stream_chat(empty_req()).collect().await;
        let chunks: Vec<ProbeStreamChunk> = chunks.into_iter().map(|c| c.expect("chunk")).collect();
        assert!(
            chunks
                .iter()
                .any(|c| matches!(c, ProbeStreamChunk::TextDelta { text } if text == "hi")),
            "missing text: {chunks:?}"
        );
        assert!(
            chunks.iter().any(|c| matches!(
                c,
                ProbeStreamChunk::Finished {
                    finish: ProbeFinish::Stop
                }
            )),
            "missing finish: {chunks:?}"
        );
    }

    #[tokio::test]
    async fn stream_without_terminal_event_is_scored_transient() {
        let body = b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n".to_vec();
        let base = spawn_http(200, "OK", body);
        let chunks: Vec<_> = client(&base).stream_chat(empty_req()).collect().await;
        let mut saw_text = false;
        let mut terminal = None;
        for chunk in chunks {
            match chunk {
                Ok(ProbeStreamChunk::TextDelta { text }) if text == "hi" => saw_text = true,
                Ok(other) => panic!("unexpected chunk {other:?}"),
                Err(err) => {
                    assert!(terminal.is_none(), "two errors: {terminal:?} then {err:?}");
                    terminal = Some(err);
                }
            }
        }
        assert!(saw_text, "text before the close must still arrive");
        let err = terminal.expect("missing terminal error");
        match &err {
            ProbeError::Transient(msg) => {
                assert!(
                    msg.contains("upstream stream ended before a terminal event"),
                    "{msg}"
                );
                assert!(!err.is_connect());
            }
            other => panic!("expected scored Transient, got {other:?}"),
        }
        let (result, cacheable) =
            resolve_probe(Err(err), "tool_calling").expect("incomplete stream stays scored");
        assert_eq!(result.level, CapabilityLevel::Medium);
        assert!(!cacheable);
    }

    #[tokio::test]
    async fn stream_done_sentinel_is_success() {
        let body =
            b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n".to_vec();
        let base = spawn_http(200, "OK", body);
        let chunks: Vec<_> = client(&base).stream_chat(empty_req()).collect().await;
        let mut saw_text = false;
        for chunk in chunks {
            match chunk.expect("done sentinel is a finished stream") {
                ProbeStreamChunk::TextDelta { text } if text == "hi" => saw_text = true,
                ProbeStreamChunk::Finished { .. } => {}
                other => panic!("unexpected chunk {other:?}"),
            }
        }
        assert!(saw_text, "text before [DONE] must arrive");
    }

    #[tokio::test]
    async fn stream_empty_finish_reason_is_scored_transient() {
        let body =
            b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"\"}]}\n\n"
                .to_vec();
        let base = spawn_http(200, "OK", body);
        let chunks: Vec<_> = client(&base).stream_chat(empty_req()).collect().await;
        let mut saw_text = false;
        let mut terminal = None;
        for chunk in chunks {
            match chunk {
                Ok(ProbeStreamChunk::TextDelta { text }) if text == "hi" => saw_text = true,
                Ok(other) => panic!("unexpected chunk {other:?}"),
                Err(err) => {
                    assert!(terminal.is_none(), "two errors: {terminal:?} then {err:?}");
                    terminal = Some(err);
                }
            }
        }
        assert!(saw_text, "text before the close must still arrive");
        let err = terminal.expect("empty finish_reason is not terminal");
        match &err {
            ProbeError::Transient(msg) => {
                assert!(
                    msg.contains("upstream stream ended before a terminal event"),
                    "{msg}"
                );
                assert!(!err.is_connect());
            }
            other => panic!("expected scored Transient, got {other:?}"),
        }
        let (result, cacheable) =
            resolve_probe(Err(err), "tool_calling").expect("incomplete stream stays scored");
        assert_eq!(result.level, CapabilityLevel::Medium);
        assert!(!cacheable);
    }

    #[test]
    fn ir_request_leaves_cache_breakpoint_and_phase_unset() {
        let req = ProbeRequest {
            messages: vec![
                ProbeMessage {
                    role: ProbeRole::System,
                    content: ProbeContent::Text("be brief".into()),
                    tool_calls: None,
                    tool_call_id: None,
                    cache_breakpoint: false,
                },
                ProbeMessage {
                    role: ProbeRole::Assistant,
                    content: ProbeContent::Text("ok".into()),
                    tool_calls: None,
                    tool_call_id: None,
                    cache_breakpoint: false,
                },
            ],
            tools: Vec::new(),
            model: "m".into(),
            temperature: None,
            max_tokens: None,
            cache: None,
        };
        let ir = ir_request(&req);
        assert!(matches!(
            ir.items.first(),
            Some(IrItem::System {
                text,
                prompt_cache_breakpoint: None,
                content_parts,
            }) if text == "be brief" && content_parts.is_empty()
        ));
        assert!(matches!(
            ir.items.get(1),
            Some(IrItem::Assistant { parts, phase: None })
                if matches!(parts.as_slice(), [IrPart::Text(text)] if text == "ok")
        ));
    }

    #[test]
    fn ir_request_maps_image_part() {
        let req = ProbeRequest {
            messages: vec![ProbeMessage {
                role: ProbeRole::User,
                content: ProbeContent::Parts(vec![ProbeContentPart::ImageBase64 {
                    media_type: "image/png".into(),
                    data: "abc".into(),
                }]),
                tool_calls: None,
                tool_call_id: None,
                cache_breakpoint: false,
            }],
            tools: vec![ProbeTool {
                name: "read_file".into(),
                description: "read".into(),
                parameters: serde_json::json!({"type": "object"}),
            }],
            model: "m".into(),
            temperature: Some(0.2),
            max_tokens: Some(64),
            cache: None,
        };
        let ir = ir_request(&req);
        assert_eq!(ir.model, "m");
        assert_eq!(ir.sampling.max_tokens, Some(64));
        assert!(matches!(
            ir.items.first(),
            Some(IrItem::User { parts }) if matches!(parts.first(), Some(IrPart::ImageBase64 { .. }))
        ));
        assert!(matches!(
            ir.tools.first(),
            Some(IrTool::Function { strict: None, .. })
        ));
    }

    #[test]
    fn ir_request_tool_text_stays_out_of_parts() {
        let req = ProbeRequest {
            messages: vec![ProbeMessage {
                role: ProbeRole::Tool,
                content: ProbeContent::Parts(vec![
                    ProbeContentPart::Text {
                        text: "file body".into(),
                    },
                    ProbeContentPart::ImageBase64 {
                        media_type: "image/png".into(),
                        data: "abc".into(),
                    },
                ]),
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
                cache_breakpoint: false,
            }],
            tools: Vec::new(),
            model: "m".into(),
            temperature: None,
            max_tokens: None,
            cache: None,
        };
        let ir = ir_request(&req);
        match ir.items.first() {
            Some(IrItem::FunctionOutput {
                call_id,
                output,
                parts,
                is_error,
            }) => {
                assert_eq!(call_id, "call_1");
                assert_eq!(output, "file body");
                assert!(!*is_error);
                assert!(matches!(
                    parts.as_slice(),
                    [IrPart::ImageBase64 { media_type, data }]
                        if media_type == "image/png" && data == "abc"
                ));
            }
            other => panic!("expected tool output, got {other:?}"),
        }
    }

    fn text_message(role: ProbeRole, text: &str, breakpoint: bool) -> ProbeMessage {
        ProbeMessage {
            role,
            content: ProbeContent::Text(text.into()),
            tool_calls: None,
            tool_call_id: None,
            cache_breakpoint: breakpoint,
        }
    }

    #[test]
    fn cache_breakpoint_wraps_user_assistant_and_tool_text() {
        let req = ProbeRequest {
            messages: vec![
                text_message(ProbeRole::System, "stable", true),
                text_message(ProbeRole::User, "question", true),
                text_message(ProbeRole::Assistant, "answer", true),
                ProbeMessage {
                    role: ProbeRole::Tool,
                    content: ProbeContent::Text("file body".into()),
                    tool_calls: None,
                    tool_call_id: Some("call_1".into()),
                    cache_breakpoint: true,
                },
            ],
            tools: Vec::new(),
            model: "m".into(),
            temperature: None,
            max_tokens: None,
            cache: Some(ProbePromptCache {
                short_retention: true,
            }),
        };
        let ir = ir_request(&req);
        assert!(matches!(
            &ir.items[0],
            IrItem::System {
                prompt_cache_breakpoint: Some(mode),
                text,
                ..
            } if mode == "explicit" && text == "stable"
        ));
        assert!(matches!(
            &ir.items[1],
            IrItem::User { parts } if matches!(
                parts.as_slice(),
                [IrPart::PromptCacheBreakpoint { mode, inner }]
                    if mode == "explicit" && matches!(inner.as_ref(), IrPart::Text(text) if text == "question")
            )
        ));
        assert!(matches!(
            &ir.items[2],
            IrItem::Assistant { parts, phase: None } if matches!(
                parts.as_slice(),
                [IrPart::PromptCacheBreakpoint { mode, inner }]
                    if mode == "explicit" && matches!(inner.as_ref(), IrPart::Text(text) if text == "answer")
            )
        ));
        assert!(matches!(
            &ir.items[3],
            IrItem::FunctionOutput { output, parts, .. }
                if output.is_empty() && matches!(
                    parts.as_slice(),
                    [IrPart::PromptCacheBreakpoint { mode, inner }]
                        if mode == "explicit" && matches!(inner.as_ref(), IrPart::Text(text) if text == "file body")
                )
        ));
        assert_eq!(ir.sampling.cache.retention.as_deref(), Some("5m"));
        assert!(ir.sampling.cache.enabled);
    }

    #[test]
    fn responses_user_breakpoint_keeps_later_system_out_of_instructions() {
        use wiremux::parse_profile_str;

        let req = ProbeRequest {
            messages: vec![
                text_message(ProbeRole::System, "stable", false),
                text_message(ProbeRole::User, "question", true),
                text_message(ProbeRole::System, "later-note", false),
            ],
            tools: Vec::new(),
            model: "grok-4".into(),
            temperature: None,
            max_tokens: None,
            cache: None,
        };
        let profile = parse_profile_str(
            "schema_version = 1\nid = \"codex\"\nwire = \"responses\"\nbase_url = \"https://api.openai.com\"\nchat_path = \"/v1/responses\"\nauth_scheme = \"bearer\"\n",
        )
        .expect("responses profile");
        let (bytes, report) = encode(Wire::Responses, &ir_request(&req), &profile).expect("encode");
        let body: Value = serde_json::from_slice(&bytes).expect("json");
        assert_eq!(body["instructions"], "stable", "{body}");
        let input = body["input"].as_array().expect("input");
        assert_eq!(
            input[0].pointer("/content/0/text").and_then(Value::as_str),
            Some("question"),
            "{body}"
        );
        assert_eq!(
            input[0]
                .pointer("/content/0/prompt_cache_breakpoint/mode")
                .and_then(Value::as_str),
            Some("explicit"),
            "{body}"
        );
        assert_eq!(
            input[1].pointer("/content/0/text").and_then(Value::as_str),
            Some("later-note"),
            "{body}"
        );
        assert!(
            input[1]
                .pointer("/content/0/prompt_cache_breakpoint")
                .is_none(),
            "a later system item must not gain a breakpoint, got {body}"
        );
        let lines = loss_lines(&report);
        assert!(
            lines.iter().all(|line| !line.contains("later-note")),
            "loss must not move the later note, got {lines:?}"
        );
    }

    #[test]
    fn messages_short_retention_marks_first_system_and_user_only() {
        use wiremux::parse_profile_str;

        let req = ProbeRequest {
            messages: vec![
                text_message(ProbeRole::System, "stable", false),
                text_message(ProbeRole::User, "question", false),
                text_message(ProbeRole::System, "later-note", false),
            ],
            tools: Vec::new(),
            model: "claude".into(),
            temperature: None,
            max_tokens: None,
            cache: Some(ProbePromptCache {
                short_retention: true,
            }),
        };
        let profile = parse_profile_str(
            "schema_version = 1\nid = \"claude\"\nwire = \"messages\"\nbase_url = \"https://api.anthropic.com\"\nchat_path = \"/v1/messages\"\nauth_scheme = \"bearer\"\n",
        )
        .expect("messages profile");
        let ir = ir_request(&req);
        assert!(ir.sampling.cache.enabled);
        assert_eq!(ir.sampling.cache.retention.as_deref(), Some("5m"));
        let (bytes, report) = encode(Wire::Messages, &ir, &profile).expect("encode");
        let body: Value = serde_json::from_slice(&bytes).expect("json");
        let system = body["system"].as_array().expect("system");
        assert_eq!(
            system[0]
                .pointer("/cache_control/type")
                .and_then(Value::as_str),
            Some("ephemeral"),
            "{body}"
        );
        assert!(system[0].pointer("/cache_control/ttl").is_none(), "{body}");
        assert!(
            system
                .get(1)
                .and_then(|block| block.pointer("/cache_control"))
                .is_none(),
            "a later system block stays unmarked, got {body}"
        );
        assert_eq!(
            system
                .get(1)
                .and_then(|block| block.get("text"))
                .and_then(Value::as_str),
            Some("later-note"),
            "the later system block must exist and stay unmarked, got {body}"
        );
        let user = body["messages"]
            .as_array()
            .and_then(|messages| messages.iter().find(|message| message["role"] == "user"))
            .expect("user");
        assert_eq!(
            user.pointer("/content/0/cache_control/type")
                .and_then(Value::as_str),
            Some("ephemeral"),
            "{body}"
        );
        assert!(
            user.pointer("/content/0/cache_control/ttl").is_none(),
            "{body}"
        );
        let lines = loss_lines(&report);
        assert_eq!(
            lines,
            vec![
                "degrade items[2]: system message moved out of the turn list".to_string(),
                "degrade sampling.max_tokens: messages requires max_tokens".to_string(),
            ],
            "later system move, then the unset max_tokens default, got {lines:?}"
        );
    }

    #[test]
    fn messages_breakpoint_drop_is_an_encode_loss_line() {
        use wiremux::parse_profile_str;

        let req = ProbeRequest {
            messages: vec![text_message(ProbeRole::User, "prefix", true)],
            tools: Vec::new(),
            model: "claude".into(),
            temperature: None,
            max_tokens: None,
            cache: None,
        };
        let profile = parse_profile_str(
            "schema_version = 1\nid = \"claude\"\nwire = \"messages\"\nbase_url = \"https://api.anthropic.com\"\nchat_path = \"/v1/messages\"\nauth_scheme = \"bearer\"\n",
        )
        .expect("messages profile");
        let (_bytes, report) = encode(Wire::Messages, &ir_request(&req), &profile).expect("encode");
        let lines = loss_lines(&report);
        assert!(
            lines
                .iter()
                .any(|line| line.starts_with("drop ") && line.contains("prompt cache breakpoint")),
            "{lines:?}"
        );
        let mut response = scored_completion(Vec::new()).expect("empty events still score");
        response.encode_loss = lines.clone();
        assert_eq!(response.finish, ProbeFinish::Stop);
        assert_eq!(response.encode_loss, lines);
        assert!(matches!(
            encode_loss_chunk(&report),
            Some(ProbeStreamChunk::EncodeLoss { lines: chunk }) if chunk == lines
        ));
    }

    #[test]
    fn from_wire_listed_drops_catalog_false_vision() {
        let listed = from_wire_listed(WireListed {
            id: "llama3.2:3b".into(),
            context_tokens: Some(131_072),
            vision: Some(false),
        });
        assert_eq!(listed.supports_vision, None);
        let listed = from_wire_listed(WireListed {
            id: "llava".into(),
            context_tokens: None,
            vision: Some(true),
        });
        assert_eq!(listed.supports_vision, Some(true));
    }

    #[test]
    fn fold_events_routes_arg_delta_by_index() {
        let events = vec![
            IrStreamEvent::ToolCallStart {
                id: "c0".into(),
                name: "read_file".into(),
                thought_signature: None,
                index: 0,
            },
            IrStreamEvent::ToolCallStart {
                id: "c1".into(),
                name: "edit_file".into(),
                thought_signature: None,
                index: 1,
            },
            IrStreamEvent::ToolCallArgDelta {
                delta: r#"{"path":"/tmp/a"}"#.into(),
                index: 0,
            },
            IrStreamEvent::ToolCallArgDelta {
                delta: r#"{"path":"/tmp/b"}"#.into(),
                index: 1,
            },
        ];
        let resp = fold_events(events);
        assert_eq!(resp.tool_calls.len(), 2, "{resp:?}");
        assert_eq!(resp.tool_calls[0].name, "read_file");
        assert_eq!(
            resp.tool_calls[0]
                .arguments
                .get("path")
                .and_then(Value::as_str),
            Some("/tmp/a"),
            "{resp:?}"
        );
        assert_eq!(resp.tool_calls[1].name, "edit_file");
        assert_eq!(
            resp.tool_calls[1]
                .arguments
                .get("path")
                .and_then(Value::as_str),
            Some("/tmp/b"),
            "{resp:?}"
        );
    }

    #[test]
    fn fold_events_keeps_refusal_text() {
        let events = vec![
            IrStreamEvent::RefusalDelta {
                text: "I can't help with that.".into(),
            },
            IrStreamEvent::FinishReason {
                reason: "refusal".into(),
                vendor: None,
            },
        ];
        let response = fold_events(events);
        assert_eq!(response.text, "I can't help with that.");
        assert_eq!(response.finish, ProbeFinish::Safety);
    }

    #[test]
    fn stream_chunk_keeps_refusal_text() {
        assert_eq!(
            stream_chunk(IrStreamEvent::RefusalDelta { text: "no".into() }),
            Some(ProbeStreamChunk::TextDelta { text: "no".into() })
        );
        assert_eq!(
            stream_chunk(IrStreamEvent::RefusalDelta {
                text: String::new()
            }),
            None
        );
    }

    #[test]
    fn fold_events_flushes_same_index_on_tool_call_end() {
        let events = vec![
            IrStreamEvent::ToolCallStart {
                id: "c0".into(),
                name: "read_file".into(),
                thought_signature: None,
                index: 0,
            },
            IrStreamEvent::ToolCallArgDelta {
                delta: r#"{"path":"/tmp/a"}"#.into(),
                index: 0,
            },
            IrStreamEvent::ToolCallEnd,
            IrStreamEvent::ToolCallStart {
                id: "c1".into(),
                name: "edit_file".into(),
                thought_signature: None,
                index: 0,
            },
            IrStreamEvent::ToolCallArgDelta {
                delta: r#"{"path":"/tmp/b"}"#.into(),
                index: 0,
            },
            IrStreamEvent::ToolCallEnd,
        ];
        let resp = fold_events(events);
        assert_eq!(resp.tool_calls.len(), 2, "{resp:?}");
        assert_eq!(resp.tool_calls[0].name, "read_file");
        assert_eq!(resp.tool_calls[0].id, "c0");
        assert_eq!(
            resp.tool_calls[0]
                .arguments
                .get("path")
                .and_then(Value::as_str),
            Some("/tmp/a"),
            "{resp:?}"
        );
        assert_eq!(resp.tool_calls[1].name, "edit_file");
        assert_eq!(resp.tool_calls[1].id, "c1");
        assert_eq!(
            resp.tool_calls[1]
                .arguments
                .get("path")
                .and_then(Value::as_str),
            Some("/tmp/b"),
            "{resp:?}"
        );
    }

    #[test]
    fn messages_context_window_stop_is_length() {
        use wiremux::{Wire, decode_response, parse_profile_str};

        let profile = parse_profile_str(
            "schema_version = 1\nid = \"claude\"\nwire = \"messages\"\nbase_url = \"https://api.anthropic.com\"\nchat_path = \"/v1/messages\"\nauth_scheme = \"bearer\"\n",
        )
        .expect("messages profile");
        let body = br#"{"content":[{"type":"text","text":"partial"}],"stop_reason":"model_context_window_exceeded"}"#;
        let events = decode_response(Wire::Messages, body, &profile).expect("decode");
        let response = scored_completion(events).expect("context window stop is a finish");
        assert_eq!(response.text, "partial");
        assert_eq!(response.finish, ProbeFinish::Length);
    }

    #[test]
    fn responses_incomplete_max_output_is_length() {
        use wiremux::{Wire, decode_response, parse_profile_str};

        let profile = parse_profile_str(
            "schema_version = 1\nid = \"codex\"\nwire = \"responses\"\nbase_url = \"https://api.openai.com\"\nchat_path = \"/v1/responses\"\nauth_scheme = \"bearer\"\n",
        )
        .expect("responses profile");
        let body = br#"{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"cut"}]}]}"#;
        let events = decode_response(Wire::Responses, body, &profile).expect("decode");
        let response = scored_completion(events).expect("max_output_tokens is a finish");
        assert_eq!(response.text, "cut");
        assert_eq!(response.finish, ProbeFinish::Length);
    }

    #[test]
    fn responses_failed_encrypted_leaf_is_not_a_score() {
        use wiremux::{Wire, decode_response, parse_profile_str};

        let profile = parse_profile_str(
            "schema_version = 1\nid = \"codex\"\nwire = \"responses\"\nbase_url = \"https://api.openai.com\"\nchat_path = \"/v1/responses\"\nauth_scheme = \"bearer\"\n",
        )
        .expect("responses profile");
        let body = br#"{"status":"failed","output":[{"type":"reasoning","encrypted_content":"enc-xyz"}],"error":{"message":"please wait","code":"server_error"}}"#;
        let events = decode_response(Wire::Responses, body, &profile).expect("kept leaf stays");
        let err = scored_completion(events).expect_err("failed turn is not a score");
        match err {
            ProbeError::Transient(msg) => {
                assert!(msg.contains("response failed"), "{msg}");
                assert!(!msg.contains("please wait"), "{msg}");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn stream_failed_finish_is_transient() {
        let err = map_stream_event(IrStreamEvent::FinishReason {
            reason: "failed".into(),
            vendor: None,
        })
        .expect_err("failed finish");
        assert!(matches!(err, ProbeError::Transient(msg) if msg == "response failed"));
        let chunk = map_stream_event(IrStreamEvent::FinishReason {
            reason: "stop".into(),
            vendor: None,
        })
        .expect("stop");
        assert_eq!(
            chunk,
            Some(ProbeStreamChunk::Finished {
                finish: ProbeFinish::Stop,
            })
        );
    }
}
