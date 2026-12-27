//! Single public HTTP front door: OpenAI-compatible chat completions (JSON and
//! true token-by-token SSE), model discovery, audio routing, admin key
//! management, and admin-only metrics.

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::{Body, to_bytes};
use axum::extract::{Path, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use bytes::{Bytes, BytesMut};
use futures_util::{FutureExt, stream};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::ffi::{
    ARMOR_FAIL_NONE, ArmorCall, ArmorCancel, ArmorError, ArmorGuard, ArmorJob, ArmorVerdict,
    AudioBackend, AudioError, BackendError, FinishReason, PrefixAttach, PreparedArmor, RingSink,
    StringSink, TokenRing, TokenRingEntry, TokenSlot,
};
use crate::keys::{AuthContext, KeyError, KeyStore};
use crate::metrics::Metrics;
use crate::prefix::{
    Claim, CoalesceKey, LeaderGuard, PrefixCache, PrefixCoalescer, PrefixError, prefix_digest,
};
use crate::scheduler::{Scheduler, SchedulerCompletion, SchedulerError};
use crate::session::{SESSION_HEADER, SessionKey, SessionRequest, parse_session_id};
use crate::speculation::{DEFAULT_VIEW_CAPACITY_TOKENS, SpecFormat, SpecScope, SuffixSpeculator};
use crate::template::DsmlTemplatePlan;
use crate::tokenizer::{HfTokenizer, IncrementalDetokenizer};
use crate::trace_sink::{TracePayload, TraceSampling, TraceSink, TraceToolCall, now_unix_ms};
use crate::wire::{
    ArmorAuthority, ArmorAuthorityError, ChatMessage, ChatRequest, ChunkMeta,
    MAX_EDIT_VIEW_SOURCE_BYTES, MAX_EDIT_VIEW_TOTAL_GENERATED_BYTES, OutputEvent, OutputParser,
    ParsedCallValidator, ParsedOutput, ParsedToolCall, build_prompt, collect_edit_view_documents,
    content_chunk, finish_chunk, reasoning_chunk, resolve_format_options, resolve_max_tokens,
    resolve_sampling, role_chunk, sse_error_frame, sse_frame, tool_args_chunk, tool_start_chunk,
    usage_chunk, validate_tool_choice,
};

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub max_body_bytes: usize,
    pub backend_timeout: Duration,
    pub default_max_tokens: u32,
    pub max_tokens_limit: u32,
    pub max_prompt_tokens: usize,
    /// Joint `prompt + max_tokens` cap (256K/512K/1M configuration).
    pub max_context_tokens: usize,
    pub coalesce_timeout: Duration,
    pub armor_gate_timeout: Duration,
    pub stream_idle_timeout: Duration,
    pub stream_keepalive: Duration,
    pub vision_enabled: bool,
    pub served_model: String,
    pub trace_sink: Option<Arc<TraceSink>>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            max_body_bytes: 16 * 1024 * 1024,
            backend_timeout: Duration::from_secs(120),
            default_max_tokens: 32_768,
            max_tokens_limit: 384_000,
            max_prompt_tokens: 1_048_576,
            max_context_tokens: 1_048_576,
            coalesce_timeout: Duration::from_secs(2),
            armor_gate_timeout: Duration::from_secs(2),
            stream_idle_timeout: Duration::from_secs(120),
            stream_keepalive: Duration::from_secs(15),
            vision_enabled: false,
            served_model: "halomesh-model".to_owned(),
            trace_sink: None,
        }
    }
}

struct TraceCapture {
    sink: Arc<TraceSink>,
    request_id: String,
    prompt_token_ids: Arc<[u32]>,
    raw_request_body: Bytes,
    has_tools_declared: bool,
    sampling: TraceSampling,
}

impl TraceCapture {
    #[allow(clippy::too_many_arguments)]
    fn emit(
        self,
        model: String,
        user_id: u32,
        stream: bool,
        finish_reason: &str,
        prompt_tokens: u64,
        cached_tokens: u64,
        completion_tokens: u64,
        reasoning_tokens: u64,
        ttft_ms: u64,
        tps_x1000: u64,
        completion_token_ids: Vec<u32>,
        parsed: &ParsedOutput,
    ) {
        let tool_calls = parsed
            .tool_calls
            .iter()
            .map(|tc| TraceToolCall {
                id: tc.id.clone(),
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
            })
            .collect();
        self.sink.try_emit(TracePayload {
            request_id: self.request_id,
            ts_ms: now_unix_ms(),
            model,
            user_id,
            stream,
            finish_reason: finish_reason.to_owned(),
            prompt_tokens,
            cached_tokens,
            completion_tokens,
            reasoning_tokens,
            ttft_ms,
            decode_tok_s: (tps_x1000 as f64) / 1000.0,
            has_tools_declared: self.has_tools_declared,
            prompt_token_ids: self.prompt_token_ids,
            completion_token_ids,
            prompt_preview: String::new(),
            reasoning_content: parsed.reasoning.clone(),
            content: parsed.content.clone(),
            tool_calls,
            messages: Value::Array(Vec::new()),
            tools: Value::Array(Vec::new()),
            raw_request_body: Some(self.raw_request_body),
            sampling: self.sampling,
        });
    }
}

#[derive(Clone)]
pub struct AppState {
    pub keys: Arc<KeyStore>,
    pub cache: Arc<Mutex<PrefixCache>>,
    pub coalescer: Arc<PrefixCoalescer>,
    pub scheduler: Arc<Scheduler>,
    pub armor: Arc<dyn ArmorGuard>,
    pub audio: Arc<dyn AudioBackend>,
    pub metrics: Arc<Metrics>,
    pub tokenizer: Arc<HfTokenizer>,
    pub config: AppConfig,
}

#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    kind: &'static str,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            kind,
            message: message.into(),
        }
    }

    fn unauthorized() -> Self {
        Self::new(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "invalid or revoked API key",
        )
    }

    fn forbidden() -> Self {
        Self::new(
            StatusCode::FORBIDDEN,
            "permission_error",
            "admin key required",
        )
    }

    fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }

    fn internal(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", message)
    }

    fn unavailable(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable",
            message,
        )
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({
            "error": {
                "message": self.message,
                "type": self.kind,
                "code": self.status.as_u16(),
            }
        });
        (self.status, Json(body)).into_response()
    }
}

/// RAII lease pinning a prefix checkpoint across the full backend call. The
/// lease is owned by the backend task (never the HTTP handler) so a handler
/// timeout cannot release pages while the backend is still reading them.
struct PrefixLease {
    cache: Arc<Mutex<PrefixCache>>,
    owner: u32,
    checkpoint_id: u64,
}

impl Drop for PrefixLease {
    fn drop(&mut self) {
        if let Ok(mut cache) = self.cache.lock() {
            let _ = cache.release_checkpoint(self.owner, self.checkpoint_id);
        }
    }
}

fn validate_model_name(model: &str) -> Result<(), ApiError> {
    let trimmed = model.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Err(ApiError::bad_request(
            "model must be 1 to 128 printable ASCII characters",
        ));
    }
    if !trimmed.bytes().all(|b| b.is_ascii_graphic() || b == b' ') {
        return Err(ApiError::bad_request(
            "model must contain only printable ASCII characters",
        ));
    }
    Ok(())
}

#[derive(Debug, Default, Deserialize)]
struct CreateKeyRequest {
    user_id: Option<u32>,
    armor_default: Option<bool>,
    admin: Option<bool>,
}

pub fn build_router(state: AppState) -> Router {
    let body_limit = state.config.max_body_bytes;
    Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/v1/models", get(models_list))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/audio/transcriptions", post(audio_transcriptions))
        .route("/admin/keys", get(admin_list_keys).post(admin_create_key))
        .route("/admin/keys/{id}", delete(admin_delete_key))
        .route("/admin/keys/{id}/revoke", post(admin_revoke_key))
        .route("/metrics", get(metrics))
        .layer(axum::extract::DefaultBodyLimit::max(body_limit))
        .with_state(state)
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn ready(State(state): State<AppState>) -> (StatusCode, Json<Value>) {
    let backend = state.scheduler.backend_available();
    let status = if backend {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        Json(json!({
            "status": if backend { "ready" } else { "not_ready" },
            "backend": backend,
            "armor": state.armor.is_available(),
            "audio": state.audio.is_available(),
        })),
    )
}

fn authenticate(headers: &HeaderMap, state: &AppState) -> Result<AuthContext, ApiError> {
    let value = headers
        .get(header::AUTHORIZATION)
        .and_then(|raw| raw.to_str().ok())
        .ok_or_else(ApiError::unauthorized)?;
    let Some(raw_key) = value.strip_prefix("Bearer ") else {
        return Err(ApiError::unauthorized());
    };
    if raw_key.is_empty() || raw_key.len() > 256 {
        return Err(ApiError::unauthorized());
    }
    state
        .keys
        .verify(raw_key)
        .ok_or_else(ApiError::unauthorized)
}

fn require_admin(headers: &HeaderMap, state: &AppState) -> Result<AuthContext, ApiError> {
    let auth = authenticate(headers, state)?;
    if !auth.admin {
        return Err(ApiError::forbidden());
    }
    Ok(auth)
}

fn parse_armor_opt_out(headers: &HeaderMap) -> Result<bool, ApiError> {
    let mut parsed: Option<bool> = None;
    for value in headers.get_all("x-halomesh-armor-opt-out") {
        let raw = value
            .to_str()
            .map_err(|_| ApiError::bad_request("X-HaloMesh-Armor-Opt-Out must be ASCII"))?;
        let current = match raw {
            "true" => true,
            "false" => false,
            _ => {
                return Err(ApiError::bad_request(
                    "X-HaloMesh-Armor-Opt-Out must be exactly true or false",
                ));
            }
        };
        if let Some(previous) = parsed
            && previous != current
        {
            return Err(ApiError::bad_request(
                "conflicting X-HaloMesh-Armor-Opt-Out headers",
            ));
        }
        parsed = Some(current);
    }
    Ok(parsed.unwrap_or(false))
}

fn parse_session_request(
    headers: &HeaderMap,
    auth: &AuthContext,
    model_id: u64,
    tokenizer_hash: [u8; 32],
) -> Result<Option<SessionRequest>, ApiError> {
    let mut values = headers.get_all(SESSION_HEADER).iter();
    let Some(first) = values.next() else {
        return Ok(None);
    };
    if values.next().is_some() {
        return Err(ApiError::bad_request(format!(
            "duplicate {SESSION_HEADER} header"
        )));
    }
    let raw = first
        .to_str()
        .map_err(|_| ApiError::bad_request(format!("{SESSION_HEADER} must be ASCII")))?;
    let session_id = parse_session_id(raw).ok_or_else(|| {
        ApiError::bad_request(format!(
            "{SESSION_HEADER} must be exactly 32 hexadecimal characters"
        ))
    })?;
    // The key uses the authenticated principal, never `target_user`.
    Ok(Some(SessionRequest {
        key: SessionKey::new(auth.user_id, model_id, tokenizer_hash, session_id),
        park_on_finish: true,
    }))
}

fn model_key(model: &str) -> u64 {
    crate::ffi::model_scope_id(model)
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

fn completion_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let digest = blake3::hash(format!("{}:{}:{}", std::process::id(), unix_secs(), seq).as_bytes());
    let hex = digest.to_hex();
    format!("chatcmpl-{}", &hex[..24])
}

async fn read_body(req: Request, limit: usize) -> Result<Bytes, ApiError> {
    to_bytes(req.into_body(), limit)
        .await
        .map_err(|_| ApiError::bad_request("request body too large or unreadable"))
}

async fn models_list(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let _auth = authenticate(&headers, &state)?;
    let body = json!({
        "object": "list",
        "data": [{
            "id": state.config.served_model,
            "object": "model",
            "created": unix_secs(),
            "owned_by": "halomesh"
        }]
    });
    Ok(Json(body).into_response())
}

fn sync_coalescer_fence(state: &AppState, owner: u32) -> Result<(), ApiError> {
    let pending = state
        .cache
        .lock()
        .map_err(|_| ApiError::internal("prefix cache lock poisoned"))?
        .is_purge_pending(owner);
    state.coalescer.set_pending_purge(owner, pending);
    Ok(())
}

fn attach_prefix_headers(
    response: &mut Response,
    first_diff_page: i32,
    system_tools_page: Option<u32>,
) {
    if let Ok(value) = header::HeaderValue::from_str(&first_diff_page.to_string()) {
        response
            .headers_mut()
            .insert("x-halomesh-prefix-first-diff-page", value);
    }
    if let Ok(value) = header::HeaderValue::from_str(&system_tools_page.unwrap_or(0).to_string()) {
        response
            .headers_mut()
            .insert("x-halomesh-system-tools-page", value);
    }
}

fn acquire_hit(
    state: &AppState,
    auth: &AuthContext,
    owner: u32,
    model_id: u64,
    tok_hash: [u8; 32],
    tokens: &[u32],
    image_digests: &[[u8; 32]],
) -> Result<Option<(PrefixLease, PrefixAttach)>, ApiError> {
    let mut cache = state
        .cache
        .lock()
        .map_err(|_| ApiError::internal("prefix cache lock poisoned"))?;
    let key_revoked = !state.keys.dispatch_gate(auth, owner);
    match cache.acquire_for_key(
        owner,
        model_id,
        tok_hash,
        tokens,
        image_digests,
        key_revoked,
    ) {
        Ok(Some(hit)) => {
            let attach = PrefixAttach {
                matched_tokens: hit.matched_tokens as u32,
                page_ids: hit.page_ids,
            };
            let lease = PrefixLease {
                cache: state.cache.clone(),
                owner,
                checkpoint_id: hit.checkpoint_id,
            };
            Ok(Some((lease, attach)))
        }
        Ok(None) => Ok(None),
        Err(PrefixError::AccessDenied) if key_revoked => Err(ApiError::unauthorized()),
        Err(PrefixError::AccessDenied) => Err(ApiError::forbidden()),
        Err(err) => Err(ApiError::internal(err.to_string())),
    }
}

fn publish_checkpoint(
    state: &AppState,
    auth: &AuthContext,
    owner: u32,
    model_id: u64,
    tok_hash: [u8; 32],
    tokens: &[u32],
    image_digests: &[[u8; 32]],
) {
    let Ok(mut cache) = state.cache.lock() else {
        return;
    };
    // Check under the cache lock so a completed revoke cannot race an
    // earlier authorization check and repopulate the purged cache.
    if !state.keys.dispatch_gate(auth, owner) {
        return;
    }
    for attempt in 0..=8 {
        match cache.insert_checkpoint_with_images(
            owner,
            model_id,
            tok_hash,
            tokens.to_vec(),
            image_digests,
        ) {
            Ok(_) => return,
            Err(PrefixError::QuotaExceeded) | Err(PrefixError::Budget(_)) => {
                if attempt == 8 || cache.evict_lru_for(owner).ok().flatten().is_none() {
                    return;
                }
            }
            Err(_) => return,
        }
    }
}

fn map_scheduler_error(error: SchedulerError) -> ApiError {
    match error {
        SchedulerError::KeyRevoked => ApiError::unauthorized(),
        SchedulerError::Capacity => ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit",
            "batch capacity exceeded",
        ),
        SchedulerError::ContextExceeded => {
            ApiError::bad_request("prompt plus reserved output exceeds the context window")
        }
        SchedulerError::FabricBusy => ApiError::unavailable("GPU decode is using the fabric"),
        SchedulerError::Budget(_) => ApiError::unavailable("memory budget exhausted"),
        SchedulerError::Backend(BackendError::Unavailable) => {
            ApiError::unavailable("model backend is not available")
        }
        SchedulerError::Backend(BackendError::TimedOut) => ApiError::new(
            StatusCode::GATEWAY_TIMEOUT,
            "timeout",
            "model backend timed out",
        ),
        SchedulerError::Backend(BackendError::Cancelled) => {
            ApiError::unavailable("model request cancelled")
        }
        SchedulerError::Backend(BackendError::Rejected(message)) => {
            eprintln!("halomesh-control-plane: backend rejected request: {message}");
            ApiError::internal("model backend rejected request")
        }
        SchedulerError::Invalid => ApiError::bad_request("invalid inference request"),
    }
}

const ARMOR_CANCEL_GRACE_MS: u64 = 100;

struct CancelArmorOnDrop {
    cancel: Arc<ArmorCancel>,
    scheduler: Arc<Scheduler>,
    armed: bool,
}

impl Drop for CancelArmorOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.cancel();
            self.scheduler.fabric_gate().notify_waiters();
        }
    }
}

async fn run_armor(
    armor: Arc<dyn ArmorGuard>,
    scheduler: Arc<Scheduler>,
    job: ArmorJob,
    timeout: Duration,
) -> Result<ArmorVerdict, ArmorError> {
    let cancel = Arc::new(ArmorCancel::new());
    let deadline = Instant::now() + timeout;
    let mut cancel_guard = CancelArmorOnDrop {
        cancel: cancel.clone(),
        scheduler: scheduler.clone(),
        armed: true,
    };
    let task_cancel = cancel.clone();
    let gate_scheduler = scheduler.clone();
    let mut handle = tokio::task::spawn_blocking(move || -> Result<ArmorVerdict, ArmorError> {
        // Tokenization, token-budget preflight, and deterministic pre-rails run
        // outside FabricGate; a pre-rail denial returns SOFT_DENY without ever
        // pausing GPU decode.
        let prepared = armor.prepare_tool_calls(&job, deadline, &task_cancel)?;
        let prepared = match prepared {
            PreparedArmor::PreRailDenied(reason) => {
                return Ok(ArmorVerdict::SoftDeny(reason));
            }
            PreparedArmor::Ready(prepared) => prepared,
        };
        if task_cancel.is_cancelled() {
            return Err(ArmorError::Cancelled);
        }
        if Instant::now() >= deadline {
            return Err(ArmorError::TimedOut);
        }
        let Some(_burst) = gate_scheduler
            .fabric_gate()
            .acquire_burst_until(deadline, || task_cancel.is_cancelled())
        else {
            return Err(if task_cancel.is_cancelled() {
                ArmorError::Cancelled
            } else {
                ArmorError::TimedOut
            });
        };
        armor.evaluate_prepared_tool_calls(prepared, &job, deadline, &task_cancel)
    });
    match tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), &mut handle).await {
        Ok(joined) => {
            cancel_guard.armed = false;
            joined.unwrap_or_else(|_| Err(ArmorError::Failed("armor worker join error".to_owned())))
        }
        Err(_) => {
            cancel.cancel();
            scheduler.fabric_gate().notify_waiters();
            // Give the worker one bounded grace window to observe cancel and
            // drop its BurstGuard before the response is returned.
            let _ = tokio::time::timeout(Duration::from_millis(ARMOR_CANCEL_GRACE_MS), &mut handle)
                .await;
            cancel_guard.armed = false;
            Err(ArmorError::TimedOut)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ArmorGateFailure {
    Denied,
    Unavailable,
    Failed,
    TimedOut,
    OverTokenBudget(String),
    AmbiguousHistory(String),
}

impl ArmorGateFailure {
    fn message(&self) -> String {
        match self {
            Self::Denied => "Tool Armor denied tool call".to_owned(),
            Self::Unavailable => {
                "Tool Armor is enabled but no CPU Tool Armor worker is connected".to_owned()
            }
            Self::Failed => "Tool Armor failed closed".to_owned(),
            Self::TimedOut => "Tool Armor timed out".to_owned(),
            Self::OverTokenBudget(reason) => {
                if reason.trim().is_empty() {
                    "Tool Armor token budget exceeded: complete trusted authority plus proposed tool calls exceed 2,048 packed d1-2B tokens; shorten the user request or split the tool calls".to_owned()
                } else {
                    format!(
                        "Tool Armor token budget exceeded: {reason}; shorten the user request or split the tool calls"
                    )
                }
            }
            Self::AmbiguousHistory(reason) => {
                if reason.trim().is_empty() {
                    "Tool Armor failed closed: ambiguous user history; remove blank, invisible, image, or malformed user turns".to_owned()
                } else {
                    format!(
                        "Tool Armor failed closed: ambiguous user history ({reason}); remove blank, invisible, image, or malformed user turns"
                    )
                }
            }
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Self::Denied => "armor_denied",
            Self::OverTokenBudget(_) => "armor_over_token_budget",
            Self::AmbiguousHistory(_) => "armor_ambiguous_history",
            Self::Unavailable | Self::Failed | Self::TimedOut => "service_unavailable",
        }
    }

    fn status(&self) -> StatusCode {
        match self {
            Self::Denied => StatusCode::FORBIDDEN,
            Self::OverTokenBudget(_) | Self::AmbiguousHistory(_) => {
                StatusCode::UNPROCESSABLE_ENTITY
            }
            Self::Unavailable | Self::Failed | Self::TimedOut => StatusCode::SERVICE_UNAVAILABLE,
        }
    }

    fn api_error(self) -> ApiError {
        ApiError::new(self.status(), self.kind(), self.message())
    }
}

/// Single fail-closed Tool Armor gate shared by streaming and non-streaming
/// paths. Any error maps to a non-zero code and never allows a tool call.
async fn armor_gate(
    armor: Arc<dyn ArmorGuard>,
    scheduler: Arc<Scheduler>,
    armor_decision: u32,
    user_id: u32,
    authority: &Result<ArmorAuthority, ArmorAuthorityError>,
    calls: &[ParsedToolCall],
    timeout: Duration,
) -> Result<(), ArmorGateFailure> {
    let has_calls = !calls.is_empty();
    let inspection = if armor_decision == 2 && has_calls {
        match authority {
            Ok(authority) => {
                run_armor(
                    armor,
                    scheduler,
                    armor_job(user_id, authority.as_str(), calls),
                    timeout,
                )
                .await
            }
            Err(ArmorAuthorityError::AmbiguousHistory(reason)) => {
                Err(ArmorError::AmbiguousHistory(reason.clone()))
            }
            Err(ArmorAuthorityError::OverTokenBudget(reason)) => {
                Err(ArmorError::OverTokenBudget(reason.clone()))
            }
        }
    } else {
        Ok(ArmorVerdict::Allow)
    };
    let (verdict, failure) = match &inspection {
        Ok(ArmorVerdict::Allow) => (0, ARMOR_FAIL_NONE),
        Ok(ArmorVerdict::SoftDeny(_)) => (1, ARMOR_FAIL_NONE),
        Err(error) => (1, error.code()),
    };
    match halomesh_core::armor_final_decision(armor_decision, has_calls, verdict, failure) {
        1 => Ok(()),
        2 => Err(match inspection {
            Err(ArmorError::Unavailable) => ArmorGateFailure::Unavailable,
            Err(ArmorError::TimedOut) | Err(ArmorError::Cancelled) => ArmorGateFailure::TimedOut,
            Err(ArmorError::OverTokenBudget(reason)) => {
                ArmorGateFailure::OverTokenBudget(reason.clone())
            }
            Err(ArmorError::AmbiguousHistory(reason)) => {
                ArmorGateFailure::AmbiguousHistory(reason.clone())
            }
            Err(ArmorError::Failed(_)) | Ok(_) => ArmorGateFailure::Failed,
        }),
        _ => Err(ArmorGateFailure::Denied),
    }
}

fn armor_job(user_id: u32, authority: &str, calls: &[ParsedToolCall]) -> ArmorJob {
    ArmorJob {
        user_id,
        user_prompt: authority.to_owned(),
        calls: calls
            .iter()
            .map(|call| ArmorCall {
                name: call.name.clone(),
                arguments_json: call.arguments.clone(),
            })
            .collect(),
        d1_attention: "set",
    }
}

fn reasoning_token_count(tokenizer: &HfTokenizer, reasoning: &str) -> u64 {
    if reasoning.is_empty() {
        return 0;
    }
    tokenizer
        .encode(reasoning)
        .map(|tokens| tokens.len() as u64)
        .unwrap_or(0)
}

fn finish_reason_for(parsed: &ParsedOutput, result: &crate::ffi::BatchResult) -> &'static str {
    if !parsed.tool_calls.is_empty() {
        "tool_calls"
    } else if matches!(result.finish_reason, FinishReason::Length) {
        "length"
    } else {
        "stop"
    }
}

fn tool_calls_json(calls: &[ParsedToolCall]) -> Value {
    Value::Array(
        calls
            .iter()
            .map(|call| {
                json!({
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments}
                })
            })
            .collect(),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_response_message(parsed: &ParsedOutput) -> Value {
    let has_tools = !parsed.tool_calls.is_empty();
    let content = if parsed.content.is_empty() {
        Value::Null
    } else {
        Value::String(parsed.content.clone())
    };
    let tool_calls = if has_tools {
        tool_calls_json(&parsed.tool_calls)
    } else {
        Value::Null
    };
    let mut message = json!({
        "role": "assistant",
        "content": content,
        "tool_calls": tool_calls
    });
    if !parsed.reasoning.is_empty() {
        message.as_object_mut().expect("object").insert(
            "reasoning_content".to_owned(),
            Value::String(parsed.reasoning.clone()),
        );
    }
    message
}

#[allow(clippy::too_many_arguments)]
fn build_non_stream_response(
    model: &str,
    parsed: &ParsedOutput,
    result: &crate::ffi::BatchResult,
    prompt_tokens: u64,
    cached_tokens: u64,
    reasoning_tokens: u64,
    armor_decision: u32,
    opt_out: bool,
) -> Value {
    let output_tokens = result.output_tokens.max(1);
    json!({
        "id": completion_id(),
        "object": "chat.completion",
        "created": unix_secs(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": build_response_message(parsed),
            "finish_reason": finish_reason_for(parsed, result)
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": prompt_tokens.saturating_add(output_tokens),
            "prompt_tokens_details": {"cached_tokens": cached_tokens.min(prompt_tokens)},
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}
        },
        "halomesh": {
            "armor_decision": armor_decision,
            "armor_opt_out": opt_out,
            "cache_hit_tokens": cached_tokens
        }
    })
}

struct PrefixClaimOutcome {
    lease: Option<PrefixLease>,
    attach: Option<PrefixAttach>,
    leader: Option<LeaderGuard>,
}

async fn acquire_or_coalesce(
    state: &AppState,
    auth: &AuthContext,
    target_user: u32,
    model_id: u64,
    tok_hash: [u8; 32],
    tokens: &[u32],
    image_digests: &[[u8; 32]],
) -> Result<PrefixClaimOutcome, ApiError> {
    if let Some((lease, attach)) = acquire_hit(
        state,
        auth,
        target_user,
        model_id,
        tok_hash,
        tokens,
        image_digests,
    )? {
        return Ok(PrefixClaimOutcome {
            lease: Some(lease),
            attach: Some(attach),
            leader: None,
        });
    }
    let key = CoalesceKey {
        owner: target_user,
        model: model_id,
        tokenizer: tok_hash,
        prefix_hash: prefix_digest(tokens, tok_hash, model_id, target_user),
    };
    let deadline = Instant::now() + state.config.coalesce_timeout;
    loop {
        sync_coalescer_fence(state, target_user)?;
        match state.coalescer.claim(key) {
            Claim::Denied => {
                return Ok(PrefixClaimOutcome {
                    lease: None,
                    attach: None,
                    leader: None,
                });
            }
            Claim::Leader(guard) => {
                return Ok(PrefixClaimOutcome {
                    lease: None,
                    attach: None,
                    leader: Some(guard),
                });
            }
            Claim::Waiter(waiter) => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    // Bounded wait expired: proceed independently without
                    // sharing any generated answer.
                    return Ok(PrefixClaimOutcome {
                        lease: None,
                        attach: None,
                        leader: None,
                    });
                }
                let ready = waiter.wait(remaining).await;
                // Recheck authorization and cache after wakeup.
                if !ready && !state.keys.dispatch_gate(auth, target_user) {
                    return Err(ApiError::unauthorized());
                }
                if ready
                    && let Some((lease, attach)) = acquire_hit(
                        state,
                        auth,
                        target_user,
                        model_id,
                        tok_hash,
                        tokens,
                        image_digests,
                    )?
                {
                    return Ok(PrefixClaimOutcome {
                        lease: Some(lease),
                        attach: Some(attach),
                        leader: None,
                    });
                }
                if !ready {
                    // Try once more to become leader; otherwise retry within
                    // the remaining bounded budget.
                    if let Claim::Leader(guard) = state.coalescer.claim(key) {
                        return Ok(PrefixClaimOutcome {
                            lease: None,
                            attach: None,
                            leader: Some(guard),
                        });
                    }
                }
            }
        }
    }
}

/// Per-request ceiling on edit-view tokens tokenized and committed under the
/// speculator lock.
pub const MAX_EDIT_VIEW_TOKENS_PER_REQUEST: usize = DEFAULT_VIEW_CAPACITY_TOKENS * 2;

fn tokenize_edit_views(
    tokenizer: &HfTokenizer,
    messages: &[ChatMessage],
) -> Vec<(SpecFormat, Vec<u32>)> {
    let documents = collect_edit_view_documents(messages);
    let mut tokenized = Vec::with_capacity(documents.len());
    let mut total_bytes = 0usize;
    let mut total_tokens = 0usize;
    // Documents arrive oldest-first; spend the byte/token budgets newest-first,
    // then reverse so newest views are committed last and stay in the ring.
    for document in documents.into_iter().rev() {
        if document.text.len() > MAX_EDIT_VIEW_SOURCE_BYTES {
            continue;
        }
        if total_bytes.saturating_add(document.text.len()) > MAX_EDIT_VIEW_TOTAL_GENERATED_BYTES {
            break;
        }
        let Ok(tokens) = tokenizer.encode(&document.text) else {
            continue;
        };
        if tokens.is_empty() {
            continue;
        }
        let kept = &tokens[tokens.len().saturating_sub(DEFAULT_VIEW_CAPACITY_TOKENS)..];
        let remaining = MAX_EDIT_VIEW_TOKENS_PER_REQUEST.saturating_sub(total_tokens);
        if remaining == 0 {
            break;
        }
        let take = kept.len().min(remaining);
        let kept = &kept[kept.len() - take..];
        if kept.is_empty() {
            continue;
        }
        total_bytes += document.text.len();
        total_tokens += kept.len();
        tokenized.push((document.format, kept.to_vec()));
    }
    tokenized.reverse();
    tokenized
}

fn commit_edit_views_with_gate(
    speculator: &Mutex<SuffixSpeculator>,
    scope: SpecScope,
    collect_and_tokenize: impl FnOnce() -> Vec<(SpecFormat, Vec<u32>)>,
    gate_open: impl Fn() -> bool,
) {
    if !gate_open() {
        return;
    }
    let tokenized = collect_and_tokenize();
    if tokenized.is_empty() {
        return;
    }
    for (format, tokens) in tokenized {
        let Ok(mut guard) = speculator.lock() else {
            return;
        };
        // Re-check under the speculator lock so a concurrent revoke/purge
        // cannot leave a revoked request's views stranded in the store.
        if !gate_open() {
            return;
        }
        guard.commit_document(scope, format, &tokens);
    }
}

/// Spawn bounded background edit-view tokenization and commit. The outer key
/// dispatch gate and per-user purge epoch snapshot run before spawning; each
/// commit re-checks both under the speculator mutex so a concurrent revoke or
/// purge cannot be repopulated by an in-flight task.
fn schedule_edit_view_task<F>(
    keys: Arc<KeyStore>,
    scheduler: Arc<Scheduler>,
    auth: AuthContext,
    scope: SpecScope,
    tokenize: F,
) -> Option<tokio::task::JoinHandle<()>>
where
    F: FnOnce() -> Vec<(SpecFormat, Vec<u32>)> + Send + 'static,
{
    let purge_epoch = scheduler.user_purge_epoch(scope.user_id);
    if !keys.dispatch_gate(&auth, scope.user_id) {
        return None;
    }
    let permit = scheduler.try_edit_view_permit()?;
    Some(tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let gate_keys = keys.clone();
        let gate_scheduler = scheduler.clone();
        let gate = move || {
            gate_keys.dispatch_gate(&auth, scope.user_id)
                && gate_scheduler.user_purge_epoch(scope.user_id) == purge_epoch
        };
        commit_edit_views_with_gate(scheduler.speculator(), scope, tokenize, gate);
    }))
}

/// Tokenize bounded edit document views off the Tokio request path and index
/// them under the user's speculation scope. Only called when the backend
/// consumes seed drafts; the scope mirrors the scheduler/worker scope so
/// owner, model, and tokenizer isolation plus revocation purge cover views.
fn schedule_edit_view_commit(
    state: &AppState,
    auth: &AuthContext,
    scope: SpecScope,
    messages: Vec<ChatMessage>,
) -> Option<tokio::task::JoinHandle<()>> {
    let tokenizer = state.tokenizer.clone();
    schedule_edit_view_task(
        state.keys.clone(),
        state.scheduler.clone(),
        auth.clone(),
        scope,
        move || tokenize_edit_views(&tokenizer, &messages),
    )
}

async fn chat_completions(
    State(state): State<AppState>,
    req: Request,
) -> Result<Response, ApiError> {
    let started = Instant::now();
    let headers = req.headers().clone();
    // Security: authenticate before reading or parsing any body bytes.
    let auth = authenticate(&headers, &state)?;
    let opt_out = parse_armor_opt_out(&headers)?;
    let body = read_body(req, state.config.max_body_bytes).await?;
    let mut request: ChatRequest = serde_json::from_slice(&body)
        .map_err(|err| ApiError::bad_request(format!("invalid JSON: {err}")))?;
    validate_model_name(&request.model)?;
    let max_tokens = resolve_max_tokens(
        &request,
        state.config.default_max_tokens,
        state.config.max_tokens_limit,
    )
    .map_err(ApiError::bad_request)?;
    let sampling = resolve_sampling(&request).map_err(ApiError::bad_request)?;
    let (thinking, _budget) = resolve_format_options(&request).map_err(ApiError::bad_request)?;
    validate_tool_choice(&request, thinking).map_err(ApiError::bad_request)?;

    let target_user = request.requested_user_id.unwrap_or(auth.user_id);
    let armor_decision =
        halomesh_core::armor_decision(auth.user_id, target_user, auth.armor_default, opt_out);
    if armor_decision == 0 {
        return Err(ApiError::forbidden());
    }
    let armor_enforced = armor_decision == 2;
    let call_validator = ParsedCallValidator::from_request(&request);

    let plan = build_prompt(&state.tokenizer, &request, thinking).map_err(ApiError::bad_request)?;
    let trace_capture = state.config.trace_sink.as_ref().map(|sink| TraceCapture {
        sink: sink.clone(),
        request_id: completion_id(),
        prompt_token_ids: plan.tokens.clone(),
        raw_request_body: body.clone(),
        has_tools_declared: request
            .tools
            .as_ref()
            .is_some_and(|tools| !tools.is_empty()),
        sampling: TraceSampling {
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            top_k: sampling.top_k,
            seed: request.seed,
        },
    });
    if !plan.images.is_empty() && !state.config.vision_enabled {
        return Err(ApiError::bad_request(
            "vision is disabled on this gateway; image content is refused",
        ));
    }
    let prompt_len = plan.tokens.len();
    if prompt_len > state.config.max_prompt_tokens {
        return Err(ApiError::bad_request(
            "prompt exceeds configured token limit",
        ));
    }
    let image_extra = plan.images.len().saturating_mul(1024);
    let joint_total = prompt_len
        .checked_add(image_extra)
        .and_then(|v| v.checked_add(max_tokens as usize))
        .ok_or_else(|| ApiError::bad_request("prompt plus max_tokens overflowed"))?;
    if joint_total > state.config.max_context_tokens {
        return Err(ApiError::bad_request(
            "prompt plus max_tokens exceeds the configured context window",
        ));
    }
    let prompt_tokens = prompt_len as u64;
    let model_id = model_key(&request.model);
    let tok_hash = state.tokenizer.hash();
    let divergence = {
        let mut cache = state
            .cache
            .lock()
            .map_err(|_| ApiError::internal("prefix cache lock poisoned"))?;
        cache.observe_prefix_divergence(
            target_user,
            model_id,
            tok_hash,
            &plan.tokens,
            plan.system_tools_page,
        )
    };
    state.metrics.record_prefix_lookup(
        divergence.first_diff_page,
        divergence.diverged_before_system_tools,
        divergence.hit_ratio_milli,
    );
    let session_request = parse_session_request(&headers, &auth, model_id, tok_hash)?;
    let template_plan = if state.scheduler.supports_seed_drafts() {
        DsmlTemplatePlan::build(&request, &state.tokenizer).map(Arc::new)
    } else {
        None
    };

    let use_prefix_cache = state.scheduler.supports_prefix_cache();
    let live_prefix_cache = state.scheduler.backend_uses_live_prefix_cache();
    let outcome = if use_prefix_cache && !live_prefix_cache {
        acquire_or_coalesce(
            &state,
            &auth,
            target_user,
            model_id,
            tok_hash,
            &plan.tokens,
            &plan.image_hashes,
        )
        .await?
    } else if use_prefix_cache {
        match acquire_hit(
            &state,
            &auth,
            target_user,
            model_id,
            tok_hash,
            &plan.tokens,
            &plan.image_hashes,
        )? {
            Some((lease, attach)) => PrefixClaimOutcome {
                lease: Some(lease),
                attach: Some(attach),
                leader: None,
            },
            None => PrefixClaimOutcome {
                lease: None,
                attach: None,
                leader: None,
            },
        }
    } else {
        PrefixClaimOutcome {
            lease: None,
            attach: None,
            leader: None,
        }
    };
    let prefix_lease = outcome.lease;
    let prefix_attach = outcome.attach;
    let leader_guard = outcome.leader;
    let matched_tokens = prefix_attach
        .as_ref()
        .map(|attach| attach.matched_tokens as u64)
        .unwrap_or(0);
    if !state.scheduler.backend_available() {
        if let Some(leader) = leader_guard {
            leader.finish(false);
        }
        return Err(ApiError::unavailable("model backend is not available"));
    }
    let edit_view_task = if state.scheduler.supports_seed_drafts() {
        let messages = std::mem::take(&mut request.messages);
        schedule_edit_view_commit(
            &state,
            &auth,
            SpecScope {
                user_id: target_user,
                model_id,
                tokenizer_hash: state.scheduler.config().tokenizer_fingerprint,
            },
            messages,
        )
    } else {
        None
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let include_usage = request
        .stream_options
        .as_ref()
        .map(|options| options.include_usage)
        .unwrap_or(false);

    if !request.stream {
        let sink = Arc::new(StringSink::default());
        let state_for_task = state.clone();
        let auth_task = auth.clone();
        let tokens_for_task = plan.tokens.clone();
        let image_digests = plan.image_hashes.clone();
        let leader = leader_guard;
        let lease = prefix_lease;
        let (tx, rx) = tokio::sync::oneshot::channel();
        let on_complete: SchedulerCompletion = Box::new(move |result| {
            let success = result.is_ok();
            if success && use_prefix_cache {
                publish_checkpoint(
                    &state_for_task,
                    &auth_task,
                    target_user,
                    model_id,
                    tok_hash,
                    &tokens_for_task,
                    &image_digests,
                );
            }
            drop(lease);
            if let Some(leader) = leader {
                leader.finish(success);
            }
            let _ = tx.send(result);
        });
        state
            .scheduler
            .submit_async_with_prefix_hints(
                &auth,
                target_user,
                &request.model,
                plan.tokens.to_vec(),
                max_tokens,
                sampling,
                armor_enforced,
                prefix_attach,
                request.seed,
                cancel.clone(),
                plan.images.clone(),
                session_request,
                template_plan,
                plan.prefix_boundaries.clone(),
                plan.system_tools_page,
                sink.clone(),
                on_complete,
            )
            .map_err(map_scheduler_error)?;
        let joined = tokio::time::timeout(state.config.backend_timeout, rx)
            .await
            .map_err(|_| {
                cancel.store(true, Ordering::Release);
                ApiError::new(StatusCode::GATEWAY_TIMEOUT, "timeout", "backend timed out")
            })?;
        let result = match joined {
            Err(_) => return Err(ApiError::internal("backend task join error")),
            Ok(Err(err)) => return Err(map_scheduler_error(err)),
            Ok(Ok(value)) => value,
        };
        let text = sink
            .text
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default();
        let output_text = if text.is_empty() {
            if !state.scheduler.backend_emits_text() {
                let ids = sink
                    .token_ids
                    .lock()
                    .map(|guard| guard.clone())
                    .unwrap_or_default();
                let mut detok = state.tokenizer.incremental();
                let mut streamed = String::new();
                for id in ids {
                    streamed.push_str(&detok.push(id));
                }
                streamed.push_str(&detok.finish());
                if streamed.is_empty() {
                    result.output_text.clone()
                } else {
                    streamed
                }
            } else {
                result.output_text.clone()
            }
        } else {
            text
        };
        let mut parser =
            OutputParser::new_for_prompt(plan.thinking_enabled, plan.prompt_opens_think);
        parser
            .push(&output_text)
            .map_err(|err| ApiError::internal(format!("malformed model output: {err}")))?;
        parser
            .finish()
            .map_err(|err| ApiError::internal(format!("malformed model output: {err}")))?;
        let parsed = parser.parsed();
        call_validator
            .validate(&parsed)
            .map_err(|err| ApiError::internal(format!("invalid model tool call: {err}")))?;
        armor_gate(
            state.armor.clone(),
            state.scheduler.clone(),
            armor_decision,
            target_user,
            &plan.armor_authority,
            &parsed.tool_calls,
            state.config.armor_gate_timeout,
        )
        .await
        .map_err(ArmorGateFailure::api_error)?;
        let cached_tokens = if live_prefix_cache {
            // The engine owns the KV pages; its hit count is ground truth even
            // when the software checkpoint matched more or less.
            result.cache_hit_tokens.min(prompt_tokens)
        } else {
            matched_tokens
                .max(result.cache_hit_tokens)
                .min(prompt_tokens)
        };
        let reasoning_tokens = reasoning_token_count(&state.tokenizer, &parsed.reasoning);
        let elapsed_ms = started.elapsed().as_millis().max(1) as u64;
        let ttft_ms = sink
            .first_emit_at
            .lock()
            .ok()
            .and_then(|guard| *guard)
            .map(|first| first.duration_since(started).as_millis().max(1) as u64)
            .unwrap_or(elapsed_ms);
        let output_tokens = result.output_tokens.max(1);
        let tps_x1000 = output_tokens
            .saturating_mul(1_000_000)
            .checked_div(elapsed_ms)
            .unwrap_or(0);
        state.metrics.record(crate::metrics::Record {
            user_id: auth.user_id,
            model: &request.model,
            input_tokens: prompt_tokens,
            output_tokens,
            ttft_ms,
            tok_per_sec_x1000: tps_x1000,
            cache_hit_tokens: cached_tokens,
            armor_opt_out: opt_out,
        });
        if let Some(capture) = trace_capture {
            let completion_ids = sink
                .token_ids
                .lock()
                .map(|guard| guard.clone())
                .unwrap_or_default();
            let finish_reason = finish_reason_for(&parsed, &result);
            capture.emit(
                request.model.clone(),
                auth.user_id,
                false,
                finish_reason,
                prompt_tokens,
                cached_tokens,
                output_tokens,
                reasoning_tokens,
                ttft_ms,
                tps_x1000,
                completion_ids,
                &parsed,
            );
        }
        if let Some(task) = edit_view_task {
            let _ = task.await;
        }
        let body = build_non_stream_response(
            &request.model,
            &parsed,
            &result,
            prompt_tokens,
            cached_tokens,
            reasoning_tokens,
            armor_decision,
            opt_out,
        );
        let mut response = Json(body).into_response();
        attach_prefix_headers(
            &mut response,
            divergence.first_diff_page,
            plan.system_tools_page,
        );
        Ok(response)
    } else {
        let use_engine_text = state.scheduler.backend_emits_text();
        let ring = if use_engine_text {
            TokenRing::with_text(true)
        } else {
            TokenRing::new()
        };
        let state_for_task = state.clone();
        let auth_task = auth.clone();
        let tokens_for_task = plan.tokens.clone();
        let image_digests = plan.image_hashes.clone();
        let leader = leader_guard;
        let lease = prefix_lease;
        let ring_for_task = ring.clone();
        let on_complete: SchedulerCompletion = Box::new(move |result| {
            let success = result.is_ok();
            if success && use_prefix_cache {
                publish_checkpoint(
                    &state_for_task,
                    &auth_task,
                    target_user,
                    model_id,
                    tok_hash,
                    &tokens_for_task,
                    &image_digests,
                );
            }
            drop(lease);
            if let Some(leader) = leader {
                leader.finish(success);
            }
            let ring_result = match result {
                Ok(value) => Ok(value),
                Err(SchedulerError::Backend(err)) => Err(err),
                Err(other) => Err(BackendError::Rejected(other.to_string())),
            };
            ring_for_task.finish(ring_result);
        });
        state
            .scheduler
            .submit_async_with_prefix_hints(
                &auth,
                target_user,
                &request.model,
                plan.tokens.to_vec(),
                max_tokens,
                sampling,
                armor_enforced,
                prefix_attach,
                request.seed,
                cancel.clone(),
                plan.images.clone(),
                session_request,
                template_plan,
                plan.prefix_boundaries.clone(),
                plan.system_tools_page,
                Arc::new(RingSink {
                    ring: ring.clone(),
                    seq_id: 1,
                }),
                on_complete,
            )
            .map_err(map_scheduler_error)?;
        let meta = ChunkMeta {
            id: completion_id(),
            created: unix_secs(),
            model: request.model.clone(),
            include_usage,
        };
        let sse = SseState::new(
            ring,
            meta,
            started,
            plan.thinking_enabled,
            plan.prompt_opens_think,
            armor_decision,
            state.armor.clone(),
            state.scheduler.clone(),
            state.config.armor_gate_timeout,
            target_user,
            plan.armor_authority.clone(),
            prompt_tokens,
            matched_tokens,
            live_prefix_cache,
            state.tokenizer.clone(),
            state.metrics.clone(),
            auth.user_id,
            request.model.clone(),
            opt_out,
            cancel,
            call_validator,
            state.config.stream_idle_timeout,
            state.config.stream_keepalive,
            use_engine_text,
            trace_capture,
            edit_view_task,
        );
        let byte_stream = stream::unfold(sse, |mut sse| async move {
            sse.next_bytes().await.map(|bytes| (bytes, sse))
        });
        let mut response = Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-cache")
            .header("x-accel-buffering", "no")
            .body(Body::from_stream(byte_stream))
            .map_err(|_| ApiError::internal("failed to build SSE response"))?;
        let header_cached = if live_prefix_cache { 0 } else { matched_tokens };
        response.headers_mut().insert(
            "x-halomesh-cached-tokens",
            header::HeaderValue::from_str(&header_cached.to_string())
                .unwrap_or_else(|_| header::HeaderValue::from_static("0")),
        );
        attach_prefix_headers(
            &mut response,
            divergence.first_diff_page,
            plan.system_tools_page,
        );
        Ok(response)
    }
}

struct SseState {
    ring: Arc<TokenRing>,
    use_engine_text: bool,
    detokenizer: Option<IncrementalDetokenizer>,
    slots: Vec<TokenSlot>,
    entries: Vec<TokenRingEntry>,
    parser: OutputParser,
    meta: ChunkMeta,
    queue: VecDeque<Bytes>,
    started: Instant,
    first_token_at: Option<Instant>,
    last_activity: Instant,
    armor_decision: u32,
    armor: Arc<dyn ArmorGuard>,
    scheduler: Arc<Scheduler>,
    armor_gate_timeout: Duration,
    user_id: u32,
    armor_authority: Result<ArmorAuthority, ArmorAuthorityError>,
    prompt_tokens: u64,
    matched_tokens: u64,
    live_prefix_cache: bool,
    tokenizer: Arc<HfTokenizer>,
    metrics: Arc<Metrics>,
    metric_user: u32,
    model: String,
    armor_opt_out: bool,
    pending_tool_events: Vec<OutputEvent>,
    finalized: bool,
    cancel: Arc<AtomicBool>,
    call_validator: ParsedCallValidator,
    idle_timeout: Duration,
    keepalive: Duration,
    trace_capture: Option<TraceCapture>,
    completion_token_ids: Vec<u32>,
    edit_view_task: Option<tokio::task::JoinHandle<()>>,
}

impl Drop for SseState {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

impl SseState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        ring: Arc<TokenRing>,
        meta: ChunkMeta,
        started: Instant,
        thinking: bool,
        prompt_opens_think: bool,
        armor_decision: u32,
        armor: Arc<dyn ArmorGuard>,
        scheduler: Arc<Scheduler>,
        armor_gate_timeout: Duration,
        user_id: u32,
        armor_authority: Result<ArmorAuthority, ArmorAuthorityError>,
        prompt_tokens: u64,
        matched_tokens: u64,
        live_prefix_cache: bool,
        tokenizer: Arc<HfTokenizer>,
        metrics: Arc<Metrics>,
        metric_user: u32,
        model: String,
        armor_opt_out: bool,
        cancel: Arc<AtomicBool>,
        call_validator: ParsedCallValidator,
        idle_timeout: Duration,
        keepalive: Duration,
        use_engine_text: bool,
        trace_capture: Option<TraceCapture>,
        edit_view_task: Option<tokio::task::JoinHandle<()>>,
    ) -> Self {
        let mut queue = VecDeque::new();
        queue.push_back(Bytes::from(sse_frame(&role_chunk(&meta))));
        let detokenizer = if use_engine_text {
            None
        } else {
            Some(tokenizer.incremental())
        };
        Self {
            ring,
            use_engine_text,
            detokenizer,
            slots: Vec::with_capacity(16),
            entries: Vec::with_capacity(16),
            parser: OutputParser::new_for_prompt(thinking, prompt_opens_think),
            meta,
            queue,
            started,
            first_token_at: None,
            last_activity: Instant::now(),
            armor_decision,
            armor,
            scheduler,
            armor_gate_timeout,
            user_id,
            armor_authority,
            prompt_tokens,
            matched_tokens,
            live_prefix_cache,
            tokenizer,
            metrics,
            metric_user,
            model,
            armor_opt_out,
            pending_tool_events: Vec::new(),
            finalized: false,
            cancel,
            call_validator,
            idle_timeout,
            keepalive,
            trace_capture,
            completion_token_ids: Vec::new(),
            edit_view_task,
        }
    }

    fn push_json(&mut self, json: String) {
        self.queue.push_back(Bytes::from(sse_frame(&json)));
    }

    fn mark_first(&mut self) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
    }

    fn emit_tool_event(&mut self, event: &OutputEvent) {
        match event {
            OutputEvent::ToolCallStart { index, id, name } => {
                self.mark_first();
                self.push_json(tool_start_chunk(&self.meta, *index, id, name));
            }
            OutputEvent::ToolCallArgs { index, args } => {
                self.mark_first();
                self.push_json(tool_args_chunk(&self.meta, *index, args));
            }
            OutputEvent::ToolCallEnd { .. } | OutputEvent::ToolCallsReady => {}
            OutputEvent::Reasoning(_) | OutputEvent::Content(_) => {}
        }
    }

    fn process_events(&mut self, events: Vec<OutputEvent>) {
        for event in events {
            match event {
                OutputEvent::Reasoning(text) => {
                    if !text.is_empty() {
                        self.mark_first();
                        self.push_json(reasoning_chunk(&self.meta, &text));
                    }
                }
                OutputEvent::Content(text) => {
                    if !text.is_empty() {
                        self.mark_first();
                        self.push_json(content_chunk(&self.meta, &text));
                    }
                }
                tool @ (OutputEvent::ToolCallStart { .. }
                | OutputEvent::ToolCallArgs { .. }
                | OutputEvent::ToolCallEnd { .. }) => {
                    self.pending_tool_events.push(tool);
                }
                OutputEvent::ToolCallsReady => {}
            }
        }
    }

    fn fail(&mut self, message: &str, kind: &str, code: u16) {
        self.cancel.store(true, Ordering::Release);
        self.queue
            .push_back(Bytes::from(sse_error_frame(message, kind, code)));
        self.finalized = true;
    }

    fn consume_slot(&mut self, slot: TokenSlot, text: &str) {
        self.last_activity = Instant::now();
        if self.trace_capture.is_some() {
            self.completion_token_ids.push(slot.token_id);
        }
        let rendered = match &mut self.detokenizer {
            Some(detok) => detok.push(slot.token_id),
            None => text.to_owned(),
        };
        if rendered.is_empty() {
            return;
        }
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
        match self.parser.push(&rendered) {
            Ok(events) => self.process_events(events),
            Err(err) => self.fail(
                &format!("malformed model output: {err}"),
                "server_error",
                500,
            ),
        }
    }

    fn drain_ready(&mut self) {
        if self.finalized {
            return;
        }
        if self.use_engine_text {
            let mut entries = std::mem::take(&mut self.entries);
            entries.clear();
            self.ring.drain_entries(&mut entries);
            for entry in &entries {
                self.consume_slot(entry.slot, &entry.text);
                if self.finalized {
                    break;
                }
            }
            self.entries = entries;
        } else {
            let mut slots = std::mem::take(&mut self.slots);
            slots.clear();
            self.ring.drain(&mut slots);
            for slot in &slots {
                self.consume_slot(*slot, "");
                if self.finalized {
                    break;
                }
            }
            self.slots = slots;
        }
    }

    async fn finalize(&mut self) {
        if self.finalized {
            return;
        }
        if self.ring.overflow.load(Ordering::Acquire) {
            self.fail("token stream backpressure overflow", "server_error", 500);
            return;
        }
        self.drain_ready();
        let result = match self.ring.take_result() {
            Some(Ok(result)) => result,
            Some(Err(err)) => {
                if let BackendError::Rejected(message) = &err {
                    eprintln!("halomesh-control-plane: backend rejected request: {message}");
                }
                let (kind, code, message) = match err {
                    BackendError::Unavailable => {
                        ("service_unavailable", 503, "model backend is not available")
                    }
                    BackendError::TimedOut => ("timeout", 504, "model backend timed out"),
                    BackendError::Cancelled => ("server_error", 500, "model request cancelled"),
                    BackendError::Rejected(_) => {
                        ("server_error", 500, "model backend rejected request")
                    }
                };
                self.fail(message, kind, code);
                return;
            }
            None => {
                self.fail("model backend produced no result", "server_error", 500);
                return;
            }
        };
        let tail = self
            .detokenizer
            .as_mut()
            .map(IncrementalDetokenizer::finish)
            .unwrap_or_default();
        if !tail.is_empty() {
            match self.parser.push(&tail) {
                Ok(events) => self.process_events(events),
                Err(err) => {
                    self.fail(
                        &format!("malformed model output: {err}"),
                        "server_error",
                        500,
                    );
                    return;
                }
            }
        }
        match self.parser.finish() {
            Ok(events) => self.process_events(events),
            Err(err) => {
                self.fail(
                    &format!("malformed model output: {err}"),
                    "server_error",
                    500,
                );
                return;
            }
        }
        let parsed = self.parser.parsed();
        if let Err(err) = self.call_validator.validate(&parsed) {
            self.fail(
                &format!("invalid model tool call: {err}"),
                "server_error",
                500,
            );
            return;
        }
        let armor_authority = self.armor_authority.clone();
        let tool_calls = parsed.tool_calls.clone();
        if let Err(failure) = armor_gate(
            self.armor.clone(),
            self.scheduler.clone(),
            self.armor_decision,
            self.user_id,
            &armor_authority,
            &tool_calls,
            self.armor_gate_timeout,
        )
        .await
        {
            let message = failure.message();
            self.fail(&message, failure.kind(), failure.status().as_u16());
            return;
        }
        let pending = std::mem::take(&mut self.pending_tool_events);
        for event in pending {
            self.emit_tool_event(&event);
        }
        let finish_reason = finish_reason_for(&parsed, &result);
        self.push_json(finish_chunk(&self.meta, finish_reason));
        let output_tokens = result.output_tokens.max(1);
        let cached_tokens = if self.live_prefix_cache {
            result.cache_hit_tokens.min(self.prompt_tokens)
        } else {
            self.matched_tokens
                .max(result.cache_hit_tokens)
                .min(self.prompt_tokens)
        };
        let reasoning_tokens = reasoning_token_count(&self.tokenizer, &parsed.reasoning);
        if self.meta.include_usage {
            self.push_json(usage_chunk(
                &self.meta,
                self.prompt_tokens,
                output_tokens,
                cached_tokens,
                reasoning_tokens,
            ));
        }
        self.queue.push_back(Bytes::from("data: [DONE]\n\n"));
        let elapsed_ms = self.started.elapsed().as_millis().max(1) as u64;
        let ttft_ms = self
            .first_token_at
            .unwrap_or_else(Instant::now)
            .duration_since(self.started)
            .as_millis()
            .max(1) as u64;
        let tps_x1000 = output_tokens
            .saturating_mul(1_000_000)
            .checked_div(elapsed_ms)
            .unwrap_or(0);
        self.metrics.record(crate::metrics::Record {
            user_id: self.metric_user,
            model: &self.model,
            input_tokens: self.prompt_tokens,
            output_tokens,
            ttft_ms,
            tok_per_sec_x1000: tps_x1000,
            cache_hit_tokens: cached_tokens,
            armor_opt_out: self.armor_opt_out,
        });
        if let Some(capture) = self.trace_capture.take() {
            let completion_ids = std::mem::take(&mut self.completion_token_ids);
            capture.emit(
                self.model.clone(),
                self.metric_user,
                true,
                finish_reason,
                self.prompt_tokens,
                cached_tokens,
                output_tokens,
                reasoning_tokens,
                ttft_ms,
                tps_x1000,
                completion_ids,
                &parsed,
            );
        }
        if let Some(task) = self.edit_view_task.take() {
            // Edit-view indexing is best-effort; never hold the [DONE] flush
            // behind an unfinished tokenization worker.
            let _ = task.now_or_never();
        }
        self.finalized = true;
    }

    fn flush_queue(&mut self) -> Bytes {
        if self.queue.len() == 1 {
            return self.queue.pop_front().expect("single queued SSE frame");
        }
        let mut out = BytesMut::new();
        while let Some(chunk) = self.queue.pop_front() {
            out.extend_from_slice(&chunk);
        }
        out.freeze()
    }

    async fn next_bytes(&mut self) -> Option<Result<Bytes, Infallible>> {
        loop {
            if !self.queue.is_empty() {
                return Some(Ok(self.flush_queue()));
            }
            if self.finalized {
                return None;
            }
            self.drain_ready();
            if !self.queue.is_empty() {
                return Some(Ok(self.flush_queue()));
            }
            if self.finalized {
                continue;
            }
            if self.ring.done.load(Ordering::Acquire) {
                // Producer finished: drain slots pushed before the done store
                // was observed, then finalize exactly once.
                self.drain_ready();
                if !self.queue.is_empty() {
                    return Some(Ok(self.flush_queue()));
                }
                if self.finalized {
                    continue;
                }
                self.finalize().await;
                continue;
            }
            let ring = self.ring.clone();
            let notified = ring.wake.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            ring.begin_wait();
            self.drain_ready();
            if self.ring.done.load(Ordering::Acquire) || !self.queue.is_empty() || self.finalized {
                ring.end_wait();
                continue;
            }
            let wait = self.keepalive.min(
                self.idle_timeout
                    .saturating_sub(self.last_activity.elapsed()),
            );
            match tokio::time::timeout(wait, notified).await {
                Ok(()) => continue,
                Err(_) => {
                    ring.end_wait();
                    if self.last_activity.elapsed() >= self.idle_timeout {
                        self.fail("stream idle timeout", "timeout", 504);
                    } else {
                        self.queue.push_back(Bytes::from_static(b": keepalive\n\n"));
                    }
                }
            }
        }
    }
}

async fn audio_transcriptions(
    State(state): State<AppState>,
    req: Request,
) -> Result<Response, ApiError> {
    let headers = req.headers().clone();
    // Authenticate before reading or parsing multipart bodies.
    let auth = authenticate(&headers, &state)?;
    if !state.audio.is_available() {
        return Err(ApiError::unavailable(
            "audio worker routing is configured but no audio worker is available",
        ));
    }
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_owned();
    let body = read_body(req, state.config.max_body_bytes).await?;
    let form = parse_multipart(&content_type, &body).map_err(ApiError::bad_request)?;
    let file = form
        .fields
        .get("file")
        .ok_or_else(|| ApiError::bad_request("multipart field 'file' is required"))?;
    let filename = file
        .filename
        .clone()
        .unwrap_or_else(|| "audio.bin".to_owned());
    let bytes = file.bytes.clone();
    let model = form
        .fields
        .get("model")
        .and_then(|field| String::from_utf8(field.bytes.clone()).ok())
        .unwrap_or_else(|| "halomesh-audio".to_owned());
    let audio = state.audio.clone();
    let user_id = auth.user_id;
    let result =
        tokio::task::spawn_blocking(move || audio.transcribe(user_id, &model, &filename, &bytes))
            .await
            .map_err(|_| ApiError::internal("audio worker join error"))?;
    match result {
        Ok(result) => Ok(Json(json!({"text": result.text})).into_response()),
        Err(AudioError::Unavailable) => Err(ApiError::unavailable("audio worker is unavailable")),
        Err(AudioError::Failed(_)) => Err(ApiError::internal("audio worker failed")),
    }
}

struct MultipartField {
    filename: Option<String>,
    bytes: Vec<u8>,
}

struct MultipartForm {
    fields: HashMap<String, MultipartField>,
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn parse_boundary(content_type: &str) -> Result<String, String> {
    if !content_type
        .to_ascii_lowercase()
        .starts_with("multipart/form-data")
    {
        return Err("audio upload must be multipart/form-data".to_owned());
    }
    let mut boundary: Option<String> = None;
    for part in content_type.split(';').map(str::trim) {
        if let Some(value) = part.strip_prefix("boundary=") {
            if boundary.is_some() {
                return Err("duplicate multipart boundary".to_owned());
            }
            let value = value.trim_matches('"');
            if value.is_empty() || value.len() > 70 {
                return Err("invalid multipart boundary".to_owned());
            }
            if !value.bytes().all(|b| {
                b.is_ascii_alphanumeric()
                    || matches!(
                        b,
                        b'\''
                            | b'('
                            | b')'
                            | b'+'
                            | b'_'
                            | b','
                            | b'-'
                            | b'.'
                            | b'/'
                            | b':'
                            | b'='
                            | b'?'
                    )
            }) {
                return Err("invalid multipart boundary".to_owned());
            }
            boundary = Some(value.to_owned());
        }
    }
    boundary.ok_or_else(|| "missing multipart boundary".to_owned())
}

fn parse_disposition(header_text: &str) -> Result<(String, Option<String>), String> {
    let lower = header_text.to_ascii_lowercase();
    let Some(pos) = lower.find("content-disposition:") else {
        return Err("multipart part is missing Content-Disposition".to_owned());
    };
    let line = header_text[pos + "content-disposition:".len()..]
        .lines()
        .next()
        .unwrap_or_default();
    let mut parts = line.split(';').map(str::trim);
    let first = parts.next().unwrap_or_default();
    if !first.eq_ignore_ascii_case("form-data") {
        return Err("multipart part must be form-data".to_owned());
    }
    let mut name: Option<String> = None;
    let mut filename: Option<String> = None;
    for part in parts {
        if let Some(raw) = part.strip_prefix("name=") {
            if name.is_some() {
                return Err("duplicate field name attribute".to_owned());
            }
            let value = raw.trim_matches('"');
            if value.is_empty() || value.len() > 64 || value.bytes().any(|b| b < 0x20 || b == 0x7f)
            {
                return Err("invalid multipart field name".to_owned());
            }
            name = Some(value.to_owned());
        } else if let Some(raw) = part.strip_prefix("filename=") {
            let value = raw.trim_matches('"');
            if value.len() > 255 || value.bytes().any(|b| b < 0x20 || b == 0x7f) {
                return Err("invalid multipart filename".to_owned());
            }
            filename = Some(value.to_owned());
        }
    }
    let name = name.ok_or_else(|| "multipart part is missing name".to_owned())?;
    Ok((name, filename))
}

fn parse_multipart(content_type: &str, body: &[u8]) -> Result<MultipartForm, String> {
    let boundary = parse_boundary(content_type)?;
    let delimiter = format!("--{boundary}");
    let delimiter = delimiter.as_bytes();
    let mut fields = HashMap::new();
    if !body.starts_with(delimiter) {
        return Err("multipart body does not start with boundary".to_owned());
    }
    let mut cursor = 0usize;
    let mut parts = 0usize;
    loop {
        if !body[cursor..].starts_with(delimiter) {
            return Err("malformed multipart boundary sequence".to_owned());
        }
        cursor += delimiter.len();
        if body[cursor..].starts_with(b"--") {
            cursor += 2;
            if body[cursor..].starts_with(b"\r\n") {
                cursor += 2;
            }
            if cursor != body.len() {
                return Err("unexpected bytes after closing multipart boundary".to_owned());
            }
            break;
        }
        if !body[cursor..].starts_with(b"\r\n") {
            return Err("malformed multipart delimiter".to_owned());
        }
        cursor += 2;
        let Some(header_end_rel) = find_bytes(&body[cursor..], b"\r\n\r\n") else {
            return Err("truncated multipart headers".to_owned());
        };
        if header_end_rel > 8 * 1024 {
            return Err("multipart headers too large".to_owned());
        }
        let header_end = cursor + header_end_rel;
        let headers = std::str::from_utf8(&body[cursor..header_end])
            .map_err(|_| "multipart headers are not UTF-8".to_owned())?;
        let data_start = header_end + 4;
        // The next delimiter must be preceded by CRLF and start a line.
        let needle = {
            let mut needle = Vec::with_capacity(2 + delimiter.len());
            needle.extend_from_slice(b"\r\n");
            needle.extend_from_slice(delimiter);
            needle
        };
        let Some(next_rel) = find_bytes(&body[data_start..], &needle) else {
            return Err("unterminated multipart part".to_owned());
        };
        let data_end = data_start + next_rel;
        let data = &body[data_start..data_end];
        let (name, filename) = parse_disposition(headers)?;
        if fields.contains_key(&name) {
            return Err(format!("duplicate multipart field: {name}"));
        }
        fields.insert(
            name,
            MultipartField {
                filename,
                bytes: data.to_vec(),
            },
        );
        parts += 1;
        if parts > 16 {
            return Err("too many multipart fields".to_owned());
        }
        cursor = data_end + 2;
    }
    Ok(MultipartForm { fields })
}

async fn admin_list_keys(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let _admin = require_admin(&headers, &state)?;
    let keys = state
        .keys
        .list()
        .map_err(|err| ApiError::internal(err.to_string()))?;
    Ok(Json(json!({"keys": keys})).into_response())
}

async fn admin_create_key(
    State(state): State<AppState>,
    req: Request,
) -> Result<Response, ApiError> {
    let headers = req.headers().clone();
    let admin = require_admin(&headers, &state)?;
    let body = read_body(req, state.config.max_body_bytes).await?;
    let request: CreateKeyRequest = serde_json::from_slice(&body)
        .map_err(|err| ApiError::bad_request(format!("invalid JSON: {err}")))?;
    // Revalidate the admin credential at the mutation commit point.
    if !state.keys.dispatch_gate(&admin, admin.user_id) {
        return Err(ApiError::unauthorized());
    }
    let armor_default = request.armor_default.unwrap_or(true);
    let admin_flag = request.admin.unwrap_or(false);
    let created = state
        .keys
        .add_key(request.user_id, armor_default, admin_flag)
        .map_err(|err| match err {
            KeyError::InvalidUserId(msg) => ApiError::bad_request(msg),
            KeyError::IdSpaceExhausted => ApiError::unavailable(err.to_string()),
            other => ApiError::internal(other.to_string()),
        })?;
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "id": created.info.id,
            "user_id": created.info.user_id,
            "armor_default": created.info.armor_default,
            "admin": created.info.admin,
            "raw_key": created.raw_key
        })),
    )
        .into_response())
}

async fn admin_delete_key(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<u64>,
) -> Result<Response, ApiError> {
    let admin = require_admin(&headers, &state)?;
    if !state.keys.dispatch_gate(&admin, admin.user_id) {
        return Err(ApiError::unauthorized());
    }
    let deleted = state
        .keys
        .delete_with_user_status(id)
        .map_err(|err| ApiError::internal(err.to_string()))?;
    let Some((deleted_user_id, has_remaining_keys)) = deleted else {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "not_found",
            "key id not found",
        ));
    };
    if !has_remaining_keys {
        if let Ok(mut cache) = state.cache.lock() {
            let _ = cache.purge_user(deleted_user_id);
        }
        state.coalescer.purge_user(deleted_user_id);
        let scheduler = state.scheduler.clone();
        let _ = tokio::task::spawn_blocking(move || scheduler.purge_user(deleted_user_id)).await;
    }
    Ok(Json(json!({"deleted": id})).into_response())
}

async fn admin_revoke_key(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<u64>,
) -> Result<Response, ApiError> {
    let admin = require_admin(&headers, &state)?;
    if !state.keys.dispatch_gate(&admin, admin.user_id) {
        return Err(ApiError::unauthorized());
    }
    let revoked = state
        .keys
        .revoke_with_user_status(id)
        .map_err(|err| ApiError::internal(err.to_string()))?;
    let Some((revoked_user_id, _has_remaining_keys)) = revoked else {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "not_found",
            "key id not found",
        ));
    };
    // Revocation hard-purges every per-user cache, coalescer, divergence and
    // speculation artifact immediately, even if another key for that user
    // remains active. The worker ack can wait for one engine step, so keep it
    // off the reactor.
    let scheduler = state.scheduler.clone();
    let _ = tokio::task::spawn_blocking(move || scheduler.purge_user(revoked_user_id)).await;
    let purge_pending = match state.cache.lock() {
        Ok(mut cache) => {
            let _ = cache.purge_user(revoked_user_id);
            cache.is_purge_pending(revoked_user_id)
        }
        Err(_) => true,
    };
    state.coalescer.purge_user(revoked_user_id);
    state
        .coalescer
        .set_pending_purge(revoked_user_id, purge_pending);
    Ok(Json(json!({"revoked": id})).into_response())
}

async fn metrics(State(state): State<AppState>, headers: HeaderMap) -> Result<Response, ApiError> {
    let _admin = require_admin(&headers, &state)?;
    let mut response = (StatusCode::OK, state.metrics.render_prometheus()).into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speculation::SpecConfig;
    use std::fs;
    use std::path::PathBuf;

    static GATE_TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn gate_test_dir(label: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "halomesh-http-{label}-{}-{}",
            std::process::id(),
            GATE_TEST_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).expect("temp dir");
        path
    }

    fn gate_scope(user_id: u32) -> SpecScope {
        SpecScope {
            user_id,
            model_id: 3,
            tokenizer_hash: [9; 32],
        }
    }

    fn gate_views() -> Vec<(SpecFormat, Vec<u32>)> {
        vec![(SpecFormat::WholeFile, (1..=32).collect())]
    }

    #[test]
    fn edit_view_commit_checks_gate_before_collection_and_under_speculator_lock() {
        let dir = gate_test_dir("edit-view-gate");
        let keys = KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys");
        let speculator = Mutex::new(SuffixSpeculator::new(SpecConfig::default()));

        let revoked_key = keys.add_key(Some(42), false, false).expect("add revoked");
        let revoked_auth = keys.verify(&revoked_key.raw_key).expect("verify");
        assert!(keys.revoke(revoked_key.info.id).expect("revoke"));
        let collected = std::cell::Cell::new(false);
        commit_edit_views_with_gate(
            &speculator,
            gate_scope(42),
            || {
                collected.set(true);
                gate_views()
            },
            || keys.dispatch_gate(&revoked_auth, 42),
        );
        assert!(
            !collected.get(),
            "gate must short-circuit before collection"
        );
        assert_eq!(speculator.lock().expect("lock").store_count(), 0);

        let racing_key = keys.add_key(Some(43), false, false).expect("add racing");
        let racing_auth = keys.verify(&racing_key.raw_key).expect("verify racing");
        let gate_checks = std::cell::Cell::new(0usize);
        commit_edit_views_with_gate(
            &speculator,
            gate_scope(43),
            || {
                assert_eq!(
                    gate_checks.get(),
                    1,
                    "outer gate must run before collection"
                );
                gate_views()
            },
            || {
                let checks = gate_checks.get() + 1;
                gate_checks.set(checks);
                if checks == 2 {
                    // Simulate admin revocation landing after the outer gate
                    // but before the locked speculator commit.
                    assert!(keys.revoke(racing_key.info.id).expect("revoke under lock"));
                }
                keys.dispatch_gate(&racing_auth, 43)
            },
        );
        assert_eq!(gate_checks.get(), 2, "under-lock gate must be re-checked");
        {
            let guard = speculator.lock().expect("lock");
            assert_eq!(guard.store_count(), 0, "revoked key must not commit views");
            assert!(
                guard
                    .query(gate_scope(43), &(1..=24).collect::<Vec<_>>())
                    .is_none()
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn async_edit_view_commit_is_fenced_by_purge_epoch_and_bounded() {
        use crate::ffi::MockBackend;
        use crate::prefix::MemoryBudget;
        use crate::scheduler::SchedulerConfig;
        use std::sync::Condvar;

        let dir = gate_test_dir("edit-view-purge-race");
        let keys = Arc::new(
            KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"),
        );
        let created = keys.add_key(Some(44), false, false).expect("key");
        let auth = keys.verify(&created.raw_key).expect("verify");
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 500_000, 100_000).expect("budget"),
        ));
        let scheduler = Arc::new(Scheduler::new(
            keys.clone(),
            budget,
            Arc::new(MockBackend::new()),
            SchedulerConfig::default(),
        ));
        let scope = gate_scope(44);
        let started = Arc::new(AtomicBool::new(false));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let task = schedule_edit_view_task(keys.clone(), scheduler.clone(), auth.clone(), scope, {
            let started = started.clone();
            let release = release.clone();
            move || {
                started.store(true, Ordering::Release);
                let (lock, cv) = &*release;
                let mut released = lock.lock().expect("release lock");
                while !*released {
                    released = cv.wait(released).expect("release wait");
                }
                gate_views()
            }
        })
        .expect("permit available and key active");
        tokio::time::timeout(Duration::from_secs(5), async {
            while !started.load(Ordering::Acquire) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("edit-view tokenization started");
        // Purge completes while the task is still tokenizing.
        assert_eq!(scheduler.purge_user(scope.user_id), 0);
        {
            let (lock, cv) = &*release;
            *lock.lock().expect("release lock") = true;
            cv.notify_all();
        }
        task.await.expect("join edit-view task");
        {
            let speculator = scheduler.speculator().lock().expect("speculator");
            assert_eq!(
                speculator.store_count(),
                0,
                "in-flight commit must not repopulate views after purge"
            );
            assert!(
                speculator
                    .query(scope, &(1..=24).collect::<Vec<_>>())
                    .is_none()
            );
        }

        // Control: a fresh snapshot without a purge commits normally.
        let task = schedule_edit_view_task(
            keys.clone(),
            scheduler.clone(),
            auth.clone(),
            scope,
            gate_views,
        )
        .expect("permit available");
        task.await.expect("join control task");
        {
            let speculator = scheduler.speculator().lock().expect("speculator");
            assert!(
                speculator
                    .query(scope, &(1..=24).collect::<Vec<_>>())
                    .is_some(),
                "active key must commit document views"
            );
        }

        // Permit pool bounds concurrent blocking edit-view tasks.
        let mut permits = Vec::new();
        while let Some(permit) = scheduler.try_edit_view_permit() {
            permits.push(permit);
        }
        assert_eq!(
            permits.len(),
            crate::scheduler::DEFAULT_EDIT_VIEW_CONCURRENCY
        );
        assert!(
            schedule_edit_view_task(
                keys.clone(),
                scheduler.clone(),
                auth.clone(),
                scope,
                gate_views,
            )
            .is_none(),
            "saturated permit pool must skip rather than spawn an unbounded task"
        );
        drop(permits);
        let _ = fs::remove_dir_all(&dir);
    }
}
