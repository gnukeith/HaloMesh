//! Single public HTTP front door: OpenAI-compatible chat completions (JSON and
//! true token-by-token SSE), model discovery, audio routing, admin key
//! management, and admin-only metrics.

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::{Body, to_bytes};
use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
use axum::extract::{Extension, Path, Query, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use bytes::{Bytes, BytesMut};
use futures_util::{SinkExt, StreamExt, stream};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::audio::{
    AbortOnDrop, AudioBackend, AudioError, AudioInputFormat, AudioStreamConfig, AudioStreamInput,
    AudioStreamMode, AudioStreamOutput, AudioTranscribeRequest, DEFAULT_MAX_AUDIO_BODY_BYTES,
    DEFAULT_MAX_AUDIO_INFLIGHT_BYTES, DEFAULT_MAX_AUDIO_TEXT_BYTES, append_segment_text,
    infer_audio_format, sse_audio_event,
};
use crate::ffi::{
    ARMOR_FAIL_NONE, ArmorCall, ArmorCancel, ArmorError, ArmorGuard, ArmorJob, ArmorVerdict,
    BackendError, FinishReason, PrefixAttach, RingSink, StringSink, TokenRing, TokenRingEntry,
    TokenSlot,
};
use crate::keys::{AuthContext, KeyError, KeyInfo, KeyStore};
use crate::metrics::Metrics;
use crate::prefix::{
    Claim, CoalesceKey, LeaderGuard, PrefixCache, PrefixCoalescer, PrefixError, prefix_digest,
};
use crate::scheduler::{Scheduler, SchedulerCompletion, SchedulerError};
use crate::session::{SESSION_HEADER, SessionKey, SessionRequest, parse_session_id};
use crate::template::DsmlTemplatePlan;
use crate::tokenizer::{HfTokenizer, IncrementalDetokenizer};
use crate::trace_sink::{
    TracePayload, TraceSampling, TraceSink, TraceToolCall, now_unix_ms,
    prompt_preview_from_messages,
};
use crate::wire::{
    ArmorAuthority, ArmorAuthorityError, ChatRequest, ChunkMeta, OutputEvent, OutputParser,
    ParsedOutput, ParsedToolCall, build_prompt, content_chunk, finish_chunk, reasoning_chunk,
    resolve_format_options, resolve_max_tokens, resolve_sampling, role_chunk, sse_error_frame,
    sse_frame, tool_args_chunk, tool_start_chunk, usage_chunk, validate_parsed_calls,
    validate_tool_choice,
};

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub max_body_bytes: usize,
    pub max_audio_body_bytes: usize,
    pub max_audio_inflight_bytes: usize,
    pub max_audio_text_bytes: usize,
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
            max_audio_body_bytes: DEFAULT_MAX_AUDIO_BODY_BYTES,
            max_audio_inflight_bytes: DEFAULT_MAX_AUDIO_INFLIGHT_BYTES,
            max_audio_text_bytes: DEFAULT_MAX_AUDIO_TEXT_BYTES,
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
    prompt_token_ids: Vec<u32>,
    messages: Value,
    tools: Value,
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
        let prompt_preview = prompt_preview_from_messages(&self.messages);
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
            prompt_preview,
            reasoning_content: parsed.reasoning.clone(),
            content: parsed.content.clone(),
            tool_calls,
            messages: self.messages,
            tools: self.tools,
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

    fn payload_too_large(message: impl Into<String>) -> Self {
        Self::new(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large", message)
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

#[derive(Serialize)]
struct ListKeysResponse {
    keys: Vec<KeyInfo>,
}

pub fn build_router(state: AppState) -> Router {
    let body_limit = state.config.max_body_bytes;
    let audio_body_limit = state.config.max_audio_body_bytes.max(body_limit);
    let audio_upload_limiter = AudioUploadLimiter::new(state.config.max_audio_inflight_bytes);
    Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/v1/models", get(models_list))
        .route("/v1/chat/completions", post(chat_completions))
        .route(
            "/v1/audio/transcriptions",
            post(audio_transcriptions)
                .layer(axum::extract::DefaultBodyLimit::max(audio_body_limit)),
        )
        .route(
            "/v1/audio/transcriptions/stream",
            get(audio_transcriptions_stream),
        )
        .route("/admin/keys", get(admin_list_keys).post(admin_create_key))
        .route("/admin/keys/{id}", delete(admin_delete_key))
        .route("/admin/keys/{id}/revoke", post(admin_revoke_key))
        .route("/metrics", get(metrics))
        .layer(Extension(audio_upload_limiter))
        .layer(axum::extract::DefaultBodyLimit::max(body_limit))
        .with_state(state)
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn ready(State(state): State<AppState>) -> (StatusCode, Json<Value>) {
    let backend = state.scheduler.backend_available();
    let audio_ready = state.audio.check_ready().await;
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
            "audio": audio_ready,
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

// A completion can outlive the HTTP server. Holding the whole AppState here
// could make the engine worker drop the last scheduler and join itself.
struct CheckpointStore {
    keys: Arc<KeyStore>,
    cache: Arc<Mutex<PrefixCache>>,
}

fn publish_checkpoint(
    state: &CheckpointStore,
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
        match cache.insert_checkpoint_from_slice(owner, model_id, tok_hash, tokens, image_digests) {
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

#[derive(Debug, Clone, Copy)]
struct RejectionContext {
    image_count: usize,
    prompt_tokens: u64,
    stream: bool,
}

fn format_backend_rejection(
    reference: &str,
    message: &str,
    ctx: RejectionContext,
) -> (String, String) {
    let info = crate::ffi::classify_rejection(message);
    let status = info
        .status
        .map_or_else(|| "none".to_owned(), |v| v.to_string());
    let step_id = info
        .step_id
        .map_or_else(|| "none".to_owned(), |v| v.to_string());
    let log_line = format!(
        "halomesh-control-plane: backend_rejected ref={reference} stage={} status={status} status_kind={} step_id={step_id} images={} prompt_tokens={} stream={}",
        info.stage, info.status_kind, ctx.image_count, ctx.prompt_tokens, ctx.stream
    );
    let client_message = format!("model backend rejected request (reference {reference})");
    (client_message, log_line)
}

fn map_scheduler_error(error: SchedulerError, ctx: RejectionContext) -> ApiError {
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
            let reference = completion_id();
            let (client_message, log_line) = format_backend_rejection(&reference, &message, ctx);
            eprintln!("{log_line}");
            ApiError::internal(client_message)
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
        // Exact native token-budget preflight runs before FabricGate.
        armor.preflight_tool_calls(&job, &task_cancel)?;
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
        armor.inspect_tool_calls_cancellable(&job, deadline, &task_cancel)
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
                    "Tool Armor token budget exceeded: complete trusted authority plus proposed tool calls exceed 2,048 packed tokens; shorten the user request or split the tool calls".to_owned()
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
        guard_attention: "set",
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
    request: &ChatRequest,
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
        "model": request.model,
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

struct CancelInferenceOnDrop {
    cancel: Arc<AtomicBool>,
    armed: bool,
}

impl Drop for CancelInferenceOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.store(true, Ordering::Release);
        }
    }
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
    let request: ChatRequest = serde_json::from_slice(&body)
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

    let plan = build_prompt(&state.tokenizer, &request, thinking).map_err(ApiError::bad_request)?;
    let trace_capture = state.config.trace_sink.as_ref().map(|sink| {
        let raw_val: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        let messages = raw_val
            .get("messages")
            .cloned()
            .unwrap_or_else(|| Value::Array(Vec::new()));
        let tools = raw_val
            .get("tools")
            .cloned()
            .unwrap_or_else(|| Value::Array(Vec::new()));
        let has_tools_declared = tools.as_array().is_some_and(|a| !a.is_empty());
        TraceCapture {
            sink: sink.clone(),
            request_id: completion_id(),
            prompt_token_ids: plan.tokens.clone(),
            messages,
            tools,
            has_tools_declared,
            sampling: TraceSampling {
                temperature: sampling.temperature,
                top_p: sampling.top_p,
                top_k: sampling.top_k,
                seed: request.seed,
            },
        }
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
    let cancel = Arc::new(AtomicBool::new(false));
    let include_usage = request
        .stream_options
        .as_ref()
        .map(|options| options.include_usage)
        .unwrap_or(false);

    let checkpoints = CheckpointStore {
        keys: state.keys.clone(),
        cache: state.cache.clone(),
    };
    let rejection_ctx = RejectionContext {
        image_count: plan.images.len(),
        prompt_tokens,
        stream: request.stream,
    };
    if !request.stream {
        let sink = Arc::new(StringSink::default());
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
                    &checkpoints,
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
                plan.tokens.clone(),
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
            .map_err(|err| map_scheduler_error(err, rejection_ctx))?;
        // A disconnect drops this future without returning a timeout. The
        // completion callback still owns the leases until the worker stops.
        let mut cancel_guard = CancelInferenceOnDrop {
            cancel,
            armed: true,
        };
        let joined = tokio::time::timeout(state.config.backend_timeout, rx)
            .await
            .map_err(|_| {
                ApiError::new(StatusCode::GATEWAY_TIMEOUT, "timeout", "backend timed out")
            })?;
        cancel_guard.armed = false;
        let result = match joined {
            Err(_) => return Err(ApiError::internal("backend task join error")),
            Ok(Err(err)) => return Err(map_scheduler_error(err, rejection_ctx)),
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
        validate_parsed_calls(&request, &parsed)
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
        let body = build_non_stream_response(
            &request,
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
                    &checkpoints,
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
                plan.tokens.clone(),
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
            .map_err(|err| map_scheduler_error(err, rejection_ctx))?;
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
            plan.images.len(),
            prompt_tokens,
            matched_tokens,
            live_prefix_cache,
            state.tokenizer.clone(),
            state.metrics.clone(),
            auth.user_id,
            request.model.clone(),
            opt_out,
            cancel,
            request.clone(),
            state.config.stream_idle_timeout,
            state.config.stream_keepalive,
            use_engine_text,
            trace_capture,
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
    image_count: usize,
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
    request: ChatRequest,
    idle_timeout: Duration,
    keepalive: Duration,
    trace_capture: Option<TraceCapture>,
    completion_token_ids: Vec<u32>,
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
        image_count: usize,
        prompt_tokens: u64,
        matched_tokens: u64,
        live_prefix_cache: bool,
        tokenizer: Arc<HfTokenizer>,
        metrics: Arc<Metrics>,
        metric_user: u32,
        model: String,
        armor_opt_out: bool,
        cancel: Arc<AtomicBool>,
        request: ChatRequest,
        idle_timeout: Duration,
        keepalive: Duration,
        use_engine_text: bool,
        trace_capture: Option<TraceCapture>,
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
            image_count,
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
            request,
            idle_timeout,
            keepalive,
            trace_capture,
            completion_token_ids: Vec::new(),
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
                let (kind, code, message) = match err {
                    BackendError::Unavailable => {
                        ("service_unavailable", 503, "model backend is not available")
                    }
                    BackendError::TimedOut => ("timeout", 504, "model backend timed out"),
                    BackendError::Cancelled => ("server_error", 500, "model request cancelled"),
                    BackendError::Rejected(reason) => {
                        let (client_message, log_line) = format_backend_rejection(
                            &self.meta.id,
                            &reason,
                            RejectionContext {
                                image_count: self.image_count,
                                prompt_tokens: self.prompt_tokens,
                                stream: true,
                            },
                        );
                        eprintln!("{log_line}");
                        self.fail(&client_message, "server_error", 500);
                        return;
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
        if let Err(err) = validate_parsed_calls(&self.request, &parsed) {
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

#[derive(Debug, Default, Deserialize)]
struct AudioStreamQuery {
    language: Option<String>,
    format: Option<String>,
    sample_rate: Option<u32>,
    channels: Option<u16>,
    beam: Option<usize>,
    low_cpu: Option<bool>,
    prompt: Option<String>,
}

const WS_MAX_AUDIO_FRAME_BYTES: usize = 256 * 1024;
const AUDIO_PROMPT_MAX_BYTES: usize = 8 * 1024;
const AUDIO_SSE_CHUNK_BYTES: usize = 64 * 1024;

struct ValidatedAudioParams {
    format: AudioInputFormat,
    sample_rate: u32,
    channels: u16,
    language: Option<String>,
    beam: Option<usize>,
    prompt: Option<String>,
}

fn validate_audio_stream_params(
    format: Option<&str>,
    sample_rate: Option<u32>,
    channels: Option<u16>,
    language: Option<&str>,
    beam: Option<usize>,
    prompt: Option<&str>,
    default_format: AudioInputFormat,
) -> Result<ValidatedAudioParams, ApiError> {
    let fmt = match format {
        Some(raw) if !raw.trim().is_empty() => {
            AudioInputFormat::parse(raw).map_err(ApiError::bad_request)?
        }
        _ => default_format,
    };
    let sr = sample_rate.unwrap_or(16_000);
    if !(8_000..=192_000).contains(&sr) {
        return Err(ApiError::bad_request(
            "sample_rate must be between 8000 and 192000",
        ));
    }
    let ch = channels.unwrap_or(1);
    if !(1..=2).contains(&ch) {
        return Err(ApiError::bad_request("channels must be 1 or 2"));
    }
    let lang = match language.map(str::trim).filter(|s| !s.is_empty()) {
        Some(code) => {
            if code.len() > 32
                || !code
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
            {
                return Err(ApiError::bad_request(
                    "language must be a single ASCII code (e.g. 'en' or 'auto')",
                ));
            }
            Some(code.to_owned())
        }
        None => None,
    };
    if let Some(b) = beam
        && !(1..=8).contains(&b)
    {
        return Err(ApiError::bad_request("beam must be between 1 and 8"));
    }
    let prompt = match prompt.map(str::trim).filter(|s| !s.is_empty()) {
        Some(text) => {
            if text.len() > AUDIO_PROMPT_MAX_BYTES {
                return Err(ApiError::bad_request("prompt exceeds 8 KiB cap"));
            }
            Some(text.to_owned())
        }
        None => None,
    };
    Ok(ValidatedAudioParams {
        format: fmt,
        sample_rate: sr,
        channels: ch,
        language: lang,
        beam,
        prompt,
    })
}

fn map_audio_error(err: AudioError) -> ApiError {
    match err {
        AudioError::Unavailable => ApiError::unavailable("audio worker is unavailable"),
        AudioError::BadRequest(msg) => ApiError::bad_request(msg),
        AudioError::TooLarge(msg) => ApiError::payload_too_large(msg),
        AudioError::Unsupported(msg) => ApiError::bad_request(msg),
        AudioError::Failed(_) => ApiError::internal("audio worker failed"),
    }
}

async fn audio_transcriptions_stream(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<AudioStreamQuery>,
    ws: WebSocketUpgrade,
) -> Result<Response, ApiError> {
    // Authenticate before upgrading the WebSocket connection.
    let _auth = authenticate(&headers, &state)?;
    if !state.audio.is_configured() {
        return Err(ApiError::unavailable(
            "audio worker routing is configured but no audio worker is available",
        ));
    }
    let params = validate_audio_stream_params(
        query.format.as_deref(),
        query.sample_rate,
        query.channels,
        query.language.as_deref(),
        query.beam,
        query.prompt.as_deref(),
        AudioInputFormat::Pcm16Le,
    )?;
    let stream_cfg = AudioStreamConfig {
        mode: AudioStreamMode::Live,
        format: params.format,
        sample_rate: params.sample_rate,
        channels: params.channels,
        language: params.language,
        beam: params.beam,
        low_cpu: query.low_cpu.unwrap_or(false),
        prompt: params.prompt,
    };
    // Open the TinyASR session before completing the upgrade so invalid
    // language/config or worker saturation returns clean HTTP 400 / 503.
    let session = state
        .audio
        .open_stream(stream_cfg)
        .await
        .map_err(map_audio_error)?;
    let idle_timeout = state.config.stream_idle_timeout;
    Ok(ws
        .max_message_size(WS_MAX_AUDIO_FRAME_BYTES)
        .max_frame_size(WS_MAX_AUDIO_FRAME_BYTES)
        .on_upgrade(move |socket| serve_audio_websocket(socket, session, idle_timeout)))
}

async fn ws_send_bounded(
    ws_tx: &mut futures_util::stream::SplitSink<WebSocket, WsMessage>,
    msg: WsMessage,
    limit: Duration,
) -> bool {
    matches!(
        tokio::time::timeout(limit, ws_tx.send(msg)).await,
        Ok(Ok(()))
    )
}

async fn serve_audio_websocket(
    socket: WebSocket,
    mut session: crate::audio::AudioStreamSession,
    idle_timeout: Duration,
) {
    let ws_send_timeout = idle_timeout.min(Duration::from_secs(15));
    let (mut ws_tx, mut ws_rx) = socket.split();
    if !ws_send_bounded(
        &mut ws_tx,
        WsMessage::Text(session.initial_ready_json.into()),
        ws_send_timeout,
    )
    .await
    {
        return;
    }

    let idle_sleep = tokio::time::sleep(idle_timeout);
    tokio::pin!(idle_sleep);
    let mut client_finished = false;

    loop {
        tokio::select! {
            biased;
            worker_msg = session.rx.recv() => {
                match worker_msg {
                    Some(AudioStreamOutput::Json(raw))
                    | Some(AudioStreamOutput::Commit { raw_json: raw, .. })
                    | Some(AudioStreamOutput::Replace { raw_json: raw, .. }) => {
                        if !ws_send_bounded(&mut ws_tx, WsMessage::Text(raw.into()), ws_send_timeout).await {
                            return;
                        }
                    }
                    Some(AudioStreamOutput::Done { raw_json, .. }) => {
                        let _ = ws_send_bounded(&mut ws_tx, WsMessage::Text(raw_json.into()), ws_send_timeout).await;
                        let _ = ws_send_bounded(&mut ws_tx, WsMessage::Close(None), ws_send_timeout).await;
                        return;
                    }
                    Some(AudioStreamOutput::Error(err)) => {
                        let msg = match err {
                            AudioError::Unavailable => "audio worker is unavailable",
                            AudioError::BadRequest(ref m)
                            | AudioError::TooLarge(ref m)
                            | AudioError::Unsupported(ref m) => m.as_str(),
                            AudioError::Failed(_) => "audio worker failed",
                        };
                        let frame = json!({"type": "error", "message": msg}).to_string();
                        let _ = ws_send_bounded(&mut ws_tx, WsMessage::Text(frame.into()), ws_send_timeout).await;
                        let _ = ws_send_bounded(&mut ws_tx, WsMessage::Close(None), ws_send_timeout).await;
                        return;
                    }
                    None => {
                        let frame = json!({
                            "type": "error",
                            "message": "audio worker stream ended unexpectedly"
                        })
                        .to_string();
                        let _ = ws_send_bounded(&mut ws_tx, WsMessage::Text(frame.into()), ws_send_timeout).await;
                        let _ = ws_send_bounded(&mut ws_tx, WsMessage::Close(None), ws_send_timeout).await;
                        return;
                    }
                }
            }
            ws_msg = ws_rx.next(), if !client_finished => {
                idle_sleep.as_mut().reset(tokio::time::Instant::now() + idle_timeout);
                match ws_msg {
                    Some(Ok(WsMessage::Binary(bytes))) => {
                        if !bytes.is_empty()
                            && !matches!(
                                tokio::time::timeout(
                                    ws_send_timeout,
                                    session.tx.send(AudioStreamInput::Audio(bytes)),
                                )
                                .await,
                                Ok(Ok(()))
                            )
                        {
                            return;
                        }
                    }
                    Some(Ok(WsMessage::Text(text))) => {
                        let trimmed = text.trim();
                        if trimmed == "finish" {
                            if !matches!(
                                tokio::time::timeout(
                                    ws_send_timeout,
                                    session.tx.send(AudioStreamInput::Finish),
                                )
                                .await,
                                Ok(Ok(()))
                            ) {
                                let frame = json!({
                                    "type": "error",
                                    "message": "failed to deliver finish to audio worker"
                                })
                                .to_string();
                                let _ = ws_send_bounded(
                                    &mut ws_tx,
                                    WsMessage::Text(frame.into()),
                                    ws_send_timeout,
                                )
                                .await;
                                let _ = ws_send_bounded(
                                    &mut ws_tx,
                                    WsMessage::Close(None),
                                    ws_send_timeout,
                                )
                                .await;
                                return;
                            }
                            client_finished = true;
                        } else if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                            match val.get("type").and_then(Value::as_str) {
                                Some("finish") => {
                                    if !matches!(
                                        tokio::time::timeout(
                                            ws_send_timeout,
                                            session.tx.send(AudioStreamInput::Finish),
                                        )
                                        .await,
                                        Ok(Ok(()))
                                    ) {
                                        let frame = json!({
                                            "type": "error",
                                            "message": "failed to deliver finish to audio worker"
                                        })
                                        .to_string();
                                        let _ = ws_send_bounded(
                                            &mut ws_tx,
                                            WsMessage::Text(frame.into()),
                                            ws_send_timeout,
                                        )
                                        .await;
                                        let _ = ws_send_bounded(
                                            &mut ws_tx,
                                            WsMessage::Close(None),
                                            ws_send_timeout,
                                        )
                                        .await;
                                        return;
                                    }
                                    client_finished = true;
                                }
                                Some("ping") => {
                                    if !ws_send_bounded(
                                        &mut ws_tx,
                                        WsMessage::Text("{\"type\":\"pong\"}".into()),
                                        ws_send_timeout,
                                    )
                                    .await
                                    {
                                        return;
                                    }
                                }
                                _ => {
                                    let frame = json!({
                                        "type": "error",
                                        "message": "unsupported control message (expected 'finish' or 'ping')"
                                    }).to_string();
                                    if !ws_send_bounded(&mut ws_tx, WsMessage::Text(frame.into()), ws_send_timeout).await {
                                        return;
                                    }
                                }
                            }
                        } else {
                            let frame = json!({
                                "type": "error",
                                "message": "control frame must be valid JSON or 'finish'"
                            }).to_string();
                            if !ws_send_bounded(&mut ws_tx, WsMessage::Text(frame.into()), ws_send_timeout).await {
                                return;
                            }
                        }
                    }
                    Some(Ok(WsMessage::Ping(payload))) => {
                        if !ws_send_bounded(&mut ws_tx, WsMessage::Pong(payload), ws_send_timeout).await {
                            return;
                        }
                    }
                    Some(Ok(WsMessage::Pong(_))) => {}
                    Some(Ok(WsMessage::Close(_))) | None => {
                        // Client is gone; drop `session` immediately so `StreamTaskGuard`
                        // aborts both IPC pumps and releases the worker permit.
                        return;
                    }
                    Some(Err(_)) => return,
                }
            }
            () = &mut idle_sleep => {
                let frame = json!({"type": "error", "message": "audio stream idle timeout"}).to_string();
                let _ = ws_send_bounded(&mut ws_tx, WsMessage::Text(frame.into()), ws_send_timeout).await;
                let _ = ws_send_bounded(&mut ws_tx, WsMessage::Close(None), ws_send_timeout).await;
                return;
            }
        }
    }
}

fn multipart_text<'a>(form: &MultipartForm<'a>, key: &str) -> Result<Option<&'a str>, ApiError> {
    let Some(field) = form.fields.get(key) else {
        return Ok(None);
    };
    let text = std::str::from_utf8(field.bytes)
        .map_err(|_| ApiError::bad_request(format!("multipart field '{key}' must be UTF-8")))?;
    Ok(Some(text.trim()))
}

fn parse_optional_bool_field(form: &MultipartForm<'_>, key: &str) -> Result<bool, ApiError> {
    match multipart_text(form, key)? {
        None | Some("") | Some("false") | Some("0") => Ok(false),
        Some("true") | Some("1") => Ok(true),
        Some(other) if other.len() <= 32 => Err(ApiError::bad_request(format!(
            "multipart field '{key}' must be true or false, got '{other}'"
        ))),
        Some(_) => Err(ApiError::bad_request(format!(
            "multipart field '{key}' must be true or false"
        ))),
    }
}

const AUDIO_UPLOAD_PERMIT_UNIT: usize = 64 * 1024;

/// Bounds aggregate in-flight audio upload bytes across all concurrent HTTP
/// `/v1/audio/transcriptions` requests in 64 KiB semaphore units.
#[derive(Clone)]
struct AudioUploadLimiter {
    sem: Arc<Semaphore>,
}

impl AudioUploadLimiter {
    fn new(max_inflight_bytes: usize) -> Self {
        let units = max_inflight_bytes.div_ceil(AUDIO_UPLOAD_PERMIT_UNIT).max(1);
        Self {
            sem: Arc::new(Semaphore::new(units)),
        }
    }

    fn units_for(bytes: usize) -> u32 {
        bytes
            .div_ceil(AUDIO_UPLOAD_PERMIT_UNIT)
            .max(1)
            .min(u32::MAX as usize) as u32
    }

    fn try_acquire(&self, units: u32) -> Result<OwnedSemaphorePermit, ApiError> {
        self.sem
            .clone()
            .try_acquire_many_owned(units)
            .map_err(|_| {
                ApiError::unavailable(
                    "audio upload memory budget saturated; retry later or use WebSocket streaming (/v1/audio/transcriptions/stream)",
                )
            })
    }
}

struct AudioUploadLease {
    permit: Option<OwnedSemaphorePermit>,
    units: u32,
}

impl AudioUploadLease {
    fn empty() -> Self {
        Self {
            permit: None,
            units: 0,
        }
    }

    fn grow_to(&mut self, limiter: &AudioUploadLimiter, target_units: u32) -> Result<(), ApiError> {
        if target_units <= self.units {
            return Ok(());
        }
        let delta = target_units - self.units;
        let extra = limiter.try_acquire(delta)?;
        match self.permit.as_mut() {
            Some(existing) => existing.merge(extra),
            None => self.permit = Some(extra),
        }
        self.units = target_units;
        Ok(())
    }

    fn shrink_to(&mut self, retained_bytes: usize) {
        let target_units = AudioUploadLimiter::units_for(retained_bytes);
        if target_units >= self.units {
            return;
        }
        if let Some(permit) = self.permit.as_mut() {
            let release = (self.units - target_units) as usize;
            drop(permit.split(release));
            self.units = target_units;
        }
    }
}

async fn read_audio_body_bounded(
    req: Request,
    max_bytes: usize,
    limiter: &AudioUploadLimiter,
) -> Result<(Bytes, AudioUploadLease), ApiError> {
    let declared_len = req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<usize>().ok());

    let mut lease = AudioUploadLease::empty();
    if let Some(cl) = declared_len {
        if cl > max_bytes {
            return Err(ApiError::payload_too_large("request body exceeds limit"));
        }
        lease.grow_to(limiter, AudioUploadLimiter::units_for(cl))?;
    } else {
        lease.grow_to(limiter, 1)?;
    }

    let initial_cap = declared_len.unwrap_or(0).min(256 * 1024);
    if initial_cap > 0 {
        lease.grow_to(limiter, AudioUploadLimiter::units_for(initial_cap))?;
    }
    let mut buf = Vec::with_capacity(initial_cap);
    let mut stream = req.into_body().into_data_stream();
    while let Some(chunk_res) = stream.next().await {
        let chunk =
            chunk_res.map_err(|_| ApiError::payload_too_large("request body exceeds limit"))?;
        let new_len = buf
            .len()
            .checked_add(chunk.len())
            .ok_or_else(|| ApiError::payload_too_large("request body exceeds limit"))?;
        if new_len > max_bytes {
            return Err(ApiError::payload_too_large("request body exceeds limit"));
        }
        // Charge the actual allocated capacity BEFORE reserving so peak Vec memory
        // never exceeds the admitted in-flight byte budget.
        if new_len > buf.capacity() {
            let cap_ceiling = declared_len.unwrap_or(max_bytes).clamp(new_len, max_bytes);
            let grow_cap = buf
                .capacity()
                .saturating_mul(2)
                .max(new_len)
                .min(cap_ceiling);
            lease.grow_to(limiter, AudioUploadLimiter::units_for(grow_cap))?;
            buf.reserve_exact(grow_cap - buf.len());
        }
        buf.extend_from_slice(&chunk);
    }

    // Trim excess capacity in-place (avoiding a 2x duplicate copy) and align the lease.
    buf.shrink_to_fit();
    lease.shrink_to(buf.capacity());
    Ok((Bytes::from(buf), lease))
}

async fn audio_transcriptions(
    State(state): State<AppState>,
    Extension(upload_limiter): Extension<AudioUploadLimiter>,
    req: Request,
) -> Result<Response, ApiError> {
    let headers = req.headers().clone();
    // Authenticate before reading or parsing multipart bodies.
    let auth = authenticate(&headers, &state)?;
    if !state.audio.is_configured() {
        return Err(ApiError::unavailable(
            "audio worker routing is configured but no audio worker is available",
        ));
    }
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_owned();
    let (body, mut upload_lease) =
        read_audio_body_bounded(req, state.config.max_audio_body_bytes, &upload_limiter).await?;
    let (
        filename,
        bytes,
        detached_copy,
        model,
        format,
        sample_rate,
        channels,
        language,
        beam,
        prompt,
        response_format,
        stream_sse,
    ) = {
        let mut form = parse_multipart(&content_type, &body).map_err(ApiError::bad_request)?;
        let mut file = form
            .fields
            .remove("file")
            .ok_or_else(|| ApiError::bad_request("multipart field 'file' is required"))?;
        let filename = file
            .filename
            .take()
            .unwrap_or_else(|| "audio.bin".to_owned());
        let model_raw = multipart_text(&form, "model")?
            .filter(|s| !s.is_empty())
            .unwrap_or("halomesh-audio");
        validate_model_name(model_raw)?;
        let model = model_raw.to_owned();
        let format_field = multipart_text(&form, "format")?;
        let inferred = infer_audio_format(format_field, &filename, file.bytes)
            .map_err(ApiError::bad_request)?;
        let sample_rate = match multipart_text(&form, "sample_rate")? {
            Some(s) if !s.is_empty() => Some(
                s.parse::<u32>()
                    .map_err(|_| ApiError::bad_request("invalid sample_rate"))?,
            ),
            _ => None,
        };
        let channels = match multipart_text(&form, "channels")? {
            Some(s) if !s.is_empty() => Some(
                s.parse::<u16>()
                    .map_err(|_| ApiError::bad_request("invalid channels"))?,
            ),
            _ => None,
        };
        let beam = match multipart_text(&form, "beam")? {
            Some(s) if !s.is_empty() => Some(
                s.parse::<usize>()
                    .map_err(|_| ApiError::bad_request("invalid beam"))?,
            ),
            _ => None,
        };
        let language_field = multipart_text(&form, "language")?;
        let prompt_field = multipart_text(&form, "prompt")?;
        let params = validate_audio_stream_params(
            None,
            sample_rate,
            channels,
            language_field,
            beam,
            prompt_field,
            inferred,
        )?;
        let response_format =
            match multipart_text(&form, "response_format")?.filter(|s| !s.is_empty()) {
                None => "json",
                Some(s) if s.eq_ignore_ascii_case("json") => "json",
                Some(s) if s.eq_ignore_ascii_case("text") => "text",
                Some(s) if s.eq_ignore_ascii_case("verbose_json") => "verbose_json",
                Some(_) => {
                    return Err(ApiError::bad_request(
                        "response_format must be json, text, or verbose_json",
                    ));
                }
            };
        let stream_sse = parse_optional_bool_field(&form, "stream")?;
        let will_copy = body.len().saturating_sub(file.bytes.len()) > DETACH_BODY_THRESHOLD;
        if will_copy {
            // Charge the transient duplicate allocation BEFORE copying so concurrent
            // uploads with padded non-file fields cannot exceed `max_audio_inflight_bytes`.
            let peak_bytes = body.len().saturating_add(file.bytes.len());
            upload_lease.grow_to(&upload_limiter, AudioUploadLimiter::units_for(peak_bytes))?;
        }
        let bytes = detach_upload_bytes(&body, file.bytes);
        (
            filename,
            bytes,
            will_copy,
            model,
            params.format,
            params.sample_rate,
            params.channels,
            params.language,
            params.beam,
            params.prompt,
            response_format,
            stream_sse,
        )
    };
    drop(body);
    // Only shrink the lease to `bytes.len()` when we copied into an exact buffer;
    // a zero-copy slice retains the entire multipart `body` backing allocation.
    if detached_copy {
        upload_lease.shrink_to(bytes.len());
    }

    if stream_sse {
        if bytes.is_empty() {
            return Err(ApiError::bad_request("audio upload is empty"));
        }
        let session = state
            .audio
            .open_stream(AudioStreamConfig {
                mode: AudioStreamMode::File,
                format,
                sample_rate,
                channels,
                language,
                beam,
                low_cpu: false,
                prompt,
            })
            .await
            .map_err(map_audio_error)?;
        let max_text_bytes = state.config.max_audio_text_bytes;
        let tx = session.tx;
        // Hand `upload_lease` through `FinishWithGuard` behind the final `Bytes::slice`
        // so the memory budget remains charged until the IPC writer drains and drops the
        // last slice (or drops immediately if the SSE client disconnects early).
        let feeder_guard = AbortOnDrop(tokio::spawn(async move {
            let mut offset = 0usize;
            while offset < bytes.len() {
                let end = (offset + AUDIO_SSE_CHUNK_BYTES).min(bytes.len());
                if tx
                    .send(AudioStreamInput::Audio(bytes.slice(offset..end)))
                    .await
                    .is_err()
                {
                    return;
                }
                offset = end;
            }
            drop(bytes);
            let _ = tx
                .send(AudioStreamInput::FinishWithGuard(Box::new(upload_lease)))
                .await;
        }));

        let sse_stream = stream::unfold(
            (
                session.rx,
                session.guard,
                feeder_guard,
                String::new(),
                false,
                false,
            ),
            move |(
                mut rx,
                session_guard,
                feeder_guard,
                mut full_text,
                mut truncated,
                mut finished,
            )| async move {
                if finished {
                    return None;
                }
                while let Some(ev) = rx.recv().await {
                    match ev {
                        AudioStreamOutput::Commit {
                            text, leading_join, ..
                        } if !text.is_empty() => {
                            let mut delta = String::new();
                            if !leading_join
                                && !full_text.is_empty()
                                && !full_text.ends_with(|c: char| c.is_whitespace())
                                && !text.starts_with(|c: char| c.is_whitespace())
                            {
                                delta.push(' ');
                            }
                            delta.push_str(&text);
                            if !truncated
                                && append_segment_text(
                                    &mut full_text,
                                    &text,
                                    leading_join,
                                    max_text_bytes,
                                )
                                .is_err()
                            {
                                truncated = true;
                            }
                            let frame = sse_audio_event(
                                "transcript.text.delta",
                                &json!({
                                    "type": "transcript.text.delta",
                                    "delta": delta,
                                }),
                            );
                            return Some((
                                Ok::<Bytes, Infallible>(frame),
                                (rx, session_guard, feeder_guard, full_text, truncated, false),
                            ));
                        }
                        AudioStreamOutput::Replace { text, .. } => {
                            if text.len() <= max_text_bytes {
                                full_text = text;
                                truncated = false;
                            } else {
                                truncated = true;
                            }
                        }
                        AudioStreamOutput::Done {
                            language, audio_ms, ..
                        } => {
                            finished = true;
                            let mut payload = json!({
                                "type": "transcript.text.done",
                                "text": if truncated { Value::Null } else { json!(full_text) },
                                "truncated": truncated,
                            });
                            if truncated {
                                payload["max_text_bytes"] = json!(max_text_bytes);
                            }
                            if let Some(lang) = language {
                                payload["language"] = json!(lang);
                            }
                            if let Some(ms) = audio_ms {
                                payload["duration"] = json!((ms as f64) / 1000.0);
                            }
                            let frame = sse_audio_event("transcript.text.done", &payload);
                            return Some((
                                Ok::<Bytes, Infallible>(frame),
                                (
                                    rx,
                                    session_guard,
                                    feeder_guard,
                                    full_text,
                                    truncated,
                                    finished,
                                ),
                            ));
                        }
                        AudioStreamOutput::Error(err) => {
                            finished = true;
                            let msg = match err {
                                AudioError::Unavailable => "audio worker is unavailable",
                                AudioError::BadRequest(ref m)
                                | AudioError::TooLarge(ref m)
                                | AudioError::Unsupported(ref m) => m.as_str(),
                                AudioError::Failed(_) => "audio worker failed",
                            };
                            let frame =
                                sse_audio_event("error", &json!({"type": "error", "message": msg}));
                            return Some((
                                Ok::<Bytes, Infallible>(frame),
                                (
                                    rx,
                                    session_guard,
                                    feeder_guard,
                                    full_text,
                                    truncated,
                                    finished,
                                ),
                            ));
                        }
                        AudioStreamOutput::Commit { .. } | AudioStreamOutput::Json(_) => {}
                    }
                }
                // Channel closed without `Done` or `Error`: fail closed with explicit SSE error.
                let frame = sse_audio_event(
                    "error",
                    &json!({
                        "type": "error",
                        "message": "audio worker stream ended unexpectedly"
                    }),
                );
                Some((
                    Ok::<Bytes, Infallible>(frame),
                    (rx, session_guard, feeder_guard, full_text, truncated, true),
                ))
            },
        );
        return Ok((
            [
                (header::CONTENT_TYPE, "text/event-stream; charset=utf-8"),
                (header::CACHE_CONTROL, "no-cache"),
            ],
            Body::from_stream(sse_stream),
        )
            .into_response());
    }

    let audio = state.audio.clone();
    let user_id = auth.user_id;
    let max_text_bytes = state.config.max_audio_text_bytes;
    let include_segments = response_format == "verbose_json";
    let result = if audio.is_async_native() {
        audio
            .transcribe_async(AudioTranscribeRequest {
                user_id,
                model,
                filename,
                bytes,
                format,
                sample_rate,
                channels,
                language,
                beam,
                prompt,
                max_text_bytes,
                include_segments,
            })
            .await
    } else {
        tokio::task::spawn_blocking(move || audio.transcribe(user_id, &model, &filename, &bytes))
            .await
            .map_err(|_| ApiError::internal("audio worker join error"))?
    };
    drop(upload_lease);

    let result = result.map_err(map_audio_error)?;
    match response_format {
        "text" => Ok((
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            result.text,
        )
            .into_response()),
        "verbose_json" => Ok(Json(json!({
            "task": "transcribe",
            "language": result.language,
            "duration": result.duration_ms.map(|ms| (ms as f64) / 1000.0),
            "text": result.text,
            "segments": result.segments,
        }))
        .into_response()),
        _ => Ok(Json(json!({"text": result.text})).into_response()),
    }
}

const DETACH_BODY_THRESHOLD: usize = 64 * 1024;

fn detach_upload_bytes(body: &Bytes, file_bytes: &[u8]) -> Bytes {
    // Bound extra backing-body bytes pinned in the blocking worker regardless of file size.
    if body.len().saturating_sub(file_bytes.len()) > DETACH_BODY_THRESHOLD {
        Bytes::copy_from_slice(file_bytes)
    } else {
        body.slice_ref(file_bytes)
    }
}

struct MultipartField<'a> {
    filename: Option<String>,
    bytes: &'a [u8],
}

struct MultipartForm<'a> {
    fields: HashMap<String, MultipartField<'a>>,
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    memchr::memmem::find(haystack, needle)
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

fn parse_multipart<'a>(content_type: &str, body: &'a [u8]) -> Result<MultipartForm<'a>, String> {
    let boundary = parse_boundary(content_type)?;
    let mut needle = Vec::with_capacity(4 + boundary.len());
    needle.extend_from_slice(b"\r\n--");
    needle.extend_from_slice(boundary.as_bytes());
    let delimiter = &needle[2..];
    let mut fields = HashMap::new();
    if !body.starts_with(delimiter) {
        return Err("multipart body does not start with boundary".to_owned());
    }
    let part_finder = memchr::memmem::Finder::new(&needle);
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
        let Some(next_rel) = part_finder.find(&body[data_start..]) else {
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
                bytes: data,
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
    Ok(Json(ListKeysResponse { keys }).into_response())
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

    fn multipart_part(boundary: &str, attrs: &str, data: &[u8]) -> Vec<u8> {
        let mut out =
            format!("--{boundary}\r\nContent-Disposition: form-data; {attrs}\r\n\r\n").into_bytes();
        out.extend_from_slice(data);
        out.extend_from_slice(b"\r\n");
        out
    }

    fn wrap_multipart(boundary: &str, parts: &[&[u8]], closing_crlf: bool) -> Vec<u8> {
        let mut body = parts.concat();
        body.extend_from_slice(format!("--{boundary}--").as_bytes());
        if closing_crlf {
            body.extend_from_slice(b"\r\n");
        }
        body
    }

    #[test]
    fn find_bytes_preserves_empty_overlap_and_boundary_contracts() {
        assert_eq!(find_bytes(b"abc", b""), None);
        assert_eq!(find_bytes(b"", b""), None);
        assert_eq!(find_bytes(b"abc", b"abca"), None);
        assert_eq!(find_bytes(b"ababa", b"aba"), Some(0));
        assert_eq!(find_bytes(b"aaab", b"aab"), Some(1));

        let needle = b"\r\n--fixture-boundary";
        let mut hay = vec![0u8; 4096];
        // Near-miss missing final byte must not match.
        hay[123..123 + needle.len() - 1].copy_from_slice(&needle[..needle.len() - 1]);
        assert_eq!(find_bytes(&hay, needle), None);
        hay[2048..2048 + needle.len()].copy_from_slice(needle);
        hay[3000..3000 + needle.len()].copy_from_slice(needle);
        assert_eq!(find_bytes(&hay, needle), Some(2048));
    }

    #[test]
    fn parse_multipart_borrows_binary_payload_and_handles_empty_part() {
        let boundary = "clip-boundary";
        let content_type = format!("multipart/form-data; boundary=\"{boundary}\"");
        let payload = b"\x00\xff\r\n--clip-boundarX\r\n\r\n\r\npayload";
        let model_part = multipart_part(boundary, "name=\"model\"", b"m1");
        let file_part = multipart_part(boundary, "name=\"file\"; filename=\"音.wav\"", payload);
        let body = wrap_multipart(boundary, &[&model_part, &file_part], true);

        let form = parse_multipart(&content_type, &body).expect("valid multipart");
        assert_eq!(form.fields.len(), 2);
        assert_eq!(form.fields["model"].bytes, b"m1");
        let file = &form.fields["file"];
        assert_eq!(file.filename.as_deref(), Some("音.wav"));
        assert_eq!(file.bytes, payload);
        let body_start = body.as_ptr() as usize;
        let body_end = body_start + body.len();
        let file_ptr = file.bytes.as_ptr() as usize;
        assert!(file_ptr >= body_start && file_ptr + file.bytes.len() <= body_end);

        let empty_part = multipart_part(boundary, "name=file; filename=\"empty.wav\"", b"");
        let empty_body = wrap_multipart(boundary, &[&empty_part], false);
        let empty_form = parse_multipart(&content_type, &empty_body).expect("empty valid");
        assert_eq!(
            empty_form.fields["file"].filename.as_deref(),
            Some("empty.wav")
        );
        assert!(empty_form.fields["file"].bytes.is_empty());
    }

    #[test]
    fn parse_multipart_enforces_limits_and_error_contracts() {
        let boundary = "clip";
        let content_type = "multipart/form-data; boundary=clip";

        let parts: Vec<Vec<u8>> = (0..16)
            .map(|i| multipart_part(boundary, &format!("name=\"{i}\""), b"v"))
            .collect();
        let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
        let max_body = wrap_multipart(boundary, &refs, true);
        assert_eq!(
            parse_multipart(content_type, &max_body)
                .unwrap()
                .fields
                .len(),
            16
        );

        let dup_part = multipart_part(boundary, "name=\"2\"", b"v");
        let mut dup_refs = refs.clone();
        dup_refs.push(&dup_part);
        assert_eq!(
            parse_multipart(content_type, &wrap_multipart(boundary, &dup_refs, true))
                .err()
                .as_deref(),
            Some("duplicate multipart field: 2")
        );

        let extra_part = multipart_part(boundary, "name=\"16\"", b"v");
        let mut over_refs = refs;
        over_refs.push(&extra_part);
        assert_eq!(
            parse_multipart(content_type, &wrap_multipart(boundary, &over_refs, true))
                .err()
                .as_deref(),
            Some("too many multipart fields")
        );

        assert_eq!(
            parse_multipart("application/json", b"{}").err().as_deref(),
            Some("audio upload must be multipart/form-data")
        );
        assert_eq!(
            parse_multipart("multipart/form-data", b"").err().as_deref(),
            Some("missing multipart boundary")
        );
        assert_eq!(
            parse_multipart("multipart/form-data; boundary=a; boundary=a", b"")
                .err()
                .as_deref(),
            Some("duplicate multipart boundary")
        );
        assert_eq!(
            parse_multipart(
                &format!("multipart/form-data; boundary={}", "b".repeat(71)),
                b""
            )
            .err()
            .as_deref(),
            Some("invalid multipart boundary")
        );
        assert_eq!(
            parse_multipart(content_type, b"bad").err().as_deref(),
            Some("multipart body does not start with boundary")
        );
        assert_eq!(
            parse_multipart(content_type, b"--clip\r\nno-end")
                .err()
                .as_deref(),
            Some("truncated multipart headers")
        );
        let huge_headers = format!("--clip\r\n{}\r\n\r\ndata\r\n--clip--\r\n", "b".repeat(8193));
        assert_eq!(
            parse_multipart(content_type, huge_headers.as_bytes())
                .err()
                .as_deref(),
            Some("multipart headers too large")
        );
        assert_eq!(
            parse_multipart(content_type, b"--clip\r\n\xff\r\n\r\n")
                .err()
                .as_deref(),
            Some("multipart headers are not UTF-8")
        );
        let file = multipart_part(boundary, "name=file", b"abc");
        assert_eq!(
            parse_multipart(content_type, &file).err().as_deref(),
            Some("unterminated multipart part")
        );
        let trailing = [file.as_slice(), b"--clip--\r\nx"].concat();
        assert_eq!(
            parse_multipart(content_type, &trailing).err().as_deref(),
            Some("unexpected bytes after closing multipart boundary")
        );
        let bad_delim = [file.as_slice(), b"--clipX\r\n--clip--\r\n"].concat();
        assert_eq!(
            parse_multipart(content_type, &bad_delim).err().as_deref(),
            Some("malformed multipart delimiter")
        );
        let dup_name = wrap_multipart(
            boundary,
            &[&multipart_part(boundary, "name=file; name=file", b"")],
            true,
        );
        assert_eq!(
            parse_multipart(content_type, &dup_name).err().as_deref(),
            Some("duplicate field name attribute")
        );
        let bad_filename = wrap_multipart(
            boundary,
            &[&multipart_part(
                boundary,
                "name=file; filename=\"bad\x7f\"",
                b"",
            )],
            true,
        );
        assert_eq!(
            parse_multipart(content_type, &bad_filename)
                .err()
                .as_deref(),
            Some("invalid multipart filename")
        );
    }

    #[test]
    fn detach_upload_bytes_bounds_extra_body_retention() {
        let boundary = "clip";
        let content_type = "multipart/form-data; boundary=clip";
        let is_within = |body: &Bytes, slice: &Bytes| {
            let body_start = body.as_ptr() as usize;
            let body_end = body_start + body.len();
            let ptr = slice.as_ptr() as usize;
            ptr >= body_start && ptr + slice.len() <= body_end
        };

        let large_other = vec![b'B'; 128 * 1024];
        for file_len in [
            0,
            DETACH_BODY_THRESHOLD,
            DETACH_BODY_THRESHOLD + 1024,
            128 * 1024,
            8 * 1024 * 1024 + 1024,
        ] {
            let payload = vec![b'A'; file_len];
            let file_part = multipart_part(boundary, "name=\"file\"", &payload);
            let other_part = multipart_part(boundary, "name=\"other\"", &large_other);
            let body = Bytes::from(wrap_multipart(boundary, &[&file_part, &other_part], true));
            let form = parse_multipart(content_type, &body).expect("valid multipart");
            let detached = detach_upload_bytes(&body, form.fields["file"].bytes);
            assert_eq!(detached.as_ref(), payload.as_slice());
            if file_len == 0 {
                assert!(detached.is_empty());
            } else {
                assert!(
                    !is_within(&body, &detached),
                    "file_len={file_len} must detach when extra body bytes exceed threshold"
                );
            }
        }

        // Exact threshold boundary: extra == DETACH_BODY_THRESHOLD stays zero-copy,
        // extra == DETACH_BODY_THRESHOLD + 1 detaches.
        let payload = vec![b'A'; DETACH_BODY_THRESHOLD + 1024];
        let file_part = multipart_part(boundary, "name=\"file\"", &payload);
        let empty_other = multipart_part(boundary, "name=\"other\"", b"");
        let base_overhead =
            wrap_multipart(boundary, &[&file_part, &empty_other], true).len() - payload.len();
        for (extra_target, expect_zero_copy) in [
            (DETACH_BODY_THRESHOLD, true),
            (DETACH_BODY_THRESHOLD + 1, false),
        ] {
            let pad = vec![b'B'; extra_target - base_overhead];
            let other_part = multipart_part(boundary, "name=\"other\"", &pad);
            let body = Bytes::from(wrap_multipart(boundary, &[&file_part, &other_part], true));
            assert_eq!(body.len() - payload.len(), extra_target);
            let form = parse_multipart(content_type, &body).expect("valid multipart");
            let slice = detach_upload_bytes(&body, form.fields["file"].bytes);
            assert_eq!(slice.as_ref(), payload.as_slice());
            assert_eq!(is_within(&body, &slice), expect_zero_copy);
        }

        // Normal upload above the threshold stays zero-copy.
        let body = Bytes::from(wrap_multipart(boundary, &[&file_part], true));
        let form = parse_multipart(content_type, &body).expect("valid multipart");
        let slice = detach_upload_bytes(&body, form.fields["file"].bytes);
        assert_eq!(slice.as_ref(), payload.as_slice());
        assert!(is_within(&body, &slice));
    }

    #[test]
    fn rejection_log_and_client_message_shape_and_privacy() {
        let assert_ref = |reference: &str| {
            let hex = reference.strip_prefix("chatcmpl-").expect("prefix");
            assert_eq!(hex.len(), 24);
            assert!(hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
        };
        let reference = completion_id();
        assert_ref(&reference);

        let (client_msg, log_line) = format_backend_rejection(
            &reference,
            "prefill_step failed with status 7 step_id 42",
            RejectionContext {
                image_count: 2,
                prompt_tokens: 150,
                stream: true,
            },
        );
        assert_eq!(
            client_msg,
            format!("model backend rejected request (reference {reference})")
        );
        assert_eq!(
            log_line,
            format!(
                "halomesh-control-plane: backend_rejected ref={reference} stage=prefill_step status=7 status_kind=capacity step_id=42 images=2 prompt_tokens=150 stream=true"
            )
        );

        let canary = "canary-auth canary-path/img.bin image/png canary-model hdr=abc\nstage=spoof";
        let non_stream = RejectionContext {
            image_count: 1,
            prompt_tokens: 33,
            stream: false,
        };
        let (canary_client, canary_log) = format_backend_rejection(&reference, canary, non_stream);
        assert_eq!(
            canary_client,
            format!("model backend rejected request (reference {reference})")
        );
        assert_eq!(
            canary_log,
            format!(
                "halomesh-control-plane: backend_rejected ref={reference} stage=unknown status=none status_kind=none step_id=none images=1 prompt_tokens=33 stream=false"
            )
        );
        for forbidden in [
            "canary-auth",
            "canary-path",
            "image/png",
            "canary-model",
            "hdr=abc",
            "stage=spoof",
            "\n",
            "\r",
        ] {
            assert!(!canary_log.contains(forbidden) && !canary_client.contains(forbidden));
        }

        let (spawn_client, spawn_log) = format_backend_rejection(
            &reference,
            "failed to spawn engine worker thread: Resource temporarily unavailable (os error 11)",
            non_stream,
        );
        assert_eq!(
            spawn_client,
            format!("model backend rejected request (reference {reference})")
        );
        assert_eq!(
            spawn_log,
            format!(
                "halomesh-control-plane: backend_rejected ref={reference} stage=worker_spawn status=none status_kind=none step_id=none images=1 prompt_tokens=33 stream=false"
            )
        );
        assert!(
            !spawn_log.contains("Resource temporarily unavailable")
                && !spawn_client.contains("os error")
        );

        let api_err = map_scheduler_error(
            SchedulerError::Backend(BackendError::Rejected(canary.to_owned())),
            non_stream,
        );
        assert_eq!(api_err.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(api_err.kind, "server_error");
        assert!(!api_err.message.contains("canary-auth"));
        let api_ref = api_err
            .message
            .strip_prefix("model backend rejected request (reference ")
            .and_then(|s| s.strip_suffix(')'))
            .expect("reference suffix");
        assert_ref(api_ref);
    }
}
