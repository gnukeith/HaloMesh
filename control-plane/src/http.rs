//! Single public HTTP front door: OpenAI-compatible chat completions (JSON and
//! true token-by-token SSE), model discovery, audio routing, admin key
//! management, and admin-only metrics.

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::{Body, to_bytes};
use axum::extract::{Path, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use bytes::{Bytes, BytesMut};
use futures_util::stream;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::checkpoint_publish::{CheckpointPublisher, PublishJob};
use crate::ffi::{
    ARMOR_FAIL_NONE, ArmorCall, ArmorCancel, ArmorError, ArmorGuard, ArmorJob, ArmorVerdict,
    AudioBackend, AudioError, BackendError, FinishReason, ManagedCompletion, PrefixAttach,
    RingSink, StringSink, TokenRing, TokenRingEntry, TokenSlot,
};
use crate::keys::{AuthContext, KeyError, KeyStore};
use crate::metrics::Metrics;
use crate::prefix::{
    Claim, CoalesceKey, LeaderGuard, MAX_IMAGE_ROWS, PrefixCache, PrefixCoalescer, PrefixError,
    prefix_digest,
};
use crate::scheduler::{FabricGate, Scheduler, SchedulerCompletion, SchedulerError};
use crate::session::{SESSION_HEADER, SessionKey, SessionRequest, parse_session_id};
use crate::template::DsmlTemplatePlan;
use crate::tokenizer::{HfTokenizer, IncrementalDetokenizer};
use crate::trace_sink::{
    DeliveryTraceSink, RequestTimeline, TracePayload, TraceSampling, TraceSink, TraceToolCall,
    monotonic_now_ns, monotonic_ns_at, now_unix_ms, prompt_preview_from_messages,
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
    pub delivery_trace: Option<Arc<DeliveryTraceSink>>,
    #[cfg(feature = "private-completion-receipt")]
    pub receipt_sink: Option<Arc<crate::receipt::ReceiptSink>>,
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
            delivery_trace: None,
            #[cfg(feature = "private-completion-receipt")]
            receipt_sink: None,
        }
    }
}

struct TraceCapture {
    sink: Arc<TraceSink>,
    request_id: String,
    timeline: Arc<RequestTimeline>,
    prompt_token_ids: Vec<u32>,
    messages: Value,
    tools: Value,
    has_tools_declared: bool,
    sampling: TraceSampling,
}

struct PendingTraceEmit {
    capture: TraceCapture,
    model: String,
    user_id: u32,
    stream: bool,
    finish_reason: &'static str,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    reasoning_tokens: u64,
    ttft_ms: u64,
    tps_x1000: u64,
    completion_token_ids: Vec<u32>,
    parsed: ParsedOutput,
}

impl PendingTraceEmit {
    fn emit(self) {
        self.capture.emit(
            self.model,
            self.user_id,
            self.stream,
            self.finish_reason,
            self.prompt_tokens,
            self.cached_tokens,
            self.completion_tokens,
            self.reasoning_tokens,
            self.ttft_ms,
            self.tps_x1000,
            self.completion_token_ids,
            &self.parsed,
        );
    }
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
        let snapshot = self.timeline.snapshot();
        let extras = self.timeline.extras();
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
            arrival_ns: snapshot.arrival_ns,
            enqueued_ns: snapshot.enqueued_ns,
            first_scheduled_ns: snapshot.first_scheduled_ns,
            first_token_ns: snapshot.first_token_ns,
            done_ns: snapshot.done_ns,
            eof_ns: snapshot.eof_ns,
            queue_wait_ns: snapshot.queue_wait_ns,
            queued_ttft_ns: snapshot.queued_ttft_ns,
            prefill_wait_ns: snapshot.prefill_wait_ns,
            extras,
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
    pub publisher: Arc<CheckpointPublisher>,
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
    publisher: Option<Arc<CheckpointPublisher>>,
    owner: u32,
    checkpoint_id: u64,
}

impl Drop for PrefixLease {
    fn drop(&mut self) {
        // Lease release always runs on the publisher worker or a detached
        // background thread: the last lease on a purging owner can reclaim
        // pages and take the blocking budget lock, so it must never run on a
        // request completion callback path.
        if let Some(publisher) = &self.publisher
            && publisher.try_release_lease(self.owner, self.checkpoint_id)
        {
            return;
        }
        let cache = self.cache.clone();
        let owner = self.owner;
        let checkpoint_id = self.checkpoint_id;
        let _ = std::thread::Builder::new()
            .name("halomesh-lease-release".to_owned())
            .spawn(move || {
                if let Ok(mut cache) = cache.lock() {
                    let _ = cache.release_checkpoint(owner, checkpoint_id);
                }
            });
    }
}

/// Finishes a stream ring with `Unavailable` if its completion closure is
/// dropped or panics before normal completion. Only panic drops of the
/// callback-body guard poison the backend health flag; closure-drop and
/// pre-submit drops leave healthy requests alone.
struct StreamCallbackGuard {
    broken: Arc<AtomicBool>,
    ring: Arc<TokenRing>,
    armed: bool,
    poison_on_panic: bool,
}

impl StreamCallbackGuard {
    fn new(broken: Arc<AtomicBool>, ring: Arc<TokenRing>) -> Self {
        Self {
            broken,
            ring,
            armed: true,
            poison_on_panic: true,
        }
    }

    /// Guard for a closure that may be dropped before it is invoked (worker
    /// panic or pre-submit rejection): finish the ring but never set `broken`.
    fn finish_only(broken: Arc<AtomicBool>, ring: Arc<TokenRing>) -> Self {
        Self {
            broken,
            ring,
            armed: true,
            poison_on_panic: false,
        }
    }

    fn take(&mut self) {
        self.armed = false;
    }
}

impl Drop for StreamCallbackGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if self.poison_on_panic && std::thread::panicking() {
            self.broken.store(true, Ordering::Release);
        }
        if !self.ring.done.load(Ordering::Acquire) {
            self.ring.finish(Err(BackendError::Unavailable));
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
    // Keep cache->coalescer lock order across read+mirror so begin cannot be
    // overwritten by a stale false snapshot.
    let cache = state
        .cache
        .lock()
        .map_err(|_| ApiError::unavailable("prefix cache lock poisoned"))?;
    let pending = cache.is_purge_pending(owner);
    if !state.coalescer.set_pending_purge(owner, pending) {
        return Err(ApiError::unavailable("coalescer lock poisoned"));
    }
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
) -> Result<(Option<(PrefixLease, PrefixAttach)>, u64), ApiError> {
    let mut cache = state
        .cache
        .lock()
        .map_err(|_| ApiError::unavailable("prefix cache lock poisoned"))?;
    let key_revoked = !state.keys.dispatch_gate(auth, owner);
    // Capture the owner's purge generation atomically under the same cache
    // lock as acquire_for_key, before any lease can be published.
    let purge_epoch = cache.owner_purge_epoch(owner);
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
                publisher: Some(state.publisher.clone()),
                owner,
                checkpoint_id: hit.checkpoint_id,
            };
            Ok((Some((lease, attach)), purge_epoch))
        }
        Ok(None) => Ok((None, purge_epoch)),
        Err(PrefixError::AccessDenied) if key_revoked => Err(ApiError::unauthorized()),
        Err(PrefixError::AccessDenied) => Err(ApiError::forbidden()),
        Err(err) => Err(ApiError::internal(err.to_string())),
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
        SchedulerError::Backend(BackendError::KeyRevoked) => ApiError::unauthorized(),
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
    fabric_gate: Arc<FabricGate>,
    armed: bool,
}

impl Drop for CancelArmorOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.cancel();
            self.fabric_gate.notify_waiters();
        }
    }
}

async fn run_armor(
    armor: Arc<dyn ArmorGuard>,
    fabric_gate: Arc<FabricGate>,
    job: ArmorJob,
    timeout: Duration,
    timeline: Option<Arc<RequestTimeline>>,
) -> Result<ArmorVerdict, ArmorError> {
    let cancel = Arc::new(ArmorCancel::new());
    let deadline = Instant::now() + timeout;
    let mut cancel_guard = CancelArmorOnDrop {
        cancel: cancel.clone(),
        fabric_gate: fabric_gate.clone(),
        armed: true,
    };
    let task_cancel = cancel.clone();
    let task_gate = fabric_gate.clone();
    let mut handle = tokio::task::spawn_blocking(move || -> Result<ArmorVerdict, ArmorError> {
        // Exact native token-budget preflight runs before FabricGate.
        if let Some(timeline) = &timeline {
            timeline.mark_phase("armor_preflight_start_ns");
        }
        let preflight = armor.preflight_tool_calls(&job, &task_cancel);
        if let Some(timeline) = &timeline {
            timeline.mark_phase("armor_preflight_end_ns");
        }
        preflight?;
        if task_cancel.is_cancelled() {
            return Err(ArmorError::Cancelled);
        }
        if Instant::now() >= deadline {
            return Err(ArmorError::TimedOut);
        }
        if let Some(timeline) = &timeline {
            timeline.mark_phase("fabric_gate_start_ns");
        }
        let burst = task_gate.acquire_burst_until(deadline, || task_cancel.is_cancelled());
        if let Some(timeline) = &timeline {
            timeline.mark_phase("fabric_gate_end_ns");
        }
        let Some(_burst) = burst else {
            return Err(if task_cancel.is_cancelled() {
                ArmorError::Cancelled
            } else {
                ArmorError::TimedOut
            });
        };
        if let Some(timeline) = &timeline {
            timeline.mark_phase("armor_inspect_start_ns");
        }
        let inspected = armor.inspect_tool_calls_cancellable(&job, deadline, &task_cancel);
        if let Some(timeline) = &timeline {
            timeline.mark_phase("armor_inspect_end_ns");
        }
        inspected
    });
    match tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), &mut handle).await {
        Ok(joined) => {
            cancel_guard.armed = false;
            joined.unwrap_or_else(|_| Err(ArmorError::Failed("armor worker join error".to_owned())))
        }
        Err(_) => {
            cancel.cancel();
            fabric_gate.notify_waiters();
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
#[allow(clippy::too_many_arguments)]
async fn armor_gate(
    armor: Arc<dyn ArmorGuard>,
    fabric_gate: Arc<FabricGate>,
    armor_decision: u32,
    user_id: u32,
    authority: &Result<ArmorAuthority, ArmorAuthorityError>,
    calls: &[ParsedToolCall],
    timeout: Duration,
    timeline: Option<&Arc<RequestTimeline>>,
) -> Result<(), ArmorGateFailure> {
    let has_calls = !calls.is_empty();
    let inspection = if armor_decision == 2 && has_calls {
        match authority {
            Ok(authority) => {
                run_armor(
                    armor,
                    fabric_gate,
                    armor_job(user_id, authority.as_str(), calls),
                    timeout,
                    timeline.cloned(),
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
    let decision = halomesh_core::armor_final_decision(armor_decision, has_calls, verdict, failure);
    if let Some(timeline) = timeline {
        timeline.mark_phase("armor_verdict_ns");
        let label = if decision == 1 {
            "allow"
        } else {
            match &inspection {
                Err(ArmorError::Unavailable) => "unavailable",
                Err(ArmorError::TimedOut) | Err(ArmorError::Cancelled) => "timed_out",
                Err(ArmorError::OverTokenBudget(_)) => "over_token_budget",
                Err(ArmorError::AmbiguousHistory(_)) => "ambiguous_history",
                Err(ArmorError::Failed(_)) => "failed",
                Ok(_) => "deny",
            }
        };
        timeline.mark_phase_value("armor_verdict", serde_json::json!(label));
    }
    match decision {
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
    purge_epoch: u64,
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
    let (hit, entry_epoch) = acquire_hit(
        state,
        auth,
        target_user,
        model_id,
        tok_hash,
        tokens,
        image_digests,
    )?;
    if let Some((lease, attach)) = hit {
        return Ok(PrefixClaimOutcome {
            lease: Some(lease),
            attach: Some(attach),
            leader: None,
            purge_epoch: entry_epoch,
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
                    purge_epoch: entry_epoch,
                });
            }
            Claim::Leader(guard) => {
                return Ok(PrefixClaimOutcome {
                    lease: None,
                    attach: None,
                    leader: Some(guard),
                    purge_epoch: entry_epoch,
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
                        purge_epoch: entry_epoch,
                    });
                }
                let ready = waiter.wait(remaining).await;
                // Recheck authorization and cache after wakeup.
                if !ready && !state.keys.dispatch_gate(auth, target_user) {
                    return Err(ApiError::unauthorized());
                }
                if ready {
                    let (hit, hit_epoch) = acquire_hit(
                        state,
                        auth,
                        target_user,
                        model_id,
                        tok_hash,
                        tokens,
                        image_digests,
                    )?;
                    if let Some((lease, attach)) = hit {
                        return Ok(PrefixClaimOutcome {
                            lease: Some(lease),
                            attach: Some(attach),
                            leader: None,
                            purge_epoch: hit_epoch,
                        });
                    }
                }
                if !ready {
                    // Try once more to become leader; otherwise retry within
                    // the remaining bounded budget.
                    if let Claim::Leader(guard) = state.coalescer.claim(key) {
                        return Ok(PrefixClaimOutcome {
                            lease: None,
                            attach: None,
                            leader: Some(guard),
                            purge_epoch: entry_epoch,
                        });
                    }
                }
            }
        }
    }
}

#[cfg(feature = "private-completion-receipt")]
type RequestReceiptSlot = Option<crate::receipt::RequestReceipt>;
#[cfg(not(feature = "private-completion-receipt"))]
type RequestReceiptSlot = Option<()>;

async fn chat_completions(
    State(state): State<AppState>,
    req: Request,
) -> Result<Response, ApiError> {
    let mut receipt_slot: RequestReceiptSlot = None;
    let result = chat_completions_inner(state, req, &mut receipt_slot).await;
    #[cfg(feature = "private-completion-receipt")]
    if result.is_err()
        && let Some(receipt) = receipt_slot.take()
    {
        receipt.finish(
            crate::receipt::ReceiptStatus::Failed,
            Some("request_error"),
            None,
            None,
        );
    }
    result
}

async fn chat_completions_inner(
    state: AppState,
    req: Request,
    receipt_slot: &mut RequestReceiptSlot,
) -> Result<Response, ApiError> {
    #[cfg(not(feature = "private-completion-receipt"))]
    let _ = receipt_slot;
    let started = Instant::now();
    let timeline = RequestTimeline::new(
        state.config.delivery_trace.clone(),
        completion_id(),
        monotonic_now_ns(),
        None,
    );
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

    let mut plan =
        build_prompt(&state.tokenizer, &request, thinking).map_err(ApiError::bad_request)?;
    #[cfg(feature = "private-completion-receipt")]
    if let (Some(sink), Some(seed)) = (state.config.receipt_sink.as_ref(), request.seed) {
        *receipt_slot = Some(sink.start(seed, &plan.tokens));
    }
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
            request_id: timeline.stream_id().to_owned(),
            timeline: timeline.clone(),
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
    let image_extra = plan.images.len().saturating_mul(MAX_IMAGE_ROWS);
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
    timeline.set_prompt_tokens(prompt_tokens);
    let model_id = model_key(&state.config.served_model);
    let tok_hash = state.tokenizer.hash();
    let divergence = {
        let mut cache = state
            .cache
            .lock()
            .map_err(|_| ApiError::unavailable("prefix cache lock poisoned"))?;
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
    timeline.mark_phase("prefix_verify_start_ns");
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
        let (hit, purge_epoch) = acquire_hit(
            &state,
            &auth,
            target_user,
            model_id,
            tok_hash,
            &plan.tokens,
            &plan.image_hashes,
        )?;
        match hit {
            Some((lease, attach)) => PrefixClaimOutcome {
                lease: Some(lease),
                attach: Some(attach),
                leader: None,
                purge_epoch,
            },
            None => PrefixClaimOutcome {
                lease: None,
                attach: None,
                leader: None,
                purge_epoch,
            },
        }
    } else {
        PrefixClaimOutcome {
            lease: None,
            attach: None,
            leader: None,
            purge_epoch: u64::MAX,
        }
    };
    timeline.mark_phase("prefix_verify_end_ns");
    // The purge generation is captured before acquisition (or atomically
    // under the same cache lock as acquire_for_key); the publisher rejects
    // the job if a purge begins or acknowledges before insertion, even when
    // a pinned lease delays page reclamation.
    let purge_epoch = outcome.purge_epoch;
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

    let rejection_ctx = RejectionContext {
        image_count: plan.images.len(),
        prompt_tokens,
        stream: request.stream,
    };
    if !request.stream {
        let sink = Arc::new(StringSink {
            timeline: Some(timeline.clone()),
            ..StringSink::default()
        });
        let publisher = state.publisher.clone();
        let auth_task = auth.clone();
        let tokens_for_task = std::mem::take(&mut plan.tokens);
        let scheduler_tokens = tokens_for_task.clone();
        let image_digests = std::mem::take(&mut plan.image_hashes);
        let leader = leader_guard;
        let lease = prefix_lease;
        let (tx, rx) = tokio::sync::oneshot::channel();
        let broken = state
            .scheduler
            .completion_broken()
            .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        let mut tx = Some(tx);
        let timeline_task = timeline.clone();
        let on_complete: SchedulerCompletion = Box::new(move |result| {
            let mut panic_guard = ManagedCompletion::new((), broken);
            timeline_task.mark_done_now();
            let success = result.is_ok();
            drop(lease);
            if success && use_prefix_cache {
                timeline_task.mark_phase("checkpoint_publish_start_ns");
                publisher.try_publish(PublishJob {
                    auth: auth_task,
                    owner: target_user,
                    model_id,
                    tok_hash,
                    tokens: tokens_for_task,
                    image_digests,
                    purge_epoch,
                });
                timeline_task.mark_phase("checkpoint_publish_end_ns");
            }
            if let Some(leader) = leader {
                leader.finish(success);
            }
            if let Some(tx) = tx.take() {
                let _ = tx.send(result);
            }
            let _ = panic_guard.take();
        });
        timeline.mark_enqueued_now();
        state
            .scheduler
            .submit_async_with_prefix_hints(
                &auth,
                target_user,
                &state.config.served_model,
                scheduler_tokens,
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
                Some(timeline.clone()),
                sink.clone(),
                on_complete,
            )
            .map_err(|err| map_scheduler_error(err, rejection_ctx))?;
        let joined = tokio::time::timeout(state.config.backend_timeout, rx)
            .await
            .map_err(|_| {
                cancel.store(true, Ordering::Release);
                ApiError::new(StatusCode::GATEWAY_TIMEOUT, "timeout", "backend timed out")
            })?;
        let result = match joined {
            Err(_) => return Err(backend_task_unavailable()),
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
        timeline.mark_phase("finalize_start_ns");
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
            state.scheduler.fabric_gate_arc(),
            armor_decision,
            target_user,
            &plan.armor_authority,
            &parsed.tool_calls,
            state.config.armor_gate_timeout,
            Some(&timeline),
        )
        .await
        .map_err(ArmorGateFailure::api_error)?;
        timeline.mark_phase("tool_events_emit_ns");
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
        let first_emit = sink.first_emit_at.lock().ok().and_then(|guard| *guard);
        let last_emit = sink.last_emit_at.lock().ok().and_then(|guard| *guard);
        let ttft_ms = first_emit
            .map(|first| first.saturating_duration_since(started).as_millis().max(1) as u64)
            .unwrap_or(elapsed_ms);
        let output_tokens = result.output_tokens.max(1);
        if let Some(first) = first_emit {
            timeline.mark_first_token(monotonic_ns_at(first));
        }
        let tps_x1000 = output_tokens
            .saturating_mul(1_000_000)
            .checked_div(elapsed_ms)
            .unwrap_or(0);
        let decode_tps_x1000 = first_emit.zip(last_emit).and_then(|(first, last)| {
            crate::metrics::compute_decode_tps_x1000(output_tokens, first, last)
        });
        state.metrics.record(crate::metrics::Record {
            user_id: auth.user_id,
            model: &request.model,
            input_tokens: prompt_tokens,
            output_tokens,
            ttft_ms,
            tok_per_sec_x1000: tps_x1000,
            decode_tok_per_sec_x1000: decode_tps_x1000,
            cache_hit_tokens: cached_tokens,
            armor_opt_out: opt_out,
        });
        let finish_reason = finish_reason_for(&parsed, &result);
        if timeline.snapshot().done_ns == 0 {
            timeline.mark_done_now();
        }
        let eof_ns = monotonic_now_ns();
        timeline.mark_phase_at("first_visible_ns", eof_ns);
        timeline.finish_stream(output_tokens, finish_reason, eof_ns);
        if let Some(capture) = trace_capture {
            let completion_ids = sink
                .token_ids
                .lock()
                .map(|guard| guard.clone())
                .unwrap_or_default();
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
        #[cfg(feature = "private-completion-receipt")]
        if let Some(mut receipt) = receipt_slot.take() {
            if let Ok(ids) = sink.token_ids.lock() {
                for &token_id in ids.iter() {
                    receipt.push_token(token_id);
                }
                receipt.finish(
                    crate::receipt::ReceiptStatus::Completed,
                    None,
                    Some(finish_reason),
                    Some(output_tokens),
                );
            } else {
                receipt.finish(
                    crate::receipt::ReceiptStatus::Failed,
                    Some("token_ids_unavailable"),
                    None,
                    None,
                );
            }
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
        let publisher = state.publisher.clone();
        let auth_task = auth.clone();
        let tokens_for_task = std::mem::take(&mut plan.tokens);
        let scheduler_tokens = tokens_for_task.clone();
        let image_digests = std::mem::take(&mut plan.image_hashes);
        let leader = leader_guard;
        let lease = prefix_lease;
        let ring_for_task = ring.clone();
        let broken = state
            .scheduler
            .completion_broken()
            .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        let mut ring_guard =
            StreamCallbackGuard::finish_only(broken.clone(), ring_for_task.clone());
        let timeline_task = timeline.clone();
        let on_complete: SchedulerCompletion = Box::new(move |result| {
            let mut callback_panic_guard = StreamCallbackGuard::new(broken, ring_for_task.clone());
            timeline_task.mark_done_now();
            let success = result.is_ok();
            drop(lease);
            if success && use_prefix_cache {
                timeline_task.mark_phase("checkpoint_publish_start_ns");
                publisher.try_publish(PublishJob {
                    auth: auth_task,
                    owner: target_user,
                    model_id,
                    tok_hash,
                    tokens: tokens_for_task,
                    image_digests,
                    purge_epoch,
                });
                timeline_task.mark_phase("checkpoint_publish_end_ns");
            }
            if let Some(leader) = leader {
                leader.finish(success);
            }
            let ring_result = match result {
                Ok(value) => Ok(value),
                Err(SchedulerError::Backend(err)) => Err(err),
                Err(other) => Err(BackendError::Rejected(other.to_string())),
            };
            ring_for_task.finish(ring_result);
            callback_panic_guard.take();
            ring_guard.take();
        });
        timeline.mark_enqueued_now();
        state
            .scheduler
            .submit_async_with_prefix_hints(
                &auth,
                target_user,
                &state.config.served_model,
                scheduler_tokens,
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
                Some(timeline.clone()),
                Arc::new(RingSink {
                    ring: ring.clone(),
                    seq_id: 1,
                    timeline: Some(timeline.clone()),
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
            state.scheduler.fabric_gate_arc(),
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
            timeline.clone(),
            receipt_slot.take(),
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
    role_pending: bool,
    started: Instant,
    first_token_at: Option<Instant>,
    last_activity: Instant,
    armor_decision: u32,
    armor: Arc<dyn ArmorGuard>,
    fabric_gate: Arc<FabricGate>,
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
    timeline: Arc<RequestTimeline>,
    pending_trace: Option<PendingTraceEmit>,
    stream_finish: Option<(u64, String)>,
    completion_token_ids: Vec<u32>,
    #[cfg(feature = "private-completion-receipt")]
    receipt: Option<crate::receipt::RequestReceipt>,
}

impl Drop for SseState {
    fn drop(&mut self) {
        self.finish_eof();
        self.cancel.store(true, Ordering::Release);
        #[cfg(feature = "private-completion-receipt")]
        if let Some(receipt) = self.receipt.take() {
            receipt.finish(
                crate::receipt::ReceiptStatus::Dropped,
                Some("request_dropped"),
                None,
                None,
            );
        }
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
        fabric_gate: Arc<FabricGate>,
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
        timeline: Arc<RequestTimeline>,
        receipt: RequestReceiptSlot,
    ) -> Self {
        let mut queue = VecDeque::new();
        queue.push_back(Bytes::from(sse_frame(&role_chunk(&meta))));
        let detokenizer = if use_engine_text {
            None
        } else {
            Some(tokenizer.incremental())
        };
        let _ = &receipt;
        Self {
            ring,
            use_engine_text,
            detokenizer,
            slots: Vec::with_capacity(16),
            entries: Vec::with_capacity(16),
            parser: OutputParser::new_for_prompt(thinking, prompt_opens_think),
            meta,
            queue,
            role_pending: true,
            started,
            first_token_at: None,
            last_activity: Instant::now(),
            armor_decision,
            armor,
            fabric_gate,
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
            timeline,
            pending_trace: None,
            stream_finish: None,
            completion_token_ids: Vec::new(),
            #[cfg(feature = "private-completion-receipt")]
            receipt,
        }
    }

    fn push_json(&mut self, json: String) {
        self.queue.push_back(Bytes::from(sse_frame(&json)));
    }

    fn mark_first(&mut self) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
        self.timeline.mark_phase("first_visible_ns");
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
        let keep_role = self.role_pending && !self.ring.has_pending();
        self.role_pending = false;
        self.ring.discard();
        self.queue.clear();
        self.pending_tool_events.clear();
        if keep_role {
            self.queue
                .push_back(Bytes::from(sse_frame(&role_chunk(&self.meta))));
        }
        self.queue
            .push_back(Bytes::from(sse_error_frame(message, kind, code)));
        self.stream_finish
            .get_or_insert_with(|| (0, "error".to_owned()));
        self.pending_trace = None;
        self.finalized = true;
        #[cfg(feature = "private-completion-receipt")]
        if let Some(receipt) = self.receipt.take() {
            receipt.finish(
                crate::receipt::ReceiptStatus::Failed,
                Some("stream_error"),
                None,
                None,
            );
        }
    }

    fn fail_backend_error(&mut self, err: BackendError) {
        let (kind, code, message) = match err {
            BackendError::Unavailable => {
                ("service_unavailable", 503, "model backend is not available")
            }
            BackendError::KeyRevoked => ("authentication_error", 401, "invalid or revoked API key"),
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
    }

    /// Fail closed without taking locks on the healthy hot path whenever the
    /// ring overflowed, terminated with an error, or the stream was cancelled.
    fn abort_if_failed(&mut self) -> bool {
        if self.finalized {
            return false;
        }
        if self.ring.overflow.load(Ordering::Acquire) {
            #[cfg(feature = "private-completion-receipt")]
            if let Some(receipt) = self.receipt.take() {
                receipt.finish(
                    crate::receipt::ReceiptStatus::Overflow,
                    Some("token_ring"),
                    None,
                    None,
                );
            }
            self.fail("token stream backpressure overflow", "server_error", 500);
            return true;
        }
        if self.ring.has_error() {
            match self.ring.take_result() {
                Some(Err(err)) => self.fail_backend_error(err),
                _ => self.fail("model backend produced no result", "server_error", 500),
            }
            return true;
        }
        if self.cancel.load(Ordering::Acquire) {
            self.fail("model request cancelled", "server_error", 500);
            return true;
        }
        false
    }

    fn consume_slot(&mut self, slot: TokenSlot, text: &str) {
        self.last_activity = Instant::now();
        #[cfg(feature = "private-completion-receipt")]
        if let Some(receipt) = self.receipt.as_mut() {
            receipt.push_token(slot.token_id);
        }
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
        if self.finalized || self.abort_if_failed() {
            return;
        }
        if self.use_engine_text {
            let mut entries = std::mem::take(&mut self.entries);
            entries.clear();
            self.ring.drain_entries(&mut entries);
            if self.abort_if_failed() {
                self.entries = entries;
                return;
            }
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
            if self.abort_if_failed() {
                self.slots = slots;
                return;
            }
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
        if self.finalized || self.abort_if_failed() {
            return;
        }
        self.timeline.mark_phase("finalize_start_ns");
        self.drain_ready();
        if self.finalized || self.abort_if_failed() {
            return;
        }
        let result = match self.ring.take_result() {
            Some(Ok(result)) => result,
            Some(Err(err)) => {
                self.fail_backend_error(err);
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
        if self.abort_if_failed() {
            return;
        }
        let armor_authority = self.armor_authority.clone();
        let tool_calls = parsed.tool_calls.clone();
        if let Err(failure) = armor_gate(
            self.armor.clone(),
            self.fabric_gate.clone(),
            self.armor_decision,
            self.user_id,
            &armor_authority,
            &tool_calls,
            self.armor_gate_timeout,
            Some(&self.timeline),
        )
        .await
        {
            let message = failure.message();
            self.fail(&message, failure.kind(), failure.status().as_u16());
            return;
        }
        if self.abort_if_failed() {
            return;
        }
        let pending = std::mem::take(&mut self.pending_tool_events);
        for event in pending {
            self.emit_tool_event(&event);
        }
        self.timeline.mark_phase("tool_events_emit_ns");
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
        if let Some(first) = self.ring.first_emit_at() {
            self.timeline.mark_first_token(monotonic_ns_at(first));
        } else if let Some(first) = self.first_token_at {
            self.timeline.mark_first_token(monotonic_ns_at(first));
        }
        let elapsed_ms = self.started.elapsed().as_millis().max(1) as u64;
        let first_emit = self.ring.first_emit_at().or(self.first_token_at);
        let last_emit = self.ring.last_emit_at();
        let ttft_ms = first_emit
            .unwrap_or_else(Instant::now)
            .saturating_duration_since(self.started)
            .as_millis()
            .max(1) as u64;
        let tps_x1000 = output_tokens
            .saturating_mul(1_000_000)
            .checked_div(elapsed_ms)
            .unwrap_or(0);
        let decode_tps_x1000 = first_emit.zip(last_emit).and_then(|(first, last)| {
            crate::metrics::compute_decode_tps_x1000(output_tokens, first, last)
        });
        self.metrics.record(crate::metrics::Record {
            user_id: self.metric_user,
            model: &self.model,
            input_tokens: self.prompt_tokens,
            output_tokens,
            ttft_ms,
            tok_per_sec_x1000: tps_x1000,
            decode_tok_per_sec_x1000: decode_tps_x1000,
            cache_hit_tokens: cached_tokens,
            armor_opt_out: self.armor_opt_out,
        });
        self.stream_finish = Some((output_tokens, finish_reason.to_owned()));
        if let Some(capture) = self.trace_capture.take() {
            let completion_ids = std::mem::take(&mut self.completion_token_ids);
            self.pending_trace = Some(PendingTraceEmit {
                capture,
                model: self.model.clone(),
                user_id: self.metric_user,
                stream: true,
                finish_reason,
                prompt_tokens: self.prompt_tokens,
                cached_tokens,
                completion_tokens: output_tokens,
                reasoning_tokens,
                ttft_ms,
                tps_x1000,
                completion_token_ids: completion_ids,
                parsed,
            });
        }
        #[cfg(feature = "private-completion-receipt")]
        if let Some(receipt) = self.receipt.take() {
            receipt.finish(
                crate::receipt::ReceiptStatus::Completed,
                None,
                Some(finish_reason),
                Some(output_tokens),
            );
        }
        self.finalized = true;
    }

    fn finish_eof(&mut self) {
        let (tokens, reason) = self
            .stream_finish
            .clone()
            .unwrap_or_else(|| (0, "incomplete".to_owned()));
        if self.timeline.stream_started() || self.pending_trace.is_some() {
            self.timeline
                .finish_stream(tokens, &reason, monotonic_now_ns());
        }
        if let Some(pending) = self.pending_trace.take() {
            pending.emit();
        }
    }

    fn flush_queue(&mut self) -> Bytes {
        self.role_pending = false;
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
            if self.abort_if_failed() {
                return Some(Ok(self.flush_queue()));
            }
            if !self.queue.is_empty() {
                return Some(Ok(self.flush_queue()));
            }
            if self.finalized {
                self.finish_eof();
                return None;
            }
            self.drain_ready();
            if self.abort_if_failed() {
                return Some(Ok(self.flush_queue()));
            }
            if !self.queue.is_empty() {
                return Some(Ok(self.flush_queue()));
            }
            if self.finalized {
                continue;
            }
            if self.ring.done.load(Ordering::Acquire) {
                // Producer finished: re-check abort state before draining any
                // final slots pushed prior to the done store, then finalize.
                self.drain_ready();
                if self.abort_if_failed() {
                    return Some(Ok(self.flush_queue()));
                }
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
            if self.ring.has_pending()
                || self.ring.done.load(Ordering::Acquire)
                || self.ring.is_aborted()
                || self.cancel.load(Ordering::Acquire)
            {
                ring.end_wait();
                continue;
            }
            let wait = self.keepalive.min(
                self.idle_timeout
                    .saturating_sub(self.last_activity.elapsed()),
            );
            let woke = tokio::time::timeout(wait, notified).await.is_ok();
            ring.end_wait();
            if woke
                || self.ring.is_aborted()
                || self.cancel.load(Ordering::Acquire)
                || self.ring.done.load(Ordering::Acquire)
                || self.ring.has_pending()
            {
                continue;
            }
            if self.last_activity.elapsed() >= self.idle_timeout {
                self.fail("stream idle timeout", "timeout", 504);
            } else {
                self.queue.push_back(Bytes::from_static(b": keepalive\n\n"));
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

fn purge_local_user(state: &AppState, user_id: u32) -> (bool, Option<u64>) {
    let mut failed = false;
    let mut token = None;
    match state.cache.lock() {
        Ok(mut cache) => {
            let (next_token, result) = cache.begin_purge_user_token(user_id);
            token = Some(next_token);
            if result.is_err() {
                failed = true;
            }
            if !state.coalescer.purge_and_fence(user_id, true) {
                failed = true;
            }
        }
        Err(_) => {
            failed = true;
            if !state.coalescer.purge_and_fence(user_id, true) {
                failed = true;
            }
        }
    }
    (failed, token)
}

struct LocalPurgeHold {
    cache: Arc<Mutex<PrefixCache>>,
    coalescer: Arc<PrefixCoalescer>,
    user_id: u32,
    token: Option<u64>,
    active: bool,
}

impl LocalPurgeHold {
    fn queue_ticket(&self) -> Option<u64> {
        self.cache
            .lock()
            .ok()
            .and_then(|cache| cache.queue_ticket(self.user_id, self.token?))
    }

    /// Consume this hold: only mark it released after cache finish succeeds so
    /// Drop cannot decrement a second time on failed finish/overlap.
    fn finish(mut self) -> bool {
        let Some(token) = self.token else {
            return true;
        };
        // Hold the cache mutex across cache finish -> coalescer disposition ->
        // rollback so live acquire/publish cannot observe the gap on 503.
        let mut cache = match self.cache.lock() {
            Ok(cache) => cache,
            Err(_) => return true,
        };
        let superseded = cache.purge_generation_superseded(self.user_id, token);
        let pending = match cache.finish_purge_user(self.user_id, token) {
            Ok(pending) => pending,
            Err(_) => return true,
        };
        self.active = false;
        if !self.coalescer.purge_and_fence(self.user_id, pending) {
            if !superseded {
                cache.keep_purge_pending(self.user_id, token);
            } else {
                cache.clear_finished_purge(self.user_id, token);
            }
            return true;
        }
        cache.clear_finished_purge(self.user_id, token);
        false
    }
}

impl Drop for LocalPurgeHold {
    fn drop(&mut self) {
        if self.active {
            if let Some(token) = self.token
                && let Ok(mut cache) = self.cache.lock()
            {
                cache.abort_purge_user(self.user_id, token);
                let pending = cache.is_purge_pending(self.user_id);
                let _ = self.coalescer.purge_and_fence(self.user_id, pending);
            } else {
                let _ = self.coalescer.purge_and_fence(self.user_id, true);
            }
        }
    }
}

fn begin_local_user(state: &AppState, user_id: u32) -> (bool, LocalPurgeHold) {
    let (failed, token) = purge_local_user(state, user_id);
    (
        failed,
        LocalPurgeHold {
            cache: state.cache.clone(),
            coalescer: state.coalescer.clone(),
            user_id,
            token,
            active: true,
        },
    )
}

fn admin_user_lock(user_id: u32) -> Arc<tokio::sync::Mutex<()>> {
    static LOCKS: LazyLock<Mutex<HashMap<u32, Weak<tokio::sync::Mutex<()>>>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    let mut map = LOCKS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(lock) = map.get(&user_id).and_then(|lock| lock.upgrade()) {
        return lock;
    }
    if map.len() >= 64 {
        map.retain(|_, lock| lock.strong_count() > 0);
    }
    let lock = Arc::new(tokio::sync::Mutex::new(()));
    map.insert(user_id, Arc::downgrade(&lock));
    lock
}

fn backend_task_unavailable() -> ApiError {
    ApiError::unavailable("model backend task unavailable")
}

fn local_purge_failed(cache: &Mutex<PrefixCache>, user_id: u32) -> bool {
    match cache.lock() {
        Ok(cache) => cache.has_purge_failure(user_id),
        Err(_) => true,
    }
}

async fn engine_user_purge(
    state: &AppState,
    user_id: u32,
    token: u64,
    admin_guard: tokio::sync::OwnedMutexGuard<()>,
) -> (
    Result<usize, ApiError>,
    Option<tokio::sync::OwnedMutexGuard<()>>,
) {
    let canonical_scope = crate::ffi::prefix_scope_hash(
        user_id,
        crate::ffi::model_scope_id(&state.config.served_model),
        &state.scheduler.config().tokenizer_fingerprint,
    );
    let scheduler = state.scheduler.clone();
    match tokio::task::spawn_blocking(move || {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            scheduler.try_purge_user(user_id, canonical_scope, token)
        }));
        let result = outcome.unwrap_or(Err(BackendError::Unavailable));
        (result, admin_guard)
    })
    .await
    {
        Ok((Ok(removed), guard)) => (Ok(removed), Some(guard)),
        Ok((Err(_), guard)) => (
            Err(ApiError::unavailable("engine purge failed")),
            Some(guard),
        ),
        Err(_) => (Err(ApiError::unavailable("engine purge task failed")), None),
    }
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
    let Some(owner) = state.keys.owner_of(id) else {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "not_found",
            "key id not found",
        ));
    };
    let admin_lock = admin_user_lock(owner);
    let admin_guard = admin_lock.lock_owned().await;
    // The admin may itself have been revoked while waiting for this user.
    if !state.keys.dispatch_gate(&admin, admin.user_id) {
        return Err(ApiError::unauthorized());
    }
    // Tombstone the key first: failed purge leaves a revoked, retryable record.
    let revoked = state
        .keys
        .revoke_with_user_status(id)
        .map_err(|err| ApiError::internal(err.to_string()))?;
    let Some((deleted_user_id, _has_remaining_keys)) = revoked else {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "not_found",
            "key id not found",
        ));
    };
    let (local_failed, hold) = begin_local_user(&state, deleted_user_id);
    // Even when local state is poisoned, purge the engine and fail the HTTP
    // request. A missing ticket can never acknowledge a local hold.
    let ticket = hold.queue_ticket();
    let local_failed = local_failed || ticket.is_none();
    let (purge_result, admin_guard) = engine_user_purge(
        &state,
        deleted_user_id,
        ticket.unwrap_or_else(crate::prefix::next_purge_token),
        admin_guard,
    )
    .await;
    if purge_result.is_err() || local_failed {
        drop(hold);
        purge_result?;
        return Err(ApiError::unavailable(
            "local purge failed after key deletion",
        ));
    }
    if hold.finish() || local_purge_failed(&state.cache, deleted_user_id) {
        drop(admin_guard);
        return Err(ApiError::unavailable(
            "local purge failed after key deletion",
        ));
    }
    let deleted = state
        .keys
        .delete_with_user_status(id)
        .map_err(|err| ApiError::internal(err.to_string()))?;
    drop(admin_guard);
    let Some((_, _)) = deleted else {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "not_found",
            "key id not found",
        ));
    };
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
    let Some(owner) = state.keys.owner_of(id) else {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "not_found",
            "key id not found",
        ));
    };
    let admin_lock = admin_user_lock(owner);
    let admin_guard = admin_lock.lock_owned().await;
    // The admin may itself have been revoked while waiting for this user.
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
    // Hold local cache/coalescer fences across the worker ack; specs clear
    // after engine cancel/purge succeeds.
    let (local_failed, hold) = begin_local_user(&state, revoked_user_id);
    // Even when local state is poisoned, purge the engine and fail the HTTP
    // request. A missing ticket can never acknowledge a local hold.
    let ticket = hold.queue_ticket();
    let local_failed = local_failed || ticket.is_none();
    let (purge_result, admin_guard) = engine_user_purge(
        &state,
        revoked_user_id,
        ticket.unwrap_or_else(crate::prefix::next_purge_token),
        admin_guard,
    )
    .await;
    if purge_result.is_err() || local_failed {
        drop(hold);
        purge_result?;
        return Err(ApiError::unavailable("local purge failed after revocation"));
    }
    if hold.finish() || local_purge_failed(&state.cache, revoked_user_id) {
        drop(admin_guard);
        return Err(ApiError::unavailable("local purge failed after revocation"));
    }
    drop(admin_guard);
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
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    #[test]
    fn backend_key_revoked_maps_to_401() {
        let err = map_scheduler_error(
            SchedulerError::Backend(BackendError::KeyRevoked),
            RejectionContext {
                image_count: 0,
                prompt_tokens: 1,
                stream: false,
            },
        );
        assert_eq!(err.kind, "authentication_error");
        assert_eq!(err.into_response().status(), StatusCode::UNAUTHORIZED);
    }

    async fn test_http(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        auth: &str,
        body: &str,
    ) -> u16 {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        let msg = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nAuthorization: {auth}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(msg.as_bytes()).await.expect("write");
        let mut out = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut out)).await;
        let text = String::from_utf8_lossy(&out);
        text.lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse().ok())
            .unwrap_or(0)
    }

    fn wait_lease_released(cache: &Arc<Mutex<PrefixCache>>, checkpoint_id: u64) {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let refcount = cache
                .lock()
                .expect("cache")
                .checkpoint_refcount(checkpoint_id);
            if matches!(refcount, None | Some(0)) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "deferred PrefixLease release timed out"
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn pre_purge_request_pinning_lease_cannot_repopulate_cache_after_purge() {
        let dir = std::env::temp_dir().join(format!(
            "hm-http-purge-lease-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("dir");
        let keys = Arc::new(
            KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"),
        );
        let added = keys.add_key(Some(31), true, false).expect("key");
        let auth = AuthContext {
            key_id: added.info.id,
            user_id: 31,
            armor_default: true,
            admin: false,
        };
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget)));
        let publisher =
            CheckpointPublisher::new(cache.clone(), keys.clone(), 8).expect("publisher");
        let tokens: Vec<u32> = (1..=crate::prefix::PAGE_TOKENS as u32).collect();
        let model_id = 3u64;
        let tok_hash = [5u8; 32];
        let pre_purge_epoch = cache.lock().expect("cache").owner_purge_epoch(31);
        let checkpoint_id = {
            let mut guard = cache.lock().expect("cache");
            guard
                .insert_checkpoint(31, model_id, tok_hash, tokens.clone())
                .expect("pre-purge checkpoint");
            guard
                .acquire_prefix(31, model_id, tok_hash, &tokens)
                .expect("acquire")
                .expect("pre-purge hit")
                .checkpoint_id
        };
        let lease = PrefixLease {
            cache: cache.clone(),
            publisher: Some(publisher.clone()),
            owner: 31,
            checkpoint_id,
        };
        // A purge begins and acknowledges while the pre-purge request still
        // pins the checkpoint lease.
        let (token, result) = cache.lock().expect("cache").begin_purge_user_token(31);
        assert!(result.is_ok());
        assert!(
            cache
                .lock()
                .expect("cache")
                .finish_purge_user(31, token)
                .expect("finish purge"),
            "pinned lease keeps the purge fence pending"
        );
        assert!(cache.lock().expect("cache").is_purge_pending(31));
        drop(lease);
        assert!(publisher.wait_idle(Duration::from_secs(5)));
        wait_lease_released(&cache, checkpoint_id);
        assert!(
            !cache.lock().expect("cache").is_purge_pending(31),
            "last lease release reclaims the pinned pre-purge checkpoint"
        );
        assert!(
            cache
                .lock()
                .expect("cache")
                .acquire_prefix(31, model_id, tok_hash, &tokens)
                .expect("acquire")
                .is_none()
        );
        // The request captured its purge epoch before acquisition, so the
        // publisher must reject its queued publication even under the valid
        // key and a still-current epoch check after reclaim.
        assert!(
            publisher.try_publish(crate::checkpoint_publish::PublishJob {
                auth: auth.clone(),
                owner: 31,
                model_id,
                tok_hash,
                tokens: tokens.clone(),
                image_digests: Vec::new(),
                purge_epoch: pre_purge_epoch,
            })
        );
        assert!(publisher.wait_idle(Duration::from_secs(5)));
        let stats = publisher.stats();
        assert_eq!(stats.published, 0);
        assert_eq!(stats.rejected, 1);
        assert!(
            cache
                .lock()
                .expect("cache")
                .acquire_prefix(31, model_id, tok_hash, &tokens)
                .expect("acquire")
                .is_none(),
            "pre-purge request cannot repopulate the cache after purge ack"
        );
        // A fresh post-purge request captures the advanced epoch and publishes.
        let fresh_epoch = cache.lock().expect("cache").owner_purge_epoch(31);
        assert!(fresh_epoch > pre_purge_epoch);
        assert!(
            publisher.try_publish(crate::checkpoint_publish::PublishJob {
                auth,
                owner: 31,
                model_id,
                tok_hash,
                tokens: tokens.clone(),
                image_digests: Vec::new(),
                purge_epoch: fresh_epoch,
            })
        );
        assert!(publisher.wait_idle(Duration::from_secs(5)));
        let stats = publisher.stats();
        assert_eq!(stats.published, 1);
        assert_eq!(stats.rejected, 1);
        assert!(
            cache
                .lock()
                .expect("cache")
                .acquire_prefix(31, model_id, tok_hash, &tokens)
                .expect("acquire")
                .is_some()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    async fn test_spawn(state: AppState) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let app = build_router(state);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (addr, server)
    }

    struct PurgeSpy {
        calls: Mutex<Vec<(u32, u64)>>,
    }

    impl crate::ffi::Backend for PurgeSpy {
        fn submit_batch(
            &self,
            _ticket: &crate::ffi::DispatchTicket,
            _request: &crate::ffi::BatchRequest,
            _sink: &dyn crate::ffi::TokenSink,
        ) -> Result<crate::ffi::BatchResult, crate::ffi::BackendError> {
            Err(crate::ffi::BackendError::Unavailable)
        }

        fn try_purge_sessions(
            &self,
            user_id: u32,
            canonical_scope: u64,
        ) -> Result<usize, crate::ffi::BackendError> {
            self.calls
                .lock()
                .expect("calls")
                .push((user_id, canonical_scope));
            Ok(0)
        }
    }

    #[tokio::test]
    async fn poisoned_coalescer_http_revoke_and_chat_503_no_claim_panic() {
        let dir = std::env::temp_dir().join(format!(
            "hm-http-poison-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("dir");
        let tok_path = dir.join("tok.json");
        std::fs::write(
            &tok_path,
            r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"<unk>":0,"hello":1,"world":2,"user":3,"assistant":4},"unk_token":"<unk>"}}"#,
        )
        .expect("tok");
        let tokenizer = Arc::new(HfTokenizer::from_file(&tok_path).expect("parse tok"));
        let tok_hash = tokenizer.hash();
        let keys = Arc::new(
            KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"),
        );
        let admin_key = keys.add_key(Some(1), false, true).expect("admin key");
        let user = 99u32;
        let key_a = keys.add_key(Some(user), false, false).expect("key a");
        let key_b = keys.add_key(Some(user), false, false).expect("key b");
        let spy = Arc::new(PurgeSpy {
            calls: Mutex::new(Vec::new()),
        });
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget.clone())));
        let scheduler = Arc::new(Scheduler::new(
            keys.clone(),
            budget,
            spy.clone(),
            crate::scheduler::SchedulerConfig {
                tokenizer_fingerprint: tok_hash,
                ..crate::scheduler::SchedulerConfig::default()
            },
        ));
        let state = AppState {
            keys: keys.clone(),
            cache: cache.clone(),
            publisher: crate::checkpoint_publish::CheckpointPublisher::new(
                cache.clone(),
                keys.clone(),
                64,
            )
            .expect("publisher"),
            coalescer: Arc::new(PrefixCoalescer::new()),
            scheduler,
            armor: Arc::new(crate::ffi::UnavailableArmor),
            audio: Arc::new(crate::ffi::UnavailableAudio),
            metrics: Arc::new(Metrics::new()),
            tokenizer,
            config: AppConfig {
                served_model: "deepseek-v4.1".to_owned(),
                ..AppConfig::default()
            },
        };
        let expected = crate::ffi::prefix_scope_hash(
            user,
            crate::ffi::model_scope_id("deepseek-v4.1"),
            &tok_hash,
        );
        state.coalescer.poison_state_for_test();
        let key = CoalesceKey {
            owner: user,
            model: crate::ffi::model_scope_id("deepseek-v4.1"),
            tokenizer: tok_hash,
            prefix_hash: [1; 32],
        };
        assert!(matches!(state.coalescer.claim(key), Claim::Denied));
        let (addr, server) = test_spawn(state.clone()).await;
        let admin = format!("Bearer {}", admin_key.raw_key);
        let status = test_http(
            addr,
            "POST",
            &format!("/admin/keys/{}/revoke", key_a.info.id),
            &admin,
            "",
        )
        .await;
        assert_eq!(status, 503);
        assert_eq!(*spy.calls.lock().expect("calls"), vec![(user, expected)]);
        assert!(cache.lock().expect("cache").is_purge_pending(user));
        assert!(matches!(state.coalescer.claim(key), Claim::Denied));
        let bearer_b = format!("Bearer {}", key_b.raw_key);
        let status = test_http(
            addr,
            "POST",
            "/v1/chat/completions",
            &bearer_b,
            r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hello halo"}],"max_tokens":4}"#,
        )
        .await;
        assert_eq!(status, 503, "chat fence sync maps coalescer poison to 503");
        server.abort();
        let _ = server.await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn local_purge_hold_drop_aborts_hold_keeps_fence_and_retry_clears() {
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget)));
        let coalescer = Arc::new(PrefixCoalescer::new());
        let t1 = cache
            .lock()
            .expect("cache")
            .begin_purge_user(5)
            .expect("begin");
        assert!(coalescer.purge_and_fence(5, true));
        let hold = LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t1),
            active: true,
        };
        drop(hold);
        assert!(
            cache.lock().expect("cache").is_purge_pending(5),
            "drop abort keeps cache fence closed"
        );
        let key = CoalesceKey {
            owner: 5,
            model: 1,
            tokenizer: [2; 32],
            prefix_hash: [3; 32],
        };
        assert!(matches!(coalescer.claim(key), Claim::Denied));
        let t2 = cache
            .lock()
            .expect("cache")
            .begin_purge_user(5)
            .expect("retry");
        assert!(
            !cache
                .lock()
                .expect("cache")
                .finish_purge_user(5, t2)
                .expect("finish")
        );
        assert!(!cache.lock().expect("cache").is_purge_pending(5));
        assert!(coalescer.purge_and_fence(5, false));
        assert!(matches!(coalescer.claim(key), Claim::Leader(_)));

        // Overlap + coalescer failure: finish consumes one cache hold only,
        // never double-decrements on Drop; retry clears the failure fence.
        let budget2 = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let cache2 = Arc::new(Mutex::new(PrefixCache::new(budget2)));
        let bad = Arc::new(PrefixCoalescer::new());
        let h1_tok = cache2
            .lock()
            .expect("cache")
            .begin_purge_user(5)
            .expect("h1");
        let h2_tok = cache2
            .lock()
            .expect("cache")
            .begin_purge_user(5)
            .expect("h2");
        bad.poison_state_for_test();
        let h1 = LocalPurgeHold {
            cache: cache2.clone(),
            coalescer: bad.clone(),
            user_id: 5,
            token: Some(h1_tok),
            active: true,
        };
        assert!(h1.finish(), "poisoned coalescer reports failure");
        assert!(
            cache2.lock().expect("cache").is_purge_pending(5),
            "second overlapping hold still fences cache"
        );
        drop(LocalPurgeHold {
            cache: cache2.clone(),
            coalescer: bad,
            user_id: 5,
            token: Some(h2_tok),
            active: true,
        });
        assert!(cache2.lock().expect("cache").is_purge_pending(5));
        let retry_tok = cache2
            .lock()
            .expect("cache")
            .begin_purge_user(5)
            .expect("retry");
        assert!(
            !cache2
                .lock()
                .expect("cache")
                .finish_purge_user(5, retry_tok)
                .expect("finish")
        );
        assert!(!cache2.lock().expect("cache").is_purge_pending(5));
        assert!(
            cache2
                .lock()
                .expect("cache")
                .insert_checkpoint(5, 1, [2; 32], vec![1, 2, 3])
                .is_ok(),
            "post-recovery publication allowed"
        );

        // Single-hold coalescer poison failure: cache fence must stay armed
        // atomically (hold count 0, publish rejected) with no unlock gap.
        let budget3 = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let cache3 = Arc::new(Mutex::new(PrefixCache::new(budget3)));
        let bad3 = Arc::new(PrefixCoalescer::new());
        let single_tok = cache3
            .lock()
            .expect("cache")
            .begin_purge_user(5)
            .expect("h");
        bad3.poison_state_for_test();
        let h = LocalPurgeHold {
            cache: cache3.clone(),
            coalescer: bad3.clone(),
            user_id: 5,
            token: Some(single_tok),
            active: true,
        };
        assert!(h.finish(), "single-hold coalescer poison returns failure");
        {
            let mut cache = cache3.lock().expect("cache");
            assert!(cache.is_purge_pending(5), "cache fence re-armed on 503");
            assert_eq!(cache.purge_hold_count(5), 0, "failed finish released hold");
            assert!(matches!(
                cache.insert_checkpoint(5, 1, [2; 32], vec![1, 2, 3]),
                Err(PrefixError::AccessDenied)
            ));
        }
        assert!(matches!(bad3.claim(key), Claim::Denied));
        // Retry local begin/finish (fresh coalescer disposition) clears fence.
        let retry3 = cache3
            .lock()
            .expect("cache")
            .begin_purge_user(5)
            .expect("retry");
        let good = PrefixCoalescer::new();
        let mut cache = cache3.lock().expect("cache");
        assert!(!cache.finish_purge_user(5, retry3).expect("finish"));
        assert!(good.purge_and_fence(5, false));
        assert!(!cache.is_purge_pending(5));
    }

    #[test]
    fn late_prefix_lease_drop_keeps_failed_hold_fence_until_retry() {
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget)));
        let coalescer = Arc::new(PrefixCoalescer::new());
        let key = CoalesceKey {
            owner: 5,
            model: 1,
            tokenizer: [2; 32],
            prefix_hash: [3; 32],
        };
        let checkpoint_id = {
            let mut guard = cache.lock().expect("cache");
            guard
                .insert_checkpoint(5, 1, [2; 32], vec![1, 2, 3])
                .expect("checkpoint");
            guard
                .acquire_prefix(5, 1, [2; 32], &[1, 2, 3])
                .expect("lookup")
                .expect("hit")
                .checkpoint_id
        };
        let (t1, result) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(result.is_ok());
        assert!(coalescer.purge_and_fence(5, true));
        drop(LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t1),
            active: true,
        });
        assert!(cache.lock().expect("cache").is_purge_pending(5));
        assert!(matches!(coalescer.claim(key), Claim::Denied));
        // Real PrefixLease::drop path: last lease release must not clear fence.
        drop(PrefixLease {
            cache: cache.clone(),
            publisher: None,
            owner: 5,
            checkpoint_id,
        });
        wait_lease_released(&cache, checkpoint_id);
        {
            let cache = cache.lock().expect("cache");
            assert!(
                cache.is_purge_pending(5),
                "late PrefixLease drop must keep failed fence"
            );
            assert_eq!(cache.purge_failed_gen(5), Some(t1));
        }
        // Next sibling request sync_coalescer_fence keeps coalescer closed.
        let pending = cache.lock().expect("cache").is_purge_pending(5);
        assert!(coalescer.set_pending_purge(5, pending));
        assert!(matches!(coalescer.claim(key), Claim::Denied));
        // Successful retry through real LocalPurgeHold::finish clears both.
        let (t2, result) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(result.is_ok());
        assert!(t2 > t1);
        let retry = LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t2),
            active: true,
        };
        assert!(!retry.finish(), "retry finish reports success");
        {
            let cache = cache.lock().expect("cache");
            assert!(!cache.is_purge_pending(5));
            assert!(cache.purge_failed_gen(5).is_none());
        }
        assert!(matches!(coalescer.claim(key), Claim::Leader(_)));
    }

    #[test]
    fn coalescer_poison_finish_then_late_lease_drop_keeps_fence() {
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget)));
        let coalescer = Arc::new(PrefixCoalescer::new());
        let checkpoint_id = {
            let mut guard = cache.lock().expect("cache");
            guard
                .insert_checkpoint(5, 1, [2; 32], vec![1, 2, 3])
                .expect("checkpoint");
            guard
                .acquire_prefix(5, 1, [2; 32], &[1, 2, 3])
                .expect("lookup")
                .expect("hit")
                .checkpoint_id
        };
        let (t1, result) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(result.is_ok());
        coalescer.poison_state_for_test();
        let hold = LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t1),
            active: true,
        };
        assert!(hold.finish(), "coalescer poison reports finish failure");
        {
            let cache = cache.lock().expect("cache");
            assert_eq!(cache.purge_hold_count(5), 0);
            assert_eq!(cache.purge_failed_gen(5), Some(t1));
            assert!(cache.is_purge_pending(5));
        }
        drop(PrefixLease {
            cache: cache.clone(),
            publisher: None,
            owner: 5,
            checkpoint_id,
        });
        wait_lease_released(&cache, checkpoint_id);
        {
            let cache = cache.lock().expect("cache");
            assert!(
                cache.is_purge_pending(5),
                "late lease drop must not wipe coalescer-failure pending fence"
            );
            assert_eq!(cache.purge_failed_gen(5), Some(t1));
        }
        // Subsequent successful retry clears the sticky generation fence.
        let (t2, result) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(result.is_ok());
        let good = Arc::new(PrefixCoalescer::new());
        let retry = LocalPurgeHold {
            cache: cache.clone(),
            coalescer: good.clone(),
            user_id: 5,
            token: Some(t2),
            active: true,
        };
        assert!(!retry.finish());
        assert!(!cache.lock().expect("cache").is_purge_pending(5));
        let key = CoalesceKey {
            owner: 5,
            model: 1,
            tokenizer: [2; 32],
            prefix_hash: [3; 32],
        };
        assert!(matches!(good.claim(key), Claim::Leader(_)));
    }

    #[test]
    fn overlapping_hold_finish_keeps_newer_failure_fence_until_retry() {
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget)));
        let coalescer = Arc::new(PrefixCoalescer::new());
        let key = CoalesceKey {
            owner: 5,
            model: 1,
            tokenizer: [2; 32],
            prefix_hash: [3; 32],
        };
        let (t1, r1) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(r1.is_ok());
        assert!(coalescer.purge_and_fence(5, true));
        let hold1 = LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t1),
            active: true,
        };
        let (t2, r2) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(r2.is_ok());
        assert!(t2 > t1);
        drop(LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t2),
            active: true,
        });
        assert!(cache.lock().expect("cache").is_purge_pending(5));
        assert!(matches!(coalescer.claim(key), Claim::Denied));
        assert!(
            !hold1.finish(),
            "older hold finishes locally, fence stays for newer failure"
        );
        {
            let cache = cache.lock().expect("cache");
            assert_eq!(cache.purge_hold_count(5), 0);
            assert_eq!(cache.purge_failed_gen(5), Some(t2));
            assert!(cache.is_purge_pending(5));
        }
        assert!(matches!(coalescer.claim(key), Claim::Denied));
        let (t3, r3) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(r3.is_ok());
        assert!(t3 > t2);
        let retry = LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t3),
            active: true,
        };
        assert!(!retry.finish());
        assert!(!cache.lock().expect("cache").is_purge_pending(5));
        assert!(matches!(coalescer.claim(key), Claim::Leader(_)));
    }

    #[test]
    fn poisoned_inflight_finish_keeps_coalescer_fence_until_retry() {
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget)));
        let coalescer = Arc::new(PrefixCoalescer::new());
        let key = CoalesceKey {
            owner: 5,
            model: 1,
            tokenizer: [2; 32],
            prefix_hash: [3; 32],
        };
        let leader = match coalescer.claim(key) {
            Claim::Leader(guard) => guard,
            _ => panic!("leader"),
        };
        assert!(coalescer.poison_inflight_for_test(key));
        let (t1, r1) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(r1.is_ok());
        let hold = LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t1),
            active: true,
        };
        assert!(hold.finish(), "poisoned inner inflight fails finish");
        {
            let cache = cache.lock().expect("cache");
            assert!(cache.is_purge_pending(5));
            assert_eq!(cache.purge_failed_gen(5), Some(t1));
            assert_eq!(cache.purge_hold_count(5), 0);
        }
        assert!(matches!(coalescer.claim(key), Claim::Denied));
        drop(leader);
        let (t2, r2) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(r2.is_ok());
        let retry = LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t2),
            active: true,
        };
        assert!(
            !retry.finish(),
            "retry clears fence after inner poison removed"
        );
        assert!(!cache.lock().expect("cache").is_purge_pending(5));
        assert!(matches!(coalescer.claim(key), Claim::Leader(_)));
    }
    #[test]
    fn stale_older_hold_drop_and_finish_after_newer_success_open_both_fences() {
        let make = || {
            let budget = Arc::new(Mutex::new(
                crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                    .expect("budget"),
            ));
            (
                Arc::new(Mutex::new(PrefixCache::new(budget))),
                Arc::new(PrefixCoalescer::new()),
            )
        };
        let key = CoalesceKey {
            owner: 5,
            model: 1,
            tokenizer: [2; 32],
            prefix_hash: [3; 32],
        };
        // Older failure arrives after newer finish success.
        let (cache, coalescer) = make();
        let (t1, r1) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(r1.is_ok());
        let (t2, r2) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(r2.is_ok());
        assert!(t2 > t1);
        let hold1 = LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t1),
            active: true,
        };
        let hold2 = LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t2),
            active: true,
        };
        assert!(!hold2.finish(), "newer success completes");
        assert!(cache.lock().expect("cache").is_purge_pending(5));
        assert!(matches!(coalescer.claim(key), Claim::Denied));
        drop(hold1);
        {
            let cache = cache.lock().expect("cache");
            assert!(!cache.is_purge_pending(5), "stale old drop opens cache");
            assert_eq!(cache.purge_failed_gen(5), None);
            assert_eq!(cache.purge_gen_entries(5), 0);
        }
        assert!(
            matches!(coalescer.claim(key), Claim::Leader(_)),
            "stale old drop clears coalescer fence"
        );

        // Older finish success arrives after newer finish success.
        let (cache, coalescer) = make();
        let (t1, r1) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(r1.is_ok());
        let (t2, r2) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(r2.is_ok());
        let hold1 = LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t1),
            active: true,
        };
        let hold2 = LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t2),
            active: true,
        };
        assert!(!hold2.finish());
        assert!(cache.lock().expect("cache").is_purge_pending(5));
        assert!(!hold1.finish(), "older finish still succeeds after newer");
        {
            let cache = cache.lock().expect("cache");
            assert!(!cache.is_purge_pending(5));
            assert_eq!(cache.purge_gen_entries(5), 0);
        }
        assert!(matches!(coalescer.claim(key), Claim::Leader(_)));

        // Coalescer poison on a stale older finish must not rearm the cache.
        let (cache, coalescer) = make();
        let (t1, r1) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(r1.is_ok());
        let (t2, r2) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(r2.is_ok());
        let hold1 = LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t1),
            active: true,
        };
        let hold2 = LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t2),
            active: true,
        };
        assert!(!hold2.finish());
        coalescer.poison_state_for_test();
        assert!(hold1.finish(), "poisoned coalescer reports failure");
        {
            let cache = cache.lock().expect("cache");
            assert!(
                !cache.is_purge_pending(5),
                "stale finish rollback must not rearm cache"
            );
            assert_eq!(cache.purge_failed_gen(5), None);
            assert_eq!(cache.purge_gen_entries(5), 0);
        }
    }

    #[test]
    fn sync_coalescer_fence_race_never_leaves_leader_during_active_hold() {
        let dir = std::env::temp_dir().join(format!(
            "hm-http-sync-race-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("dir");
        let tok_path = dir.join("tok.json");
        std::fs::write(
            &tok_path,
            r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"<unk>":0,"hello":1},"unk_token":"<unk>"}}"#,
        )
        .expect("tok");
        let tokenizer = Arc::new(HfTokenizer::from_file(&tok_path).expect("parse tok"));
        let keys = Arc::new(
            KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"),
        );
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget.clone())));
        let coalescer = Arc::new(PrefixCoalescer::new());
        let scheduler = Arc::new(Scheduler::new(
            keys.clone(),
            budget,
            Arc::new(crate::ffi::UnavailableBackend),
            crate::scheduler::SchedulerConfig::default(),
        ));
        let publisher =
            crate::checkpoint_publish::CheckpointPublisher::new(cache.clone(), keys.clone(), 64)
                .expect("publisher");
        let state = AppState {
            keys,
            cache,
            publisher,
            coalescer,
            scheduler,
            armor: Arc::new(crate::ffi::UnavailableArmor),
            audio: Arc::new(crate::ffi::UnavailableAudio),
            metrics: Arc::new(Metrics::new()),
            tokenizer,
            config: AppConfig::default(),
        };
        for user in 200u32..500 {
            let hold = std::thread::scope(|scope| {
                let sync = scope.spawn(|| sync_coalescer_fence(&state, user));
                let (failed, hold) = begin_local_user(&state, user);
                assert!(!failed);
                assert!(sync.join().expect("sync join").is_ok());
                hold
            });
            assert!(state.cache.lock().expect("cache").is_purge_pending(user));
            let key = CoalesceKey {
                owner: user,
                model: 1,
                tokenizer: [2; 32],
                prefix_hash: [3; 32],
            };
            assert!(
                matches!(state.coalescer.claim(key), Claim::Denied),
                "sync race left coalescer open during active hold"
            );
            drop(hold);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nonstream_guard_publishes_broken_before_capture_drop() {
        struct Probe {
            broken: Arc<AtomicBool>,
            seen: Arc<AtomicBool>,
        }
        impl Drop for Probe {
            fn drop(&mut self) {
                self.seen
                    .store(self.broken.load(Ordering::Acquire), Ordering::Release);
            }
        }
        let broken = Arc::new(AtomicBool::new(false));
        let seen = Arc::new(AtomicBool::new(false));
        let probe = Probe {
            broken: broken.clone(),
            seen: seen.clone(),
        };
        let mut tx = ManagedCompletion::new((), broken.clone());
        let do_panic = std::hint::black_box(true);
        let cb: Box<dyn FnOnce() + Send> = Box::new(move || {
            let mut panic_guard = ManagedCompletion::new((), broken);
            let _ = &probe;
            if do_panic {
                panic!("synthetic nonstream callback panic");
            }
            let _ = tx.take();
            let _ = panic_guard.take();
        });
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(cb));
        assert!(outcome.is_err());
        assert!(seen.load(Ordering::Acquire), "capture drop saw broken=true");
    }

    #[tokio::test]
    async fn admin_user_lock_serializes_same_user_only() {
        let first = admin_user_lock(31_001);
        let same = admin_user_lock(31_001);
        assert!(Arc::ptr_eq(&first, &same));
        let other = admin_user_lock(31_002);
        assert!(!Arc::ptr_eq(&first, &other));
        let guard = first.clone().lock_owned().await;
        assert!(first.try_lock().is_err(), "same-user lock is held");
        assert!(other.try_lock().is_ok(), "other users remain concurrent");
        drop(guard);
        assert!(first.try_lock().is_ok());
    }

    #[test]
    fn local_purge_failure_fence_reports_failed_after_older_finish() {
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget)));
        let coalescer = Arc::new(PrefixCoalescer::new());
        let (t1, r1) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(r1.is_ok());
        assert!(coalescer.purge_and_fence(5, true));
        let hold1 = LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t1),
            active: true,
        };
        let (t2, r2) = cache.lock().expect("cache").begin_purge_user_token(5);
        assert!(r2.is_ok());
        drop(LocalPurgeHold {
            cache: cache.clone(),
            coalescer: coalescer.clone(),
            user_id: 5,
            token: Some(t2),
            active: true,
        });
        assert!(!hold1.finish());
        assert!(cache.lock().expect("cache").has_purge_failure(5));
        assert!(local_purge_failed(&cache, 5));

        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let healthy = Arc::new(Mutex::new(PrefixCache::new(budget)));
        let coalescer = Arc::new(PrefixCoalescer::new());
        let (token, result) = healthy.lock().expect("cache").begin_purge_user_token(5);
        assert!(result.is_ok());
        assert!(coalescer.purge_and_fence(5, true));
        let hold = LocalPurgeHold {
            cache: healthy.clone(),
            coalescer,
            user_id: 5,
            token: Some(token),
            active: true,
        };
        assert!(!hold.finish());
        assert!(!local_purge_failed(&healthy, 5));

        let poisoned = Arc::new(Mutex::new(PrefixCache::new(Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        )))));
        let poison_handle = poisoned.clone();
        let outcome = std::thread::spawn(move || {
            let _guard = poison_handle.lock().expect("cache");
            panic!("poison cache");
        })
        .join();
        assert!(outcome.is_err());
        assert!(local_purge_failed(&poisoned, 5));
    }

    #[test]
    fn backend_completion_channel_close_maps_to_unavailable() {
        let err = backend_task_unavailable();
        assert_eq!(err.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(err.kind, "service_unavailable");
    }

    #[test]
    fn stream_callback_guard_drop_finishes_ring_and_only_panics_poison() {
        let broken = Arc::new(AtomicBool::new(false));
        let ring = TokenRing::new();
        let mut guard = StreamCallbackGuard::new(broken.clone(), ring.clone());
        let cb: Box<dyn FnOnce() + Send> = Box::new(move || {
            let _ = &mut guard;
            panic!("synthetic stream closure panic");
        });
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(cb));
        assert!(outcome.is_err());
        assert!(broken.load(Ordering::Acquire), "panic drop poisons backend");
        assert!(ring.done.load(Ordering::Acquire));
        assert!(matches!(
            ring.take_result(),
            Some(Err(BackendError::Unavailable))
        ));

        let broken2 = Arc::new(AtomicBool::new(false));
        let ring2 = TokenRing::new();
        let guard2 = StreamCallbackGuard::new(broken2.clone(), ring2.clone());
        let cb2: Box<dyn FnOnce() + Send> = Box::new(move || {
            // Force ownership into the callback. A wildcard pattern alone
            // does not capture the guard, leaving it alive after drop(cb2).
            drop(guard2);
        });
        assert!(!ring2.done.load(Ordering::Acquire));
        drop(cb2);
        assert!(
            !broken2.load(Ordering::Acquire),
            "ordinary callback drop must not poison healthy requests"
        );
        assert!(ring2.done.load(Ordering::Acquire));
        assert!(matches!(
            ring2.take_result(),
            Some(Err(BackendError::Unavailable))
        ));

        let broken3 = Arc::new(AtomicBool::new(false));
        let ring3 = TokenRing::new();
        let mut guard3 = StreamCallbackGuard::finish_only(broken3.clone(), ring3.clone());
        let cb3: Box<dyn FnOnce() + Send> = Box::new(move || {
            let _ = &mut guard3;
            panic!("synthetic pre-submit/worker closure panic");
        });
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(cb3));
        assert!(outcome.is_err());
        assert!(
            !broken3.load(Ordering::Acquire),
            "closure-drop guard must not poison pre-submit panics"
        );
        assert!(ring3.done.load(Ordering::Acquire));
        assert!(matches!(
            ring3.take_result(),
            Some(Err(BackendError::Unavailable))
        ));
    }

    #[test]
    fn nonstream_pre_submit_panic_does_not_poison_backend() {
        for drop_before_unwind in [true, false] {
            let broken = Arc::new(AtomicBool::new(false));
            let capture = broken.clone();
            let (sender, mut rx) = tokio::sync::oneshot::channel::<()>();
            let mut tx = Some(sender);
            let cb: Box<dyn FnOnce() + Send> = Box::new(move || {
                let mut panic_guard = ManagedCompletion::new((), capture);
                if let Some(tx) = tx.take() {
                    drop(tx);
                }
                let _ = panic_guard.take();
            });
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                let pending = cb;
                if drop_before_unwind {
                    drop(pending);
                }
                panic!("pre-submit handler panic");
            }));
            assert!(outcome.is_err());
            assert_eq!(
                rx.try_recv(),
                Err(tokio::sync::oneshot::error::TryRecvError::Closed)
            );
            assert!(
                !broken.load(Ordering::Acquire),
                "pre-submit panic never reached backend, broken stays false"
            );
        }
    }

    #[tokio::test]
    async fn admin_cancellation_keeps_serialization_and_fail_closed_fence() {
        struct BlockingBackend {
            entered: Arc<(Mutex<bool>, std::sync::Condvar)>,
            release: Arc<(Mutex<bool>, std::sync::Condvar)>,
        }
        impl crate::ffi::Backend for BlockingBackend {
            fn submit_batch(
                &self,
                _ticket: &crate::ffi::DispatchTicket,
                _request: &crate::ffi::BatchRequest,
                _sink: &dyn crate::ffi::TokenSink,
            ) -> Result<crate::ffi::BatchResult, BackendError> {
                Err(BackendError::Unavailable)
            }

            fn try_purge_sessions(
                &self,
                _user_id: u32,
                _canonical_scope: u64,
            ) -> Result<usize, BackendError> {
                {
                    let (flag, cv) = &*self.entered;
                    *flag.lock().expect("entered") = true;
                    cv.notify_all();
                }
                {
                    let (flag, cv) = &*self.release;
                    let mut released = flag.lock().expect("release");
                    while !*released {
                        released = cv.wait(released).expect("release wait");
                    }
                }
                Ok(0)
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "hm-http-admin-cancel-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("dir");
        let tok_path = dir.join("tok.json");
        std::fs::write(
            &tok_path,
            r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"<unk>":0,"hello":1,"world":2,"user":3,"assistant":4},"unk_token":"<unk>"}}"#,
        )
        .expect("tok");
        let tokenizer = Arc::new(HfTokenizer::from_file(&tok_path).expect("parse tok"));
        let tok_hash = tokenizer.hash();
        let keys = Arc::new(
            KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"),
        );
        let entered = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let release = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let backend = Arc::new(BlockingBackend {
            entered: entered.clone(),
            release: release.clone(),
        });
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget.clone())));
        let scheduler = Arc::new(Scheduler::new(
            keys.clone(),
            budget,
            backend,
            crate::scheduler::SchedulerConfig {
                tokenizer_fingerprint: tok_hash,
                ..crate::scheduler::SchedulerConfig::default()
            },
        ));
        let publisher =
            crate::checkpoint_publish::CheckpointPublisher::new(cache.clone(), keys.clone(), 64)
                .expect("publisher");
        let state = AppState {
            keys,
            cache,
            publisher,
            coalescer: Arc::new(PrefixCoalescer::new()),
            scheduler,
            armor: Arc::new(crate::ffi::UnavailableArmor),
            audio: Arc::new(crate::ffi::UnavailableAudio),
            metrics: Arc::new(Metrics::new()),
            tokenizer,
            config: AppConfig {
                served_model: "deepseek-v4.1".to_owned(),
                ..AppConfig::default()
            },
        };
        let user = 98u32;
        let admin_lock = admin_user_lock(user);
        let admin_guard = admin_lock.lock_owned().await;
        let (failed, hold) = begin_local_user(&state, user);
        assert!(!failed);
        let state_task = state.clone();
        let task = tokio::spawn(async move {
            let _hold = hold;
            let _ = engine_user_purge(&state_task, user, 7, admin_guard).await;
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if *entered.0.lock().expect("entered") {
                break;
            }
            assert!(Instant::now() < deadline, "blocking purge must start");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        task.abort();
        let _ = task.await;
        assert!(
            state.cache.lock().expect("cache").is_purge_pending(user),
            "cancelled handler leaves the cache fence closed"
        );
        assert!(
            admin_user_lock(user).try_lock().is_err(),
            "detached purge must keep the per-user admin lock"
        );
        {
            let (flag, cv) = &*release;
            *flag.lock().expect("release") = true;
            cv.notify_all();
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let probe = admin_user_lock(user);
            if let Ok(guard) = probe.try_lock() {
                drop(guard);
                break;
            }
            assert!(
                Instant::now() < deadline,
                "detached purge must release the lock after completion"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let next_guard = admin_user_lock(user).lock_owned().await;
        let (failed, hold) = begin_local_user(&state, user);
        assert!(!failed);
        let (result, next_guard) = engine_user_purge(&state, user, 8, next_guard).await;
        assert!(result.is_ok(), "retry purge: {result:?}");
        assert!(next_guard.is_some());
        assert!(!hold.finish());
        assert!(!local_purge_failed(&state.cache, user));
        drop(next_guard);
        let _ = std::fs::remove_dir_all(&dir);
    }

    struct StubArmor {
        outcome: Mutex<Option<Result<ArmorVerdict, ArmorError>>>,
        cancel_on_inspect: Option<Arc<AtomicBool>>,
    }

    impl ArmorGuard for StubArmor {
        fn preflight_tool_calls(
            &self,
            _job: &ArmorJob,
            _cancel: &ArmorCancel,
        ) -> Result<(), ArmorError> {
            Ok(())
        }

        fn inspect_tool_calls(&self, _job: &ArmorJob) -> Result<ArmorVerdict, ArmorError> {
            if let Some(cancel) = &self.cancel_on_inspect {
                cancel.store(true, Ordering::Release);
            }
            self.outcome
                .lock()
                .expect("armor outcome")
                .clone()
                .unwrap_or(Ok(ArmorVerdict::Allow))
        }

        fn inspect_tool_calls_cancellable(
            &self,
            job: &ArmorJob,
            _deadline: Instant,
            _cancel: &ArmorCancel,
        ) -> Result<ArmorVerdict, ArmorError> {
            self.inspect_tool_calls(job)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_sse_fixture(
        label: &str,
        ring: Arc<TokenRing>,
        cancel: Arc<AtomicBool>,
        armor: Arc<dyn ArmorGuard>,
        armor_decision: u32,
        idle_timeout: Duration,
        keepalive: Duration,
        use_engine_text: bool,
    ) -> (std::path::PathBuf, SseState) {
        let dir = std::env::temp_dir().join(format!(
            "hm-sse-a4-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("dir");
        let tok_path = dir.join("tok.json");
        std::fs::write(
            &tok_path,
            r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"<unk>":0,"hello":1,"world":2,"user":3,"assistant":4},"unk_token":"<unk>"}}"#,
        )
        .expect("tok");
        let tokenizer = Arc::new(HfTokenizer::from_file(&tok_path).expect("parse tok"));
        let keys = Arc::new(
            KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"),
        );
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let scheduler = Arc::new(Scheduler::new(
            keys,
            budget,
            Arc::new(crate::ffi::UnavailableBackend),
            crate::scheduler::SchedulerConfig {
                tokenizer_fingerprint: tokenizer.hash(),
                ..crate::scheduler::SchedulerConfig::default()
            },
        ));
        let request: ChatRequest = serde_json::from_str(
            r#"{"model":"deepseek-v4.1","stream":true,"messages":[{"role":"user","content":"hello"}],"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]}"#,
        )
        .expect("chat request");
        let plan = build_prompt(&tokenizer, &request, false).expect("prompt plan");
        let meta = ChunkMeta {
            id: "chatcmpl-test".to_owned(),
            created: 1,
            model: request.model.clone(),
            include_usage: false,
        };
        let sse = SseState::new(
            ring,
            meta,
            Instant::now(),
            false,
            false,
            armor_decision,
            armor,
            scheduler.fabric_gate_arc(),
            Duration::from_secs(2),
            7,
            plan.armor_authority,
            0,
            4,
            0,
            false,
            tokenizer,
            Arc::new(Metrics::new()),
            7,
            request.model.clone(),
            false,
            cancel,
            request,
            idle_timeout,
            keepalive,
            use_engine_text,
            None,
            RequestTimeline::new(None, "chatcmpl-test", monotonic_now_ns(), None),
            None,
        );
        (dir, sse)
    }

    async fn collect_sse_frames(sse: &mut SseState) -> Vec<String> {
        let mut frames = Vec::new();
        while let Some(Ok(bytes)) = sse.next_bytes().await {
            let text = String::from_utf8_lossy(&bytes);
            for part in text.split("\n\n") {
                if !part.is_empty() {
                    frames.push(part.to_owned());
                }
            }
        }
        frames
    }

    fn sse_slot(token_id: u32, index: u32) -> TokenSlot {
        TokenSlot {
            seq_id: 1,
            token_id,
            index,
            flags: 0,
        }
    }

    fn ok_batch_result(tokens: u64) -> crate::ffi::BatchResult {
        crate::ffi::BatchResult {
            output_text: String::new(),
            input_tokens: 4,
            output_tokens: tokens,
            cache_hit_tokens: 0,
            finish_reason: FinishReason::Stop,
        }
    }

    #[tokio::test]
    async fn sse_error_suppresses_role_queue_and_buffered_ring_tokens() {
        let cases = [
            (BackendError::KeyRevoked, 401u16, "authentication_error"),
            (BackendError::Unavailable, 503, "service_unavailable"),
            (BackendError::TimedOut, 504, "timeout"),
            (BackendError::Cancelled, 500, "server_error"),
            (
                BackendError::Rejected("secret-detail".to_owned()),
                500,
                "server_error",
            ),
        ];
        for (err, code, kind) in cases {
            let ring = TokenRing::with_text(true);
            let cancel = Arc::new(AtomicBool::new(false));
            assert!(ring.push_slot_with_text(sse_slot(1, 0), "SECRET_A"));
            assert!(ring.push_slot_with_text(sse_slot(2, 1), "SECRET_B"));
            ring.finish(Err(err));
            let (dir, mut sse) = make_sse_fixture(
                "err-suppress",
                ring.clone(),
                cancel,
                Arc::new(crate::ffi::UnavailableArmor),
                0,
                Duration::from_secs(5),
                Duration::from_secs(2),
                true,
            );
            let frames = collect_sse_frames(&mut sse).await;
            let _ = std::fs::remove_dir_all(&dir);
            assert_eq!(
                frames.len(),
                1,
                "code {code}: expected only error frame, got {frames:?}"
            );
            assert!(
                !frames[0].contains("SECRET_"),
                "leaked buffered token: {}",
                frames[0]
            );
            assert!(
                !frames[0].contains("secret-detail"),
                "leaked internal detail: {}",
                frames[0]
            );
            assert!(
                !frames[0].contains(r#""role":"assistant""#),
                "leaked role_chunk: {}",
                frames[0]
            );
            assert!(frames[0].contains(&format!(r#""code":{code}"#)));
            assert!(frames[0].contains(kind));
            assert!(!ring.has_pending());
        }
    }

    #[tokio::test]
    async fn sse_partially_flushed_prefix_preserved_while_unsent_ring_discarded() {
        let ring = TokenRing::with_text(true);
        let cancel = Arc::new(AtomicBool::new(false));
        let (dir, mut sse) = make_sse_fixture(
            "partial-flush",
            ring.clone(),
            cancel,
            Arc::new(crate::ffi::UnavailableArmor),
            0,
            Duration::from_secs(5),
            Duration::from_secs(2),
            true,
        );
        let p1 = sse.next_bytes().await.expect("role").expect("ok");
        assert!(String::from_utf8_lossy(&p1).contains(r#""role":"assistant""#));
        assert!(ring.push_slot_with_text(sse_slot(1, 0), "VISIBLE_PREFIX "));
        let p2 = sse.next_bytes().await.expect("prefix").expect("ok");
        assert!(String::from_utf8_lossy(&p2).contains("VISIBLE_PREFIX "));

        assert!(ring.push_slot_with_text(sse_slot(2, 1), "UNSENT_SECRET_1"));
        assert!(ring.push_slot_with_text(sse_slot(3, 2), "UNSENT_SECRET_2"));
        ring.finish(Err(BackendError::KeyRevoked));

        let rest = collect_sse_frames(&mut sse).await;
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            rest.len(),
            1,
            "expected only 401 after partial flush: {rest:?}"
        );
        assert!(rest[0].contains(r#""code":401"#));
        assert!(!rest[0].contains("UNSENT_SECRET_"));
        assert!(!ring.has_pending());
    }

    #[tokio::test]
    async fn sse_mid_batch_parser_error_clears_earlier_unsent_queue() {
        let ring = TokenRing::with_text(true);
        let cancel = Arc::new(AtomicBool::new(false));
        let (dir, mut sse) = make_sse_fixture(
            "mid-batch-parse",
            ring.clone(),
            cancel,
            Arc::new(crate::ffi::UnavailableArmor),
            0,
            Duration::from_secs(5),
            Duration::from_secs(2),
            true,
        );
        let _role = sse.next_bytes().await.expect("role").expect("ok");
        let dsml = crate::wire::DSML;
        assert!(ring.push_slot_with_text(sse_slot(1, 0), "UNSENT_GOOD_1 "));
        assert!(ring.push_slot_with_text(sse_slot(2, 1), "UNSENT_GOOD_2 "));
        assert!(ring.push_slot_with_text(
            sse_slot(3, 2),
            &format!("<{dsml} calls><{dsml} invoke name=\"\">")
        ));
        let rest = collect_sse_frames(&mut sse).await;
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            rest.len(),
            1,
            "unsent good tokens must not flush on parser error: {rest:?}"
        );
        assert!(rest[0].contains("malformed model output"));
        assert!(!rest[0].contains("UNSENT_GOOD_"));
    }

    #[tokio::test]
    async fn sse_backpressure_overflow_aborts_before_done_and_wakes_parked_consumer() {
        // Subcase A: 1024+1 full-ring overflow while done == false
        let ring = TokenRing::with_text(true);
        let cancel = Arc::new(AtomicBool::new(false));
        let sink = RingSink {
            ring: ring.clone(),
            seq_id: 1,
            timeline: None,
        };
        for i in 0..crate::ffi::TOKEN_RING_CAP as u32 {
            assert!(crate::ffi::TokenSink::emit(&sink, i, "T", i, 0));
        }
        assert!(!crate::ffi::TokenSink::emit(&sink, 1024, "T", 1024, 0));
        let (dir, mut sse) = make_sse_fixture(
            "ovf-before-done",
            ring.clone(),
            cancel.clone(),
            Arc::new(crate::ffi::UnavailableArmor),
            0,
            Duration::from_millis(100),
            Duration::from_millis(100),
            true,
        );
        let frames = collect_sse_frames(&mut sse).await;
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            frames.len(),
            1,
            "overflow must discard all 1024 slots + role: {frames:?}"
        );
        assert!(frames[0].contains("token stream backpressure overflow"));
        assert!(cancel.load(Ordering::Acquire));
        assert!(!ring.has_pending());

        // Subcase B: parked consumer wakes promptly on oversized-text push_slot_with_text overflow
        let ring2 = TokenRing::with_text(true);
        let cancel2 = Arc::new(AtomicBool::new(false));
        let (dir2, mut sse2) = make_sse_fixture(
            "ovf-wake",
            ring2.clone(),
            cancel2,
            Arc::new(crate::ffi::UnavailableArmor),
            0,
            Duration::from_secs(2),
            Duration::from_secs(2),
            true,
        );
        let _role = sse2.next_bytes().await.expect("role").expect("ok");
        let prod_ring = ring2.clone();
        let producer = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            let oversized = "X".repeat(crate::ffi::TOKEN_TEXT_CAP + 1);
            assert!(!prod_ring.push_slot_with_text(sse_slot(1, 0), &oversized));
        });
        let started = Instant::now();
        let rest = collect_sse_frames(&mut sse2).await;
        producer.await.expect("producer");
        let _ = std::fs::remove_dir_all(&dir2);
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "parked consumer must wake promptly on overflow instead of waiting for idle timeout"
        );
        assert_eq!(
            rest.len(),
            1,
            "expected single 500 overflow frame: {rest:?}"
        );
        assert!(rest[0].contains("token stream backpressure overflow"));

        // Subcase C: direct drain preserves 1024 slots while post-overflow push stays rejected
        let direct = TokenRing::new();
        for i in 0..=crate::ffi::TOKEN_RING_CAP as u32 {
            let _ = direct.push_slot(sse_slot(i, i));
        }
        let mut drained = Vec::new();
        assert_eq!(direct.drain(&mut drained), crate::ffi::TOKEN_RING_CAP);
        assert!(!direct.push_slot(sse_slot(9999, 9999)));
    }

    #[tokio::test]
    async fn sse_stale_completions_and_post_finish_emits_ignored() {
        let ring = TokenRing::with_text(true);
        assert!(ring.push_slot_with_text(sse_slot(1, 0), "REVOKED_SECRET"));
        ring.finish(Err(BackendError::KeyRevoked));
        // Stale Ok and stale Err(Unavailable) must both be ignored.
        ring.finish(Ok(ok_batch_result(1)));
        ring.finish(Err(BackendError::Unavailable));
        assert!(
            !ring.push_slot_with_text(sse_slot(2, 1), "STALE_POST_DONE"),
            "post-finish emits must be rejected"
        );
        let (dir, mut sse) = make_sse_fixture(
            "stale-finish",
            ring.clone(),
            Arc::new(AtomicBool::new(false)),
            Arc::new(crate::ffi::UnavailableArmor),
            0,
            Duration::from_secs(5),
            Duration::from_secs(2),
            true,
        );
        let frames = collect_sse_frames(&mut sse).await;
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            frames.len(),
            1,
            "first error must survive stale Ok: {frames:?}"
        );
        assert!(frames[0].contains(r#""code":401"#));

        // Stale finish after take_result() must not repopulate result.
        let ring2 = TokenRing::with_text(true);
        ring2.finish(Ok(ok_batch_result(1)));
        assert!(matches!(ring2.take_result(), Some(Ok(_))));
        ring2.finish(Err(BackendError::Unavailable));
        assert!(ring2.take_result().is_none());
        assert!(!ring2.has_error());
    }

    #[tokio::test]
    async fn sse_parked_wake_and_idle_timeout_ignore_stale_completion() {
        // Subcase A: parked consumer wakes on buffered token + KeyRevoked with 0 leaked data
        let ring = TokenRing::with_text(true);
        let cancel = Arc::new(AtomicBool::new(false));
        let (dir, mut sse) = make_sse_fixture(
            "parked-err",
            ring.clone(),
            cancel,
            Arc::new(crate::ffi::UnavailableArmor),
            0,
            Duration::from_secs(2),
            Duration::from_secs(2),
            true,
        );
        let _role = sse.next_bytes().await.expect("role").expect("ok");
        let prod_ring = ring.clone();
        let prod = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            assert!(prod_ring.push_slot_with_text(sse_slot(1, 0), "PARKED_SECRET"));
            prod_ring.finish(Err(BackendError::KeyRevoked));
        });
        let started = Instant::now();
        let rest = collect_sse_frames(&mut sse).await;
        prod.await.expect("prod");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(started.elapsed() < Duration::from_millis(500));
        assert_eq!(rest.len(), 1, "parked wake must emit only 401: {rest:?}");
        assert!(rest[0].contains(r#""code":401"#));
        assert!(!rest[0].contains("PARKED_SECRET"));

        // Subcase B: idle timeout finalizes stream and ignores delayed stale Ok completion
        let ring2 = TokenRing::with_text(true);
        let cancel2 = Arc::new(AtomicBool::new(false));
        let (dir2, mut sse2) = make_sse_fixture(
            "idle-stale-ok",
            ring2.clone(),
            cancel2.clone(),
            Arc::new(crate::ffi::UnavailableArmor),
            0,
            Duration::from_millis(15),
            Duration::from_millis(15),
            true,
        );
        let _role = sse2.next_bytes().await.expect("role").expect("ok");
        let timeout_chunk = sse2.next_bytes().await.expect("timeout frame").expect("ok");
        let timeout_text = String::from_utf8_lossy(&timeout_chunk);
        assert!(timeout_text.contains(r#""code":504"#));
        assert!(cancel2.load(Ordering::Acquire));
        let _ = ring2.push_slot_with_text(sse_slot(1, 0), "LATE_STALE");
        ring2.finish(Ok(ok_batch_result(1)));
        assert!(sse2.next_bytes().await.is_none());
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[tokio::test]
    async fn sse_armor_error_and_cancel_during_armor_clear_unsent_tail_and_tool_calls() {
        let dsml = crate::wire::DSML;
        let tool_block = format!(
            "<{dsml} calls><{dsml} invoke name=\"read\"><{dsml} parameter name=\"path\" string=\"true\">a.rs</{dsml} parameter></{dsml} invoke></{dsml} calls>\n\n"
        );

        // Subcase A: Armor SoftDeny (403) after prefix already flushed + held-back "\n\n" in OutputParser
        let ring = TokenRing::with_text(true);
        let cancel = Arc::new(AtomicBool::new(false));
        let armor = Arc::new(StubArmor {
            outcome: Mutex::new(Some(Ok(ArmorVerdict::SoftDeny("blocked".to_owned())))),
            cancel_on_inspect: None,
        });
        let (dir, mut sse) = make_sse_fixture(
            "armor-deny",
            ring.clone(),
            cancel,
            armor,
            2,
            Duration::from_secs(5),
            Duration::from_secs(2),
            true,
        );
        let _role = sse.next_bytes().await.expect("role").expect("ok");
        assert!(ring.push_slot_with_text(sse_slot(1, 0), "FLUSHED_PREFIX "));
        let p2 = sse.next_bytes().await.expect("prefix").expect("ok");
        assert!(String::from_utf8_lossy(&p2).contains("FLUSHED_PREFIX "));
        assert!(ring.push_slot_with_text(sse_slot(2, 1), &tool_block));
        ring.finish(Ok(ok_batch_result(2)));
        let rest = collect_sse_frames(&mut sse).await;
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            rest.len(),
            1,
            "unsent trailing newlines + tool calls must be cleared: {rest:?}"
        );
        assert!(rest[0].contains(r#""code":403"#));
        assert!(rest[0].contains("armor_denied"));
        assert!(!rest[0].contains("tool_calls"));

        // Subcase B: cancel fires during Armor while Armor itself returns Allow
        let ring2 = TokenRing::with_text(true);
        let cancel2 = Arc::new(AtomicBool::new(false));
        let armor2 = Arc::new(StubArmor {
            outcome: Mutex::new(Some(Ok(ArmorVerdict::Allow))),
            cancel_on_inspect: Some(cancel2.clone()),
        });
        let (dir2, mut sse2) = make_sse_fixture(
            "armor-cancel",
            ring2.clone(),
            cancel2,
            armor2,
            2,
            Duration::from_secs(5),
            Duration::from_secs(2),
            true,
        );
        let _role = sse2.next_bytes().await.expect("role").expect("ok");
        assert!(ring2.push_slot_with_text(sse_slot(1, 0), &tool_block));
        ring2.finish(Ok(ok_batch_result(1)));
        let rest2 = collect_sse_frames(&mut sse2).await;
        let _ = std::fs::remove_dir_all(&dir2);
        assert_eq!(
            rest2.len(),
            1,
            "cancel during Armor must suppress tool calls and [DONE]: {rest2:?}"
        );
        assert!(rest2[0].contains("model request cancelled"));
        assert!(!rest2[0].contains("tool_calls"));
    }

    #[tokio::test]
    async fn sse_poisoned_result_mutex_fails_closed_without_leaking_tokens() {
        let ring = TokenRing::with_text(true);
        let target = ring.clone();
        let _ = std::thread::spawn(move || {
            let _guard = target.result.lock().expect("lock");
            panic!("poison ring result");
        })
        .join();
        assert!(ring.result.is_poisoned());
        assert!(ring.push_slot_with_text(sse_slot(1, 0), "POISON_SECRET"));
        ring.finish(Ok(ok_batch_result(1)));
        let (dir, mut sse) = make_sse_fixture(
            "poison-ring",
            ring,
            Arc::new(AtomicBool::new(false)),
            Arc::new(crate::ffi::UnavailableArmor),
            0,
            Duration::from_secs(5),
            Duration::from_secs(2),
            true,
        );
        let frames = collect_sse_frames(&mut sse).await;
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            frames.len(),
            1,
            "poisoned result must not leak tokens: {frames:?}"
        );
        assert!(frames[0].contains("model backend produced no result"));
        assert!(!frames[0].contains("POISON_SECRET"));
    }

    struct DropProbeBackend {
        dropped: Arc<AtomicBool>,
        drop_delay: Duration,
        shutdown_signaled: Arc<AtomicBool>,
        drop_done: Arc<(Mutex<bool>, std::sync::Condvar)>,
        held_completion: Option<Arc<Mutex<Option<crate::ffi::BackendCompletionFn>>>>,
    }

    impl Drop for DropProbeBackend {
        fn drop(&mut self) {
            if !self.drop_delay.is_zero() {
                std::thread::sleep(self.drop_delay);
            }
            self.dropped.store(true, Ordering::Release);
            let (mu, cv) = self.drop_done.as_ref();
            let mut done = mu.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            *done = true;
            cv.notify_all();
        }
    }

    impl crate::ffi::Backend for DropProbeBackend {
        fn begin_shutdown(&self) {
            self.shutdown_signaled.store(true, Ordering::Release);
        }

        fn drop_signal(&self) -> Option<Arc<(Mutex<bool>, std::sync::Condvar)>> {
            Some(Arc::clone(&self.drop_done))
        }

        fn submit_batch(
            &self,
            _ticket: &crate::ffi::DispatchTicket,
            _request: &crate::ffi::BatchRequest,
            _sink: &dyn crate::ffi::TokenSink,
        ) -> Result<crate::ffi::BatchResult, BackendError> {
            Ok(ok_batch_result(1))
        }

        fn submit_async(
            self: Arc<Self>,
            _ticket: crate::ffi::DispatchTicket,
            _request: Arc<crate::ffi::BatchRequest>,
            _sink: Arc<dyn crate::ffi::TokenSink>,
            _lease: Option<Arc<crate::scheduler::AdmissionLease>>,
            completion: crate::ffi::BackendCompletionFn,
        ) -> Result<(), BackendError> {
            if let Some(slot) = &self.held_completion {
                *slot.lock().expect("held lock") = Some(completion);
            } else {
                completion(crate::ffi::BackendCompletion {
                    result: Ok(ok_batch_result(1)),
                    parked: false,
                });
            }
            Ok(())
        }
    }

    fn make_shutdown_test_state(
        label: &str,
        backend: Arc<dyn crate::ffi::Backend>,
        backend_timeout: Duration,
    ) -> (std::path::PathBuf, String, AppState) {
        let dir = std::env::temp_dir().join(format!(
            "hm-shutdown-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("dir");
        let tok_path = dir.join("tok.json");
        std::fs::write(
            &tok_path,
            r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"<unk>":0,"hello":1,"world":2,"user":3,"assistant":4},"unk_token":"<unk>"}}"#,
        )
        .expect("tok");
        let tokenizer = Arc::new(HfTokenizer::from_file(&tok_path).expect("parse tok"));
        let keys = Arc::new(
            KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"),
        );
        let user_key = keys.add_key(Some(7), false, false).expect("user key");
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::with_user_quota(
            budget.clone(),
            16 * 1024 * 1024,
        )));
        let coalescer = Arc::new(PrefixCoalescer::new());
        let scheduler = Arc::new(Scheduler::new(
            keys.clone(),
            budget,
            backend,
            crate::scheduler::SchedulerConfig {
                tokenizer_fingerprint: tokenizer.hash(),
                ..crate::scheduler::SchedulerConfig::default()
            },
        ));
        let config = AppConfig {
            backend_timeout,
            served_model: "halomesh-test".to_owned(),
            ..AppConfig::default()
        };
        let publisher =
            crate::checkpoint_publish::CheckpointPublisher::new(cache.clone(), keys.clone(), 64)
                .expect("publisher");
        let state = AppState {
            keys,
            cache,
            publisher,
            coalescer,
            scheduler,
            armor: Arc::new(crate::ffi::UnavailableArmor),
            audio: Arc::new(crate::ffi::UnavailableAudio),
            metrics: Arc::new(Metrics::new()),
            tokenizer,
            config,
        };
        (dir, user_key.raw_key, state)
    }

    #[test]
    fn shutdown_drains_keepalive_and_drops_backend_before_exit() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dropped = Arc::new(AtomicBool::new(false));
        let backend: Arc<dyn crate::ffi::Backend> = Arc::new(DropProbeBackend {
            dropped: dropped.clone(),
            drop_delay: Duration::ZERO,
            shutdown_signaled: Arc::new(AtomicBool::new(false)),
            drop_done: Arc::new((Mutex::new(false), std::sync::Condvar::new())),
            held_completion: None,
        });
        let backend_owner = Arc::clone(&backend);
        let backend_weak = Arc::downgrade(&backend);
        let (dir, _secret, state) =
            make_shutdown_test_state("keepalive", backend, Duration::from_secs(2));
        let app = build_router(state);

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("rt");

        let client_guard = rt.block_on(async move {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let addr = listener.local_addr().expect("addr");
            let (tx, rx) = tokio::sync::oneshot::channel::<()>();
            let server = tokio::spawn(async move {
                axum::serve(listener, app)
                    .with_graceful_shutdown(async move {
                        let _ = rx.await;
                    })
                    .await
                    .expect("serve");
            });

            let mut client = tokio::net::TcpStream::connect(addr).await.expect("connect");
            client
                .write_all(
                    b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n",
                )
                .await
                .expect("write");
            let mut buf = [0u8; 256];
            let n = client.read(&mut buf).await.expect("read");
            let resp = std::str::from_utf8(&buf[..n]).expect("utf8");
            assert!(
                resp.starts_with("HTTP/1.1 200"),
                "unexpected health: {resp}"
            );

            // Trigger graceful shutdown while the HTTP/1.1 keep-alive socket stays open.
            tx.send(()).expect("signal");
            server.await.expect("server join");
            client
        });

        backend_owner.begin_shutdown();
        rt.shutdown_timeout(Duration::from_secs(2));
        drop(backend_owner);
        drop(client_guard);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            dropped.load(Ordering::Acquire),
            "Backend::drop must finish synchronously before process exit"
        );
        assert_eq!(backend_weak.strong_count(), 0);
    }

    #[test]
    fn timed_out_request_does_not_pin_backend_in_completion_callback() {
        let dropped = Arc::new(AtomicBool::new(false));
        let held = Arc::new(Mutex::new(None));
        let backend: Arc<dyn crate::ffi::Backend> = Arc::new(DropProbeBackend {
            dropped: dropped.clone(),
            drop_delay: Duration::ZERO,
            shutdown_signaled: Arc::new(AtomicBool::new(false)),
            drop_done: Arc::new((Mutex::new(false), std::sync::Condvar::new())),
            held_completion: Some(held.clone()),
        });
        let backend_owner = Arc::clone(&backend);
        let backend_weak = Arc::downgrade(&backend);
        let (dir, raw_key, state) =
            make_shutdown_test_state("timeout-pin", backend, Duration::from_millis(50));
        let app = build_router(state);

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("rt");

        rt.block_on(async move {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let addr = listener.local_addr().expect("addr");
            let (tx, rx) = tokio::sync::oneshot::channel::<()>();
            let server = tokio::spawn(async move {
                axum::serve(listener, app)
                    .with_graceful_shutdown(async move {
                        let _ = rx.await;
                    })
                    .await
                    .expect("serve");
            });

            let bearer = format!("Bearer {raw_key}");
            let status = test_http(
                addr,
                "POST",
                "/v1/chat/completions",
                &bearer,
                r#"{"model":"halomesh-test","stream":false,"max_tokens":4,"messages":[{"role":"user","content":"hello"}]}"#,
            )
            .await;
            assert_eq!(status, 504);
            tx.send(()).expect("signal");
            server.await.expect("server join");
        });

        assert!(
            held.lock().expect("held").is_some(),
            "expected queued completion callback to remain outstanding after timeout"
        );

        backend_owner.begin_shutdown();
        rt.shutdown_timeout(Duration::from_secs(2));
        drop(backend_owner);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            dropped.load(Ordering::Acquire),
            "outstanding on_complete callback must not pin Backend"
        );
        assert_eq!(backend_weak.strong_count(), 0);
        drop(held);
    }

    #[test]
    fn drop_signal_waits_for_slow_destroy_after_strong_count_reaches_zero() {
        let dropped = Arc::new(AtomicBool::new(false));
        let shutdown_signaled = Arc::new(AtomicBool::new(false));
        let backend: Arc<dyn crate::ffi::Backend> = Arc::new(DropProbeBackend {
            dropped: dropped.clone(),
            drop_delay: Duration::from_millis(80),
            shutdown_signaled: shutdown_signaled.clone(),
            drop_done: Arc::new((Mutex::new(false), std::sync::Condvar::new())),
            held_completion: None,
        });
        let done_signal = backend.drop_signal().expect("drop signal");
        let backend_weak = Arc::downgrade(&backend);
        let detached = Arc::clone(&backend);
        let waiter = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            drop(detached);
        });
        backend.begin_shutdown();
        assert!(shutdown_signaled.load(Ordering::Acquire));
        drop(backend);

        // Strong count reaches 0 before slow Drop completes; condvar wait must
        // stay blocked until Drop::drop actually finishes.
        let (mu, cv) = done_signal.as_ref();
        let guard = mu.lock().expect("lock");
        let (guard, timeout) = cv
            .wait_timeout_while(guard, Duration::from_secs(2), |finished| !*finished)
            .expect("wait");
        assert!(!timeout.timed_out());
        assert!(*guard);
        assert!(
            dropped.load(Ordering::Acquire),
            "drop_signal must not release before Backend::drop finishes"
        );
        assert_eq!(backend_weak.strong_count(), 0);
        let _ = waiter.join();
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
