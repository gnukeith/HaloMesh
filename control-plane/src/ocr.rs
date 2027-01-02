//! Native CPU OCR route contract: `POST /v1/ocr/parse` and `POST /v1/ocr/crop`.
//!
//! The Rust control plane owns authentication, bounded request parsing,
//! per-owner scoping, scheduling quotas, singleflight coalescing, lease
//! revocation, and scrubbing. The OCR engine is a small synchronous seam
//! (`OcrEngine`) that must run on CPU with the native F32 layout model and the
//! native BF16 recognition model, and must support owner-scoped purge.
//!
//! Fail-closed rules:
//! - No configured engine, an unavailable engine, a non-CPU execution mode,
//!   a non-F32 layout, a non-BF16 recognizer, non-native weights, a missing
//!   purge capability, or a model mismatch returns `503 service_unavailable`.
//! - Any failed purge acknowledgement latches the service unavailable and the
//!   admin route returns HTTP 500; retained scopes are never silently dropped.
//! - Request, image, output text, and output token buffers are scrubbed on
//!   every exit path (success, error, timeout, cancellation, purge, drop).

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fmt;
use std::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use base64::Engine as _;
use futures_util::StreamExt;
use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::oneshot;

use crate::keys::{AuthContext, KeyStore};

const MAX_MODEL_NAME_LEN: usize = 128;
const SCOPE_DOMAIN: &[u8] = b"hm-ocr-scope-v1";
const REQUEST_DOMAIN: &[u8] = b"hm-ocr-request-v1";

/// Native compute backend required by the HaloMesh OCR contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum OcrExecution {
    Cpu,
    Gpu,
    Npu,
}

/// Weight precision reported by the engine. Only `F32` layout + `Bf16`
/// recognizer are accepted; the other variants exist so a misconfigured or
/// silently downcast engine is rejected explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum OcrPrecision {
    F32,
    Bf16,
    Fp16,
    Fp8,
    Int8,
}

/// OCR task prompt selector (exact prompt text is in `OcrTask::prompt_text`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OcrTask {
    Ocr,
    Table,
    Formula,
    Chart,
    Spotting,
    Seal,
}

impl OcrTask {
    pub const ALL: [OcrTask; 6] = [
        OcrTask::Ocr,
        OcrTask::Table,
        OcrTask::Formula,
        OcrTask::Chart,
        OcrTask::Spotting,
        OcrTask::Seal,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ocr => "ocr",
            Self::Table => "table",
            Self::Formula => "formula",
            Self::Chart => "chart",
            Self::Spotting => "spotting",
            Self::Seal => "seal",
        }
    }

    /// Exact task suffix from the pinned chat template (`{task}\nAssistant:\n`).
    pub fn prompt_text(self) -> &'static str {
        match self {
            Self::Ocr => "OCR:",
            Self::Table => "Table Recognition:",
            Self::Formula => "Formula Recognition:",
            Self::Chart => "Chart Recognition:",
            Self::Spotting => "Spotting:",
            Self::Seal => "Seal Recognition:",
        }
    }

    fn digest_byte(self) -> u8 {
        match self {
            Self::Ocr => 0,
            Self::Table => 1,
            Self::Formula => 2,
            Self::Chart => 3,
            Self::Spotting => 4,
            Self::Seal => 5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OcrImageFormat {
    Png,
    Jpeg,
}

impl OcrImageFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpeg",
        }
    }

    fn digest_byte(self) -> u8 {
        match self {
            Self::Png => 1,
            Self::Jpeg => 2,
        }
    }
}

/// Bounded service limits. Every field is validated by `OcrService::new`.
#[derive(Debug, Clone)]
pub struct OcrLimits {
    pub max_body_bytes: usize,
    pub max_image_bytes: usize,
    pub max_source_pixels: u64,
    pub max_dimension: u32,
    /// Reject when `max(width, height) >= min(width, height) * ratio`.
    pub max_aspect_ratio_exclusive: u32,
    pub default_max_new_tokens: u32,
    pub max_new_tokens: u32,
    pub max_regions: usize,
    pub max_output_bytes: usize,
    pub max_total_output_tokens: usize,
    pub max_workers: usize,
    pub max_owner_running: usize,
    pub max_owner_in_flight: usize,
    pub max_global_in_flight: usize,
    pub request_timeout: Duration,
}

impl Default for OcrLimits {
    fn default() -> Self {
        Self {
            max_body_bytes: 12 * 1024 * 1024,
            max_image_bytes: 8 * 1024 * 1024,
            max_source_pixels: 40_000_000,
            max_dimension: 16_384,
            max_aspect_ratio_exclusive: 200,
            default_max_new_tokens: 512,
            max_new_tokens: 4_096,
            max_regions: 1_024,
            max_output_bytes: 2 * 1024 * 1024,
            max_total_output_tokens: 16_384,
            max_workers: 1,
            max_owner_running: 1,
            max_owner_in_flight: 4,
            max_global_in_flight: 32,
            request_timeout: Duration::from_secs(120),
        }
    }
}

impl OcrLimits {
    fn validate(&self) -> Result<(), OcrConfigError> {
        let checks = [
            (self.max_body_bytes >= 1, "max_body_bytes must be positive"),
            (
                self.max_image_bytes >= 1,
                "max_image_bytes must be positive",
            ),
            (
                self.max_source_pixels >= 1,
                "max_source_pixels must be positive",
            ),
            (self.max_dimension >= 1, "max_dimension must be positive"),
            (
                self.max_aspect_ratio_exclusive >= 2,
                "max_aspect_ratio_exclusive must be at least 2",
            ),
            (
                self.default_max_new_tokens >= 1
                    && self.default_max_new_tokens <= self.max_new_tokens,
                "default_max_new_tokens must be in 1..=max_new_tokens",
            ),
            (self.max_new_tokens >= 1, "max_new_tokens must be positive"),
            (self.max_regions >= 1, "max_regions must be positive"),
            (
                self.max_output_bytes >= 1,
                "max_output_bytes must be positive",
            ),
            (
                self.max_total_output_tokens >= 1,
                "max_total_output_tokens must be positive",
            ),
            (self.max_workers >= 1, "max_workers must be positive"),
            (
                self.max_owner_running >= 1,
                "max_owner_running must be positive",
            ),
            (
                self.max_owner_in_flight >= self.max_owner_running,
                "max_owner_in_flight must be at least max_owner_running",
            ),
            (
                self.max_global_in_flight >= self.max_workers,
                "max_global_in_flight must be at least max_workers",
            ),
            (
                self.request_timeout > Duration::ZERO,
                "request_timeout must be positive",
            ),
        ];
        for (ok, message) in checks {
            if !ok {
                return Err(OcrConfigError::InvalidLimits(message));
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub enum OcrConfigError {
    InvalidModel,
    InvalidLimits(&'static str),
    WorkerSpawn(String),
}

impl fmt::Display for OcrConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidModel => write!(
                f,
                "OCR model name must be 1 to 128 printable ASCII characters"
            ),
            Self::InvalidLimits(msg) => write!(f, "invalid OCR limits: {msg}"),
            Self::WorkerSpawn(msg) => write!(f, "failed to spawn OCR worker: {msg}"),
        }
    }
}

impl std::error::Error for OcrConfigError {}

/// Engine capabilities. The service refuses to route unless this reports the
/// exact native CPU contract and purge support.
#[derive(Debug, Clone)]
pub struct OcrCapabilities {
    pub available: bool,
    pub model: String,
    pub execution: OcrExecution,
    pub layout_precision: OcrPrecision,
    pub recognition_precision: OcrPrecision,
    pub native_weights: bool,
    pub purge_supported: bool,
    /// True only when a native F32 PP-DocLayoutV4 provider is attached. Page
    /// parse requests fail closed when this is false.
    pub layout_attached: bool,
    pub tasks: Vec<OcrTask>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OcrEngineError {
    Unavailable,
    Cancelled,
    Failed,
    /// Layout provider missing or failed for a page parse request. Never
    /// silently downgraded to crop recognition.
    LayoutUnavailable,
    InvalidRequest,
}

/// Per-call context passed to the engine. Engines must poll `cancel` and
/// `deadline` inside long-running work and return `Cancelled` promptly.
#[derive(Clone, Copy)]
pub struct OcrCall<'a> {
    pub owner: u32,
    pub scope_hash: u64,
    pub request_id: u64,
    pub cancel: &'a AtomicBool,
    pub deadline: Instant,
}

#[derive(Clone, Copy)]
pub struct OcrImage<'a> {
    pub bytes: &'a [u8],
    pub format: OcrImageFormat,
    pub width: u32,
    pub height: u32,
}

pub struct OcrParseRequest<'a> {
    pub model: &'a str,
    pub task: OcrTask,
    pub image: OcrImage<'a>,
    pub max_new_tokens: u32,
}

pub struct OcrCropRequest<'a> {
    pub model: &'a str,
    pub task: OcrTask,
    pub image: OcrImage<'a>,
    pub max_new_tokens: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct OcrUsage {
    pub input_tokens: u64,
    pub visual_tokens: u64,
    pub output_tokens: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OcrEngineRegion {
    pub reading_order: u32,
    pub class_id: u32,
    pub suggested_task: OcrTask,
    pub score: f32,
    pub bbox_xyxy: [f32; 4],
    pub quad_xy: [f32; 8],
    pub is_rectified: bool,
    pub text: String,
    pub token_ids: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OcrEnginePage {
    pub regions: Vec<OcrEngineRegion>,
    pub markdown: String,
    pub usage: OcrUsage,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OcrEngineCrop {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub usage: OcrUsage,
}

/// Purge acknowledgement. `scopes` must cover exactly the requested scope set
/// and `scrubbed` must be true before the control plane acknowledges a revoke.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcrPurgeAck {
    pub owner: u32,
    pub scopes: Vec<u64>,
    pub scrubbed: bool,
}

/// Small synchronous engine seam. The Neon C API maps directly to these
/// methods; Rust owns all memory lifetimes and every buffer passed in or out.
pub trait OcrEngine: Send + Sync {
    fn capabilities(&self) -> OcrCapabilities;

    fn parse_page(
        &self,
        call: &OcrCall<'_>,
        request: &OcrParseRequest<'_>,
    ) -> Result<OcrEnginePage, OcrEngineError>;

    fn recognize_crop(
        &self,
        call: &OcrCall<'_>,
        request: &OcrCropRequest<'_>,
    ) -> Result<OcrEngineCrop, OcrEngineError>;

    /// Synchronously zero-scrub and release all engine-side artifacts for the
    /// owner and exact scope set. Must not return success unless complete.
    fn purge_owner(&self, owner: u32, scopes: &[u64]) -> Result<OcrPurgeAck, OcrEngineError>;
}

#[derive(Debug)]
pub enum OcrPurgeError {
    Unavailable,
    Busy,
    Failed,
}

impl fmt::Display for OcrPurgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable => write!(f, "OCR service is unavailable"),
            Self::Busy => write!(f, "OCR purge is already in progress"),
            Self::Failed => write!(f, "OCR purge failed; service is latched unavailable"),
        }
    }
}

impl std::error::Error for OcrPurgeError {}

// ---------------------------------------------------------------------------
// Scrubbing primitives and metrics
// ---------------------------------------------------------------------------

fn scrub_bytes(bytes: &mut [u8]) {
    for byte in bytes.iter_mut() {
        // SAFETY: `byte` is a valid, uniquely borrowed mutable reference.
        unsafe { std::ptr::write_volatile(byte, 0) };
    }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
}

fn scrub_u32s(values: &mut [u32]) {
    for value in values.iter_mut() {
        // SAFETY: `value` is a valid, uniquely borrowed mutable reference.
        unsafe { std::ptr::write_volatile(value, 0) };
    }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
}

#[derive(Debug, Default)]
struct ScrubTracker {
    live: AtomicI64,
    scrubbed: AtomicU64,
}

impl ScrubTracker {
    fn allocated(&self, bytes: usize) {
        if bytes > 0 {
            self.live.fetch_add(bytes as i64, Ordering::Relaxed);
        }
    }

    fn freed(&self, bytes: usize) {
        if bytes > 0 {
            self.live.fetch_sub(bytes as i64, Ordering::Relaxed);
            self.scrubbed.fetch_add(bytes as u64, Ordering::Relaxed);
        }
    }
}

#[derive(Default)]
pub struct SecretBytes {
    bytes: Vec<u8>,
    tracker: Option<Arc<ScrubTracker>>,
}

impl SecretBytes {
    fn from_vec(bytes: Vec<u8>, tracker: Option<Arc<ScrubTracker>>) -> Self {
        if let Some(tracker) = &tracker {
            tracker.allocated(bytes.len());
        }
        Self { bytes, tracker }
    }

    fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    fn len(&self) -> usize {
        self.bytes.len()
    }
}

impl fmt::Debug for SecretBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecretBytes")
            .field("len", &self.bytes.len())
            .finish()
    }
}

impl Drop for SecretBytes {
    fn drop(&mut self) {
        let len = self.bytes.len();
        scrub_bytes(&mut self.bytes);
        if let Some(tracker) = &self.tracker {
            tracker.freed(len);
        }
    }
}

#[derive(Default)]
pub struct SecretString {
    bytes: Vec<u8>,
    tracker: Option<Arc<ScrubTracker>>,
}

impl SecretString {
    fn new(value: String, tracker: Option<Arc<ScrubTracker>>) -> Self {
        let bytes = value.into_bytes();
        if let Some(tracker) = &tracker {
            tracker.allocated(bytes.len());
        }
        Self { bytes, tracker }
    }

    fn as_str(&self) -> &str {
        // Invariant: constructed only from valid UTF-8 `String` values and
        // zeroing only happens in `Drop`.
        std::str::from_utf8(&self.bytes).unwrap_or("")
    }
}

impl fmt::Debug for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecretString")
            .field("len", &self.bytes.len())
            .finish()
    }
}

impl Drop for SecretString {
    fn drop(&mut self) {
        let len = self.bytes.len();
        scrub_bytes(&mut self.bytes);
        if let Some(tracker) = &self.tracker {
            tracker.freed(len);
        }
    }
}

impl<'de> Deserialize<'de> for SecretString {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Ok(Self::new(value, None))
    }
}

struct SecretTokens {
    tokens: Vec<u32>,
    tracker: Option<Arc<ScrubTracker>>,
}

impl SecretTokens {
    fn new(tokens: Vec<u32>, tracker: Option<Arc<ScrubTracker>>) -> Self {
        if let Some(tracker) = &tracker {
            tracker.allocated(tokens.len().saturating_mul(4));
        }
        Self { tokens, tracker }
    }

    fn as_slice(&self) -> &[u32] {
        &self.tokens
    }

    fn len(&self) -> usize {
        self.tokens.len()
    }
}

impl fmt::Debug for SecretTokens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecretTokens")
            .field("len", &self.tokens.len())
            .finish()
    }
}

impl Drop for SecretTokens {
    fn drop(&mut self) {
        let bytes = self.tokens.len().saturating_mul(4);
        scrub_u32s(&mut self.tokens);
        if let Some(tracker) = &self.tracker {
            tracker.freed(bytes);
        }
    }
}

#[derive(Debug, Default)]
struct StatsAtomics {
    submitted: AtomicU64,
    singleflight_hits: AtomicU64,
    engine_calls: AtomicU64,
    timeouts: AtomicU64,
    purges: AtomicU64,
    purge_failures: AtomicU64,
    rejected: AtomicU64,
}

/// Observable counters used for operational health and tests.
#[derive(Debug, Clone, Serialize)]
pub struct OcrStatsSnapshot {
    pub submitted: u64,
    pub singleflight_hits: u64,
    pub engine_calls: u64,
    pub timeouts: u64,
    pub purges: u64,
    pub purge_failures: u64,
    pub rejected: u64,
    pub scrubbed_bytes: u64,
    pub live_secret_bytes: u64,
    pub queued: usize,
    pub running: usize,
    pub broken: bool,
    pub shutdown: bool,
}

// ---------------------------------------------------------------------------
// Service state
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OcrRouteKind {
    Parse,
    Crop,
}

impl OcrRouteKind {
    fn digest_byte(self) -> u8 {
        match self {
            Self::Parse => 1,
            Self::Crop => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OcrJobError {
    Unauthorized,
    Timeout,
    Unavailable,
    LayoutUnavailable,
    InvalidRequest,
    Internal,
}

struct SecretImageInput {
    bytes: SecretBytes,
    format: OcrImageFormat,
    width: u32,
    height: u32,
}

struct Job {
    id: u64,
    owner: u32,
    scope_hash: u64,
    epoch: u64,
    auth: AuthContext,
    route: OcrRouteKind,
    task: OcrTask,
    max_new_tokens: u32,
    digest: [u8; 32],
    deadline: Instant,
    cancel: Arc<AtomicBool>,
    input: Mutex<Option<SecretImageInput>>,
    outcome: Mutex<Option<Result<Arc<OcrOutput>, OcrJobError>>>,
    waiters: Mutex<Vec<oneshot::Sender<()>>>,
}

enum OcrOutput {
    Parse(OcrPageOwned),
    Crop(OcrCropOwned),
}

struct OcrPageOwned {
    regions: Vec<OcrRegionOwned>,
    markdown: SecretString,
    usage: OcrUsage,
}

struct OcrRegionOwned {
    reading_order: u32,
    class_id: u32,
    suggested_task: OcrTask,
    score: f32,
    bbox_xyxy: [f32; 4],
    quad_xy: [f32; 8],
    is_rectified: bool,
    text: SecretString,
    token_ids: SecretTokens,
}

struct OcrCropOwned {
    text: SecretString,
    token_ids: SecretTokens,
    usage: OcrUsage,
}

#[derive(Default)]
struct OwnerState {
    epoch: u64,
    revoking: bool,
    scopes: HashSet<u64>,
    inflight: usize,
    queued: usize,
    running: usize,
}

struct ServiceState {
    shutdown: bool,
    broken: Option<&'static str>,
    next_job_id: u64,
    jobs: HashMap<u64, Arc<Job>>,
    queued_by_owner: HashMap<u32, VecDeque<u64>>,
    rr_owners: VecDeque<u32>,
    flights: HashMap<[u8; 32], u64>,
    owners: HashMap<u32, OwnerState>,
    global_in_flight: usize,
}

struct Inner {
    keys: Arc<KeyStore>,
    model: String,
    tokenizer_fingerprint: [u8; 32],
    limits: OcrLimits,
    engine: Arc<dyn OcrEngine>,
    tracker: Arc<ScrubTracker>,
    stats: StatsAtomics,
    state: Mutex<ServiceState>,
    cv: Condvar,
    purge_mu: Mutex<()>,
}

impl Inner {
    fn lock_state(&self) -> MutexGuard<'_, ServiceState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn capability_ok(&self, caps: &OcrCapabilities) -> bool {
        caps.available
            && caps.execution == OcrExecution::Cpu
            && caps.layout_precision == OcrPrecision::F32
            && caps.recognition_precision == OcrPrecision::Bf16
            && caps.native_weights
            && caps.purge_supported
            && caps.model == self.model
    }

    fn preflight(
        &self,
        task: Option<OcrTask>,
        require_layout: bool,
    ) -> Result<OcrCapabilities, OcrSubmitError> {
        {
            let state = self.lock_state();
            if state.shutdown || state.broken.is_some() {
                return Err(OcrSubmitError::Unavailable);
            }
        }
        let caps = self.engine.capabilities();
        if !self.capability_ok(&caps) {
            return Err(OcrSubmitError::Unavailable);
        }
        if require_layout && !caps.layout_attached {
            return Err(OcrSubmitError::LayoutUnavailable);
        }
        if let Some(task) = task
            && !caps.tasks.contains(&task)
        {
            return Err(OcrSubmitError::UnsupportedTask);
        }
        Ok(caps)
    }

    fn publish_block_reason(&self, job: &Job) -> Option<OcrJobError> {
        let state = self.lock_state();
        if state.broken.is_some() || state.shutdown {
            return Some(OcrJobError::Unavailable);
        }
        let Some(owner) = state.owners.get(&job.owner) else {
            return Some(OcrJobError::Unauthorized);
        };
        if owner.revoking || owner.epoch != job.epoch {
            return Some(OcrJobError::Unauthorized);
        }
        if !self.keys.dispatch_gate(&job.auth, job.owner) {
            return Some(OcrJobError::Unauthorized);
        }
        None
    }

    fn latch_broken(&self, reason: &'static str) {
        let mut state = self.lock_state();
        if state.broken.is_none() {
            state.broken = Some(reason);
        }
        self.cv.notify_all();
    }

    fn admit_page_output(
        &self,
        max_new_tokens: u32,
        output: OcrEnginePage,
    ) -> Result<OcrOutput, OcrJobError> {
        let tracker = Some(self.tracker.clone());
        let limits = &self.limits;
        if output.regions.len() > limits.max_regions {
            return Err(OcrJobError::Internal);
        }
        let markdown = SecretString::new(output.markdown, tracker.clone());
        let mut regions = Vec::with_capacity(output.regions.len());
        let mut total_tokens = 0usize;
        let mut total_bytes = markdown.as_str().len();
        let mut orders = HashSet::with_capacity(output.regions.len());
        for region in output.regions {
            let text = SecretString::new(region.text, tracker.clone());
            let token_ids = SecretTokens::new(region.token_ids, tracker.clone());
            if region.class_id > 24
                || !orders.insert(region.reading_order)
                || !region.bbox_xyxy.iter().all(|value| value.is_finite())
                || region.bbox_xyxy[0] > region.bbox_xyxy[2]
                || region.bbox_xyxy[1] > region.bbox_xyxy[3]
                || !region.quad_xy.iter().all(|value| value.is_finite())
                || !region.score.is_finite()
                || !(0.0..=1.0).contains(&region.score)
            {
                return Err(OcrJobError::Internal);
            }
            total_tokens = total_tokens.saturating_add(token_ids.len());
            total_bytes = total_bytes.saturating_add(text.as_str().len());
            if total_tokens > limits.max_total_output_tokens
                || total_bytes > limits.max_output_bytes
                || token_ids.len() > max_new_tokens as usize
            {
                return Err(OcrJobError::Internal);
            }
            regions.push(OcrRegionOwned {
                reading_order: region.reading_order,
                class_id: region.class_id,
                suggested_task: region.suggested_task,
                score: region.score,
                bbox_xyxy: region.bbox_xyxy,
                quad_xy: region.quad_xy,
                is_rectified: region.is_rectified,
                text,
                token_ids,
            });
        }
        regions.sort_by_key(|region| region.reading_order);
        let allow_empty_page = regions.is_empty();
        if output.usage.output_tokens != total_tokens as u64
            || (!allow_empty_page && output.usage.visual_tokens == 0)
            || output.usage.input_tokens < output.usage.visual_tokens
            || output.usage.output_tokens
                > u64::from(max_new_tokens).saturating_mul(regions.len().max(1) as u64)
        {
            return Err(OcrJobError::Internal);
        }
        Ok(OcrOutput::Parse(OcrPageOwned {
            regions,
            markdown,
            usage: output.usage,
        }))
    }

    fn admit_crop_output(
        &self,
        max_new_tokens: u32,
        output: OcrEngineCrop,
    ) -> Result<OcrOutput, OcrJobError> {
        let tracker = Some(self.tracker.clone());
        let limits = &self.limits;
        let text = SecretString::new(output.text, tracker.clone());
        let token_ids = SecretTokens::new(output.token_ids, tracker);
        if text.as_str().len() > limits.max_output_bytes
            || token_ids.len() > limits.max_total_output_tokens
            || token_ids.len() > max_new_tokens as usize
            || output.usage.output_tokens != token_ids.len() as u64
            || output.usage.visual_tokens == 0
            || output.usage.input_tokens < output.usage.visual_tokens
            || output.usage.output_tokens > u64::from(max_new_tokens)
        {
            return Err(OcrJobError::Internal);
        }
        Ok(OcrOutput::Crop(OcrCropOwned {
            text,
            token_ids,
            usage: output.usage,
        }))
    }

    fn map_engine_error(&self, job: &Job, error: OcrEngineError) -> OcrJobError {
        if let Some(reason) = self.publish_block_reason(job) {
            return reason;
        }
        if job.cancel.load(Ordering::Acquire) || Instant::now() >= job.deadline {
            return OcrJobError::Timeout;
        }
        match error {
            OcrEngineError::Unavailable => OcrJobError::Unavailable,
            OcrEngineError::Cancelled => OcrJobError::Timeout,
            OcrEngineError::Failed => OcrJobError::Internal,
            OcrEngineError::LayoutUnavailable => OcrJobError::LayoutUnavailable,
            OcrEngineError::InvalidRequest => OcrJobError::InvalidRequest,
        }
    }

    fn finalize_outcome(
        &self,
        job: &Job,
        result: Result<OcrOutput, OcrJobError>,
    ) -> Result<Arc<OcrOutput>, OcrJobError> {
        if let Some(reason) = self.publish_block_reason(job) {
            return Err(reason);
        }
        if job.cancel.load(Ordering::Acquire) || Instant::now() >= job.deadline {
            return Err(OcrJobError::Timeout);
        }
        result.map(Arc::new)
    }

    fn finish_job(&self, job: &Arc<Job>, outcome: Result<Arc<OcrOutput>, OcrJobError>) {
        let mut senders = Vec::new();
        let dropped_outcome;
        {
            let mut state = self.lock_state();
            if let Some(owner) = state.owners.get_mut(&job.owner) {
                owner.running = owner.running.saturating_sub(1);
            }
            state.jobs.remove(&job.id);
            if state.flights.get(&job.digest) == Some(&job.id) {
                state.flights.remove(&job.digest);
            }
            let set = {
                let mut slot = job
                    .outcome
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if slot.is_none() {
                    *slot = Some(outcome);
                    None
                } else {
                    Some(outcome)
                }
            };
            dropped_outcome = set;
            let mut waiters = job
                .waiters
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            senders.append(&mut waiters);
            self.cv.notify_all();
        }
        drop(dropped_outcome);
        for sender in senders {
            let _ = sender.send(());
        }
    }
}

impl fmt::Debug for OcrService {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OcrService")
            .field("model", &self.inner.model)
            .field("limits", &self.inner.limits)
            .finish()
    }
}

/// Native CPU OCR service. Owns the bounded queue, worker threads, per-owner
/// quotas, and revocation barrier.
pub struct OcrService {
    inner: Arc<Inner>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl OcrService {
    pub fn new(
        keys: Arc<KeyStore>,
        model: impl Into<String>,
        tokenizer_fingerprint: [u8; 32],
        limits: OcrLimits,
        engine: Arc<dyn OcrEngine>,
    ) -> Result<Self, OcrConfigError> {
        let model = model.into();
        if !valid_model_name(&model) {
            return Err(OcrConfigError::InvalidModel);
        }
        limits.validate()?;
        let inner = Arc::new(Inner {
            keys,
            model,
            tokenizer_fingerprint,
            limits,
            engine,
            tracker: Arc::new(ScrubTracker::default()),
            stats: StatsAtomics::default(),
            state: Mutex::new(ServiceState {
                shutdown: false,
                broken: None,
                next_job_id: 1,
                jobs: HashMap::new(),
                queued_by_owner: HashMap::new(),
                rr_owners: VecDeque::new(),
                flights: HashMap::new(),
                owners: HashMap::new(),
                global_in_flight: 0,
            }),
            cv: Condvar::new(),
            purge_mu: Mutex::new(()),
        });
        let mut workers = Vec::with_capacity(inner.limits.max_workers);
        for index in 0..inner.limits.max_workers {
            let weak = Arc::downgrade(&inner);
            match thread::Builder::new()
                .name(format!("hm-ocr-worker-{index}"))
                .spawn(move || worker_loop(weak))
            {
                Ok(handle) => workers.push(handle),
                Err(err) => {
                    let mut state = inner.lock_state();
                    state.shutdown = true;
                    inner.cv.notify_all();
                    drop(state);
                    for handle in workers {
                        let _ = handle.join();
                    }
                    return Err(OcrConfigError::WorkerSpawn(err.to_string()));
                }
            }
        }
        Ok(Self {
            inner,
            workers: Mutex::new(workers),
        })
    }

    pub fn model(&self) -> &str {
        &self.inner.model
    }

    pub fn limits(&self) -> &OcrLimits {
        &self.inner.limits
    }

    pub fn stats(&self) -> OcrStatsSnapshot {
        let state = self.inner.lock_state();
        let queued = state.owners.values().map(|owner| owner.queued).sum();
        let running = state.owners.values().map(|owner| owner.running).sum();
        OcrStatsSnapshot {
            submitted: self.inner.stats.submitted.load(Ordering::Relaxed),
            singleflight_hits: self.inner.stats.singleflight_hits.load(Ordering::Relaxed),
            engine_calls: self.inner.stats.engine_calls.load(Ordering::Relaxed),
            timeouts: self.inner.stats.timeouts.load(Ordering::Relaxed),
            purges: self.inner.stats.purges.load(Ordering::Relaxed),
            purge_failures: self.inner.stats.purge_failures.load(Ordering::Relaxed),
            rejected: self.inner.stats.rejected.load(Ordering::Relaxed),
            scrubbed_bytes: self.inner.tracker.scrubbed.load(Ordering::Relaxed),
            live_secret_bytes: self.inner.tracker.live.load(Ordering::Relaxed).max(0) as u64,
            queued,
            running,
            broken: state.broken.is_some(),
            shutdown: state.shutdown,
        }
    }

    /// Readiness for `/ready`: the service is not latched or shut down, the
    /// engine reports the native CPU F32-layout/BF16 contract, and page
    /// layout is attached.
    pub fn is_ready(&self) -> bool {
        self.preflight(None, true).is_ok()
    }

    fn preflight(
        &self,
        task: Option<OcrTask>,
        require_layout: bool,
    ) -> Result<OcrCapabilities, OcrSubmitError> {
        self.inner.preflight(task, require_layout)
    }

    #[allow(clippy::too_many_arguments)]
    fn submit(
        &self,
        route: OcrRouteKind,
        auth: AuthContext,
        scope_hash: u64,
        digest: [u8; 32],
        task: OcrTask,
        max_new_tokens: u32,
        image: SecretImageInput,
    ) -> Result<PendingRequest, OcrSubmitError> {
        let owner_id = auth.user_id;
        if owner_id == 0 || !self.inner.keys.dispatch_gate(&auth, owner_id) {
            return Err(OcrSubmitError::Unauthorized);
        }
        self.inner
            .preflight(Some(task), route == OcrRouteKind::Parse)?;
        let max_owner_in_flight = self.inner.limits.max_owner_in_flight;
        let max_global_in_flight = self.inner.limits.max_global_in_flight;
        let request_timeout = self.inner.limits.request_timeout;

        let mut image_to_scrub: Option<SecretImageInput> = None;
        let pending = {
            let mut state = self.inner.lock_state();
            if state.shutdown || state.broken.is_some() {
                return Err(OcrSubmitError::Unavailable);
            }
            if !self.inner.keys.dispatch_gate(&auth, owner_id) {
                return Err(OcrSubmitError::Unauthorized);
            }
            if state.global_in_flight >= max_global_in_flight {
                return Err(OcrSubmitError::RateLimited);
            }
            let owner_epoch = {
                let owner = state.owners.entry(owner_id).or_default();
                if owner.revoking {
                    return Err(OcrSubmitError::Unavailable);
                }
                if owner.inflight >= max_owner_in_flight {
                    return Err(OcrSubmitError::RateLimited);
                }
                owner.epoch
            };
            let (tx, rx) = oneshot::channel();
            let existing_job = state
                .flights
                .get(&digest)
                .copied()
                .and_then(|job_id| state.jobs.get(&job_id).cloned());

            if let Some(job) = existing_job {
                if let Some(owner) = state.owners.get_mut(&owner_id) {
                    owner.scopes.insert(scope_hash);
                    owner.inflight += 1;
                }
                state.global_in_flight += 1;
                self.inner
                    .stats
                    .singleflight_hits
                    .fetch_add(1, Ordering::Relaxed);
                job.waiters
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .push(tx);
                image_to_scrub = Some(image);
                let deadline = job.deadline;
                PendingRequest {
                    job,
                    rx,
                    deadline,
                    _guard: InFlightGuard {
                        inner: Arc::downgrade(&self.inner),
                        owner: owner_id,
                    },
                }
            } else {
                let id = state.next_job_id;
                state.next_job_id = state.next_job_id.wrapping_add(1).max(1);
                if let Some(owner) = state.owners.get_mut(&owner_id) {
                    owner.scopes.insert(scope_hash);
                    owner.inflight += 1;
                    owner.queued += 1;
                }
                state.global_in_flight += 1;
                let deadline = Instant::now() + request_timeout;
                let job = Arc::new(Job {
                    id,
                    owner: owner_id,
                    scope_hash,
                    epoch: owner_epoch,
                    auth,
                    route,
                    task,
                    max_new_tokens,
                    digest,
                    deadline,
                    cancel: Arc::new(AtomicBool::new(false)),
                    input: Mutex::new(Some(image)),
                    outcome: Mutex::new(None),
                    waiters: Mutex::new(vec![tx]),
                });
                state.jobs.insert(id, job.clone());
                state.flights.insert(digest, id);
                let queue = state.queued_by_owner.entry(owner_id).or_default();
                let was_empty = queue.is_empty();
                queue.push_back(id);
                if was_empty {
                    state.rr_owners.push_back(owner_id);
                }
                self.inner.stats.submitted.fetch_add(1, Ordering::Relaxed);
                self.inner.cv.notify_one();
                PendingRequest {
                    job,
                    rx,
                    deadline,
                    _guard: InFlightGuard {
                        inner: Arc::downgrade(&self.inner),
                        owner: owner_id,
                    },
                }
            }
        };
        drop(image_to_scrub);
        Ok(pending)
    }

    /// Revoke every queued/active OCR job for `owner`, wait for active engine
    /// calls to drain, scrub queued inputs, and require a complete engine purge
    /// acknowledgement. Any failure latches the service broken.
    pub fn purge_owner(&self, owner: u32) -> Result<(), OcrPurgeError> {
        if owner == 0 {
            return Ok(());
        }
        let _purge_guard = self
            .inner
            .purge_mu
            .lock()
            .map_err(|_| OcrPurgeError::Busy)?;

        let (mut inputs, senders, scopes) = {
            let mut state = self.inner.lock_state();
            if state.shutdown {
                return Err(OcrPurgeError::Unavailable);
            }
            if state.broken.is_some() {
                return Err(OcrPurgeError::Failed);
            }
            let Some(owner_state) = state.owners.get(&owner) else {
                return Ok(());
            };
            if owner_state.revoking {
                return Err(OcrPurgeError::Busy);
            }
            if owner_state.scopes.is_empty() && owner_state.queued == 0 && owner_state.running == 0
            {
                return Ok(());
            }
            let mut scope_list: Vec<u64> = owner_state.scopes.iter().copied().collect();
            scope_list.sort_unstable();

            if let Some(owner_state) = state.owners.get_mut(&owner) {
                owner_state.revoking = true;
                owner_state.epoch = owner_state.epoch.wrapping_add(1);
            }
            let queued_ids: Vec<u64> = state
                .queued_by_owner
                .remove(&owner)
                .map(|queue| queue.into_iter().collect())
                .unwrap_or_default();
            state
                .rr_owners
                .retain(|queued_owner| *queued_owner != owner);

            let mut inputs = Vec::new();
            let mut wake = Vec::new();
            for id in queued_ids {
                let Some(job) = state.jobs.remove(&id) else {
                    continue;
                };
                job.cancel.store(true, Ordering::Release);
                if state.flights.get(&job.digest) == Some(&id) {
                    state.flights.remove(&job.digest);
                }
                if let Some(owner_state) = state.owners.get_mut(&owner) {
                    owner_state.queued = owner_state.queued.saturating_sub(1);
                }
                if let Ok(mut slot) = job.input.lock()
                    && let Some(input) = slot.take()
                {
                    inputs.push(input);
                }
                if let Ok(mut slot) = job.outcome.lock()
                    && slot.is_none()
                {
                    *slot = Some(Err(OcrJobError::Unauthorized));
                }
                if let Ok(mut waiters) = job.waiters.lock() {
                    wake.append(&mut waiters);
                }
            }
            for job in state.jobs.values() {
                if job.owner == owner {
                    job.cancel.store(true, Ordering::Release);
                }
            }
            (inputs, wake, scope_list)
        };

        // Queued image buffers are scrubbed before the engine purge barrier.
        inputs.clear();
        for sender in senders {
            let _ = sender.send(());
        }

        // The engine purge itself cancels/drains in-flight engine calls for
        // this owner (required by the paired C ABI), so it runs before waiting
        // for the Rust worker counters to reach zero.
        let ack = catch_unwind(AssertUnwindSafe(|| {
            self.inner.engine.purge_owner(owner, &scopes)
        }));
        let purge_ok = match ack {
            Ok(Ok(ack)) => purge_ack_valid(&ack, owner, &scopes),
            Ok(Err(_)) | Err(_) => false,
        };
        if !purge_ok {
            let mut state = self.inner.lock_state();
            if state.broken.is_none() {
                state.broken = Some("ocr purge failed");
            }
            self.inner
                .stats
                .purge_failures
                .fetch_add(1, Ordering::Relaxed);
            self.inner.cv.notify_all();
            return Err(OcrPurgeError::Failed);
        }
        // Wait for every active Rust worker slice for this owner to leave the
        // engine and publish/discard its outcome.
        {
            let mut state = self.inner.lock_state();
            loop {
                let running = state
                    .owners
                    .get(&owner)
                    .map(|owner_state| owner_state.running)
                    .unwrap_or(0);
                if running == 0 {
                    break;
                }
                state = self
                    .inner
                    .cv
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if state.shutdown {
                    return Err(OcrPurgeError::Unavailable);
                }
            }
            if let Some(owner_state) = state.owners.get_mut(&owner) {
                owner_state.scopes.clear();
                owner_state.revoking = false;
            }
            self.inner.stats.purges.fetch_add(1, Ordering::Relaxed);
            self.inner.cv.notify_all();
        }
        Ok(())
    }
}

impl Drop for OcrService {
    fn drop(&mut self) {
        let (mut inputs, senders) = {
            let mut state = self.inner.lock_state();
            state.shutdown = true;
            let ids: Vec<u64> = state.jobs.keys().copied().collect();
            let mut inputs = Vec::new();
            let mut senders = Vec::new();
            for id in ids {
                let Some(job) = state.jobs.remove(&id) else {
                    continue;
                };
                job.cancel.store(true, Ordering::Release);
                if state.flights.get(&job.digest) == Some(&id) {
                    state.flights.remove(&job.digest);
                }
                if let Ok(mut slot) = job.input.lock()
                    && let Some(input) = slot.take()
                {
                    inputs.push(input);
                }
                if let Ok(mut slot) = job.outcome.lock()
                    && slot.is_none()
                {
                    *slot = Some(Err(OcrJobError::Unavailable));
                }
                if let Ok(mut waiters) = job.waiters.lock() {
                    senders.append(&mut waiters);
                }
            }
            state.queued_by_owner.clear();
            state.rr_owners.clear();
            state.flights.clear();
            for owner_state in state.owners.values_mut() {
                owner_state.queued = 0;
            }
            self.inner.cv.notify_all();
            (inputs, senders)
        };
        inputs.clear();
        for sender in senders {
            let _ = sender.send(());
        }
        let handles = self
            .workers
            .lock()
            .map(|mut workers| workers.drain(..).collect::<Vec<_>>())
            .unwrap_or_default();
        for handle in handles {
            let _ = handle.join();
        }
    }
}

struct InFlightGuard {
    inner: Weak<Inner>,
    owner: u32,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.upgrade() {
            let mut state = inner.lock_state();
            state.global_in_flight = state.global_in_flight.saturating_sub(1);
            if let Some(owner_state) = state.owners.get_mut(&self.owner) {
                owner_state.inflight = owner_state.inflight.saturating_sub(1);
            }
        }
    }
}

struct PendingRequest {
    job: Arc<Job>,
    rx: oneshot::Receiver<()>,
    deadline: Instant,
    _guard: InFlightGuard,
}

// ---------------------------------------------------------------------------
// Worker pool
// ---------------------------------------------------------------------------

fn worker_loop(weak: Weak<Inner>) {
    loop {
        let Some(inner) = weak.upgrade() else {
            return;
        };
        let job = {
            let mut state = inner.lock_state();
            loop {
                if state.shutdown {
                    return;
                }
                if let Some(job) = take_ready_job(&inner, &mut state) {
                    break job;
                }
                state = inner
                    .cv
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        };
        execute_job(&inner, job);
    }
}

fn take_ready_job(inner: &Inner, state: &mut ServiceState) -> Option<Arc<Job>> {
    let limits = &inner.limits;
    let mut attempts = state.rr_owners.len();
    while attempts > 0 {
        attempts -= 1;
        let owner = state.rr_owners.pop_front()?;
        let has_queued = state
            .queued_by_owner
            .get(&owner)
            .is_some_and(|queue| !queue.is_empty());
        if !has_queued {
            continue;
        }
        let can_run = state.owners.get(&owner).is_some_and(|owner_state| {
            !owner_state.revoking && owner_state.running < limits.max_owner_running
        });
        if !can_run {
            state.rr_owners.push_back(owner);
            continue;
        }
        let Some(job_id) = state
            .queued_by_owner
            .get_mut(&owner)
            .and_then(|queue| queue.pop_front())
        else {
            continue;
        };
        let still_queued = state
            .queued_by_owner
            .get(&owner)
            .is_some_and(|queue| !queue.is_empty());
        if still_queued {
            state.rr_owners.push_back(owner);
        }
        let Some(job) = state.jobs.get(&job_id).cloned() else {
            continue;
        };
        if let Some(owner_state) = state.owners.get_mut(&owner) {
            owner_state.queued = owner_state.queued.saturating_sub(1);
            owner_state.running += 1;
        }
        return Some(job);
    }
    None
}

fn execute_job(inner: &Arc<Inner>, job: Arc<Job>) {
    let Some(input) = job
        .input
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take()
    else {
        inner.finish_job(&job, Err(OcrJobError::Internal));
        return;
    };

    if let Some(reason) = inner.publish_block_reason(&job) {
        drop(input);
        inner.finish_job(&job, Err(reason));
        return;
    }
    if job.cancel.load(Ordering::Acquire) || Instant::now() >= job.deadline {
        drop(input);
        inner.finish_job(&job, Err(OcrJobError::Timeout));
        return;
    }

    let call = OcrCall {
        owner: job.owner,
        scope_hash: job.scope_hash,
        request_id: job.id,
        cancel: &job.cancel,
        deadline: job.deadline,
    };
    inner.stats.engine_calls.fetch_add(1, Ordering::Relaxed);

    let result = match job.route {
        OcrRouteKind::Parse => {
            let raw = {
                let request = OcrParseRequest {
                    model: &inner.model,
                    task: job.task,
                    image: OcrImage {
                        bytes: input.bytes.as_slice(),
                        format: input.format,
                        width: input.width,
                        height: input.height,
                    },
                    max_new_tokens: job.max_new_tokens,
                };
                catch_unwind(AssertUnwindSafe(|| {
                    inner.engine.parse_page(&call, &request)
                }))
            };
            drop(input);
            match raw {
                Ok(Ok(output)) => inner.admit_page_output(job.max_new_tokens, output),
                Ok(Err(err)) => Err(inner.map_engine_error(&job, err)),
                Err(_) => {
                    inner.latch_broken("ocr engine panic");
                    Err(OcrJobError::Internal)
                }
            }
        }
        OcrRouteKind::Crop => {
            let raw = {
                let request = OcrCropRequest {
                    model: &inner.model,
                    task: job.task,
                    image: OcrImage {
                        bytes: input.bytes.as_slice(),
                        format: input.format,
                        width: input.width,
                        height: input.height,
                    },
                    max_new_tokens: job.max_new_tokens,
                };
                catch_unwind(AssertUnwindSafe(|| {
                    inner.engine.recognize_crop(&call, &request)
                }))
            };
            drop(input);
            match raw {
                Ok(Ok(output)) => inner.admit_crop_output(job.max_new_tokens, output),
                Ok(Err(err)) => Err(inner.map_engine_error(&job, err)),
                Err(_) => {
                    inner.latch_broken("ocr engine panic");
                    Err(OcrJobError::Internal)
                }
            }
        }
    };
    let outcome = inner.finalize_outcome(&job, result);
    inner.finish_job(&job, outcome);
}

fn purge_ack_valid(ack: &OcrPurgeAck, owner: u32, scopes: &[u64]) -> bool {
    if ack.owner != owner || !ack.scrubbed {
        return false;
    }
    let mut got = ack.scopes.clone();
    got.sort_unstable();
    got.dedup();
    got == scopes
}

// ---------------------------------------------------------------------------
// Identity, hashing, and image header validation
// ---------------------------------------------------------------------------

fn valid_model_name(model: &str) -> bool {
    !model.is_empty()
        && model.len() <= MAX_MODEL_NAME_LEN
        && model
            .bytes()
            .all(|byte| byte.is_ascii_graphic() || byte == b' ')
}

fn frame_hash(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn remap_scope(word: u64) -> u64 {
    if word == 0 { 1 } else { word }
}

/// Per-owner/model/tokenizer scope hash. Length-prefixed inputs and a nonzero
/// remap prevent sentinel collisions.
pub fn ocr_scope_hash(owner: u32, model: &str, tokenizer_fingerprint: &[u8; 32]) -> u64 {
    let mut hasher = Sha256::new();
    frame_hash(&mut hasher, SCOPE_DOMAIN);
    hasher.update(owner.to_le_bytes());
    frame_hash(&mut hasher, model.as_bytes());
    frame_hash(&mut hasher, tokenizer_fingerprint);
    let digest = hasher.finalize();
    let word = u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ]);
    remap_scope(word)
}

#[allow(clippy::too_many_arguments)]
fn request_digest(
    route: OcrRouteKind,
    owner: u32,
    scope_hash: u64,
    model: &str,
    task: OcrTask,
    format: OcrImageFormat,
    width: u32,
    height: u32,
    max_new_tokens: u32,
    image_sha256: &[u8; 32],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    frame_hash(&mut hasher, REQUEST_DOMAIN);
    hasher.update([
        route.digest_byte(),
        task.digest_byte(),
        format.digest_byte(),
    ]);
    hasher.update(owner.to_le_bytes());
    hasher.update(scope_hash.to_le_bytes());
    frame_hash(&mut hasher, model.as_bytes());
    hasher.update(width.to_le_bytes());
    hasher.update(height.to_le_bytes());
    hasher.update(max_new_tokens.to_le_bytes());
    frame_hash(&mut hasher, image_sha256);
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

struct ImageInfo {
    format: OcrImageFormat,
    width: u32,
    height: u32,
}

fn parse_image_info(bytes: &[u8]) -> Result<ImageInfo, ()> {
    if bytes.len() >= 24 && bytes[..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        if bytes[8..12] != [0, 0, 0, 13] || &bytes[12..16] != b"IHDR" {
            return Err(());
        }
        let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        if width == 0 || height == 0 {
            return Err(());
        }
        return Ok(ImageInfo {
            format: OcrImageFormat::Png,
            width,
            height,
        });
    }
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut index = 2usize;
        while index < bytes.len() {
            if bytes[index] != 0xFF {
                return Err(());
            }
            while index < bytes.len() && bytes[index] == 0xFF {
                index += 1;
            }
            if index >= bytes.len() {
                return Err(());
            }
            let marker = bytes[index];
            index += 1;
            if marker == 0xD9 || marker == 0xDA {
                return Err(());
            }
            if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
                continue;
            }
            if index + 2 > bytes.len() {
                return Err(());
            }
            let seg_len = usize::from(u16::from_be_bytes([bytes[index], bytes[index + 1]]));
            if seg_len < 2
                || index
                    .checked_add(seg_len)
                    .is_none_or(|end| end > bytes.len())
            {
                return Err(());
            }
            let is_sof = matches!(
                marker,
                0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
            );
            if is_sof {
                if seg_len < 7 {
                    return Err(());
                }
                let height = u16::from_be_bytes([bytes[index + 3], bytes[index + 4]]) as u32;
                let width = u16::from_be_bytes([bytes[index + 5], bytes[index + 6]]) as u32;
                if width == 0 || height == 0 {
                    return Err(());
                }
                return Ok(ImageInfo {
                    format: OcrImageFormat::Jpeg,
                    width,
                    height,
                });
            }
            index += seg_len;
        }
        return Err(());
    }
    Err(())
}

fn validate_image(info: &ImageInfo, limits: &OcrLimits) -> Result<(), ()> {
    if info.width > limits.max_dimension || info.height > limits.max_dimension {
        return Err(());
    }
    let pixels = u64::from(info.width) * u64::from(info.height);
    if pixels == 0 || pixels > limits.max_source_pixels {
        return Err(());
    }
    let wide = u64::from(info.width.max(info.height));
    let narrow = u64::from(info.width.min(info.height));
    if wide >= narrow.saturating_mul(u64::from(limits.max_aspect_ratio_exclusive)) {
        return Err(());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// HTTP route contract
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OcrSubmitError {
    Unauthorized,
    Unavailable,
    LayoutUnavailable,
    UnsupportedTask,
    RateLimited,
}

struct OcrApiError {
    status: StatusCode,
    kind: &'static str,
    message: String,
}

impl OcrApiError {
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

    fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }

    fn payload_too_large() -> Self {
        Self::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "request_too_large",
            "OCR request exceeds the configured byte limit",
        )
    }

    fn unsupported_media_type() -> Self {
        Self::new(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_request_error",
            "Content-Type must be application/json",
        )
    }

    fn rate_limited() -> Self {
        Self::new(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit",
            "OCR queue is full; retry later",
        )
    }

    fn unavailable(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable",
            message,
        )
    }

    fn timeout() -> Self {
        Self::new(
            StatusCode::GATEWAY_TIMEOUT,
            "timeout",
            "OCR request timed out",
        )
    }

    fn internal(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", message)
    }
}

impl IntoResponse for OcrApiError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({
            "error": {
                "message": self.message,
                "type": self.kind,
                "code": self.status.as_u16(),
            }
        });
        (self.status, Json(body)).into_response()
    }
}

fn map_submit_error(error: OcrSubmitError) -> OcrApiError {
    match error {
        OcrSubmitError::Unauthorized => OcrApiError::unauthorized(),
        OcrSubmitError::Unavailable => OcrApiError::unavailable(
            "OCR engine is unavailable or violates the native CPU F32 layout / BF16 recognition contract",
        ),
        OcrSubmitError::LayoutUnavailable => OcrApiError::unavailable(
            "OCR native F32 layout provider is unavailable; page processing is disabled",
        ),
        OcrSubmitError::UnsupportedTask => {
            OcrApiError::bad_request("OCR task is not supported by the configured model")
        }
        OcrSubmitError::RateLimited => OcrApiError::rate_limited(),
    }
}

#[derive(Clone)]
struct OcrRouteState {
    keys: Arc<KeyStore>,
    service: Option<Arc<OcrService>>,
    tracker: Arc<ScrubTracker>,
    max_body_bytes: usize,
}

/// Register the native CPU OCR routes. `service = None` keeps the routes
/// present but failing closed with `503`.
pub fn router(
    keys: Arc<KeyStore>,
    service: Option<Arc<OcrService>>,
    max_body_bytes: usize,
) -> Router {
    let limits = service
        .as_ref()
        .map(|service| service.inner.limits.clone())
        .unwrap_or_default();
    let tracker = service
        .as_ref()
        .map(|service| service.inner.tracker.clone())
        .unwrap_or_default();
    let limit = limits.max_body_bytes.min(max_body_bytes.max(1));
    Router::new()
        .route("/v1/ocr/parse", post(parse_handler))
        .route("/v1/ocr/crop", post(crop_handler))
        .layer(DefaultBodyLimit::max(limit))
        .with_state(OcrRouteState {
            keys,
            service,
            tracker,
            max_body_bytes: limit,
        })
}

async fn parse_handler(
    State(state): State<OcrRouteState>,
    req: Request,
) -> Result<Response, OcrApiError> {
    let result = handle_route(state.clone(), req, OcrRouteKind::Parse).await;
    if result.is_err()
        && let Some(service) = &state.service
    {
        service.inner.stats.rejected.fetch_add(1, Ordering::Relaxed);
    }
    result
}

async fn crop_handler(
    State(state): State<OcrRouteState>,
    req: Request,
) -> Result<Response, OcrApiError> {
    let result = handle_route(state.clone(), req, OcrRouteKind::Crop).await;
    if result.is_err()
        && let Some(service) = &state.service
    {
        service.inner.stats.rejected.fetch_add(1, Ordering::Relaxed);
    }
    result
}

fn authenticate(headers: &HeaderMap, keys: &KeyStore) -> Result<AuthContext, OcrApiError> {
    let value = headers
        .get(header::AUTHORIZATION)
        .and_then(|raw| raw.to_str().ok())
        .ok_or_else(OcrApiError::unauthorized)?;
    let Some(raw_key) = value.strip_prefix("Bearer ") else {
        return Err(OcrApiError::unauthorized());
    };
    if raw_key.is_empty() || raw_key.len() > 256 {
        return Err(OcrApiError::unauthorized());
    }
    keys.verify(raw_key).ok_or_else(OcrApiError::unauthorized)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OcrRequestJson {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    task: Option<OcrTask>,
    image_base64: SecretString,
    #[serde(default)]
    max_new_tokens: Option<u32>,
}

async fn read_secret_body(
    body: Body,
    limit: usize,
    tracker: Arc<ScrubTracker>,
) -> Result<SecretBytes, OcrApiError> {
    let mut stream = body.into_data_stream();
    let mut buffer: Vec<u8> = Vec::new();
    while let Some(chunk) = stream.next().await {
        let Ok(chunk) = chunk else {
            scrub_bytes(&mut buffer);
            return Err(OcrApiError::bad_request("request body is unreadable"));
        };
        if buffer.len().saturating_add(chunk.len()) > limit {
            scrub_bytes(&mut buffer);
            return Err(OcrApiError::payload_too_large());
        }
        buffer.extend_from_slice(&chunk);
    }
    Ok(SecretBytes::from_vec(buffer, Some(tracker)))
}

async fn handle_route(
    state: OcrRouteState,
    req: Request,
    route: OcrRouteKind,
) -> Result<Response, OcrApiError> {
    let headers = req.headers().clone();
    let auth = authenticate(&headers, &state.keys)?;
    if !state.keys.dispatch_gate(&auth, auth.user_id) {
        return Err(OcrApiError::unauthorized());
    }
    let Some(service) = state.service.as_ref() else {
        return Err(OcrApiError::unavailable("OCR service is not configured"));
    };
    service
        .preflight(None, route == OcrRouteKind::Parse)
        .map_err(map_submit_error)?;

    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    let media_type = content_type.split(';').next().unwrap_or("").trim();
    if !media_type.eq_ignore_ascii_case("application/json") {
        return Err(OcrApiError::unsupported_media_type());
    }
    if let Some(value) = headers.get(header::CONTENT_LENGTH)
        && let Ok(text) = value.to_str()
        && let Ok(length) = text.trim().parse::<u64>()
        && length > state.max_body_bytes as u64
    {
        return Err(OcrApiError::payload_too_large());
    }

    let body =
        read_secret_body(req.into_body(), state.max_body_bytes, state.tracker.clone()).await?;
    let parsed: OcrRequestJson = serde_json::from_slice(body.as_slice())
        .map_err(|_| OcrApiError::bad_request("invalid OCR request body"))?;
    drop(body);
    let OcrRequestJson {
        model: requested_model,
        task,
        image_base64,
        max_new_tokens,
    } = parsed;
    let limits = service.limits().clone();

    if let Some(requested) = requested_model.as_deref()
        && (requested.len() > MAX_MODEL_NAME_LEN || requested != service.model())
    {
        return Err(OcrApiError::bad_request(
            "requested model is not configured for OCR",
        ));
    }
    let task = task.unwrap_or(OcrTask::Ocr);
    let max_new_tokens = max_new_tokens.unwrap_or(limits.default_max_new_tokens);
    if max_new_tokens == 0 || max_new_tokens > limits.max_new_tokens {
        return Err(OcrApiError::bad_request(
            "max_new_tokens is outside the configured range",
        ));
    }

    let encoded_len = image_base64.as_str().len();
    let max_encoded = limits
        .max_image_bytes
        .saturating_add(2)
        .checked_div(3)
        .and_then(|groups| groups.checked_mul(4))
        .unwrap_or(usize::MAX);
    if encoded_len == 0 || encoded_len > max_encoded {
        return Err(OcrApiError::payload_too_large());
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(image_base64.as_str())
        .map_err(|_| OcrApiError::bad_request("image_base64 is not valid standard base64"))?;
    drop(image_base64);
    let image = SecretBytes::from_vec(decoded, Some(service.inner.tracker.clone()));
    if image.len() > limits.max_image_bytes {
        return Err(OcrApiError::payload_too_large());
    }
    let info = parse_image_info(image.as_slice())
        .map_err(|_| OcrApiError::bad_request("image must be a valid PNG or JPEG"))?;
    validate_image(&info, &limits).map_err(|_| {
        OcrApiError::bad_request("image exceeds the pixel, dimension, or aspect limit")
    })?;
    service
        .preflight(Some(task), route == OcrRouteKind::Parse)
        .map_err(map_submit_error)?;

    let mut image_hasher = Sha256::new();
    image_hasher.update(image.as_slice());
    let image_digest: [u8; 32] = image_hasher.finalize().into();
    let scope_hash = ocr_scope_hash(
        auth.user_id,
        service.model(),
        &service.inner.tokenizer_fingerprint,
    );
    let digest = request_digest(
        route,
        auth.user_id,
        scope_hash,
        service.model(),
        task,
        info.format,
        info.width,
        info.height,
        max_new_tokens,
        &image_digest,
    );
    let pending = service
        .submit(
            route,
            auth,
            scope_hash,
            digest,
            task,
            max_new_tokens,
            SecretImageInput {
                bytes: image,
                format: info.format,
                width: info.width,
                height: info.height,
            },
        )
        .map_err(map_submit_error)?;
    let PendingRequest {
        job,
        rx,
        deadline,
        _guard,
    } = pending;
    let remaining = deadline.saturating_duration_since(Instant::now());
    if tokio::time::timeout(remaining, rx).await.is_err() {
        job.cancel.store(true, Ordering::Release);
        service.inner.stats.timeouts.fetch_add(1, Ordering::Relaxed);
        return Err(OcrApiError::timeout());
    }
    let outcome = {
        let slot = job
            .outcome
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match slot.as_ref() {
            Some(outcome) => outcome.clone(),
            None => return Err(OcrApiError::internal("OCR job ended without a result")),
        }
    };
    if let Some(reason) = service.inner.publish_block_reason(&job) {
        return Err(job_error_to_api(reason));
    }
    match outcome {
        Err(error) => {
            if error == OcrJobError::Timeout {
                service.inner.stats.timeouts.fetch_add(1, Ordering::Relaxed);
            }
            Err(job_error_to_api(error))
        }
        Ok(output) => match (route, &*output) {
            (OcrRouteKind::Parse, OcrOutput::Parse(page)) => {
                let value = parse_response(service, task, &info, page);
                Ok(Json(value).into_response())
            }
            (OcrRouteKind::Crop, OcrOutput::Crop(crop)) => {
                let value = crop_response(service, task, crop);
                Ok(Json(value).into_response())
            }
            _ => Err(OcrApiError::internal(
                "OCR route and engine output type disagree",
            )),
        },
    }
}

fn job_error_to_api(error: OcrJobError) -> OcrApiError {
    match error {
        OcrJobError::Unauthorized => OcrApiError::unauthorized(),
        OcrJobError::Timeout => OcrApiError::timeout(),
        OcrJobError::Unavailable => OcrApiError::unavailable("OCR engine is unavailable"),
        OcrJobError::LayoutUnavailable => OcrApiError::unavailable(
            "OCR native F32 layout provider is unavailable; page processing is disabled",
        ),
        OcrJobError::InvalidRequest => OcrApiError::bad_request("OCR engine rejected the request"),
        OcrJobError::Internal => OcrApiError::internal("OCR engine failed"),
    }
}

#[derive(Serialize)]
struct EngineMetaResponse {
    execution: OcrExecution,
    layout_precision: OcrPrecision,
    recognition_precision: OcrPrecision,
    native_weights: bool,
}

fn engine_meta() -> EngineMetaResponse {
    EngineMetaResponse {
        execution: OcrExecution::Cpu,
        layout_precision: OcrPrecision::F32,
        recognition_precision: OcrPrecision::Bf16,
        native_weights: true,
    }
}

#[derive(Serialize)]
struct UsageResponse {
    input_tokens: u64,
    visual_tokens: u64,
    output_tokens: u64,
}

impl From<OcrUsage> for UsageResponse {
    fn from(usage: OcrUsage) -> Self {
        Self {
            input_tokens: usage.input_tokens,
            visual_tokens: usage.visual_tokens,
            output_tokens: usage.output_tokens,
        }
    }
}

#[derive(Serialize)]
struct PageResponse {
    width: u32,
    height: u32,
}

#[derive(Serialize)]
struct RegionResponse<'a> {
    reading_order: u32,
    class_id: u32,
    suggested_task: &'static str,
    score: f32,
    bbox_xyxy: [f32; 4],
    quad_xy: [f32; 8],
    is_rectified: bool,
    text: &'a str,
    token_ids: &'a [u32],
}

#[derive(Serialize)]
struct ParseResponse<'a> {
    object: &'static str,
    model: &'a str,
    task: &'static str,
    page: PageResponse,
    engine: EngineMetaResponse,
    regions: Vec<RegionResponse<'a>>,
    markdown: &'a str,
    usage: UsageResponse,
}

fn parse_response<'a>(
    service: &'a OcrService,
    task: OcrTask,
    info: &ImageInfo,
    page: &'a OcrPageOwned,
) -> ParseResponse<'a> {
    ParseResponse {
        object: "ocr.parse",
        model: service.model(),
        task: task.as_str(),
        page: PageResponse {
            width: info.width,
            height: info.height,
        },
        engine: engine_meta(),
        regions: page
            .regions
            .iter()
            .map(|region| RegionResponse {
                reading_order: region.reading_order,
                class_id: region.class_id,
                suggested_task: region.suggested_task.as_str(),
                score: region.score,
                bbox_xyxy: region.bbox_xyxy,
                quad_xy: region.quad_xy,
                is_rectified: region.is_rectified,
                text: region.text.as_str(),
                token_ids: region.token_ids.as_slice(),
            })
            .collect(),
        markdown: page.markdown.as_str(),
        usage: page.usage.into(),
    }
}

#[derive(Serialize)]
struct CropResponse<'a> {
    object: &'static str,
    model: &'a str,
    task: &'static str,
    engine: EngineMetaResponse,
    text: &'a str,
    token_ids: &'a [u32],
    usage: UsageResponse,
}

fn crop_response<'a>(
    service: &'a OcrService,
    task: OcrTask,
    crop: &'a OcrCropOwned,
) -> CropResponse<'a> {
    CropResponse {
        object: "ocr.crop",
        model: service.model(),
        task: task.as_str(),
        engine: engine_meta(),
        text: crop.text.as_str(),
        token_ids: crop.token_ids.as_slice(),
        usage: crop.usage.into(),
    }
}

// ---------------------------------------------------------------------------
// Paired native C ABI (wave17/ocr-abi/halomesh_ocr.h)
// ---------------------------------------------------------------------------

pub mod abi {
    //! Exact Rust layout of `wave17/ocr-abi/halomesh_ocr.h` (ABI v1).

    use super::*;

    pub const HM_OCR_ABI_VERSION: u32 = 1;
    pub const HM_OCR_DEFAULT_MIN_PIXELS: u32 = 112_896;
    pub const HM_OCR_DEFAULT_MAX_PIXELS: u32 = 1_003_520;
    pub const HM_OCR_SPOTTING_MAX_PIXELS: u32 = 1_605_632;
    pub const HM_OCR_DEFAULT_MAX_NEW_TOKENS: u32 = 4_096;
    pub const HM_OCR_DEFAULT_SPEC_DRAFT_K: u32 = 4;
    pub const HM_OCR_MAX_SPEC_DRAFT_K: u32 = 16;

    pub const HM_OCR_OK: c_int = 0;
    pub const HM_OCR_ERR_INVALID: c_int = -1;
    pub const HM_OCR_ERR_IO: c_int = -2;
    pub const HM_OCR_ERR_WEIGHTS: c_int = -3;
    pub const HM_OCR_ERR_MODEL: c_int = -4;
    pub const HM_OCR_ERR_OOM: c_int = -5;
    pub const HM_OCR_ERR_NUMERIC: c_int = -6;
    pub const HM_OCR_ERR_TIMEOUT: c_int = -7;
    pub const HM_OCR_ERR_CANCELLED: c_int = -8;
    pub const HM_OCR_ERR_UNSUPPORTED: c_int = -9;
    pub const HM_OCR_ERR_LAYOUT: c_int = -10;
    pub const HM_OCR_ERR_BUSY: c_int = -11;
    pub const HM_OCR_ERR_PURGE: c_int = -12;

    pub const HM_OCR_TASK_OCR: c_int = 0;
    pub const HM_OCR_TASK_TABLE: c_int = 1;
    pub const HM_OCR_TASK_FORMULA: c_int = 2;
    pub const HM_OCR_TASK_CHART: c_int = 3;
    pub const HM_OCR_TASK_SPOTTING: c_int = 4;
    pub const HM_OCR_TASK_SEAL: c_int = 5;

    pub const HM_OCR_PIXFMT_RGB8: c_int = 0;
    pub const HM_OCR_PIXFMT_ENCODED: c_int = 1;

    pub const HM_OCR_FLAG_NONE: u32 = 0;
    pub const HM_OCR_FLAG_ENABLE_SPECULATIVE: u32 = 1 << 0;
    pub const HM_OCR_FLAG_PACK_N32: u32 = 1 << 1;
    pub const HM_OCR_FLAG_MLOCK_WEIGHTS: u32 = 1 << 2;
    pub const HM_OCR_FLAG_BATCH_DECODE: u32 = 1 << 3;

    pub const HM_OCR_CROP_FLAG_NONE: u32 = 0;
    pub const HM_OCR_CROP_FLAG_CONVERT_OTSL_HTML: u32 = 1 << 0;
    pub const HM_OCR_CROP_FLAG_DISABLE_SPEC: u32 = 1 << 1;

    #[repr(C)]
    #[derive(Debug)]
    pub struct HmOcrEngine {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Debug)]
    pub struct HmOcrResult {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct HmOcrLayoutRegion {
        pub reading_order: u32,
        pub class_id: u32,
        pub suggested_task: c_int,
        pub score: f32,
        pub bbox_xyxy: [f32; 4],
        pub quad_xy: [f32; 8],
        pub is_rectified: u8,
        pub _reserved: [u8; 3],
        pub rectified_rgb: *const u8,
        pub rectified_width: u32,
        pub rectified_height: u32,
        pub rectified_stride: u32,
    }

    pub type HmOcrDetectPageFn = unsafe extern "C" fn(
        ctx: *mut c_void,
        owner_id: u64,
        rgb: *const u8,
        width: u32,
        height: u32,
        stride_bytes: u32,
        timeout_ms: u32,
        out_regions: *mut *const HmOcrLayoutRegion,
        out_count: *mut usize,
        out_token: *mut *mut c_void,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    pub type HmOcrReleaseRegionsFn = unsafe extern "C" fn(ctx: *mut c_void, token: *mut c_void);
    pub type HmOcrPurgeOwnerLayoutFn = unsafe extern "C" fn(
        ctx: *mut c_void,
        owner_id: u64,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct HmOcrLayoutVtable {
        pub abi_version: u32,
        pub struct_size: u32,
        pub ctx: *mut c_void,
        pub detect_page: Option<HmOcrDetectPageFn>,
        pub release_regions: Option<HmOcrReleaseRegionsFn>,
        pub purge_owner: Option<HmOcrPurgeOwnerLayoutFn>,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct HmOcrConfig {
        pub abi_version: u32,
        pub struct_size: u32,
        pub recognition_model_dir: *const c_char,
        pub dp_workers: u32,
        pub threads_per_worker: u32,
        pub max_in_flight_crops: u32,
        pub min_pixels: u32,
        pub max_pixels: u32,
        pub max_new_tokens: u32,
        pub default_timeout_ms: u32,
        pub flags: u32,
        pub speculative_draft_k: u32,
        pub dram_cap_gbps: f32,
        pub layout: *const HmOcrLayoutVtable,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct HmOcrModelInfo {
        pub file_size: u64,
        pub header_bytes: u64,
        pub payload_bytes: u64,
        pub total_tensors: u32,
        pub bf16_tensors: u32,
        pub preserved_tensors: u32,
        pub vision_layers: u32,
        pub vision_hidden: u32,
        pub llm_layers: u32,
        pub llm_hidden: u32,
        pub vocab_size: u32,
        pub min_pixels: u32,
        pub max_pixels: u32,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct HmOcrLayoutModelInfo {
        pub file_size: u64,
        pub header_bytes: u64,
        pub payload_bytes: u64,
        pub total_tensors: u32,
        pub f32_tensors: u32,
        pub i64_tensors: u32,
        pub active_f32_tensors: u32,
        pub dead_f32_tensors: u32,
        pub input_height: u32,
        pub input_width: u32,
        pub num_classes: u32,
        pub num_queries: u32,
        pub num_coords: u32,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct HmOcrReadiness {
        pub abi_version: u32,
        pub struct_size: u32,
        pub recognition_ready: u32,
        pub layout_attached: u32,
        pub layout_ready: u32,
        pub _reserved: u32,
        pub recognition: HmOcrModelInfo,
        pub layout: HmOcrLayoutModelInfo,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct HmOcrCropInput {
        pub struct_size: u32,
        pub task: c_int,
        pub format: c_int,
        pub data: *const u8,
        pub data_len: usize,
        pub width: u32,
        pub height: u32,
        pub stride_bytes: u32,
        pub max_new_tokens: u32,
        pub max_pixels_override: u32,
        pub flags: u32,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub struct HmOcrCropStats {
        pub status: c_int,
        pub resized_width: u32,
        pub resized_height: u32,
        pub grid_h: u32,
        pub grid_w: u32,
        pub visual_tokens: u32,
        pub prompt_tokens: u32,
        pub generated_tokens: u32,
        pub spec_proposed: u32,
        pub spec_accepted: u32,
        pub spec_verify_steps: u32,
        pub hit_eos: u8,
        pub hit_max_tokens: u8,
        pub hit_repetition_guard: u8,
        pub _reserved: u8,
        pub vision_ms: f64,
        pub prefill_ms: f64,
        pub decode_ms: f64,
    }

    pub type HmOcrAbiVersionFn = unsafe extern "C" fn() -> u32;
    pub type HmOcrStatusStringFn = unsafe extern "C" fn(c_int) -> *const c_char;
    pub type HmOcrValidateModelFn = unsafe extern "C" fn(
        recognition_model_dir: *const c_char,
        info: *mut HmOcrModelInfo,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    pub type HmOcrOpenFn = unsafe extern "C" fn(
        cfg: *const HmOcrConfig,
        out: *mut *mut HmOcrEngine,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    pub type HmOcrOpenNativeFn = unsafe extern "C" fn(
        cfg: *const HmOcrConfig,
        layout_model_dir: *const c_char,
        out: *mut *mut HmOcrEngine,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    pub type HmOcrCloseFn = unsafe extern "C" fn(engine: *mut HmOcrEngine);
    pub type HmOcrModelInfoFn =
        unsafe extern "C" fn(engine: *const HmOcrEngine, out: *mut HmOcrModelInfo) -> c_int;
    pub type HmOcrReadinessFn = unsafe extern "C" fn(
        engine: *const HmOcrEngine,
        out: *mut HmOcrReadiness,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    pub type HmOcrSetPacingFn = unsafe extern "C" fn(
        engine: *mut HmOcrEngine,
        dram_cap_gbps: f32,
        active_dp_workers: u32,
    ) -> c_int;
    pub type HmOcrRecognizeCropsFn = unsafe extern "C" fn(
        engine: *mut HmOcrEngine,
        owner_id: u64,
        crops: *const HmOcrCropInput,
        n_crops: usize,
        timeout_ms: u32,
        out_result: *mut *mut HmOcrResult,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    pub type HmOcrParsePageFn = unsafe extern "C" fn(
        engine: *mut HmOcrEngine,
        owner_id: u64,
        page_image: *const HmOcrCropInput,
        timeout_ms: u32,
        out_result: *mut *mut HmOcrResult,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    pub type HmOcrPurgeOwnerFn = unsafe extern "C" fn(
        engine: *mut HmOcrEngine,
        owner_id: u64,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    pub type HmOcrResultCountFn = unsafe extern "C" fn(res: *const HmOcrResult) -> usize;
    pub type HmOcrResultTextFn = unsafe extern "C" fn(
        res: *const HmOcrResult,
        index: usize,
        out_utf8: *mut *const c_char,
        out_len: *mut usize,
    ) -> c_int;
    pub type HmOcrResultTokensFn = unsafe extern "C" fn(
        res: *const HmOcrResult,
        index: usize,
        out_ids: *mut *const i32,
        out_count: *mut usize,
    ) -> c_int;
    pub type HmOcrResultStatsFn = unsafe extern "C" fn(
        res: *const HmOcrResult,
        index: usize,
        out_stats: *mut HmOcrCropStats,
    ) -> c_int;
    pub type HmOcrResultRegionFn = unsafe extern "C" fn(
        res: *const HmOcrResult,
        index: usize,
        out_region: *mut HmOcrLayoutRegion,
    ) -> c_int;
    pub type HmOcrResultFreeFn = unsafe extern "C" fn(res: *mut HmOcrResult);

    pub fn status_name(status: c_int) -> &'static str {
        match status {
            HM_OCR_OK => "HM_OCR_OK",
            HM_OCR_ERR_INVALID => "HM_OCR_ERR_INVALID",
            HM_OCR_ERR_IO => "HM_OCR_ERR_IO",
            HM_OCR_ERR_WEIGHTS => "HM_OCR_ERR_WEIGHTS",
            HM_OCR_ERR_MODEL => "HM_OCR_ERR_MODEL",
            HM_OCR_ERR_OOM => "HM_OCR_ERR_OOM",
            HM_OCR_ERR_NUMERIC => "HM_OCR_ERR_NUMERIC",
            HM_OCR_ERR_TIMEOUT => "HM_OCR_ERR_TIMEOUT",
            HM_OCR_ERR_CANCELLED => "HM_OCR_ERR_CANCELLED",
            HM_OCR_ERR_UNSUPPORTED => "HM_OCR_ERR_UNSUPPORTED",
            HM_OCR_ERR_LAYOUT => "HM_OCR_ERR_LAYOUT",
            HM_OCR_ERR_BUSY => "HM_OCR_ERR_BUSY",
            HM_OCR_ERR_PURGE => "HM_OCR_ERR_PURGE",
            _ => "HM_OCR_UNKNOWN_STATUS",
        }
    }

    unsafe extern "C" {
        pub fn hm_ocr_abi_version() -> u32;
        pub fn hm_ocr_status_string(status: c_int) -> *const c_char;
        pub fn hm_ocr_validate_model(
            recognition_model_dir: *const c_char,
            info: *mut HmOcrModelInfo,
            err: *mut c_char,
            err_len: usize,
        ) -> c_int;
        pub fn hm_ocr_open(
            cfg: *const HmOcrConfig,
            out: *mut *mut HmOcrEngine,
            err: *mut c_char,
            err_len: usize,
        ) -> c_int;
        pub fn hm_ocr_open_native(
            cfg: *const HmOcrConfig,
            layout_model_dir: *const c_char,
            out: *mut *mut HmOcrEngine,
            err: *mut c_char,
            err_len: usize,
        ) -> c_int;
        pub fn hm_ocr_close(engine: *mut HmOcrEngine);
        pub fn hm_ocr_model_info(engine: *const HmOcrEngine, out: *mut HmOcrModelInfo) -> c_int;
        pub fn hm_ocr_readiness(
            engine: *const HmOcrEngine,
            out: *mut HmOcrReadiness,
            err: *mut c_char,
            err_len: usize,
        ) -> c_int;
        pub fn hm_ocr_set_pacing(
            engine: *mut HmOcrEngine,
            dram_cap_gbps: f32,
            active_dp_workers: u32,
        ) -> c_int;
        pub fn hm_ocr_recognize_crops(
            engine: *mut HmOcrEngine,
            owner_id: u64,
            crops: *const HmOcrCropInput,
            n_crops: usize,
            timeout_ms: u32,
            out_result: *mut *mut HmOcrResult,
            err: *mut c_char,
            err_len: usize,
        ) -> c_int;
        pub fn hm_ocr_parse_page(
            engine: *mut HmOcrEngine,
            owner_id: u64,
            page_image: *const HmOcrCropInput,
            timeout_ms: u32,
            out_result: *mut *mut HmOcrResult,
            err: *mut c_char,
            err_len: usize,
        ) -> c_int;
        pub fn hm_ocr_purge_owner(
            engine: *mut HmOcrEngine,
            owner_id: u64,
            err: *mut c_char,
            err_len: usize,
        ) -> c_int;
        pub fn hm_ocr_result_count(res: *const HmOcrResult) -> usize;
        pub fn hm_ocr_result_text(
            res: *const HmOcrResult,
            index: usize,
            out_utf8: *mut *const c_char,
            out_len: *mut usize,
        ) -> c_int;
        pub fn hm_ocr_result_tokens(
            res: *const HmOcrResult,
            index: usize,
            out_ids: *mut *const i32,
            out_count: *mut usize,
        ) -> c_int;
        pub fn hm_ocr_result_stats(
            res: *const HmOcrResult,
            index: usize,
            out_stats: *mut HmOcrCropStats,
        ) -> c_int;
        pub fn hm_ocr_result_region(
            res: *const HmOcrResult,
            index: usize,
            out_region: *mut HmOcrLayoutRegion,
        ) -> c_int;
        pub fn hm_ocr_result_free(res: *mut HmOcrResult);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeOcrError {
    InvalidConfig(&'static str),
    AbiVersion { expected: u32, actual: u32 },
    Load(String),
    Open(c_int),
    ModelInfo(c_int),
    Readiness(c_int),
    ModelContract(&'static str),
    ResultInvalid(&'static str),
    EngineStatus(c_int),
    PurgeFailed(c_int),
}

impl fmt::Display for NativeOcrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid native OCR config: {message}"),
            Self::AbiVersion { expected, actual } => {
                write!(
                    f,
                    "OCR ABI version mismatch: expected {expected}, got {actual}"
                )
            }
            Self::Load(message) => write!(f, "cannot load OCR library: {message}"),
            Self::Open(status) => {
                write!(f, "OCR engine open failed: {}", abi::status_name(*status))
            }
            Self::ModelInfo(status) => {
                write!(f, "OCR model info failed: {}", abi::status_name(*status))
            }
            Self::Readiness(status) => {
                write!(
                    f,
                    "OCR readiness proof failed: {}",
                    abi::status_name(*status)
                )
            }
            Self::ModelContract(message) => {
                write!(f, "OCR model violates native contract: {message}")
            }
            Self::ResultInvalid(message) => {
                write!(f, "OCR engine returned invalid result: {message}")
            }
            Self::EngineStatus(status) => {
                write!(f, "OCR engine call failed: {}", abi::status_name(*status))
            }
            Self::PurgeFailed(status) => {
                write!(f, "OCR purge failed: {}", abi::status_name(*status))
            }
        }
    }
}

impl std::error::Error for NativeOcrError {}

/// Resolved function pointers for `halomesh_ocr.h` ABI v1. Every symbol is
/// required; a missing symbol fails closed.
#[derive(Clone, Copy)]
pub struct NativeOcrSymbols {
    pub abi_version: abi::HmOcrAbiVersionFn,
    pub status_string: abi::HmOcrStatusStringFn,
    pub validate_model: abi::HmOcrValidateModelFn,
    pub open: abi::HmOcrOpenFn,
    pub close: abi::HmOcrCloseFn,
    pub model_info: abi::HmOcrModelInfoFn,
    pub readiness: abi::HmOcrReadinessFn,
    pub set_pacing: abi::HmOcrSetPacingFn,
    pub recognize_crops: abi::HmOcrRecognizeCropsFn,
    pub parse_page: abi::HmOcrParsePageFn,
    pub purge_owner: abi::HmOcrPurgeOwnerFn,
    pub result_count: abi::HmOcrResultCountFn,
    pub result_text: abi::HmOcrResultTextFn,
    pub result_tokens: abi::HmOcrResultTokensFn,
    pub result_stats: abi::HmOcrResultStatsFn,
    pub result_region: abi::HmOcrResultRegionFn,
    pub result_free: abi::HmOcrResultFreeFn,
}

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;
const ERR_BUFFER_LEN: usize = 512;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
}

struct NativeLibrary {
    handle: *mut c_void,
}

// SAFETY: the handle is only used to resolve symbols during open and to
// `dlclose` on drop; engine calls go through copied function pointers.
unsafe impl Send for NativeLibrary {}
unsafe impl Sync for NativeLibrary {}

impl NativeLibrary {
    fn open(path: &str) -> Result<Self, NativeOcrError> {
        let cpath = CString::new(path)
            .map_err(|_| NativeOcrError::InvalidConfig("library path contains a NUL byte"))?;
        // SAFETY: `cpath` is NUL-terminated and valid for the call.
        let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            return Err(NativeOcrError::Load(last_dl_error()));
        }
        Ok(Self { handle })
    }

    fn symbol<T: Copy>(&self, name: &CStr) -> Result<T, NativeOcrError> {
        // SAFETY: handle is live and name is NUL-terminated.
        let raw = unsafe { dlsym(self.handle, name.as_ptr()) };
        if raw.is_null() {
            return Err(NativeOcrError::Load(last_dl_error()));
        }
        if size_of::<T>() != size_of::<*mut c_void>() {
            return Err(NativeOcrError::InvalidConfig(
                "function pointer width mismatch",
            ));
        }
        // SAFETY: `raw` is a function address from dlsym and sizes match.
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&raw) })
    }
}

impl Drop for NativeLibrary {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle came from dlopen and is closed exactly once.
            unsafe { dlclose(self.handle) };
        }
    }
}

fn last_dl_error() -> String {
    // SAFETY: dlerror returns null or a libc-owned NUL-terminated string.
    let raw = unsafe { dlerror() };
    if raw.is_null() {
        return "unknown dynamic loader error".to_owned();
    }
    // SAFETY: non-null pointer is a NUL-terminated string per dlerror(3).
    unsafe { CStr::from_ptr(raw) }
        .to_string_lossy()
        .into_owned()
}

impl NativeOcrSymbols {
    fn load(lib: &NativeLibrary) -> Result<Self, NativeOcrError> {
        Ok(Self {
            abi_version: lib.symbol(c"hm_ocr_abi_version")?,
            status_string: lib.symbol(c"hm_ocr_status_string")?,
            validate_model: lib.symbol(c"hm_ocr_validate_model")?,
            open: lib.symbol(c"hm_ocr_open")?,
            close: lib.symbol(c"hm_ocr_close")?,
            model_info: lib.symbol(c"hm_ocr_model_info")?,
            readiness: lib.symbol(c"hm_ocr_readiness")?,
            set_pacing: lib.symbol(c"hm_ocr_set_pacing")?,
            recognize_crops: lib.symbol(c"hm_ocr_recognize_crops")?,
            parse_page: lib.symbol(c"hm_ocr_parse_page")?,
            purge_owner: lib.symbol(c"hm_ocr_purge_owner")?,
            result_count: lib.symbol(c"hm_ocr_result_count")?,
            result_text: lib.symbol(c"hm_ocr_result_text")?,
            result_tokens: lib.symbol(c"hm_ocr_result_tokens")?,
            result_stats: lib.symbol(c"hm_ocr_result_stats")?,
            result_region: lib.symbol(c"hm_ocr_result_region")?,
            result_free: lib.symbol(c"hm_ocr_result_free")?,
        })
    }
}

#[derive(Debug, Clone)]
pub struct NativeOcrConfig {
    pub recognition_model_dir: String,
    pub dp_workers: u32,
    pub threads_per_worker: u32,
    pub max_in_flight_crops: u32,
    pub min_pixels: u32,
    pub max_pixels: u32,
    pub max_new_tokens: u32,
    pub default_timeout_ms: u32,
    pub flags: u32,
    pub speculative_draft_k: u32,
    pub dram_cap_gbps: f32,
}

impl Default for NativeOcrConfig {
    fn default() -> Self {
        Self {
            recognition_model_dir: String::new(),
            dp_workers: 0,
            threads_per_worker: 0,
            max_in_flight_crops: 0,
            min_pixels: 0,
            max_pixels: 0,
            max_new_tokens: 0,
            default_timeout_ms: 0,
            flags: 0,
            speculative_draft_k: 0,
            dram_cap_gbps: 0.0,
        }
    }
}

fn validate_layout_vtable(layout: &abi::HmOcrLayoutVtable) -> Result<(), NativeOcrError> {
    if layout.abi_version != abi::HM_OCR_ABI_VERSION
        || layout.struct_size != size_of::<abi::HmOcrLayoutVtable>() as u32
        || layout.detect_page.is_none()
        || layout.release_regions.is_none()
        || layout.purge_owner.is_none()
    {
        return Err(NativeOcrError::InvalidConfig(
            "layout vtable ABI/shape/callbacks do not match halomesh_ocr.h",
        ));
    }
    Ok(())
}

fn validate_native_model_info(info: &abi::HmOcrModelInfo) -> Result<(), NativeOcrError> {
    if info.total_tensors != 620 || info.bf16_tensors != 620 || info.preserved_tensors != 620 {
        return Err(NativeOcrError::ModelContract(
            "recognition model must preserve all 620 published BF16 tensors",
        ));
    }
    if info.file_size == 0
        || info.header_bytes == 0
        || info.payload_bytes == 0
        || info.vision_layers != 27
        || info.vision_hidden != 1_152
        || info.llm_layers != 18
        || info.llm_hidden != 1_024
        || info.vocab_size != 103_424
        || info.min_pixels != abi::HM_OCR_DEFAULT_MIN_PIXELS
        || info.max_pixels != abi::HM_OCR_DEFAULT_MAX_PIXELS
    {
        return Err(NativeOcrError::ModelContract(
            "recognition model is not the published PaddleOCR-VL-1.8 model",
        ));
    }
    Ok(())
}

fn validate_layout_model_info(info: &abi::HmOcrLayoutModelInfo) -> Result<(), NativeOcrError> {
    if info.file_size == 0
        || info.header_bytes == 0
        || info.payload_bytes == 0
        || info.total_tensors != 931
        || info.f32_tensors != 889
        || info.i64_tensors != 42
        || info.active_f32_tensors != 858
        || info.dead_f32_tensors != 31
        || info.input_height != 800
        || info.input_width != 800
        || info.num_classes != 25
        || info.num_queries != 300
        || info.num_coords != 10
    {
        return Err(NativeOcrError::ModelContract(
            "layout model is not the published PP-DocLayoutV4 F32 model",
        ));
    }
    Ok(())
}

fn validate_native_readiness(
    proof: &abi::HmOcrReadiness,
    queried: &abi::HmOcrModelInfo,
) -> Result<(), NativeOcrError> {
    if proof.abi_version != abi::HM_OCR_ABI_VERSION
        || proof.struct_size != size_of::<abi::HmOcrReadiness>() as u32
        || proof.recognition_ready != 1
        || proof.layout_attached != 1
        || proof.layout_ready != 1
        || proof._reserved != 0
    {
        return Err(NativeOcrError::ModelContract(
            "native readiness proof ABI or status flags are incomplete",
        ));
    }
    validate_native_model_info(&proof.recognition)?;
    validate_layout_model_info(&proof.layout)?;
    if proof.recognition != *queried {
        return Err(NativeOcrError::ModelContract(
            "readiness recognition metadata disagrees with hm_ocr_model_info",
        ));
    }
    Ok(())
}

struct NativeResultGuard {
    res: *mut abi::HmOcrResult,
    free: abi::HmOcrResultFreeFn,
}

impl Drop for NativeResultGuard {
    fn drop(&mut self) {
        if !self.res.is_null() {
            // SAFETY: result came from hm_ocr_parse_page/hm_ocr_recognize_crops
            // and is released exactly once by this guard.
            unsafe { (self.free)(self.res) };
        }
    }
}

enum NativeOpenMode {
    /// Caller-provided layout vtable for tests/static linking.
    Vtable(Option<abi::HmOcrLayoutVtable>),
    /// Additive `hm_ocr_open_native`: the native library validates and owns the
    /// F32 PP-DocLayoutV4 provider until `hm_ocr_close`; `cfg.layout` is NULL.
    LayoutModelDir {
        open_native: abi::HmOcrOpenNativeFn,
        layout_model_dir: String,
    },
}

/// Safe wrapper over the paired `halomesh_ocr.h` C ABI. Every nonzero status
/// is an error; page parse fails closed without the native F32 layout provider.
pub struct NativeOcrEngine {
    symbols: NativeOcrSymbols,
    engine: *mut abi::HmOcrEngine,
    model_name: String,
    layout_attached: bool,
    _layout: Option<Box<abi::HmOcrLayoutVtable>>,
    model_info: abi::HmOcrModelInfo,
    _library: Option<NativeLibrary>,
}

// SAFETY: halomesh_ocr.h exposes owner-scoped concurrent crop calls and an
// owner-scoped purge barrier; the opaque handle is otherwise only accessed via
// the C ABI functions. A vtable passed to `open` is owned by this wrapper; the
// native layout opened by `open_native` is owned by the C engine until close.
unsafe impl Send for NativeOcrEngine {}
unsafe impl Sync for NativeOcrEngine {}

impl fmt::Debug for NativeOcrEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeOcrEngine")
            .field("model_name", &self.model_name)
            .field("layout_attached", &self.layout_attached)
            .finish()
    }
}

impl NativeOcrEngine {
    pub fn open(
        lib_path: &str,
        model_name: &str,
        config: NativeOcrConfig,
        layout: Option<abi::HmOcrLayoutVtable>,
    ) -> Result<Self, NativeOcrError> {
        let library = NativeLibrary::open(lib_path)?;
        let symbols = NativeOcrSymbols::load(&library)?;
        Self::construct(
            Some(library),
            symbols,
            model_name,
            config,
            NativeOpenMode::Vtable(layout),
        )
    }

    /// Open through additive `hm_ocr_open_native`, which validates and owns
    /// the real native F32 PP-DocLayoutV4 provider and BF16 recognition model
    /// together. `cfg.layout` is always NULL on this path.
    pub fn open_native(
        lib_path: &str,
        model_name: &str,
        config: NativeOcrConfig,
        layout_model_dir: &str,
    ) -> Result<Self, NativeOcrError> {
        let library = NativeLibrary::open(lib_path)?;
        let symbols = NativeOcrSymbols::load(&library)?;
        let open_native: abi::HmOcrOpenNativeFn = library.symbol(c"hm_ocr_open_native")?;
        Self::construct(
            Some(library),
            symbols,
            model_name,
            config,
            NativeOpenMode::LayoutModelDir {
                open_native,
                layout_model_dir: layout_model_dir.to_owned(),
            },
        )
    }

    /// Construct from explicitly supplied symbols (static linking/tests).
    pub fn from_symbols(
        symbols: NativeOcrSymbols,
        model_name: &str,
        config: NativeOcrConfig,
        layout: Option<abi::HmOcrLayoutVtable>,
    ) -> Result<Self, NativeOcrError> {
        Self::construct(
            None,
            symbols,
            model_name,
            config,
            NativeOpenMode::Vtable(layout),
        )
    }

    /// Test/static-linking counterpart of [`Self::open_native`].
    pub fn from_symbols_native(
        symbols: NativeOcrSymbols,
        open_native: abi::HmOcrOpenNativeFn,
        model_name: &str,
        config: NativeOcrConfig,
        layout_model_dir: &str,
    ) -> Result<Self, NativeOcrError> {
        Self::construct(
            None,
            symbols,
            model_name,
            config,
            NativeOpenMode::LayoutModelDir {
                open_native,
                layout_model_dir: layout_model_dir.to_owned(),
            },
        )
    }

    fn construct(
        library: Option<NativeLibrary>,
        symbols: NativeOcrSymbols,
        model_name: &str,
        config: NativeOcrConfig,
        open_mode: NativeOpenMode,
    ) -> Result<Self, NativeOcrError> {
        let (layout, open_native, layout_model_c) = match open_mode {
            NativeOpenMode::Vtable(layout) => (layout.map(Box::new), None, None),
            NativeOpenMode::LayoutModelDir {
                open_native,
                layout_model_dir,
            } => {
                if layout_model_dir.is_empty() {
                    return Err(NativeOcrError::InvalidConfig(
                        "layout_model_dir is required",
                    ));
                }
                let layout_model_c = CString::new(layout_model_dir).map_err(|_| {
                    NativeOcrError::InvalidConfig("layout model directory contains a NUL byte")
                })?;
                (None, Some(open_native), Some(layout_model_c))
            }
        };
        if !valid_model_name(model_name) {
            return Err(NativeOcrError::InvalidConfig(
                "model name must be 1 to 128 printable ASCII characters",
            ));
        }
        if config.recognition_model_dir.is_empty() {
            return Err(NativeOcrError::InvalidConfig(
                "recognition_model_dir is required",
            ));
        }
        if config.speculative_draft_k > abi::HM_OCR_MAX_SPEC_DRAFT_K {
            return Err(NativeOcrError::InvalidConfig(
                "speculative_draft_k exceeds HM_OCR_MAX_SPEC_DRAFT_K",
            ));
        }
        if config.flags
            & !(abi::HM_OCR_FLAG_ENABLE_SPECULATIVE
                | abi::HM_OCR_FLAG_PACK_N32
                | abi::HM_OCR_FLAG_MLOCK_WEIGHTS
                | abi::HM_OCR_FLAG_BATCH_DECODE)
            != 0
        {
            return Err(NativeOcrError::InvalidConfig("unknown engine flag bit"));
        }
        if config.flags & abi::HM_OCR_FLAG_BATCH_DECODE != 0
            && config.flags & abi::HM_OCR_FLAG_ENABLE_SPECULATIVE != 0
        {
            return Err(NativeOcrError::InvalidConfig(
                "batch decode fast path is greedy-only; disable speculative decoding",
            ));
        }
        if !config.dram_cap_gbps.is_finite() || config.dram_cap_gbps < 0.0 {
            return Err(NativeOcrError::InvalidConfig(
                "dram_cap_gbps must be finite and non-negative",
            ));
        }
        if let Some(vtable) = &layout {
            validate_layout_vtable(vtable)?;
        }

        let actual = unsafe { (symbols.abi_version)() };
        if actual != abi::HM_OCR_ABI_VERSION {
            return Err(NativeOcrError::AbiVersion {
                expected: abi::HM_OCR_ABI_VERSION,
                actual,
            });
        }
        let model_dir = CString::new(config.recognition_model_dir.as_str())
            .map_err(|_| NativeOcrError::InvalidConfig("model directory contains a NUL byte"))?;
        let mut err = [0 as c_char; ERR_BUFFER_LEN];
        let mut info = abi::HmOcrModelInfo::default();
        let status = unsafe {
            (symbols.validate_model)(model_dir.as_ptr(), &mut info, err.as_mut_ptr(), err.len())
        };
        if status != abi::HM_OCR_OK {
            return Err(NativeOcrError::EngineStatus(status));
        }
        validate_native_model_info(&info)?;

        let layout_ptr = layout
            .as_ref()
            .map(|vtable| vtable.as_ref() as *const abi::HmOcrLayoutVtable)
            .unwrap_or(std::ptr::null());
        let c_cfg = abi::HmOcrConfig {
            abi_version: abi::HM_OCR_ABI_VERSION,
            struct_size: size_of::<abi::HmOcrConfig>() as u32,
            recognition_model_dir: model_dir.as_ptr(),
            dp_workers: config.dp_workers,
            threads_per_worker: config.threads_per_worker,
            max_in_flight_crops: config.max_in_flight_crops,
            min_pixels: config.min_pixels,
            max_pixels: config.max_pixels,
            max_new_tokens: config.max_new_tokens,
            default_timeout_ms: config.default_timeout_ms,
            flags: config.flags,
            speculative_draft_k: config.speculative_draft_k,
            dram_cap_gbps: config.dram_cap_gbps,
            layout: layout_ptr,
        };
        let mut engine: *mut abi::HmOcrEngine = std::ptr::null_mut();
        let status = if let Some(open_native) = open_native {
            debug_assert!(c_cfg.layout.is_null());
            let layout_model_dir = layout_model_c
                .as_ref()
                .expect("open_native requires validated layout_model_dir");
            // SAFETY: cfg and layout dir are valid NUL-terminated pointers for
            // the call; the C engine copies what it needs and owns the layout.
            unsafe {
                open_native(
                    &c_cfg,
                    layout_model_dir.as_ptr(),
                    &mut engine,
                    err.as_mut_ptr(),
                    err.len(),
                )
            }
        } else {
            // SAFETY: cfg and vtable (when present) are valid for the call.
            unsafe { (symbols.open)(&c_cfg, &mut engine, err.as_mut_ptr(), err.len()) }
        };
        if status != abi::HM_OCR_OK || engine.is_null() {
            if !engine.is_null() {
                // SAFETY: engine was returned by a successful-enough open call.
                unsafe { (symbols.close)(engine) };
            }
            return Err(if status != abi::HM_OCR_OK {
                NativeOcrError::Open(status)
            } else {
                NativeOcrError::ResultInvalid("open returned a null engine")
            });
        }
        let mut queried = abi::HmOcrModelInfo::default();
        let status = unsafe { (symbols.model_info)(engine, &mut queried) };
        if status != abi::HM_OCR_OK {
            // SAFETY: engine is a live handle from `open`.
            unsafe { (symbols.close)(engine) };
            return Err(NativeOcrError::ModelInfo(status));
        }
        if let Err(error) = validate_native_model_info(&queried) {
            // SAFETY: engine is a live handle from `open`.
            unsafe { (symbols.close)(engine) };
            return Err(error);
        }
        let mut layout_attached = layout.is_some();
        if open_native.is_some() {
            let mut proof = abi::HmOcrReadiness::default();
            let status =
                unsafe { (symbols.readiness)(engine, &mut proof, err.as_mut_ptr(), err.len()) };
            if status != abi::HM_OCR_OK {
                // SAFETY: engine is a live handle from `open`.
                unsafe { (symbols.close)(engine) };
                return Err(NativeOcrError::Readiness(status));
            }
            if let Err(error) = validate_native_readiness(&proof, &queried) {
                // SAFETY: engine is a live handle from `open`.
                unsafe { (symbols.close)(engine) };
                return Err(error);
            }
            layout_attached = true;
        }
        Ok(Self {
            symbols,
            engine,
            model_name: model_name.to_owned(),
            layout_attached,
            _layout: layout,
            model_info: queried,
            _library: library,
        })
    }

    pub fn model_info(&self) -> abi::HmOcrModelInfo {
        self.model_info
    }

    pub fn set_pacing(
        &self,
        dram_cap_gbps: f32,
        active_dp_workers: u32,
    ) -> Result<(), NativeOcrError> {
        if !dram_cap_gbps.is_finite() {
            return Err(NativeOcrError::InvalidConfig(
                "dram_cap_gbps must be finite",
            ));
        }
        let status =
            unsafe { (self.symbols.set_pacing)(self.engine, dram_cap_gbps, active_dp_workers) };
        if status != abi::HM_OCR_OK {
            return Err(NativeOcrError::EngineStatus(status));
        }
        Ok(())
    }

    fn timeout_ms(call: &OcrCall<'_>) -> Result<u32, OcrEngineError> {
        if call.cancel.load(Ordering::Acquire) {
            return Err(OcrEngineError::Cancelled);
        }
        let remaining = call.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(OcrEngineError::Cancelled);
        }
        Ok(remaining.as_millis().clamp(1, u32::MAX as u128) as u32)
    }

    fn status_error(status: c_int, parse_page: bool) -> OcrEngineError {
        debug_assert_ne!(status, abi::HM_OCR_OK);
        match status {
            abi::HM_OCR_ERR_TIMEOUT | abi::HM_OCR_ERR_CANCELLED => OcrEngineError::Cancelled,
            abi::HM_OCR_ERR_INVALID => OcrEngineError::InvalidRequest,
            abi::HM_OCR_ERR_UNSUPPORTED => {
                if parse_page {
                    OcrEngineError::LayoutUnavailable
                } else {
                    OcrEngineError::InvalidRequest
                }
            }
            abi::HM_OCR_ERR_LAYOUT => OcrEngineError::LayoutUnavailable,
            abi::HM_OCR_ERR_NUMERIC | abi::HM_OCR_ERR_PURGE => OcrEngineError::Failed,
            abi::HM_OCR_ERR_IO
            | abi::HM_OCR_ERR_WEIGHTS
            | abi::HM_OCR_ERR_MODEL
            | abi::HM_OCR_ERR_OOM
            | abi::HM_OCR_ERR_BUSY => OcrEngineError::Unavailable,
            _ => OcrEngineError::Failed,
        }
    }

    fn read_usage(
        symbols: NativeOcrSymbols,
        res: *const abi::HmOcrResult,
        index: usize,
    ) -> Result<(OcrUsage, usize), OcrEngineError> {
        let mut stats = abi::HmOcrCropStats::default();
        let status = unsafe { (symbols.result_stats)(res, index, &mut stats) };
        if status != abi::HM_OCR_OK {
            return Err(Self::status_error(status, false));
        }
        if stats.status != abi::HM_OCR_OK {
            return Err(Self::status_error(stats.status, false));
        }
        Ok((
            OcrUsage {
                input_tokens: u64::from(stats.prompt_tokens),
                visual_tokens: u64::from(stats.visual_tokens),
                output_tokens: u64::from(stats.generated_tokens),
            },
            stats.generated_tokens as usize,
        ))
    }

    fn read_text_and_tokens(
        symbols: NativeOcrSymbols,
        res: *const abi::HmOcrResult,
        index: usize,
    ) -> Result<(String, Vec<u32>), OcrEngineError> {
        let mut text_ptr: *const c_char = std::ptr::null();
        let mut text_len: usize = 0;
        let status = unsafe { (symbols.result_text)(res, index, &mut text_ptr, &mut text_len) };
        if status != abi::HM_OCR_OK {
            return Err(Self::status_error(status, false));
        }
        if text_len > 0 && text_ptr.is_null() {
            return Err(OcrEngineError::Failed);
        }
        let text_bytes = if text_len == 0 {
            Vec::new()
        } else {
            // SAFETY: engine guarantees `text_ptr[..text_len]` valid until free.
            unsafe { std::slice::from_raw_parts(text_ptr.cast::<u8>(), text_len) }.to_vec()
        };
        let text = String::from_utf8(text_bytes).map_err(|_| OcrEngineError::Failed)?;

        let mut ids_ptr: *const i32 = std::ptr::null();
        let mut ids_count: usize = 0;
        let status = unsafe { (symbols.result_tokens)(res, index, &mut ids_ptr, &mut ids_count) };
        if status != abi::HM_OCR_OK {
            return Err(Self::status_error(status, false));
        }
        if ids_count > 0 && ids_ptr.is_null() {
            return Err(OcrEngineError::Failed);
        }
        let mut token_ids = Vec::with_capacity(ids_count);
        if ids_count > 0 {
            // SAFETY: engine guarantees `ids_ptr[..ids_count]` valid until free.
            let ids = unsafe { std::slice::from_raw_parts(ids_ptr, ids_count) };
            for &id in ids {
                let id = u32::try_from(id).map_err(|_| OcrEngineError::Failed)?;
                token_ids.push(id);
            }
        }
        Ok((text, token_ids))
    }

    fn parse_crop_task(task: OcrTask) -> c_int {
        match task {
            OcrTask::Ocr => abi::HM_OCR_TASK_OCR,
            OcrTask::Table => abi::HM_OCR_TASK_TABLE,
            OcrTask::Formula => abi::HM_OCR_TASK_FORMULA,
            OcrTask::Chart => abi::HM_OCR_TASK_CHART,
            OcrTask::Spotting => abi::HM_OCR_TASK_SPOTTING,
            OcrTask::Seal => abi::HM_OCR_TASK_SEAL,
        }
    }

    fn parse_crop_task_rev(value: c_int) -> Result<OcrTask, OcrEngineError> {
        match value {
            abi::HM_OCR_TASK_OCR => Ok(OcrTask::Ocr),
            abi::HM_OCR_TASK_TABLE => Ok(OcrTask::Table),
            abi::HM_OCR_TASK_FORMULA => Ok(OcrTask::Formula),
            abi::HM_OCR_TASK_CHART => Ok(OcrTask::Chart),
            abi::HM_OCR_TASK_SPOTTING => Ok(OcrTask::Spotting),
            abi::HM_OCR_TASK_SEAL => Ok(OcrTask::Seal),
            _ => Err(OcrEngineError::Failed),
        }
    }
}

impl OcrEngine for NativeOcrEngine {
    fn capabilities(&self) -> OcrCapabilities {
        OcrCapabilities {
            available: true,
            model: self.model_name.clone(),
            execution: OcrExecution::Cpu,
            layout_precision: OcrPrecision::F32,
            recognition_precision: OcrPrecision::Bf16,
            native_weights: true,
            purge_supported: true,
            layout_attached: self.layout_attached,
            tasks: OcrTask::ALL.to_vec(),
        }
    }

    fn parse_page(
        &self,
        call: &OcrCall<'_>,
        request: &OcrParseRequest<'_>,
    ) -> Result<OcrEnginePage, OcrEngineError> {
        if call.owner == 0 {
            return Err(OcrEngineError::InvalidRequest);
        }
        if !self.layout_attached {
            return Err(OcrEngineError::LayoutUnavailable);
        }
        let timeout_ms = Self::timeout_ms(call)?;
        let input = abi::HmOcrCropInput {
            struct_size: size_of::<abi::HmOcrCropInput>() as u32,
            task: Self::parse_crop_task(request.task),
            format: abi::HM_OCR_PIXFMT_ENCODED,
            data: request.image.bytes.as_ptr(),
            data_len: request.image.bytes.len(),
            width: 0,
            height: 0,
            stride_bytes: 0,
            max_new_tokens: request.max_new_tokens,
            max_pixels_override: if request.task == OcrTask::Spotting {
                abi::HM_OCR_SPOTTING_MAX_PIXELS
            } else {
                0
            },
            flags: abi::HM_OCR_CROP_FLAG_NONE,
        };
        let mut result: *mut abi::HmOcrResult = std::ptr::null_mut();
        let mut err = [0 as c_char; ERR_BUFFER_LEN];
        let status = unsafe {
            (self.symbols.parse_page)(
                self.engine,
                u64::from(call.owner),
                &input,
                timeout_ms,
                &mut result,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if status != abi::HM_OCR_OK {
            if !result.is_null() {
                // SAFETY: release any partial result returned on failure.
                unsafe { (self.symbols.result_free)(result) };
            }
            return Err(Self::status_error(status, true));
        }
        if result.is_null() {
            return Err(OcrEngineError::Failed);
        }
        let guard = NativeResultGuard {
            res: result,
            free: self.symbols.result_free,
        };
        let count = unsafe { (self.symbols.result_count)(guard.res) };
        if count > 65_536 {
            return Err(OcrEngineError::Failed);
        }
        let mut regions = Vec::with_capacity(count);
        let mut usage = OcrUsage::default();
        for index in 0..count {
            let mut region = abi::HmOcrLayoutRegion {
                reading_order: 0,
                class_id: 0,
                suggested_task: 0,
                score: 0.0,
                bbox_xyxy: [0.0; 4],
                quad_xy: [0.0; 8],
                is_rectified: 0,
                _reserved: [0; 3],
                rectified_rgb: std::ptr::null(),
                rectified_width: 0,
                rectified_height: 0,
                rectified_stride: 0,
            };
            let status = unsafe { (self.symbols.result_region)(guard.res, index, &mut region) };
            if status != abi::HM_OCR_OK {
                return Err(Self::status_error(status, true));
            }
            if region.is_rectified > 1 {
                return Err(OcrEngineError::Failed);
            }
            let suggested_task = Self::parse_crop_task_rev(region.suggested_task)?;
            let (text, token_ids) = Self::read_text_and_tokens(self.symbols, guard.res, index)?;
            let (region_usage, counted_tokens) = Self::read_usage(self.symbols, guard.res, index)?;
            if counted_tokens != token_ids.len() {
                return Err(OcrEngineError::Failed);
            }
            usage.input_tokens = usage.input_tokens.saturating_add(region_usage.input_tokens);
            usage.visual_tokens = usage
                .visual_tokens
                .saturating_add(region_usage.visual_tokens);
            usage.output_tokens = usage
                .output_tokens
                .saturating_add(region_usage.output_tokens);
            regions.push(OcrEngineRegion {
                reading_order: region.reading_order,
                class_id: region.class_id,
                suggested_task,
                score: region.score,
                bbox_xyxy: region.bbox_xyxy,
                quad_xy: region.quad_xy,
                is_rectified: region.is_rectified == 1,
                text,
                token_ids,
            });
        }
        regions.sort_by_key(|region| region.reading_order);
        let mut markdown = String::new();
        for (index, region) in regions.iter().enumerate() {
            if index > 0 {
                markdown.push_str("\n\n");
            }
            markdown.push_str(&region.text);
        }
        Ok(OcrEnginePage {
            regions,
            markdown,
            usage,
        })
    }

    fn recognize_crop(
        &self,
        call: &OcrCall<'_>,
        request: &OcrCropRequest<'_>,
    ) -> Result<OcrEngineCrop, OcrEngineError> {
        if call.owner == 0 {
            return Err(OcrEngineError::InvalidRequest);
        }
        let timeout_ms = Self::timeout_ms(call)?;
        let input = abi::HmOcrCropInput {
            struct_size: size_of::<abi::HmOcrCropInput>() as u32,
            task: Self::parse_crop_task(request.task),
            format: abi::HM_OCR_PIXFMT_ENCODED,
            data: request.image.bytes.as_ptr(),
            data_len: request.image.bytes.len(),
            width: 0,
            height: 0,
            stride_bytes: 0,
            max_new_tokens: request.max_new_tokens,
            max_pixels_override: if request.task == OcrTask::Spotting {
                abi::HM_OCR_SPOTTING_MAX_PIXELS
            } else {
                0
            },
            flags: abi::HM_OCR_CROP_FLAG_NONE,
        };
        let mut result: *mut abi::HmOcrResult = std::ptr::null_mut();
        let mut err = [0 as c_char; ERR_BUFFER_LEN];
        let status = unsafe {
            (self.symbols.recognize_crops)(
                self.engine,
                u64::from(call.owner),
                &input,
                1,
                timeout_ms,
                &mut result,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if status != abi::HM_OCR_OK {
            if !result.is_null() {
                // SAFETY: release any partial result returned on failure.
                unsafe { (self.symbols.result_free)(result) };
            }
            return Err(Self::status_error(status, false));
        }
        if result.is_null() {
            return Err(OcrEngineError::Failed);
        }
        let guard = NativeResultGuard {
            res: result,
            free: self.symbols.result_free,
        };
        let count = unsafe { (self.symbols.result_count)(guard.res) };
        if count != 1 {
            return Err(OcrEngineError::Failed);
        }
        let (text, token_ids) = Self::read_text_and_tokens(self.symbols, guard.res, 0)?;
        let (usage, counted_tokens) = Self::read_usage(self.symbols, guard.res, 0)?;
        if counted_tokens != token_ids.len() {
            return Err(OcrEngineError::Failed);
        }
        Ok(OcrEngineCrop {
            text,
            token_ids,
            usage,
        })
    }

    fn purge_owner(&self, owner: u32, scopes: &[u64]) -> Result<OcrPurgeAck, OcrEngineError> {
        if owner == 0 {
            return Err(OcrEngineError::InvalidRequest);
        }
        let mut err = [0 as c_char; ERR_BUFFER_LEN];
        let status = unsafe {
            (self.symbols.purge_owner)(self.engine, u64::from(owner), err.as_mut_ptr(), err.len())
        };
        if status != abi::HM_OCR_OK {
            return Err(OcrEngineError::Failed);
        }
        Ok(OcrPurgeAck {
            owner,
            scopes: scopes.to_vec(),
            scrubbed: true,
        })
    }
}

impl Drop for NativeOcrEngine {
    fn drop(&mut self) {
        if !self.engine.is_null() {
            // SAFETY: engine came from hm_ocr_open and is closed exactly once.
            unsafe { (self.symbols.close)(self.engine) };
            self.engine = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_scope_word_is_remapped() {
        assert_eq!(remap_scope(0), 1);
        assert_eq!(remap_scope(1), 1);
        assert_eq!(remap_scope(u64::MAX), u64::MAX);
        let scope = ocr_scope_hash(7, "ocr-model", &[3u8; 32]);
        assert_ne!(scope, 0);
        assert_ne!(scope, ocr_scope_hash(8, "ocr-model", &[3u8; 32]));
        assert_ne!(scope, ocr_scope_hash(7, "other-model", &[3u8; 32]));
    }

    #[test]
    fn scrubbing_zeroes_buffers() {
        let mut bytes = vec![0xAB; 64];
        scrub_bytes(&mut bytes);
        assert!(bytes.iter().all(|byte| *byte == 0));
        let mut words = vec![u32::MAX; 16];
        scrub_u32s(&mut words);
        assert!(words.iter().all(|word| *word == 0));
    }

    #[test]
    fn header_parsers_reject_malformed_and_accept_valid() {
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        png.extend_from_slice(&[0, 0, 0, 13]);
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&640u32.to_be_bytes());
        png.extend_from_slice(&480u32.to_be_bytes());
        let info = parse_image_info(&png).expect("png header");
        assert_eq!(
            (info.format, info.width, info.height),
            (OcrImageFormat::Png, 640, 480)
        );
        assert!(parse_image_info(&png[..16]).is_err());

        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08];
        jpeg.extend_from_slice(&720u16.to_be_bytes());
        jpeg.extend_from_slice(&1280u16.to_be_bytes());
        jpeg.extend_from_slice(&[
            0x03, 0x01, 0x11, 0x00, 0x02, 0x11, 0x00, 0x03, 0x11, 0x00, 0x00,
        ]);
        let info = parse_image_info(&jpeg).expect("jpeg header");
        assert_eq!(
            (info.format, info.width, info.height),
            (OcrImageFormat::Jpeg, 1280, 720)
        );
        assert!(parse_image_info(&[0xFF, 0xD8]).is_err());
    }
}
