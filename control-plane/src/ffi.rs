//! Thin `extern "C"` ABI v2 boundary, ownership-safe bounded token channel,
//! Tool Armor post-emission hook, and the audio worker seam.
//!
//! Kernels are a separate component. Production selects `FfiBackend` with a
//! linked C ABI function table; when no backend is linked the request fails
//! closed (`BackendError::Unavailable`) instead of silently using the mock.

use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::io::{self, Write};
use std::mem::{offset_of, size_of};
use std::os::fd::{AsRawFd, FromRawFd};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use sha2::{Digest, Sha256};
use tokio::sync::{Notify, mpsc};

/// Proof that a batch passed `Scheduler` admission (`halomesh_core::dispatch_gate`,
/// `seq_try_admit`, `choose_prefill_chunk`, and `MemoryBudget::try_reserve`).
/// Constructible only inside `crate::scheduler`, preventing safe callers from
/// invoking `Backend::submit_batch` without passing the verified guards.
#[derive(Debug)]
pub struct DispatchTicket {
    pub(crate) _private: (),
}

pub const HM_ENGINE_ABI_VERSION: u32 = 2;
pub const HM_ENGINE_WORLD_SIZE: u16 = 3;
pub const HM_STEP_MAX_SLOTS: usize = 64;
pub const HM_STEP_PAGE_MAP: usize = 4;
pub const HM_STEP_INLINE_TOKENS: usize = 64;
pub const HM_STEP_PREFETCH_ROWS: usize = 48;
pub const HM_STEP_PREFILL_RING_TOKENS: usize = 4096;
pub const HM_KV_PAGE_BYTES: u32 = 113_920;
pub const HM_KV_PAGE_SLOTS: u32 = 37_701;
pub const HM_STEP_SLOT_DONE: u32 = u32::MAX;
pub const HM_STEP_KIND_DECODE: u8 = 0;
pub const HM_STEP_KIND_PREFILL: u8 = 1;
pub const HM_STEP_KIND_VERIFY: u8 = 2;
pub const HM_STEP_KIND_CANCEL: u8 = 3;
pub const HM_STEP_FLAG_EMIT: u8 = 1;
pub const HM_STEP_FLAG_FIRST_PREFILL: u8 = 2;
pub const HM_STEP_FLAG_LAST_CHUNK: u8 = 4;
pub const HM_TOKEN_FLAG_FINAL: u32 = 2;
pub const HM_BATCH_FLAG_PREFILL_RING: u16 = 2;
pub const HM_PREFILL_RING_SLOT: u32 = 0;
pub const HM_PREFILL_RING_CHUNK: usize = 512;
/// Lower bound for a mixed prefill+decode chunk; shorter chunks stop
/// amortizing MoE weight reads across the active decode slots.
pub const HM_MIXED_PREFILL_CHUNK_MIN: usize = 64;
/// Default mixed prefill+decode chunk. Keeps the prefill share of a mixed
/// step short enough that active decoders keep low tail latency.
pub const DEFAULT_MIXED_PREFILL_CHUNK: usize = 256;
/// Larger text-only prefill chunk used when no other sequence is actively
/// decoding, amortizing MoE expert reads 4x on long prompts (4K..1M).
pub const HM_PREFILL_RING_CHUNK_SOLO: usize = HM_STEP_PREFILL_RING_TOKENS;
/// Live cross-request prefix reuse granularity and minimum prompt length.
pub const HM_LIVE_PREFIX_GRANULARITY: u32 = 128;
pub const HM_LIVE_PREFIX_MIN_TOKENS: usize = 129;
const PREFIX_SCOPE_DOMAIN: &[u8] = b"halomesh-prefix-v1";
pub const HM_RUNTIME_ABI_VERSION: u32 = 2;
pub const HM_ENGINE_WORLD_RANK: u32 = 0;
pub const HM_ARMOR_MAX_CALLS: usize = 8;
pub const DEFAULT_MAX_BATCH_SEQS: usize = 32;
const HM_ENGINE_E_RDMA: c_int = 4;
const HM_ARMOR_OK: c_int = 0;
const HM_ARMOR_ERR_TIMEOUT: c_int = -3;
const HM_ARMOR_ALLOW: c_int = 0;
const HM_ARMOR_SOFT_DENY: c_int = 1;
const HM_ARMOR_FABRIC_IDLE: c_int = 0;
const HM_AUDIO_OK: c_int = 0;
const HM_AUDIO_ERR_NPU_UNAVAILABLE: c_int = -2;
const HM_AUDIO_VERBATIM: c_int = 0;
const AUDIO_TEXT_CAP: usize = 64 * 1024;
const ARMOR_REASON_CAP: usize = 192;

fn status_is_fatal(status: c_int) -> bool {
    status <= -4 || status == HM_ENGINE_E_RDMA
}

/// One slot of one lockstep step (48 bytes, pointer-free).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HmStepSlot {
    pub seq_id: u32,
    pub pos: u32,
    pub token_offset: u16,
    pub token_count: u16,
    pub kind: u8,
    pub flags: u8,
    pub reserved0: u16,
    pub kv_page_cur: u32,
    pub kv_tok_in_page: u16,
    pub reserved1: u16,
    pub new_pages: [u32; HM_STEP_PAGE_MAP],
    pub reserved2: u64,
}

impl HmStepSlot {
    pub fn empty() -> Self {
        Self {
            seq_id: 0,
            pos: 0,
            token_offset: 0,
            token_count: 0,
            kind: HM_STEP_KIND_CANCEL,
            flags: 0,
            reserved0: 0,
            kv_page_cur: HM_STEP_SLOT_DONE,
            kv_tok_in_page: 0,
            reserved1: 0,
            new_pages: [HM_STEP_SLOT_DONE; HM_STEP_PAGE_MAP],
            reserved2: 0,
        }
    }
}

/// Lockstep step descriptor sent identically to all ranks (3576 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HmStepBatch {
    pub step_id: u64,
    pub abi_version: u32,
    pub world_size: u16,
    pub flags: u16,
    pub n_slots: u32,
    /// Explicit zeroed ABI word at byte 20 (C `reserved0`).
    pub reserved0: u32,
    pub kv_generation: u64,
    pub tree_mask_lo: u32,
    pub tree_mask_hi: u32,
    pub n_inline_tokens: u32,
    pub token_ring_slot: u32,
    pub token_ring_offset: u32,
    pub token_ring_count: u32,
    pub prefetch_rows: [u32; HM_STEP_PREFETCH_ROWS],
    pub slots: [HmStepSlot; HM_STEP_MAX_SLOTS],
    pub inline_tokens: [u32; HM_STEP_INLINE_TOKENS],
}

impl HmStepBatch {
    pub fn empty(step_id: u64) -> Self {
        Self {
            step_id,
            abi_version: HM_ENGINE_ABI_VERSION,
            world_size: HM_ENGINE_WORLD_SIZE,
            flags: 0,
            n_slots: 0,
            reserved0: 0,
            kv_generation: 0,
            tree_mask_lo: 0,
            tree_mask_hi: 0,
            n_inline_tokens: 0,
            token_ring_slot: 0,
            token_ring_offset: 0,
            token_ring_count: 0,
            prefetch_rows: [0; HM_STEP_PREFETCH_ROWS],
            slots: [HmStepSlot::empty(); HM_STEP_MAX_SLOTS],
            inline_tokens: [0; HM_STEP_INLINE_TOKENS],
        }
    }
}

/// Streaming token event delivered on the orchestrator thread.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HmTokenEvent {
    pub seq_id: u32,
    pub token_id: u32,
    pub index: u32,
    pub flags: u32,
    pub step_id: u64,
    pub text: *const u8,
    pub text_len: u32,
    pub reserved: u32,
}

pub type HmTokenCb = unsafe extern "C" fn(ctx: *mut c_void, event: *const HmTokenEvent) -> i32;

pub type HmStepBatchFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    cb_ctx: *mut c_void,
) -> i32;

const _: () = assert!(size_of::<HmStepSlot>() == 48);
const _: () = assert!(offset_of!(HmStepSlot, new_pages) == 24);
const _: () = assert!(offset_of!(HmStepSlot, reserved2) == 40);
const _: () = assert!(size_of::<HmStepBatch>() == 3576);
const _: () = assert!(offset_of!(HmStepBatch, reserved0) == 20);
const _: () = assert!(offset_of!(HmStepBatch, kv_generation) == 24);
const _: () = assert!(offset_of!(HmStepBatch, slots) == 248);
const _: () = assert!(offset_of!(HmStepBatch, inline_tokens) == 3320);
const _: () = assert!(std::mem::align_of::<HmStepBatch>() == 8);
const _: () = assert!(size_of::<HmTokenEvent>() == 40);
const _: () =
    assert!(HM_KV_PAGE_SLOTS as u64 * HM_KV_PAGE_BYTES as u64 <= 4u64 * 1024 * 1024 * 1024);

/// C ABI: `hm_runtime_link_cfg_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HmRuntimeLinkCfg {
    pub dev_name: *const c_char,
    pub netdev: *const c_char,
    pub local_ip: *const c_char,
    pub peer_ip: *const c_char,
    pub peer_id: u32,
    pub gid_index: u8,
    pub port_num: u8,
    pub reserved: u16,
}

/// C ABI: `hm_runtime_fabric_config_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HmRuntimeFabricConfig {
    pub abi_version: u32,
    pub node_id: u32,
    pub qps_per_peer: u32,
    pub timeout_ms: u32,
    pub key_path: *const c_char,
    pub links: [HmRuntimeLinkCfg; 2],
    pub engram_layer1_path: *const c_char,
    pub engram_layer14_path: *const c_char,
    pub engram_token_map_path: *const c_char,
    pub engram_hot_bytes: u64,
}

/// C ABI: `hm_runtime_image_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HmRuntimeImage {
    pub bytes: *const u8,
    pub byte_len: u64,
    pub media_type: *const c_char,
    pub seq_id: u32,
    pub image_index: u32,
}

/// C ABI: `hm_runtime_sample_params_t`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HmRuntimeSampleParams {
    pub seq_id: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: u64,
    pub max_tokens: u32,
    pub eos_token_id: u32,
    pub flags: u32,
}

/// C ABI: `hm_engine_config_t`.
#[repr(C)]
pub struct HmEngineConfig {
    pub abi_version: u32,
    pub rank: u32,
    pub world_size: u32,
    pub reserved0: u32,
    pub kv_pool_bytes: u64,
    pub hot_cache_bytes: u64,
    pub load_queue_depth: u32,
    pub reserved1: u32,
    pub index_path: *const c_char,
    pub tokenizer_path: *const c_char,
}

/// C ABI: `hm_load_shards_req_t`.
#[repr(C)]
pub struct HmLoadShardsReq {
    pub text_path: *const c_char,
    pub mtp_path: *const c_char,
    pub vision_path: *const c_char,
    pub expected_bytes: [u64; 3],
    pub text_role: u32,
    pub mtp_role: u32,
    pub vision_role: u32,
    pub verify_blake3: u32,
}

/// C ABI: `hm_load_shards_out_t`.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct HmLoadShardsOut {
    pub resident_bytes: u64,
    pub nvme_read_bytes: u64,
    pub elapsed_ns: u64,
    pub per_file_ns: [u64; 3],
    pub files_loaded: u32,
    pub verify_ok: u32,
    pub error_stage: u32,
    pub error_file: u32,
    pub error_tensor_id: u64,
    pub vocab_size: u32,
    pub eos_token_id: u32,
    pub bos_token_id: u32,
    pub pad_token_id: u32,
}

/// C ABI: `hm_armor_config_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HmArmorConfig {
    pub model_dir: *const c_char,
    pub timeout_ms: u32,
    pub threads: u32,
    pub mlock_weights: u32,
    pub max_tokens: u32,
    pub danger_allow_below: f32,
    pub explicit_allow_at_least: f32,
}

/// C ABI: `hm_armor_tool_call_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HmArmorToolCall {
    pub call_id: *const c_char,
    pub tool: *const c_char,
    pub arguments_json: *const c_char,
}

/// C ABI: `hm_armor_call_verdict_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HmArmorCallVerdict {
    pub verdict: c_int,
    pub danger_p: f32,
    pub explicit_p: f32,
    pub reason: [c_char; ARMOR_REASON_CAP],
}

/// C ABI: `hm_audio_config_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HmAudioConfig {
    pub model_dir: *const c_char,
    pub npu_backend_lib: *const c_char,
    pub device_path: *const c_char,
}

/// C ABI: `hm_audio_options_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HmAudioOptions {
    pub language: *const c_char,
    pub transcript_mode: c_int,
}

const _: () = assert!(size_of::<HmRuntimeLinkCfg>() == 40);
const _: () = assert!(size_of::<HmRuntimeFabricConfig>() == 136);
const _: () = assert!(size_of::<HmRuntimeImage>() == 32);
const _: () = assert!(size_of::<HmRuntimeSampleParams>() == 40);
const _: () = assert!(size_of::<HmEngineConfig>() == 56);
const _: () = assert!(size_of::<HmLoadShardsReq>() == 64);
const _: () = assert!(size_of::<HmLoadShardsOut>() == 88);
const _: () = assert!(size_of::<HmArmorConfig>() == 32);
const _: () = assert!(size_of::<HmArmorToolCall>() == 24);
const _: () = assert!(size_of::<HmArmorCallVerdict>() == 204);
const _: () = assert!(size_of::<HmAudioConfig>() == 24);
const _: () = assert!(size_of::<HmAudioOptions>() == 16);

pub type HmEngineCreateFn =
    unsafe extern "C" fn(cfg: *const HmEngineConfig, out: *mut *mut c_void) -> c_int;
pub type HmEngineDestroyFn = unsafe extern "C" fn(engine: *mut c_void);
pub type HmEngineLoadShardsFn = unsafe extern "C" fn(
    engine: *mut c_void,
    req: *const HmLoadShardsReq,
    out: *mut HmLoadShardsOut,
) -> c_int;
pub type HmEngineConnectFabricFn =
    unsafe extern "C" fn(engine: *mut c_void, cfg: *const HmRuntimeFabricConfig) -> c_int;
pub type HmStagePrefillTokensFn = unsafe extern "C" fn(
    engine: *mut c_void,
    ring_slot: u32,
    tokens: *const u32,
    count: u32,
) -> c_int;
pub type HmSetSeqImagesFn = unsafe extern "C" fn(
    engine: *mut c_void,
    seq_id: u32,
    images: *const HmRuntimeImage,
    n_images: u32,
) -> c_int;
pub type HmSetSeqSamplingFn =
    unsafe extern "C" fn(engine: *mut c_void, params: *const HmRuntimeSampleParams) -> c_int;
pub type AttachPrefixFn = unsafe extern "C" fn(
    engine: *mut c_void,
    seq_id: u32,
    scope_hash: u64,
    tokens: *const u32,
    token_count: u32,
    out_matched_tokens: *mut u32,
) -> c_int;
pub type HmArmorOpenFn = unsafe extern "C" fn(
    cfg: *const HmArmorConfig,
    out: *mut *mut c_void,
    err: *mut c_char,
    err_len: usize,
) -> c_int;
pub type HmArmorCloseFn = unsafe extern "C" fn(armor: *mut c_void);
pub type HmArmorSetFabricStateFn = unsafe extern "C" fn(armor: *mut c_void, state: c_int);
pub type HmArmorGuardToolCallsFn = unsafe extern "C" fn(
    armor: *mut c_void,
    trusted_user_request: *const c_char,
    calls: *const HmArmorToolCall,
    n_calls: usize,
    out: *mut HmArmorCallVerdict,
    timeout_ms: u32,
    err: *mut c_char,
    err_len: usize,
) -> c_int;
pub type HmAudioWorkerOpenFn = unsafe extern "C" fn(
    cfg: *const HmAudioConfig,
    out: *mut *mut c_void,
    err: *mut c_char,
    err_len: usize,
) -> c_int;
pub type HmAudioWorkerCloseFn = unsafe extern "C" fn(worker: *mut c_void);
pub type HmAudioTranscribeWavFn = unsafe extern "C" fn(
    worker: *mut c_void,
    wav_path: *const c_char,
    opts: *const HmAudioOptions,
    out_text: *mut c_char,
    out_text_len: usize,
    out_text_used: *mut usize,
    err: *mut c_char,
    err_len: usize,
) -> c_int;

pub const TOKEN_TEXT_CAP: usize = 256;
pub const TOKEN_RING_CAP: usize = 4096;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TokenFrame {
    pub seq_id: u32,
    pub token_id: u32,
    pub index: u32,
    pub flags: u32,
    pub text_len: u32,
    pub text: [u8; TOKEN_TEXT_CAP],
}

impl Default for TokenFrame {
    fn default() -> Self {
        Self {
            seq_id: 0,
            token_id: 0,
            index: 0,
            flags: 0,
            text_len: 0,
            text: [0; TOKEN_TEXT_CAP],
        }
    }
}

impl TokenFrame {
    pub fn text(&self) -> &str {
        let len = (self.text_len as usize).min(TOKEN_TEXT_CAP);
        std::str::from_utf8(&self.text[..len]).unwrap_or("")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageRecord {
    pub digest: [u8; 32],
    pub media_type: String,
    pub data: Vec<u8>,
    pub detail: Option<String>,
}

/// Bounded producer/consumer token channel. `try_send` from the engine
/// callback never blocks; a single `mpsc::Receiver` is taken by the SSE stream.
pub struct TokenPipe {
    sender: mpsc::Sender<TokenFrame>,
    receiver: Mutex<Option<mpsc::Receiver<TokenFrame>>>,
    pub wake: Notify,
    pub done: AtomicBool,
    pub overflow: AtomicBool,
    pub result: Mutex<Option<Result<BatchResult, BackendError>>>,
}

impl TokenPipe {
    pub fn new() -> Arc<Self> {
        let (sender, receiver) = mpsc::channel(TOKEN_RING_CAP);
        Arc::new(Self {
            sender,
            receiver: Mutex::new(Some(receiver)),
            wake: Notify::new(),
            done: AtomicBool::new(false),
            overflow: AtomicBool::new(false),
            result: Mutex::new(None),
        })
    }

    /// Take the unique consumer end of this channel (once per stream).
    pub fn take_receiver(&self) -> Option<mpsc::Receiver<TokenFrame>> {
        self.receiver.lock().ok()?.take()
    }

    pub fn push_frame(&self, frame: TokenFrame) -> bool {
        match self.sender.try_send(frame) {
            Ok(()) => {
                self.wake.notify_one();
                true
            }
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.overflow.store(true, Ordering::Release);
                self.wake.notify_one();
                false
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                self.wake.notify_one();
                false
            }
        }
    }

    pub fn finish(&self, result: Result<BatchResult, BackendError>) {
        if let Ok(mut guard) = self.result.lock() {
            *guard = Some(result);
        }
        self.done.store(true, Ordering::Release);
        self.wake.notify_one();
    }

    pub fn take_result(&self) -> Option<Result<BatchResult, BackendError>> {
        self.result.lock().ok()?.take()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    Unavailable,
    Rejected(String),
    TimedOut,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixAttach {
    pub matched_tokens: u32,
    pub page_ids: Vec<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
        }
    }
}

/// Stable 64-bit model identifier used by both software prefix caching and
/// live engine prefix scoping.
pub fn model_scope_id(model: &str) -> u64 {
    let hash = blake3::hash(model.as_bytes());
    let bytes = hash.as_bytes();
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

/// Per-user/model/tokenizer scope hash for live engine prefix reuse. Fixed-width
/// field encoding keeps the SHA-256 preimage unambiguous.
pub fn prefix_scope_hash(user_id: u32, model_id: u64, tokenizer_fingerprint: &[u8; 32]) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(PREFIX_SCOPE_DOMAIN);
    hasher.update(user_id.to_le_bytes());
    hasher.update(model_id.to_le_bytes());
    hasher.update(tokenizer_fingerprint);
    let digest = hasher.finalize();
    let mut out = [0u8; 8];
    out.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(out)
}

#[derive(Debug, Clone)]
pub struct BatchRequest {
    pub user_id: u32,
    pub scope_hash: u64,
    pub model: String,
    pub input_tokens: Vec<u32>,
    pub max_tokens: u32,
    pub sampling: SamplingParams,
    pub armor_enabled: bool,
    pub prefix: Option<PrefixAttach>,
    pub seed: Option<u64>,
    pub cancel: Arc<AtomicBool>,
    pub prefill_chunk: u32,
    pub images: Vec<ImageRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchResult {
    pub output_text: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_hit_tokens: u64,
    pub finish_reason: FinishReason,
}

pub trait TokenSink: Send + Sync {
    fn emit(&self, token_id: u32, text: &str, index: u32, flags: u32) -> bool;
}

pub struct StringSink {
    pub text: Mutex<String>,
    pub tokens: AtomicU64,
    pub first_emit_at: Mutex<Option<std::time::Instant>>,
}

impl Default for StringSink {
    fn default() -> Self {
        Self {
            text: Mutex::new(String::new()),
            tokens: AtomicU64::new(0),
            first_emit_at: Mutex::new(None),
        }
    }
}

impl TokenSink for StringSink {
    fn emit(&self, _token_id: u32, text: &str, _index: u32, _flags: u32) -> bool {
        if let Ok(mut guard) = self.text.lock() {
            guard.push_str(text);
        } else {
            return false;
        }
        if !text.is_empty() {
            self.tokens.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut first) = self.first_emit_at.lock()
                && first.is_none()
            {
                *first = Some(std::time::Instant::now());
            }
        }
        true
    }
}

pub struct PipeSink {
    pub pipe: Arc<TokenPipe>,
    pub seq_id: u32,
}

impl TokenSink for PipeSink {
    fn emit(&self, token_id: u32, text: &str, index: u32, flags: u32) -> bool {
        let bytes = text.as_bytes();
        if bytes.len() > TOKEN_TEXT_CAP {
            self.pipe.overflow.store(true, Ordering::Release);
            return false;
        }
        let mut frame = TokenFrame {
            seq_id: self.seq_id,
            token_id,
            index,
            flags,
            text_len: bytes.len() as u32,
            text: [0; TOKEN_TEXT_CAP],
        };
        frame.text[..bytes.len()].copy_from_slice(bytes);
        self.pipe.push_frame(frame)
    }
}

pub trait Backend: Send + Sync {
    fn submit_batch(
        &self,
        ticket: &DispatchTicket,
        request: &BatchRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError>;

    fn is_available(&self) -> bool {
        true
    }

    fn supports_prefix_cache(&self) -> bool {
        true
    }

    /// True when prefix reuse happens in the engine (GPU) rather than the
    /// software checkpoint cache, so `cache_hit_tokens` is GPU ground truth.
    fn uses_live_prefix_cache(&self) -> bool {
        false
    }
}

/// Borrowed request reference carried to the engine worker. `submit_batch`
/// blocks until the worker drops the job, so the referent stays alive.
#[derive(Clone, Copy)]
struct RequestRef(*const BatchRequest);

// SAFETY: only read on the worker thread while the submitter is still blocked.
unsafe impl Send for RequestRef {}

impl RequestRef {
    fn get(&self) -> &BatchRequest {
        // SAFETY: `submit_batch` keeps the borrowed request alive until the
        // worker completes the job and returns the result.
        unsafe { &*self.0 }
    }
}

/// Lifetimes erased for the borrowed sink. The submitter blocks until the
/// worker finishes and drops the job, so no `emit` call outlives the sink.
#[derive(Clone, Copy)]
struct SinkRef(*const (dyn TokenSink + 'static));

// SAFETY: `TokenSink: Send + Sync`; only invoked synchronously on the worker.
unsafe impl Send for SinkRef {}

impl SinkRef {
    fn new(sink: &dyn TokenSink) -> Self {
        // SAFETY: the erased lifetime is upheld by the blocking submit contract
        // documented on `SinkRef`.
        let raw = unsafe {
            std::mem::transmute::<*const (dyn TokenSink + '_), *const (dyn TokenSink + 'static)>(
                sink as *const dyn TokenSink,
            )
        };
        Self(raw)
    }

    fn emit(self, token_id: u32, text: &str, index: u32, flags: u32) -> bool {
        // SAFETY: `SinkRef::new` documents the lifetime invariant.
        unsafe { (&*self.0).emit(token_id, text, index, flags) }
    }
}

struct Job {
    request: RequestRef,
    sink: SinkRef,
    prefix_tokens: usize,
    total: usize,
    gen_start: u32,
    completion: std::sync::mpsc::Sender<Result<BatchResult, BackendError>>,
}

struct QueueState {
    pending: VecDeque<Job>,
    closed: bool,
}

/// Pending work queue plus shutdown/closed state shared with `FfiBackend`.
struct JobQueue {
    state: Mutex<QueueState>,
    cv: Condvar,
}

impl JobQueue {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(QueueState {
                pending: VecDeque::new(),
                closed: false,
            }),
            cv: Condvar::new(),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, QueueState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn push(&self, job: Job) -> Result<(), Job> {
        let mut state = self.lock();
        if state.closed {
            return Err(job);
        }
        state.pending.push_back(job);
        self.cv.notify_one();
        Ok(())
    }

    fn pop(&self) -> Option<Job> {
        self.lock().pending.pop_front()
    }

    fn take_all(&self) -> Vec<Job> {
        self.lock().pending.drain(..).collect()
    }

    fn is_closed(&self) -> bool {
        self.lock().closed
    }

    /// Close the queue (Drop) and wake the worker.
    fn shutdown(&self) {
        self.lock().closed = true;
        self.cv.notify_all();
    }

    /// Mark closed after a worker panic and return queued jobs to fail.
    fn close_and_drain(&self) -> Vec<Job> {
        let mut state = self.lock();
        state.closed = true;
        let jobs: Vec<Job> = state.pending.drain(..).collect();
        self.cv.notify_all();
        jobs
    }

    /// Block until a job arrives or the queue closes. Returns `true` when closed.
    fn wait_until_work_or_closed(&self) -> bool {
        let mut state = self.lock();
        while state.pending.is_empty() && !state.closed {
            state = self
                .cv
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        state.closed
    }
}

struct SeqTrack {
    seq_id: u32,
    sink: SinkRef,
    next_index: AtomicU64,
    count: AtomicU64,
    step_count: AtomicU64,
    last_token_id: AtomicU64,
    last_flags: AtomicU64,
    sink_rejected: AtomicBool,
}

/// Per-step routing table: engine events carry `seq_id`, so one callback
/// dispatches tokens to the matching active request's sink.
struct BatchSinkCtx {
    step_id: u64,
    seqs: Vec<SeqTrack>,
}

impl BatchSinkCtx {
    fn new() -> Self {
        Self {
            step_id: 0,
            seqs: Vec::with_capacity(HM_STEP_MAX_SLOTS),
        }
    }

    /// Reuse the existing allocation across token steps.
    fn prepare<'a>(&mut self, step_id: u64, seqs: impl Iterator<Item = &'a ActiveSeq>) {
        self.step_id = step_id;
        self.seqs.clear();
        for seq in seqs {
            self.seqs.push(SeqTrack {
                seq_id: seq.seq_id,
                sink: seq.job.sink,
                next_index: AtomicU64::new(seq.next_index),
                count: AtomicU64::new(seq.count),
                step_count: AtomicU64::new(0),
                last_token_id: AtomicU64::new(0),
                last_flags: AtomicU64::new(0),
                sink_rejected: AtomicBool::new(false),
            });
        }
    }
}

unsafe extern "C" fn batch_token_callback(ctx: *mut c_void, event: *const HmTokenEvent) -> i32 {
    if ctx.is_null() || event.is_null() {
        return -1;
    }
    // SAFETY: `ctx` points to a live `BatchSinkCtx` for the whole synchronous
    // `step_batch` call; the callback never retains the reference.
    let ctx = unsafe { &*(ctx as *const BatchSinkCtx) };
    // SAFETY: the engine owns `event` for the duration of the callback.
    let event = unsafe { &*event };
    if event.step_id != ctx.step_id {
        return -1;
    }
    let Some(track) = ctx.seqs.iter().find(|track| track.seq_id == event.seq_id) else {
        return -1;
    };
    let expected_index = track.next_index.load(Ordering::Relaxed);
    if u64::from(event.index) != expected_index {
        return -1;
    }
    if event.flags & !0x0f != 0 {
        return -1;
    }
    if event.text_len > TOKEN_TEXT_CAP as u32 {
        return -1;
    }
    if track.sink_rejected.load(Ordering::Acquire) {
        track
            .next_index
            .store(expected_index + 1, Ordering::Relaxed);
        return 0;
    }
    let text = if event.text_len == 0 {
        ""
    } else if event.text.is_null() {
        return -1;
    } else {
        // SAFETY: engine guarantees `text[..text_len]` is valid UTF-8 bytes.
        let bytes = unsafe { std::slice::from_raw_parts(event.text, event.text_len as usize) };
        match std::str::from_utf8(bytes) {
            Ok(text) => text,
            Err(_) => return -1,
        }
    };
    if track
        .sink
        .emit(event.token_id, text, event.index, event.flags)
    {
        track
            .next_index
            .store(expected_index + 1, Ordering::Relaxed);
        track.count.fetch_add(1, Ordering::Relaxed);
        track.step_count.fetch_add(1, Ordering::Relaxed);
        track
            .last_token_id
            .store(u64::from(event.token_id), Ordering::Relaxed);
        track
            .last_flags
            .store(u64::from(event.flags), Ordering::Relaxed);
    } else {
        // Closed sink or backpressure is terminal for this sequence only; keep
        // advancing `next_index` so remaining speculative tokens in the same
        // step stay accepted and never desynchronize TP ranks.
        track
            .next_index
            .store(expected_index + 1, Ordering::Relaxed);
        track.sink_rejected.store(true, Ordering::Release);
    }
    0
}

unsafe extern "C" fn discard_token_callback(_ctx: *mut c_void, _event: *const HmTokenEvent) -> i32 {
    0
}

#[derive(Clone, Copy, Default)]
pub struct FfiExtensions {
    pub stage_prefill_tokens: Option<HmStagePrefillTokensFn>,
    pub set_seq_images: Option<HmSetSeqImagesFn>,
    pub set_seq_sampling: Option<HmSetSeqSamplingFn>,
    pub attach_prefix: Option<AttachPrefixFn>,
}

pub struct FfiBackend {
    ctx: *mut c_void,
    step_batch: HmStepBatchFn,
    ext: FfiExtensions,
    destroy: Option<HmEngineDestroyFn>,
    eos_token_id: u32,
    spec_enabled: bool,
    prefix_cache_enabled: bool,
    mixed_batch_enabled: bool,
    max_batch_seqs: usize,
    mixed_prefill_chunk: usize,
    broken: Arc<AtomicBool>,
    queue: Arc<JobQueue>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

// SAFETY: `FfiBackend::new` requires the caller to uphold that `ctx` and
// `step_batch` are safe to transfer to the dedicated engine worker thread;
// every call into the engine runs on that single thread, and `Drop` joins it
// before destroying the handle.
unsafe impl Send for FfiBackend {}
unsafe impl Sync for FfiBackend {}

impl Drop for FfiBackend {
    fn drop(&mut self) {
        self.queue.shutdown();
        let handle = self
            .worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
        if let Some(destroy) = self.destroy
            && !self.ctx.is_null()
        {
            // SAFETY: the worker thread has been joined, so nothing can touch
            // `ctx` again; `FfiBackend` is the sole owner of the handle.
            unsafe { destroy(self.ctx) };
        }
    }
}

impl FfiBackend {
    /// Wrap the ABI v2 engine step entry point.
    ///
    /// # Safety
    /// `ctx` must remain valid and safe to share across threads for the
    /// lifetime of this backend; `step_batch` must never unwind across FFI,
    /// must validate `abi_version`, and must only write token events through
    /// the provided callback.
    pub unsafe fn new(ctx: *mut c_void, step_batch: HmStepBatchFn) -> Self {
        Self {
            ctx,
            step_batch,
            ext: FfiExtensions::default(),
            destroy: None,
            eos_token_id: 0,
            spec_enabled: false,
            prefix_cache_enabled: true,
            mixed_batch_enabled: false,
            max_batch_seqs: DEFAULT_MAX_BATCH_SEQS,
            mixed_prefill_chunk: DEFAULT_MIXED_PREFILL_CHUNK,
            broken: Arc::new(AtomicBool::new(false)),
            queue: JobQueue::new(),
            worker: Mutex::new(None),
        }
    }

    pub fn with_extensions(mut self, ext: FfiExtensions) -> Self {
        self.ext = ext;
        self
    }

    pub fn with_destroy(mut self, destroy: HmEngineDestroyFn) -> Self {
        self.destroy = Some(destroy);
        self
    }

    pub fn with_eos_token_id(mut self, eos_token_id: u32) -> Self {
        self.eos_token_id = eos_token_id;
        self
    }

    pub fn with_spec_enabled(mut self, spec_enabled: bool) -> Self {
        self.spec_enabled = spec_enabled;
        self
    }

    pub fn with_prefix_cache(mut self, prefix_cache_enabled: bool) -> Self {
        self.prefix_cache_enabled = prefix_cache_enabled;
        self
    }

    pub fn with_mixed_batch(mut self, mixed_batch_enabled: bool) -> Self {
        self.mixed_batch_enabled = mixed_batch_enabled;
        self
    }

    pub fn with_max_batch_seqs(mut self, max_batch_seqs: usize) -> Self {
        self.max_batch_seqs = max_batch_seqs.clamp(1, HM_STEP_MAX_SLOTS);
        self
    }

    pub fn with_mixed_prefill_chunk(mut self, mixed_prefill_chunk: usize) -> Self {
        self.mixed_prefill_chunk =
            mixed_prefill_chunk.clamp(HM_MIXED_PREFILL_CHUNK_MIN, HM_PREFILL_RING_CHUNK);
        self
    }

    fn start_worker(&self) -> Result<(), BackendError> {
        let mut guard = self
            .worker
            .lock()
            .map_err(|_| BackendError::Rejected("engine worker lock poisoned".to_owned()))?;
        if guard.is_some() {
            return Ok(());
        }
        let config = WorkerConfig {
            engine: EngineHandle {
                ctx: self.ctx,
                step_batch: self.step_batch,
            },
            ext: self.ext,
            eos_token_id: self.eos_token_id,
            spec_enabled: self.spec_enabled,
            prefix_cache_enabled: self.prefix_cache_enabled,
            mixed_batch_enabled: self.mixed_batch_enabled,
            max_batch_seqs: self.max_batch_seqs,
            mixed_prefill_chunk: self.mixed_prefill_chunk,
            broken: self.broken.clone(),
            queue: self.queue.clone(),
        };
        let broken = self.broken.clone();
        let queue = self.queue.clone();
        let handle = std::thread::Builder::new()
            .name("halomesh-engine".to_owned())
            .spawn(move || {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    EngineWorker::new(config).run();
                }));
                if outcome.is_err() {
                    broken.store(true, Ordering::Release);
                    // Dropping queued jobs wakes blocked callers with Unavailable.
                    let jobs = queue.close_and_drain();
                    drop(jobs);
                }
            })
            .map_err(|err| {
                BackendError::Rejected(format!("failed to spawn engine worker thread: {err}"))
            })?;
        *guard = Some(handle);
        Ok(())
    }
}

/// Engine context moved to the dedicated worker thread. Only that thread may
/// dereference it; `FfiBackend::drop` joins the thread before destroying it.
struct EngineHandle {
    ctx: *mut c_void,
    step_batch: HmStepBatchFn,
}

// SAFETY: `FfiBackend::new` requires the engine context to be usable from one
// dedicated OS thread, and only the worker ever touches it.
unsafe impl Send for EngineHandle {}

struct WorkerConfig {
    engine: EngineHandle,
    ext: FfiExtensions,
    eos_token_id: u32,
    spec_enabled: bool,
    prefix_cache_enabled: bool,
    mixed_batch_enabled: bool,
    max_batch_seqs: usize,
    mixed_prefill_chunk: usize,
    broken: Arc<AtomicBool>,
    queue: Arc<JobQueue>,
}

struct ActiveSeq {
    job: Job,
    seq_id: u32,
    cancel: Arc<AtomicBool>,
    prefix_tokens: usize,
    total: usize,
    gen_start: u32,
    input_len: usize,
    max_tokens: u32,
    prefill_offset: usize,
    prefill_done: bool,
    last_token_id: u32,
    last_pos: u32,
    next_index: u64,
    count: u64,
    touched_engine: bool,
    terminal: Option<Result<BatchResult, BackendError>>,
}

impl ActiveSeq {
    fn finish_result(&self, finish_reason: FinishReason) -> BatchResult {
        BatchResult {
            output_text: String::new(),
            input_tokens: self.input_len as u64,
            output_tokens: self.count,
            cache_hit_tokens: self.prefix_tokens as u64,
            finish_reason,
        }
    }
}

struct PendingCancel {
    seq_id: u32,
    pos: u32,
    completion: std::sync::mpsc::Sender<Result<BatchResult, BackendError>>,
    result: Result<BatchResult, BackendError>,
}

struct EngineWorker {
    engine: EngineHandle,
    ext: FfiExtensions,
    eos_token_id: u32,
    spec_enabled: bool,
    prefix_cache_enabled: bool,
    mixed_batch_enabled: bool,
    max_batch_seqs: usize,
    mixed_prefill_chunk: usize,
    broken: Arc<AtomicBool>,
    queue: Arc<JobQueue>,
    next_step_id: u64,
    next_seq_id: u32,
    decode_indices: Vec<usize>,
    staged_cancels: Vec<PendingCancel>,
    mixed_tokens: Vec<u32>,
    sink_ctx: BatchSinkCtx,
}

impl EngineWorker {
    fn new(config: WorkerConfig) -> Self {
        Self {
            engine: config.engine,
            ext: config.ext,
            eos_token_id: config.eos_token_id,
            spec_enabled: config.spec_enabled,
            prefix_cache_enabled: config.prefix_cache_enabled,
            mixed_batch_enabled: config.mixed_batch_enabled,
            max_batch_seqs: config.max_batch_seqs,
            mixed_prefill_chunk: config.mixed_prefill_chunk,
            broken: config.broken,
            queue: config.queue,
            next_step_id: 1,
            next_seq_id: 1,
            decode_indices: Vec::with_capacity(HM_STEP_MAX_SLOTS),
            staged_cancels: Vec::with_capacity(HM_STEP_MAX_SLOTS),
            mixed_tokens: Vec::with_capacity(HM_STEP_PREFILL_RING_TOKENS),
            sink_ctx: BatchSinkCtx::new(),
        }
    }

    fn peek_step_id(&self) -> Result<u64, BackendError> {
        if self.next_step_id == u64::MAX {
            return Err(BackendError::Rejected(
                "engine step id space exhausted".to_owned(),
            ));
        }
        Ok(self.next_step_id)
    }

    fn call_step(
        &mut self,
        batch: &HmStepBatch,
        cb: HmTokenCb,
        cb_ctx: *mut c_void,
    ) -> Result<(), c_int> {
        // SAFETY: `FfiBackend::new` guarantees `ctx` validity and that
        // `step_batch` never unwinds; `batch` and `cb_ctx` are live for the
        // synchronous call and the callback never retains them.
        let status = unsafe {
            (self.engine.step_batch)(self.engine.ctx, batch as *const HmStepBatch, cb, cb_ctx)
        };
        if status != 0 {
            if status_is_fatal(status) {
                self.broken.store(true, Ordering::Release);
            }
            return Err(status);
        }
        self.next_step_id = self.next_step_id.saturating_add(1);
        Ok(())
    }

    fn complete(job: Job, result: Result<BatchResult, BackendError>) {
        let Job { completion, .. } = job;
        let _ = completion.send(result);
    }

    fn complete_completion(
        completion: std::sync::mpsc::Sender<Result<BatchResult, BackendError>>,
        result: Result<BatchResult, BackendError>,
    ) {
        let _ = completion.send(result);
    }

    fn apply_images(&self, seq_id: u32, images: &[ImageRecord]) -> Result<(), BackendError> {
        let set_images = self.ext.set_seq_images.ok_or_else(|| {
            BackendError::Rejected("vision spans are not supported by this engine ABI".to_owned())
        })?;
        let count = u32::try_from(images.len())
            .map_err(|_| BackendError::Rejected("too many images in one request".to_owned()))?;
        let mut media_types = Vec::with_capacity(images.len());
        for image in images {
            media_types.push(CString::new(image.media_type.as_str()).map_err(|_| {
                BackendError::Rejected("image media type contains a NUL byte".to_owned())
            })?);
        }
        let records: Vec<HmRuntimeImage> = images
            .iter()
            .enumerate()
            .map(|(index, image)| HmRuntimeImage {
                bytes: image.data.as_ptr(),
                byte_len: image.data.len() as u64,
                media_type: media_types[index].as_ptr(),
                seq_id,
                image_index: index as u32,
            })
            .collect();
        // SAFETY: `records` and `media_types` stay alive across this
        // synchronous call; `self.engine.ctx` validity is a constructor invariant.
        let status = unsafe { (set_images)(self.engine.ctx, seq_id, records.as_ptr(), count) };
        if status != 0 {
            if status_is_fatal(status) {
                self.broken.store(true, Ordering::Release);
            }
            return Err(BackendError::Rejected(format!(
                "hm_engine_set_seq_images failed with status {status}"
            )));
        }
        Ok(())
    }

    fn apply_sampling(&self, seq_id: u32, request: &BatchRequest) -> Result<(), BackendError> {
        let Some(set_sampling) = self.ext.set_seq_sampling else {
            return Ok(());
        };
        let params = HmRuntimeSampleParams {
            seq_id,
            temperature: request.sampling.temperature,
            top_p: request.sampling.top_p,
            top_k: request.sampling.top_k,
            seed: request.seed.unwrap_or(0),
            max_tokens: request.max_tokens,
            eos_token_id: self.eos_token_id,
            flags: u32::from(self.spec_enabled),
        };
        // SAFETY: `params` is a live stack value for the synchronous call;
        // `self.engine.ctx` validity is a constructor invariant.
        let status =
            unsafe { (set_sampling)(self.engine.ctx, &params as *const HmRuntimeSampleParams) };
        if status != 0 {
            if status_is_fatal(status) {
                self.broken.store(true, Ordering::Release);
            }
            return Err(BackendError::Rejected(format!(
                "hm_engine_set_seq_sampling failed with status {status}"
            )));
        }
        Ok(())
    }

    fn fail_everything(
        &self,
        active: &mut Vec<ActiveSeq>,
        pending_cancels: &mut Vec<PendingCancel>,
        err: BackendError,
    ) {
        for seq in active.drain(..) {
            Self::complete(seq.job, Err(err.clone()));
        }
        for item in pending_cancels.drain(..) {
            Self::complete_completion(item.completion, Err(err.clone()));
        }
    }

    fn drain_terminals(
        &self,
        active: &mut Vec<ActiveSeq>,
        pending_cancels: &mut Vec<PendingCancel>,
    ) {
        let mut index = 0;
        while index < active.len() {
            if active[index].terminal.is_some() {
                let mut seq = active.swap_remove(index);
                let result = seq.terminal.take().expect("terminal result");
                if seq.touched_engine && !self.broken.load(Ordering::Acquire) {
                    let Job { completion, .. } = seq.job;
                    pending_cancels.push(PendingCancel {
                        seq_id: seq.seq_id,
                        pos: seq.last_pos,
                        completion,
                        result,
                    });
                } else {
                    Self::complete(seq.job, result);
                }
            } else {
                index += 1;
            }
        }
    }

    fn execute_cancels(&mut self, pending: &mut Vec<PendingCancel>) {
        let mut remaining = std::mem::take(pending);
        while !remaining.is_empty() {
            let take = remaining.len().min(HM_STEP_MAX_SLOTS);
            let chunk: Vec<PendingCancel> = remaining.drain(..take).collect();
            let fail_chunk = |chunk: Vec<PendingCancel>, err: &BackendError| {
                for item in chunk {
                    let result = match item.result {
                        Ok(_) => Err(err.clone()),
                        Err(existing) => Err(existing),
                    };
                    Self::complete_completion(item.completion, result);
                }
            };
            let step_id = match self.peek_step_id() {
                Ok(step_id) => step_id,
                Err(err) => {
                    fail_chunk(chunk, &err);
                    continue;
                }
            };
            let mut batch = HmStepBatch::empty(step_id);
            batch.n_slots = chunk.len() as u32;
            for (index, item) in chunk.iter().enumerate() {
                let mut slot = HmStepSlot::empty();
                slot.seq_id = item.seq_id;
                slot.pos = item.pos;
                slot.kind = HM_STEP_KIND_CANCEL;
                batch.slots[index] = slot;
            }
            let status = self.call_step(&batch, discard_token_callback, std::ptr::null_mut());
            match status {
                Ok(()) => {
                    for item in chunk {
                        Self::complete_completion(item.completion, item.result);
                    }
                }
                Err(status) => {
                    let err =
                        BackendError::Rejected(format!("cancel step failed with status {status}"));
                    fail_chunk(chunk, &err);
                    if self.broken.load(Ordering::Acquire) {
                        fail_chunk(remaining, &err);
                        return;
                    }
                }
            }
        }
    }

    /// Append pending cancel slots to the current step batch while leaving room
    /// for them, avoiding a standalone cluster round-trip per finished request.
    fn pack_staged_cancels(&mut self, batch: &mut HmStepBatch, pending: &mut Vec<PendingCancel>) {
        let room = HM_STEP_MAX_SLOTS.saturating_sub(batch.n_slots as usize);
        let take = room.min(pending.len());
        self.staged_cancels.clear();
        self.staged_cancels.extend(pending.drain(..take));
        for item in &self.staged_cancels {
            let index = batch.n_slots as usize;
            let mut slot = HmStepSlot::empty();
            slot.seq_id = item.seq_id;
            slot.pos = item.pos;
            slot.kind = HM_STEP_KIND_CANCEL;
            batch.slots[index] = slot;
            batch.n_slots += 1;
        }
    }

    fn complete_staged_cancels(&mut self) {
        for item in self.staged_cancels.drain(..) {
            Self::complete_completion(item.completion, item.result);
        }
    }

    fn fail_staged_cancels(&mut self, err: &BackendError) {
        for item in self.staged_cancels.drain(..) {
            let result = match item.result {
                Ok(_) => Err(err.clone()),
                Err(existing) => Err(existing),
            };
            Self::complete_completion(item.completion, result);
        }
    }

    fn admit_pending(
        &mut self,
        active: &mut Vec<ActiveSeq>,
        pending_cancels: &mut Vec<PendingCancel>,
    ) {
        while active.len() < self.max_batch_seqs {
            if self.broken.load(Ordering::Acquire) {
                break;
            }
            if !pending_cancels.is_empty() {
                break;
            }
            let Some(job) = self.queue.pop() else {
                break;
            };
            let cancel = job.request.get().cancel.clone();
            if cancel.load(Ordering::Acquire) {
                Self::complete(job, Err(BackendError::Cancelled));
                continue;
            }
            let seq_id = self.next_seq_id;
            self.next_seq_id = self.next_seq_id.wrapping_add(1).max(1);
            let mut touched_engine = false;
            if !job.request.get().images.is_empty()
                && let Err(err) = self.apply_images(seq_id, &job.request.get().images)
            {
                Self::complete(job, Err(err));
                continue;
            }
            if !job.request.get().images.is_empty() {
                touched_engine = true;
            }
            if let Err(err) = self.apply_sampling(seq_id, job.request.get()) {
                if touched_engine && !self.broken.load(Ordering::Acquire) {
                    let Job { completion, .. } = job;
                    pending_cancels.push(PendingCancel {
                        seq_id,
                        pos: 0,
                        completion,
                        result: Err(err),
                    });
                } else {
                    Self::complete(job, Err(err));
                }
                continue;
            }
            if touched_engine || self.ext.set_seq_sampling.is_some() {
                touched_engine = true;
            }
            let request = job.request.get();
            let input_len = request.input_tokens.len();
            let (mut prefix_tokens, mut total) = if self.ext.attach_prefix.is_some() {
                (0usize, input_len)
            } else {
                (job.prefix_tokens, job.total)
            };
            let gen_start = job.gen_start;
            if self.prefix_cache_enabled
                && let Some(attach) = self.ext.attach_prefix
                && request.images.is_empty()
                && input_len >= HM_LIVE_PREFIX_MIN_TOKENS
            {
                let mut matched = 0u32;
                if let Ok(token_count) = u32::try_from(input_len) {
                    // SAFETY: `request.input_tokens` stays live for the synchronous
                    // call and `self.engine.ctx` validity is a constructor invariant.
                    let status = unsafe {
                        attach(
                            self.engine.ctx,
                            seq_id,
                            request.scope_hash,
                            request.input_tokens.as_ptr(),
                            token_count,
                            &mut matched,
                        )
                    };
                    if status != 0 {
                        if status_is_fatal(status) {
                            self.broken.store(true, Ordering::Release);
                        }
                        matched = 0;
                    } else {
                        touched_engine = true;
                        if matched as usize >= input_len
                            || !matched.is_multiple_of(HM_LIVE_PREFIX_GRANULARITY)
                        {
                            matched = 0;
                        }
                    }
                }
                prefix_tokens = matched as usize;
                total = input_len - prefix_tokens;
            }
            let max_tokens = request.max_tokens;
            let last_token_id = *request.input_tokens.last().unwrap_or(&0);
            active.push(ActiveSeq {
                job,
                seq_id,
                cancel,
                prefix_tokens,
                total,
                gen_start,
                input_len,
                max_tokens,
                prefill_offset: 0,
                prefill_done: false,
                last_token_id,
                last_pos: gen_start.saturating_sub(1),
                next_index: 0,
                count: 0,
                touched_engine,
                terminal: None,
            });
        }
    }

    fn abort_work(&mut self, active: &mut Vec<ActiveSeq>, err: BackendError) {
        let seqs = std::mem::take(active);
        if !self.broken.load(Ordering::Acquire) {
            let cancels: Vec<(u32, u32)> = seqs
                .iter()
                .filter(|seq| seq.touched_engine)
                .map(|seq| (seq.seq_id, seq.last_pos))
                .collect();
            if !cancels.is_empty() {
                self.send_cancel_only(&cancels);
            }
        }
        for seq in seqs {
            Self::complete(seq.job, Err(err.clone()));
        }
    }

    fn send_cancel_only(&mut self, cancels: &[(u32, u32)]) {
        for chunk in cancels.chunks(HM_STEP_MAX_SLOTS) {
            if self.broken.load(Ordering::Acquire) {
                return;
            }
            let Ok(step_id) = self.peek_step_id() else {
                return;
            };
            let mut batch = HmStepBatch::empty(step_id);
            batch.n_slots = chunk.len() as u32;
            for (index, &(seq_id, pos)) in chunk.iter().enumerate() {
                let mut slot = HmStepSlot::empty();
                slot.seq_id = seq_id;
                slot.pos = pos;
                slot.kind = HM_STEP_KIND_CANCEL;
                batch.slots[index] = slot;
            }
            let _ = self.call_step(&batch, discard_token_callback, std::ptr::null_mut());
        }
    }

    fn apply_track(seq: &mut ActiveSeq, track: &SeqTrack, is_decode: bool) {
        seq.touched_engine = true;
        if track.sink_rejected.load(Ordering::Acquire) {
            seq.terminal = Some(Err(BackendError::Rejected(
                "token sink rejected output".to_owned(),
            )));
            return;
        }
        let step_count = track.step_count.load(Ordering::Relaxed);
        if step_count > 0 {
            seq.next_index = track.next_index.load(Ordering::Relaxed);
            seq.count = track.count.load(Ordering::Relaxed);
            seq.last_token_id = track.last_token_id.load(Ordering::Relaxed) as u32;
            let last_flags = track.last_flags.load(Ordering::Relaxed);
            let last_index = seq.next_index.saturating_sub(1);
            let pos = u64::from(seq.gen_start) + last_index;
            match u32::try_from(pos) {
                Ok(new_pos) => seq.last_pos = new_pos,
                Err(_) => {
                    seq.terminal = Some(Err(BackendError::Rejected(
                        "generated position exceeds ABI range".to_owned(),
                    )));
                    return;
                }
            }
            if last_flags & u64::from(HM_TOKEN_FLAG_FINAL) != 0 {
                seq.terminal = Some(Ok(seq.finish_result(FinishReason::Stop)));
            } else if seq.count >= u64::from(seq.max_tokens) {
                seq.terminal = Some(Ok(seq.finish_result(FinishReason::Length)));
            }
        } else if is_decode {
            seq.terminal = Some(Err(BackendError::Rejected(
                "decode step emitted no token".to_owned(),
            )));
        }
    }

    fn run_decode_batch(
        &mut self,
        active: &mut Vec<ActiveSeq>,
        pending_cancels: &mut Vec<PendingCancel>,
    ) {
        self.decode_indices.clear();
        for (index, seq) in active.iter().enumerate() {
            if seq.prefill_done && seq.terminal.is_none() {
                self.decode_indices.push(index);
                if self.decode_indices.len() == HM_STEP_MAX_SLOTS {
                    break;
                }
            }
        }
        if self.decode_indices.is_empty() {
            return;
        }
        let step_id = match self.peek_step_id() {
            Ok(step_id) => step_id,
            Err(err) => {
                for &index in &self.decode_indices {
                    active[index].terminal = Some(Err(err.clone()));
                }
                return;
            }
        };
        let mut batch = HmStepBatch::empty(step_id);
        batch.n_slots = self.decode_indices.len() as u32;
        batch.n_inline_tokens = self.decode_indices.len() as u32;
        for (slot_index, &seq_index) in self.decode_indices.iter().enumerate() {
            let seq = &active[seq_index];
            batch.inline_tokens[slot_index] = seq.last_token_id;
            let mut slot = HmStepSlot::empty();
            slot.seq_id = seq.seq_id;
            slot.pos = seq.last_pos;
            slot.token_offset = slot_index as u16;
            slot.token_count = 1;
            slot.kind = HM_STEP_KIND_DECODE;
            slot.flags = HM_STEP_FLAG_EMIT;
            batch.slots[slot_index] = slot;
        }
        self.pack_staged_cancels(&mut batch, pending_cancels);
        self.sink_ctx.prepare(
            step_id,
            self.decode_indices.iter().map(|&index| &active[index]),
        );
        let ctx_ptr = std::ptr::addr_of!(self.sink_ctx)
            .cast_mut()
            .cast::<c_void>();
        let status = self.call_step(&batch, batch_token_callback, ctx_ptr);
        if let Err(status) = status {
            let err = BackendError::Rejected(format!("kernel backend status {status}"));
            self.fail_staged_cancels(&err);
            self.abort_work(active, err);
            return;
        }
        self.complete_staged_cancels();
        for (slot_index, &seq_index) in self.decode_indices.iter().enumerate() {
            let track = &self.sink_ctx.seqs[slot_index];
            Self::apply_track(&mut active[seq_index], track, true);
        }
    }

    /// Pick the next prefill sequence in rotating `seq_id` order.
    fn choose_prefill(active: &[ActiveSeq], cursor: u32) -> Option<usize> {
        active
            .iter()
            .enumerate()
            .filter(|(_, seq)| !seq.prefill_done && seq.terminal.is_none())
            .map(|(index, seq)| (index, seq.seq_id))
            .min_by_key(|&(index, seq_id)| (seq_id < cursor, seq_id, index))
            .map(|(index, _)| index)
    }

    /// One lockstep step carrying both a prefill chunk and active decodes:
    /// slot 0 prefills, slots `1..1+n_decode` decode, and any remaining slots
    /// piggyback pending cancellations. Every input token travels in the
    /// single prefill ring (`token_offset` addresses into it), so the MoE and
    /// dense weight sweep is shared by all sequences in the step.
    fn run_mixed_batch(
        &mut self,
        active: &mut Vec<ActiveSeq>,
        pending_cancels: &mut Vec<PendingCancel>,
        cursor: &mut u32,
    ) {
        let Some(chosen) = Self::choose_prefill(active, *cursor) else {
            return;
        };
        self.decode_indices.clear();
        for (index, seq) in active.iter().enumerate() {
            if index != chosen && seq.prefill_done && seq.terminal.is_none() {
                self.decode_indices.push(index);
                if self.decode_indices.len() + 1 == HM_STEP_MAX_SLOTS {
                    break;
                }
            }
        }
        if self.decode_indices.is_empty() {
            return;
        }
        let seq_id = active[chosen].seq_id;
        *cursor = seq_id.wrapping_add(1).max(1);
        let prefix_tokens = active[chosen].prefix_tokens;
        let total = active[chosen].total;
        let offset = active[chosen].prefill_offset;
        let request_cap = active[chosen].job.request.get().prefill_chunk as usize;
        // Keep ring room for every decode slot token in the same staging call.
        let decode_reserve = self.max_batch_seqs.min(HM_STEP_PREFILL_RING_TOKENS - 1);
        let ring_cap = HM_STEP_PREFILL_RING_TOKENS - decode_reserve;
        let chunk_cap = request_cap.clamp(1, self.mixed_prefill_chunk).min(ring_cap);
        let chunk = (total - offset).min(chunk_cap);
        let step_id = match self.peek_step_id() {
            Ok(step_id) => step_id,
            Err(err) => {
                active[chosen].terminal = Some(Err(err.clone()));
                for &index in &self.decode_indices {
                    active[index].terminal = Some(Err(err.clone()));
                }
                return;
            }
        };
        let last = offset + chunk == total;
        let n_decode = self.decode_indices.len();
        let mut batch = HmStepBatch::empty(step_id);
        batch.n_slots = (1 + n_decode) as u32;
        let mut slot = HmStepSlot::empty();
        slot.seq_id = seq_id;
        // `prefix_tokens + offset <= gen_start <= u32::MAX` was checked above.
        slot.pos = (prefix_tokens + offset) as u32;
        slot.token_offset = 0;
        slot.token_count = chunk as u16;
        slot.kind = HM_STEP_KIND_PREFILL;
        let mut flags = 0u8;
        if offset == 0 {
            flags |= HM_STEP_FLAG_FIRST_PREFILL;
        }
        if last {
            flags |= HM_STEP_FLAG_LAST_CHUNK | HM_STEP_FLAG_EMIT;
        }
        slot.flags = flags;
        batch.slots[0] = slot;
        let Some(stage) = self.ext.stage_prefill_tokens else {
            return;
        };
        self.mixed_tokens.clear();
        {
            let request = active[chosen].job.request.get();
            let tail = &request.input_tokens[prefix_tokens..];
            self.mixed_tokens
                .extend_from_slice(&tail[offset..offset + chunk]);
        }
        for (slot_index, &seq_index) in self.decode_indices.iter().enumerate() {
            let seq = &active[seq_index];
            self.mixed_tokens.push(seq.last_token_id);
            let mut decode_slot = HmStepSlot::empty();
            decode_slot.seq_id = seq.seq_id;
            decode_slot.pos = seq.last_pos;
            decode_slot.token_offset = (chunk + slot_index) as u16;
            decode_slot.token_count = 1;
            decode_slot.kind = HM_STEP_KIND_DECODE;
            decode_slot.flags = HM_STEP_FLAG_EMIT;
            batch.slots[1 + slot_index] = decode_slot;
        }
        let ring_count = self.mixed_tokens.len() as u32;
        // SAFETY: `mixed_tokens` lives for the synchronous staging call and
        // `self.engine.ctx` validity is a constructor invariant.
        let status = unsafe {
            stage(
                self.engine.ctx,
                HM_PREFILL_RING_SLOT,
                self.mixed_tokens.as_ptr(),
                ring_count,
            )
        };
        if status != 0 {
            if status_is_fatal(status) {
                self.broken.store(true, Ordering::Release);
            }
            active[chosen].terminal = Some(Err(BackendError::Rejected(format!(
                "hm_engine_stage_prefill_tokens failed with status {status}"
            ))));
            return;
        }
        batch.flags |= HM_BATCH_FLAG_PREFILL_RING;
        batch.token_ring_slot = HM_PREFILL_RING_SLOT;
        batch.token_ring_offset = 0;
        batch.token_ring_count = ring_count;
        self.pack_staged_cancels(&mut batch, pending_cancels);
        self.sink_ctx.prepare(
            step_id,
            std::iter::once(&active[chosen])
                .chain(self.decode_indices.iter().map(|&index| &active[index])),
        );
        let ctx_ptr = std::ptr::addr_of!(self.sink_ctx)
            .cast_mut()
            .cast::<c_void>();
        let status = self.call_step(&batch, batch_token_callback, ctx_ptr);
        if let Err(status) = status {
            let err = BackendError::Rejected(format!("kernel backend status {status}"));
            self.fail_staged_cancels(&err);
            self.abort_work(active, err);
            return;
        }
        self.complete_staged_cancels();
        active[chosen].prefill_offset = offset + chunk;
        if last {
            active[chosen].prefill_done = true;
        }
        {
            let track = &self.sink_ctx.seqs[0];
            Self::apply_track(&mut active[chosen], track, false);
        }
        for (slot_index, &seq_index) in self.decode_indices.iter().enumerate() {
            let track = &self.sink_ctx.seqs[1 + slot_index];
            Self::apply_track(&mut active[seq_index], track, true);
        }
    }

    fn run_prefill_batch(
        &mut self,
        active: &mut Vec<ActiveSeq>,
        pending_cancels: &mut Vec<PendingCancel>,
        cursor: &mut u32,
    ) {
        let Some(chosen) = Self::choose_prefill(active, *cursor) else {
            return;
        };
        let seq_id = active[chosen].seq_id;
        *cursor = seq_id.wrapping_add(1).max(1);
        let prefix_tokens = active[chosen].prefix_tokens;
        let total = active[chosen].total;
        let offset = active[chosen].prefill_offset;
        let request_cap = active[chosen].job.request.get().prefill_chunk as usize;
        let solo_text = active.len() == 1 && active[chosen].job.request.get().images.is_empty();
        let use_ring = self.ext.stage_prefill_tokens.is_some();
        let chunk_cap = if use_ring {
            if solo_text {
                HM_PREFILL_RING_CHUNK_SOLO
            } else {
                request_cap.clamp(1, HM_PREFILL_RING_CHUNK)
            }
        } else {
            HM_STEP_INLINE_TOKENS
        };
        let chunk = (total - offset).min(chunk_cap);
        let step_id = match self.peek_step_id() {
            Ok(step_id) => step_id,
            Err(err) => {
                active[chosen].terminal = Some(Err(err));
                return;
            }
        };
        let last = offset + chunk == total;
        let mut batch = HmStepBatch::empty(step_id);
        batch.n_slots = 1;
        let mut slot = HmStepSlot::empty();
        slot.seq_id = seq_id;
        // `prefix_tokens + offset <= gen_start <= u32::MAX` was checked above.
        slot.pos = (prefix_tokens + offset) as u32;
        slot.token_offset = 0;
        slot.token_count = chunk as u16;
        slot.kind = HM_STEP_KIND_PREFILL;
        let mut flags = 0u8;
        if offset == 0 {
            flags |= HM_STEP_FLAG_FIRST_PREFILL;
        }
        if last {
            flags |= HM_STEP_FLAG_LAST_CHUNK | HM_STEP_FLAG_EMIT;
        }
        slot.flags = flags;
        batch.slots[0] = slot;
        if let Some(stage) = self.ext.stage_prefill_tokens {
            let request = active[chosen].job.request.get();
            let tail = &request.input_tokens[prefix_tokens..];
            // SAFETY: `tail[offset..offset + chunk]` lives for the synchronous
            // staging call and `self.engine.ctx` validity is a constructor invariant.
            let status = unsafe {
                stage(
                    self.engine.ctx,
                    HM_PREFILL_RING_SLOT,
                    tail[offset..offset + chunk].as_ptr(),
                    chunk as u32,
                )
            };
            if status != 0 {
                if status_is_fatal(status) {
                    self.broken.store(true, Ordering::Release);
                }
                active[chosen].terminal = Some(Err(BackendError::Rejected(format!(
                    "hm_engine_stage_prefill_tokens failed with status {status}"
                ))));
                return;
            }
            batch.flags |= HM_BATCH_FLAG_PREFILL_RING;
            batch.token_ring_slot = HM_PREFILL_RING_SLOT;
            batch.token_ring_offset = 0;
            batch.token_ring_count = chunk as u32;
        } else {
            let request = active[chosen].job.request.get();
            let tail = &request.input_tokens[prefix_tokens..];
            batch.n_inline_tokens = chunk as u32;
            batch.inline_tokens[..chunk].copy_from_slice(&tail[offset..offset + chunk]);
        }
        self.pack_staged_cancels(&mut batch, pending_cancels);
        self.sink_ctx
            .prepare(step_id, std::iter::once(&active[chosen]));
        let ctx_ptr = std::ptr::addr_of!(self.sink_ctx)
            .cast_mut()
            .cast::<c_void>();
        let status = self.call_step(&batch, batch_token_callback, ctx_ptr);
        if let Err(status) = status {
            let err = BackendError::Rejected(format!("kernel backend status {status}"));
            self.fail_staged_cancels(&err);
            self.abort_work(active, err);
            return;
        }
        self.complete_staged_cancels();
        active[chosen].prefill_offset = offset + chunk;
        if last {
            active[chosen].prefill_done = true;
        }
        let track = &self.sink_ctx.seqs[0];
        Self::apply_track(&mut active[chosen], track, false);
    }

    fn run(mut self) {
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut pending_cancels: Vec<PendingCancel> = Vec::new();
        let mut prefill_cursor: u32 = 1;
        let mut prefer_prefill = false;
        loop {
            if self.queue.is_closed() {
                self.fail_everything(&mut active, &mut pending_cancels, BackendError::Unavailable);
                for job in self.queue.take_all() {
                    Self::complete(job, Err(BackendError::Unavailable));
                }
                return;
            }
            if self.broken.load(Ordering::Acquire) {
                self.fail_everything(&mut active, &mut pending_cancels, BackendError::Unavailable);
                for job in self.queue.take_all() {
                    Self::complete(job, Err(BackendError::Unavailable));
                }
                let _ = self.queue.wait_until_work_or_closed();
                continue;
            }
            for seq in active.iter_mut() {
                if seq.terminal.is_none() && seq.cancel.load(Ordering::Acquire) {
                    seq.terminal = Some(Err(BackendError::Cancelled));
                }
            }
            self.drain_terminals(&mut active, &mut pending_cancels);
            if active.len() < self.max_batch_seqs && pending_cancels.is_empty() {
                self.admit_pending(&mut active, &mut pending_cancels);
                if self.broken.load(Ordering::Acquire) {
                    continue;
                }
            }
            if active.is_empty() {
                if !pending_cancels.is_empty() {
                    self.execute_cancels(&mut pending_cancels);
                    continue;
                }
                let _ = self.queue.wait_until_work_or_closed();
                continue;
            }
            let has_decode = active.iter().any(|seq| seq.prefill_done);
            let has_prefill = active.iter().any(|seq| !seq.prefill_done);
            if has_decode && has_prefill {
                if self.mixed_batch_enabled && self.ext.stage_prefill_tokens.is_some() {
                    self.run_mixed_batch(&mut active, &mut pending_cancels, &mut prefill_cursor);
                } else if prefer_prefill {
                    self.run_prefill_batch(&mut active, &mut pending_cancels, &mut prefill_cursor);
                    prefer_prefill = false;
                } else {
                    self.run_decode_batch(&mut active, &mut pending_cancels);
                    prefer_prefill = true;
                }
            } else if has_decode {
                self.run_decode_batch(&mut active, &mut pending_cancels);
            } else {
                self.run_prefill_batch(&mut active, &mut pending_cancels, &mut prefill_cursor);
            }
        }
    }
}

impl Backend for FfiBackend {
    fn is_available(&self) -> bool {
        !self.broken.load(Ordering::Acquire)
    }

    fn supports_prefix_cache(&self) -> bool {
        self.prefix_cache_enabled
    }

    fn uses_live_prefix_cache(&self) -> bool {
        self.prefix_cache_enabled && self.ext.attach_prefix.is_some()
    }

    fn submit_batch(
        &self,
        _ticket: &DispatchTicket,
        request: &BatchRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError> {
        if self.broken.load(Ordering::Acquire) {
            return Err(BackendError::Unavailable);
        }
        if request.cancel.load(Ordering::Acquire) {
            return Err(BackendError::Cancelled);
        }
        let len = request.input_tokens.len();
        // Leave at least one prompt token to prefill when a software checkpoint
        // covers the whole prompt; the engine cannot emit without a last token.
        let prefix_tokens = if self.prefix_cache_enabled && len > 0 {
            request
                .prefix
                .as_ref()
                .map(|prefix| (prefix.matched_tokens as usize).min(len - 1))
                .unwrap_or(0)
        } else {
            0
        };
        let total = len.saturating_sub(prefix_tokens);
        if total == 0 {
            return Err(BackendError::Rejected(
                "prompt has no tokens after cached prefix".to_owned(),
            ));
        }
        let gen_start = u32::try_from(prefix_tokens + total)
            .map_err(|_| BackendError::Rejected("prompt position exceeds ABI range".to_owned()))?;
        self.start_worker()?;
        if self.broken.load(Ordering::Acquire) {
            return Err(BackendError::Unavailable);
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let job = Job {
            request: RequestRef(request as *const BatchRequest),
            sink: SinkRef::new(sink),
            prefix_tokens,
            total,
            gen_start,
            completion: tx,
        };
        self.queue
            .push(job)
            .map_err(|_| BackendError::Unavailable)?;
        match rx.recv() {
            Ok(result) => result,
            Err(_) => Err(BackendError::Unavailable),
        }
    }
}

/// Explicit fail-closed production placeholder used when no kernel library is
/// linked. It never pretends to be a working model backend.
pub struct UnavailableBackend;

impl Backend for UnavailableBackend {
    fn submit_batch(
        &self,
        _ticket: &DispatchTicket,
        _request: &BatchRequest,
        _sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError> {
        Err(BackendError::Unavailable)
    }

    fn is_available(&self) -> bool {
        false
    }
}

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;
const MFD_CLOEXEC: c_uint = 1;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
}

struct DlLibrary {
    handle: *mut c_void,
}

// SAFETY: the handle is only used for `dlclose` on drop; symbol resolution
// happens during open, and every engine/worker call is serialized by its owner.
unsafe impl Send for DlLibrary {}
unsafe impl Sync for DlLibrary {}

impl DlLibrary {
    fn open(path: &str) -> Result<Self, String> {
        let cpath =
            CString::new(path).map_err(|_| "shared library path contains a NUL byte".to_owned())?;
        // SAFETY: `cpath` is NUL-terminated and valid for the call.
        let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            return Err(format!("dlopen({path}) failed: {}", last_dl_error()));
        }
        Ok(Self { handle })
    }

    fn required_symbol<T: Copy>(&self, name: &CStr) -> Result<T, String> {
        // SAFETY: `self.handle` is a live library handle and `name` is NUL-terminated.
        let raw = unsafe { dlsym(self.handle, name.as_ptr()) };
        Self::cast_symbol(raw, name)
    }

    fn optional_symbol<T: Copy>(&self, name: &CStr) -> Result<Option<T>, String> {
        // SAFETY: `self.handle` is a live library handle and `name` is NUL-terminated.
        let raw = unsafe { dlsym(self.handle, name.as_ptr()) };
        if raw.is_null() {
            return Ok(None);
        }
        Self::cast_symbol(raw, name).map(Some)
    }

    fn cast_symbol<T: Copy>(raw: *mut c_void, name: &CStr) -> Result<T, String> {
        if raw.is_null() {
            return Err(format!(
                "dynamic symbol {name:?} not found: {}",
                last_dl_error()
            ));
        }
        if size_of::<T>() != size_of::<*mut c_void>() {
            return Err(format!(
                "dynamic symbol {name:?} has an unsupported function pointer width"
            ));
        }
        // SAFETY: `raw` is a function address returned by `dlsym`, and C
        // function pointers and `*mut c_void` have the same size (checked).
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&raw) })
    }
}

impl Drop for DlLibrary {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `handle` came from `dlopen` and is closed exactly once.
            unsafe { dlclose(self.handle) };
        }
    }
}

fn last_dl_error() -> String {
    // SAFETY: `dlerror` returns null or a NUL-terminated libc-owned string.
    let raw = unsafe { dlerror() };
    if raw.is_null() {
        return "unknown dynamic loader error".to_owned();
    }
    // SAFETY: non-null pointer is a NUL-terminated string per `dlerror(3)`.
    unsafe { CStr::from_ptr(raw) }
        .to_string_lossy()
        .into_owned()
}

fn c_buffer_string(buffer: &[c_char]) -> String {
    let bytes: Vec<u8> = buffer
        .iter()
        .take_while(|&&value| value != 0)
        .map(|&value| value as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn c_string(value: &str, what: &str) -> Result<CString, String> {
    CString::new(value).map_err(|_| format!("{what} contains a NUL byte"))
}

fn c_optional_string(value: Option<&str>, what: &str) -> Result<Option<CString>, String> {
    value.map(|text| c_string(text, what)).transpose()
}

fn shard_len(path: &str) -> Result<u64, String> {
    std::fs::metadata(path)
        .map(|meta| meta.len())
        .map_err(|err| format!("cannot stat shard {path}: {err}"))
}

fn null_link_cfg() -> HmRuntimeLinkCfg {
    HmRuntimeLinkCfg {
        dev_name: std::ptr::null(),
        netdev: std::ptr::null(),
        local_ip: std::ptr::null(),
        peer_ip: std::ptr::null(),
        peer_id: 0,
        gid_index: 0,
        port_num: 0,
        reserved: 0,
    }
}

#[derive(Clone, Debug)]
pub struct LiveFabricLink {
    pub dev_name: String,
    pub netdev: String,
    pub local_ip: String,
    pub peer_ip: String,
    pub peer_id: u32,
    pub gid_index: u8,
    pub port_num: u8,
}

#[derive(Clone, Debug)]
pub struct LiveFabricConfig {
    pub node_id: u32,
    pub qps_per_peer: u32,
    pub timeout_ms: u32,
    pub key_path: String,
    pub links: Vec<LiveFabricLink>,
    pub engram_layer1_path: Option<String>,
    pub engram_layer14_path: Option<String>,
    pub engram_token_map_path: Option<String>,
    pub engram_hot_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct LiveRuntimeConfig {
    pub lib_path: String,
    pub index_path: String,
    pub tokenizer_path: String,
    pub text_shard: String,
    pub mtp_shard: Option<String>,
    pub vision_shard: Option<String>,
    pub kv_pool_bytes: u64,
    pub hot_cache_bytes: u64,
    pub load_queue_depth: u32,
    pub verify_shards: bool,
    pub spec_enabled: bool,
    pub mixed_batch: bool,
    pub max_batch_seqs: usize,
    pub mixed_prefill_chunk: usize,
    pub fabric: LiveFabricConfig,
}

pub struct LiveRuntimeBackend {
    inner: FfiBackend,
    _lib: DlLibrary,
}

impl LiveRuntimeBackend {
    pub fn open(config: &LiveRuntimeConfig) -> Result<Self, String> {
        let lib = DlLibrary::open(&config.lib_path)?;
        let create: HmEngineCreateFn = lib.required_symbol(c"hm_engine_create")?;
        let destroy: HmEngineDestroyFn = lib.required_symbol(c"hm_engine_destroy")?;
        let load_shards: HmEngineLoadShardsFn = lib.required_symbol(c"hm_engine_load_shards")?;
        let step_batch: HmStepBatchFn = lib.required_symbol(c"hm_engine_step_batch")?;
        let connect_fabric: HmEngineConnectFabricFn =
            lib.required_symbol(c"hm_engine_connect_fabric")?;
        let ext = FfiExtensions {
            stage_prefill_tokens: lib.optional_symbol(c"hm_engine_stage_prefill_tokens")?,
            set_seq_images: lib.optional_symbol(c"hm_engine_set_seq_images")?,
            set_seq_sampling: lib.optional_symbol(c"hm_engine_set_seq_sampling")?,
            attach_prefix: lib.optional_symbol(c"hm_engine_attach_prefix")?,
        };
        let prefix_cache_enabled = ext.attach_prefix.is_some();
        if config.fabric.links.len() > 2 {
            return Err("fabric supports at most 2 RDMA links".to_owned());
        }

        let index_path = c_string(&config.index_path, "index path")?;
        let tokenizer_path = c_string(&config.tokenizer_path, "tokenizer path")?;
        let text_path = c_string(&config.text_shard, "text shard path")?;
        let mtp_path = c_optional_string(config.mtp_shard.as_deref(), "MTP shard path")?;
        let vision_path = c_optional_string(config.vision_shard.as_deref(), "vision shard path")?;
        let text_bytes = shard_len(&config.text_shard)?;
        let mtp_bytes = match &config.mtp_shard {
            Some(path) => shard_len(path)?,
            None => 0,
        };
        let vision_bytes = match &config.vision_shard {
            Some(path) => shard_len(path)?,
            None => 0,
        };
        let key_path = c_string(&config.fabric.key_path, "RDMA key path")?;
        let link_strings: Vec<(CString, CString, CString, CString)> = config
            .fabric
            .links
            .iter()
            .map(|link| {
                Ok((
                    c_string(&link.dev_name, "RDMA device")?,
                    c_string(&link.netdev, "RDMA netdev")?,
                    c_string(&link.local_ip, "RDMA local IP")?,
                    c_string(&link.peer_ip, "RDMA peer IP")?,
                ))
            })
            .collect::<Result<_, String>>()?;
        let engram_l1 = c_optional_string(
            config.fabric.engram_layer1_path.as_deref(),
            "Engram L1 path",
        )?;
        let engram_l14 = c_optional_string(
            config.fabric.engram_layer14_path.as_deref(),
            "Engram L14 path",
        )?;
        let engram_map = c_optional_string(
            config.fabric.engram_token_map_path.as_deref(),
            "Engram token map path",
        )?;
        let mut c_links = [null_link_cfg(), null_link_cfg()];
        for (index, link) in config.fabric.links.iter().enumerate() {
            let (dev_name, netdev, local_ip, peer_ip) = &link_strings[index];
            c_links[index] = HmRuntimeLinkCfg {
                dev_name: dev_name.as_ptr(),
                netdev: netdev.as_ptr(),
                local_ip: local_ip.as_ptr(),
                peer_ip: peer_ip.as_ptr(),
                peer_id: link.peer_id,
                gid_index: link.gid_index,
                port_num: link.port_num,
                reserved: 0,
            };
        }

        let engine_cfg = HmEngineConfig {
            abi_version: HM_ENGINE_ABI_VERSION,
            rank: HM_ENGINE_WORLD_RANK,
            world_size: u32::from(HM_ENGINE_WORLD_SIZE),
            reserved0: 0,
            kv_pool_bytes: config.kv_pool_bytes,
            hot_cache_bytes: config.hot_cache_bytes,
            load_queue_depth: config.load_queue_depth,
            reserved1: 0,
            index_path: index_path.as_ptr(),
            tokenizer_path: tokenizer_path.as_ptr(),
        };
        let mut engine = std::ptr::null_mut();
        // SAFETY: config pointers are live for the call and `engine` is a valid out slot.
        let status = unsafe { create(&engine_cfg as *const HmEngineConfig, &mut engine) };
        if status != 0 {
            if !engine.is_null() {
                // SAFETY: engine handle came from `create` and has no other owner.
                unsafe { destroy(engine) };
            }
            return Err(format!("hm_engine_create failed with status {status}"));
        }
        if engine.is_null() {
            return Err("hm_engine_create returned a null engine".to_owned());
        }

        let shards_req = HmLoadShardsReq {
            text_path: text_path.as_ptr(),
            mtp_path: mtp_path
                .as_ref()
                .map_or(std::ptr::null(), |path| path.as_ptr()),
            vision_path: vision_path
                .as_ref()
                .map_or(std::ptr::null(), |path| path.as_ptr()),
            expected_bytes: [text_bytes, mtp_bytes, vision_bytes],
            text_role: 0,
            mtp_role: 0,
            vision_role: 0,
            verify_blake3: u32::from(config.verify_shards),
        };
        let mut shards_out = HmLoadShardsOut::default();
        // SAFETY: engine is live; request/out pointers are valid stack values.
        let status = unsafe { load_shards(engine, &shards_req, &mut shards_out) };
        if status != 0 {
            // SAFETY: engine was created by this function and not handed off.
            unsafe { destroy(engine) };
            return Err(format!(
                "hm_engine_load_shards failed with status {status} (stage {}, file {}, tensor {})",
                shards_out.error_stage, shards_out.error_file, shards_out.error_tensor_id
            ));
        }

        let fabric_cfg = HmRuntimeFabricConfig {
            abi_version: HM_RUNTIME_ABI_VERSION,
            node_id: config.fabric.node_id,
            qps_per_peer: config.fabric.qps_per_peer,
            timeout_ms: config.fabric.timeout_ms,
            key_path: key_path.as_ptr(),
            links: c_links,
            engram_layer1_path: engram_l1
                .as_ref()
                .map_or(std::ptr::null(), |path| path.as_ptr()),
            engram_layer14_path: engram_l14
                .as_ref()
                .map_or(std::ptr::null(), |path| path.as_ptr()),
            engram_token_map_path: engram_map
                .as_ref()
                .map_or(std::ptr::null(), |path| path.as_ptr()),
            engram_hot_bytes: config.fabric.engram_hot_bytes,
        };
        // SAFETY: engine is live and all fabric config pointers are live for the call.
        let status = unsafe { connect_fabric(engine, &fabric_cfg as *const HmRuntimeFabricConfig) };
        if status != 0 {
            // SAFETY: engine was created by this function and not handed off.
            unsafe { destroy(engine) };
            return Err(format!(
                "hm_engine_connect_fabric failed with status {status}"
            ));
        }

        // SAFETY: `engine` is a live handle produced by the same library as
        // `destroy`; `FfiBackend` becomes its sole owner.
        let inner = unsafe {
            FfiBackend::new(engine, step_batch)
                .with_extensions(ext)
                .with_destroy(destroy)
                .with_eos_token_id(shards_out.eos_token_id)
                .with_spec_enabled(config.spec_enabled)
                .with_prefix_cache(prefix_cache_enabled)
                .with_mixed_batch(config.mixed_batch)
                .with_max_batch_seqs(config.max_batch_seqs)
                .with_mixed_prefill_chunk(config.mixed_prefill_chunk)
        };
        Ok(Self { inner, _lib: lib })
    }
}

impl Backend for LiveRuntimeBackend {
    fn is_available(&self) -> bool {
        self.inner.is_available()
    }

    fn supports_prefix_cache(&self) -> bool {
        self.inner.supports_prefix_cache()
    }

    fn uses_live_prefix_cache(&self) -> bool {
        self.inner.uses_live_prefix_cache()
    }

    fn submit_batch(
        &self,
        ticket: &DispatchTicket,
        request: &BatchRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError> {
        self.inner.submit_batch(ticket, request, sink)
    }
}

/// CPU Tool Armor guardrail hook. Invoked only after the primary model emits
/// one or more complete tool calls, never before inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArmorCall {
    pub name: String,
    pub arguments_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArmorJob {
    pub user_id: u32,
    pub user_prompt: String,
    pub calls: Vec<ArmorCall>,
    pub d1_attention: &'static str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArmorVerdict {
    Allow,
    SoftDeny(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArmorError {
    Unavailable,
    Failed(String),
    TimedOut,
}

pub trait ArmorGuard: Send + Sync {
    fn inspect_tool_calls(&self, job: &ArmorJob) -> Result<ArmorVerdict, ArmorError>;

    fn is_available(&self) -> bool {
        true
    }

    fn supports_prefix_cache(&self) -> bool {
        true
    }
}

/// Fail-closed default when no CPU Tool Armor worker is connected.
pub struct UnavailableArmor;

impl ArmorGuard for UnavailableArmor {
    fn inspect_tool_calls(&self, _job: &ArmorJob) -> Result<ArmorVerdict, ArmorError> {
        Err(ArmorError::Unavailable)
    }

    fn is_available(&self) -> bool {
        false
    }
}

#[derive(Clone, Debug)]
pub struct LiveArmorConfig {
    pub lib_path: String,
    pub model_dir: String,
    pub timeout_ms: u32,
    pub threads: u32,
}

pub struct LiveArmorGuard {
    armor: *mut c_void,
    guard_calls: HmArmorGuardToolCallsFn,
    set_fabric_state: HmArmorSetFabricStateFn,
    close: HmArmorCloseFn,
    timeout_ms: u32,
    _lib: DlLibrary,
}

// SAFETY: the d1-2B guard serializes forward passes internally and the library
// stays loaded until `Drop` runs after the last caller.
unsafe impl Send for LiveArmorGuard {}
unsafe impl Sync for LiveArmorGuard {}

impl LiveArmorGuard {
    pub fn open(config: &LiveArmorConfig) -> Result<Self, String> {
        let lib = DlLibrary::open(&config.lib_path)?;
        let open: HmArmorOpenFn = lib.required_symbol(c"hm_armor_open")?;
        let close: HmArmorCloseFn = lib.required_symbol(c"hm_armor_close")?;
        let set_fabric_state: HmArmorSetFabricStateFn =
            lib.required_symbol(c"hm_armor_set_fabric_state")?;
        let guard_calls: HmArmorGuardToolCallsFn =
            lib.required_symbol(c"hm_armor_guard_tool_calls")?;
        let model_dir = c_string(&config.model_dir, "armor model dir")?;
        let cfg = HmArmorConfig {
            model_dir: model_dir.as_ptr(),
            timeout_ms: config.timeout_ms,
            threads: config.threads,
            mlock_weights: 0,
            max_tokens: 0,
            danger_allow_below: 0.0,
            explicit_allow_at_least: 0.0,
        };
        let mut armor = std::ptr::null_mut();
        let mut err: [c_char; 512] = [0; 512];
        // SAFETY: config pointers are live for the call; armor/err are valid out buffers.
        let status = unsafe { open(&cfg, &mut armor, err.as_mut_ptr(), err.len()) };
        if status != HM_ARMOR_OK {
            if !armor.is_null() {
                // SAFETY: guard handle came from `open` and has no other owner.
                unsafe { close(armor) };
            }
            return Err(format!(
                "hm_armor_open failed with status {status}: {}",
                c_buffer_string(&err)
            ));
        }
        if armor.is_null() {
            return Err("hm_armor_open returned a null guard".to_owned());
        }
        Ok(Self {
            armor,
            guard_calls,
            set_fabric_state,
            close,
            timeout_ms: config.timeout_ms,
            _lib: lib,
        })
    }
}

impl ArmorGuard for LiveArmorGuard {
    fn inspect_tool_calls(&self, job: &ArmorJob) -> Result<ArmorVerdict, ArmorError> {
        if job.calls.is_empty() {
            return Ok(ArmorVerdict::Allow);
        }
        let request = CString::new(job.user_prompt.as_str())
            .map_err(|_| ArmorError::Failed("armor user prompt contains a NUL byte".to_owned()))?;
        // SAFETY: `self.armor` is a live guard owned by `self`.
        unsafe { (self.set_fabric_state)(self.armor, HM_ARMOR_FABRIC_IDLE) };
        for chunk in job.calls.chunks(HM_ARMOR_MAX_CALLS) {
            let mut tools = Vec::with_capacity(chunk.len());
            let mut arguments = Vec::with_capacity(chunk.len());
            for call in chunk {
                tools.push(CString::new(call.name.as_str()).map_err(|_| {
                    ArmorError::Failed("armor tool name contains a NUL byte".to_owned())
                })?);
                arguments.push(CString::new(call.arguments_json.as_str()).map_err(|_| {
                    ArmorError::Failed("armor tool arguments contain a NUL byte".to_owned())
                })?);
            }
            let c_calls: Vec<HmArmorToolCall> = tools
                .iter()
                .zip(arguments.iter())
                .map(|(tool, arguments_json)| HmArmorToolCall {
                    call_id: std::ptr::null(),
                    tool: tool.as_ptr(),
                    arguments_json: arguments_json.as_ptr(),
                })
                .collect();
            let mut verdicts = vec![
                HmArmorCallVerdict {
                    verdict: HM_ARMOR_ALLOW,
                    danger_p: 0.0,
                    explicit_p: 0.0,
                    reason: [0; ARMOR_REASON_CAP],
                };
                c_calls.len()
            ];
            let mut err: [c_char; 512] = [0; 512];
            // SAFETY: all pointers live for the synchronous call and `verdicts`
            // has one output entry per call.
            let status = unsafe {
                (self.guard_calls)(
                    self.armor,
                    request.as_ptr(),
                    c_calls.as_ptr(),
                    c_calls.len(),
                    verdicts.as_mut_ptr(),
                    self.timeout_ms,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if status == HM_ARMOR_ERR_TIMEOUT {
                return Err(ArmorError::TimedOut);
            }
            if status != HM_ARMOR_OK {
                return Err(ArmorError::Failed(format!(
                    "hm_armor_guard_tool_calls failed with status {status}: {}",
                    c_buffer_string(&err)
                )));
            }
            for verdict in &verdicts {
                match verdict.verdict {
                    HM_ARMOR_ALLOW => {}
                    HM_ARMOR_SOFT_DENY => {
                        let reason = c_buffer_string(&verdict.reason);
                        let reason = if reason.is_empty() {
                            "Tool Armor soft-denied the tool call".to_owned()
                        } else {
                            reason
                        };
                        return Ok(ArmorVerdict::SoftDeny(reason));
                    }
                    other => {
                        return Err(ArmorError::Failed(format!(
                            "hm_armor_guard_tool_calls returned unknown verdict {other}"
                        )));
                    }
                }
            }
        }
        Ok(ArmorVerdict::Allow)
    }

    fn is_available(&self) -> bool {
        true
    }

    fn supports_prefix_cache(&self) -> bool {
        true
    }
}

impl Drop for LiveArmorGuard {
    fn drop(&mut self) {
        if !self.armor.is_null() {
            // SAFETY: `armor` came from `hm_armor_open` and is closed once.
            unsafe { (self.close)(self.armor) };
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioResult {
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioError {
    Unavailable,
    Failed(String),
}

pub trait AudioBackend: Send + Sync {
    fn transcribe(
        &self,
        user_id: u32,
        model: &str,
        filename: &str,
        bytes: &[u8],
    ) -> Result<AudioResult, AudioError>;

    fn is_available(&self) -> bool {
        true
    }

    fn supports_prefix_cache(&self) -> bool {
        true
    }
}

/// Fail-closed audio worker when the dedicated NPU worker is not connected.
pub struct UnavailableAudio;

impl AudioBackend for UnavailableAudio {
    fn transcribe(
        &self,
        _user_id: u32,
        _model: &str,
        _filename: &str,
        _bytes: &[u8],
    ) -> Result<AudioResult, AudioError> {
        Err(AudioError::Unavailable)
    }

    fn is_available(&self) -> bool {
        false
    }
}

#[derive(Clone, Debug)]
pub struct LiveAudioConfig {
    pub lib_path: String,
    pub model_dir: String,
    pub npu_backend_lib: Option<String>,
    pub device_path: Option<String>,
}

pub struct LiveAudioBackend {
    worker: *mut c_void,
    transcribe_wav: HmAudioTranscribeWavFn,
    close: HmAudioWorkerCloseFn,
    call_lock: Mutex<()>,
    _lib: DlLibrary,
}

// SAFETY: worker calls are serialized by `call_lock`, and the library stays
// loaded until `Drop` runs after the last caller.
unsafe impl Send for LiveAudioBackend {}
unsafe impl Sync for LiveAudioBackend {}

impl LiveAudioBackend {
    pub fn open(config: &LiveAudioConfig) -> Result<Self, String> {
        let lib = DlLibrary::open(&config.lib_path)?;
        let open: HmAudioWorkerOpenFn = lib.required_symbol(c"hm_audio_worker_open")?;
        let close: HmAudioWorkerCloseFn = lib.required_symbol(c"hm_audio_worker_close")?;
        let transcribe_wav: HmAudioTranscribeWavFn =
            lib.required_symbol(c"hm_audio_transcribe_wav")?;
        let model_dir = c_string(&config.model_dir, "audio model dir")?;
        let npu_backend =
            c_optional_string(config.npu_backend_lib.as_deref(), "audio NPU backend path")?;
        let device = c_optional_string(config.device_path.as_deref(), "audio device path")?;
        let cfg = HmAudioConfig {
            model_dir: model_dir.as_ptr(),
            npu_backend_lib: npu_backend
                .as_ref()
                .map_or(std::ptr::null(), |path| path.as_ptr()),
            device_path: device
                .as_ref()
                .map_or(std::ptr::null(), |path| path.as_ptr()),
        };
        let mut worker = std::ptr::null_mut();
        let mut err: [c_char; 512] = [0; 512];
        // SAFETY: config pointers are live for the call; worker/err are valid out buffers.
        let status = unsafe { open(&cfg, &mut worker, err.as_mut_ptr(), err.len()) };
        if status != HM_AUDIO_OK {
            if !worker.is_null() {
                // SAFETY: worker handle came from `open` and has no other owner.
                unsafe { close(worker) };
            }
            return Err(format!(
                "hm_audio_worker_open failed with status {status}: {}",
                c_buffer_string(&err)
            ));
        }
        if worker.is_null() {
            return Err("hm_audio_worker_open returned a null worker".to_owned());
        }
        Ok(Self {
            worker,
            transcribe_wav,
            close,
            call_lock: Mutex::new(()),
            _lib: lib,
        })
    }
}

impl AudioBackend for LiveAudioBackend {
    fn transcribe(
        &self,
        _user_id: u32,
        _model: &str,
        _filename: &str,
        bytes: &[u8],
    ) -> Result<AudioResult, AudioError> {
        if bytes.is_empty() {
            return Err(AudioError::Failed("audio upload is empty".to_owned()));
        }
        let _guard = self
            .call_lock
            .lock()
            .map_err(|_| AudioError::Failed("audio worker lock poisoned".to_owned()))?;
        // SAFETY: `memfd_create` is a Linux libc syscall wrapper and the name is NUL-terminated.
        let raw_fd = unsafe { memfd_create(c"halomesh-audio".as_ptr(), MFD_CLOEXEC) };
        if raw_fd < 0 {
            return Err(AudioError::Failed(format!(
                "memfd_create failed: {}",
                io::Error::last_os_error()
            )));
        }
        // SAFETY: `raw_fd` is a fresh owned descriptor returned by memfd_create.
        let mut file = unsafe { std::fs::File::from_raw_fd(raw_fd) };
        file.write_all(bytes)
            .map_err(|err| AudioError::Failed(format!("cannot stage audio upload: {err}")))?;
        let path = c_string(
            &format!("/proc/self/fd/{}", file.as_raw_fd()),
            "audio memfd path",
        )
        .map_err(AudioError::Failed)?;
        let opts = HmAudioOptions {
            language: std::ptr::null(),
            transcript_mode: HM_AUDIO_VERBATIM,
        };
        let mut out_text = vec![0u8; AUDIO_TEXT_CAP];
        let mut used: usize = 0;
        let mut err: [c_char; 512] = [0; 512];
        // SAFETY: `path`, `opts`, `out_text`, `used` and `err` live across this
        // synchronous call and `self.worker` is valid while `self` is alive.
        let status = unsafe {
            (self.transcribe_wav)(
                self.worker,
                path.as_ptr(),
                &opts as *const HmAudioOptions,
                out_text.as_mut_ptr() as *mut c_char,
                out_text.len(),
                &mut used as *mut usize,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if status == HM_AUDIO_ERR_NPU_UNAVAILABLE {
            return Err(AudioError::Unavailable);
        }
        if status != HM_AUDIO_OK {
            return Err(AudioError::Failed(format!(
                "hm_audio_transcribe_wav failed with status {status}: {}",
                c_buffer_string(&err)
            )));
        }
        let used = used.min(out_text.len());
        let text = String::from_utf8(out_text[..used].to_vec())
            .map_err(|_| AudioError::Failed("audio transcript is not valid UTF-8".to_owned()))?;
        Ok(AudioResult { text })
    }

    fn is_available(&self) -> bool {
        true
    }

    fn supports_prefix_cache(&self) -> bool {
        true
    }
}

impl Drop for LiveAudioBackend {
    fn drop(&mut self) {
        if !self.worker.is_null() {
            // SAFETY: `worker` came from `hm_audio_worker_open` and is closed once.
            unsafe { (self.close)(self.worker) };
        }
    }
}

fn split_chunks(text: &str, cap: usize) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let mut end = (start + cap).min(text.len());
        while end > start && !text.is_char_boundary(end) {
            end -= 1;
        }
        if end == start {
            end = text.len();
        }
        out.push(&text[start..end]);
        start = end;
    }
    out
}

/// Deterministic mock for integration and unit tests only.
pub struct MockBackend {
    calls: Mutex<Vec<BatchRequest>>,
    reply: Mutex<Option<String>>,
}

impl Default for MockBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MockBackend {
    pub fn new() -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            reply: Mutex::new(None),
        }
    }

    pub fn with_reply(reply: impl Into<String>) -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            reply: Mutex::new(Some(reply.into())),
        }
    }

    pub fn call_count(&self) -> usize {
        self.calls.lock().map(|guard| guard.len()).unwrap_or(0)
    }

    pub fn last_call(&self) -> Option<BatchRequest> {
        self.calls.lock().ok()?.last().cloned()
    }
}

impl Backend for MockBackend {
    fn submit_batch(
        &self,
        _ticket: &DispatchTicket,
        request: &BatchRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError> {
        if request.cancel.load(Ordering::Acquire) {
            return Err(BackendError::Cancelled);
        }
        if let Ok(mut calls) = self.calls.lock() {
            calls.push(request.clone());
        }
        let prompt: String = request
            .input_tokens
            .iter()
            .map(|token| token.to_string())
            .collect::<Vec<_>>()
            .join(" ");
        let reply = self
            .reply
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
            .unwrap_or_else(|| {
                format!(
                    "mock reasoning</think>mock:{}",
                    prompt.chars().take(32).collect::<String>()
                )
            });
        let chunks = split_chunks(&reply, TOKEN_TEXT_CAP);
        if chunks.is_empty() {
            sink.emit(0, "", 0, 0);
        } else {
            for (index, chunk) in chunks.iter().enumerate() {
                if request.cancel.load(Ordering::Acquire) {
                    return Err(BackendError::Cancelled);
                }
                if !sink.emit(0, chunk, index as u32, 0) {
                    return Err(BackendError::Rejected(
                        "token sink rejected output".to_owned(),
                    ));
                }
            }
        }
        let output_tokens = u64::from(request.max_tokens.min(8));
        let finish_reason = if u64::from(request.max_tokens) <= output_tokens {
            FinishReason::Length
        } else {
            FinishReason::Stop
        };
        Ok(BatchResult {
            output_text: reply,
            input_tokens: request.input_tokens.len() as u64,
            output_tokens: output_tokens.max(1),
            cache_hit_tokens: request
                .prefix
                .as_ref()
                .map(|prefix| prefix.matched_tokens as u64)
                .unwrap_or(0),
            finish_reason,
        })
    }
}
