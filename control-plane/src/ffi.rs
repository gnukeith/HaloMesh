//! Thin `extern "C"` ABI v4 boundary, ownership-safe bounded token channel,
//! Tool Armor post-emission hook, and the audio worker seam.
//!
//! Kernels are a separate component. Production selects `FfiBackend` with a
//! linked C ABI function table; when no backend is linked the request fails
//! closed (`BackendError::Unavailable`) instead of silently using the mock.

use std::cell::UnsafeCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::io::{self, Write};
use std::mem::{offset_of, size_of};
use std::os::fd::{AsRawFd, FromRawFd};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};

use crate::keys::{AuthContext, KeyStore};
use crate::prefix::{IMAGE_TOKEN_ID, MAX_IMAGE_ROWS, NEMO_PAGE_TOKENS, nemo_request_pages};
use crate::scheduler::{
    AdmissionLease, BlockingSink, FabricGate, LeaseTeardown, MAX_SUFFIX_K, StepGuard,
};
use crate::session::{
    DEFAULT_MAX_PARKED_SESSIONS, SessionHasher, SessionKey, SessionRequest, session_state_hash,
    session_ttl,
};
use crate::speculation::{SpecScope, SuffixSpeculator};
use crate::template::DsmlTemplatePlan;
use crate::tokenizer::ModelArch;

/// Proof of scheduler authorization. A resume-only request must also inherit
/// its parked sequence's existing admission before any native dispatch.
/// Constructible only inside `crate::scheduler`, preventing safe callers from
/// invoking `Backend::submit_batch` without passing the verified guards.
#[derive(Clone)]
pub(crate) struct DispatchGate {
    pub(crate) keys: Arc<KeyStore>,
    pub(crate) auth: AuthContext,
}

impl std::fmt::Debug for DispatchGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DispatchGate")
    }
}

#[derive(Debug, Clone)]
pub struct DispatchTicket {
    pub(crate) _private: (),
    pub(crate) gate: Option<DispatchGate>,
}

pub const HM_ENGINE_ABI_VERSION: u32 = 4;
pub const HM_ENGINE_WORLD_SIZE: u16 = 3;
pub const HM_STEP_MAX_SLOTS: usize = 256;
pub const HM_STEP_PAGE_MAP: usize = 4;
pub const HM_STEP_INLINE_TOKENS: usize = 256;
pub const HM_STEP_PREFETCH_ROWS: usize = 48;
pub const HM_STEP_PREFILL_RING_TOKENS: usize = 8192;
pub const HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS: u32 = 1;
pub const HM_KV_PAGE_BYTES: u32 = 113_920;
pub const HM_KV_PAGE_SLOTS: u32 = 37_701;
/// Target NemoChonk GGUF split count: six for Flash, two for Nano.
pub const GGUF_SHARD_COUNT: usize = if cfg!(feature = "nemo-nano") { 2 } else { 6 };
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
/// Hard floor for a mixed prefill+decode chunk.
pub const HM_MIXED_PREFILL_CHUNK_MIN: usize = 16;
/// Default minimum mixed prefill+decode chunk. Kept at the hard floor so
/// short wall-clock headroom can shrink instead of forcing a 64-token burst.
pub const DEFAULT_MIXED_PREFILL_CHUNK_MIN: usize = HM_MIXED_PREFILL_CHUNK_MIN;
/// Default mixed prefill+decode chunk cap.
pub const DEFAULT_MIXED_PREFILL_CHUNK: usize = 256;
pub const HM_MIXED_PREFILL_CHUNK_MAX: usize = 512;
pub const DEFAULT_STEP_BUDGET_MS: f64 = 120.0;
pub const MIN_STEP_BUDGET_MS: f64 = 64.0;
pub const MAX_STEP_BUDGET_MS: f64 = 500.0;
pub const DEFAULT_DECODE_STEP_MS: f64 = 70.4;
pub const DEFAULT_PREFILL_MS_PER_TOK: f64 = 1.39;
const MIN_PREFILL_US_PER_TOK: u64 = 10;
/// Larger text-only prefill chunk used when no other sequence is actively
/// decoding, amortizing MoE expert reads on long prompts.
pub const HM_PREFILL_RING_CHUNK_SOLO: usize = 4096;
pub const DEFAULT_SOLO_PREFILL_CHUNK: usize = 4096;
pub const MIN_SOLO_PREFILL_CHUNK: usize = 512;
pub const MAX_PREFILL_RING_CHUNK: usize = HM_STEP_PREFILL_RING_TOKENS;
/// Live cross-request prefix reuse granularity and minimum prompt length.
pub const HM_LIVE_PREFIX_GRANULARITY: u32 = 128;
pub const HM_LIVE_PREFIX_MIN_TOKENS: usize = 129;
const PREFIX_SCOPE_DOMAIN: &[u8] = b"halomesh-prefix-v1";
pub const HM_RUNTIME_ABI_VERSION: u32 = 4;
pub const HM_DRAFT_SOURCE_SUFFIX: u32 = 1;
pub const HM_DRAFT_SOURCE_TEMPLATE: u32 = 2;
pub const HM_DRAFT_SOURCE_POOL: u32 = 3;
pub const HM_ENGINE_WORLD_RANK: u32 = 0;
pub const HM_ARMOR_MAX_CALLS: usize = 8;
pub const HM_ARMOR_MAX_CHOICE_CALLS: usize = 16;
/// Native `d1-2B` packed prompt cap enforced before any FabricGate lease.
pub const HM_ARMOR_MAX_TOKENS: usize = 2048;
pub const DEFAULT_MAX_BATCH_SEQS: usize = 64;
pub const HM_MAX_BATCH_SEQS: usize = HM_STEP_MAX_SLOTS;
const HM_ENGINE_E_HIP: c_int = 2;
const HM_ENGINE_E_RDMA: c_int = 4;
const HM_ENGINE_E_NONFINITE: c_int = 10;
const HM_ARMOR_OK: c_int = 0;
const HM_ARMOR_ERR_TIMEOUT: c_int = -3;
const HM_ARMOR_ERR_OVER_TOKEN_BUDGET: c_int = -9;
const HM_ARMOR_ERR_CANCELLED: c_int = -10;
const HM_ARMOR_ERR_AMBIGUOUS_HISTORY: c_int = -11;
const HM_ARMOR_DEFAULT_TIMEOUT_MS: u64 = 80;
const HM_ARMOR_ALLOW: c_int = 0;
const HM_ARMOR_SOFT_DENY: c_int = 1;
const HM_ARMOR_FABRIC_IDLE: c_int = 0;
const HM_AUDIO_OK: c_int = 0;
const HM_AUDIO_ERR_NPU_UNAVAILABLE: c_int = -2;
const HM_AUDIO_VERBATIM: c_int = 0;
const AUDIO_TEXT_CAP: usize = 64 * 1024;
const ARMOR_REASON_CAP: usize = 192;

fn status_is_fatal(status: c_int) -> bool {
    status <= -4
        || status == HM_ENGINE_E_HIP
        || status == HM_ENGINE_E_RDMA
        || status == HM_ENGINE_E_NONFINITE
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
    pub total_prompt_tokens: u32,
    pub late_flags: u32,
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
            total_prompt_tokens: 0,
            late_flags: 0,
        }
    }
}

/// Lockstep step descriptor sent identically to all ranks (13560 bytes).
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

/// 64B-aligned reusable step descriptor owned by the engine worker.
#[repr(C, align(64))]
struct AlignedBatch {
    batch: HmStepBatch,
    prev_slots: usize,
    prev_inline: usize,
}

impl AlignedBatch {
    fn new() -> Box<Self> {
        Box::new(Self {
            batch: HmStepBatch::empty(0),
            prev_slots: 0,
            prev_inline: 0,
        })
    }

    fn reset(&mut self, step_id: u64, n_slots: usize, n_inline: usize) {
        let batch = &mut self.batch;
        batch.step_id = step_id;
        batch.abi_version = HM_ENGINE_ABI_VERSION;
        batch.world_size = HM_ENGINE_WORLD_SIZE;
        batch.flags = 0;
        batch.n_slots = n_slots as u32;
        batch.reserved0 = 0;
        batch.kv_generation = 0;
        batch.tree_mask_lo = 0;
        batch.tree_mask_hi = 0;
        batch.n_inline_tokens = n_inline as u32;
        batch.token_ring_slot = 0;
        batch.token_ring_offset = 0;
        batch.token_ring_count = 0;
        batch.prefetch_rows = [0; HM_STEP_PREFETCH_ROWS];
        let clear_slots = self.prev_slots.max(n_slots).min(HM_STEP_MAX_SLOTS);
        for slot in &mut batch.slots[..clear_slots] {
            *slot = HmStepSlot::empty();
        }
        let clear_inline = self.prev_inline.max(n_inline).min(HM_STEP_INLINE_TOKENS);
        batch.inline_tokens[..clear_inline].fill(0);
        self.prev_slots = n_slots.min(HM_STEP_MAX_SLOTS);
        self.prev_inline = n_inline.min(HM_STEP_INLINE_TOKENS);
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
    pub slot_index: u32,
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
const _: () = assert!(offset_of!(HmStepSlot, total_prompt_tokens) == 40);
const _: () = assert!(offset_of!(HmStepSlot, late_flags) == 44);
const _: () = assert!(size_of::<HmStepBatch>() == 13560);
const _: () = assert!(offset_of!(HmStepBatch, reserved0) == 20);
const _: () = assert!(offset_of!(HmStepBatch, kv_generation) == 24);
const _: () = assert!(offset_of!(HmStepBatch, slots) == 248);
const _: () = assert!(offset_of!(HmStepBatch, inline_tokens) == 12536);
const _: () = assert!(std::mem::align_of::<HmStepBatch>() == 8);
const _: () = assert!(size_of::<HmTokenEvent>() == 40);
const _: () = assert!(offset_of!(HmTokenEvent, slot_index) == 36);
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
    pub gguf_paths: *const *const c_char,
    pub gguf_count: u32,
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
const _: () = assert!(size_of::<HmLoadShardsReq>() == 80);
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
pub type HmSetSeqImagesScopedFn = unsafe extern "C" fn(
    engine: *mut c_void,
    seq_id: u32,
    scope_hash: u64,
    images: *const HmRuntimeImage,
    n_images: u32,
) -> c_int;
pub type HmPurgeScopeFn = unsafe extern "C" fn(engine: *mut c_void, scope_hash: u64) -> c_int;
pub type HmRevokeScopeFn = unsafe extern "C" fn(engine: *mut c_void, scope_hash: u64) -> c_int;
const HM_REVOKE_SCOPE_SYMBOL: &CStr = c"hm_engine_revoke_scope";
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
/// Optional extended prefix attach ABI. Mirrors `hm_engine_attach_prefix`
/// plus boundaries and numeric divergence telemetry outputs.
pub type AttachPrefixExFn = unsafe extern "C" fn(
    engine: *mut c_void,
    seq_id: u32,
    scope_hash: u64,
    tokens: *const u32,
    token_count: u32,
    boundaries: *const u32,
    boundary_count: u32,
    out_matched_tokens: *mut u32,
    out_first_diff_page: *mut u32,
    out_system_tools_page: *mut u32,
) -> c_int;
pub type HmSeedDraftsFn = unsafe extern "C" fn(
    engine: *mut c_void,
    seq_id: u32,
    tokens: *const u32,
    count: u32,
    source: u32,
) -> c_int;
pub type HmSetTextModeFn = unsafe extern "C" fn(engine: *mut c_void, mode: u32) -> c_int;
pub type HmEngineHealthFn = unsafe extern "C" fn(engine: *const c_void) -> c_int;
pub type HmArmorOpenFn = unsafe extern "C" fn(
    cfg: *const HmArmorConfig,
    out: *mut *mut c_void,
    err: *mut c_char,
    err_len: usize,
) -> c_int;
pub type HmArmorCloseFn = unsafe extern "C" fn(armor: *mut c_void);
pub type HmArmorSetFabricStateFn = unsafe extern "C" fn(armor: *mut c_void, state: c_int);
/// Extended guard ABI with cooperative cancellation and optional calibrated
/// thresholds (`thresholds == NULL` selects library defaults).
pub type HmArmorGuardToolCallsExFn = unsafe extern "C" fn(
    armor: *mut c_void,
    trusted_user_request: *const c_char,
    calls: *const HmArmorToolCall,
    n_calls: usize,
    out: *mut HmArmorCallVerdict,
    timeout_ms: u32,
    cancel_flag: *const u32,
    thresholds: *const c_void,
    err: *mut c_char,
    err_len: usize,
) -> c_int;
/// Exact `D1Tokenizer` token-budget preflight. Must not acquire FabricGate,
/// FairMutex, or run any model forward pass.
pub type HmArmorPreflightFn = unsafe extern "C" fn(
    armor: *mut c_void,
    trusted_user_request: *const c_char,
    calls: *const HmArmorToolCall,
    n_calls: usize,
    out_packed_tokens: *mut u32,
    cancel_flag: *const u32,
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
/// Lock-free SPSC token ring capacity: `1024 * 16 B = 16 KiB` per stream.
pub const TOKEN_RING_CAP: usize = 1024;

/// 16-byte ring slot delivered from the engine worker to one SSE consumer.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenSlot {
    pub seq_id: u32,
    pub token_id: u32,
    pub index: u32,
    pub flags: u32,
}

const _: () = assert!(size_of::<TokenSlot>() == 16);

#[derive(Clone, Debug)]
pub struct TokenRingEntry {
    pub slot: TokenSlot,
    pub text: String,
}

#[repr(C, align(32))]
struct TokenTextCell {
    len: u16,
    bytes: [u8; TOKEN_TEXT_CAP],
}

/// 16 KiB lock-free single-producer/single-consumer token ring.
///
/// The engine worker is the only producer; one SSE consumer task drains it.
/// Text storage is allocated lazily only for engines that still emit text.
pub struct TokenRing {
    slots: Box<[UnsafeCell<TokenSlot>]>,
    texts: Option<Box<[UnsafeCell<TokenTextCell>]>>,
    head: AtomicU32,
    tail: AtomicU32,
    waiting: AtomicBool,
    finished: AtomicBool,
    pub wake: Notify,
    pub done: AtomicBool,
    pub failed: AtomicBool,
    pub overflow: AtomicBool,
    pub result: Mutex<Option<Result<BatchResult, BackendError>>>,
    created_at: std::time::Instant,
    first_emit_ns: AtomicU64,
    last_emit_ns: AtomicU64,
}

// SAFETY: slots/texts are disjoint by head/tail ownership and release/acquire
// publication; only one producer and one consumer ever access the ring.
unsafe impl Send for TokenRing {}
unsafe impl Sync for TokenRing {}

impl TokenRing {
    pub fn new() -> Arc<Self> {
        Self::with_text(false)
    }

    pub fn with_text(include_text: bool) -> Arc<Self> {
        let slots: Vec<UnsafeCell<TokenSlot>> = (0..TOKEN_RING_CAP)
            .map(|_| {
                UnsafeCell::new(TokenSlot {
                    seq_id: 0,
                    token_id: 0,
                    index: 0,
                    flags: 0,
                })
            })
            .collect();
        let texts = include_text.then(|| {
            (0..TOKEN_RING_CAP)
                .map(|_| {
                    UnsafeCell::new(TokenTextCell {
                        len: 0,
                        bytes: [0; TOKEN_TEXT_CAP],
                    })
                })
                .collect::<Vec<_>>()
                .into_boxed_slice()
        });
        Arc::new(Self {
            slots: slots.into_boxed_slice(),
            texts,
            head: AtomicU32::new(0),
            tail: AtomicU32::new(0),
            waiting: AtomicBool::new(false),
            finished: AtomicBool::new(false),
            wake: Notify::new(),
            done: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            overflow: AtomicBool::new(false),
            result: Mutex::new(None),
            created_at: std::time::Instant::now(),
            first_emit_ns: AtomicU64::new(0),
            last_emit_ns: AtomicU64::new(0),
        })
    }

    pub fn has_text_storage(&self) -> bool {
        self.texts.is_some()
    }

    pub fn first_emit_at(&self) -> Option<std::time::Instant> {
        let ns = self.first_emit_ns.load(Ordering::Acquire);
        (ns > 0).then(|| self.created_at + std::time::Duration::from_nanos(ns))
    }

    pub fn last_emit_at(&self) -> Option<std::time::Instant> {
        let ns = self.last_emit_ns.load(Ordering::Acquire);
        (ns > 0).then(|| self.created_at + std::time::Duration::from_nanos(ns))
    }

    fn push_raw(&self, slot: TokenSlot, text: Option<&str>) -> bool {
        if self.done.load(Ordering::Acquire)
            || self.failed.load(Ordering::Acquire)
            || self.overflow.load(Ordering::Acquire)
        {
            return false;
        }
        let text_bytes = text.unwrap_or("").as_bytes();
        if text_bytes.len() > TOKEN_TEXT_CAP {
            self.overflow.store(true, Ordering::Release);
            return false;
        }
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if head.wrapping_sub(tail) >= TOKEN_RING_CAP as u32 {
            self.overflow.store(true, Ordering::Release);
            return false;
        }
        let index = head as usize % TOKEN_RING_CAP;
        // SAFETY: producer owns slot `index` until `head` is published; the
        // consumer cannot observe it before the release store below.
        unsafe {
            *self.slots[index].get() = slot;
        }
        if let Some(texts) = &self.texts {
            // SAFETY: same disjoint producer slot as above.
            unsafe {
                let cell = &mut *texts[index].get();
                cell.len = text_bytes.len() as u16;
                cell.bytes[..text_bytes.len()].copy_from_slice(text_bytes);
            }
        }
        let stamp = (self.created_at.elapsed().as_nanos().min(u64::MAX as u128) as u64).max(1);
        let _ = self
            .first_emit_ns
            .compare_exchange(0, stamp, Ordering::Release, Ordering::Relaxed);
        self.last_emit_ns.store(stamp, Ordering::Release);
        self.head.store(head.wrapping_add(1), Ordering::Release);
        true
    }

    /// Coalesce producer wakes: only notify when the consumer is parked, and at
    /// most once until it parks again. The SeqCst fence pairs with `begin_wait`
    /// so a concurrent push/overflow/finish and consumer park cannot miss a wake.
    pub fn wake_step(&self) {
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.waiting.load(Ordering::Acquire) && self.waiting.swap(false, Ordering::AcqRel) {
            self.wake.notify_one();
        }
    }

    pub fn begin_wait(&self) {
        self.waiting.store(true, Ordering::Release);
        std::sync::atomic::fence(Ordering::SeqCst);
    }

    pub fn end_wait(&self) {
        self.waiting.store(false, Ordering::Release);
    }

    pub fn has_pending(&self) -> bool {
        self.head.load(Ordering::Acquire) != self.tail.load(Ordering::Relaxed)
    }

    pub fn has_error(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    pub fn is_aborted(&self) -> bool {
        self.overflow.load(Ordering::Acquire) || self.failed.load(Ordering::Acquire)
    }

    /// Discard all currently buffered unread slots in O(1) without locks.
    pub fn discard(&self) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Relaxed);
        let dropped = head.wrapping_sub(tail) as usize;
        if dropped > 0 {
            self.tail.store(head, Ordering::Release);
        }
        dropped
    }

    pub fn push_slot(&self, slot: TokenSlot) -> bool {
        let ok = self.push_raw(slot, None);
        self.wake_step();
        ok
    }

    pub fn push_slot_with_text(&self, slot: TokenSlot, text: &str) -> bool {
        let ok = self.push_raw(slot, Some(text));
        self.wake_step();
        ok
    }

    /// Push multiple slots and coalesce into one wake at the end of the batch.
    pub fn push_batch(&self, slots: &[TokenSlot]) -> bool {
        let mut all_ok = true;
        for slot in slots {
            if !self.push_raw(*slot, None) {
                all_ok = false;
                break;
            }
        }
        self.wake_step();
        all_ok
    }

    /// Drain available slots in order into `out`. Returns the number drained.
    pub fn drain(&self, out: &mut Vec<TokenSlot>) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Relaxed);
        let mut count = 0usize;
        let mut cursor = tail;
        while cursor != head {
            let index = cursor as usize % TOKEN_RING_CAP;
            // SAFETY: consumer owns ring positions in [tail, head); producer
            // cannot overwrite them until `tail` is advanced below.
            let slot = unsafe { *self.slots[index].get() };
            out.push(slot);
            cursor = cursor.wrapping_add(1);
            count += 1;
        }
        if count > 0 {
            self.tail.store(head, Ordering::Release);
        }
        count
    }

    /// Drain slots plus optional engine-emitted text into `out`.
    pub fn drain_entries(&self, out: &mut Vec<TokenRingEntry>) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Relaxed);
        let mut count = 0usize;
        let mut cursor = tail;
        while cursor != head {
            let index = cursor as usize % TOKEN_RING_CAP;
            // SAFETY: consumer owns ring positions in [tail, head).
            let slot = unsafe { *self.slots[index].get() };
            let text = match &self.texts {
                Some(texts) => {
                    // SAFETY: same consumer-owned ring position.
                    let cell = unsafe { &*texts[index].get() };
                    let len = usize::from(cell.len).min(TOKEN_TEXT_CAP);
                    String::from_utf8_lossy(&cell.bytes[..len]).into_owned()
                }
                None => String::new(),
            };
            out.push(TokenRingEntry { slot, text });
            cursor = cursor.wrapping_add(1);
            count += 1;
        }
        if count > 0 {
            self.tail.store(head, Ordering::Release);
        }
        count
    }

    pub fn finish(&self, result: Result<BatchResult, BackendError>) {
        // First terminal completion wins; ignore duplicate/stale completions.
        if self.finished.swap(true, Ordering::AcqRel) {
            return;
        }
        let is_err = result.is_err();
        match self.result.lock() {
            Ok(mut guard) => {
                *guard = Some(result);
            }
            Err(_) => {
                self.failed.store(true, Ordering::Release);
                self.done.store(true, Ordering::Release);
                self.wake_step();
                return;
            }
        }
        if is_err {
            self.failed.store(true, Ordering::Release);
        }
        self.done.store(true, Ordering::Release);
        self.wake_step();
    }

    pub fn take_result(&self) -> Option<Result<BatchResult, BackendError>> {
        self.result.lock().ok()?.take()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageRecord {
    pub digest: [u8; 32],
    pub media_type: String,
    pub data: Vec<u8>,
    pub detail: Option<String>,
}

/// Streaming sink feeding a `TokenRing` without copying text into the hot slot.
pub struct RingSink {
    pub ring: Arc<TokenRing>,
    pub seq_id: u32,
}

impl TokenSink for RingSink {
    fn emit(&self, token_id: u32, text: &str, index: u32, flags: u32) -> bool {
        let slot = TokenSlot {
            seq_id: self.seq_id,
            token_id,
            index,
            flags,
        };
        if !self.ring.push_raw(slot, Some(text)) {
            self.ring.wake_step();
            return false;
        }
        // Coalesced: notifies only when the SSE consumer is parked.
        self.ring.wake_step();
        true
    }

    fn flush(&self) {
        self.ring.wake_step();
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    Unavailable,
    KeyRevoked,
    Capacity,
    Rejected(String),
    TimedOut,
    Cancelled,
}

/// Bounded, privacy-safe classification of a `BackendError::Rejected` reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RejectionInfo {
    pub stage: &'static str,
    pub status: Option<i32>,
    pub step_id: Option<u64>,
    pub status_kind: &'static str,
}

impl RejectionInfo {
    const fn plain(stage: &'static str) -> Self {
        Self {
            stage,
            status: None,
            step_id: None,
            status_kind: "none",
        }
    }
}

/// Maps `hm_engine_status_t` (see `kernels/include/halomesh_engine.h`) to a stable label.
fn engine_status_kind(status: i32) -> &'static str {
    match status {
        0 => "ok",
        1 => "invalid",
        HM_ENGINE_E_HIP => "hip",
        3 => "abi",
        HM_ENGINE_E_RDMA => "rdma",
        5 => "load",
        6 => "budget",
        7 => "capacity",
        8 => "tokenizer",
        9 => "protocol",
        HM_ENGINE_E_NONFINITE => "nonfinite",
        ..0 => "negative",
        _ => "other",
    }
}

fn parse_i32_strict(raw: &str) -> Option<i32> {
    let digits = raw.strip_prefix('-').unwrap_or(raw);
    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
        .then(|| raw.parse::<i32>().ok())
        .flatten()
}

fn parse_u64_strict(raw: &str) -> Option<u64> {
    (!raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()))
        .then(|| raw.parse::<u64>().ok())
        .flatten()
}

/// Classify a rejection string strictly against known emission sites.
/// Unrecognized or decorated text becomes `stage="unknown"` with no numeric fields.
pub(crate) fn classify_rejection(message: &str) -> RejectionInfo {
    if let Some((site, rest)) = message.split_once(" failed with status ") {
        let spec = match site {
            "hm_engine_set_seq_images_scoped" => Some(("images_bind_scoped", false)),
            "hm_engine_set_seq_images" => Some(("images_bind", false)),
            "hm_engine_set_seq_sampling" => Some(("sampling_bind", false)),
            "prefill_stage" => Some(("prefill_stage", false)),
            "mixed_prefill_stage" => Some(("mixed_prefill_stage", false)),
            "decode_step" => Some(("decode_step", true)),
            "mixed_step" => Some(("mixed_step", true)),
            "prefill_step" => Some(("prefill_step", true)),
            "cancel_step" => Some(("cancel_step", true)),
            _ => None,
        };
        if let Some((stage, has_step)) = spec {
            let parsed = if has_step {
                rest.split_once(" step_id ").and_then(|(status, step)| {
                    Some((parse_i32_strict(status)?, Some(parse_u64_strict(step)?)))
                })
            } else {
                parse_i32_strict(rest).map(|status| (status, None))
            };
            if let Some((status, step_id)) = parsed {
                return RejectionInfo {
                    stage,
                    status: Some(status),
                    step_id,
                    status_kind: engine_status_kind(status),
                };
            }
        }
    }
    RejectionInfo::plain(match message {
        "vision spans are not supported by this engine ABI" => "images_unsupported",
        "too many images in one request" => "images_count",
        "image media type contains a NUL byte" => "images_media_type",
        "session token count exceeds ABI range" => "sampling_range",
        "token sink rejected output" => "token_sink",
        "decode step emitted no token" => "decode_no_token",
        "prompt has no tokens after cached prefix" => "prompt_empty",
        "prompt position exceeds ABI range" | "generated position exceeds ABI range" => {
            "position_range"
        }
        "engine step id space exhausted" => "step_id_exhausted",
        "engine worker lock poisoned" => "worker_lock",
        msg if matches!(
            msg,
            "failed to spawn compatibility backend" | "failed to spawn engine worker thread"
        ) || msg
            .strip_prefix("failed to spawn compatibility backend: ")
            .or_else(|| msg.strip_prefix("failed to spawn engine worker thread: "))
            .is_some_and(|detail| !detail.is_empty()) =>
        {
            "worker_spawn"
        }
        _ => "unknown",
    })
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
    let scope = u64::from_le_bytes(out);
    if scope == 0 { 1 } else { scope }
}

/// Stable shared-prefix cohort key scoped by tenant/user/model/tokenizer.
/// Using the first 128 prompt tokens keeps agents with the same system prompt
/// contiguous while `scope_hash` prevents cross-tenant cohorts.
fn cohort_key(scope_hash: u64, tokens: &[u32]) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"hm-cohort-v1");
    hasher.update(&scope_hash.to_le_bytes());
    for token in tokens.iter().take(128) {
        hasher.update(&token.to_le_bytes());
    }
    let hash = hasher.finalize();
    let bytes = hash.as_bytes();
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

/// Wall-clock latency budget for mixed and concurrent prefill chunks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatencyBudget {
    pub step_budget_ms: f64,
    pub min_chunk: usize,
    pub max_chunk: usize,
}

impl Default for LatencyBudget {
    fn default() -> Self {
        Self {
            step_budget_ms: DEFAULT_STEP_BUDGET_MS,
            min_chunk: DEFAULT_MIXED_PREFILL_CHUNK_MIN,
            max_chunk: HM_MIXED_PREFILL_CHUNK_MAX,
        }
    }
}

impl LatencyBudget {
    pub fn step_budget_us(&self) -> u64 {
        if self.step_budget_ms.is_finite() && self.step_budget_ms > 0.0 {
            (self.step_budget_ms * 1000.0).round().min(u64::MAX as f64) as u64
        } else {
            0
        }
    }

    pub fn clamped(mut self) -> Self {
        self.step_budget_ms = if self.step_budget_ms.is_finite() {
            self.step_budget_ms
                .clamp(MIN_STEP_BUDGET_MS, MAX_STEP_BUDGET_MS)
        } else {
            DEFAULT_STEP_BUDGET_MS
        };
        self.min_chunk = self
            .min_chunk
            .clamp(HM_MIXED_PREFILL_CHUNK_MIN, HM_STEP_PREFILL_RING_TOKENS);
        self.max_chunk = self
            .max_chunk
            .clamp(self.min_chunk, HM_STEP_PREFILL_RING_TOKENS);
        self
    }
}

/// Deterministic integer-microsecond mixed prefill chunk decision.
///
/// Report the available budget before applying the scheduler's one-token
/// progress guarantee. A configured minimum never forces a burst.
pub fn prefill_chunk_budget(
    headroom_us: u64,
    prefill_us_per_tok: u64,
    min_chunk: usize,
    max_chunk: usize,
    remaining: usize,
) -> usize {
    if headroom_us < prefill_us_per_tok.max(MIN_PREFILL_US_PER_TOK) {
        return 0;
    }
    let cap = max_chunk.max(min_chunk).max(HM_MIXED_PREFILL_CHUNK_MIN);
    halomesh_core::prefill_chunk_budget(
        headroom_us,
        prefill_us_per_tok,
        1,
        u32::try_from(cap).unwrap_or(u32::MAX),
        u32::try_from(remaining).unwrap_or(u32::MAX),
    ) as usize
}

#[derive(Debug, Clone)]
pub struct BatchRequest {
    pub user_id: u32,
    pub scope_hash: u64,
    pub model: String,
    pub model_id: u64,
    pub tokenizer_hash: [u8; 32],
    pub input_tokens: Vec<u32>,
    pub max_tokens: u32,
    pub sampling: SamplingParams,
    pub armor_enabled: bool,
    pub prefix: Option<PrefixAttach>,
    pub seed: Option<u64>,
    pub cancel: Arc<AtomicBool>,
    pub prefill_chunk: u32,
    pub images: Vec<ImageRecord>,
    pub session: Option<SessionRequest>,
    pub template: Option<Arc<DsmlTemplatePlan>>,
    pub prefix_boundaries: Vec<u32>,
    pub system_tools_page: Option<u32>,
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

    /// Optional end-of-step wake flush. Default sinks need no coalescing.
    fn flush(&self) {}
}

pub struct StringSink {
    pub text: Mutex<String>,
    pub token_ids: Mutex<Vec<u32>>,
    pub tokens: AtomicU64,
    pub first_emit_at: Mutex<Option<std::time::Instant>>,
    pub last_emit_at: Mutex<Option<std::time::Instant>>,
}

impl Default for StringSink {
    fn default() -> Self {
        Self {
            text: Mutex::new(String::new()),
            token_ids: Mutex::new(Vec::new()),
            tokens: AtomicU64::new(0),
            first_emit_at: Mutex::new(None),
            last_emit_at: Mutex::new(None),
        }
    }
}

impl TokenSink for StringSink {
    fn emit(&self, token_id: u32, text: &str, _index: u32, _flags: u32) -> bool {
        if let Ok(mut ids) = self.token_ids.lock() {
            ids.push(token_id);
        } else {
            return false;
        }
        if let Ok(mut guard) = self.text.lock() {
            guard.push_str(text);
        } else {
            return false;
        }
        let now = std::time::Instant::now();
        if let Ok(mut first) = self.first_emit_at.lock()
            && first.is_none()
        {
            *first = Some(now);
        }
        if let Ok(mut last) = self.last_emit_at.lock() {
            *last = Some(now);
        }
        if !text.is_empty() {
            self.tokens.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

#[derive(Debug)]
pub struct BackendCompletion {
    pub result: Result<BatchResult, BackendError>,
    pub parked: bool,
}

pub type BackendCompletionFn = Box<dyn FnOnce(BackendCompletion) + Send + 'static>;

/// Completion callback that proves the worker published `broken` before an
/// abandoned job drops its waiter sender during panic-unwind.
struct GuardedCompletion {
    func: Option<BackendCompletionFn>,
    broken: Arc<AtomicBool>,
}

/// Managed capture for callback waiter/resource: normal take disarms; panic
/// drop publishes `broken` in Drop::drop before the inner resource drops.
pub(crate) struct ManagedCompletion<T> {
    inner: Option<T>,
    broken: Arc<AtomicBool>,
}

impl<T> ManagedCompletion<T> {
    pub(crate) fn new(inner: T, broken: Arc<AtomicBool>) -> Self {
        Self {
            inner: Some(inner),
            broken,
        }
    }

    pub(crate) fn take(&mut self) -> Option<T> {
        self.inner.take()
    }
}

impl<T> Drop for ManagedCompletion<T> {
    fn drop(&mut self) {
        // Panic unwind => fail closed before inner waiter/sender drops.
        // Ordinary pre-admission rejection/drop => just release inner quietly.
        if self.inner.is_some() && std::thread::panicking() {
            self.broken.store(true, Ordering::Release);
        }
    }
}

impl GuardedCompletion {
    fn new(func: BackendCompletionFn, broken: Arc<AtomicBool>) -> Self {
        Self {
            func: Some(func),
            broken,
        }
    }

    fn complete(mut self, outcome: BackendCompletion) {
        if let Some(func) = self.func.take() {
            func(outcome);
        }
    }
}

impl Drop for GuardedCompletion {
    fn drop(&mut self) {
        if self.func.is_some() {
            self.broken.store(true, Ordering::Release);
        }
    }
}

/// A bounded, resume-only submission must go directly to the worker that
/// owns the parked table. Compatibility backends cannot issue this permit.
pub struct ResumeProbe<'a> {
    pub(crate) worker: &'a FfiBackend,
    pub(crate) permit: OwnedSemaphorePermit,
}

pub trait Backend: Send + Sync {
    fn submit_batch(
        &self,
        ticket: &DispatchTicket,
        request: &BatchRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError>;

    /// Non-blocking submission used by the HTTP front door. Implementations
    /// that only provide `submit_batch` inherit a dedicated compatibility
    /// thread; production backends override this with a queue-based path.
    fn submit_async(
        self: Arc<Self>,
        ticket: DispatchTicket,
        request: Arc<BatchRequest>,
        sink: Arc<dyn TokenSink>,
        lease: Option<Arc<AdmissionLease>>,
        completion: BackendCompletionFn,
    ) -> Result<(), BackendError>
    where
        Self: 'static,
    {
        std::thread::Builder::new()
            .name("halomesh-backend-compat".to_owned())
            .spawn(move || {
                let _lease = lease;
                let result = self.submit_batch(&ticket, &request, sink.as_ref());
                completion(BackendCompletion {
                    result,
                    parked: false,
                });
            })
            .map(|_| ())
            .map_err(|err| {
                BackendError::Rejected(format!("failed to spawn compatibility backend: {err}"))
            })
    }

    fn is_available(&self) -> bool {
        true
    }

    /// Signal queued/blocked backend operations (such as admin purges) to wake
    /// and fail closed during process shutdown before runtime drain.
    fn begin_shutdown(&self) {}

    /// Optional completion condvar signaled strictly *after* `Drop::drop`
    /// finishes running `hm_engine_destroy`.
    fn drop_signal(&self) -> Option<Arc<(Mutex<bool>, Condvar)>> {
        None
    }

    fn completion_broken(&self) -> Option<Arc<AtomicBool>> {
        None
    }

    fn try_resume_probe(&self) -> Option<ResumeProbe<'_>> {
        None
    }

    fn supports_prefix_cache(&self) -> bool {
        true
    }

    /// True when prefix reuse happens in the engine (GPU) rather than the
    /// software checkpoint cache, so `cache_hit_tokens` is GPU ground truth.
    fn uses_live_prefix_cache(&self) -> bool {
        false
    }

    /// False when the engine runs in token-id mode and the API detokenizes.
    fn emits_token_text(&self) -> bool {
        true
    }

    /// Can this backend consume owner-provided suffix and template proposals?
    fn supports_seed_drafts(&self) -> bool {
        true
    }

    fn attach_speculator(&self, _speculator: Arc<Mutex<SuffixSpeculator>>) {}

    fn fabric_gate(&self) -> Option<Arc<FabricGate>> {
        None
    }

    /// Cancel and purge parked sessions for `user_id`; returns removed count.
    fn purge_sessions(&self, _user_id: u32) -> usize {
        0
    }

    /// Checked purge result. Backends that can fail a rank-0 scope purge
    /// override this so callers cannot confuse failure with an empty purge.
    fn try_purge_sessions(
        &self,
        user_id: u32,
        _canonical_scope: u64,
    ) -> Result<usize, BackendError> {
        Ok(self.purge_sessions(user_id))
    }

    /// Admin purge carrying the cache generation token for out-of-order acks.
    fn try_purge_sessions_for(
        &self,
        user_id: u32,
        canonical_scope: u64,
        _token: u64,
    ) -> Result<usize, BackendError> {
        self.try_purge_sessions(user_id, canonical_scope)
    }
}

struct Job {
    request: Arc<BatchRequest>,
    sink: Arc<dyn TokenSink>,
    lease: Option<Arc<AdmissionLease>>,
    prefix_tokens: usize,
    total: usize,
    gate: Option<DispatchGate>,
    completion: Option<GuardedCompletion>,
}

impl Job {
    fn authorized(&self) -> bool {
        self.gate
            .as_ref()
            .is_none_or(|gate| gate.keys.dispatch_gate(&gate.auth, self.request.user_id))
    }
}

fn complete_job(mut job: Job, result: Result<BatchResult, BackendError>, parked: bool) {
    if let Some(completion) = job.completion.take() {
        completion.complete(BackendCompletion { result, parked });
    }
}

fn fail_jobs(jobs: Vec<Job>, err: BackendError) {
    // A panicking caller must not strand the rest of a failed queue.
    let mut first_panic = None;
    for job in jobs {
        if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            complete_job(job, Err(err.clone()), false);
        })) {
            first_panic.get_or_insert(payload);
        }
    }
    if let Some(payload) = first_panic {
        std::panic::resume_unwind(payload);
    }
}

enum QueueControl {
    PurgeUser {
        user_id: u32,
        canonical_scope: u64,
        strict: bool,
        drain_until: Instant,
        token: u64,
        ack: std::sync::mpsc::Sender<Result<usize, (usize, BackendError)>>,
    },
}

static LIVE_EVENT_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_live_event_seq() -> Option<u64> {
    LIVE_EVENT_SEQ
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .ok()
}

struct QueueState {
    pending: VecDeque<Job>,
    controls: VecDeque<(QueueControl, u64)>,
    blocked_users: HashMap<u32, usize>,
    next_gen: HashMap<u32, u64>,
    ok_gen: HashMap<u32, u64>,
    fail_gen: HashMap<u32, u64>,
    closed: bool,
}

impl QueueState {
    fn check_admission(&self, job: &Job) -> Result<(), BackendError> {
        if self.closed {
            return Err(BackendError::Unavailable);
        }
        if !job.authorized() {
            return Err(BackendError::KeyRevoked);
        }
        if self.blocked(job.request.user_id) {
            return Err(BackendError::Unavailable);
        }
        Ok(())
    }

    fn collecting(&self, width: usize) -> bool {
        !self.closed
            && self.controls.is_empty()
            && !self.pending.is_empty()
            && self.pending.len() < width
            && self.pending.iter().all(|job| {
                job.request.session.is_none()
                    && !job.request.cancel.load(Ordering::Acquire)
                    && job.authorized()
            })
    }

    fn blocked(&self, user_id: u32) -> bool {
        self.blocked_users.get(&user_id).copied().unwrap_or(0) > 0
            || self.fail_gen.get(&user_id).copied().unwrap_or(0)
                > self.ok_gen.get(&user_id).copied().unwrap_or(0)
    }

    fn assign_token(&mut self, user_id: u32, token: u64) -> u64 {
        let next = self.next_gen.entry(user_id).or_insert(0);
        if token == 0 {
            let assigned = crate::prefix::next_purge_token();
            *next = (*next).max(assigned);
            assigned
        } else {
            *next = (*next).max(token);
            token
        }
    }

    fn finish_purge(&mut self, user_id: u32, token: u64, ok: bool) {
        if self.closed {
            self.blocked_users.remove(&user_id);
            self.next_gen.remove(&user_id);
            self.ok_gen.remove(&user_id);
            self.fail_gen.remove(&user_id);
            return;
        }
        if ok {
            let slot = self.ok_gen.entry(user_id).or_insert(0);
            *slot = (*slot).max(token);
        } else {
            let slot = self.fail_gen.entry(user_id).or_insert(0);
            *slot = (*slot).max(token);
        }
        if let Some(count) = self.blocked_users.get_mut(&user_id) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.blocked_users.remove(&user_id);
            }
        }
        let fail = self.fail_gen.get(&user_id).copied().unwrap_or(0);
        let ok = self.ok_gen.get(&user_id).copied().unwrap_or(0);
        if !self.blocked_users.contains_key(&user_id) && fail <= ok {
            self.next_gen.remove(&user_id);
            self.ok_gen.remove(&user_id);
            self.fail_gen.remove(&user_id);
        }
    }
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
                controls: VecDeque::new(),
                blocked_users: HashMap::new(),
                next_gen: HashMap::new(),
                ok_gen: HashMap::new(),
                fail_gen: HashMap::new(),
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

    fn push(&self, job: Job) -> Result<(), (Job, BackendError)> {
        let mut state = self.lock();
        if let Err(err) = state.check_admission(&job) {
            return Err((job, err));
        }
        state.pending.push_back(job);
        self.cv.notify_one();
        Ok(())
    }

    fn push_control(&self, mut control: QueueControl) -> Result<(), QueueControl> {
        let mut state = self.lock();
        if state.closed {
            return Err(control);
        }
        let Some(seq) = next_live_event_seq() else {
            return Err(control);
        };
        let QueueControl::PurgeUser { user_id, token, .. } = &mut control;
        *token = state.assign_token(*user_id, *token);
        *state.blocked_users.entry(*user_id).or_insert(0) += 1;
        state.controls.push_back((control, seq));
        self.cv.notify_one();
        Ok(())
    }

    #[cfg(test)]
    fn is_blocked(&self, user_id: u32) -> bool {
        self.lock().blocked(user_id)
    }

    fn remove_user_jobs(&self, user_id: u32) -> Vec<Job> {
        let mut state = self.lock();
        let mut removed = Vec::new();
        let mut kept = VecDeque::new();
        while let Some(job) = state.pending.pop_front() {
            if job.request.user_id == user_id {
                removed.push(job);
            } else {
                kept.push_back(job);
            }
        }
        state.pending = kept;
        removed
    }

    fn finish_purge(&self, user_id: u32, token: u64, ok: bool) {
        self.lock().finish_purge(user_id, token, ok);
    }

    fn pop_matching<F>(&self, mut allow: F) -> Option<Job>
    where
        F: FnMut(&Job) -> bool,
    {
        let mut state = self.lock();
        if state.closed || !state.controls.is_empty() {
            return None;
        }
        let idx = state
            .pending
            .iter()
            .position(|job| job.request.cancel.load(Ordering::Acquire) || allow(job))?;
        state.pending.remove(idx)
    }

    fn has_matching<F>(&self, mut allow: F) -> bool
    where
        F: FnMut(&Job) -> bool,
    {
        let state = self.lock();
        state
            .pending
            .iter()
            .any(|job| job.request.cancel.load(Ordering::Acquire) || allow(job))
    }

    fn take_all(&self) -> Vec<Job> {
        let mut state = self.lock();
        let jobs: Vec<Job> = state.pending.drain(..).collect();
        while let Some((control, _)) = state.controls.pop_front() {
            match control {
                QueueControl::PurgeUser {
                    user_id,
                    token,
                    ack,
                    ..
                } => {
                    state.finish_purge(user_id, token, false);
                    let _ = ack.send(Err((0, BackendError::Unavailable)));
                }
            }
        }
        jobs
    }

    fn is_closed(&self) -> bool {
        self.lock().closed
    }

    /// Close the queue (Drop) and wake the worker.
    fn shutdown(&self) {
        self.lock().closed = true;
        self.cv.notify_all();
    }

    fn wake(&self) {
        let _guard = self.lock();
        self.cv.notify_all();
    }

    /// Mark closed after a worker panic and return queued jobs to fail.
    fn close_and_drain(&self) -> Vec<Job> {
        let mut state = self.lock();
        state.closed = true;
        let jobs: Vec<Job> = state.pending.drain(..).collect();
        while let Some((control, _)) = state.controls.pop_front() {
            match control {
                QueueControl::PurgeUser { ack, .. } => {
                    let _ = ack.send(Err((0, BackendError::Unavailable)));
                }
            }
        }
        state.blocked_users.clear();
        state.next_gen.clear();
        state.ok_gen.clear();
        state.fail_gen.clear();
        self.cv.notify_all();
        jobs
    }

    /// Block until work/control arrives, the queue closes, or `timeout` elapses.
    /// Returns `true` when the queue is closed.
    fn wait_until_work_or_closed(&self, timeout: Option<Duration>, width: usize) -> bool {
        let mut state = self.lock();
        let deadline = timeout.map(|duration| Instant::now() + duration);
        loop {
            if state.closed {
                return true;
            }
            if !state.pending.is_empty() || !state.controls.is_empty() {
                // A second prefill behind the first would stall every active
                // decode. Group close arrivals only at an idle Nano worker.
                if width > 1 && state.collecting(width) {
                    let window = Duration::from_micros(450);
                    let left = deadline.map_or(window, |end| {
                        end.saturating_duration_since(Instant::now()).min(window)
                    });
                    let (ready, _) = self
                        .cv
                        .wait_timeout_while(state, left, |s| s.collecting(width))
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    return ready.closed;
                }
                return false;
            }
            match deadline {
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return state.closed;
                    }
                    let (guard, wait) = match self.cv.wait_timeout(state, deadline - now) {
                        Ok(result) => result,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    state = guard;
                    if wait.timed_out() {
                        return state.closed;
                    }
                }
                None => {
                    state = match self.cv.wait(state) {
                        Ok(guard) => guard,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                }
            }
        }
    }
}

struct SeqTrack {
    seq_id: u32,
    sink: Arc<dyn TokenSink>,
    emitted_base: u64,
    next_index: u64,
    count: u64,
    max_tokens: u64,
    step_count: u64,
    last_token_id: u32,
    last_flags: u32,
    final_seq: u64,
    sink_rejected: bool,
    emitted_tokens: Vec<u32>,
}

/// Per-step routing table: engine events carry `slot_index` for O(1) lookup.
struct BatchSinkCtx {
    step_id: u64,
    len: usize,
    seqs: Vec<SeqTrack>,
}

impl BatchSinkCtx {
    fn new() -> Self {
        Self {
            step_id: 0,
            len: 0,
            seqs: Vec::with_capacity(HM_STEP_MAX_SLOTS),
        }
    }

    /// Replacing a sink can run caller-owned Drop code. Always prepare
    /// these reusable slots before the final dispatch checks.
    fn prepare<'a>(&mut self, step_id: u64, seqs: impl Iterator<Item = &'a ActiveSeq>) {
        self.step_id = step_id;
        let mut len = 0usize;
        for seq in seqs {
            let sink = seq.job.sink.clone();
            if let Some(track) = self.seqs.get_mut(len) {
                track.seq_id = seq.seq_id;
                track.sink = sink;
                track.emitted_base = seq.emitted_base;
                track.next_index = seq.next_index;
                track.count = seq.count;
                track.max_tokens = u64::from(seq.max_tokens);
                track.step_count = 0;
                track.last_token_id = 0;
                track.last_flags = 0;
                track.final_seq = 0;
                track.sink_rejected = false;
                track.emitted_tokens.clear();
            } else {
                self.seqs.push(SeqTrack {
                    seq_id: seq.seq_id,
                    sink,
                    emitted_base: seq.emitted_base,
                    next_index: seq.next_index,
                    count: seq.count,
                    max_tokens: u64::from(seq.max_tokens),
                    step_count: 0,
                    last_token_id: 0,
                    last_flags: 0,
                    final_seq: 0,
                    sink_rejected: false,
                    emitted_tokens: Vec::new(),
                });
            }
            len += 1;
        }
        self.len = len;
    }

    fn resolve(&mut self, event: &HmTokenEvent) -> Option<&mut SeqTrack> {
        if event.slot_index != u32::MAX {
            let index = event.slot_index as usize;
            if index >= self.len {
                return None;
            }
            let track = self.seqs.get_mut(index)?;
            if track.seq_id != event.seq_id {
                return None;
            }
            return Some(track);
        }
        self.seqs[..self.len]
            .iter_mut()
            .find(|track| track.seq_id == event.seq_id)
    }
}

unsafe extern "C" fn batch_token_callback(ctx: *mut c_void, event: *const HmTokenEvent) -> i32 {
    if ctx.is_null() || event.is_null() {
        return -1;
    }
    // SAFETY: `ctx` points to a live `BatchSinkCtx` for the synchronous
    // `step_batch` call; the callback runs only on the engine worker thread.
    let ctx = unsafe { &mut *(ctx as *mut BatchSinkCtx) };
    // SAFETY: the engine owns `event` for the duration of the callback.
    let event = unsafe { &*event };
    if event.step_id != ctx.step_id {
        return -1;
    }
    let Some(track) = ctx.resolve(event) else {
        return -1;
    };
    let expected_index = track.next_index;
    // Parked sessions resume an engine sequence whose `emitted` counter is
    // cumulative across turns, so event indices carry a per-sequence base.
    let Some(relative_index) = u64::from(event.index).checked_sub(track.emitted_base) else {
        return -1;
    };
    if relative_index != expected_index {
        return -1;
    }
    if event.flags & !0x0f != 0 {
        return -1;
    }
    if event.text_len > TOKEN_TEXT_CAP as u32 {
        return -1;
    }
    if track.sink_rejected {
        track.next_index = expected_index + 1;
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
        .emit(event.token_id, text, relative_index as u32, event.flags)
    {
        track.next_index = expected_index + 1;
        track.count += 1;
        track.step_count += 1;
        track.last_token_id = event.token_id;
        track.last_flags = event.flags;
        if event.flags & HM_TOKEN_FLAG_FINAL != 0 || track.count >= track.max_tokens {
            let Some(seq) = next_live_event_seq() else {
                return -1;
            };
            track.final_seq = seq;
        }
        track.emitted_tokens.push(event.token_id);
    } else {
        // Closed sink or backpressure is terminal for this sequence only; keep
        // advancing `next_index` so remaining speculative tokens stay accepted.
        track.next_index = expected_index + 1;
        track.sink_rejected = true;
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
    pub seed_drafts: Option<HmSeedDraftsFn>,
    pub set_text_mode: Option<HmSetTextModeFn>,
}

pub struct FfiBackend {
    ctx: *mut c_void,
    step_batch: HmStepBatchFn,
    ext: FfiExtensions,
    attach_prefix_ex: Option<AttachPrefixExFn>,
    set_seq_images_scoped: Option<HmSetSeqImagesScopedFn>,
    purge_scope: Option<HmPurgeScopeFn>,
    engine_health: Option<HmEngineHealthFn>,
    destroy: Option<HmEngineDestroyFn>,
    eos_token_id: u32,
    model_arch: ModelArch,
    spec_enabled: bool,
    prefix_cache_enabled: bool,
    mixed_batch_enabled: bool,
    max_batch_seqs: usize,
    latency_budget: LatencyBudget,
    solo_prefill_chunk: usize,
    text_mode: bool,
    broken: Arc<AtomicBool>,
    queue: Arc<JobQueue>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
    fabric_gate: Arc<FabricGate>,
    speculator: Mutex<Option<Arc<Mutex<SuffixSpeculator>>>>,
    session_max_parked: usize,
    session_ttl: Duration,
    purge_timeout: Duration,
    shutdown_done: Arc<(Mutex<bool>, Condvar)>,
    teardown_leases: Arc<Mutex<Vec<Arc<AdmissionLease>>>>,
    lease_teardown: LeaseTeardown,
    resume_probe: Arc<Semaphore>,
}

// SAFETY: `FfiBackend::new` requires the caller to uphold that `ctx` and
// `step_batch` are safe to transfer to the dedicated engine worker thread;
// every call into the engine runs on that single thread, and `Drop` joins it
// before destroying the handle.
unsafe impl Send for FfiBackend {}
unsafe impl Sync for FfiBackend {}

impl Drop for FfiBackend {
    fn drop(&mut self) {
        struct NotifyOnDrop<'a>(&'a (Mutex<bool>, Condvar));
        impl Drop for NotifyOnDrop<'_> {
            fn drop(&mut self) {
                let (mu, cv) = self.0;
                let mut done = mu.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                *done = true;
                cv.notify_all();
            }
        }
        let _notify = NotifyOnDrop(self.shutdown_done.as_ref());

        self.queue.shutdown();
        let handle = self
            .worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(handle) = handle {
            if std::thread::current().id() == handle.thread().id() {
                eprintln!(
                    "halomesh-control-plane: FfiBackend dropped on worker thread; skipping self-join and destroy"
                );
                return;
            }
            let _ = handle.join();
        }
        if let Some(destroy) = self.destroy
            && !self.ctx.is_null()
        {
            // SAFETY: the worker thread has been joined, so nothing can touch
            // `ctx` again; `FfiBackend` is the sole owner of the handle.
            unsafe { destroy(self.ctx) };
        }
        self.teardown_leases
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        self.lease_teardown.release_all();
    }
}

impl FfiBackend {
    /// Wrap the ABI v4 engine step entry point.
    ///
    /// # Safety
    /// `ctx` must remain valid and safe to share across threads for the
    /// lifetime of this backend; `step_batch` must never unwind across FFI,
    /// must validate `abi_version`, and must only write token events through
    /// the provided callback.
    pub unsafe fn new(ctx: *mut c_void, step_batch: HmStepBatchFn) -> Self {
        let broken = Arc::new(AtomicBool::new(false));
        let lease_teardown = LeaseTeardown::new(broken.clone());
        Self {
            ctx,
            step_batch,
            ext: FfiExtensions::default(),
            attach_prefix_ex: None,
            set_seq_images_scoped: None,
            purge_scope: None,
            engine_health: None,
            destroy: None,
            eos_token_id: 0,
            model_arch: ModelArch::DeepSeekV4,
            spec_enabled: false,
            prefix_cache_enabled: true,
            mixed_batch_enabled: false,
            max_batch_seqs: DEFAULT_MAX_BATCH_SEQS,
            latency_budget: LatencyBudget::default(),
            solo_prefill_chunk: DEFAULT_SOLO_PREFILL_CHUNK,
            text_mode: false,
            broken,
            queue: JobQueue::new(),
            worker: Mutex::new(None),
            fabric_gate: Arc::new(FabricGate::new()),
            speculator: Mutex::new(None),
            session_max_parked: DEFAULT_MAX_PARKED_SESSIONS,
            session_ttl: session_ttl(crate::session::DEFAULT_SESSION_TTL_SECS),
            purge_timeout: Duration::from_secs(30),
            shutdown_done: Arc::new((Mutex::new(false), Condvar::new())),
            teardown_leases: Arc::new(Mutex::new(Vec::new())),
            lease_teardown,
            resume_probe: Arc::new(Semaphore::new(1)),
        }
    }

    pub fn with_extensions(mut self, mut ext: FfiExtensions) -> Self {
        // The native suffix limit also gates external seeds. Read it once
        // alongside the ABI extensions, independently of the CPU lookup width.
        if std::env::var("HALOMESH_SUFFIX_MAX_K").is_ok_and(|value| value.parse::<u32>() == Ok(0)) {
            ext.seed_drafts = None;
        }
        self.ext = ext;
        self
    }

    /// Register the optional extended prefix attach symbol while retaining
    /// full ABI compatibility with older runtimes.
    pub fn with_attach_prefix_ex(mut self, attach_prefix_ex: AttachPrefixExFn) -> Self {
        self.attach_prefix_ex = Some(attach_prefix_ex);
        self
    }

    /// Register the optional tenant-scoped vision image binding symbol.
    pub fn with_set_seq_images_scoped(
        mut self,
        set_seq_images_scoped: HmSetSeqImagesScopedFn,
    ) -> Self {
        self.set_seq_images_scoped = Some(set_seq_images_scoped);
        self
    }

    /// Register the optional rank-zero tenant scope purge symbol (called on key revocation).
    pub fn with_purge_scope(mut self, purge_scope: HmPurgeScopeFn) -> Self {
        self.purge_scope = Some(purge_scope);
        self
    }

    /// Register the mandatory admin revoke-scope callback (cancels + scrubs all ranks).
    pub fn with_revoke_scope(mut self, revoke_scope: HmRevokeScopeFn) -> Self {
        self.purge_scope = Some(revoke_scope);
        self
    }

    /// Register the optional lock-free fabric/GPU health probe symbol.
    pub fn with_engine_health(mut self, engine_health: HmEngineHealthFn) -> Self {
        self.engine_health = Some(engine_health);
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

    pub fn with_model_arch(mut self, model_arch: ModelArch) -> Self {
        self.model_arch = model_arch;
        self
    }

    pub fn with_prefix_cache(mut self, prefix_cache_enabled: bool) -> Self {
        self.prefix_cache_enabled = prefix_cache_enabled;
        self
    }

    fn prefix_cache_active(&self) -> bool {
        self.prefix_cache_enabled && self.model_arch != ModelArch::NemoChonk
    }

    pub fn with_mixed_batch(mut self, mixed_batch_enabled: bool) -> Self {
        self.mixed_batch_enabled = mixed_batch_enabled;
        self
    }

    pub fn with_max_batch_seqs(mut self, max_batch_seqs: usize) -> Self {
        self.max_batch_seqs = max_batch_seqs.clamp(1, HM_MAX_BATCH_SEQS);
        self
    }

    pub fn with_mixed_prefill_chunk(mut self, mixed_prefill_chunk: usize) -> Self {
        let chunk = mixed_prefill_chunk.clamp(HM_MIXED_PREFILL_CHUNK_MIN, MAX_PREFILL_RING_CHUNK);
        self.latency_budget.max_chunk = chunk;
        self.latency_budget.min_chunk = self
            .latency_budget
            .min_chunk
            .min(chunk)
            .max(HM_MIXED_PREFILL_CHUNK_MIN);
        self
    }

    pub fn with_latency_budget(mut self, budget: LatencyBudget) -> Self {
        self.latency_budget = budget.clamped();
        self
    }

    pub fn with_solo_prefill_chunk(mut self, solo_prefill_chunk: usize) -> Self {
        self.solo_prefill_chunk =
            solo_prefill_chunk.clamp(MIN_SOLO_PREFILL_CHUNK, MAX_PREFILL_RING_CHUNK);
        self
    }

    pub fn with_text_mode(mut self, text_mode: bool) -> Self {
        self.text_mode = text_mode;
        self
    }

    pub fn with_session_config(mut self, max_parked: usize, ttl: Duration) -> Self {
        self.session_max_parked = max_parked.min(crate::session::MAX_PARKED_SESSION_CEILING);
        self.session_ttl = ttl.max(Duration::from_millis(1));
        self
    }

    #[cfg(test)]
    pub(crate) fn with_purge_timeout(mut self, timeout: Duration) -> Self {
        self.purge_timeout = timeout.max(Duration::from_millis(1));
        self
    }

    pub fn with_fabric_gate(mut self, gate: Arc<FabricGate>) -> Self {
        self.fabric_gate = gate;
        self
    }

    fn start_worker(&self) -> Result<(), BackendError> {
        if self.model_arch == ModelArch::NemoChonk && self.spec_enabled {
            return Err(BackendError::Rejected(
                "speculative decoding is unsupported for NemoChonk GGUF".to_owned(),
            ));
        }
        let mut guard = self
            .worker
            .lock()
            .map_err(|_| BackendError::Rejected("engine worker lock poisoned".to_owned()))?;
        if guard.is_some() {
            return Ok(());
        }
        let speculator = if self.supports_seed_drafts() {
            self.speculator.lock().ok().and_then(|guard| guard.clone())
        } else {
            None
        };
        let config = WorkerConfig {
            engine: EngineHandle {
                ctx: self.ctx,
                step_batch: self.step_batch,
            },
            ext: self.ext,
            attach_prefix_ex: self.attach_prefix_ex,
            set_seq_images_scoped: self.set_seq_images_scoped,
            purge_scope: self.purge_scope,
            engine_health: self.engine_health,
            eos_token_id: self.eos_token_id,
            spec_enabled: self.spec_enabled,
            prefix_cache_enabled: self.prefix_cache_active(),
            mixed_batch_enabled: self.mixed_batch_enabled,
            max_batch_seqs: self.max_batch_seqs,
            latency_budget: self.latency_budget,
            solo_prefill_chunk: self.solo_prefill_chunk,
            text_mode: self.text_mode,
            model_arch: self.model_arch,
            broken: self.broken.clone(),
            queue: self.queue.clone(),
            fabric_gate: self.fabric_gate.clone(),
            speculator,
            session_max_parked: self.session_max_parked,
            session_ttl: self.session_ttl,
            teardown_leases: self.teardown_leases.clone(),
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
                    let jobs = queue.close_and_drain();
                    fail_jobs(jobs, BackendError::Unavailable);
                }
            })
            .map_err(|err| {
                BackendError::Rejected(format!("failed to spawn engine worker thread: {err}"))
            })?;
        *guard = Some(handle);
        Ok(())
    }

    pub(crate) fn submit_async_inner(
        &self,
        ticket: DispatchTicket,
        request: Arc<BatchRequest>,
        sink: Arc<dyn TokenSink>,
        lease: Option<Arc<AdmissionLease>>,
        completion: BackendCompletionFn,
    ) -> Result<(), BackendError> {
        if self.broken.load(Ordering::Acquire) {
            return Err(BackendError::Unavailable);
        }
        if request.cancel.load(Ordering::Acquire) {
            return Err(BackendError::Cancelled);
        }
        if self.model_arch == ModelArch::NemoChonk {
            if !request.images.is_empty() {
                return Err(BackendError::Rejected(
                    "NemoChonk target6 GGUF path is text-only (images are unsupported)".to_owned(),
                ));
            }
            if request.template.is_some() {
                return Err(BackendError::Rejected(
                    "NemoChonk path does not support DSML template drafts".to_owned(),
                ));
            }
        }
        let len = request.input_tokens.len();
        let prefix_tokens = if self.prefix_cache_active() && len > 0 {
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
        let _ = u32::try_from(prefix_tokens + total)
            .map_err(|_| BackendError::Rejected("prompt position exceeds ABI range".to_owned()))?;
        self.start_worker()?;
        if self.broken.load(Ordering::Acquire) {
            return Err(BackendError::Unavailable);
        }
        if let Some(lease) = &lease {
            lease.attach_teardown(self.lease_teardown.clone());
        }
        let job = Job {
            request,
            sink,
            lease,
            prefix_tokens,
            total,
            gate: ticket.gate,
            completion: Some(GuardedCompletion::new(completion, self.broken.clone())),
        };
        self.queue.push(job).map_err(|(job, err)| {
            complete_job(job, Err(err.clone()), false);
            err
        })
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

/// Legacy vision keeps token 129264 as the image sentinel, so it must never be
/// seeded as a draft. NemoChonk target6 treats 129264 as ordinary BPE.
fn filter_seed_drafts(drafts: &mut Vec<u32>, model_arch: ModelArch) {
    if model_arch == ModelArch::DeepSeekV4
        && let Some(position) = drafts.iter().position(|&token| token == IMAGE_TOKEN_ID)
    {
        drafts.truncate(position);
    }
}

struct WorkerConfig {
    engine: EngineHandle,
    ext: FfiExtensions,
    attach_prefix_ex: Option<AttachPrefixExFn>,
    set_seq_images_scoped: Option<HmSetSeqImagesScopedFn>,
    purge_scope: Option<HmPurgeScopeFn>,
    engine_health: Option<HmEngineHealthFn>,
    eos_token_id: u32,
    spec_enabled: bool,
    prefix_cache_enabled: bool,
    mixed_batch_enabled: bool,
    max_batch_seqs: usize,
    latency_budget: LatencyBudget,
    solo_prefill_chunk: usize,
    text_mode: bool,
    model_arch: ModelArch,
    broken: Arc<AtomicBool>,
    queue: Arc<JobQueue>,
    fabric_gate: Arc<FabricGate>,
    speculator: Option<Arc<Mutex<SuffixSpeculator>>>,
    session_max_parked: usize,
    session_ttl: Duration,
    teardown_leases: Arc<Mutex<Vec<Arc<AdmissionLease>>>>,
}

struct ActiveSeq {
    job: Job,
    seq_id: u32,
    scope: SpecScope,
    cohort: u64,
    emitted_base: u64,
    cancel: Arc<AtomicBool>,
    prefix_tokens: usize,
    total: usize,
    gen_start: u32,
    input_len: usize,
    max_tokens: u32,
    model_arch: ModelArch,
    prefill_offset: usize,
    prefill_done: bool,
    /// True once this sequence has prefilled inside a mixed batch; it must
    /// keep using the latency-budgeted path afterward.
    prefill_mixed: bool,
    /// True once an earlier solo chunk opted into YOCO late-layer skip and
    /// left remaining prompt tokens (`pruned_target != 0` in the runtime).
    prefill_yoco: bool,
    resumed: bool,
    last_token_id: u32,
    last_pos: u32,
    next_index: u64,
    count: u64,
    touched_engine: bool,
    terminal: Option<Result<BatchResult, BackendError>>,
    terminal_seq: u64,
    session_key: Option<SessionKey>,
    park_on_finish: bool,
    session_hasher: Option<SessionHasher>,
    tail: Vec<u32>,
    template: Option<Arc<DsmlTemplatePlan>>,
}

impl ActiveSeq {
    fn nano_replay(&self) -> bool {
        cfg!(feature = "nemo-nano")
            && self.model_arch == ModelArch::NemoChonk
            && self.resumed
            && self.prefill_offset == 0
    }

    /// A parked sequence replays its last output once. Each decode slot
    /// shares the workspace, and one image token expands to a whole grid.
    fn prefill_chunk(&self, token_limit: usize, decode_slots: usize) -> usize {
        // Even with every other slot decoding, the first image always fits.
        const _: () = assert!(HM_STEP_MAX_SLOTS + MAX_IMAGE_ROWS <= HM_STEP_PREFILL_RING_TOKENS);
        let replay = usize::from(self.resumed && self.prefill_offset == 0);
        let mut rows = HM_STEP_PREFILL_RING_TOKENS - decode_slots - replay;
        let limit = token_limit.min(rows);
        let request = &self.job.request;
        if self.model_arch == ModelArch::NemoChonk || request.images.is_empty() {
            return limit;
        }
        let start = self.prefix_tokens + self.prefill_offset;
        for (i, &token) in request.input_tokens[start..start + limit]
            .iter()
            .enumerate()
        {
            let cost = if token == IMAGE_TOKEN_ID {
                MAX_IMAGE_ROWS
            } else {
                1
            };
            if cost > rows {
                return i;
            }
            rows -= cost;
        }
        limit
    }

    fn prefill_slot(&self, chunk: usize, offset: usize, yoco: bool) -> HmStepSlot {
        let mut slot = HmStepSlot::empty();
        slot.seq_id = self.seq_id;
        slot.pos = (self.prefix_tokens + self.prefill_offset) as u32;
        slot.token_offset = offset as u16;
        slot.token_count = chunk as u16;
        slot.kind = HM_STEP_KIND_PREFILL;
        if self.prefill_offset == 0 && !self.resumed {
            slot.flags |= HM_STEP_FLAG_FIRST_PREFILL;
        }
        if self.prefill_offset + chunk == self.total {
            slot.flags |= HM_STEP_FLAG_LAST_CHUNK | HM_STEP_FLAG_EMIT;
        }
        if yoco || (self.job.request.images.is_empty() && !self.resumed) {
            slot.total_prompt_tokens = self.gen_start;
        }
        if yoco {
            slot.late_flags = HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
        }
        slot
    }

    fn finish_result(&self, finish_reason: FinishReason) -> BatchResult {
        BatchResult {
            output_text: String::new(),
            input_tokens: self.input_len as u64,
            output_tokens: self.count,
            cache_hit_tokens: self.prefix_tokens as u64,
            finish_reason,
        }
    }

    fn note_emitted(&mut self, tokens: &[u32], track_suffix: bool) {
        if let Some(hasher) = &mut self.session_hasher {
            hasher.extend(tokens);
        }
        if track_suffix {
            let tokens = &tokens[tokens.len().saturating_sub(64)..];
            let drop = (self.tail.len() + tokens.len()).saturating_sub(64);
            self.tail.drain(..drop);
            self.tail.extend_from_slice(tokens);
        }
    }
}

struct PendingCancel {
    seq_id: u32,
    pos: u32,
    lease: Option<Arc<AdmissionLease>>,
    completion: Option<GuardedCompletion>,
    result: Result<BatchResult, BackendError>,
}

struct OrphanCancel {
    seq_id: u32,
    pos: u32,
    lease: Option<Arc<AdmissionLease>>,
}

impl PendingCancel {
    fn complete(self) {
        let PendingCancel {
            completion, result, ..
        } = self;
        if let Some(completion) = completion {
            completion.complete(BackendCompletion {
                result,
                parked: false,
            });
        }
    }

    fn fail(self, err: &BackendError) {
        let PendingCancel {
            completion, result, ..
        } = self;
        let result = match result {
            Ok(_) => Err(err.clone()),
            Err(existing) => Err(existing),
        };
        if let Some(completion) = completion {
            completion.complete(BackendCompletion {
                result,
                parked: false,
            });
        }
    }
}

struct ParkedSeq {
    scope_hash: u64,
    seq_id: u32,
    last_pos: u32,
    total_len: usize,
    emitted_total: u64,
    state_hash: [u8; 32],
    lease: Option<Arc<AdmissionLease>>,
    last_used: Instant,
}

#[derive(Clone, Copy)]
enum StepTiming {
    None,
    Decode,
    Prefill { tokens: usize },
    MixedPrefill { tokens: usize },
}

// Independent owners prefill in parallel. The longest prompt sets the
// elapsed cost for estimating a later per-owner chunk, not the token sum.
fn ring_timing(
    chunks: &[(usize, usize)],
    decodes: usize,
    replay: impl Fn(usize) -> bool,
) -> StepTiming {
    let tokens = chunks
        .iter()
        .map(|&(i, n)| n + usize::from(replay(i)))
        .max()
        .unwrap_or(0);
    if decodes == 0 {
        StepTiming::Prefill { tokens }
    } else {
        StepTiming::MixedPrefill { tokens }
    }
}

fn shared_aligned_prefix_tokens(a: &[u32], b: &[u32]) -> usize {
    let gran = HM_LIVE_PREFIX_GRANULARITY as usize;
    let limit = a.len().min(b.len()).saturating_sub(1) / gran * gran;
    let mut matched = 0usize;
    while matched + gran <= limit && a[matched..matched + gran] == b[matched..matched + gran] {
        matched += gran;
    }
    matched
}

struct EmaState {
    prefill_us_per_tok: u64,
    decode_step_us: u64,
}

impl Default for EmaState {
    fn default() -> Self {
        Self {
            prefill_us_per_tok: (DEFAULT_PREFILL_MS_PER_TOK * 1000.0).round() as u64,
            decode_step_us: (DEFAULT_DECODE_STEP_MS * 1000.0).round() as u64,
        }
    }
}

impl EmaState {
    fn observe(&mut self, timing: StepTiming, elapsed_us: u64) {
        match timing {
            StepTiming::None => {}
            StepTiming::Decode => {
                self.decode_step_us = ema_update_integer(self.decode_step_us, elapsed_us);
            }
            StepTiming::Prefill { tokens } if tokens >= 16 => {
                if elapsed_us > 0 {
                    let sample = (elapsed_us / tokens as u64).clamp(MIN_PREFILL_US_PER_TOK, 20_000);
                    self.prefill_us_per_tok = ema_update_integer(self.prefill_us_per_tok, sample);
                }
            }
            StepTiming::MixedPrefill { tokens } if tokens >= 16 => {
                let marginal_us = elapsed_us.saturating_sub(self.decode_step_us);
                if marginal_us > 0 {
                    let sample =
                        (marginal_us / tokens as u64).clamp(MIN_PREFILL_US_PER_TOK, 20_000);
                    self.prefill_us_per_tok = ema_update_integer(self.prefill_us_per_tok, sample);
                }
            }
            StepTiming::Prefill { .. } | StepTiming::MixedPrefill { .. } => {}
        }
    }
}

fn ema_update_integer(previous: u64, sample: u64) -> u64 {
    let next = (u128::from(previous) * 9 + u128::from(sample)) / 10;
    next.min(u128::from(u64::MAX)) as u64
}

fn mixed_chunk_for_budget(budget: LatencyBudget, ema: &EmaState, remaining: usize) -> usize {
    let headroom_us = budget.step_budget_us().saturating_sub(ema.decode_step_us);
    // Never collapse below the configured minimum chunk (bounded by remaining):
    // 1-token mixed prefills defeat grouped WMMA and stall concurrent prompts.
    let budgeted = halomesh_core::prefill_chunk_budget(
        headroom_us,
        ema.prefill_us_per_tok,
        budget.min_chunk as u32,
        budget.max_chunk as u32,
        u32::try_from(remaining).unwrap_or(u32::MAX),
    ) as usize;
    let floor = remaining.min(budget.min_chunk);
    let chunk = budgeted.max(floor).min(budget.max_chunk);
    // Avoid stranding a tiny tail (< min_chunk) in an extra full-model pass
    // when absorbing it stays within max_chunk.
    if chunk < remaining && remaining <= budget.max_chunk && remaining - chunk < budget.min_chunk {
        remaining
    } else {
        chunk
    }
}

struct WorkerPanicGuard {
    armed: bool,
    broken: Arc<AtomicBool>,
    queue: Arc<JobQueue>,
}

impl Drop for WorkerPanicGuard {
    fn drop(&mut self) {
        if self.armed {
            self.broken.store(true, Ordering::Release);
            // Leave callbacks to the worker's outer catch_unwind. Calling one
            // here could trigger a second panic while already unwinding.
            self.queue.shutdown();
        }
    }
}

struct EngineWorker {
    engine: EngineHandle,
    ext: FfiExtensions,
    attach_prefix_ex: Option<AttachPrefixExFn>,
    set_seq_images_scoped: Option<HmSetSeqImagesScopedFn>,
    purge_scope: Option<HmPurgeScopeFn>,
    engine_health: Option<HmEngineHealthFn>,
    eos_token_id: u32,
    spec_enabled: bool,
    prefix_cache_enabled: bool,
    mixed_batch_enabled: bool,
    max_batch_seqs: usize,
    latency_budget: LatencyBudget,
    solo_prefill_chunk: usize,
    text_mode: bool,
    model_arch: ModelArch,
    broken: Arc<AtomicBool>,
    queue: Arc<JobQueue>,
    fabric_gate: Arc<FabricGate>,
    speculator: Option<Arc<Mutex<SuffixSpeculator>>>,
    session_max_parked: usize,
    session_ttl: Duration,
    next_step_id: u64,
    next_seq_id: u32,
    ema: EmaState,
    batch: Box<AlignedBatch>,
    decode_indices: Vec<usize>,
    staged_cancels: Vec<PendingCancel>,
    mixed_tokens: Vec<u32>,
    sink_ctx: BatchSinkCtx,
    parked: HashMap<SessionKey, ParkedSeq>,
    user_scopes: HashMap<u32, HashSet<u64>>,
    orphan_cancels: Vec<OrphanCancel>,
    teardown_leases: Arc<Mutex<Vec<Arc<AdmissionLease>>>>,
}

impl EngineWorker {
    fn new(config: WorkerConfig) -> Self {
        Self {
            engine: config.engine,
            ext: config.ext,
            attach_prefix_ex: config.attach_prefix_ex,
            set_seq_images_scoped: config.set_seq_images_scoped,
            purge_scope: config.purge_scope,
            engine_health: config.engine_health,
            eos_token_id: config.eos_token_id,
            spec_enabled: config.spec_enabled,
            prefix_cache_enabled: config.prefix_cache_enabled,
            mixed_batch_enabled: config.mixed_batch_enabled,
            max_batch_seqs: if cfg!(feature = "nemo-nano")
                && config.model_arch == ModelArch::NemoChonk
            {
                config.max_batch_seqs.min(usize::from(HM_ENGINE_WORLD_SIZE))
            } else {
                config.max_batch_seqs
            },
            latency_budget: config.latency_budget.clamped(),
            solo_prefill_chunk: config.solo_prefill_chunk,
            text_mode: config.text_mode,
            model_arch: config.model_arch,
            broken: config.broken,
            queue: config.queue,
            fabric_gate: config.fabric_gate,
            speculator: config.speculator,
            session_max_parked: config.session_max_parked.max(1),
            session_ttl: config.session_ttl.max(Duration::from_millis(1)),
            next_step_id: 1,
            next_seq_id: 1,
            ema: EmaState::default(),
            batch: AlignedBatch::new(),
            decode_indices: Vec::with_capacity(HM_STEP_MAX_SLOTS),
            staged_cancels: Vec::with_capacity(HM_STEP_MAX_SLOTS),
            mixed_tokens: Vec::with_capacity(HM_STEP_PREFILL_RING_TOKENS),
            sink_ctx: BatchSinkCtx::new(),
            parked: HashMap::new(),
            user_scopes: HashMap::new(),
            orphan_cancels: Vec::new(),
            teardown_leases: config.teardown_leases,
        }
    }

    fn retain_lease_for_teardown(&self, lease: &Option<Arc<AdmissionLease>>) {
        if let Some(lease) = lease {
            lease.retain_until_teardown();
            self.teardown_leases
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(lease.clone());
        }
    }
    fn reserve_job_pages(
        model_arch: ModelArch,
        job: &Job,
        credit: Option<&ParkedSeq>,
    ) -> Result<(), BackendError> {
        if model_arch != ModelArch::NemoChonk {
            return Ok(());
        }
        let Some(lease) = job.lease.as_deref() else {
            return Ok(());
        };
        let pages = nemo_request_pages(job.request.input_tokens.len(), job.request.max_tokens)
            .ok_or(BackendError::Capacity)?;
        let credit_lease = credit.and_then(|parked| parked.lease.as_deref());
        if lease.reserve_pages(pages, credit_lease) {
            Ok(())
        } else {
            Err(BackendError::Capacity)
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

    #[allow(clippy::too_many_arguments)]
    fn call_engine_step(
        engine: &EngineHandle,
        engine_health: Option<HmEngineHealthFn>,
        batch: &HmStepBatch,
        _step_guard: StepGuard<'_>,
        broken: &AtomicBool,
        next_step_id: &mut u64,
        ema: &mut EmaState,
        timing: StepTiming,
        cb: HmTokenCb,
        cb_ctx: *mut c_void,
    ) -> Result<(), c_int> {
        let started = Instant::now();
        // SAFETY: `FfiBackend::new` guarantees `ctx` validity and that
        // `step_batch` never unwinds; `batch` and `cb_ctx` are live for the
        // synchronous call and the callback never retains them.
        let status =
            unsafe { (engine.step_batch)(engine.ctx, batch as *const HmStepBatch, cb, cb_ctx) };
        if status != 0 {
            let health_fatal = engine_health.is_some_and(|health| {
                // SAFETY: `engine.ctx` is live and `hm_engine_health` is lock-free.
                unsafe { health(engine.ctx.cast_const()) != 0 }
            });
            if status_is_fatal(status) || health_fatal {
                broken.store(true, Ordering::Release);
            }
            return Err(status);
        }
        let elapsed_us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        ema.observe(timing, elapsed_us);
        *next_step_id = next_step_id.saturating_add(1);
        Ok(())
    }

    fn nano_ring(&self) -> bool {
        cfg!(feature = "nemo-nano")
            && self.model_arch == ModelArch::NemoChonk
            && self.ext.stage_prefill_tokens.is_some()
    }

    fn solo_chunk_cap(&self, remaining: usize) -> usize {
        if self.solo_prefill_chunk > HM_PREFILL_RING_CHUNK_SOLO
            && remaining > HM_PREFILL_RING_CHUNK_SOLO
            && remaining < HM_PREFILL_RING_CHUNK_SOLO + HM_PREFILL_RING_CHUNK_SOLO / 2
        {
            HM_PREFILL_RING_CHUNK_SOLO
        } else {
            self.solo_prefill_chunk
        }
    }

    fn budget_chunk(&self, remaining: usize) -> usize {
        mixed_chunk_for_budget(self.latency_budget, &self.ema, remaining)
    }

    fn complete(job: Job, result: Result<BatchResult, BackendError>) {
        complete_job(job, result, false);
    }

    fn apply_images(
        &self,
        seq_id: u32,
        scope_hash: u64,
        images: &[ImageRecord],
    ) -> Result<(), BackendError> {
        if self.set_seq_images_scoped.is_none() && self.ext.set_seq_images.is_none() {
            return Err(BackendError::Rejected(
                "vision spans are not supported by this engine ABI".to_owned(),
            ));
        }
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
        let (status, api_name) = if let Some(set_scoped) = self.set_seq_images_scoped {
            (
                unsafe {
                    (set_scoped)(self.engine.ctx, seq_id, scope_hash, records.as_ptr(), count)
                },
                "hm_engine_set_seq_images_scoped",
            )
        } else if let Some(set_images) = self.ext.set_seq_images {
            (
                unsafe { (set_images)(self.engine.ctx, seq_id, records.as_ptr(), count) },
                "hm_engine_set_seq_images",
            )
        } else {
            return Err(BackendError::Rejected(
                "vision spans are not supported by this engine ABI".to_owned(),
            ));
        };
        if status != 0 {
            if status_is_fatal(status) {
                self.broken.store(true, Ordering::Release);
            }
            return Err(BackendError::Rejected(format!(
                "{api_name} failed with status {status}"
            )));
        }
        Ok(())
    }

    fn apply_sampling(
        &self,
        seq_id: u32,
        request: &BatchRequest,
        emitted_base: u64,
    ) -> Result<(), BackendError> {
        let Some(set_sampling) = self.ext.set_seq_sampling else {
            return Ok(());
        };
        // The engine counts generated tokens cumulatively over a parked
        // sequence's lifetime, so the per-turn budget is offset by its base.
        let max_tokens = u32::try_from(emitted_base)
            .ok()
            .and_then(|base| base.checked_add(request.max_tokens))
            .ok_or_else(|| {
                BackendError::Rejected("session token count exceeds ABI range".to_owned())
            })?;
        let params = HmRuntimeSampleParams {
            seq_id,
            temperature: request.sampling.temperature,
            top_p: request.sampling.top_p,
            top_k: request.sampling.top_k,
            seed: request.seed.unwrap_or(0),
            max_tokens,
            eos_token_id: self.eos_token_id,
            flags: u32::from(self.spec_enabled && self.model_arch == ModelArch::DeepSeekV4),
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
        &mut self,
        active: &mut Vec<ActiveSeq>,
        pending_cancels: &mut Vec<PendingCancel>,
        err: BackendError,
    ) {
        for seq in active.drain(..) {
            self.retain_lease_for_teardown(&seq.job.lease);
            Self::complete(seq.job, Err(err.clone()));
        }
        for item in pending_cancels.drain(..) {
            self.retain_lease_for_teardown(&item.lease);
            item.fail(&err);
        }
        let parked = std::mem::take(&mut self.parked);
        for (_, entry) in parked {
            self.retain_lease_for_teardown(&entry.lease);
        }
        let orphans = std::mem::take(&mut self.orphan_cancels);
        for item in orphans {
            self.retain_lease_for_teardown(&item.lease);
        }
    }

    fn expire_parked(&mut self) {
        let now = Instant::now();
        let ttl = self.session_ttl;
        let expired: Vec<SessionKey> = self
            .parked
            .iter()
            .filter(|(_, entry)| now.saturating_duration_since(entry.last_used) >= ttl)
            .map(|(key, _)| *key)
            .collect();
        for key in expired {
            if let Some(entry) = self.parked.remove(&key) {
                self.orphan_cancels.push(OrphanCancel {
                    seq_id: entry.seq_id,
                    pos: entry.last_pos,
                    lease: entry.lease,
                });
            }
        }
    }

    fn purge_parked_user(&mut self, user_id: u32) -> usize {
        let keys: Vec<SessionKey> = self
            .parked
            .iter()
            .filter(|(key, _)| key.user_id == user_id)
            .map(|(key, _)| *key)
            .collect();
        let mut removed = 0usize;
        for key in keys {
            if let Some(entry) = self.parked.remove(&key) {
                self.orphan_cancels.push(OrphanCancel {
                    seq_id: entry.seq_id,
                    pos: entry.last_pos,
                    lease: entry.lease,
                });
                removed += 1;
            }
        }
        removed
    }

    fn park_seq(&mut self, seq: ActiveSeq, result: BatchResult) {
        let Some(key) = seq.session_key else {
            Self::complete(seq.job, Ok(result));
            return;
        };
        let scope_hash = seq.job.request.scope_hash;
        let state_hash = seq
            .session_hasher
            .as_ref()
            .map(SessionHasher::hash)
            .unwrap_or([0u8; 32]);
        let total_len = seq.input_len.saturating_add(seq.count as usize);
        let emitted_total = seq.emitted_base.saturating_add(seq.count);
        let last_pos = seq.last_pos;
        let lease = seq.job.lease.clone();
        if let Some(lease) = &lease {
            lease.shrink_pages(u64::from(last_pos).div_ceil(NEMO_PAGE_TOKENS));
        }
        if let Some(old) = self.parked.remove(&key) {
            self.orphan_cancels.push(OrphanCancel {
                seq_id: old.seq_id,
                pos: old.last_pos,
                lease: old.lease,
            });
        }
        self.expire_parked();
        while self.parked.len() >= self.session_max_parked {
            let Some(old_key) = self
                .parked
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, _)| *key)
            else {
                break;
            };
            if let Some(old) = self.parked.remove(&old_key) {
                self.orphan_cancels.push(OrphanCancel {
                    seq_id: old.seq_id,
                    pos: old.last_pos,
                    lease: old.lease,
                });
            }
        }
        self.parked.insert(
            key,
            ParkedSeq {
                scope_hash,
                seq_id: seq.seq_id,
                last_pos,
                total_len,
                emitted_total,
                state_hash,
                lease,
                last_used: Instant::now(),
            },
        );
        // Keep the lease in worker-owned storage if the completion panics.
        complete_job(seq.job, Ok(result), true);
    }

    fn drain_terminals(
        &mut self,
        active: &mut Vec<ActiveSeq>,
        pending_cancels: &mut Vec<PendingCancel>,
    ) {
        let mut index = 0;
        while index < active.len() {
            if active[index].terminal.is_none() {
                index += 1;
                continue;
            }
            let mut seq = active.swap_remove(index);
            let result = seq.terminal.take().expect("terminal result");
            let should_park = !self.broken.load(Ordering::Acquire)
                && seq.touched_engine
                && seq.park_on_finish
                && seq.session_key.is_some();
            let result = match result {
                Ok(outcome) if should_park => {
                    self.park_seq(seq, outcome);
                    continue;
                }
                other => other,
            };
            if seq.touched_engine && !self.broken.load(Ordering::Acquire) {
                let completion = seq.job.completion.take();
                let lease = seq.job.lease.clone();
                let item = PendingCancel {
                    seq_id: seq.seq_id,
                    pos: seq.last_pos,
                    lease,
                    completion,
                    result,
                };
                drop(seq.job);
                pending_cancels.push(item);
            } else {
                if self.broken.load(Ordering::Acquire) {
                    self.retain_lease_for_teardown(&seq.job.lease);
                }
                Self::complete(seq.job, result);
            }
        }
    }

    fn execute_cancels(&mut self, pending: &mut Vec<PendingCancel>) -> Option<BackendError> {
        let mut remaining = std::mem::take(pending);
        let mut first_error = None;
        while !remaining.is_empty() {
            if self.broken.load(Ordering::Acquire) {
                let err = BackendError::Unavailable;
                for item in remaining.drain(..) {
                    self.retain_lease_for_teardown(&item.lease);
                    item.fail(&err);
                }
                return first_error.or(Some(err));
            }
            let take = remaining.len().min(HM_STEP_MAX_SLOTS);
            let chunk: Vec<PendingCancel> = remaining.drain(..take).collect();
            let step_id = match self.peek_step_id() {
                Ok(step_id) => step_id,
                Err(err) => {
                    self.broken.store(true, Ordering::Release);
                    for item in chunk {
                        self.retain_lease_for_teardown(&item.lease);
                        item.fail(&err);
                    }
                    for item in remaining.drain(..) {
                        self.retain_lease_for_teardown(&item.lease);
                        item.fail(&err);
                    }
                    return Some(err);
                }
            };
            self.batch.reset(step_id, chunk.len(), 0);
            for (index, item) in chunk.iter().enumerate() {
                let slot = &mut self.batch.batch.slots[index];
                *slot = HmStepSlot::empty();
                slot.seq_id = item.seq_id;
                slot.pos = item.pos;
                slot.kind = HM_STEP_KIND_CANCEL;
            }
            self.batch.batch.n_slots = chunk.len() as u32;
            let status = Self::call_engine_step(
                &self.engine,
                self.engine_health,
                &self.batch.batch,
                self.fabric_gate.begin_step(),
                &self.broken,
                &mut self.next_step_id,
                &mut self.ema,
                StepTiming::None,
                discard_token_callback,
                std::ptr::null_mut(),
            );
            match status {
                Ok(()) => {
                    for item in chunk {
                        item.complete();
                    }
                }
                Err(status) => {
                    self.broken.store(true, Ordering::Release);
                    let err = BackendError::Rejected(format!(
                        "cancel_step failed with status {status} step_id {step_id}"
                    ));
                    if first_error.is_none() {
                        first_error = Some(err.clone());
                    }
                    for item in chunk {
                        self.retain_lease_for_teardown(&item.lease);
                        item.fail(&err);
                    }
                    for item in remaining.drain(..) {
                        self.retain_lease_for_teardown(&item.lease);
                        item.fail(&err);
                    }
                    return first_error;
                }
            }
        }
        first_error
    }

    /// Append pending cancel slots to the current step batch while leaving room
    /// for them, avoiding a standalone cluster round-trip per finished request.
    fn pack_staged_cancels(&mut self, pending: &mut Vec<PendingCancel>) {
        let room = HM_STEP_MAX_SLOTS.saturating_sub(self.batch.batch.n_slots as usize);
        let take = room.min(pending.len());
        self.staged_cancels.clear();
        self.staged_cancels.extend(pending.drain(..take));
        for item in &self.staged_cancels {
            let index = self.batch.batch.n_slots as usize;
            let slot = &mut self.batch.batch.slots[index];
            *slot = HmStepSlot::empty();
            slot.seq_id = item.seq_id;
            slot.pos = item.pos;
            slot.kind = HM_STEP_KIND_CANCEL;
            self.batch.batch.n_slots += 1;
        }
    }

    fn complete_staged_cancels(&mut self) {
        for item in self.staged_cancels.drain(..) {
            item.complete();
        }
    }

    fn fail_staged_cancels(&mut self, err: &BackendError) {
        for item in self.staged_cancels.drain(..) {
            if let Some(lease) = &item.lease {
                lease.retain_until_teardown();
            }
            self.orphan_cancels.push(OrphanCancel {
                seq_id: item.seq_id,
                pos: item.pos,
                lease: item.lease.clone(),
            });
            item.fail(err);
        }
    }

    /// Flush the sink wake for one slot and commit its emitted tokens to the
    /// shared suffix speculator after a successful step.
    fn commit_slot_emitted(&mut self, seq: &mut ActiveSeq, slot_index: usize) {
        let Some(track) = self.sink_ctx.seqs.get_mut(slot_index) else {
            return;
        };
        track.sink.flush();
        if track.emitted_tokens.is_empty() {
            return;
        }
        let emitted = std::mem::take(&mut track.emitted_tokens);
        seq.note_emitted(&emitted, self.speculator.is_some());
        if let Some(speculator) = &self.speculator
            && let Ok(mut guard) = speculator.lock()
        {
            guard.commit_tokens(seq.scope, &emitted);
        }
        if let Some(track) = self.sink_ctx.seqs.get_mut(slot_index) {
            track.emitted_tokens = emitted;
            track.emitted_tokens.clear();
        }
    }

    fn seed_drafts_for(&mut self, seq: &ActiveSeq, active_decodes: usize) {
        let Some(seed) = self.ext.seed_drafts else {
            return;
        };
        let Some(speculator) = &self.speculator else {
            return;
        };
        let Ok(guard) = speculator.lock() else {
            return;
        };
        let mut max_k = guard.config().max_spec.clamp(1, MAX_SUFFIX_K as usize);
        let mut drafts: Vec<u32>;
        let source;
        if let Some(template) = &seq.template
            && let Some(draft) = template.match_tail(&seq.tail)
            && !draft.is_empty()
        {
            if active_decodes >= 2 {
                max_k = max_k.min(32);
            }
            drafts = draft.to_vec();
            source = HM_DRAFT_SOURCE_TEMPLATE;
        } else if let Some(plan) = guard.query(seq.scope, &seq.tail) {
            if plan.draft_tokens.is_empty() {
                return;
            }
            if active_decodes >= 2 {
                if plan.match_len < 6 {
                    return;
                }
                max_k = max_k.min(if plan.match_len < 10 { 8 } else { 32 });
            }
            drafts = plan.draft_tokens;
            source = HM_DRAFT_SOURCE_SUFFIX;
        } else {
            return;
        }
        drop(guard);
        filter_seed_drafts(&mut drafts, self.model_arch);
        drafts.truncate(max_k);
        let Ok(count) = u32::try_from(drafts.len()) else {
            return;
        };
        if count == 0 {
            return;
        }
        // SAFETY: `drafts` lives for the synchronous call and the engine handle
        // is owned by this worker thread.
        let status = unsafe { seed(self.engine.ctx, seq.seq_id, drafts.as_ptr(), count, source) };
        if status != 0 && status_is_fatal(status) {
            self.broken.store(true, Ordering::Release);
        }
    }

    fn should_defer_for_live_prefix(&self, active: &[ActiveSeq], job: &Job) -> bool {
        if !self.prefix_cache_enabled
            || (self.ext.attach_prefix.is_none() && self.attach_prefix_ex.is_none())
        {
            return false;
        }
        let req = &job.request;
        if req.scope_hash == 0
            || !req.images.is_empty()
            || req.input_tokens.len() < HM_LIVE_PREFIX_MIN_TOKENS
        {
            return false;
        }
        active.iter().any(|seq| {
            !seq.prefill_done
                && seq.terminal.is_none()
                && seq.job.request.scope_hash == req.scope_hash
                && seq.job.request.images.is_empty()
                && seq.input_len >= HM_LIVE_PREFIX_MIN_TOKENS
                && shared_aligned_prefix_tokens(&seq.job.request.input_tokens, &req.input_tokens)
                    > seq.prefix_tokens
        })
    }

    fn has_active_yoco_prefill(active: &[ActiveSeq]) -> bool {
        active
            .iter()
            .any(|seq| seq.prefill_yoco && !seq.prefill_done && seq.terminal.is_none())
    }

    fn admit_pending(
        &mut self,
        active: &mut Vec<ActiveSeq>,
        pending_cancels: &mut Vec<PendingCancel>,
    ) {
        // Stop backfilling while a Nano prompt waits for the current decodes.
        // A stream of short arrivals must not postpone that prompt forever.
        let draining = self.nano_ring()
            && active.iter().any(|s| s.prefill_done)
            && active.iter().any(|s| !s.prefill_done);
        while active.len() < self.max_batch_seqs {
            if self.broken.load(Ordering::Acquire) {
                break;
            }
            if !pending_cancels.is_empty() || !self.orphan_cancels.is_empty() {
                break;
            }
            let busy = draining || Self::has_active_yoco_prefill(active);
            let Some(mut job) = self
                .queue
                .pop_matching(|job| !busy && !self.should_defer_for_live_prefix(active, job))
            else {
                break;
            };
            if !job.authorized() {
                Self::complete(job, Err(BackendError::KeyRevoked));
                continue;
            }
            let request = job.request.clone();
            let cancel = request.cancel.clone();
            if cancel.load(Ordering::Acquire) {
                Self::complete(job, Err(BackendError::Cancelled));
                continue;
            }
            let session = request.session.clone();
            let mut resumed_seq_id: Option<u32> = None;
            let mut matched_prefix: Option<usize> = None;
            let mut emitted_base = 0u64;
            if let Some(sreq) = &session
                && let Some(parked) = self.parked.remove(&sreq.key)
            {
                let prefix_len = parked.total_len;
                let matches = parked.scope_hash == request.scope_hash
                    && request.images.is_empty()
                    && prefix_len < request.input_tokens.len()
                    && session_state_hash(request.scope_hash, &request.input_tokens[..prefix_len])
                        == parked.state_hash;
                if matches {
                    if job.lease.is_some() {
                        if let Err(err) =
                            Self::reserve_job_pages(self.model_arch, &job, Some(&parked))
                        {
                            self.parked.insert(sreq.key, parked);
                            Self::complete(job, Err(err));
                            continue;
                        }
                        drop(parked.lease);
                    } else {
                        job.lease = parked.lease;
                    }
                    resumed_seq_id = Some(parked.seq_id);
                    matched_prefix = Some(prefix_len);
                    emitted_base = parked.emitted_total;
                } else if job
                    .lease
                    .as_deref()
                    .is_some_and(AdmissionLease::resume_only)
                {
                    self.parked.insert(sreq.key, parked);
                    Self::complete(job, Err(BackendError::Capacity));
                    continue;
                } else {
                    self.orphan_cancels.push(OrphanCancel {
                        seq_id: parked.seq_id,
                        pos: parked.last_pos,
                        lease: parked.lease,
                    });
                }
            }
            let resumed = resumed_seq_id.is_some();
            if !resumed && let Err(err) = Self::reserve_job_pages(self.model_arch, &job, None) {
                Self::complete(job, Err(err));
                continue;
            }
            if cfg!(feature = "nemo-nano") && self.model_arch == ModelArch::NemoChonk && !resumed {
                if !self.orphan_cancels.is_empty() {
                    // A divergent turn must wait for the native owner. Keep
                    // its page permit and retry through normal admission.
                    let mut state = self.queue.lock();
                    if let Err(err) = state.check_admission(&job) {
                        drop(state);
                        Self::complete(job, Err(err));
                    } else {
                        state.pending.push_front(job);
                    }
                    break;
                }
                if active.len() + self.parked.len() >= usize::from(HM_ENGINE_WORLD_SIZE) {
                    Self::complete(job, Err(BackendError::Capacity));
                    continue;
                }
            }

            let seq_id = match resumed_seq_id {
                Some(id) => id,
                None => {
                    let id = self.next_seq_id;
                    self.next_seq_id = self.next_seq_id.wrapping_add(1).max(1);
                    id
                }
            };
            if request.scope_hash != 0 {
                self.user_scopes
                    .entry(request.user_id)
                    .or_default()
                    .insert(request.scope_hash);
            }
            let mut touched_engine = resumed;
            if !resumed
                && !request.images.is_empty()
                && let Err(err) = self.apply_images(seq_id, request.scope_hash, &request.images)
            {
                Self::complete(job, Err(err));
                continue;
            }
            if !request.images.is_empty() {
                touched_engine = true;
            }
            if let Err(err) = self.apply_sampling(seq_id, &request, emitted_base) {
                if touched_engine && !self.broken.load(Ordering::Acquire) {
                    let pos = if resumed {
                        matched_prefix.unwrap_or(0).saturating_sub(1) as u32
                    } else {
                        0
                    };
                    let item = PendingCancel {
                        seq_id,
                        pos,
                        lease: job.lease.clone(),
                        completion: job.completion.take(),
                        result: Err(err),
                    };
                    drop(job);
                    pending_cancels.push(item);
                } else {
                    if touched_engine || self.broken.load(Ordering::Acquire) {
                        self.retain_lease_for_teardown(&job.lease);
                    }
                    Self::complete(job, Err(err));
                }
                continue;
            }
            if touched_engine || self.ext.set_seq_sampling.is_some() {
                touched_engine = true;
            }
            let input_len = request.input_tokens.len();
            let gen_start = match u32::try_from(input_len) {
                Ok(value) => value,
                Err(_) => {
                    Self::complete(
                        job,
                        Err(BackendError::Rejected(
                            "prompt position exceeds ABI range".to_owned(),
                        )),
                    );
                    continue;
                }
            };
            let (mut prefix_tokens, mut total) = if let Some(prefix_len) = matched_prefix {
                (prefix_len, input_len - prefix_len)
            } else if self.ext.attach_prefix.is_some() || self.attach_prefix_ex.is_some() {
                (0usize, input_len)
            } else {
                (job.prefix_tokens, job.total)
            };
            if !resumed
                && self.prefix_cache_enabled
                && request.images.is_empty()
                && input_len >= HM_LIVE_PREFIX_MIN_TOKENS
                && (self.ext.attach_prefix.is_some() || self.attach_prefix_ex.is_some())
            {
                let mut matched = 0u32;
                if let Ok(token_count) = u32::try_from(input_len) {
                    let status = if let Some(attach_ex) = self.attach_prefix_ex {
                        let mut first_diff_page = 0u32;
                        let mut system_tools_page = request.system_tools_page.unwrap_or(0);
                        let (boundaries, boundary_count) = if request.prefix_boundaries.is_empty() {
                            (std::ptr::null(), 0u32)
                        } else {
                            (
                                request.prefix_boundaries.as_ptr(),
                                u32::try_from(request.prefix_boundaries.len()).unwrap_or(0),
                            )
                        };
                        // SAFETY: all slice pointers stay live for this synchronous
                        // call and `self.engine.ctx` validity is a constructor invariant.
                        unsafe {
                            attach_ex(
                                self.engine.ctx,
                                seq_id,
                                request.scope_hash,
                                request.input_tokens.as_ptr(),
                                token_count,
                                boundaries,
                                boundary_count,
                                &mut matched,
                                &mut first_diff_page,
                                &mut system_tools_page,
                            )
                        }
                    } else if let Some(attach) = self.ext.attach_prefix {
                        // SAFETY: `request.input_tokens` stays live for the synchronous
                        // call and `self.engine.ctx` validity is a constructor invariant.
                        unsafe {
                            attach(
                                self.engine.ctx,
                                seq_id,
                                request.scope_hash,
                                request.input_tokens.as_ptr(),
                                token_count,
                                &mut matched,
                            )
                        }
                    } else {
                        0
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
            let scope = SpecScope {
                user_id: request.user_id,
                model_id: request.model_id,
                tokenizer_hash: request.tokenizer_hash,
            };
            if let Some(speculator) = &self.speculator
                && let Ok(mut guard) = speculator.lock()
            {
                let cap = guard.config().capacity_tokens.max(1);
                let tail_start = input_len.saturating_sub(cap);
                let start = if guard.posting_key_count(&scope) == 0 {
                    tail_start
                } else {
                    prefix_tokens.max(tail_start)
                };
                if start < input_len {
                    guard.commit_tokens(scope, &request.input_tokens[start..]);
                }
            }
            let session_key = session.as_ref().map(|sreq| sreq.key);
            let park_on_finish = session.as_ref().is_some_and(|sreq| sreq.park_on_finish);
            let session_hasher = session.as_ref().map(|_| {
                let mut hasher = SessionHasher::new(request.scope_hash);
                hasher.extend(&request.input_tokens);
                hasher
            });
            let (tail, template) = if self.speculator.is_some() {
                let tail_start = input_len.saturating_sub(64);
                (
                    request.input_tokens[tail_start..].to_vec(),
                    request.template.clone(),
                )
            } else {
                (Vec::new(), None)
            };
            let cohort = cohort_key(request.scope_hash, &request.input_tokens);
            let last_pos = if resumed {
                prefix_tokens.saturating_sub(1) as u32
            } else {
                gen_start.saturating_sub(1)
            };
            active.push(ActiveSeq {
                job,
                seq_id,
                scope,
                cohort,
                emitted_base,
                cancel,
                prefix_tokens,
                total,
                gen_start,
                input_len,
                max_tokens,
                model_arch: self.model_arch,
                prefill_offset: 0,
                prefill_done: false,
                prefill_mixed: false,
                prefill_yoco: false,
                resumed,
                last_token_id,
                last_pos,
                next_index: 0,
                count: 0,
                touched_engine,
                terminal: None,
                terminal_seq: 0,
                session_key,
                park_on_finish,
                session_hasher,
                tail,
                template,
            });
        }
    }

    fn abort_work(&mut self, active: &mut Vec<ActiveSeq>, err: BackendError) {
        let seqs = std::mem::take(active);
        let mut cancels = Vec::new();
        if !self.broken.load(Ordering::Acquire) {
            cancels.extend(
                seqs.iter()
                    .filter(|seq| seq.touched_engine)
                    .map(|seq| OrphanCancel {
                        seq_id: seq.seq_id,
                        pos: seq.last_pos,
                        lease: seq.job.lease.clone(),
                    }),
            );
            if !cancels.is_empty() && self.send_orphan_cancels(&mut cancels).is_err() {
                for item in &cancels {
                    self.retain_lease_for_teardown(&item.lease);
                }
            }
        } else {
            for seq in &seqs {
                self.retain_lease_for_teardown(&seq.job.lease);
            }
        }
        for seq in seqs {
            Self::complete(seq.job, Err(err.clone()));
        }
    }

    fn send_orphan_cancels(&mut self, cancels: &mut Vec<OrphanCancel>) -> Result<(), BackendError> {
        let mut remaining = std::mem::take(cancels);
        while !remaining.is_empty() {
            if self.broken.load(Ordering::Acquire) {
                *cancels = remaining;
                return Err(BackendError::Unavailable);
            }
            let take = remaining.len().min(HM_STEP_MAX_SLOTS);
            let chunk: Vec<OrphanCancel> = remaining.drain(..take).collect();
            let step_id = match self.peek_step_id() {
                Ok(step_id) => step_id,
                Err(err) => {
                    self.broken.store(true, Ordering::Release);
                    remaining.splice(0..0, chunk);
                    *cancels = remaining;
                    return Err(err);
                }
            };
            self.batch.reset(step_id, chunk.len(), 0);
            for (index, item) in chunk.iter().enumerate() {
                let slot = &mut self.batch.batch.slots[index];
                *slot = HmStepSlot::empty();
                slot.seq_id = item.seq_id;
                slot.pos = item.pos;
                slot.kind = HM_STEP_KIND_CANCEL;
            }
            self.batch.batch.n_slots = chunk.len() as u32;
            let status = Self::call_engine_step(
                &self.engine,
                self.engine_health,
                &self.batch.batch,
                self.fabric_gate.begin_step(),
                &self.broken,
                &mut self.next_step_id,
                &mut self.ema,
                StepTiming::None,
                discard_token_callback,
                std::ptr::null_mut(),
            );
            if let Err(status) = status {
                self.broken.store(true, Ordering::Release);
                let err =
                    BackendError::Rejected(format!("cancel step failed with status {status}"));
                remaining.splice(0..0, chunk);
                *cancels = remaining;
                return Err(err);
            }
            drop(chunk);
        }
        Ok(())
    }

    fn flush_orphan_cancels(&mut self) {
        if self.orphan_cancels.is_empty() {
            return;
        }
        let mut cancels = std::mem::take(&mut self.orphan_cancels);
        if self.send_orphan_cancels(&mut cancels).is_err() {
            self.orphan_cancels = cancels;
            self.broken.store(true, Ordering::Release);
        }
    }

    fn apply_track(seq: &mut ActiveSeq, track: &SeqTrack, is_decode: bool) {
        seq.touched_engine = true;
        seq.terminal_seq = 0;
        if track.sink_rejected {
            seq.terminal = Some(Err(BackendError::Rejected(
                "token sink rejected output".to_owned(),
            )));
            return;
        }
        if track.step_count > 0 {
            seq.next_index = track.next_index;
            seq.count = track.count;
            seq.last_token_id = track.last_token_id;
            let last_flags = track.last_flags;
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
            if last_flags & HM_TOKEN_FLAG_FINAL != 0 {
                seq.terminal_seq = track.final_seq;
                seq.terminal = Some(Ok(seq.finish_result(FinishReason::Stop)));
            } else if seq.count >= u64::from(seq.max_tokens) {
                seq.terminal_seq = track.final_seq;
                seq.terminal = Some(Ok(seq.finish_result(FinishReason::Length)));
            }
        } else if is_decode {
            seq.terminal = Some(Err(BackendError::Rejected(
                "decode step emitted no token".to_owned(),
            )));
        }
    }

    // Native staging and the wait for Armor both precede this check.
    // Keep the fabric until the synchronous step returns. A skipped batch
    // must leave all pending cancels intact for the next control pass.
    fn dispatch_guard<'a>(
        &self,
        fabric: &'a FabricGate,
        active: &mut [ActiveSeq],
    ) -> Option<StepGuard<'a>> {
        let guard = fabric.begin_step();
        {
            let state = self.queue.lock();
            if state.closed || !state.controls.is_empty() || self.broken.load(Ordering::Acquire) {
                return None;
            }
        }
        let mut ready = true;
        for seq in active {
            if seq.terminal.is_some() {
                continue;
            }
            if seq.cancel.load(Ordering::Acquire) {
                seq.terminal = Some(Err(BackendError::Cancelled));
            } else if !seq.job.authorized() {
                seq.terminal = Some(Err(BackendError::KeyRevoked));
            } else {
                continue;
            }
            ready = false;
        }
        ready.then_some(guard)
    }

    fn run_decode_batch(
        &mut self,
        fabric: &FabricGate,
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
        // Shared-prefix cohorts are contiguous while admission stays stable.
        self.decode_indices
            .sort_by_key(|&index| (active[index].cohort, index));
        let n_decodes = self.decode_indices.len();
        for slot_index in 0..n_decodes {
            let seq_index = self.decode_indices[slot_index];
            self.seed_drafts_for(&active[seq_index], n_decodes);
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
        let n_decodes = self.decode_indices.len();
        self.batch.reset(step_id, n_decodes, n_decodes);
        self.batch.batch.n_slots = n_decodes as u32;
        self.batch.batch.n_inline_tokens = n_decodes as u32;
        for slot_index in 0..n_decodes {
            let seq_index = self.decode_indices[slot_index];
            let seq = &active[seq_index];
            self.batch.batch.inline_tokens[slot_index] = seq.last_token_id;
            let slot = &mut self.batch.batch.slots[slot_index];
            *slot = HmStepSlot::empty();
            slot.seq_id = seq.seq_id;
            slot.pos = seq.last_pos;
            slot.token_offset = slot_index as u16;
            slot.token_count = 1;
            slot.kind = HM_STEP_KIND_DECODE;
            slot.flags = HM_STEP_FLAG_EMIT;
        }
        self.sink_ctx.prepare(
            step_id,
            self.decode_indices.iter().map(|&index| &active[index]),
        );
        let Some(step_guard) = self.dispatch_guard(fabric, active) else {
            return;
        };
        self.pack_staged_cancels(pending_cancels);
        let ctx_ptr = std::ptr::addr_of_mut!(self.sink_ctx).cast::<c_void>();
        let status = Self::call_engine_step(
            &self.engine,
            self.engine_health,
            &self.batch.batch,
            step_guard,
            &self.broken,
            &mut self.next_step_id,
            &mut self.ema,
            StepTiming::Decode,
            batch_token_callback,
            ctx_ptr,
        );
        if let Err(status) = status {
            let err = BackendError::Rejected(format!(
                "decode_step failed with status {status} step_id {step_id}"
            ));
            self.fail_staged_cancels(&err);
            self.abort_work(active, err);
            return;
        }
        self.complete_staged_cancels();
        for slot_index in 0..n_decodes {
            let seq_index = self.decode_indices[slot_index];
            Self::apply_track(
                &mut active[seq_index],
                &self.sink_ctx.seqs[slot_index],
                true,
            );
            self.commit_slot_emitted(&mut active[seq_index], slot_index);
        }
        self.decode_indices.clear();
    }

    /// Pick the next prefill sequence. Any in-progress YOCO sequence must
    /// finish solo first; otherwise finish started prefills during pure
    /// prefill (avoiding round-robin TTFT inflation) and rotate during mixed.
    fn choose_prefill(active: &[ActiveSeq], cursor: u32, has_decode: bool) -> Option<usize> {
        active
            .iter()
            .enumerate()
            .filter(|(_, seq)| !seq.prefill_done && seq.terminal.is_none())
            .min_by_key(|&(index, seq)| {
                let remaining = seq.total.saturating_sub(seq.prefill_offset);
                let pure_priority = if has_decode {
                    (false, 0usize)
                } else {
                    (seq.prefill_offset == 0, remaining)
                };
                (
                    !seq.prefill_yoco,
                    pure_priority,
                    seq.seq_id < cursor,
                    seq.seq_id,
                    index,
                )
            })
            .map(|(index, _)| index)
    }

    /// All slots share the ring. Nano can pack one full solo chunk per rank.
    fn run_ring_batch(
        &mut self,
        fabric: &FabricGate,
        active: &mut Vec<ActiveSeq>,
        pending_cancels: &mut Vec<PendingCancel>,
        cursor: &mut u32,
    ) {
        let Some(stage) = self.ext.stage_prefill_tokens else {
            return;
        };
        self.decode_indices.clear();
        for (index, seq) in active.iter().enumerate() {
            if seq.prefill_done && seq.terminal.is_none() {
                self.decode_indices.push(index);
                if self.decode_indices.len() + 1 == HM_STEP_MAX_SLOTS {
                    break;
                }
            }
        }
        self.decode_indices
            .sort_by_key(|&index| (active[index].cohort, index));
        let n_decode = self.decode_indices.len();
        let mut chunks = [(0, 0); HM_ENGINE_WORLD_SIZE as usize];
        let mut count = 0;
        let multi_owner = self.nano_ring();
        if multi_owner {
            let mut rows = HM_STEP_PREFILL_RING_TOKENS - n_decode;
            // Each owner runs its whole chunk. Apply hard caps from the first
            // emission and the measured step budget once a stream is decoding.
            let mut mixed_cap = self
                .latency_budget
                .max_chunk
                .min(HM_MIXED_PREFILL_CHUNK_MAX);
            if self.decode_indices.iter().any(|&i| active[i].count > 1) {
                mixed_cap = self.budget_chunk(mixed_cap).min(mixed_cap);
            }
            for (index, seq) in active.iter().enumerate() {
                if seq.prefill_done || seq.terminal.is_some() {
                    continue;
                }
                let remaining = seq.total - seq.prefill_offset;
                let chunk = seq.prefill_chunk(remaining.min(self.solo_chunk_cap(remaining)), 0);
                // The ring is synchronous. Defer a long chunk instead of
                // stalling every decode or changing this prompt's arithmetic.
                let cost = chunk + usize::from(seq.nano_replay());
                if n_decode > 0
                    && (!self.mixed_batch_enabled
                        || cost > mixed_cap
                        || chunk > seq.job.request.prefill_chunk as usize)
                {
                    continue;
                }
                if cost <= rows {
                    chunks[count] = (index, chunk);
                    count += 1;
                    rows -= cost;
                }
            }
            if count == 0 {
                self.run_decode_batch(fabric, active, pending_cancels);
                return;
            }
        } else {
            let Some(chosen) = Self::choose_prefill(active, *cursor, true) else {
                return;
            };
            let seq = &active[chosen];
            let remaining = seq.total.saturating_sub(seq.prefill_offset);
            let ring_cap = HM_STEP_PREFILL_RING_TOKENS - n_decode;
            let chunk_cap = self
                .budget_chunk(remaining.min(ring_cap))
                .min((seq.job.request.prefill_chunk as usize).max(1));
            chunks[0] = (
                chosen,
                seq.prefill_chunk(remaining.min(chunk_cap).max(1), n_decode),
            );
            count = 1;
        }
        let chunks = &chunks[..count];
        for slot_index in 0..n_decode {
            let seq_index = self.decode_indices[slot_index];
            self.seed_drafts_for(&active[seq_index], n_decode);
        }
        let step_id = match self.peek_step_id() {
            Ok(step_id) => step_id,
            Err(err) => {
                for &(index, _) in chunks {
                    active[index].terminal = Some(Err(err.clone()));
                }
                for &index in &self.decode_indices {
                    active[index].terminal = Some(Err(err.clone()));
                }
                self.decode_indices.clear();
                return;
            }
        };
        self.batch.reset(step_id, count + n_decode, 0);
        self.mixed_tokens.clear();
        for (slot_index, &(index, chunk)) in chunks.iter().enumerate() {
            let seq = &active[index];
            let start = seq.prefix_tokens + seq.prefill_offset;
            self.batch.batch.slots[slot_index] =
                seq.prefill_slot(chunk, self.mixed_tokens.len(), false);
            self.mixed_tokens
                .extend_from_slice(&seq.job.request.input_tokens[start..start + chunk]);
        }
        for slot_index in 0..n_decode {
            let seq_index = self.decode_indices[slot_index];
            let seq = &active[seq_index];
            let decode_slot = &mut self.batch.batch.slots[count + slot_index];
            decode_slot.seq_id = seq.seq_id;
            decode_slot.pos = seq.last_pos;
            decode_slot.token_offset = self.mixed_tokens.len() as u16;
            decode_slot.token_count = 1;
            decode_slot.kind = HM_STEP_KIND_DECODE;
            decode_slot.flags = HM_STEP_FLAG_EMIT;
            self.mixed_tokens.push(seq.last_token_id);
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
            for &(index, _) in chunks {
                active[index].terminal = Some(Err(BackendError::Rejected(format!(
                    "mixed_prefill_stage failed with status {status}"
                ))));
            }
            self.decode_indices.clear();
            return;
        }
        self.batch.batch.flags |= HM_BATCH_FLAG_PREFILL_RING;
        self.batch.batch.token_ring_slot = HM_PREFILL_RING_SLOT;
        self.batch.batch.token_ring_offset = 0;
        self.batch.batch.token_ring_count = ring_count;
        self.sink_ctx.prepare(
            step_id,
            chunks
                .iter()
                .map(|&(index, _)| &active[index])
                .chain(self.decode_indices.iter().map(|&index| &active[index])),
        );
        let Some(step_guard) = self.dispatch_guard(fabric, active) else {
            return;
        };
        self.pack_staged_cancels(pending_cancels);
        let ctx_ptr = std::ptr::addr_of_mut!(self.sink_ctx).cast::<c_void>();
        let status = Self::call_engine_step(
            &self.engine,
            self.engine_health,
            &self.batch.batch,
            step_guard,
            &self.broken,
            &mut self.next_step_id,
            &mut self.ema,
            ring_timing(chunks, n_decode, |i| active[i].nano_replay()),
            batch_token_callback,
            ctx_ptr,
        );
        if let Err(status) = status {
            let err = BackendError::Rejected(format!(
                "mixed_step failed with status {status} step_id {step_id}"
            ));
            self.fail_staged_cancels(&err);
            self.abort_work(active, err);
            self.decode_indices.clear();
            return;
        }
        self.complete_staged_cancels();
        for (slot_index, &(index, chunk)) in chunks.iter().enumerate() {
            let seq = &mut active[index];
            if !multi_owner {
                *cursor = seq.seq_id.wrapping_add(1).max(1);
                seq.prefill_mixed = true;
            }
            seq.prefill_offset += chunk;
            seq.prefill_done = seq.prefill_offset == seq.total;
            Self::apply_track(seq, &self.sink_ctx.seqs[slot_index], false);
            self.commit_slot_emitted(seq, slot_index);
        }
        for slot_index in 0..n_decode {
            let seq_index = self.decode_indices[slot_index];
            Self::apply_track(
                &mut active[seq_index],
                &self.sink_ctx.seqs[count + slot_index],
                true,
            );
            self.commit_slot_emitted(&mut active[seq_index], count + slot_index);
        }
        self.decode_indices.clear();
    }

    fn run_prefill_batch(
        &mut self,
        fabric: &FabricGate,
        active: &mut Vec<ActiveSeq>,
        pending_cancels: &mut Vec<PendingCancel>,
        cursor: &mut u32,
    ) {
        let has_decode = active
            .iter()
            .any(|seq| seq.prefill_done && seq.terminal.is_none());
        let Some(chosen) = Self::choose_prefill(active, *cursor, has_decode) else {
            return;
        };
        let seq_id = active[chosen].seq_id;
        let prefix_tokens = active[chosen].prefix_tokens;
        let total = active[chosen].total;
        let offset = active[chosen].prefill_offset;
        let request_cap = active[chosen].job.request.prefill_chunk as usize;
        let use_ring = self.ext.stage_prefill_tokens.is_some();
        let remaining = total.saturating_sub(offset);
        // When no decodes are active and this sequence has not entered
        // mixed-chunked prefill, feed full ring chunks instead of throttling
        // to the decode-mixed latency budget. Enable YOCO late-layer skip for
        // solo prompts (including when only deferred same-scope waiters are
        // queued behind this prefill) or when the prompt finishes in one step.
        let full_chunk = !has_decode && !active[chosen].prefill_mixed && use_ring;
        let chunk_cap = if use_ring {
            if full_chunk || active[chosen].prefill_yoco {
                self.solo_chunk_cap(remaining)
            } else {
                self.budget_chunk(remaining).min(request_cap.max(1))
            }
        } else {
            HM_STEP_INLINE_TOKENS
        };
        let chunk = active[chosen].prefill_chunk(remaining.min(chunk_cap).max(1), 0);
        let step_id = match self.peek_step_id() {
            Ok(step_id) => step_id,
            Err(err) => {
                active[chosen].terminal = Some(Err(err));
                return;
            }
        };
        let last = offset + chunk == total;
        // Nano has no YOCO pass. Marking it active would block later arrivals.
        let can_yoco = active[chosen].prefill_yoco
            || (full_chunk
                && !self.nano_ring()
                && active[chosen].job.request.images.is_empty()
                && pending_cancels.is_empty()
                && active[chosen].terminal.is_none()
                && (!active[chosen].resumed || remaining > HM_LIVE_PREFIX_GRANULARITY as usize)
                && (last
                    || (active.len() == 1
                        && !self
                            .queue
                            .has_matching(|job| !self.should_defer_for_live_prefix(active, job)))));
        let inline_count = if use_ring { 0 } else { chunk };
        self.batch.reset(step_id, 1, inline_count);
        self.batch.batch.slots[0] = active[chosen].prefill_slot(chunk, 0, can_yoco);
        if let Some(stage) = self.ext.stage_prefill_tokens {
            let request = &active[chosen].job.request;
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
                    "prefill_stage failed with status {status}"
                ))));
                return;
            }
            self.batch.batch.flags |= HM_BATCH_FLAG_PREFILL_RING;
            self.batch.batch.token_ring_slot = HM_PREFILL_RING_SLOT;
            self.batch.batch.token_ring_offset = 0;
            self.batch.batch.token_ring_count = chunk as u32;
        } else {
            let request = &active[chosen].job.request;
            let tail = &request.input_tokens[prefix_tokens..];
            self.batch.batch.n_inline_tokens = chunk as u32;
            self.batch.batch.inline_tokens[..chunk].copy_from_slice(&tail[offset..offset + chunk]);
        }
        self.sink_ctx
            .prepare(step_id, std::iter::once(&active[chosen]));
        let Some(step_guard) = self.dispatch_guard(fabric, active) else {
            return;
        };
        if !can_yoco {
            self.pack_staged_cancels(pending_cancels);
        }
        let ctx_ptr = std::ptr::addr_of_mut!(self.sink_ctx).cast::<c_void>();
        let status = Self::call_engine_step(
            &self.engine,
            self.engine_health,
            &self.batch.batch,
            step_guard,
            &self.broken,
            &mut self.next_step_id,
            &mut self.ema,
            ring_timing(&[(chosen, chunk)], 0, |i| active[i].nano_replay()),
            batch_token_callback,
            ctx_ptr,
        );
        if let Err(status) = status {
            let err = BackendError::Rejected(format!(
                "prefill_step failed with status {status} step_id {step_id}"
            ));
            self.fail_staged_cancels(&err);
            self.abort_work(active, err);
            return;
        }
        self.complete_staged_cancels();
        *cursor = seq_id.wrapping_add(1).max(1);
        active[chosen].prefill_mixed |= has_decode;
        active[chosen].prefill_offset = offset + chunk;
        if last {
            active[chosen].prefill_done = true;
            active[chosen].prefill_yoco = false;
        } else if can_yoco {
            active[chosen].prefill_yoco = true;
        }
        Self::apply_track(&mut active[chosen], &self.sink_ctx.seqs[0], false);
        self.commit_slot_emitted(&mut active[chosen], 0);
    }

    fn drain_queued_user(&mut self, user_id: u32, scopes: &mut HashSet<u64>) -> usize {
        let jobs = self.queue.remove_user_jobs(user_id);
        let count = jobs.len();
        for job in jobs {
            if job.request.scope_hash != 0 {
                scopes.insert(job.request.scope_hash);
            }
            Self::complete(job, Err(BackendError::Cancelled));
        }
        count
    }

    fn purge_parked_user_scopes(&mut self, user_id: u32, scopes: &mut HashSet<u64>) -> usize {
        for (key, entry) in &self.parked {
            if key.user_id == user_id && entry.scope_hash != 0 {
                scopes.insert(entry.scope_hash);
            }
        }
        self.purge_parked_user(user_id)
    }

    fn cancel_active_user(
        &mut self,
        active: &mut Vec<ActiveSeq>,
        pending_cancels: &mut Vec<PendingCancel>,
        user_id: u32,
        control_seq: u64,
        scopes: &mut HashSet<u64>,
    ) -> usize {
        let mut kept = Vec::with_capacity(active.len());
        let mut canceled = 0usize;
        for mut seq in active.drain(..) {
            if seq.job.request.user_id != user_id {
                kept.push(seq);
                continue;
            }
            canceled += 1;
            if seq.job.request.scope_hash != 0 {
                scopes.insert(seq.job.request.scope_hash);
            }
            let terminal_result = seq.terminal.take();
            let result = match terminal_result {
                Some(Ok(outcome)) if seq.terminal_seq != 0 && seq.terminal_seq < control_seq => {
                    Ok(outcome)
                }
                _ => Err(BackendError::Cancelled),
            };
            if seq.touched_engine {
                let completion = seq.job.completion.take();
                let lease = seq.job.lease.clone();
                pending_cancels.push(PendingCancel {
                    seq_id: seq.seq_id,
                    pos: seq.last_pos,
                    lease,
                    completion,
                    result,
                });
                drop(seq.job);
            } else {
                Self::complete(seq.job, result);
            }
        }
        *active = kept;
        canceled
    }

    fn run(mut self) {
        if self.text_mode {
            let applied = match self.ext.set_text_mode {
                Some(set) => {
                    // SAFETY: the engine handle is owned by this worker thread.
                    unsafe { set(self.engine.ctx, 1) == 0 }
                }
                None => false,
            };
            if !applied {
                self.broken.store(true, Ordering::Release);
                let jobs = self.queue.close_and_drain();
                fail_jobs(jobs, BackendError::Unavailable);
                return;
            }
        }
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut pending_cancels: Vec<PendingCancel> = Vec::new();
        // Declared after active/pending so panic unwinding closes the queue
        // and publishes broken BEFORE active completion senders drop.
        let mut panic_guard = WorkerPanicGuard {
            armed: true,
            broken: self.broken.clone(),
            queue: self.queue.clone(),
        };
        let mut prefill_cursor: u32 = 1;
        let mut prefer_prefill = false;
        // Nano cannot prove a live sequence belongs to a different scope.
        // Cancel the target immediately, then drain peers before native revoke.
        let mut waiting: VecDeque<(QueueControl, u64, usize)> = VecDeque::new();
        let fabric = Arc::clone(&self.fabric_gate);
        let idle_width = if self.nano_ring() {
            self.max_batch_seqs
        } else {
            1
        };
        if idle_width > 1 {
            self.queue.wait_until_work_or_closed(None, idle_width);
        }
        loop {
            let closed;
            loop {
                let resume = waiting.front().is_some_and(|(control, _, _)| {
                    let QueueControl::PurgeUser { drain_until, .. } = control;
                    active.is_empty()
                        || Instant::now() >= *drain_until
                        || self.broken.load(Ordering::Acquire)
                });
                let (control, control_seq, prior) = if resume {
                    waiting.pop_front().expect("pending purge")
                } else {
                    let mut state = self.queue.lock();
                    let Some((control, seq)) = state.controls.pop_front() else {
                        closed = state.closed;
                        break;
                    };
                    (control, seq, 0)
                };
                match control {
                    QueueControl::PurgeUser {
                        user_id,
                        canonical_scope,
                        strict,
                        drain_until,
                        token,
                        ack,
                    } => {
                        let mut scopes = self.user_scopes.remove(&user_id).unwrap_or_default();
                        if canonical_scope != 0 {
                            scopes.insert(canonical_scope);
                        }
                        let mut purge_error: Option<BackendError> = None;
                        let mut fail_closed = false;
                        let was_broken =
                            self.broken.load(Ordering::Acquire) || self.queue.is_closed();
                        let mut removed =
                            prior + self.purge_parked_user_scopes(user_id, &mut scopes);
                        removed += self.drain_queued_user(user_id, &mut scopes);
                        removed += self.cancel_active_user(
                            &mut active,
                            &mut pending_cancels,
                            user_id,
                            control_seq,
                            &mut scopes,
                        );
                        if !pending_cancels.is_empty()
                            && let Some(err) = self.execute_cancels(&mut pending_cancels)
                        {
                            if purge_error.is_none() {
                                purge_error = Some(err);
                            }
                            fail_closed = true;
                        }
                        let drain_nemo = self.model_arch == ModelArch::NemoChonk
                            && self.purge_scope.is_some()
                            && !scopes.is_empty();
                        if drain_nemo {
                            for seq in &mut active {
                                seq.park_on_finish = false;
                            }
                            for (_, entry) in self.parked.drain() {
                                self.orphan_cancels.push(OrphanCancel {
                                    seq_id: entry.seq_id,
                                    pos: entry.last_pos,
                                    lease: entry.lease,
                                });
                            }
                        }
                        let mut cancels = std::mem::take(&mut self.orphan_cancels);
                        if !cancels.is_empty()
                            && let Err(err) = self.send_orphan_cancels(&mut cancels)
                        {
                            self.orphan_cancels = cancels;
                            if purge_error.is_none() {
                                purge_error = Some(err);
                            }
                            fail_closed = true;
                        }
                        removed += self.drain_queued_user(user_id, &mut scopes);
                        if let Some(speculator) = &self.speculator
                            && let Ok(mut guard) = speculator.lock()
                        {
                            guard.purge_user(user_id);
                        }
                        let cancel_ok = purge_error.is_none();
                        let has_scopes = scopes.iter().any(|&scope_hash| scope_hash != 0);
                        if was_broken {
                            if purge_error.is_none() {
                                purge_error = Some(BackendError::Unavailable);
                            }
                            fail_closed = true;
                        } else if cancel_ok && drain_nemo && !active.is_empty() {
                            if Instant::now() < drain_until {
                                self.user_scopes.insert(user_id, scopes);
                                waiting.push_back((
                                    QueueControl::PurgeUser {
                                        user_id,
                                        canonical_scope,
                                        strict,
                                        drain_until,
                                        token,
                                        ack,
                                    },
                                    control_seq,
                                    removed,
                                ));
                                continue;
                            }
                            // Keep this user's scopes fenced for a strict retry.
                            // No native revoke has been attempted or acknowledged.
                            purge_error = Some(BackendError::Capacity);
                        } else if cancel_ok && has_scopes {
                            if let Some(purge_scope) = self.purge_scope {
                                let mut failed_status = None;
                                for scope_hash in &scopes {
                                    if *scope_hash == 0 {
                                        continue;
                                    }
                                    // SAFETY: `self.engine.ctx` is owned by this worker thread.
                                    let status =
                                        unsafe { purge_scope(self.engine.ctx, *scope_hash) };
                                    if status != 0 {
                                        if failed_status.is_none() {
                                            failed_status = Some(status);
                                        }
                                        fail_closed = true;
                                    }
                                }
                                if let Some(status) = failed_status {
                                    purge_error = Some(BackendError::Rejected(format!(
                                        "hm_engine_revoke_scope failed with status {status}"
                                    )));
                                }
                            } else if strict {
                                purge_error = Some(BackendError::Rejected(
                                    "hm_engine_revoke_scope unavailable for live user scope"
                                        .to_owned(),
                                ));
                                fail_closed = true;
                            }
                        } else if !cancel_ok {
                            fail_closed = true;
                        }
                        let late = self.drain_queued_user(user_id, &mut scopes);
                        if late > 0 {
                            fail_closed = true;
                            if purge_error.is_none() {
                                purge_error = Some(BackendError::Unavailable);
                            }
                        }
                        if (fail_closed || purge_error.is_some())
                            && scopes.iter().any(|&scope_hash| scope_hash != 0)
                        {
                            self.user_scopes.insert(user_id, scopes);
                        }
                        if fail_closed {
                            self.broken.store(true, Ordering::Release);
                        }
                        let ok = purge_error.is_none();
                        self.queue.finish_purge(user_id, token, ok);
                        let _ = ack.send(match purge_error {
                            Some(err) => Err((removed, err)),
                            None => Ok(removed),
                        });
                    }
                }
            }
            // A native cancel can block. Return to control processing before
            // admitting any request or advancing an already active peer.
            self.expire_parked();
            if !self.orphan_cancels.is_empty() && !self.broken.load(Ordering::Acquire) {
                self.flush_orphan_cancels();
                continue;
            }
            if closed {
                self.fail_everything(&mut active, &mut pending_cancels, BackendError::Unavailable);
                fail_jobs(self.queue.take_all(), BackendError::Unavailable);
                panic_guard.armed = false;
                return;
            }
            if self.broken.load(Ordering::Acquire) {
                self.fail_everything(&mut active, &mut pending_cancels, BackendError::Unavailable);
                fail_jobs(self.queue.take_all(), BackendError::Unavailable);
                let _ = self.queue.wait_until_work_or_closed(None, 1);
                continue;
            }
            for seq in active.iter_mut() {
                if seq.terminal.is_none() && seq.cancel.load(Ordering::Acquire) {
                    seq.terminal = Some(Err(BackendError::Cancelled));
                }
            }
            self.drain_terminals(&mut active, &mut pending_cancels);
            if waiting.is_empty()
                && active.len() < self.max_batch_seqs
                && pending_cancels.is_empty()
            {
                self.admit_pending(&mut active, &mut pending_cancels);
                if self.broken.load(Ordering::Acquire) {
                    continue;
                }
            }
            if !self.orphan_cancels.is_empty() {
                continue;
            }
            if active.is_empty() {
                if !pending_cancels.is_empty() {
                    if self.execute_cancels(&mut pending_cancels).is_some() {
                        self.broken.store(true, Ordering::Release);
                    }
                    continue;
                }
                if !waiting.is_empty() {
                    continue;
                }
                let timeout = if self.parked.is_empty() {
                    None
                } else {
                    Some(self.session_ttl.min(Duration::from_secs(1)))
                };
                let _ = self.queue.wait_until_work_or_closed(timeout, idle_width);
                continue;
            }
            let has_decode = active
                .iter()
                .any(|seq| seq.prefill_done && seq.terminal.is_none());
            let has_prefill = active
                .iter()
                .any(|seq| !seq.prefill_done && seq.terminal.is_none());
            let share_ring = (self.nano_ring() && active.len() > 1)
                || (has_decode
                    && self.mixed_batch_enabled
                    && self.ext.stage_prefill_tokens.is_some());
            if has_prefill && share_ring {
                self.run_ring_batch(
                    &fabric,
                    &mut active,
                    &mut pending_cancels,
                    &mut prefill_cursor,
                );
            } else if has_decode && has_prefill {
                let step = self.next_step_id;
                if prefer_prefill {
                    self.run_prefill_batch(
                        &fabric,
                        &mut active,
                        &mut pending_cancels,
                        &mut prefill_cursor,
                    );
                } else {
                    self.run_decode_batch(&fabric, &mut active, &mut pending_cancels);
                }
                if self.next_step_id != step {
                    prefer_prefill = !prefer_prefill;
                }
            } else if has_decode {
                self.run_decode_batch(&fabric, &mut active, &mut pending_cancels);
            } else {
                self.run_prefill_batch(
                    &fabric,
                    &mut active,
                    &mut pending_cancels,
                    &mut prefill_cursor,
                );
            }
        }
    }
}

impl FfiBackend {
    fn purge_sessions_ack(
        &self,
        user_id: u32,
        canonical_scope: u64,
        strict: bool,
        token: u64,
    ) -> Result<usize, (usize, BackendError)> {
        let started = match self.worker.lock() {
            Ok(guard) => guard.is_some(),
            Err(_) => {
                self.broken.store(true, Ordering::Release);
                return Err((
                    0,
                    BackendError::Rejected("engine worker lock poisoned".to_owned()),
                ));
            }
        };
        if !started {
            if canonical_scope == 0 {
                return Ok(0);
            }
            if let Err(err) = self.start_worker() {
                self.broken.store(true, Ordering::Release);
                return Err((0, err));
            }
        }
        let (ack, rx) = std::sync::mpsc::channel();
        if self
            .queue
            .push_control(QueueControl::PurgeUser {
                user_id,
                canonical_scope,
                strict,
                drain_until: Instant::now() + self.purge_timeout / 2,
                token,
                ack,
            })
            .is_err()
        {
            self.broken.store(true, Ordering::Release);
            return Err((0, BackendError::Unavailable));
        }
        // Wait up to 30 s for one in-flight long prefill step to drain and
        // confirm rank-0 scope purge; if the worker never acknowledges, fail
        // closed so subsequent requests cannot reuse unpurged cached state.
        match rx.recv_timeout(self.purge_timeout) {
            Ok(result) => result,
            Err(_) => {
                self.broken.store(true, Ordering::Release);
                Err((0, BackendError::Unavailable))
            }
        }
    }
}

impl Backend for FfiBackend {
    fn try_resume_probe(&self) -> Option<ResumeProbe<'_>> {
        if self.model_arch != ModelArch::NemoChonk {
            return None;
        }
        Some(ResumeProbe {
            worker: self,
            permit: self.resume_probe.clone().try_acquire_owned().ok()?,
        })
    }

    fn is_available(&self) -> bool {
        if self.broken.load(Ordering::Acquire) {
            return false;
        }
        if let Some(health) = self.engine_health {
            // SAFETY: `self.ctx` is live for the lifetime of `FfiBackend` and
            // `hm_engine_health` only performs lock-free atomic reads.
            if unsafe { health(self.ctx.cast_const()) } != 0 {
                self.broken.store(true, Ordering::Release);
                self.queue.wake();
                return false;
            }
        }
        true
    }

    fn begin_shutdown(&self) {
        self.queue.shutdown();
    }

    fn drop_signal(&self) -> Option<Arc<(Mutex<bool>, Condvar)>> {
        Some(Arc::clone(&self.shutdown_done))
    }

    fn supports_prefix_cache(&self) -> bool {
        self.prefix_cache_active()
    }

    fn uses_live_prefix_cache(&self) -> bool {
        self.prefix_cache_active()
            && (self.ext.attach_prefix.is_some() || self.attach_prefix_ex.is_some())
    }

    fn emits_token_text(&self) -> bool {
        !self.text_mode
    }

    fn supports_seed_drafts(&self) -> bool {
        self.model_arch == ModelArch::DeepSeekV4
            && self.spec_enabled
            && self.ext.seed_drafts.is_some()
    }

    fn attach_speculator(&self, speculator: Arc<Mutex<SuffixSpeculator>>) {
        if let Ok(mut guard) = self.speculator.lock() {
            *guard = Some(speculator);
        }
    }

    fn fabric_gate(&self) -> Option<Arc<FabricGate>> {
        Some(self.fabric_gate.clone())
    }

    fn completion_broken(&self) -> Option<Arc<AtomicBool>> {
        Some(self.broken.clone())
    }

    fn purge_sessions(&self, user_id: u32) -> usize {
        match self.purge_sessions_ack(user_id, 0, false, 0) {
            Ok(removed) | Err((removed, _)) => removed,
        }
    }

    fn try_purge_sessions(
        &self,
        user_id: u32,
        canonical_scope: u64,
    ) -> Result<usize, BackendError> {
        self.try_purge_sessions_for(user_id, canonical_scope, 0)
    }

    fn try_purge_sessions_for(
        &self,
        user_id: u32,
        canonical_scope: u64,
        token: u64,
    ) -> Result<usize, BackendError> {
        self.purge_sessions_ack(user_id, canonical_scope, true, token)
            .map_err(|(_, err)| err)
    }

    fn submit_batch(
        &self,
        ticket: &DispatchTicket,
        request: &BatchRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError> {
        let sink = BlockingSink::new(sink);
        let (tx, rx) = std::sync::mpsc::channel();
        let completion: BackendCompletionFn = Box::new(move |outcome| {
            let _ = tx.send(outcome.result);
        });
        self.submit_async_inner(
            ticket.clone(),
            Arc::new(request.clone()),
            sink,
            None,
            completion,
        )?;
        rx.recv().unwrap_or(Err(BackendError::Unavailable))
    }

    fn submit_async(
        self: Arc<Self>,
        ticket: DispatchTicket,
        request: Arc<BatchRequest>,
        sink: Arc<dyn TokenSink>,
        lease: Option<Arc<AdmissionLease>>,
        completion: BackendCompletionFn,
    ) -> Result<(), BackendError> {
        self.submit_async_inner(ticket, request, sink, lease, completion)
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

    fn submit_async(
        self: Arc<Self>,
        _ticket: DispatchTicket,
        _request: Arc<BatchRequest>,
        _sink: Arc<dyn TokenSink>,
        _lease: Option<Arc<AdmissionLease>>,
        _completion: BackendCompletionFn,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unavailable)
    }

    fn is_available(&self) -> bool {
        false
    }

    fn try_purge_sessions(
        &self,
        _user_id: u32,
        _canonical_scope: u64,
    ) -> Result<usize, BackendError> {
        Err(BackendError::Unavailable)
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
    pub latency_budget: LatencyBudget,
    pub solo_prefill_chunk: usize,
    pub session_max_parked: usize,
    pub session_ttl: Duration,
    pub fabric: LiveFabricConfig,
    pub gguf_shards: Vec<String>,
}

pub struct LiveRuntimeBackend {
    inner: FfiBackend,
    _lib: DlLibrary,
}

fn load_revoke_scope_symbol(lib: &DlLibrary) -> Result<HmRevokeScopeFn, String> {
    lib.required_symbol(HM_REVOKE_SCOPE_SYMBOL)
}

fn load_sampling_symbol(lib: &DlLibrary, gguf: bool) -> Result<Option<HmSetSeqSamplingFn>, String> {
    let name = c"hm_engine_set_seq_sampling";
    if cfg!(feature = "nemo-nano") && gguf {
        lib.required_symbol(name).map(Some)
    } else {
        lib.optional_symbol(name)
    }
}

fn validate_gguf_config(config: &LiveRuntimeConfig) -> Result<(), String> {
    if config.gguf_shards.is_empty() {
        return Ok(());
    }
    if cfg!(feature = "nemo-nano") && config.max_batch_seqs > usize::from(HM_ENGINE_WORLD_SIZE) {
        return Err(format!(
            "Nano requires HALOMESH_MAX_BATCH_SEQS <= {HM_ENGINE_WORLD_SIZE} (one sequence per rank)"
        ));
    }
    if config.gguf_shards.len() != GGUF_SHARD_COUNT {
        return Err(format!(
            "gguf_shards must contain exactly {GGUF_SHARD_COUNT} paths, got {}",
            config.gguf_shards.len()
        ));
    }
    for (index, path) in config.gguf_shards.iter().enumerate() {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return Err("gguf shard paths must not be empty".to_owned());
        }
        if config.gguf_shards[..index]
            .iter()
            .any(|other| other.trim() == trimmed)
        {
            return Err(format!("duplicate gguf shard path: {path}"));
        }
    }
    if !config.index_path.is_empty()
        || !config.text_shard.is_empty()
        || config.mtp_shard.is_some()
        || config.vision_shard.is_some()
        || !config.tokenizer_path.is_empty()
    {
        return Err(
            "gguf_shards cannot be combined with legacy shard or tokenizer settings".to_owned(),
        );
    }
    if config.spec_enabled {
        return Err(
            "gguf_shards cannot be combined with speculative decoding (NemoChonk has no external draft verify path)"
                .to_owned(),
        );
    }
    Ok(())
}

impl LiveRuntimeBackend {
    pub fn open(config: &LiveRuntimeConfig) -> Result<Self, String> {
        validate_gguf_config(config)?;
        let lib = DlLibrary::open(&config.lib_path)?;
        let create: HmEngineCreateFn = lib.required_symbol(c"hm_engine_create")?;
        let destroy: HmEngineDestroyFn = lib.required_symbol(c"hm_engine_destroy")?;
        let load_shards: HmEngineLoadShardsFn = lib.required_symbol(c"hm_engine_load_shards")?;
        let step_batch: HmStepBatchFn = lib.required_symbol(c"hm_engine_step_batch")?;
        let connect_fabric: HmEngineConnectFabricFn =
            lib.required_symbol(c"hm_engine_connect_fabric")?;
        let use_gguf = !config.gguf_shards.is_empty();
        let ext = FfiExtensions {
            stage_prefill_tokens: lib.optional_symbol(c"hm_engine_stage_prefill_tokens")?,
            set_seq_images: lib.optional_symbol(c"hm_engine_set_seq_images")?,
            set_seq_sampling: load_sampling_symbol(&lib, use_gguf)?,
            attach_prefix: lib.optional_symbol(c"hm_engine_attach_prefix")?,
            seed_drafts: lib.optional_symbol(c"hm_engine_seed_drafts")?,
            set_text_mode: lib.optional_symbol(c"hm_engine_set_text_mode")?,
        };
        let attach_prefix_ex: Option<AttachPrefixExFn> =
            lib.optional_symbol(c"hm_engine_attach_prefix_ex")?;
        let set_seq_images_scoped: Option<HmSetSeqImagesScopedFn> =
            lib.optional_symbol(c"hm_engine_set_seq_images_scoped")?;
        let revoke_scope = load_revoke_scope_symbol(&lib)?;
        let engine_health: Option<HmEngineHealthFn> = lib.optional_symbol(c"hm_engine_health")?;
        if cfg!(feature = "nemo-nano") && use_gguf && ext.stage_prefill_tokens.is_none() {
            return Err("Nano requires hm_engine_stage_prefill_tokens".to_owned());
        }
        let prefix_cache_enabled =
            !use_gguf && (ext.attach_prefix.is_some() || attach_prefix_ex.is_some());
        let token_id_mode = ext.set_text_mode.is_some();
        if config.fabric.links.len() > 2 {
            return Err("fabric supports at most 2 RDMA links".to_owned());
        }
        let index_path = c_string(if use_gguf { "" } else { &config.index_path }, "index path")?;
        let tokenizer_path = c_string(&config.tokenizer_path, "tokenizer path")?;
        let text_path = c_string(
            if use_gguf { "" } else { &config.text_shard },
            "text shard path",
        )?;
        let mtp_path = c_optional_string(config.mtp_shard.as_deref(), "MTP shard path")?;
        let vision_path = c_optional_string(config.vision_shard.as_deref(), "vision shard path")?;
        let gguf_paths: Vec<CString> = config
            .gguf_shards
            .iter()
            .map(|path| c_string(path, "GGUF shard path"))
            .collect::<Result<_, _>>()?;
        let gguf_ptrs: Vec<*const c_char> = gguf_paths.iter().map(|p| p.as_ptr()).collect();
        let text_bytes = if use_gguf {
            0
        } else {
            shard_len(&config.text_shard)?
        };
        let mtp_bytes = match &config.mtp_shard {
            Some(path) if !use_gguf => shard_len(path)?,
            _ => 0,
        };
        let vision_bytes = match &config.vision_shard {
            Some(path) if !use_gguf => shard_len(path)?,
            _ => 0,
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
            index_path: if use_gguf {
                std::ptr::null()
            } else {
                index_path.as_ptr()
            },
            tokenizer_path: if config.tokenizer_path.is_empty() {
                std::ptr::null()
            } else {
                tokenizer_path.as_ptr()
            },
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
            text_path: if use_gguf {
                std::ptr::null()
            } else {
                text_path.as_ptr()
            },
            mtp_path: if use_gguf {
                std::ptr::null()
            } else {
                mtp_path
                    .as_ref()
                    .map_or(std::ptr::null(), |path| path.as_ptr())
            },
            vision_path: if use_gguf {
                std::ptr::null()
            } else {
                vision_path
                    .as_ref()
                    .map_or(std::ptr::null(), |path| path.as_ptr())
            },
            expected_bytes: [text_bytes, mtp_bytes, vision_bytes],
            text_role: 0,
            mtp_role: 0,
            vision_role: 0,
            verify_blake3: u32::from(config.verify_shards),
            gguf_paths: if gguf_ptrs.is_empty() {
                std::ptr::null()
            } else {
                gguf_ptrs.as_ptr()
            },
            gguf_count: if use_gguf { gguf_ptrs.len() as u32 } else { 0 },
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
        let mut inner = unsafe {
            FfiBackend::new(engine, step_batch)
                .with_extensions(ext)
                .with_destroy(destroy)
                .with_eos_token_id(shards_out.eos_token_id)
                .with_spec_enabled(config.spec_enabled)
                .with_prefix_cache(prefix_cache_enabled)
                .with_mixed_batch(config.mixed_batch)
                .with_max_batch_seqs(config.max_batch_seqs)
                .with_latency_budget(config.latency_budget)
                .with_solo_prefill_chunk(config.solo_prefill_chunk)
                .with_session_config(config.session_max_parked, config.session_ttl)
                .with_text_mode(token_id_mode)
                .with_model_arch(if use_gguf {
                    ModelArch::NemoChonk
                } else {
                    ModelArch::DeepSeekV4
                })
        };
        if let Some(attach_prefix_ex) = attach_prefix_ex {
            inner = inner.with_attach_prefix_ex(attach_prefix_ex);
        }
        if let Some(set_seq_images_scoped) = set_seq_images_scoped {
            inner = inner.with_set_seq_images_scoped(set_seq_images_scoped);
        }
        inner = inner.with_revoke_scope(revoke_scope);
        if let Some(engine_health) = engine_health {
            inner = inner.with_engine_health(engine_health);
        }
        Ok(Self { inner, _lib: lib })
    }
}

impl Backend for LiveRuntimeBackend {
    fn try_resume_probe(&self) -> Option<ResumeProbe<'_>> {
        self.inner.try_resume_probe()
    }

    fn is_available(&self) -> bool {
        self.inner.is_available()
    }

    fn begin_shutdown(&self) {
        self.inner.begin_shutdown();
    }

    fn drop_signal(&self) -> Option<Arc<(Mutex<bool>, Condvar)>> {
        self.inner.drop_signal()
    }

    fn supports_prefix_cache(&self) -> bool {
        self.inner.supports_prefix_cache()
    }

    fn uses_live_prefix_cache(&self) -> bool {
        self.inner.uses_live_prefix_cache()
    }

    fn emits_token_text(&self) -> bool {
        self.inner.emits_token_text()
    }

    fn supports_seed_drafts(&self) -> bool {
        self.inner.supports_seed_drafts()
    }

    fn attach_speculator(&self, speculator: Arc<Mutex<SuffixSpeculator>>) {
        self.inner.attach_speculator(speculator);
    }

    fn fabric_gate(&self) -> Option<Arc<FabricGate>> {
        self.inner.fabric_gate()
    }

    fn completion_broken(&self) -> Option<Arc<AtomicBool>> {
        self.inner.completion_broken()
    }

    fn purge_sessions(&self, user_id: u32) -> usize {
        self.inner.purge_sessions(user_id)
    }

    fn try_purge_sessions(
        &self,
        user_id: u32,
        canonical_scope: u64,
    ) -> Result<usize, BackendError> {
        self.inner.try_purge_sessions(user_id, canonical_scope)
    }

    fn try_purge_sessions_for(
        &self,
        user_id: u32,
        canonical_scope: u64,
        token: u64,
    ) -> Result<usize, BackendError> {
        self.inner
            .try_purge_sessions_for(user_id, canonical_scope, token)
    }

    fn submit_batch(
        &self,
        ticket: &DispatchTicket,
        request: &BatchRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError> {
        self.inner.submit_batch(ticket, request, sink)
    }

    fn submit_async(
        self: Arc<Self>,
        ticket: DispatchTicket,
        request: Arc<BatchRequest>,
        sink: Arc<dyn TokenSink>,
        lease: Option<Arc<AdmissionLease>>,
        completion: BackendCompletionFn,
    ) -> Result<(), BackendError> {
        self.inner
            .submit_async_inner(ticket, request, sink, lease, completion)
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

/// Cooperative cancellation flag shared with the native Armor worker.
#[derive(Debug, Default)]
pub struct ArmorCancel {
    flag: AtomicU32,
}

impl ArmorCancel {
    pub fn new() -> Self {
        Self {
            flag: AtomicU32::new(0),
        }
    }

    pub fn cancel(&self) {
        self.flag.store(1, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire) != 0
    }

    fn as_ptr(&self) -> *const u32 {
        (&self.flag as *const AtomicU32).cast::<u32>()
    }
}

const _: () = assert!(size_of::<ArmorCancel>() == size_of::<u32>());

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArmorVerdict {
    Allow,
    SoftDeny(String),
}

pub const ARMOR_FAIL_NONE: u32 = 0;
pub const ARMOR_FAIL_UNAVAILABLE: u32 = 1;
pub const ARMOR_FAIL_WORKER: u32 = 2;
pub const ARMOR_FAIL_TIMEOUT: u32 = 3;
pub const ARMOR_FAIL_OVER_TOKEN_BUDGET: u32 = 4;
pub const ARMOR_FAIL_AMBIGUOUS_HISTORY: u32 = 5;
pub const ARMOR_FAIL_CANCELLED: u32 = 6;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArmorError {
    Unavailable,
    Failed(String),
    TimedOut,
    OverTokenBudget(String),
    AmbiguousHistory(String),
    Cancelled,
}

impl ArmorError {
    /// Exhaustive non-zero failure code; no variant may map to
    /// `ARMOR_FAIL_NONE` (which means success).
    pub fn code(&self) -> u32 {
        match self {
            Self::Unavailable => ARMOR_FAIL_UNAVAILABLE,
            Self::Failed(_) => ARMOR_FAIL_WORKER,
            Self::TimedOut | Self::Cancelled => ARMOR_FAIL_TIMEOUT,
            Self::OverTokenBudget(_) => ARMOR_FAIL_OVER_TOKEN_BUDGET,
            Self::AmbiguousHistory(_) => ARMOR_FAIL_AMBIGUOUS_HISTORY,
        }
    }
}

fn armor_error_from_status(status: c_int, operation: &str, err: &[c_char]) -> ArmorError {
    let detail = c_buffer_string(err);
    match status {
        HM_ARMOR_ERR_TIMEOUT => ArmorError::TimedOut,
        HM_ARMOR_ERR_OVER_TOKEN_BUDGET => ArmorError::OverTokenBudget(detail),
        HM_ARMOR_ERR_CANCELLED => ArmorError::Cancelled,
        HM_ARMOR_ERR_AMBIGUOUS_HISTORY => ArmorError::AmbiguousHistory(detail),
        other => ArmorError::Failed(format!("{operation} failed with status {other}: {detail}")),
    }
}

pub trait ArmorGuard: Send + Sync {
    /// Exact native token-budget preflight; must run before FabricGate.
    fn preflight_tool_calls(&self, job: &ArmorJob, cancel: &ArmorCancel) -> Result<(), ArmorError>;

    fn inspect_tool_calls(&self, job: &ArmorJob) -> Result<ArmorVerdict, ArmorError>;

    /// Deadline- and cancellation-aware variant used by the async gate.
    fn inspect_tool_calls_cancellable(
        &self,
        job: &ArmorJob,
        deadline: Instant,
        cancel: &ArmorCancel,
    ) -> Result<ArmorVerdict, ArmorError>;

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
    fn preflight_tool_calls(
        &self,
        _job: &ArmorJob,
        _cancel: &ArmorCancel,
    ) -> Result<(), ArmorError> {
        Err(ArmorError::Unavailable)
    }

    fn inspect_tool_calls(&self, _job: &ArmorJob) -> Result<ArmorVerdict, ArmorError> {
        Err(ArmorError::Unavailable)
    }

    fn inspect_tool_calls_cancellable(
        &self,
        _job: &ArmorJob,
        _deadline: Instant,
        _cancel: &ArmorCancel,
    ) -> Result<ArmorVerdict, ArmorError> {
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
    preflight_calls: HmArmorPreflightFn,
    guard_calls_ex: HmArmorGuardToolCallsExFn,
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
        let preflight_calls: HmArmorPreflightFn =
            lib.required_symbol(c"hm_armor_guard_preflight")?;
        let guard_calls_ex: HmArmorGuardToolCallsExFn =
            lib.required_symbol(c"hm_armor_guard_tool_calls_ex")?;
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
            preflight_calls,
            guard_calls_ex,
            set_fabric_state,
            close,
            timeout_ms: config.timeout_ms,
            _lib: lib,
        })
    }
}

struct ArmorChunkStrings {
    tools: Vec<CString>,
    arguments: Vec<CString>,
}

impl ArmorChunkStrings {
    fn new(calls: &[ArmorCall]) -> Result<Self, ArmorError> {
        let mut tools = Vec::with_capacity(calls.len());
        let mut arguments = Vec::with_capacity(calls.len());
        for call in calls {
            tools.push(CString::new(call.name.as_str()).map_err(|_| {
                ArmorError::Failed("armor tool name contains a NUL byte".to_owned())
            })?);
            arguments.push(CString::new(call.arguments_json.as_str()).map_err(|_| {
                ArmorError::Failed("armor tool arguments contain a NUL byte".to_owned())
            })?);
        }
        Ok(Self { tools, arguments })
    }

    fn c_calls(&self) -> Vec<HmArmorToolCall> {
        self.tools
            .iter()
            .zip(self.arguments.iter())
            .map(|(tool, arguments_json)| HmArmorToolCall {
                call_id: std::ptr::null(),
                tool: tool.as_ptr(),
                arguments_json: arguments_json.as_ptr(),
            })
            .collect()
    }
}

impl LiveArmorGuard {
    fn inspect_with_deadline(
        &self,
        job: &ArmorJob,
        deadline: Instant,
        cancel: &ArmorCancel,
    ) -> Result<ArmorVerdict, ArmorError> {
        if job.calls.is_empty() {
            return Ok(ArmorVerdict::Allow);
        }
        let request = CString::new(job.user_prompt.as_str())
            .map_err(|_| ArmorError::Failed("armor user prompt contains a NUL byte".to_owned()))?;
        // SAFETY: `self.armor` is a live guard owned by `self`.
        unsafe { (self.set_fabric_state)(self.armor, HM_ARMOR_FABRIC_IDLE) };
        for chunk in job.calls.chunks(HM_ARMOR_MAX_CHOICE_CALLS) {
            if cancel.is_cancelled() {
                return Err(ArmorError::Cancelled);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(ArmorError::TimedOut);
            }
            let timeout_ms = u32::try_from(remaining.as_millis().max(1)).unwrap_or(u32::MAX);
            let strings = ArmorChunkStrings::new(chunk)?;
            let c_calls = strings.c_calls();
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
            // has one output entry per call. `cancel` is a live aligned flag.
            let status = unsafe {
                (self.guard_calls_ex)(
                    self.armor,
                    request.as_ptr(),
                    c_calls.as_ptr(),
                    c_calls.len(),
                    verdicts.as_mut_ptr(),
                    timeout_ms,
                    cancel.as_ptr(),
                    std::ptr::null(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if status != HM_ARMOR_OK {
                return Err(armor_error_from_status(
                    status,
                    "hm_armor_guard_tool_calls_ex",
                    &err,
                ));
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
                            "hm_armor_guard_tool_calls_ex returned unknown verdict {other}"
                        )));
                    }
                }
            }
        }
        Ok(ArmorVerdict::Allow)
    }
}

impl ArmorGuard for LiveArmorGuard {
    fn preflight_tool_calls(&self, job: &ArmorJob, cancel: &ArmorCancel) -> Result<(), ArmorError> {
        if job.calls.is_empty() {
            return Ok(());
        }
        let request = CString::new(job.user_prompt.as_str())
            .map_err(|_| ArmorError::Failed("armor user prompt contains a NUL byte".to_owned()))?;
        for chunk in job.calls.chunks(HM_ARMOR_MAX_CHOICE_CALLS) {
            if cancel.is_cancelled() {
                return Err(ArmorError::Cancelled);
            }
            let strings = ArmorChunkStrings::new(chunk)?;
            let c_calls = strings.c_calls();
            let mut packed_tokens: u32 = 0;
            let mut err: [c_char; 512] = [0; 512];
            // SAFETY: all pointers live for the synchronous call; `cancel` is a
            // live aligned flag and `packed_tokens` is a valid out pointer.
            let status = unsafe {
                (self.preflight_calls)(
                    self.armor,
                    request.as_ptr(),
                    c_calls.as_ptr(),
                    c_calls.len(),
                    &mut packed_tokens,
                    cancel.as_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if status != HM_ARMOR_OK {
                return Err(armor_error_from_status(
                    status,
                    "hm_armor_guard_preflight",
                    &err,
                ));
            }
            if packed_tokens == 0 {
                return Err(ArmorError::Failed(
                    "hm_armor_guard_preflight returned zero packed tokens".to_owned(),
                ));
            }
            if packed_tokens as usize > HM_ARMOR_MAX_TOKENS {
                return Err(ArmorError::OverTokenBudget(format!(
                    "packed prompt is {packed_tokens} tokens (limit {HM_ARMOR_MAX_TOKENS})"
                )));
            }
        }
        Ok(())
    }

    fn inspect_tool_calls(&self, job: &ArmorJob) -> Result<ArmorVerdict, ArmorError> {
        let timeout_ms = if self.timeout_ms == 0 {
            HM_ARMOR_DEFAULT_TIMEOUT_MS
        } else {
            u64::from(self.timeout_ms)
        };
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        self.inspect_with_deadline(job, deadline, &ArmorCancel::new())
    }

    fn inspect_tool_calls_cancellable(
        &self,
        job: &ArmorJob,
        deadline: Instant,
        cancel: &ArmorCancel,
    ) -> Result<ArmorVerdict, ArmorError> {
        let deadline = if self.timeout_ms > 0 {
            deadline.min(Instant::now() + Duration::from_millis(u64::from(self.timeout_ms)))
        } else {
            deadline
        };
        self.inspect_with_deadline(job, deadline, cancel)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_budget_clamps_and_defaults_to_abi_safe_values() {
        let default = LatencyBudget::default();
        assert_eq!(default.step_budget_ms, DEFAULT_STEP_BUDGET_MS);
        assert_eq!(default.min_chunk, DEFAULT_MIXED_PREFILL_CHUNK_MIN);
        assert_eq!(default.max_chunk, HM_MIXED_PREFILL_CHUNK_MAX);
        let clamped = LatencyBudget {
            step_budget_ms: f64::NAN,
            min_chunk: 1,
            max_chunk: 100_000,
        }
        .clamped();
        assert_eq!(clamped.step_budget_ms, DEFAULT_STEP_BUDGET_MS);
        assert_eq!(clamped.min_chunk, HM_MIXED_PREFILL_CHUNK_MIN);
        assert_eq!(clamped.max_chunk, HM_STEP_PREFILL_RING_TOKENS);
        let low = LatencyBudget {
            step_budget_ms: 1.0,
            min_chunk: 64,
            max_chunk: 32,
        }
        .clamped();
        assert_eq!(low.step_budget_ms, MIN_STEP_BUDGET_MS);
        assert_eq!(low.max_chunk, low.min_chunk);
        let high = LatencyBudget {
            step_budget_ms: 10_000.0,
            min_chunk: DEFAULT_MIXED_PREFILL_CHUNK_MIN,
            max_chunk: HM_MIXED_PREFILL_CHUNK_MAX,
        }
        .clamped();
        assert_eq!(high.step_budget_ms, MAX_STEP_BUDGET_MS);
    }

    #[test]
    fn prefill_chunk_budget_uses_integer_headroom_and_never_forces_64() {
        assert_eq!(prefill_chunk_budget(0, 1390, 64, 512, 100), 0);
        assert_eq!(prefill_chunk_budget(1_000, 1390, 64, 512, 100), 0);
        // Headroom fits about 10 tokens: shrink instead of forcing 64.
        assert_eq!(prefill_chunk_budget(15_000, 1390, 64, 512, 100), 10);
        // Headroom fits about 35 tokens: shrink instead of forcing 64.
        assert_eq!(prefill_chunk_budget(50_000, 1390, 64, 512, 100), 35);
        assert_eq!(prefill_chunk_budget(1_000_000, 1390, 16, 64, 100), 64);
        assert_eq!(prefill_chunk_budget(1_000_000, 1390, 16, 64, 5), 5);
        // A zero/too-small per-token estimate is floored to 10 us.
        assert_eq!(prefill_chunk_budget(9, 1, 16, 512, 100), 0);
        assert_eq!(prefill_chunk_budget(100, 1, 16, 512, 100), 10);
    }

    #[test]
    fn mixed_chunk_never_collapses_below_min_chunk_when_decode_exceeds_budget() {
        let budget = LatencyBudget {
            step_budget_ms: 100.0,
            min_chunk: 128,
            max_chunk: 512,
        }
        .clamped();
        let ema = EmaState {
            prefill_us_per_tok: 20_000,
            decode_step_us: 150_000,
        };
        assert_eq!(mixed_chunk_for_budget(budget, &ema, 4096), 128);
        assert_eq!(mixed_chunk_for_budget(budget, &ema, 40), 40);
        assert_eq!(mixed_chunk_for_budget(budget, &ema, 0), 0);
        let ample = LatencyBudget {
            step_budget_ms: 400.0,
            min_chunk: 128,
            max_chunk: 512,
        }
        .clamped();
        let fast_ema = EmaState {
            prefill_us_per_tok: 1_000,
            decode_step_us: 90_000,
        };
        assert_eq!(mixed_chunk_for_budget(ample, &fast_ema, 4096), 310);
    }

    #[test]
    fn armor_error_codes_are_exhaustive_and_nonzero() {
        for error in [
            ArmorError::Unavailable,
            ArmorError::Failed("x".to_owned()),
            ArmorError::TimedOut,
            ArmorError::OverTokenBudget("over".to_owned()),
            ArmorError::AmbiguousHistory("blank".to_owned()),
            ArmorError::Cancelled,
        ] {
            assert_ne!(error.code(), ARMOR_FAIL_NONE);
        }
        assert_eq!(ArmorError::Unavailable.code(), ARMOR_FAIL_UNAVAILABLE);
        assert_eq!(ArmorError::Failed("x".to_owned()).code(), ARMOR_FAIL_WORKER);
        assert_eq!(ArmorError::TimedOut.code(), ARMOR_FAIL_TIMEOUT);
        assert_eq!(
            ArmorError::OverTokenBudget("over".to_owned()).code(),
            ARMOR_FAIL_OVER_TOKEN_BUDGET
        );
        assert_eq!(
            ArmorError::AmbiguousHistory("blank".to_owned()).code(),
            ARMOR_FAIL_AMBIGUOUS_HISTORY
        );
        assert_eq!(ArmorError::Cancelled.code(), ARMOR_FAIL_TIMEOUT);
    }

    #[test]
    fn armor_status_codes_map_to_distinct_fail_closed_errors() {
        let mut err = [0 as c_char; 512];
        let text = b"oversized_user_turn";
        for (index, byte) in text.iter().copied().enumerate() {
            err[index] = byte as c_char;
        }
        assert_eq!(
            armor_error_from_status(-9, "preflight", &err),
            ArmorError::OverTokenBudget("oversized_user_turn".to_owned())
        );
        assert_eq!(
            armor_error_from_status(-10, "guard", &err),
            ArmorError::Cancelled
        );
        assert_eq!(
            armor_error_from_status(-11, "guard", &err),
            ArmorError::AmbiguousHistory("oversized_user_turn".to_owned())
        );
        assert_eq!(
            armor_error_from_status(-3, "guard", &err),
            ArmorError::TimedOut
        );
        assert!(matches!(
            armor_error_from_status(-1, "guard", &err),
            ArmorError::Failed(_)
        ));
        let cancel = ArmorCancel::new();
        assert!(!cancel.is_cancelled());
        assert!(!cancel.as_ptr().is_null());
        cancel.cancel();
        assert!(cancel.is_cancelled());
    }

    #[test]
    fn ffi_constants_match_abi_v4_and_256_agent_limits() {
        assert_eq!(HM_ENGINE_ABI_VERSION, 4);
        assert_eq!(HM_RUNTIME_ABI_VERSION, 4);
        assert_eq!(HM_STEP_MAX_SLOTS, 256);
        assert_eq!(HM_STEP_INLINE_TOKENS, 256);
        assert_eq!(HM_STEP_PREFILL_RING_TOKENS, 8192);
        assert_eq!(HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, 1);
        assert_eq!(DEFAULT_MAX_BATCH_SEQS, 64);
        assert_eq!(HM_MAX_BATCH_SEQS, 256);
        assert_eq!(DEFAULT_SOLO_PREFILL_CHUNK, 4096);
        assert_eq!(MAX_SUFFIX_K, 512);
    }

    #[test]
    fn hm_load_shards_req_layout_matches_abi_v4() {
        assert_eq!(size_of::<HmLoadShardsReq>(), 80);
        assert_eq!(offset_of!(HmLoadShardsReq, text_path), 0);
        assert_eq!(offset_of!(HmLoadShardsReq, expected_bytes), 24);
        assert_eq!(offset_of!(HmLoadShardsReq, text_role), 48);
        assert_eq!(offset_of!(HmLoadShardsReq, gguf_paths), 64);
        assert_eq!(offset_of!(HmLoadShardsReq, gguf_count), 72);
    }

    fn gguf_config(shards: Vec<&str>) -> LiveRuntimeConfig {
        LiveRuntimeConfig {
            lib_path: String::new(),
            index_path: String::new(),
            tokenizer_path: String::new(),
            text_shard: String::new(),
            mtp_shard: None,
            vision_shard: None,
            kv_pool_bytes: 0,
            hot_cache_bytes: 0,
            load_queue_depth: 0,
            verify_shards: false,
            spec_enabled: false,
            mixed_batch: false,
            max_batch_seqs: 0,
            latency_budget: LatencyBudget::default(),
            solo_prefill_chunk: 0,
            session_max_parked: 0,
            session_ttl: Duration::from_secs(1),
            fabric: LiveFabricConfig {
                node_id: 0,
                qps_per_peer: 1,
                timeout_ms: 1,
                key_path: String::new(),
                links: Vec::new(),
                engram_layer1_path: None,
                engram_layer14_path: None,
                engram_token_map_path: None,
                engram_hot_bytes: 0,
            },
            gguf_shards: shards.into_iter().map(str::to_owned).collect(),
        }
    }

    fn assert_gguf_config_contract(valid: &[&str]) {
        assert!(valid.len() >= 2);
        assert!(validate_gguf_config(&gguf_config(valid.to_vec())).is_ok());
        let too_few = valid[..valid.len() - 1].to_vec();
        let err = validate_gguf_config(&gguf_config(too_few)).expect_err("too few shards");
        assert!(
            err.contains(&format!("exactly {} paths", valid.len())),
            "{err}"
        );
        let mut too_many = valid.to_vec();
        too_many.push("/extra");
        assert!(validate_gguf_config(&gguf_config(too_many)).is_err());
        for bad in ["", " "] {
            let mut shards = valid.to_vec();
            shards[1] = bad;
            assert!(validate_gguf_config(&gguf_config(shards)).is_err());
        }
        let mut duplicate = valid.to_vec();
        duplicate[1] = valid[0];
        assert!(validate_gguf_config(&gguf_config(duplicate)).is_err());
        let mut mixed = gguf_config(valid.to_vec());
        mixed.index_path = "/idx".to_owned();
        assert!(validate_gguf_config(&mixed).is_err());
        let mut mixed = gguf_config(valid.to_vec());
        mixed.text_shard = "/text".to_owned();
        assert!(validate_gguf_config(&mixed).is_err());
        let mut mixed = gguf_config(valid.to_vec());
        mixed.mtp_shard = Some("/mtp".to_owned());
        assert!(validate_gguf_config(&mixed).is_err());
        let mut mixed = gguf_config(valid.to_vec());
        mixed.vision_shard = Some("/vision".to_owned());
        assert!(validate_gguf_config(&mixed).is_err());
        let mut mixed = gguf_config(valid.to_vec());
        mixed.tokenizer_path = "/tokenizer.json".to_owned();
        assert!(validate_gguf_config(&mixed).is_err());
        let mut mixed = gguf_config(valid.to_vec());
        mixed.spec_enabled = true;
        assert!(validate_gguf_config(&mixed).is_err());
    }

    #[test]
    #[cfg(not(feature = "nemo-nano"))]
    fn gguf_shards_require_six_nonempty_distinct_and_no_legacy_mix() {
        assert_eq!(GGUF_SHARD_COUNT, 6);
        let valid = ["/a/0", "/a/1", "/a/2", "/a/3", "/a/4", "/a/5"];
        assert_gguf_config_contract(&valid);
        assert!(validate_gguf_config(&gguf_config(vec!["/a/0", "/a/1"])).is_err());
    }

    #[test]
    #[cfg(feature = "nemo-nano")]
    fn gguf_shards_require_two_nonempty_distinct_and_no_legacy_mix() {
        assert_eq!(GGUF_SHARD_COUNT, 2);
        let valid = ["/a/0", "/a/1"];
        assert_gguf_config_contract(&valid);
        let mut config = gguf_config(valid.to_vec());
        config.max_batch_seqs = 3;
        assert!(validate_gguf_config(&config).is_ok());
        config.max_batch_seqs = 4;
        assert!(validate_gguf_config(&config).is_err());
        assert!(
            validate_gguf_config(&gguf_config(vec![
                "/a/0", "/a/1", "/a/2", "/a/3", "/a/4", "/a/5"
            ]))
            .is_err()
        );
    }

    #[test]
    fn scoped_vision_and_scope_purge_hooks_preserve_tenant_isolation() {
        struct MockState {
            scoped_calls: Vec<(u32, u64, u32)>,
            unscoped_calls: Vec<u32>,
            purged_scopes: Vec<u64>,
        }

        unsafe extern "C" fn mock_step(
            _ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            user_data: *mut c_void,
        ) -> c_int {
            let batch = unsafe { &*batch };
            for (idx, slot) in batch.slots[..batch.n_slots as usize].iter().enumerate() {
                if slot.kind == HM_STEP_KIND_CANCEL {
                    continue;
                }
                let ev = HmTokenEvent {
                    seq_id: slot.seq_id,
                    token_id: 7,
                    index: 0,
                    flags: HM_TOKEN_FLAG_FINAL,
                    step_id: batch.step_id,
                    text: std::ptr::null(),
                    text_len: 0,
                    slot_index: idx as u32,
                };
                let _ = unsafe { cb(user_data, &ev) };
            }
            0
        }

        unsafe extern "C" fn mock_set_images_unscoped(
            ctx: *mut c_void,
            seq_id: u32,
            _images: *const HmRuntimeImage,
            _n_images: u32,
        ) -> c_int {
            let state = unsafe { &mut *(ctx as *mut MockState) };
            state.unscoped_calls.push(seq_id);
            0
        }

        unsafe extern "C" fn mock_set_images_scoped(
            ctx: *mut c_void,
            seq_id: u32,
            scope_hash: u64,
            _images: *const HmRuntimeImage,
            n_images: u32,
        ) -> c_int {
            let state = unsafe { &mut *(ctx as *mut MockState) };
            state.scoped_calls.push((seq_id, scope_hash, n_images));
            0
        }

        unsafe extern "C" fn mock_purge_scope(ctx: *mut c_void, scope_hash: u64) -> c_int {
            let state = unsafe { &mut *(ctx as *mut MockState) };
            state.purged_scopes.push(scope_hash);
            0
        }

        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }

        let mut state = Box::new(MockState {
            scoped_calls: Vec::new(),
            unscoped_calls: Vec::new(),
            purged_scopes: Vec::new(),
        });
        let ctx_ptr = (&mut *state as *mut MockState).cast::<c_void>();
        let backend = unsafe { FfiBackend::new(ctx_ptr, mock_step) }
            .with_extensions(FfiExtensions {
                set_seq_images: Some(mock_set_images_unscoped),
                ..FfiExtensions::default()
            })
            .with_set_seq_images_scoped(mock_set_images_scoped)
            .with_purge_scope(mock_purge_scope);

        let ticket = DispatchTicket {
            _private: (),
            gate: None,
        };
        let image = ImageRecord {
            digest: [9u8; 32],
            media_type: "image/png".to_owned(),
            data: vec![1, 2, 3, 4],
            detail: None,
        };
        let req_a = BatchRequest {
            user_id: 11,
            scope_hash: 0xAAAA_1111_2222_3333,
            model: "test".to_owned(),
            model_id: 1,
            tokenizer_hash: [0u8; 32],
            input_tokens: vec![10, 20, 30],
            max_tokens: 4,
            sampling: SamplingParams::default(),
            armor_enabled: false,
            prefix: None,
            seed: None,
            cancel: Arc::new(AtomicBool::new(false)),
            prefill_chunk: 64,
            images: vec![image.clone()],
            session: None,
            template: None,
            prefix_boundaries: Vec::new(),
            system_tools_page: None,
        };
        let mut req_b = req_a.clone();
        req_b.user_id = 22;
        req_b.scope_hash = 0xBBBB_4444_5555_6666;
        req_b.cancel = Arc::new(AtomicBool::new(false));

        backend
            .submit_batch(&ticket, &req_a, &NoopSink)
            .expect("user A vision request succeeds");
        backend
            .submit_batch(&ticket, &req_b, &NoopSink)
            .expect("user B vision request succeeds");
        let _ = backend.purge_sessions(11);
        drop(backend);

        assert!(
            state.unscoped_calls.is_empty(),
            "legacy unscoped hook must not be called when scoped hook is present"
        );
        assert_eq!(state.scoped_calls.len(), 2);
        assert_eq!(state.scoped_calls[0].1, 0xAAAA_1111_2222_3333);
        assert_eq!(state.scoped_calls[1].1, 0xBBBB_4444_5555_6666);
        assert_eq!(state.purged_scopes, vec![0xAAAA_1111_2222_3333]);
    }

    #[test]
    fn hip_error_status_immediately_marks_backend_broken() {
        unsafe extern "C" fn mock_hip_fail(
            _ctx: *mut c_void,
            _batch: *const HmStepBatch,
            _cb: HmTokenCb,
            _cb_ctx: *mut c_void,
        ) -> c_int {
            2 // HM_ENGINE_E_HIP
        }

        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }

        let backend = unsafe { FfiBackend::new(std::ptr::null_mut(), mock_hip_fail) };
        assert!(backend.is_available());
        let ticket = DispatchTicket {
            _private: (),
            gate: None,
        };
        let req = BatchRequest {
            user_id: 1,
            scope_hash: 1,
            model: "test".to_owned(),
            model_id: 1,
            tokenizer_hash: [0u8; 32],
            input_tokens: vec![1, 2, 3],
            max_tokens: 4,
            sampling: SamplingParams::default(),
            armor_enabled: false,
            prefix: None,
            seed: None,
            cancel: Arc::new(AtomicBool::new(false)),
            prefill_chunk: 64,
            images: Vec::new(),
            session: None,
            template: None,
            prefix_boundaries: Vec::new(),
            system_tools_page: None,
        };
        let err = backend
            .submit_batch(&ticket, &req, &NoopSink)
            .expect_err("HM_ENGINE_E_HIP must reject the request");
        assert!(matches!(err, BackendError::Rejected(_)));
        assert!(
            !backend.is_available(),
            "HM_ENGINE_E_HIP must immediately mark the backend unavailable (fatal)"
        );
    }

    #[test]
    fn engine_health_failure_marks_idle_backend_broken() {
        unsafe extern "C" fn mock_ok(
            _ctx: *mut c_void,
            _batch: *const HmStepBatch,
            _cb: HmTokenCb,
            _cb_ctx: *mut c_void,
        ) -> c_int {
            0
        }
        unsafe extern "C" fn mock_health(ctx: *const c_void) -> c_int {
            let healthy = unsafe { &*(ctx as *const AtomicBool) };
            if healthy.load(Ordering::Acquire) {
                0
            } else {
                HM_ENGINE_E_RDMA
            }
        }

        let healthy = Box::new(AtomicBool::new(true));
        let ctx_ptr = (&*healthy as *const AtomicBool).cast_mut().cast::<c_void>();
        let backend = unsafe { FfiBackend::new(ctx_ptr, mock_ok) }.with_engine_health(mock_health);
        assert!(backend.is_available());
        healthy.store(false, Ordering::Release);
        assert!(
            !backend.is_available(),
            "idle fabric fault from hm_engine_health must flip is_available() false"
        );
    }

    #[test]
    fn status_is_fatal_covers_hip_rdma_nonfinite() {
        assert!(status_is_fatal(HM_ENGINE_E_HIP));
        assert!(status_is_fatal(HM_ENGINE_E_RDMA));
        assert!(status_is_fatal(HM_ENGINE_E_NONFINITE));
        assert!(status_is_fatal(-4));
        assert!(!status_is_fatal(0));
        assert!(!status_is_fatal(1)); // HM_ENGINE_E_INVALID
        assert!(!status_is_fatal(7)); // HM_ENGINE_E_CAPACITY
    }

    #[test]
    fn token_id_sinks_record_producer_first_and_last_timestamps() {
        let sink = StringSink::default();
        assert!(sink.first_emit_at.lock().unwrap().is_none());
        assert!(sink.last_emit_at.lock().unwrap().is_none());
        assert!(sink.emit(42, "", 0, 0));
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(sink.emit(43, "", 1, 0));
        let first = sink.first_emit_at.lock().unwrap().expect("first emit");
        let last = sink.last_emit_at.lock().unwrap().expect("last emit");
        assert!(last >= first + std::time::Duration::from_millis(4));
        std::thread::sleep(std::time::Duration::from_millis(15));
        assert_eq!(
            sink.last_emit_at.lock().unwrap().unwrap(),
            last,
            "post-generation work must not advance last_emit_at"
        );

        let ring = TokenRing::new();
        assert!(ring.first_emit_at().is_none());
        assert!(ring.last_emit_at().is_none());
        assert!(ring.push_slot(TokenSlot {
            seq_id: 1,
            token_id: 100,
            index: 0,
            flags: 0,
        }));
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(ring.push_slot(TokenSlot {
            seq_id: 1,
            token_id: 101,
            index: 1,
            flags: 0,
        }));
        let r_first = ring.first_emit_at().expect("ring first");
        let r_last = ring.last_emit_at().expect("ring last");
        assert!(r_last >= r_first + std::time::Duration::from_millis(4));
        std::thread::sleep(std::time::Duration::from_millis(15));
        assert_eq!(
            ring.last_emit_at().unwrap(),
            r_last,
            "consumer drain lag or Armor latency must not shift ring last_emit_at"
        );
    }

    #[test]
    fn purge_sessions_distinguishes_ack_from_scope_error_and_fires_cancels() {
        struct PurgeState {
            purge_status: c_int,
            cancel_status: c_int,
            purging: bool,
            purged_scopes: Vec<u64>,
            cancels: Vec<u32>,
            cancels_after_purge: Vec<u32>,
        }

        unsafe extern "C" fn mock_step(
            ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            user_data: *mut c_void,
        ) -> c_int {
            let state = unsafe { &mut *(ctx as *mut PurgeState) };
            let batch = unsafe { &*batch };
            for (idx, slot) in batch.slots[..batch.n_slots as usize].iter().enumerate() {
                if slot.kind == HM_STEP_KIND_CANCEL {
                    state.cancels.push(slot.seq_id);
                    if state.purging {
                        state.cancels_after_purge.push(slot.seq_id);
                    }
                    if state.cancel_status != 0 {
                        return state.cancel_status;
                    }
                    continue;
                }
                let ev = HmTokenEvent {
                    seq_id: slot.seq_id,
                    token_id: 7,
                    index: 0,
                    flags: HM_TOKEN_FLAG_FINAL,
                    step_id: batch.step_id,
                    text: std::ptr::null(),
                    text_len: 0,
                    slot_index: idx as u32,
                };
                let _ = unsafe { cb(user_data, &ev) };
            }
            0
        }

        unsafe extern "C" fn mock_purge_scope(ctx: *mut c_void, scope_hash: u64) -> c_int {
            let state = unsafe { &mut *(ctx as *mut PurgeState) };
            state.purging = true;
            state.purged_scopes.push(scope_hash);
            state.purge_status
        }

        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }

        let make_request = |user_id: u32, scope_hash: u64, park: bool| BatchRequest {
            user_id,
            scope_hash,
            model: "test".to_owned(),
            model_id: 1,
            tokenizer_hash: [0u8; 32],
            input_tokens: vec![10, 20, 30],
            max_tokens: 4,
            sampling: SamplingParams::default(),
            armor_enabled: false,
            prefix: None,
            seed: None,
            cancel: Arc::new(AtomicBool::new(false)),
            prefill_chunk: 64,
            images: Vec::new(),
            session: park.then(|| SessionRequest {
                key: SessionKey::new(user_id, 1, [0; 32], [3; 16]),
                park_on_finish: true,
            }),
            template: None,
            prefix_boundaries: Vec::new(),
            system_tools_page: None,
        };
        let ticket = DispatchTicket {
            _private: (),
            gate: None,
        };

        let mut ok_state = Box::new(PurgeState {
            purge_status: 0,
            cancel_status: 0,
            purging: false,
            purged_scopes: Vec::new(),
            cancels: Vec::new(),
            cancels_after_purge: Vec::new(),
        });
        let ok_ctx = (&mut *ok_state as *mut PurgeState).cast::<c_void>();
        let ok_backend =
            unsafe { FfiBackend::new(ok_ctx, mock_step) }.with_purge_scope(mock_purge_scope);
        ok_backend
            .submit_batch(&ticket, &make_request(11, 0xAAAA, false), &NoopSink)
            .expect("prefill");
        assert_eq!(ok_backend.try_purge_sessions(11, 0xAAAA).expect("ack"), 0);
        assert!(ok_backend.is_available());
        drop(ok_backend);
        assert_eq!(ok_state.purged_scopes, vec![0xAAAA]);
        assert_eq!(
            ok_state.cancels,
            vec![1],
            "nonparked success requires exactly one completion cleanup cancel"
        );
        assert!(
            ok_state.cancels_after_purge.is_empty(),
            "successful purge now adds zero cancels"
        );

        let mut err_state = Box::new(PurgeState {
            // kernels/include/halomesh_engine.h: HM_ENGINE_E_LOAD = 5;
            // engine.cpp purge_rank returns it when scrub/prefix/snapshot fails.
            purge_status: 5,
            cancel_status: 0,
            purging: false,
            purged_scopes: Vec::new(),
            cancels: Vec::new(),
            cancels_after_purge: Vec::new(),
        });
        let err_ctx = (&mut *err_state as *mut PurgeState).cast::<c_void>();
        let err_backend =
            unsafe { FfiBackend::new(err_ctx, mock_step) }.with_purge_scope(mock_purge_scope);
        err_backend
            .submit_batch(&ticket, &make_request(22, 0xBBBB, true), &NoopSink)
            .expect("parked prefill");
        let err = err_backend
            .try_purge_sessions(22, 0xBBBB)
            .expect_err("scope failure must not ack success");
        assert!(matches!(err, BackendError::Rejected(_)));
        assert!(
            !err_backend.is_available(),
            "failed scope purge must mark the backend unavailable"
        );
        assert_eq!(
            err_backend.purge_sessions(22),
            0,
            "legacy count remains zero on failure; checked API carries the error"
        );
        drop(err_backend);
        assert_eq!(err_state.purged_scopes, vec![0xBBBB]);
        assert_eq!(
            err_state.cancels,
            vec![1],
            "parked failure emits one purge-cleanup cancel"
        );
        assert!(
            err_state.cancels_after_purge.is_empty(),
            "parked cancel must complete before native scope purge"
        );

        let mut cold_state = Box::new(PurgeState {
            purge_status: 4, // HM_ENGINE_E_RDMA
            cancel_status: 0,
            purging: false,
            purged_scopes: Vec::new(),
            cancels: Vec::new(),
            cancels_after_purge: Vec::new(),
        });
        let cold_ctx = (&mut *cold_state as *mut PurgeState).cast::<c_void>();
        let cold_backend =
            unsafe { FfiBackend::new(cold_ctx, mock_step) }.with_purge_scope(mock_purge_scope);
        let cold_err = cold_backend
            .try_purge_sessions(55, 0xEEEE)
            .expect_err("cold worker purge failure must not ack Ok(0)");
        assert!(matches!(cold_err, BackendError::Rejected(_)));
        assert!(!cold_backend.is_available());
        drop(cold_backend);
        assert_eq!(
            cold_state.purged_scopes,
            vec![0xEEEE],
            "cold revoke must start worker and purge canonical scope"
        );

        let mut cancel_state = Box::new(PurgeState {
            purge_status: 0,
            cancel_status: 5, // non-fatal step status still fails the purge ack
            purging: false,
            purged_scopes: Vec::new(),
            cancels: Vec::new(),
            cancels_after_purge: Vec::new(),
        });
        let cancel_ctx = (&mut *cancel_state as *mut PurgeState).cast::<c_void>();
        let cancel_backend =
            unsafe { FfiBackend::new(cancel_ctx, mock_step) }.with_purge_scope(mock_purge_scope);
        cancel_backend
            .submit_batch(&ticket, &make_request(33, 0xDDDD, true), &NoopSink)
            .expect("parked prefill");
        let cancel_err = cancel_backend
            .try_purge_sessions(33, 0)
            .expect_err("parked-cancel failure must fail the purge ack");
        assert!(
            matches!(&cancel_err, BackendError::Rejected(msg) if msg.contains("cancel step failed")),
            "unexpected cancel error: {cancel_err:?}"
        );
        assert!(
            !cancel_backend.is_available(),
            "parked-cancel failure must fail closed"
        );
        drop(cancel_backend);
        assert!(
            cancel_state.purged_scopes.is_empty(),
            "native purge must wait for successful cancel step"
        );
        assert_eq!(cancel_state.cancels, vec![1]);
    }

    #[test]
    fn purge_sessions_missing_callback_zero_scope_and_legacy_stub() {
        struct StubState {
            cancels: Vec<u32>,
        }

        unsafe extern "C" fn mock_step(
            ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            user_data: *mut c_void,
        ) -> c_int {
            let state = unsafe { &mut *(ctx as *mut StubState) };
            let batch = unsafe { &*batch };
            for (idx, slot) in batch.slots[..batch.n_slots as usize].iter().enumerate() {
                if slot.kind == HM_STEP_KIND_CANCEL {
                    state.cancels.push(slot.seq_id);
                    continue;
                }
                let ev = HmTokenEvent {
                    seq_id: slot.seq_id,
                    token_id: 7,
                    index: 0,
                    flags: HM_TOKEN_FLAG_FINAL,
                    step_id: batch.step_id,
                    text: std::ptr::null(),
                    text_len: 0,
                    slot_index: idx as u32,
                };
                let _ = unsafe { cb(user_data, &ev) };
            }
            0
        }

        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }

        let make_request = |user_id: u32, scope_hash: u64| BatchRequest {
            user_id,
            scope_hash,
            model: "test".to_owned(),
            model_id: 1,
            tokenizer_hash: [0u8; 32],
            input_tokens: vec![10, 20, 30],
            max_tokens: 4,
            sampling: SamplingParams::default(),
            armor_enabled: false,
            prefix: None,
            seed: None,
            cancel: Arc::new(AtomicBool::new(false)),
            prefill_chunk: 64,
            images: Vec::new(),
            session: None,
            template: None,
            prefix_boundaries: Vec::new(),
            system_tools_page: None,
        };
        let ticket = DispatchTicket {
            _private: (),
            gate: None,
        };
        let mut state = Box::new(StubState {
            cancels: Vec::new(),
        });
        let ctx = (&mut *state as *mut StubState).cast::<c_void>();
        // Live worker but no purge callback configured.
        let backend = unsafe { FfiBackend::new(ctx, mock_step) };

        // 1. Live request with a non-zero scope: missing callback is a negative ack.
        backend
            .submit_batch(&ticket, &make_request(44, 0xCCCC), &NoopSink)
            .expect("prefill");
        let err = backend
            .try_purge_sessions(44, 0)
            .expect_err("live scope without purge callback must not ack success");
        assert!(
            matches!(&err, BackendError::Rejected(msg) if msg.contains("hm_engine_revoke_scope")),
            "unexpected missing-callback error: {err:?}"
        );
        assert!(
            backend.try_purge_sessions(44, 0).is_err(),
            "retained user scope must still fail a canonical-0 retry"
        );
        assert!(
            !backend.is_available(),
            "missing purge callback must fail closed"
        );
        assert_eq!(
            backend.purge_sessions(44),
            0,
            "legacy count still surfaces checked error via 0 removed"
        );

        // 2. Separate healthy worker with no registered scope: nothing to purge.
        let mut zero_state = Box::new(StubState {
            cancels: Vec::new(),
        });
        let zero_ctx = (&mut *zero_state as *mut StubState).cast::<c_void>();
        let zero_backend = unsafe { FfiBackend::new(zero_ctx, mock_step) };
        zero_backend
            .submit_batch(&ticket, &make_request(33, 0), &NoopSink)
            .expect("scope-zero prefill");
        assert_eq!(zero_backend.try_purge_sessions(33, 0), Ok(0));
        drop(zero_backend);
        drop(backend);
        assert!(!state.cancels.is_empty());
        assert!(!zero_state.cancels.is_empty());

        // 3. Cold legacy Ffi canonical-0: no worker spawn, Ok(0).
        let fresh = unsafe { FfiBackend::new(std::ptr::null_mut(), mock_step) };
        assert_eq!(fresh.try_purge_sessions(7, 0), Ok(0));
        assert_eq!(fresh.purge_sessions(7), 0);
        assert!(
            fresh.worker.lock().expect("worker").is_none(),
            "cold canonical-0 legacy purge must not spawn worker"
        );

        // 4. Legacy Backend implementation using only purge_sessions count:
        // default checked method wraps the old count unchanged.
        struct LegacyNonLiveStub;
        impl Backend for LegacyNonLiveStub {
            fn submit_batch(
                &self,
                _ticket: &DispatchTicket,
                _request: &BatchRequest,
                _sink: &dyn TokenSink,
            ) -> Result<BatchResult, BackendError> {
                Err(BackendError::Unavailable)
            }

            fn purge_sessions(&self, _user_id: u32) -> usize {
                3
            }
        }
        assert_eq!(LegacyNonLiveStub.try_purge_sessions(9, 0x9999), Ok(3));
        assert_eq!(
            UnavailableBackend.try_purge_sessions(9, 0x9999),
            Err(BackendError::Unavailable)
        );
    }

    #[test]
    fn nemo_revoke_waits_for_peer_cleanup_before_all_rank_revoke() {
        use std::sync::mpsc::{Receiver, Sender, channel};
        struct State {
            seen: Sender<u32>,
            resume: Receiver<()>,
            live: [HashSet<u32>; 3],
            events: Vec<String>,
            indices: HashMap<u32, u32>,
        }
        unsafe extern "C" fn step(
            ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            data: *mut c_void,
        ) -> c_int {
            let state = unsafe { &mut *ctx.cast::<State>() };
            let batch = unsafe { &*batch };
            for (slot_index, slot) in batch.slots[..batch.n_slots as usize].iter().enumerate() {
                let id = slot.seq_id;
                if slot.kind == HM_STEP_KIND_CANCEL {
                    for rank in &mut state.live {
                        rank.remove(&id);
                    }
                    state.events.push(format!("cancel:{id}"));
                    continue;
                }
                for rank in &mut state.live {
                    rank.insert(id);
                }
                let index = state.indices.entry(id).or_default();
                if *index == 0
                    && id <= 2
                    && (state.seen.send(id).is_err()
                        || state.resume.recv_timeout(Duration::from_secs(5)).is_err())
                {
                    return -1;
                }
                let flags = if id > 1 && *index > 0 {
                    state.events.push(format!("final:{id}"));
                    HM_TOKEN_FLAG_FINAL
                } else {
                    0
                };
                let event = HmTokenEvent {
                    seq_id: id,
                    token_id: 7,
                    index: *index,
                    flags,
                    step_id: batch.step_id,
                    text: std::ptr::null(),
                    text_len: 0,
                    slot_index: slot_index as u32,
                };
                *index += 1;
                let _ = unsafe { cb(data, &event) };
            }
            0
        }
        unsafe extern "C" fn revoke(ctx: *mut c_void, scope: u64) -> c_int {
            let state = unsafe { &mut *ctx.cast::<State>() };
            state.events.push(format!("revoke:{scope}"));
            if state.live.iter().any(|rank| !rank.is_empty()) {
                -1
            } else {
                0
            }
        }
        for expired in [false, true] {
            let (seen, entered) = channel();
            let (release, resume) = channel();
            let mut state = Box::new(State {
                seen,
                resume,
                live: Default::default(),
                events: Vec::new(),
                indices: HashMap::new(),
            });
            let backend = Arc::new(
                unsafe { FfiBackend::new((&mut *state as *mut State).cast(), step) }
                    .with_model_arch(ModelArch::NemoChonk)
                    .with_max_batch_seqs(2)
                    .with_revoke_scope(revoke),
            );
            let submit = |user_id| {
                let request = BatchRequest {
                    user_id,
                    scope_hash: u64::from(user_id),
                    model: "nemo".into(),
                    model_id: 1,
                    tokenizer_hash: [0; 32],
                    input_tokens: vec![10, 20, 30],
                    max_tokens: 16,
                    sampling: SamplingParams::default(),
                    armor_enabled: false,
                    prefix: None,
                    seed: None,
                    cancel: Arc::new(AtomicBool::new(false)),
                    prefill_chunk: 64,
                    images: Vec::new(),
                    session: None,
                    template: None,
                    prefix_boundaries: Vec::new(),
                    system_tools_page: None,
                };
                let (tx, rx) = channel();
                backend
                    .clone()
                    .submit_async(
                        DispatchTicket {
                            _private: (),
                            gate: None,
                        },
                        Arc::new(request),
                        Arc::new(StringSink::default()),
                        None,
                        Box::new(move |out| {
                            let _ = tx.send(out.result);
                        }),
                    )
                    .expect("submit");
                rx
            };
            let limit = Duration::from_secs(5);
            let a = submit(70);
            assert_eq!(entered.recv_timeout(limit).unwrap(), 1);
            let b = submit(71);
            release.send(()).unwrap();
            assert_eq!(entered.recv_timeout(limit).unwrap(), 2);
            let (ack, answer) = channel();
            assert!(
                backend
                    .queue
                    .push_control(QueueControl::PurgeUser {
                        user_id: 70,
                        canonical_scope: 70,
                        strict: true,
                        drain_until: if expired {
                            Instant::now()
                        } else {
                            Instant::now() + limit
                        },
                        token: 1,
                        ack,
                    })
                    .is_ok()
            );
            release.send(()).unwrap();
            assert!(matches!(
                a.recv_timeout(limit).unwrap(),
                Err(BackendError::Cancelled)
            ));
            let result = answer.recv_timeout(limit).unwrap();
            assert!(b.recv_timeout(limit).unwrap().is_ok());
            if expired {
                assert_eq!(result, Err((1, BackendError::Capacity)));
                assert!(backend.queue.is_blocked(70));
                assert!(backend.is_available());
                assert_eq!(backend.try_purge_sessions_for(70, 70, 2), Ok(0));
            } else {
                assert_eq!(result, Ok(1));
            }
            assert!(!backend.queue.is_blocked(70));
            assert!(backend.is_available());
            assert!(submit(71).recv_timeout(limit).unwrap().is_ok());
            drop(backend);
            assert!(state.live.iter().all(HashSet::is_empty));
            assert_eq!(
                state.events,
                [
                    "cancel:1",
                    "final:2",
                    "cancel:2",
                    "revoke:70",
                    "final:3",
                    "cancel:3"
                ]
            );
        }
    }

    #[test]
    fn purge_cancels_active_and_queued_before_native_scope() {
        struct Gate {
            entered: Mutex<bool>,
            entered_cv: Condvar,
            release: Mutex<bool>,
            release_cv: Condvar,
        }
        struct State {
            gate: Arc<Gate>,
            events: Vec<String>,
            waited: bool,
        }
        unsafe extern "C" fn mock_step(
            ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            user_data: *mut c_void,
        ) -> c_int {
            let state = unsafe { &mut *(ctx as *mut State) };
            let batch = unsafe { &*batch };
            let mut noncancel = false;
            for slot in &batch.slots[..batch.n_slots as usize] {
                if slot.kind == HM_STEP_KIND_CANCEL {
                    state.events.push(format!("cancel:{}", slot.seq_id));
                } else {
                    noncancel = true;
                    state.events.push(format!("step:{}", slot.seq_id));
                }
            }
            if noncancel && !state.waited {
                state.waited = true;
                *state.gate.entered.lock().expect("entered") = true;
                state.gate.entered_cv.notify_all();
                let mut release = state.gate.release.lock().expect("release");
                while !*release {
                    release = state.gate.release_cv.wait(release).expect("wait");
                }
            }
            for (idx, slot) in batch.slots[..batch.n_slots as usize].iter().enumerate() {
                if slot.kind == HM_STEP_KIND_CANCEL {
                    continue;
                }
                let ev = HmTokenEvent {
                    seq_id: slot.seq_id,
                    token_id: 7,
                    index: 0,
                    flags: HM_TOKEN_FLAG_FINAL,
                    step_id: batch.step_id,
                    text: std::ptr::null(),
                    text_len: 0,
                    slot_index: idx as u32,
                };
                let _ = unsafe { cb(user_data, &ev) };
            }
            0
        }
        unsafe extern "C" fn mock_purge_scope(ctx: *mut c_void, scope_hash: u64) -> c_int {
            let state = unsafe { &mut *(ctx as *mut State) };
            state.events.push(format!("purge:{scope_hash:x}"));
            0
        }
        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }
        let make_request = |user_id: u32, scope_hash: u64| BatchRequest {
            user_id,
            scope_hash,
            model: "test".to_owned(),
            model_id: 1,
            tokenizer_hash: [0u8; 32],
            input_tokens: vec![10, 20, 30],
            max_tokens: 4,
            sampling: SamplingParams::default(),
            armor_enabled: false,
            prefix: None,
            seed: None,
            cancel: Arc::new(AtomicBool::new(false)),
            prefill_chunk: 64,
            images: Vec::new(),
            session: None,
            template: None,
            prefix_boundaries: Vec::new(),
            system_tools_page: None,
        };
        let gate = Arc::new(Gate {
            entered: Mutex::new(false),
            entered_cv: Condvar::new(),
            release: Mutex::new(false),
            release_cv: Condvar::new(),
        });
        let mut state = Box::new(State {
            gate: gate.clone(),
            events: Vec::new(),
            waited: false,
        });
        let ctx = (&mut *state as *mut State).cast::<c_void>();
        let backend =
            Arc::new(unsafe { FfiBackend::new(ctx, mock_step) }.with_purge_scope(mock_purge_scope));
        let ticket = DispatchTicket {
            _private: (),
            gate: None,
        };
        let (tx1, rx1) = std::sync::mpsc::channel();
        backend
            .clone()
            .submit_async(
                ticket.clone(),
                Arc::new(make_request(70, 0x1111)),
                Arc::new(NoopSink),
                None,
                Box::new(move |out| {
                    let _ = tx1.send(out.result);
                }),
            )
            .expect("job1");
        {
            let mut entered = gate.entered.lock().expect("entered");
            let deadline = Instant::now() + Duration::from_secs(5);
            while !*entered {
                let rem = deadline.saturating_duration_since(Instant::now());
                assert!(!rem.is_zero(), "first step must start");
                let (guard, timeout) = gate
                    .entered_cv
                    .wait_timeout(entered, rem)
                    .expect("entered wait");
                entered = guard;
                assert!(
                    !timeout.timed_out() || *entered,
                    "first step must start before timeout"
                );
            }
        }
        let (tx2, rx2) = std::sync::mpsc::channel();
        backend
            .clone()
            .submit_async(
                ticket,
                Arc::new(make_request(70, 0x2222)),
                Arc::new(NoopSink),
                None,
                Box::new(move |out| {
                    let _ = tx2.send(out.result);
                }),
            )
            .expect("queued job2");
        let purge_backend = backend.clone();
        let purge_thread = std::thread::spawn(move || purge_backend.try_purge_sessions(70, 0x3333));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !backend.queue.is_blocked(70) {
            assert!(
                Instant::now() < deadline,
                "purge control must be enqueued while step blocks"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        *gate.release.lock().expect("release") = true;
        gate.release_cv.notify_all();
        let purge_result = purge_thread.join().expect("purge join");
        assert_eq!(purge_result, Ok(2), "active + queued both removed");
        assert!(matches!(
            rx1.recv_timeout(Duration::from_secs(5))
                .expect("job1 result"),
            Err(BackendError::Cancelled)
        ));
        assert!(matches!(
            rx2.recv_timeout(Duration::from_secs(5))
                .expect("job2 result"),
            Err(BackendError::Cancelled)
        ));
        drop(backend);
        assert_eq!(state.events[0], "step:1");
        assert!(!state.events.iter().any(|e| e == "step:2"));
        let cancel_idx = state
            .events
            .iter()
            .position(|e| e == "cancel:1")
            .expect("active seq cancel step");
        let purge_idx = state
            .events
            .iter()
            .position(|e| e.starts_with("purge:"))
            .expect("native purge");
        assert!(cancel_idx < purge_idx, "cancel must precede native purge");
        let purged: HashSet<u64> = state
            .events
            .iter()
            .filter_map(|e| e.strip_prefix("purge:"))
            .filter_map(|hex| u64::from_str_radix(hex, 16).ok())
            .collect();
        assert_eq!(purged, HashSet::from([0x1111, 0x2222, 0x3333]));
    }

    #[test]
    fn purge_covers_all_scopes_without_64_cap() {
        struct ScopesState {
            purged: Vec<u64>,
        }
        unsafe extern "C" fn mock_step(
            _ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            user_data: *mut c_void,
        ) -> c_int {
            let batch = unsafe { &*batch };
            for (idx, slot) in batch.slots[..batch.n_slots as usize].iter().enumerate() {
                if slot.kind == HM_STEP_KIND_CANCEL {
                    continue;
                }
                let ev = HmTokenEvent {
                    seq_id: slot.seq_id,
                    token_id: 7,
                    index: 0,
                    flags: HM_TOKEN_FLAG_FINAL,
                    step_id: batch.step_id,
                    text: std::ptr::null(),
                    text_len: 0,
                    slot_index: idx as u32,
                };
                let _ = unsafe { cb(user_data, &ev) };
            }
            0
        }
        unsafe extern "C" fn mock_purge(ctx: *mut c_void, scope_hash: u64) -> c_int {
            let state = unsafe { &mut *(ctx as *mut ScopesState) };
            state.purged.push(scope_hash);
            0
        }
        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }
        let make_request = |scope_hash: u64| BatchRequest {
            user_id: 71,
            scope_hash,
            model: "test".to_owned(),
            model_id: 1,
            tokenizer_hash: [0u8; 32],
            input_tokens: vec![10, 20, 30],
            max_tokens: 4,
            sampling: SamplingParams::default(),
            armor_enabled: false,
            prefix: None,
            seed: None,
            cancel: Arc::new(AtomicBool::new(false)),
            prefill_chunk: 64,
            images: Vec::new(),
            session: None,
            template: None,
            prefix_boundaries: Vec::new(),
            system_tools_page: None,
        };
        let mut state = Box::new(ScopesState { purged: Vec::new() });
        let ctx = (&mut *state as *mut ScopesState).cast::<c_void>();
        let backend = unsafe { FfiBackend::new(ctx, mock_step) }.with_purge_scope(mock_purge);
        let ticket = DispatchTicket {
            _private: (),
            gate: None,
        };
        for scope in 1u64..=65 {
            backend
                .submit_batch(&ticket, &make_request(scope), &NoopSink)
                .expect("prefill");
        }
        assert_eq!(backend.try_purge_sessions(71, 0xF00D).expect("purge"), 0);
        drop(backend);
        let mut got = state.purged.clone();
        got.sort_unstable();
        let mut want: Vec<u64> = (1..=65).collect();
        want.push(0xF00D);
        want.sort_unstable();
        assert_eq!(got, want);
    }

    #[test]
    fn purge_timeout_and_nonzero_status_sweep_fail_closed() {
        struct SweepState {
            status: c_int,
            delay_ms: u64,
            purged: Vec<u64>,
        }
        unsafe extern "C" fn mock_step(
            _ctx: *mut c_void,
            _batch: *const HmStepBatch,
            _cb: HmTokenCb,
            _user_data: *mut c_void,
        ) -> c_int {
            0
        }
        unsafe extern "C" fn mock_purge(ctx: *mut c_void, scope_hash: u64) -> c_int {
            let state = unsafe { &mut *(ctx as *mut SweepState) };
            state.purged.push(scope_hash);
            let delay = state.delay_ms;
            if delay > 0 {
                std::thread::sleep(Duration::from_millis(delay));
            }
            state.status
        }
        let mut timeout_state = Box::new(SweepState {
            status: 0,
            delay_ms: 80,
            purged: Vec::new(),
        });
        let timeout_ctx = (&mut *timeout_state as *mut SweepState).cast::<c_void>();
        let timeout_backend = unsafe { FfiBackend::new(timeout_ctx, mock_step) }
            .with_purge_scope(mock_purge)
            .with_purge_timeout(Duration::from_millis(20));
        assert_eq!(
            timeout_backend.try_purge_sessions(77, 0xABCD),
            Err(BackendError::Unavailable)
        );
        assert!(!timeout_backend.is_available());
        drop(timeout_backend);
        assert_eq!(timeout_state.purged, vec![0xABCD]);

        let statuses: [c_int; 7] = [1, 2, 4, 5, 9, 10, -4];
        for status in statuses {
            let mut state = Box::new(SweepState {
                status,
                delay_ms: 0,
                purged: Vec::new(),
            });
            let ctx = (&mut *state as *mut SweepState).cast::<c_void>();
            let backend = unsafe { FfiBackend::new(ctx, mock_step) }.with_purge_scope(mock_purge);
            let result = backend.try_purge_sessions(78, 0x1234);
            assert!(result.is_err(), "status {status} must not ack Ok");
            assert!(!backend.is_available(), "status {status} must fail closed");
            drop(backend);
            assert_eq!(state.purged, vec![0x1234]);
        }
    }
    #[test]
    fn queue_block_counts_overlap_and_retry_unblocks() {
        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }
        let make_job = |user_id: u32, scope_hash: u64| Job {
            request: Arc::new(BatchRequest {
                user_id,
                scope_hash,
                model: "test".to_owned(),
                model_id: 1,
                tokenizer_hash: [0u8; 32],
                input_tokens: vec![1, 2, 3],
                max_tokens: 4,
                sampling: SamplingParams::default(),
                armor_enabled: false,
                prefix: None,
                seed: None,
                cancel: Arc::new(AtomicBool::new(false)),
                prefill_chunk: 64,
                images: Vec::new(),
                session: None,
                template: None,
                prefix_boundaries: Vec::new(),
                system_tools_page: None,
            }),
            sink: Arc::new(NoopSink),
            lease: None,
            prefix_tokens: 0,
            total: 3,
            gate: None,
            completion: None,
        };
        let q = JobQueue::new();
        let (tx1, _rx1) = std::sync::mpsc::channel();
        let (tx2, _rx2) = std::sync::mpsc::channel();
        let ctrl = |tx, token| QueueControl::PurgeUser {
            user_id: 70,
            canonical_scope: 1,
            strict: true,
            drain_until: Instant::now() + Duration::from_secs(5),
            token,
            ack: tx,
        };
        assert!(q.push_control(ctrl(tx1, 1)).is_ok(), "ctrl1");
        assert!(q.push_control(ctrl(tx2, 2)).is_ok(), "ctrl2");
        assert!(q.is_blocked(70));
        assert!(q.push(make_job(70, 1)).is_err());
        q.finish_purge(70, 1, true);
        assert!(
            q.is_blocked(70),
            "overlap count keeps block after first ack"
        );
        assert!(q.push(make_job(70, 1)).is_err());
        q.finish_purge(70, 2, true);
        assert!(!q.is_blocked(70));
        assert!(q.push(make_job(70, 1)).is_ok(), "both purges done");
        {
            let st = q.lock();
            assert!(!st.ok_gen.contains_key(&70) && !st.fail_gen.contains_key(&70));
            assert!(!st.next_gen.contains_key(&70));
        }

        let (tx3, _rx3) = std::sync::mpsc::channel();
        assert!(q.push_control(ctrl(tx3, 3)).is_ok(), "ctrl3");
        q.finish_purge(70, 3, false);
        assert!(q.is_blocked(70), "failure keeps permanent fence");
        assert!(q.push(make_job(70, 1)).is_err());
        let (tx4, _rx4) = std::sync::mpsc::channel();
        assert!(q.push_control(ctrl(tx4, 4)).is_ok(), "ctrl4");
        q.finish_purge(70, 4, true);
        assert!(!q.is_blocked(70), "successful retry clears permanent fence");
        assert!(q.push(make_job(70, 1)).is_ok(), "retry recovered");
    }

    #[test]
    fn queue_token_priority_out_of_order_and_prune() {
        let make_control = |token: u64| {
            let (tx, _rx) = std::sync::mpsc::channel();
            QueueControl::PurgeUser {
                user_id: 71,
                canonical_scope: 1,
                strict: true,
                drain_until: Instant::now() + Duration::from_secs(5),
                token,
                ack: tx,
            }
        };
        let q = JobQueue::new();
        // Old failure arrives after new success: token priority must stay open.
        assert!(q.push_control(make_control(1)).is_ok());
        assert!(q.push_control(make_control(2)).is_ok());
        q.finish_purge(71, 2, true);
        assert!(q.is_blocked(71), "active count still fences");
        q.finish_purge(71, 1, false);
        assert!(
            !q.is_blocked(71),
            "stale old failure cannot re-block newer success"
        );
        {
            let st = q.lock();
            assert!(!st.blocked_users.contains_key(&71));
            assert!(!st.next_gen.contains_key(&71));
            assert!(!st.ok_gen.contains_key(&71));
            assert!(!st.fail_gen.contains_key(&71));
        }
        // Newer failure wins over older success; superseding retry prunes.
        assert!(q.push_control(make_control(3)).is_ok());
        assert!(q.push_control(make_control(4)).is_ok());
        q.finish_purge(71, 3, true);
        q.finish_purge(71, 4, false);
        assert!(q.is_blocked(71));
        assert_eq!(q.lock().fail_gen.get(&71).copied(), Some(4));
        assert!(q.push_control(make_control(5)).is_ok());
        q.finish_purge(71, 5, true);
        assert!(!q.is_blocked(71));
        assert!(!q.lock().fail_gen.contains_key(&71));
        // Legacy token=0 gets monotonic queue tokens; drain cleans count/maps.
        let q2 = JobQueue::new();
        assert!(q2.push_control(make_control(0)).is_ok());
        let _ = q2.take_all();
        assert!(q2.is_blocked(71), "aborted purge fails closed");
        let q3 = JobQueue::new();
        assert!(q3.push_control(make_control(0)).is_ok());
        let _ = q3.close_and_drain();
        {
            let st = q3.lock();
            assert!(st.closed);
            assert!(
                st.blocked_users.is_empty()
                    && st.next_gen.is_empty()
                    && st.ok_gen.is_empty()
                    && st.fail_gen.is_empty()
            );
        }
    }

    #[test]
    fn queue_gate_rechecks_revoked_key() {
        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }
        let dir = std::env::temp_dir().join(format!(
            "hm-ffi-gate-{}-{}",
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
        let key = keys.add_key(Some(86), false, false).expect("key");
        let auth = keys.verify(&key.raw_key).expect("auth");
        let gate = DispatchGate {
            keys: keys.clone(),
            auth,
        };
        let make_job = |gate: DispatchGate| Job {
            request: Arc::new(BatchRequest {
                user_id: 86,
                scope_hash: 11,
                model: "test".to_owned(),
                model_id: 1,
                tokenizer_hash: [0u8; 32],
                input_tokens: vec![1, 2, 3],
                max_tokens: 4,
                sampling: SamplingParams::default(),
                armor_enabled: false,
                prefix: None,
                seed: None,
                cancel: Arc::new(AtomicBool::new(false)),
                prefill_chunk: 64,
                images: Vec::new(),
                session: None,
                template: None,
                prefix_boundaries: Vec::new(),
                system_tools_page: None,
            }),
            sink: Arc::new(NoopSink),
            lease: None,
            prefix_tokens: 0,
            total: 3,
            gate: Some(gate),
            completion: None,
        };
        let q = JobQueue::new();
        let job = make_job(gate.clone());
        assert!(job.authorized());
        assert!(q.push(job).is_ok(), "valid key queued");
        assert!(q.lock().collecting(3));
        keys.revoke(key.info.id).expect("revoke");
        assert!(!q.lock().collecting(3));
        let queued = q.pop_matching(|_| true).expect("queued job");
        assert!(
            !queued.authorized(),
            "admit recheck rejects revoked queued job"
        );
        assert_eq!(
            q.lock().check_admission(&queued),
            Err(BackendError::KeyRevoked)
        );
        let rejected = make_job(gate);
        assert!(
            matches!(q.push(rejected), Err((_, BackendError::KeyRevoked))),
            "post-revoke push rejected under queue lock as revoked"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn staged_cancel_failure_requeues_orphan_before_purge() {
        struct Gate {
            entered: Mutex<bool>,
            entered_cv: Condvar,
            release: Mutex<bool>,
            release_cv: Condvar,
        }
        struct State {
            gate: Arc<Gate>,
            calls: usize,
            events: Vec<String>,
            live: HashSet<u32>,
            purged: Vec<u64>,
        }
        unsafe extern "C" fn mock_step(
            ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            user_data: *mut c_void,
        ) -> c_int {
            let state = unsafe { &mut *(ctx as *mut State) };
            let batch = unsafe { &*batch };
            let call = state.calls;
            state.calls += 1;
            if call == 0 {
                *state.gate.entered.lock().expect("entered") = true;
                state.gate.entered_cv.notify_all();
                let mut release = state.gate.release.lock().expect("release");
                while !*release {
                    release = state.gate.release_cv.wait(release).expect("wait");
                }
            }
            if call == 2 {
                state.events.push("staged_fail".to_owned());
                return 6; // HM_ENGINE_E_CAPACITY before broadcast/execute
            }
            for slot in &batch.slots[..batch.n_slots as usize] {
                if slot.kind == HM_STEP_KIND_CANCEL {
                    state.events.push(format!("cancel:{}", slot.seq_id));
                    state.live.remove(&slot.seq_id);
                } else {
                    state.events.push(format!("step:{}", slot.seq_id));
                    state.live.insert(slot.seq_id);
                }
            }
            if call == 1 {
                let slot = &batch.slots[0];
                let ev = HmTokenEvent {
                    seq_id: slot.seq_id,
                    token_id: 7,
                    index: 0,
                    flags: HM_TOKEN_FLAG_FINAL,
                    step_id: batch.step_id,
                    text: std::ptr::null(),
                    text_len: 0,
                    slot_index: 0,
                };
                let _ = unsafe { cb(user_data, &ev) };
            }
            0
        }
        unsafe extern "C" fn mock_purge(ctx: *mut c_void, scope_hash: u64) -> c_int {
            let state = unsafe { &mut *(ctx as *mut State) };
            state.purged.push(scope_hash);
            0
        }
        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }
        let make_req = |user_id: u32, scope_hash: u64| BatchRequest {
            user_id,
            scope_hash,
            model: "test".to_owned(),
            model_id: 1,
            tokenizer_hash: [0u8; 32],
            input_tokens: vec![10, 20, 30],
            max_tokens: 4,
            sampling: SamplingParams::default(),
            armor_enabled: false,
            prefix: None,
            seed: None,
            cancel: Arc::new(AtomicBool::new(false)),
            prefill_chunk: 64,
            images: Vec::new(),
            session: None,
            template: None,
            prefix_boundaries: Vec::new(),
            system_tools_page: None,
        };
        let gate = Arc::new(Gate {
            entered: Mutex::new(false),
            entered_cv: Condvar::new(),
            release: Mutex::new(false),
            release_cv: Condvar::new(),
        });
        let mut state = Box::new(State {
            gate: gate.clone(),
            calls: 0,
            events: Vec::new(),
            live: HashSet::new(),
            purged: Vec::new(),
        });
        let ctx = (&mut *state as *mut State).cast::<c_void>();
        let backend =
            Arc::new(unsafe { FfiBackend::new(ctx, mock_step) }.with_purge_scope(mock_purge));
        let ticket = DispatchTicket {
            _private: (),
            gate: None,
        };
        let (tx1, rx1) = std::sync::mpsc::channel();
        backend
            .clone()
            .submit_async(
                ticket.clone(),
                Arc::new(make_req(80, 0xA1)),
                Arc::new(NoopSink),
                None,
                Box::new(move |out| {
                    let _ = tx1.send(out.result);
                }),
            )
            .expect("job1");
        {
            let mut entered = gate.entered.lock().expect("entered");
            while !*entered {
                entered = gate.entered_cv.wait(entered).expect("entered wait");
            }
        }
        let (tx2, rx2) = std::sync::mpsc::channel();
        backend
            .clone()
            .submit_async(
                ticket,
                Arc::new(make_req(81, 0xB2)),
                Arc::new(NoopSink),
                None,
                Box::new(move |out| {
                    let _ = tx2.send(out.result);
                }),
            )
            .expect("job2");
        *gate.release.lock().expect("release") = true;
        gate.release_cv.notify_all();
        let _ = rx2
            .recv_timeout(Duration::from_secs(5))
            .expect("job2 result");
        let _ = rx1
            .recv_timeout(Duration::from_secs(5))
            .expect("job1 result");
        let deadline = Instant::now() + Duration::from_secs(5);
        while !state.events.iter().any(|e| e == "cancel:1") {
            assert!(Instant::now() < deadline, "orphan cancel must run");
            std::thread::sleep(Duration::from_millis(1));
        }
        let result = backend.try_purge_sessions(80, 0xC3);
        assert!(result.is_ok(), "purge after requeued cancel: {result:?}");
        drop(backend);
        assert!(!state.live.contains(&1), "seq1 cancelled before purge");
        assert!(state.purged.contains(&0xC3));
    }

    #[test]
    fn idle_cancel_nonfatal_marks_broken_without_purge_ffi() {
        struct State {
            steps: usize,
            purges: usize,
            cancel_status: c_int,
        }
        unsafe extern "C" fn mock_step(
            ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            user_data: *mut c_void,
        ) -> c_int {
            let state = unsafe { &mut *(ctx as *mut State) };
            state.steps += 1;
            let batch = unsafe { &*batch };
            for slot in &batch.slots[..batch.n_slots as usize] {
                if slot.kind == HM_STEP_KIND_CANCEL {
                    return state.cancel_status;
                }
                let ev = HmTokenEvent {
                    seq_id: slot.seq_id,
                    token_id: 7,
                    index: 0,
                    flags: HM_TOKEN_FLAG_FINAL,
                    step_id: batch.step_id,
                    text: std::ptr::null(),
                    text_len: 0,
                    slot_index: 0,
                };
                let _ = unsafe { cb(user_data, &ev) };
            }
            0
        }
        unsafe extern "C" fn mock_purge(ctx: *mut c_void, _scope_hash: u64) -> c_int {
            let state = unsafe { &mut *(ctx as *mut State) };
            state.purges += 1;
            0
        }
        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }
        let statuses: [c_int; 7] = [1, 2, 4, 5, 9, 10, -4];
        for cancel_status in statuses {
            let mut state = Box::new(State {
                steps: 0,
                purges: 0,
                cancel_status,
            });
            let ctx = (&mut *state as *mut State).cast::<c_void>();
            let backend = unsafe { FfiBackend::new(ctx, mock_step) }.with_purge_scope(mock_purge);
            let ticket = DispatchTicket {
                _private: (),
                gate: None,
            };
            let req = BatchRequest {
                user_id: 82,
                scope_hash: 0xD4,
                model: "test".to_owned(),
                model_id: 1,
                tokenizer_hash: [0u8; 32],
                input_tokens: vec![1, 2, 3],
                max_tokens: 4,
                sampling: SamplingParams::default(),
                armor_enabled: false,
                prefix: None,
                seed: None,
                cancel: Arc::new(AtomicBool::new(false)),
                prefill_chunk: 64,
                images: Vec::new(),
                session: None,
                template: None,
                prefix_boundaries: Vec::new(),
                system_tools_page: None,
            };
            let err = backend
                .submit_batch(&ticket, &req, &NoopSink)
                .expect_err("cancel failure must fail completion");
            assert!(matches!(err, BackendError::Rejected(_)));
            assert!(
                !backend.is_available(),
                "cancel {cancel_status} breaks backend"
            );
            assert!(backend.try_purge_sessions(82, 0xD4).is_err());
            drop(backend);
            assert_eq!(state.purges, 0, "broken backend must not call purge FFI");
            assert!(state.steps >= 2, "cancel step attempted then stopped");
        }
    }

    #[test]
    fn broken_engine_purge_cancels_without_ffi_step() {
        struct Gate {
            entered: Mutex<bool>,
            entered_cv: Condvar,
            release: Mutex<bool>,
            release_cv: Condvar,
        }
        struct State {
            gate: Arc<Gate>,
            steps: usize,
            purges: usize,
            waited: bool,
        }
        unsafe extern "C" fn mock_step(
            ctx: *mut c_void,
            batch: *const HmStepBatch,
            _cb: HmTokenCb,
            _user_data: *mut c_void,
        ) -> c_int {
            let state = unsafe { &mut *(ctx as *mut State) };
            state.steps += 1;
            let _ = unsafe { &*batch };
            if !state.waited {
                state.waited = true;
                *state.gate.entered.lock().expect("entered") = true;
                state.gate.entered_cv.notify_all();
                let mut release = state.gate.release.lock().expect("release");
                while !*release {
                    release = state.gate.release_cv.wait(release).expect("wait");
                }
            }
            0
        }
        unsafe extern "C" fn mock_purge(ctx: *mut c_void, _scope_hash: u64) -> c_int {
            let state = unsafe { &mut *(ctx as *mut State) };
            state.purges += 1;
            0
        }
        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }
        let gate = Arc::new(Gate {
            entered: Mutex::new(false),
            entered_cv: Condvar::new(),
            release: Mutex::new(false),
            release_cv: Condvar::new(),
        });
        let mut state = Box::new(State {
            gate: gate.clone(),
            steps: 0,
            purges: 0,
            waited: false,
        });
        let ctx = (&mut *state as *mut State).cast::<c_void>();
        let backend =
            Arc::new(unsafe { FfiBackend::new(ctx, mock_step) }.with_purge_scope(mock_purge));
        let ticket = DispatchTicket {
            _private: (),
            gate: None,
        };
        let req = BatchRequest {
            user_id: 83,
            scope_hash: 0xE5,
            model: "test".to_owned(),
            model_id: 1,
            tokenizer_hash: [0u8; 32],
            input_tokens: vec![1, 2, 3],
            max_tokens: 4,
            sampling: SamplingParams::default(),
            armor_enabled: false,
            prefix: None,
            seed: None,
            cancel: Arc::new(AtomicBool::new(false)),
            prefill_chunk: 64,
            images: Vec::new(),
            session: None,
            template: None,
            prefix_boundaries: Vec::new(),
            system_tools_page: None,
        };
        backend
            .clone()
            .submit_async(
                ticket,
                Arc::new(req),
                Arc::new(NoopSink),
                None,
                Box::new(|_| {}),
            )
            .expect("job");
        {
            let mut entered = gate.entered.lock().expect("entered");
            while !*entered {
                entered = gate.entered_cv.wait(entered).expect("entered wait");
            }
        }
        backend.broken.store(true, Ordering::Release);
        let purge_backend = backend.clone();
        let purge_thread = std::thread::spawn(move || purge_backend.try_purge_sessions(83, 0xE5));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !backend.queue.is_blocked(83) {
            assert!(Instant::now() < deadline, "purge control enqueued");
            std::thread::sleep(Duration::from_millis(1));
        }
        *gate.release.lock().expect("release") = true;
        gate.release_cv.notify_all();
        let result = purge_thread.join().expect("purge join");
        assert!(result.is_err(), "broken engine purge must fail closed");
        drop(backend);
        assert_eq!(state.steps, 1, "no cancel/send FFI step on broken state");
        assert_eq!(state.purges, 0, "no purge FFI on broken state");
    }
    #[test]
    fn missing_sampling_export_is_fatal_for_live_nano() {
        let lib = DlLibrary::open("libc.so.6").expect("libc handle");
        assert!(load_sampling_symbol(&lib, false).unwrap().is_none());
        let result = load_sampling_symbol(&lib, true);
        if cfg!(feature = "nemo-nano") {
            assert!(result.unwrap_err().contains("hm_engine_set_seq_sampling"));
        } else {
            assert!(result.unwrap().is_none());
        }
    }

    #[test]
    fn missing_mandatory_revoke_scope_export_fails_closed() {
        let lib = DlLibrary::open("libc.so.6").expect("libc handle");
        let err = load_revoke_scope_symbol(&lib).expect_err("missing revoke symbol");
        assert!(
            err.contains("hm_engine_revoke_scope"),
            "error must name mandatory admin symbol: {err}"
        );
    }

    #[test]
    fn revoke_scope_binding_uses_new_callback_and_preserves_signed_status() {
        struct RevokeState {
            status: c_int,
            scopes: Vec<u64>,
        }
        unsafe extern "C" fn mock_step(
            _ctx: *mut c_void,
            _batch: *const HmStepBatch,
            _cb: HmTokenCb,
            _user_data: *mut c_void,
        ) -> c_int {
            0
        }
        unsafe extern "C" fn mock_revoke_scope(ctx: *mut c_void, scope_hash: u64) -> c_int {
            let state = unsafe { &mut *(ctx as *mut RevokeState) };
            state.scopes.push(scope_hash);
            state.status
        }
        let mut ok_state = Box::new(RevokeState {
            status: 0,
            scopes: Vec::new(),
        });
        let ok_ctx = (&mut *ok_state as *mut RevokeState).cast::<c_void>();
        let ok_backend =
            unsafe { FfiBackend::new(ok_ctx, mock_step) }.with_revoke_scope(mock_revoke_scope);
        assert_eq!(ok_backend.try_purge_sessions(90, 0xFEED).expect("ack"), 0);
        assert!(ok_backend.is_available());
        drop(ok_backend);
        assert_eq!(ok_state.scopes, vec![0xFEED]);

        let mut err_state = Box::new(RevokeState {
            status: -4,
            scopes: Vec::new(),
        });
        let err_ctx = (&mut *err_state as *mut RevokeState).cast::<c_void>();
        let err_backend =
            unsafe { FfiBackend::new(err_ctx, mock_step) }.with_revoke_scope(mock_revoke_scope);
        let err = err_backend
            .try_purge_sessions(91, 0xBEEF)
            .expect_err("signed error status rejects ack");
        assert!(
            matches!(&err, BackendError::Rejected(msg) if msg.contains("hm_engine_revoke_scope failed with status -4")),
            "unexpected signed status error: {err:?}"
        );
        assert!(!err_backend.is_available());
        drop(err_backend);
        assert_eq!(err_state.scopes, vec![0xBEEF]);
    }
    #[test]
    fn abandoned_completion_marks_broken_before_waiter_disconnect() {
        let broken = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel::<Result<BatchResult, BackendError>>();
        let completion = GuardedCompletion::new(
            Box::new(move |out| {
                let _ = tx.send(out.result);
            }),
            broken.clone(),
        );
        drop(completion);
        assert!(
            broken.load(Ordering::Acquire),
            "guard must publish broken before closure/sender drop"
        );
        assert!(matches!(
            rx.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Disconnected)
        ));
    }
    #[test]
    fn worker_panic_marks_broken_before_handoff_32x() {
        struct PState {
            calls: usize,
        }
        unsafe extern "C" fn mock_step(
            ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            user_data: *mut c_void,
        ) -> c_int {
            let state = unsafe { &mut *(ctx as *mut PState) };
            state.calls += 1;
            let batch = unsafe { &*batch };
            let slot = &batch.slots[0];
            let ev = HmTokenEvent {
                seq_id: slot.seq_id,
                token_id: 7,
                index: 0,
                flags: HM_TOKEN_FLAG_FINAL,
                step_id: batch.step_id,
                text: std::ptr::null(),
                text_len: 0,
                slot_index: 0,
            };
            let _ = unsafe { cb(user_data, &ev) };
            0
        }
        unsafe extern "C" fn mock_revoke(_ctx: *mut c_void, _scope: u64) -> c_int {
            0
        }
        struct PanicSink;
        impl TokenSink for PanicSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
            fn flush(&self) {
                panic!("flush panic");
            }
        }
        for _ in 0..32 {
            let mut state = Box::new(PState { calls: 0 });
            let ctx = (&mut *state as *mut PState).cast::<c_void>();
            let backend = unsafe { FfiBackend::new(ctx, mock_step) }.with_revoke_scope(mock_revoke);
            let ticket = DispatchTicket {
                _private: (),
                gate: None,
            };
            let req = BatchRequest {
                user_id: 88,
                scope_hash: 1,
                model: "test".to_owned(),
                model_id: 1,
                tokenizer_hash: [0u8; 32],
                input_tokens: vec![1, 2, 3],
                max_tokens: 4,
                sampling: SamplingParams::default(),
                armor_enabled: false,
                prefix: None,
                seed: None,
                cancel: Arc::new(AtomicBool::new(false)),
                prefill_chunk: 64,
                images: Vec::new(),
                session: None,
                template: None,
                prefix_boundaries: Vec::new(),
                system_tools_page: None,
            };
            let err = backend
                .submit_batch(&ticket, &req, &PanicSink)
                .expect_err("panic fails request");
            assert!(matches!(err, BackendError::Unavailable));
            assert!(
                !backend.is_available(),
                "broken must be visible before handoff"
            );
            assert!(backend.try_purge_sessions(88, 0xAA).is_err());
        }
    }
    #[test]
    fn callback_panic_publishes_broken_before_waiter_capture_drop() {
        struct DropProbe {
            tx: Option<std::sync::mpsc::Sender<()>>,
            broken: Arc<AtomicBool>,
            seen: Arc<Mutex<Option<bool>>>,
        }
        impl Drop for DropProbe {
            fn drop(&mut self) {
                let b = self.broken.load(Ordering::Acquire);
                *self.seen.lock().expect("seen") = Some(b);
                assert!(b, "broken must publish before waiter sender drops");
                let _ = self.tx.take();
            }
        }
        let broken = Arc::new(AtomicBool::new(false));
        let (tx, _rx) = std::sync::mpsc::channel();
        let seen = Arc::new(Mutex::new(None));
        let probe = DropProbe {
            tx: Some(tx),
            broken: broken.clone(),
            seen: seen.clone(),
        };
        let managed_probe = ManagedCompletion::new(probe, broken.clone());
        let completion = GuardedCompletion::new(
            Box::new(move |_out| {
                let _keep = managed_probe;
                panic!("synthetic completion callback panic");
            }),
            broken.clone(),
        );
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            completion.complete(BackendCompletion {
                result: Err(BackendError::Unavailable),
                parked: false,
            });
        }));
        assert!(result.is_err(), "callback panic propagates");
        assert!(broken.load(Ordering::Acquire));
        assert_eq!(*seen.lock().expect("seen"), Some(true));
    }

    #[test]
    fn queue_reject_callback_panic_publishes_broken_before_capture_drop() {
        unsafe extern "C" fn mock_step(
            _ctx: *mut c_void,
            _batch: *const HmStepBatch,
            _cb: HmTokenCb,
            _user_data: *mut c_void,
        ) -> c_int {
            0
        }
        unsafe extern "C" fn mock_revoke(_ctx: *mut c_void, _scope: u64) -> c_int {
            0
        }
        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }
        struct DropProbe {
            tx: Option<std::sync::mpsc::Sender<()>>,
            broken: Arc<AtomicBool>,
            seen: Arc<Mutex<Option<bool>>>,
        }
        impl Drop for DropProbe {
            fn drop(&mut self) {
                let b = self.broken.load(Ordering::Acquire);
                *self.seen.lock().expect("seen") = Some(b);
                assert!(b, "queue-reject panic publishes broken first");
                let _ = self.tx.take();
            }
        }
        let backend = Arc::new(
            unsafe { FfiBackend::new(std::ptr::null_mut(), mock_step) }
                .with_revoke_scope(mock_revoke),
        );
        backend.queue.lock().closed = true;
        let broken = backend.broken.clone();
        let (tx, _rx) = std::sync::mpsc::channel();
        let seen = Arc::new(Mutex::new(None));
        let probe = DropProbe {
            tx: Some(tx),
            broken: broken.clone(),
            seen: seen.clone(),
        };
        let managed_probe = ManagedCompletion::new(probe, broken.clone());
        let ticket = DispatchTicket {
            _private: (),
            gate: None,
        };
        let req = Arc::new(BatchRequest {
            user_id: 77,
            scope_hash: 1,
            model: "test".to_owned(),
            model_id: 1,
            tokenizer_hash: [0u8; 32],
            input_tokens: vec![1, 2, 3],
            max_tokens: 4,
            sampling: SamplingParams::default(),
            armor_enabled: false,
            prefix: None,
            seed: None,
            cancel: Arc::new(AtomicBool::new(false)),
            prefill_chunk: 64,
            images: Vec::new(),
            session: None,
            template: None,
            prefix_boundaries: Vec::new(),
            system_tools_page: None,
        });
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = backend.clone().submit_async(
                ticket,
                req,
                Arc::new(NoopSink),
                None,
                Box::new(move |_out| {
                    let _keep = managed_probe;
                    panic!("synthetic queue-reject callback panic");
                }),
            );
        }));
        assert!(result.is_err(), "callback panic propagates on reject");
        assert!(broken.load(Ordering::Acquire));
        assert_eq!(*seen.lock().expect("seen"), Some(true));
    }

    #[test]
    fn completion_wrapper_preserves_unrelated_tenant_results() {
        unsafe extern "C" fn mock_step(
            _ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            user_data: *mut c_void,
        ) -> c_int {
            let batch = unsafe { &*batch };
            for slot in &batch.slots[..batch.n_slots as usize] {
                if slot.kind == HM_STEP_KIND_CANCEL {
                    continue;
                }
                let ev = HmTokenEvent {
                    seq_id: slot.seq_id,
                    token_id: 7,
                    index: 0,
                    flags: HM_TOKEN_FLAG_FINAL,
                    step_id: batch.step_id,
                    text: std::ptr::null(),
                    text_len: 0,
                    slot_index: 0,
                };
                let _ = unsafe { cb(user_data, &ev) };
            }
            0
        }
        unsafe extern "C" fn mock_revoke(_ctx: *mut c_void, _scope: u64) -> c_int {
            0
        }
        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }
        let backend = Arc::new(
            unsafe { FfiBackend::new(std::ptr::null_mut(), mock_step) }
                .with_revoke_scope(mock_revoke),
        );
        let make_req = |user_id: u32, scope: u64| {
            Arc::new(BatchRequest {
                user_id,
                scope_hash: scope,
                model: "test".to_owned(),
                model_id: 1,
                tokenizer_hash: [0u8; 32],
                input_tokens: vec![1, 2, 3],
                max_tokens: 4,
                sampling: SamplingParams::default(),
                armor_enabled: false,
                prefix: None,
                seed: None,
                cancel: Arc::new(AtomicBool::new(false)),
                prefill_chunk: 64,
                images: Vec::new(),
                session: None,
                template: None,
                prefix_boundaries: Vec::new(),
                system_tools_page: None,
            })
        };
        let ticket = DispatchTicket {
            _private: (),
            gate: None,
        };
        let (tx_a, rx_a) = std::sync::mpsc::channel();
        let (tx_b, rx_b) = std::sync::mpsc::channel();
        backend
            .clone()
            .submit_async(
                ticket.clone(),
                make_req(31, 0x31),
                Arc::new(NoopSink),
                None,
                Box::new(move |out| {
                    let _ = tx_a.send(out.result);
                }),
            )
            .expect("tenant A submit");
        backend
            .clone()
            .submit_async(
                ticket,
                make_req(32, 0x32),
                Arc::new(NoopSink),
                None,
                Box::new(move |out| {
                    let _ = tx_b.send(out.result);
                }),
            )
            .expect("tenant B submit");
        assert!(
            rx_a.recv_timeout(Duration::from_secs(5))
                .expect("A")
                .is_ok()
        );
        assert!(
            rx_b.recv_timeout(Duration::from_secs(5))
                .expect("B")
                .is_ok()
        );
        assert!(backend.is_available(), "normal completion not broken");
        assert!(backend.try_purge_sessions(31, 0x31).is_ok());
        assert!(
            backend.is_available(),
            "unrelated completion/purge keeps healthy"
        );
    }
    #[test]
    fn rejected_scheduler_submit_does_not_poison_and_unrelated_succeeds() {
        unsafe extern "C" fn mock_step(
            _ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            user_data: *mut c_void,
        ) -> c_int {
            let batch = unsafe { &*batch };
            for slot in &batch.slots[..batch.n_slots as usize] {
                if slot.kind == HM_STEP_KIND_CANCEL {
                    continue;
                }
                let ev = HmTokenEvent {
                    seq_id: slot.seq_id,
                    token_id: 7,
                    index: 0,
                    flags: HM_TOKEN_FLAG_FINAL,
                    step_id: batch.step_id,
                    text: std::ptr::null(),
                    text_len: 0,
                    slot_index: 0,
                };
                let _ = unsafe { cb(user_data, &ev) };
            }
            0
        }
        unsafe extern "C" fn mock_revoke(_ctx: *mut c_void, _scope: u64) -> c_int {
            0
        }
        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }
        let dir = std::env::temp_dir().join(format!(
            "hm-sched-reject-{}-{}",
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
        let created = keys.add_key(Some(41), false, false).expect("key");
        let auth = keys.verify(&created.raw_key).expect("auth");
        let backend = Arc::new(
            unsafe { FfiBackend::new(std::ptr::null_mut(), mock_step) }
                .with_revoke_scope(mock_revoke),
        );
        let broken = backend.completion_broken().expect("broken flag");
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let scheduler = crate::scheduler::Scheduler::new(
            keys.clone(),
            budget,
            backend.clone(),
            crate::scheduler::SchedulerConfig::default(),
        );
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut managed = ManagedCompletion::new(tx, broken.clone());
        let on_complete: crate::scheduler::SchedulerCompletion = Box::new(move |res| {
            if let Some(tx) = managed.take() {
                let _ = tx.send(res);
            }
        });
        let rejected = scheduler.submit_async_with_prefix_hints(
            &auth,
            41,
            "test-model",
            Vec::new(),
            4,
            SamplingParams::default(),
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            Vec::new(),
            None,
            None,
            Vec::new(),
            None,
            Arc::new(NoopSink),
            on_complete,
        );
        assert_eq!(rejected, Err(crate::scheduler::SchedulerError::Invalid));
        assert!(
            !broken.load(Ordering::Acquire),
            "normal scheduler reject drop must not poison fabric"
        );
        assert!(scheduler.backend_available());

        let (tx2, rx2) = std::sync::mpsc::channel();
        let mut managed2 = ManagedCompletion::new(tx2, broken.clone());
        let on_complete2: crate::scheduler::SchedulerCompletion = Box::new(move |res| {
            if let Some(tx) = managed2.take() {
                let _ = tx.send(res);
            }
        });
        scheduler
            .submit_async_with_prefix_hints(
                &auth,
                41,
                "test-model",
                vec![1, 2, 3],
                4,
                SamplingParams::default(),
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                Vec::new(),
                None,
                None,
                Vec::new(),
                None,
                Arc::new(NoopSink),
                on_complete2,
            )
            .expect("healthy unrelated submit");
        assert!(
            rx2.recv_timeout(Duration::from_secs(5))
                .expect("completion")
                .is_ok()
        );
        assert!(!broken.load(Ordering::Acquire));
        assert!(scheduler.backend_available());
        drop(scheduler);
        drop(backend);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ffi_submit_batch_early_error_does_not_poison_then_valid_succeeds() {
        unsafe extern "C" fn mock_step(
            _ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            user_data: *mut c_void,
        ) -> c_int {
            let batch = unsafe { &*batch };
            for slot in &batch.slots[..batch.n_slots as usize] {
                if slot.kind == HM_STEP_KIND_CANCEL {
                    continue;
                }
                let ev = HmTokenEvent {
                    seq_id: slot.seq_id,
                    token_id: 7,
                    index: 0,
                    flags: HM_TOKEN_FLAG_FINAL,
                    step_id: batch.step_id,
                    text: std::ptr::null(),
                    text_len: 0,
                    slot_index: 0,
                };
                let _ = unsafe { cb(user_data, &ev) };
            }
            0
        }
        unsafe extern "C" fn mock_revoke(_ctx: *mut c_void, _scope: u64) -> c_int {
            0
        }
        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }
        let backend = unsafe { FfiBackend::new(std::ptr::null_mut(), mock_step) }
            .with_revoke_scope(mock_revoke);
        let ticket = DispatchTicket {
            _private: (),
            gate: None,
        };
        let bad = BatchRequest {
            user_id: 42,
            scope_hash: 1,
            model: "test".to_owned(),
            model_id: 1,
            tokenizer_hash: [0u8; 32],
            input_tokens: Vec::new(),
            max_tokens: 4,
            sampling: SamplingParams::default(),
            armor_enabled: false,
            prefix: None,
            seed: None,
            cancel: Arc::new(AtomicBool::new(false)),
            prefill_chunk: 64,
            images: Vec::new(),
            session: None,
            template: None,
            prefix_boundaries: Vec::new(),
            system_tools_page: None,
        };
        assert!(backend.submit_batch(&ticket, &bad, &NoopSink).is_err());
        assert!(
            backend.is_available(),
            "early submit_batch error must not poison backend"
        );
        let mut good = bad;
        good.input_tokens = vec![1, 2, 3];
        assert!(backend.submit_batch(&ticket, &good, &NoopSink).is_ok());
        assert!(backend.is_available());
    }

    #[test]
    fn queue_legacy_zero_token_shares_global_generator_with_cache() {
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let mut cache = crate::prefix::PrefixCache::new(budget);
        let (cache_token, result) = cache.begin_purge_user_token(70);
        assert!(result.is_ok());
        let q = JobQueue::new();
        let (tx, _rx) = std::sync::mpsc::channel();
        assert!(
            q.push_control(QueueControl::PurgeUser {
                user_id: 70,
                canonical_scope: 1,
                strict: true,
                drain_until: Instant::now() + Duration::from_secs(5),
                token: 0,
                ack: tx,
            })
            .is_ok()
        );
        let (control, _seq) = q.lock().controls.pop_front().expect("control");
        let legacy_token = match control {
            QueueControl::PurgeUser { token, .. } => token,
        };
        assert!(legacy_token > 0);
        assert_ne!(
            legacy_token, cache_token,
            "legacy zero token must not collide with cache generation"
        );
        q.finish_purge(70, legacy_token, true);
        assert!(!q.is_blocked(70));
        let (next_token, result) = cache.begin_purge_user_token(70);
        assert!(result.is_ok());
        assert!(next_token > cache_token);
        assert_ne!(next_token, legacy_token);
    }

    #[test]
    fn queue_late_failure_after_prune_clears_on_retry() {
        let make_control = |token: u64| {
            let (tx, _rx) = std::sync::mpsc::channel();
            QueueControl::PurgeUser {
                user_id: 72,
                canonical_scope: 1,
                strict: true,
                drain_until: Instant::now() + Duration::from_secs(5),
                token,
                ack: tx,
            }
        };
        let q = JobQueue::new();
        assert!(q.push_control(make_control(2)).is_ok());
        q.finish_purge(72, 2, true);
        assert!(!q.is_blocked(72));
        assert!(!q.lock().next_gen.contains_key(&72));
        assert!(q.push_control(make_control(1)).is_ok());
        q.finish_purge(72, 1, false);
        assert!(q.is_blocked(72), "late old failure must fail closed");
        assert!(q.push_control(make_control(1)).is_ok());
        q.finish_purge(72, 1, true);
        assert!(!q.is_blocked(72), "retry must clear the queue fence");
        assert!(!q.lock().fail_gen.contains_key(&72));
        assert!(!q.lock().ok_gen.contains_key(&72));
        assert!(!q.lock().next_gen.contains_key(&72));
    }

    #[test]
    fn first_solo_replay_reaches_prefill_timing_threshold() {
        let mut ema = EmaState::default();
        let before = ema.prefill_us_per_tok;
        let prompt = [(1, 15)];
        ema.observe(ring_timing(&prompt, 0, |_| false), 16 * 3000);
        assert_eq!(ema.prefill_us_per_tok, before);
        ema.observe(ring_timing(&prompt, 0, |i| i == 1), 16 * 3000);
        assert_eq!(ema.prefill_us_per_tok, ema_update_integer(before, 3000));
    }

    #[test]
    fn parallel_prefill_cost_uses_the_longest_owner() {
        for (prompts, decodes) in [
            (&[(0, 502)][..], 0),
            (&[(0, 502), (1, 502), (2, 502)], 0),
            (&[(0, 120), (1, 502), (2, 305)], 0),
            (&[(1, 502), (2, 502)], 1),
            (&[(0, 502)], 2),
        ] {
            let mut ema = EmaState::default();
            let expected = ema_update_integer(ema.prefill_us_per_tok, 3000);
            let elapsed = 502 * 3000 + if decodes == 0 { 0 } else { ema.decode_step_us };
            ema.observe(ring_timing(prompts, decodes, |_| false), elapsed);
            assert_eq!(ema.prefill_us_per_tok, expected);
            let mut replay = EmaState::default();
            let rows: Vec<_> = prompts.iter().map(|&(i, n)| (i, n - 1)).collect();
            replay.observe(ring_timing(&rows, decodes, |_| true), elapsed);
            assert_eq!(replay.prefill_us_per_tok, expected);
        }
    }

    fn pending_test_job() -> Job {
        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }
        Job {
            request: Arc::new(BatchRequest {
                user_id: 86,
                scope_hash: 1,
                model: "test".to_owned(),
                model_id: 1,
                tokenizer_hash: [0u8; 32],
                input_tokens: vec![1, 2, 3],
                max_tokens: 4,
                sampling: SamplingParams::default(),
                armor_enabled: false,
                prefix: None,
                seed: None,
                cancel: Arc::new(AtomicBool::new(false)),
                prefill_chunk: 64,
                images: Vec::new(),
                session: None,
                template: None,
                prefix_boundaries: Vec::new(),
                system_tools_page: None,
            }),
            sink: Arc::new(NoopSink),
            lease: None,
            prefix_tokens: 0,
            total: 3,
            gate: None,
            completion: None,
        }
    }

    #[test]
    fn idle_batch_requires_capacity_and_ordinary_pending_work() {
        let q = JobQueue::new();
        assert!(!q.lock().collecting(3));
        let job = pending_test_job();
        let cancel = job.request.cancel.clone();
        assert!(q.push(job).is_ok());
        assert!(!q.lock().collecting(1));
        assert!(q.lock().collecting(3));
        assert!(q.push(pending_test_job()).is_ok());
        assert!(!q.lock().collecting(2));
        assert!(q.lock().collecting(3));
        cancel.store(true, Ordering::Release);
        assert!(!q.lock().collecting(3));
        drop(q.pop_matching(|_| false).expect("cancel first"));
        assert!(q.lock().collecting(3));
        let (tx, _rx) = std::sync::mpsc::channel();
        assert!(
            q.push_control(QueueControl::PurgeUser {
                user_id: 86,
                canonical_scope: 1,
                strict: true,
                drain_until: Instant::now() + Duration::from_secs(5),
                token: 1,
                ack: tx,
            })
            .is_ok()
        );
        assert!(!q.lock().collecting(3));
        q.lock().controls.pop_front().unwrap();
        q.finish_purge(86, 1, true);
        assert!(q.lock().collecting(3));
        q.shutdown();
        assert!(!q.lock().collecting(3));
    }

    #[test]
    fn queue_blocked_valid_job_maps_to_unavailable() {
        let q = JobQueue::new();
        let (tx, _rx) = std::sync::mpsc::channel();
        assert!(
            q.push_control(QueueControl::PurgeUser {
                user_id: 86,
                canonical_scope: 1,
                strict: true,
                drain_until: Instant::now() + Duration::from_secs(5),
                token: 1,
                ack: tx,
            })
            .is_ok()
        );
        let job = pending_test_job();
        assert_eq!(
            q.lock().check_admission(&job),
            Err(BackendError::Unavailable)
        );
        assert!(
            matches!(q.push(job), Err((_, BackendError::Unavailable))),
            "blocked valid job must be 503 not 401"
        );
        q.finish_purge(86, 1, true);
    }

    #[test]
    fn purge_preserves_terminal_ok_emitted_before_control_enqueue() {
        struct Gate {
            state: Mutex<(bool, bool)>,
            cv: Condvar,
        }
        struct State {
            gate: Arc<Gate>,
            waited: bool,
            events: Vec<String>,
        }
        unsafe extern "C" fn mock_step(
            ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            user_data: *mut c_void,
        ) -> c_int {
            let state = unsafe { &mut *(ctx as *mut State) };
            let batch = unsafe { &*batch };
            let mut noncancel = false;
            for (idx, slot) in batch.slots[..batch.n_slots as usize].iter().enumerate() {
                if slot.kind == HM_STEP_KIND_CANCEL {
                    state.events.push(format!("cancel:{}", slot.seq_id));
                    continue;
                }
                noncancel = true;
                state.events.push(format!("step:{}", slot.seq_id));
                let ev = HmTokenEvent {
                    seq_id: slot.seq_id,
                    token_id: 7,
                    index: 0,
                    flags: HM_TOKEN_FLAG_FINAL,
                    step_id: batch.step_id,
                    text: std::ptr::null(),
                    text_len: 0,
                    slot_index: idx as u32,
                };
                let _ = unsafe { cb(user_data, &ev) };
            }
            if noncancel && !state.waited {
                state.waited = true;
                let mut gate = state.gate.state.lock().expect("gate");
                gate.0 = true;
                state.gate.cv.notify_all();
                while !gate.1 {
                    gate = state.gate.cv.wait(gate).expect("gate wait");
                }
            }
            0
        }
        unsafe extern "C" fn mock_purge(ctx: *mut c_void, scope_hash: u64) -> c_int {
            let state = unsafe { &mut *(ctx as *mut State) };
            state.events.push(format!("purge:{scope_hash:x}"));
            0
        }
        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }
        let gate = Arc::new(Gate {
            state: Mutex::new((false, false)),
            cv: Condvar::new(),
        });
        let mut state = Box::new(State {
            gate: gate.clone(),
            waited: false,
            events: Vec::new(),
        });
        let ctx = (&mut *state as *mut State).cast::<c_void>();
        let backend =
            Arc::new(unsafe { FfiBackend::new(ctx, mock_step) }.with_purge_scope(mock_purge));
        let ticket = DispatchTicket {
            _private: (),
            gate: None,
        };
        let req = BatchRequest {
            user_id: 80,
            scope_hash: 0x55,
            model: "test".to_owned(),
            model_id: 1,
            tokenizer_hash: [0u8; 32],
            input_tokens: vec![10, 20, 30],
            max_tokens: 4,
            sampling: SamplingParams::default(),
            armor_enabled: false,
            prefix: None,
            seed: None,
            cancel: Arc::new(AtomicBool::new(false)),
            prefill_chunk: 64,
            images: Vec::new(),
            session: None,
            template: None,
            prefix_boundaries: Vec::new(),
            system_tools_page: None,
        };
        let (tx1, rx1) = std::sync::mpsc::channel();
        backend
            .clone()
            .submit_async(
                ticket,
                Arc::new(req),
                Arc::new(NoopSink),
                None,
                Box::new(move |out| {
                    let _ = tx1.send(out.result);
                }),
            )
            .expect("job");
        {
            let mut gate_state = gate.state.lock().expect("gate");
            let deadline = Instant::now() + Duration::from_secs(5);
            while !gate_state.0 {
                let remaining = deadline.saturating_duration_since(Instant::now());
                assert!(!remaining.is_zero(), "final callback must run");
                let (next, timeout) = gate
                    .cv
                    .wait_timeout(gate_state, remaining)
                    .expect("gate wait");
                gate_state = next;
                assert!(
                    !timeout.timed_out() || gate_state.0,
                    "final callback wait timed out"
                );
            }
        }
        let purge_backend = backend.clone();
        let purge_thread = std::thread::spawn(move || purge_backend.try_purge_sessions(80, 0x55));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !backend.queue.is_blocked(80) {
            assert!(
                Instant::now() < deadline,
                "purge control must enqueue after final token"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        {
            let mut gate_state = gate.state.lock().expect("gate");
            gate_state.1 = true;
            gate.cv.notify_all();
        }
        let request_result = rx1
            .recv_timeout(Duration::from_secs(5))
            .expect("completion")
            .expect("terminal request must not be cancelled");
        assert_eq!(request_result.finish_reason, FinishReason::Stop);
        let purge_result = purge_thread.join().expect("purge join");
        assert_eq!(purge_result, Ok(1));
        drop(backend);
        assert!(state.events.iter().any(|event| event == "cancel:1"));
        assert!(state.events.iter().any(|event| event.starts_with("purge:")));
    }

    #[test]
    fn classify_rejection_and_engine_sites_preserve_stage_status_and_privacy() {
        let info = |stage, status, step_id, status_kind| RejectionInfo {
            stage,
            status,
            step_id,
            status_kind,
        };
        for (raw, expected) in [
            (
                "hm_engine_set_seq_images_scoped failed with status 7",
                info("images_bind_scoped", Some(7), None, "capacity"),
            ),
            (
                "hm_engine_set_seq_images failed with status 1",
                info("images_bind", Some(1), None, "invalid"),
            ),
            (
                "hm_engine_set_seq_sampling failed with status 6",
                info("sampling_bind", Some(6), None, "budget"),
            ),
            (
                "prefill_stage failed with status 7",
                info("prefill_stage", Some(7), None, "capacity"),
            ),
            (
                "mixed_prefill_stage failed with status 4",
                info("mixed_prefill_stage", Some(4), None, "rdma"),
            ),
            (
                "prefill_step failed with status 7 step_id 42",
                info("prefill_step", Some(7), Some(42), "capacity"),
            ),
            (
                "mixed_step failed with status 2 step_id 101",
                info("mixed_step", Some(2), Some(101), "hip"),
            ),
            (
                "decode_step failed with status 10 step_id 999",
                info("decode_step", Some(10), Some(999), "nonfinite"),
            ),
            (
                "cancel_step failed with status -5 step_id 12",
                info("cancel_step", Some(-5), Some(12), "negative"),
            ),
            (
                "prefill_step failed with status 99 step_id 7",
                info("prefill_step", Some(99), Some(7), "other"),
            ),
        ] {
            assert_eq!(classify_rejection(raw), expected, "raw={raw}");
        }
        for (raw, stage) in [
            (
                "vision spans are not supported by this engine ABI",
                "images_unsupported",
            ),
            ("too many images in one request", "images_count"),
            ("image media type contains a NUL byte", "images_media_type"),
            ("session token count exceeds ABI range", "sampling_range"),
            ("token sink rejected output", "token_sink"),
            ("decode step emitted no token", "decode_no_token"),
            ("prompt has no tokens after cached prefix", "prompt_empty"),
            ("prompt position exceeds ABI range", "position_range"),
            ("generated position exceeds ABI range", "position_range"),
            ("engine step id space exhausted", "step_id_exhausted"),
            ("engine worker lock poisoned", "worker_lock"),
            ("failed to spawn compatibility backend", "worker_spawn"),
            (
                "failed to spawn compatibility backend: Resource temporarily unavailable (os error 11)",
                "worker_spawn",
            ),
            ("failed to spawn engine worker thread", "worker_spawn"),
            (
                "failed to spawn engine worker thread: permission denied /srv/private",
                "worker_spawn",
            ),
        ] {
            assert_eq!(
                classify_rejection(raw),
                RejectionInfo::plain(stage),
                "raw={raw}"
            );
        }
        for hostile in [
            "canary-auth canary-path/img.bin image/png canary-model\nstage=fake",
            "hm_engine_set_seq_images failed with status 7 canary",
            "hm_engine_set_seq_images failed with status +7",
            "prefill_stage failed with status 7 step_id 1",
            "prefill_step failed with status 7",
            "prefill_step failed with status 7 step_id -1",
            "prefill_step failed with status 7 step_id 12 extra",
            "failed to spawn engine worker thread: ",
            "scheduler_capacity",
        ] {
            assert_eq!(
                classify_rejection(hostile),
                RejectionInfo::plain("unknown"),
                "hostile={hostile}"
            );
        }

        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }
        unsafe extern "C" fn mock_step(
            ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            cb_ctx: *mut c_void,
        ) -> c_int {
            let b = unsafe { &*batch };
            let fail_kind = ctx as usize as u8;
            if b.slots[0].kind == fail_kind {
                return 7;
            }
            let ev = HmTokenEvent {
                seq_id: b.slots[0].seq_id,
                token_id: 42,
                index: 0,
                flags: 0,
                step_id: b.step_id,
                text: std::ptr::null(),
                text_len: 0,
                slot_index: 0,
            };
            unsafe { cb(cb_ctx, &ev) };
            0
        }
        unsafe extern "C" fn mock_img_cap(
            _: *mut c_void,
            _: u32,
            _: u64,
            _: *const HmRuntimeImage,
            _: u32,
        ) -> c_int {
            7
        }
        let img = ImageRecord {
            digest: [1; 32],
            media_type: "image/png".to_owned(),
            data: vec![1, 2, 3],
            detail: None,
        };
        let ticket = DispatchTicket {
            _private: (),
            gate: None,
        };
        for (backend, images, expected) in [
            (
                unsafe { FfiBackend::new(HM_STEP_KIND_PREFILL as usize as *mut c_void, mock_step) },
                Vec::new(),
                info("prefill_step", Some(7), Some(1), "capacity"),
            ),
            (
                unsafe { FfiBackend::new(HM_STEP_KIND_DECODE as usize as *mut c_void, mock_step) },
                Vec::new(),
                info("decode_step", Some(7), Some(2), "capacity"),
            ),
            (
                unsafe { FfiBackend::new(u8::MAX as usize as *mut c_void, mock_step) }
                    .with_set_seq_images_scoped(mock_img_cap),
                vec![img],
                info("images_bind_scoped", Some(7), None, "capacity"),
            ),
        ] {
            let req = BatchRequest {
                user_id: 1,
                scope_hash: 1,
                model: "test".to_owned(),
                model_id: 1,
                tokenizer_hash: [0u8; 32],
                input_tokens: vec![1, 2, 3],
                max_tokens: 4,
                sampling: SamplingParams::default(),
                armor_enabled: false,
                prefix: None,
                seed: None,
                cancel: Arc::new(AtomicBool::new(false)),
                prefill_chunk: 64,
                images,
                session: None,
                template: None,
                prefix_boundaries: Vec::new(),
                system_tools_page: None,
            };
            let Err(BackendError::Rejected(msg)) = backend.submit_batch(&ticket, &req, &NoopSink)
            else {
                panic!("expected Rejected");
            };
            assert_eq!(classify_rejection(&msg), expected);
        }
    }

    #[test]
    fn legacy_seed_drafts_never_include_image_sentinel_while_nemo_allows_129264() {
        let mut legacy = vec![7u32, IMAGE_TOKEN_ID, 9, 10];
        filter_seed_drafts(&mut legacy, ModelArch::DeepSeekV4);
        assert_eq!(legacy, vec![7]);
        let mut legacy_leading = vec![IMAGE_TOKEN_ID, 9];
        filter_seed_drafts(&mut legacy_leading, ModelArch::DeepSeekV4);
        assert!(legacy_leading.is_empty());
        let mut nemo = vec![7u32, IMAGE_TOKEN_ID, 9];
        filter_seed_drafts(&mut nemo, ModelArch::NemoChonk);
        assert_eq!(nemo, vec![7, IMAGE_TOKEN_ID, 9]);
    }

    #[test]
    fn nemo_transport_rejects_images_template_and_speculation() {
        unsafe extern "C" fn mock_step(
            _ctx: *mut c_void,
            _batch: *const HmStepBatch,
            _cb: HmTokenCb,
            _cb_ctx: *mut c_void,
        ) -> c_int {
            0
        }
        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }
        let ticket = DispatchTicket {
            _private: (),
            gate: None,
        };
        let base = BatchRequest {
            user_id: 1,
            scope_hash: 1,
            model: "nemochonk".to_owned(),
            model_id: 1,
            tokenizer_hash: [0u8; 32],
            input_tokens: vec![7, IMAGE_TOKEN_ID, 8],
            max_tokens: 4,
            sampling: SamplingParams::default(),
            armor_enabled: false,
            prefix: None,
            seed: None,
            cancel: Arc::new(AtomicBool::new(false)),
            prefill_chunk: 64,
            images: Vec::new(),
            session: None,
            template: None,
            prefix_boundaries: Vec::new(),
            system_tools_page: None,
        };
        unsafe extern "C" fn no_prefix_match(
            _ctx: *mut c_void,
            _seq_id: u32,
            _scope_hash: u64,
            _tokens: *const u32,
            _token_count: u32,
            out_matched: *mut u32,
        ) -> c_int {
            if !out_matched.is_null() {
                // SAFETY: the caller passes a valid out slot for this synchronous call.
                unsafe { *out_matched = 0 };
            }
            0
        }
        let backend = unsafe { FfiBackend::new(std::ptr::null_mut(), mock_step) }
            .with_model_arch(ModelArch::NemoChonk);
        assert!(!backend.supports_prefix_cache());
        assert!(!backend.uses_live_prefix_cache());
        let prefixed = unsafe { FfiBackend::new(std::ptr::null_mut(), mock_step) }
            .with_extensions(FfiExtensions {
                attach_prefix: Some(no_prefix_match),
                ..FfiExtensions::default()
            })
            .with_prefix_cache(true)
            .with_model_arch(ModelArch::NemoChonk);
        assert!(!prefixed.supports_prefix_cache());
        assert!(!prefixed.uses_live_prefix_cache());
        let deepseek = unsafe { FfiBackend::new(std::ptr::null_mut(), mock_step) }
            .with_prefix_cache(true)
            .with_model_arch(ModelArch::DeepSeekV4);
        assert!(deepseek.supports_prefix_cache());
        let mut with_images = base.clone();
        with_images.images = vec![ImageRecord {
            digest: [1; 32],
            media_type: "image/png".to_owned(),
            data: vec![1, 2, 3],
            detail: None,
        }];
        let Err(BackendError::Rejected(message)) =
            backend.submit_batch(&ticket, &with_images, &NoopSink)
        else {
            panic!("Nemo image request must be rejected");
        };
        assert!(message.contains("text-only"));
        let mut with_template = base.clone();
        with_template.template = Some(Arc::new(DsmlTemplatePlan::default()));
        let Err(BackendError::Rejected(message)) =
            backend.submit_batch(&ticket, &with_template, &NoopSink)
        else {
            panic!("Nemo template draft request must be rejected");
        };
        assert!(message.contains("DSML template"));
        let spec = unsafe { FfiBackend::new(std::ptr::null_mut(), mock_step) }
            .with_model_arch(ModelArch::NemoChonk)
            .with_spec_enabled(true);
        assert!(!spec.supports_seed_drafts());
        let Err(BackendError::Rejected(message)) = spec.submit_batch(&ticket, &base, &NoopSink)
        else {
            panic!("Nemo speculative decoding must fail closed");
        };
        assert!(message.contains("speculative"));
    }
}
