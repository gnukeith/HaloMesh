//! Thin `extern "C"` ABI v2 boundary, ownership-safe bounded token channel,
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
use tokio::sync::Notify;

use crate::prefix::IMAGE_TOKEN_ID;
use crate::scheduler::{
    AdmissionLease, BlockingSink, FabricGate, MAX_SUFFIX_K, StepGuard, VisionSchedule,
};
use crate::session::{
    DEFAULT_MAX_PARKED_SESSIONS, SessionHasher, SessionKey, SessionRequest, session_state_hash,
    session_ttl,
};
use crate::speculation::{SpecScope, SuffixSpeculator};
use crate::template::DsmlTemplatePlan;

/// Proof that a batch passed `Scheduler` admission (`halomesh_core::dispatch_gate`,
/// `seq_try_admit`, `choose_prefill_chunk`, and `MemoryBudget::try_reserve`).
/// Constructible only inside `crate::scheduler`, preventing safe callers from
/// invoking `Backend::submit_batch` without passing the verified guards.
#[derive(Debug, Clone)]
pub struct DispatchTicket {
    pub(crate) _private: (),
}

pub const HM_ENGINE_ABI_VERSION: u32 = 3;
pub const HM_ENGINE_WORLD_SIZE: u16 = 3;
pub const HM_STEP_MAX_SLOTS: usize = 256;
pub const HM_STEP_PAGE_MAP: usize = 4;
pub const HM_STEP_INLINE_TOKENS: usize = 256;
pub const HM_STEP_PREFETCH_ROWS: usize = 48;
pub const HM_STEP_PREFILL_RING_TOKENS: usize = 8192;
pub const HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS: u32 = 1;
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
pub const HM_RUNTIME_ABI_VERSION: u32 = 3;
pub const HM_DRAFT_SOURCE_SUFFIX: u32 = 1;
pub const HM_DRAFT_SOURCE_TEMPLATE: u32 = 2;
pub const HM_DRAFT_SOURCE_POOL: u32 = 3;
pub const HM_ENGINE_WORLD_RANK: u32 = 0;
pub const HM_ARMOR_MAX_CALLS: usize = 8;
const HM_ARMOR_MAX_CHOICE_CALLS: usize = 16;
/// Native `d1-2B` packed prompt cap enforced before any FabricGate lease.
pub const HM_ARMOR_MAX_TOKENS: usize = 2048;
pub const DEFAULT_MAX_BATCH_SEQS: usize = 64;
pub const HM_MAX_BATCH_SEQS: usize = HM_STEP_MAX_SLOTS;
const HM_ENGINE_E_HIP: c_int = 2;
const HM_ENGINE_E_ABI: c_int = 3;
const HM_ENGINE_E_RDMA: c_int = 4;
const HM_ENGINE_E_LOAD: c_int = 5;
const HM_ENGINE_E_PROTOCOL: c_int = 9;
const HM_ENGINE_E_NONFINITE: c_int = 10;
const MAX_TRACKED_SCOPES_PER_USER: usize = 64;
const HM_ARMOR_OK: c_int = 0;
const HM_ARMOR_ERR_TIMEOUT: c_int = -3;
const HM_ARMOR_ERR_OVER_TOKEN_BUDGET: c_int = -9;
const HM_ARMOR_ERR_CANCELLED: c_int = -10;
const HM_ARMOR_ERR_AMBIGUOUS_HISTORY: c_int = -11;
const HM_ARMOR_ERR_PRERAIL_DENIED: c_int = -12;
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
        || matches!(
            status,
            HM_ENGINE_E_HIP
                | HM_ENGINE_E_ABI
                | HM_ENGINE_E_RDMA
                | HM_ENGINE_E_LOAD
                | HM_ENGINE_E_PROTOCOL
                | HM_ENGINE_E_NONFINITE
        )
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
pub type HmSetSeqImagesScopedFn = unsafe extern "C" fn(
    engine: *mut c_void,
    seq_id: u32,
    scope_hash: u64,
    images: *const HmRuntimeImage,
    n_images: u32,
) -> c_int;
pub type HmVisionSliceFn = unsafe extern "C" fn(
    engine: *mut c_void,
    seq_id: u32,
    cursor: *mut u64,
    ready: *mut u32,
) -> c_int;
pub type HmPurgeScopeFn = unsafe extern "C" fn(engine: *mut c_void, scope_hash: u64) -> c_int;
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
    pub wake: Notify,
    pub done: AtomicBool,
    pub overflow: AtomicBool,
    pub result: Mutex<Option<Result<BatchResult, BackendError>>>,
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
            wake: Notify::new(),
            done: AtomicBool::new(false),
            overflow: AtomicBool::new(false),
            result: Mutex::new(None),
        })
    }

    pub fn has_text_storage(&self) -> bool {
        self.texts.is_some()
    }

    fn push_raw(&self, slot: TokenSlot, text: Option<&str>) -> bool {
        let text_bytes = text.unwrap_or("").as_bytes();
        if text_bytes.len() > TOKEN_TEXT_CAP
            || (self.texts.is_some() && text_bytes.len() > TOKEN_TEXT_CAP)
        {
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
        self.head.store(head.wrapping_add(1), Ordering::Release);
        true
    }

    /// Coalesce producer wakes: only notify when the consumer is parked, and at
    /// most once until it parks again.
    pub fn wake_step(&self) {
        if self.waiting.swap(false, Ordering::AcqRel) {
            self.wake.notify_one();
        }
    }

    pub fn begin_wait(&self) {
        self.waiting.store(true, Ordering::Release);
    }

    pub fn end_wait(&self) {
        self.waiting.store(false, Ordering::Release);
    }

    pub fn push_slot(&self, slot: TokenSlot) -> bool {
        let ok = self.push_raw(slot, None);
        if ok {
            self.wake_step();
        }
        ok
    }

    pub fn push_slot_with_text(&self, slot: TokenSlot, text: &str) -> bool {
        let ok = self.push_raw(slot, Some(text));
        if ok {
            self.wake_step();
        }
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
        if let Ok(mut guard) = self.result.lock() {
            *guard = Some(result);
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
    let hash = u64::from_le_bytes(out);
    if hash == 0 { 1 } else { hash }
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

    /// The scheduler wraps every admitted sink with the current owner check.
    fn authorized(&self) -> bool {
        true
    }

    /// Optional end-of-step wake flush. Default sinks need no coalescing.
    fn flush(&self) {}
}

pub struct StringSink {
    pub text: Mutex<String>,
    pub token_ids: Mutex<Vec<u32>>,
    pub tokens: AtomicU64,
    pub first_emit_at: Mutex<Option<std::time::Instant>>,
}

impl Default for StringSink {
    fn default() -> Self {
        Self {
            text: Mutex::new(String::new()),
            token_ids: Mutex::new(Vec::new()),
            tokens: AtomicU64::new(0),
            first_emit_at: Mutex::new(None),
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

#[derive(Debug)]
pub struct BackendCompletion {
    pub result: Result<BatchResult, BackendError>,
    pub parked: bool,
}

pub type BackendCompletionFn = Box<dyn FnOnce(BackendCompletion) + Send + 'static>;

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

    fn attach_speculator(&self, _speculator: Arc<Mutex<SuffixSpeculator>>) {}

    fn fabric_gate(&self) -> Option<Arc<FabricGate>> {
        None
    }

    /// Cancel and purge parked sessions for `user_id`; returns removed count.
    fn purge_sessions(&self, _user_id: u32) -> usize {
        0
    }
}

struct Job {
    request: Arc<BatchRequest>,
    sink: Arc<dyn TokenSink>,
    lease: Option<Arc<AdmissionLease>>,
    prefix_tokens: usize,
    total: usize,
    purge_gen: u64,
    completion: Option<BackendCompletionFn>,
}

fn complete_job(mut job: Job, result: Result<BatchResult, BackendError>, parked: bool) {
    if let Some(completion) = job.completion.take() {
        completion(BackendCompletion { result, parked });
    }
}

fn fail_jobs(jobs: Vec<Job>, err: BackendError) {
    for job in jobs {
        complete_job(job, Err(err.clone()), false);
    }
}

struct PurgeAck {
    removed: usize,
    ok: bool,
}

enum QueueControl {
    PurgeUser {
        user_id: u32,
        target_gen: u64,
        drained_scopes: Vec<u64>,
        ack: std::sync::mpsc::Sender<PurgeAck>,
    },
}

struct QueueState {
    pending: VecDeque<Job>,
    controls: VecDeque<QueueControl>,
    user_purge_gen: HashMap<u32, u64>,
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
                controls: VecDeque::new(),
                user_purge_gen: HashMap::new(),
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

    fn user_purge_gen(&self, user_id: u32) -> u64 {
        self.lock()
            .user_purge_gen
            .get(&user_id)
            .copied()
            .unwrap_or(0)
    }

    fn drain_stale_locked(state: &mut QueueState, user_id: u32, target_gen: u64) -> Vec<Job> {
        let mut stale = Vec::new();
        let mut kept = VecDeque::with_capacity(state.pending.len());
        while let Some(job) = state.pending.pop_front() {
            if job.request.user_id == user_id && job.purge_gen < target_gen {
                stale.push(job);
            } else {
                kept.push_back(job);
            }
        }
        state.pending = kept;
        stale
    }

    fn push(&self, job: Job) -> Result<(), (Job, BackendError)> {
        let mut state = self.lock();
        if state.closed {
            return Err((job, BackendError::Unavailable));
        }
        let current_gen = state
            .user_purge_gen
            .get(&job.request.user_id)
            .copied()
            .unwrap_or(0);
        if job.purge_gen < current_gen {
            return Err((job, BackendError::Cancelled));
        }
        state.pending.push_back(job);
        self.cv.notify_one();
        Ok(())
    }

    fn bump_and_drain_pending(&self, user_id: u32) -> (u64, Vec<Job>) {
        let mut state = self.lock();
        let entry = state.user_purge_gen.entry(user_id).or_insert(0);
        *entry = entry.saturating_add(1);
        let target_gen = *entry;
        let stale = Self::drain_stale_locked(&mut state, user_id, target_gen);
        (target_gen, stale)
    }

    fn push_purge_user(
        &self,
        user_id: u32,
        ack: std::sync::mpsc::Sender<PurgeAck>,
    ) -> (Result<(), QueueControl>, Vec<Job>) {
        let mut state = self.lock();
        let entry = state.user_purge_gen.entry(user_id).or_insert(0);
        *entry = entry.saturating_add(1);
        let target_gen = *entry;
        let stale = Self::drain_stale_locked(&mut state, user_id, target_gen);
        let mut drained_scopes = Vec::new();
        for job in &stale {
            if job.request.scope_hash != 0 && !drained_scopes.contains(&job.request.scope_hash) {
                drained_scopes.push(job.request.scope_hash);
            }
        }
        let control = QueueControl::PurgeUser {
            user_id,
            target_gen,
            drained_scopes,
            ack,
        };
        if state.closed {
            return (Err(control), stale);
        }
        state.controls.push_back(control);
        self.cv.notify_all();
        (Ok(()), stale)
    }

    fn drain_stale_pending(&self, user_id: u32, target_gen: u64) -> Vec<Job> {
        let mut state = self.lock();
        Self::drain_stale_locked(&mut state, user_id, target_gen)
    }

    fn take_pending(&self) -> Vec<Job> {
        self.lock().pending.drain(..).collect()
    }

    fn pop(&self) -> Option<Job> {
        let mut state = self.lock();
        // Do not install a new generation's images before the worker has
        // acknowledged the queued scope purge, even during an admission loop.
        if !state.controls.is_empty() {
            return None;
        }
        state.pending.pop_front()
    }

    fn is_empty(&self) -> bool {
        self.lock().pending.is_empty()
    }

    fn pop_control(&self) -> Option<QueueControl> {
        self.lock().controls.pop_front()
    }

    fn take_all(&self) -> Vec<Job> {
        let mut state = self.lock();
        let jobs: Vec<Job> = state.pending.drain(..).collect();
        for control in state.controls.drain(..) {
            match control {
                QueueControl::PurgeUser { ack, .. } => {
                    let _ = ack.send(PurgeAck {
                        removed: 0,
                        ok: false,
                    });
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

    /// Mark closed after a worker panic and return queued jobs to fail.
    fn close_and_drain(&self) -> Vec<Job> {
        let mut state = self.lock();
        state.closed = true;
        let jobs: Vec<Job> = state.pending.drain(..).collect();
        for control in state.controls.drain(..) {
            match control {
                QueueControl::PurgeUser { ack, .. } => {
                    let _ = ack.send(PurgeAck {
                        removed: 0,
                        ok: false,
                    });
                }
            }
        }
        self.cv.notify_all();
        jobs
    }

    /// Block until work/control arrives, the queue closes, or `timeout` elapses.
    /// Returns `true` when the queue is closed.
    fn wait_until_work_or_closed(&self, timeout: Option<Duration>) -> bool {
        let mut state = self.lock();
        let deadline = timeout.map(|duration| Instant::now() + duration);
        loop {
            if state.closed {
                return true;
            }
            if !state.pending.is_empty() || !state.controls.is_empty() {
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
    step_count: u64,
    last_token_id: u32,
    last_flags: u32,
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

    /// Reuse the existing per-slot buffers across token steps.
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
                track.step_count = 0;
                track.last_token_id = 0;
                track.last_flags = 0;
                track.sink_rejected = false;
                track.emitted_tokens.clear();
            } else {
                self.seqs.push(SeqTrack {
                    seq_id: seq.seq_id,
                    sink,
                    emitted_base: seq.emitted_base,
                    next_index: seq.next_index,
                    count: seq.count,
                    step_count: 0,
                    last_token_id: 0,
                    last_flags: 0,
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
    vision_slice: Option<HmVisionSliceFn>,
    destroy: Option<HmEngineDestroyFn>,
    eos_token_id: u32,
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
    /// Wrap the ABI v3 engine step entry point.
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
            attach_prefix_ex: None,
            set_seq_images_scoped: None,
            purge_scope: None,
            vision_slice: None,
            destroy: None,
            eos_token_id: 0,
            spec_enabled: false,
            prefix_cache_enabled: true,
            mixed_batch_enabled: false,
            max_batch_seqs: DEFAULT_MAX_BATCH_SEQS,
            latency_budget: LatencyBudget::default(),
            solo_prefill_chunk: DEFAULT_SOLO_PREFILL_CHUNK,
            text_mode: false,
            broken: Arc::new(AtomicBool::new(false)),
            queue: JobQueue::new(),
            worker: Mutex::new(None),
            fabric_gate: Arc::new(FabricGate::new()),
            speculator: Mutex::new(None),
            session_max_parked: DEFAULT_MAX_PARKED_SESSIONS,
            session_ttl: session_ttl(crate::session::DEFAULT_SESSION_TTL_SECS),
        }
    }

    pub fn with_extensions(mut self, ext: FfiExtensions) -> Self {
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

    fn with_vision_slice(mut self, vision_slice: HmVisionSliceFn) -> Self {
        self.vision_slice = Some(vision_slice);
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

    pub fn with_fabric_gate(mut self, gate: Arc<FabricGate>) -> Self {
        self.fabric_gate = gate;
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
        let speculator = self.speculator.lock().ok().and_then(|guard| guard.clone());
        let config = WorkerConfig {
            engine: EngineHandle {
                ctx: self.ctx,
                step_batch: self.step_batch,
            },
            ext: self.ext,
            attach_prefix_ex: self.attach_prefix_ex,
            set_seq_images_scoped: self.set_seq_images_scoped,
            purge_scope: self.purge_scope,
            vision_slice: self.vision_slice,
            eos_token_id: self.eos_token_id,
            spec_enabled: self.spec_enabled,
            prefix_cache_enabled: self.prefix_cache_enabled,
            mixed_batch_enabled: self.mixed_batch_enabled,
            max_batch_seqs: self.max_batch_seqs,
            latency_budget: self.latency_budget,
            solo_prefill_chunk: self.solo_prefill_chunk,
            text_mode: self.text_mode,
            broken: self.broken.clone(),
            queue: self.queue.clone(),
            fabric_gate: self.fabric_gate.clone(),
            speculator,
            session_max_parked: self.session_max_parked,
            session_ttl: self.session_ttl,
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

    fn submit_async_inner(
        &self,
        _ticket: DispatchTicket,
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
        let purge_gen = self.queue.user_purge_gen(request.user_id);
        let len = request.input_tokens.len();
        if self.vision_slice.is_some()
            && request
                .input_tokens
                .iter()
                .filter(|&&token| token == IMAGE_TOKEN_ID)
                .count()
                != request.images.len()
        {
            return Err(BackendError::Rejected(
                "image placeholder count mismatch".to_owned(),
            ));
        }
        let prefix_tokens = if self.prefix_cache_enabled
            && len > 0
            && (self.vision_slice.is_none() || request.images.is_empty())
        {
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
        let job = Job {
            request,
            sink,
            lease,
            prefix_tokens,
            total,
            purge_gen,
            completion: Some(completion),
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

struct WorkerConfig {
    engine: EngineHandle,
    ext: FfiExtensions,
    attach_prefix_ex: Option<AttachPrefixExFn>,
    set_seq_images_scoped: Option<HmSetSeqImagesScopedFn>,
    vision_slice: Option<HmVisionSliceFn>,
    purge_scope: Option<HmPurgeScopeFn>,
    eos_token_id: u32,
    spec_enabled: bool,
    prefix_cache_enabled: bool,
    mixed_batch_enabled: bool,
    max_batch_seqs: usize,
    latency_budget: LatencyBudget,
    solo_prefill_chunk: usize,
    text_mode: bool,
    broken: Arc<AtomicBool>,
    queue: Arc<JobQueue>,
    fabric_gate: Arc<FabricGate>,
    speculator: Option<Arc<Mutex<SuffixSpeculator>>>,
    session_max_parked: usize,
    session_ttl: Duration,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrefillState {
    New,
    /// The engine may have skipped late layers. Every continuation must be
    /// a single-slot prefill with the same absolute prompt target.
    Yoco,
    Budgeted,
    Done,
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
    prefill_offset: usize,
    prefill: PrefillState,
    prefill_since: u64,
    resumed: bool,
    last_token_id: u32,
    last_pos: u32,
    next_index: u64,
    count: u64,
    touched_engine: bool,
    terminal: Option<Result<BatchResult, BackendError>>,
    session_key: Option<SessionKey>,
    park_on_finish: bool,
    session_hasher: Option<SessionHasher>,
    tail: Vec<u32>,
    template: Option<Arc<DsmlTemplatePlan>>,
}

impl ActiveSeq {
    fn advance_prefill(&mut self, chunk: usize, next_step: u64, yoco: bool) {
        self.prefill_offset += chunk;
        self.prefill_since = next_step;
        self.prefill = if self.prefill_offset == self.total {
            PrefillState::Done
        } else if yoco {
            PrefillState::Yoco
        } else {
            PrefillState::Budgeted
        };
    }

    fn prefill_row_cap(&self, n_decode: usize) -> usize {
        // On the first resumed step the engine prepends the last emitted token.
        // It takes a row even though it isn't staged in the token ring.
        const _: () = assert!(HM_STEP_MAX_SLOTS < HM_STEP_PREFILL_RING_TOKENS);
        let replay = usize::from(self.resumed && self.prefill_offset == 0);
        HM_STEP_PREFILL_RING_TOKENS - n_decode - replay
    }

    fn prefill_tail(&self) -> &[u32] {
        &self.job.request.input_tokens[self.prefix_tokens + self.prefill_offset..]
    }

    fn at_image(&self) -> bool {
        self.prefill_tail().first() == Some(&IMAGE_TOKEN_ID)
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

    fn note_emitted(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        let keep = 64usize;
        if self.tail.len() + tokens.len() <= keep {
            self.tail.extend_from_slice(tokens);
        } else {
            let combined: Vec<u32> = self
                .tail
                .iter()
                .copied()
                .chain(tokens.iter().copied())
                .collect();
            let start = combined.len().saturating_sub(keep);
            self.tail.clear();
            self.tail.extend_from_slice(&combined[start..]);
        }
        if let Some(hasher) = &mut self.session_hasher {
            hasher.extend(tokens);
        }
    }
}

struct PendingCancel {
    seq_id: u32,
    pos: u32,
    completion: Option<BackendCompletionFn>,
    result: Result<BatchResult, BackendError>,
}

impl PendingCancel {
    fn complete(self) {
        let PendingCancel {
            completion, result, ..
        } = self;
        if let Some(completion) = completion {
            completion(BackendCompletion {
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
            completion(BackendCompletion {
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

struct EngineWorker {
    engine: EngineHandle,
    ext: FfiExtensions,
    attach_prefix_ex: Option<AttachPrefixExFn>,
    set_seq_images_scoped: Option<HmSetSeqImagesScopedFn>,
    vision_slice: Option<HmVisionSliceFn>,
    vision: VisionSchedule,
    purge_scope: Option<HmPurgeScopeFn>,
    eos_token_id: u32,
    spec_enabled: bool,
    prefix_cache_enabled: bool,
    mixed_batch_enabled: bool,
    max_batch_seqs: usize,
    latency_budget: LatencyBudget,
    solo_prefill_chunk: usize,
    text_mode: bool,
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
    orphan_cancels: Vec<(u32, u32)>,
}

impl EngineWorker {
    fn new(config: WorkerConfig) -> Self {
        Self {
            engine: config.engine,
            ext: config.ext,
            attach_prefix_ex: config.attach_prefix_ex,
            set_seq_images_scoped: config.set_seq_images_scoped,
            purge_scope: config.purge_scope,
            vision_slice: config.vision_slice,
            vision: VisionSchedule::default(),
            eos_token_id: config.eos_token_id,
            spec_enabled: config.spec_enabled,
            prefix_cache_enabled: config.prefix_cache_enabled,
            mixed_batch_enabled: config.mixed_batch_enabled,
            max_batch_seqs: config.max_batch_seqs,
            latency_budget: config.latency_budget.clamped(),
            solo_prefill_chunk: config.solo_prefill_chunk,
            text_mode: config.text_mode,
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
            if status_is_fatal(status) {
                broken.store(true, Ordering::Release);
            }
            return Err(status);
        }
        let elapsed_us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        match timing {
            StepTiming::None => {}
            StepTiming::Decode => {
                ema.decode_step_us = ema_update_integer(ema.decode_step_us, elapsed_us);
            }
            StepTiming::Prefill { tokens } if tokens >= 16 => {
                if elapsed_us > 0 {
                    let sample = (elapsed_us / tokens as u64).clamp(MIN_PREFILL_US_PER_TOK, 20_000);
                    ema.prefill_us_per_tok = ema_update_integer(ema.prefill_us_per_tok, sample);
                }
            }
            StepTiming::MixedPrefill { tokens } if tokens >= 16 => {
                let marginal_us = elapsed_us.saturating_sub(ema.decode_step_us);
                if marginal_us > 0 {
                    let sample =
                        (marginal_us / tokens as u64).clamp(MIN_PREFILL_US_PER_TOK, 20_000);
                    ema.prefill_us_per_tok = ema_update_integer(ema.prefill_us_per_tok, sample);
                }
            }
            StepTiming::Prefill { .. } | StepTiming::MixedPrefill { .. } => {}
        }
        *next_step_id = next_step_id.saturating_add(1);
        Ok(())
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
        if self.set_seq_images_scoped.is_some() && self.purge_scope.is_none() {
            return Err(BackendError::Rejected(
                "scoped vision requires hm_engine_purge_scope; refusing unpurgeable vision cache"
                    .to_owned(),
            ));
        }
        if self.set_seq_images_scoped.is_some() && scope_hash == 0 {
            return Err(BackendError::Rejected(
                "scoped vision request requires a non-zero tenant scope_hash".to_owned(),
            ));
        }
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
        &mut self,
        active: &mut Vec<ActiveSeq>,
        pending_cancels: &mut Vec<PendingCancel>,
        err: BackendError,
    ) {
        for seq in active.drain(..) {
            Self::complete(seq.job, Err(err.clone()));
        }
        for item in pending_cancels.drain(..) {
            item.fail(&err);
        }
        self.parked.clear();
        self.orphan_cancels.clear();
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
                self.orphan_cancels.push((entry.seq_id, entry.last_pos));
                drop(entry.lease);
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
                if entry.scope_hash != 0 {
                    self.user_scopes
                        .entry(user_id)
                        .or_default()
                        .insert(entry.scope_hash);
                }
                self.orphan_cancels.push((entry.seq_id, entry.last_pos));
                drop(entry.lease);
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
        let job = seq.job;
        complete_job(job, Ok(result), true);
        if let Some(old) = self.parked.remove(&key) {
            self.orphan_cancels.push((old.seq_id, old.last_pos));
            drop(old.lease);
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
                self.orphan_cancels.push((old.seq_id, old.last_pos));
                drop(old.lease);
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
                let item = PendingCancel {
                    seq_id: seq.seq_id,
                    pos: seq.last_pos,
                    completion,
                    result,
                };
                drop(seq.job);
                pending_cancels.push(item);
            } else {
                Self::complete(seq.job, result);
            }
        }
    }

    fn finish_vision_cancel(&mut self, acknowledged: bool) {
        if acknowledged {
            self.vision.clear();
        } else {
            self.broken.store(true, Ordering::Release);
        }
    }

    fn execute_cancels(&mut self, pending: &mut Vec<PendingCancel>) {
        let mut remaining = std::mem::take(pending);
        while !remaining.is_empty() {
            let take = remaining.len().min(HM_STEP_MAX_SLOTS);
            let chunk: Vec<PendingCancel> = remaining.drain(..take).collect();
            let releases = chunk.iter().any(|item| self.vision.owns(item.seq_id));
            let step_id = match self.peek_step_id() {
                Ok(step_id) => step_id,
                Err(err) => {
                    if releases {
                        self.broken.store(true, Ordering::Release);
                    }
                    for item in chunk {
                        item.fail(&err);
                    }
                    continue;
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
                &self.batch.batch,
                self.fabric_gate.begin_step(),
                &self.broken,
                &mut self.next_step_id,
                &mut self.ema,
                StepTiming::None,
                discard_token_callback,
                std::ptr::null_mut(),
            );
            if releases {
                self.finish_vision_cancel(status.is_ok());
            }
            match status {
                Ok(()) => {
                    for item in chunk {
                        item.complete();
                    }
                }
                Err(status) => {
                    let err =
                        BackendError::Rejected(format!("cancel step failed with status {status}"));
                    for item in chunk {
                        item.fail(&err);
                    }
                    if self.broken.load(Ordering::Acquire) {
                        for item in remaining.drain(..) {
                            item.fail(&err);
                        }
                        return;
                    }
                }
            }
        }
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
        seq.note_emitted(&emitted);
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

    fn seed_drafts_for(&mut self, seq: &ActiveSeq) {
        let Some(seed) = self.ext.seed_drafts else {
            return;
        };
        let Some(speculator) = &self.speculator else {
            return;
        };
        let Ok(guard) = speculator.lock() else {
            return;
        };
        let max_k = guard.config().max_spec.clamp(1, MAX_SUFFIX_K as usize);
        let mut drafts: Vec<u32>;
        let source;
        if let Some(template) = &seq.template
            && let Some(draft) = template.match_tail(&seq.tail)
            && !draft.is_empty()
        {
            drafts = draft.to_vec();
            source = HM_DRAFT_SOURCE_TEMPLATE;
        } else if let Some(plan) = guard.query(seq.scope, &seq.tail) {
            if plan.draft_tokens.is_empty() {
                return;
            }
            drafts = plan.draft_tokens;
            source = HM_DRAFT_SOURCE_SUFFIX;
        } else {
            return;
        }
        drop(guard);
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

    fn admit_pending(
        &mut self,
        active: &mut Vec<ActiveSeq>,
        pending_cancels: &mut Vec<PendingCancel>,
    ) {
        self.expire_parked();
        while active.len() < self.max_batch_seqs {
            if self.broken.load(Ordering::Acquire) {
                break;
            }
            if !pending_cancels.is_empty() {
                break;
            }
            let Some(mut job) = self.queue.pop() else {
                break;
            };
            let request = job.request.clone();
            let cancel = request.cancel.clone();
            if cancel.load(Ordering::Acquire)
                || !job.sink.authorized()
                || job.purge_gen < self.queue.user_purge_gen(request.user_id)
            {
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
                    if let Some(new_lease) = job.lease.take() {
                        new_lease.release();
                    }
                    job.lease = parked.lease;
                    resumed_seq_id = Some(parked.seq_id);
                    matched_prefix = Some(prefix_len);
                    emitted_base = parked.emitted_total;
                } else {
                    self.orphan_cancels.push((parked.seq_id, parked.last_pos));
                    drop(parked.lease);
                }
            }
            let resumed = resumed_seq_id.is_some();
            let seq_id = match resumed_seq_id {
                Some(id) => id,
                None => {
                    let id = self.next_seq_id;
                    self.next_seq_id = self.next_seq_id.wrapping_add(1).max(1);
                    id
                }
            };
            if request.scope_hash != 0 {
                let scopes = self.user_scopes.entry(request.user_id).or_default();
                if !scopes.contains(&request.scope_hash) {
                    if scopes.len() >= MAX_TRACKED_SCOPES_PER_USER {
                        if resumed {
                            let pos = matched_prefix.unwrap_or(0).saturating_sub(1) as u32;
                            let item = PendingCancel {
                                seq_id,
                                pos,
                                completion: job.completion.take(),
                                result: Err(BackendError::Rejected(
                                    "per-user scope tracking capacity exceeded".to_owned(),
                                )),
                            };
                            drop(job);
                            pending_cancels.push(item);
                        } else {
                            Self::complete(
                                job,
                                Err(BackendError::Rejected(
                                    "per-user scope tracking capacity exceeded".to_owned(),
                                )),
                            );
                        }
                        continue;
                    }
                    scopes.insert(request.scope_hash);
                }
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
                        completion: job.completion.take(),
                        result: Err(err),
                    };
                    drop(job);
                    pending_cancels.push(item);
                } else {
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
                let start = input_len.saturating_sub(4096);
                guard.commit_tokens(scope, &request.input_tokens[start..]);
            }
            let session_key = session.as_ref().map(|sreq| sreq.key);
            let park_on_finish = session.as_ref().is_some_and(|sreq| sreq.park_on_finish);
            let session_hasher = session.as_ref().map(|_| {
                let mut hasher = SessionHasher::new(request.scope_hash);
                hasher.extend(&request.input_tokens);
                hasher
            });
            let tail_start = input_len.saturating_sub(64);
            let tail = request.input_tokens[tail_start..].to_vec();
            let template = request.template.clone();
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
                prefill_offset: 0,
                prefill: PrefillState::New,
                prefill_since: self.next_step_id,
                resumed,
                last_token_id,
                last_pos,
                next_index: 0,
                count: 0,
                touched_engine,
                terminal: None,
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
            let releases = chunk.iter().any(|&(id, _)| self.vision.owns(id));
            let Ok(step_id) = self.peek_step_id() else {
                if releases {
                    self.broken.store(true, Ordering::Release);
                }
                return;
            };
            self.batch.reset(step_id, chunk.len(), 0);
            for (index, &(seq_id, pos)) in chunk.iter().enumerate() {
                let slot = &mut self.batch.batch.slots[index];
                *slot = HmStepSlot::empty();
                slot.seq_id = seq_id;
                slot.pos = pos;
                slot.kind = HM_STEP_KIND_CANCEL;
            }
            self.batch.batch.n_slots = chunk.len() as u32;
            let status = Self::call_engine_step(
                &self.engine,
                &self.batch.batch,
                self.fabric_gate.begin_step(),
                &self.broken,
                &mut self.next_step_id,
                &mut self.ema,
                StepTiming::None,
                discard_token_callback,
                std::ptr::null_mut(),
            );
            if releases {
                self.finish_vision_cancel(status.is_ok());
            }
        }
    }

    fn apply_track(seq: &mut ActiveSeq, track: &SeqTrack, is_decode: bool) {
        seq.touched_engine = true;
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
            if seq.prefill == PrefillState::Done && seq.terminal.is_none() {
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
        for slot_index in 0..self.decode_indices.len() {
            let seq_index = self.decode_indices[slot_index];
            self.seed_drafts_for(&active[seq_index]);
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
        self.pack_staged_cancels(pending_cancels);
        self.sink_ctx.prepare(
            step_id,
            self.decode_indices.iter().map(|&index| &active[index]),
        );
        let ctx_ptr = std::ptr::addr_of_mut!(self.sink_ctx).cast::<c_void>();
        let status = Self::call_engine_step(
            &self.engine,
            &self.batch.batch,
            self.fabric_gate.begin_step(),
            &self.broken,
            &mut self.next_step_id,
            &mut self.ema,
            StepTiming::Decode,
            batch_token_callback,
            ctx_ptr,
        );
        if let Err(status) = status {
            let err = BackendError::Rejected(format!("kernel backend status {status}"));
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

    fn vision_interrupted(&self, seq: &ActiveSeq) -> bool {
        if self.broken.load(Ordering::Acquire)
            || seq.cancel.load(Ordering::Acquire)
            || !seq.job.sink.authorized()
        {
            return true;
        }
        let queue = self.queue.lock();
        queue.closed || !queue.controls.is_empty()
    }

    fn run_vision_slice(&mut self, seq: &mut ActiveSeq, slice: HmVisionSliceFn) {
        let _guard = self.fabric_gate.begin_step();
        // A purge or cancellation may have arrived while waiting for the fabric.
        if self.vision_interrupted(seq) {
            return;
        }
        let mut cursor = self.vision.cursor(seq.seq_id);
        let mut ready = u32::MAX;
        // SAFETY: the worker owns the engine. Neither output escapes this synchronous call.
        let status = unsafe { slice(self.engine.ctx, seq.seq_id, &mut cursor, &mut ready) };
        if status != 0 {
            if status_is_fatal(status) || self.vision.owns(seq.seq_id) {
                self.broken.store(true, Ordering::Release);
            }
            seq.terminal = Some(Err(BackendError::Rejected(format!(
                "hm_engine_vision_slice failed with status {status}"
            ))));
        } else if !self.vision.advance(seq.seq_id, cursor, ready) {
            self.broken.store(true, Ordering::Release);
            seq.terminal = Some(Err(BackendError::Rejected(
                "invalid vision cursor or readiness".to_owned(),
            )));
        } else {
            // Vision calls consume a scheduling turn without advancing engine step IDs.
            seq.prefill_since = self.next_step_id;
        }
    }

    fn prefill_chunk(&self, seq: &ActiveSeq, cap: usize) -> usize {
        let chunk = seq.prefill_tail().len().min(cap).max(1);
        if self.vision_slice.is_none() || seq.job.request.images.is_empty() {
            return chunk;
        }
        // A staged image must be the only placeholder consumed by this step.
        seq.prefill_tail()[..chunk]
            .iter()
            .position(|&token| token == IMAGE_TOKEN_ID)
            .unwrap_or(chunk)
            .max(1)
    }

    /// Rotate by time waiting for a chunk. New arrivals win ties, but cannot
    /// keep overtaking an older continuation as sequence IDs increase.
    fn choose_prefill(&self, active: &[ActiveSeq]) -> Option<usize> {
        active
            .iter()
            .enumerate()
            .filter(|(_, seq)| {
                seq.prefill != PrefillState::Done
                    && seq.terminal.is_none()
                    && (self.vision.available_to(seq.seq_id) || !seq.at_image())
            })
            .min_by_key(|(_, seq)| {
                let started = seq.prefill_offset != 0 || self.vision.owns(seq.seq_id);
                (seq.prefill_since, started, seq.seq_id)
            })
            .map(|(index, _)| index)
    }

    fn dispatch_prefill(
        &mut self,
        seq: &ActiveSeq,
        pending: &mut Vec<PendingCancel>,
        timing: StepTiming,
    ) -> Option<Result<(), c_int>> {
        let guard = self.fabric_gate.begin_step();
        let attaching = self.vision_slice.is_some() && seq.at_image();
        if attaching && !self.vision.ready(seq.seq_id) {
            // Never let the synchronous native path encode an unstaged image.
            self.broken.store(true, Ordering::Release);
        }
        if attaching && self.vision_interrupted(seq) {
            pending.append(&mut self.staged_cancels);
            return None;
        }
        let status = Self::call_engine_step(
            &self.engine,
            &self.batch.batch,
            guard,
            &self.broken,
            &mut self.next_step_id,
            &mut self.ema,
            timing,
            batch_token_callback,
            std::ptr::addr_of_mut!(self.sink_ctx).cast::<c_void>(),
        );
        if attaching && status.is_ok() {
            self.vision.clear();
        }
        Some(status)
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
        chosen: usize,
    ) {
        let Some(stage) = self.ext.stage_prefill_tokens else {
            return;
        };
        self.decode_indices.clear();
        for (index, seq) in active.iter().enumerate() {
            if index != chosen && seq.prefill == PrefillState::Done && seq.terminal.is_none() {
                self.decode_indices.push(index);
                if self.decode_indices.len() + 1 == HM_STEP_MAX_SLOTS {
                    break;
                }
            }
        }
        if self.decode_indices.is_empty() {
            return;
        }
        self.decode_indices
            .sort_by_key(|&index| (active[index].cohort, index));
        for slot_index in 0..self.decode_indices.len() {
            let seq_index = self.decode_indices[slot_index];
            self.seed_drafts_for(&active[seq_index]);
        }
        let seq_id = active[chosen].seq_id;
        let prefix_tokens = active[chosen].prefix_tokens;
        let total = active[chosen].total;
        let offset = active[chosen].prefill_offset;
        let request_cap = active[chosen].job.request.prefill_chunk as usize;
        let n_decode = self.decode_indices.len();
        let remaining = total.saturating_sub(offset);
        let chunk_cap = self
            .budget_chunk(remaining.min(active[chosen].prefill_row_cap(n_decode)))
            .min(request_cap.max(1));
        let chunk = self.prefill_chunk(&active[chosen], chunk_cap);
        let step_id = match self.peek_step_id() {
            Ok(step_id) => step_id,
            Err(err) => {
                active[chosen].terminal = Some(Err(err.clone()));
                for &index in &self.decode_indices {
                    active[index].terminal = Some(Err(err.clone()));
                }
                self.decode_indices.clear();
                return;
            }
        };
        let last = offset + chunk == total;
        self.batch.reset(step_id, 1 + n_decode, 0);
        self.batch.batch.n_slots = (1 + n_decode) as u32;
        {
            let slot = &mut self.batch.batch.slots[0];
            *slot = HmStepSlot::empty();
            slot.seq_id = seq_id;
            // `prefix_tokens + offset <= gen_start <= u32::MAX` was checked above.
            slot.pos = (prefix_tokens + offset) as u32;
            slot.token_offset = 0;
            slot.token_count = chunk as u16;
            slot.kind = HM_STEP_KIND_PREFILL;
            let mut flags = 0u8;
            if offset == 0 && !active[chosen].resumed {
                flags |= HM_STEP_FLAG_FIRST_PREFILL;
            }
            if last {
                flags |= HM_STEP_FLAG_LAST_CHUNK | HM_STEP_FLAG_EMIT;
            }
            slot.flags = flags;
        }
        self.mixed_tokens.clear();
        {
            let request = &active[chosen].job.request;
            let tail = &request.input_tokens[prefix_tokens..];
            self.mixed_tokens
                .extend_from_slice(&tail[offset..offset + chunk]);
        }
        for slot_index in 0..n_decode {
            let seq_index = self.decode_indices[slot_index];
            let seq = &active[seq_index];
            self.mixed_tokens.push(seq.last_token_id);
            let decode_slot = &mut self.batch.batch.slots[1 + slot_index];
            *decode_slot = HmStepSlot::empty();
            decode_slot.seq_id = seq.seq_id;
            decode_slot.pos = seq.last_pos;
            decode_slot.token_offset = (chunk + slot_index) as u16;
            decode_slot.token_count = 1;
            decode_slot.kind = HM_STEP_KIND_DECODE;
            decode_slot.flags = HM_STEP_FLAG_EMIT;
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
            self.decode_indices.clear();
            return;
        }
        self.batch.batch.flags |= HM_BATCH_FLAG_PREFILL_RING;
        self.batch.batch.token_ring_slot = HM_PREFILL_RING_SLOT;
        self.batch.batch.token_ring_offset = 0;
        self.batch.batch.token_ring_count = ring_count;
        self.pack_staged_cancels(pending_cancels);
        self.sink_ctx.prepare(
            step_id,
            std::iter::once(&active[chosen])
                .chain(self.decode_indices.iter().map(|&index| &active[index])),
        );
        let Some(status) = self.dispatch_prefill(
            &active[chosen],
            pending_cancels,
            StepTiming::MixedPrefill { tokens: chunk },
        ) else {
            return;
        };
        if let Err(status) = status {
            let err = BackendError::Rejected(format!("kernel backend status {status}"));
            self.fail_staged_cancels(&err);
            self.abort_work(active, err);
            self.decode_indices.clear();
            return;
        }
        self.complete_staged_cancels();
        active[chosen].advance_prefill(chunk, self.next_step_id, false);
        Self::apply_track(&mut active[chosen], &self.sink_ctx.seqs[0], false);
        self.commit_slot_emitted(&mut active[chosen], 0);
        for slot_index in 0..n_decode {
            let seq_index = self.decode_indices[slot_index];
            Self::apply_track(
                &mut active[seq_index],
                &self.sink_ctx.seqs[1 + slot_index],
                true,
            );
            self.commit_slot_emitted(&mut active[seq_index], 1 + slot_index);
        }
        self.decode_indices.clear();
    }

    fn run_prefill_batch(
        &mut self,
        active: &mut Vec<ActiveSeq>,
        pending_cancels: &mut Vec<PendingCancel>,
        chosen: usize,
        has_decode: bool,
    ) {
        let seq_id = active[chosen].seq_id;
        let prefix_tokens = active[chosen].prefix_tokens;
        let total = active[chosen].total;
        let offset = active[chosen].prefill_offset;
        let request_cap = active[chosen].job.request.prefill_chunk as usize;
        let use_ring = self.ext.stage_prefill_tokens.is_some();
        let remaining = total.saturating_sub(offset);
        let full_chunk =
            !has_decode && active[chosen].prefill != PrefillState::Budgeted && use_ring;
        let chunk_cap = if use_ring {
            if full_chunk {
                self.solo_prefill_chunk
            } else {
                self.budget_chunk(remaining).min(request_cap.max(1))
            }
        } else {
            HM_STEP_INLINE_TOKENS
        };
        let cap = chunk_cap.min(active[chosen].prefill_row_cap(0));
        let chunk = self.prefill_chunk(&active[chosen], cap);
        let step_id = match self.peek_step_id() {
            Ok(step_id) => step_id,
            Err(err) => {
                active[chosen].terminal = Some(Err(err));
                return;
            }
        };
        let last = offset + chunk == total;
        let can_yoco = active[chosen].prefill == PrefillState::Yoco
            || (full_chunk
                && active[chosen].job.request.images.is_empty()
                && pending_cancels.is_empty()
                && (last || (active.len() == 1 && self.queue.is_empty())));
        let inline_count = if use_ring { 0 } else { chunk };
        self.batch.reset(step_id, 1, inline_count);
        self.batch.batch.n_slots = 1;
        {
            let slot = &mut self.batch.batch.slots[0];
            *slot = HmStepSlot::empty();
            slot.seq_id = seq_id;
            // `prefix_tokens + offset <= gen_start <= u32::MAX` was checked above.
            slot.pos = (prefix_tokens + offset) as u32;
            slot.token_offset = 0;
            slot.token_count = chunk as u16;
            slot.kind = HM_STEP_KIND_PREFILL;
            let mut flags = 0u8;
            if offset == 0 && !active[chosen].resumed {
                flags |= HM_STEP_FLAG_FIRST_PREFILL;
            }
            if last {
                flags |= HM_STEP_FLAG_LAST_CHUNK | HM_STEP_FLAG_EMIT;
            }
            slot.flags = flags;
            if can_yoco {
                slot.total_prompt_tokens = active[chosen].gen_start;
                slot.late_flags = HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
            }
        }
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
                    "hm_engine_stage_prefill_tokens failed with status {status}"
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
        self.pack_staged_cancels(pending_cancels);
        self.sink_ctx
            .prepare(step_id, std::iter::once(&active[chosen]));
        let Some(status) = self.dispatch_prefill(
            &active[chosen],
            pending_cancels,
            StepTiming::Prefill { tokens: chunk },
        ) else {
            return;
        };
        if let Err(status) = status {
            let err = BackendError::Rejected(format!("kernel backend status {status}"));
            self.fail_staged_cancels(&err);
            self.abort_work(active, err);
            return;
        }
        self.complete_staged_cancels();
        active[chosen].advance_prefill(chunk, self.next_step_id, can_yoco);
        Self::apply_track(&mut active[chosen], &self.sink_ctx.seqs[0], false);
        self.commit_slot_emitted(&mut active[chosen], 0);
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
        let mut prefer_prefill = false;
        loop {
            while let Some(control) = self.queue.pop_control() {
                match control {
                    QueueControl::PurgeUser {
                        user_id,
                        target_gen,
                        drained_scopes,
                        ack,
                    } => {
                        for scope_hash in drained_scopes {
                            if scope_hash != 0 {
                                self.user_scopes
                                    .entry(user_id)
                                    .or_default()
                                    .insert(scope_hash);
                            }
                        }
                        let stale = self.queue.drain_stale_pending(user_id, target_gen);
                        for job in &stale {
                            if job.request.scope_hash != 0 {
                                self.user_scopes
                                    .entry(user_id)
                                    .or_default()
                                    .insert(job.request.scope_hash);
                            }
                        }
                        fail_jobs(stale, BackendError::Cancelled);
                        for seq in active.iter_mut() {
                            if seq.job.request.user_id == user_id && seq.job.purge_gen < target_gen
                            {
                                if seq.job.request.scope_hash != 0 {
                                    self.user_scopes
                                        .entry(user_id)
                                        .or_default()
                                        .insert(seq.job.request.scope_hash);
                                }
                                seq.park_on_finish = false;
                                if seq.terminal.is_none() {
                                    seq.terminal = Some(Err(BackendError::Cancelled));
                                }
                            }
                        }
                        self.drain_terminals(&mut active, &mut pending_cancels);
                        let removed = self.purge_parked_user(user_id);
                        if !pending_cancels.is_empty() && !self.broken.load(Ordering::Acquire) {
                            self.execute_cancels(&mut pending_cancels);
                        }
                        let cancels = std::mem::take(&mut self.orphan_cancels);
                        if !cancels.is_empty() && !self.broken.load(Ordering::Acquire) {
                            self.send_cancel_only(&cancels);
                        }
                        let mut purge_ok = !self.broken.load(Ordering::Acquire);
                        let scopes: Vec<u64> = self
                            .user_scopes
                            .get(&user_id)
                            .map(|set| set.iter().copied().collect())
                            .unwrap_or_default();
                        if !scopes.is_empty() {
                            if self.set_seq_images_scoped.is_some() && self.purge_scope.is_none() {
                                self.broken.store(true, Ordering::Release);
                                purge_ok = false;
                            } else if let Some(purge_scope) = self.purge_scope {
                                // A purge is atomic from the owner's point of view. Keep
                                // *all* scopes on any error, including earlier successes,
                                // so a retry obtains a full set of acknowledgements.
                                let acknowledged = scopes.into_iter().all(|scope| {
                                    // SAFETY: this worker owns the engine for this call.
                                    scope == 0
                                        || unsafe { purge_scope(self.engine.ctx, scope) } == 0
                                });
                                if acknowledged {
                                    // Native purge wipes shared scratch, including a different
                                    // authorized owner's in-flight image. Restart it from zero.
                                    self.vision.clear();
                                    self.user_scopes.remove(&user_id);
                                } else {
                                    self.broken.store(true, Ordering::Release);
                                    purge_ok = false;
                                }
                            } else {
                                self.user_scopes.remove(&user_id);
                            }
                        }
                        let _ = ack.send(PurgeAck {
                            removed,
                            ok: purge_ok,
                        });
                    }
                }
            }
            if !self.orphan_cancels.is_empty() {
                let cancels = std::mem::take(&mut self.orphan_cancels);
                self.send_cancel_only(&cancels);
            }
            self.expire_parked();
            if self.queue.is_closed() {
                self.fail_everything(&mut active, &mut pending_cancels, BackendError::Unavailable);
                for job in self.queue.take_all() {
                    Self::complete(job, Err(BackendError::Unavailable));
                }
                return;
            }
            if self.broken.load(Ordering::Acquire) {
                self.fail_everything(&mut active, &mut pending_cancels, BackendError::Unavailable);
                for job in self.queue.take_pending() {
                    Self::complete(job, Err(BackendError::Unavailable));
                }
                let _ = self.queue.wait_until_work_or_closed(None);
                continue;
            }
            for seq in active.iter_mut() {
                if seq.terminal.is_none()
                    && (seq.cancel.load(Ordering::Acquire) || !seq.job.sink.authorized())
                {
                    seq.terminal = Some(Err(BackendError::Cancelled));
                }
            }
            self.drain_terminals(&mut active, &mut pending_cancels);
            // A cancel packed into a later text batch cannot release scratch
            // before a new owner calls the independent slice ABI.
            if pending_cancels
                .iter()
                .any(|item| self.vision.owns(item.seq_id))
            {
                self.execute_cancels(&mut pending_cancels);
                continue;
            }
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
                let timeout = if self.parked.is_empty() {
                    None
                } else {
                    Some(self.session_ttl.min(Duration::from_secs(1)))
                };
                let _ = self.queue.wait_until_work_or_closed(timeout);
                continue;
            }
            let Some(chosen) = self.choose_prefill(&active) else {
                self.run_decode_batch(&mut active, &mut pending_cancels);
                continue;
            };
            let has_decode = active
                .iter()
                .any(|seq| seq.prefill == PrefillState::Done && seq.terminal.is_none());
            let seq = &active[chosen];
            let yoco = seq.prefill == PrefillState::Yoco;
            let slice = self
                .vision_slice
                .filter(|_| seq.at_image() && !self.vision.ready(seq.seq_id));
            // A protected continuation must remain the only slot in its step.
            let cancel_first = (yoco || slice.is_some()) && !pending_cancels.is_empty();
            let mixed = has_decode
                && !yoco
                && slice.is_none()
                && self.mixed_batch_enabled
                && self.ext.stage_prefill_tokens.is_some();
            if mixed {
                self.run_mixed_batch(&mut active, &mut pending_cancels, chosen);
                prefer_prefill = true;
            } else if has_decode && (!prefer_prefill || cancel_first) {
                self.run_decode_batch(&mut active, &mut pending_cancels);
                prefer_prefill = true;
            } else if cancel_first {
                self.execute_cancels(&mut pending_cancels);
            } else if let Some(slice) = slice {
                self.run_vision_slice(&mut active[chosen], slice);
                prefer_prefill = false;
            } else {
                self.run_prefill_batch(&mut active, &mut pending_cancels, chosen, has_decode);
                prefer_prefill = false;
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
        self.prefix_cache_enabled
            && (self.ext.attach_prefix.is_some() || self.attach_prefix_ex.is_some())
    }

    fn emits_token_text(&self) -> bool {
        !self.text_mode
    }

    fn attach_speculator(&self, speculator: Arc<Mutex<SuffixSpeculator>>) {
        if let Ok(mut guard) = self.speculator.lock() {
            *guard = Some(speculator);
        }
    }

    fn fabric_gate(&self) -> Option<Arc<FabricGate>> {
        Some(self.fabric_gate.clone())
    }

    fn purge_sessions(&self, user_id: u32) -> usize {
        let started = self
            .worker
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false);
        if !started {
            let (_target_gen, stale) = self.queue.bump_and_drain_pending(user_id);
            fail_jobs(stale, BackendError::Cancelled);
            return 0;
        }
        let (ack, rx) = std::sync::mpsc::channel();
        let (pushed, stale) = self.queue.push_purge_user(user_id, ack);
        fail_jobs(stale, BackendError::Cancelled);
        if pushed.is_err() {
            self.broken.store(true, Ordering::Release);
            return 0;
        }
        // Wait up to 30 s for one in-flight long prefill step to drain and
        // confirm rank-0 scope purge; if the worker never acknowledges or any
        // scope purge returns nonzero, fail closed so subsequent requests
        // cannot reuse unpurged cached state.
        match rx.recv_timeout(Duration::from_secs(30)) {
            Ok(PurgeAck { removed, ok }) => {
                if !ok {
                    self.broken.store(true, Ordering::Release);
                }
                removed
            }
            Err(_) => {
                self.broken.store(true, Ordering::Release);
                0
            }
        }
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

    fn vision_slice(
        &self,
        setting: Option<&std::ffi::OsStr>,
        scoped: bool,
        has_shard: bool,
    ) -> Result<Option<HmVisionSliceFn>, String> {
        match setting.map(std::ffi::OsStr::to_str) {
            None | Some(Some("0")) => Ok(None),
            Some(Some("1")) if scoped && has_shard => {
                self.required_symbol(c"hm_engine_vision_slice").map(Some)
            }
            Some(Some("1")) => Err(
                "vision slicing requires a vision shard, scoped image binding and scope purge"
                    .to_owned(),
            ),
            _ => Err("HALOMESH_VISION_SLICING must be 0 or 1".to_owned()),
        }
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
            seed_drafts: lib.optional_symbol(c"hm_engine_seed_drafts")?,
            set_text_mode: lib.optional_symbol(c"hm_engine_set_text_mode")?,
        };
        let attach_prefix_ex: Option<AttachPrefixExFn> =
            lib.optional_symbol(c"hm_engine_attach_prefix_ex")?;
        let set_seq_images_scoped: Option<HmSetSeqImagesScopedFn> =
            lib.optional_symbol(c"hm_engine_set_seq_images_scoped")?;
        let purge_scope: Option<HmPurgeScopeFn> = lib.optional_symbol(c"hm_engine_purge_scope")?;
        if set_seq_images_scoped.is_some() != purge_scope.is_some() {
            return Err(
                "runtime ABI skew: hm_engine_set_seq_images_scoped and hm_engine_purge_scope must both be present or both be absent"
                    .to_owned(),
            );
        }
        let vision_slice = lib.vision_slice(
            std::env::var_os("HALOMESH_VISION_SLICING").as_deref(),
            set_seq_images_scoped.is_some() && purge_scope.is_some(),
            config.vision_shard.is_some(),
        )?;
        let prefix_cache_enabled = ext.attach_prefix.is_some() || attach_prefix_ex.is_some();
        let token_id_mode = ext.set_text_mode.is_some();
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
        };
        if let Some(attach_prefix_ex) = attach_prefix_ex {
            inner = inner.with_attach_prefix_ex(attach_prefix_ex);
        }
        if let Some(set_seq_images_scoped) = set_seq_images_scoped {
            inner = inner.with_set_seq_images_scoped(set_seq_images_scoped);
        }
        if let Some(purge_scope) = purge_scope {
            inner = inner.with_purge_scope(purge_scope);
        }
        if let Some(slice) = vision_slice {
            inner = inner.with_vision_slice(slice);
        }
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

    fn emits_token_text(&self) -> bool {
        self.inner.emits_token_text()
    }

    fn attach_speculator(&self, speculator: Arc<Mutex<SuffixSpeculator>>) {
        self.inner.attach_speculator(speculator);
    }

    fn fabric_gate(&self) -> Option<Arc<FabricGate>> {
        self.inner.fabric_gate()
    }

    fn purge_sessions(&self, user_id: u32) -> usize {
        self.inner.purge_sessions(user_id)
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
pub const ARMOR_FAIL_PRERAIL_DENIED: u32 = 7;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArmorError {
    Unavailable,
    Failed(String),
    TimedOut,
    OverTokenBudget(String),
    AmbiguousHistory(String),
    PreRailDenied,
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
            Self::PreRailDenied => ARMOR_FAIL_PRERAIL_DENIED,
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
        HM_ARMOR_ERR_PRERAIL_DENIED => ArmorError::PreRailDenied,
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

struct ArmorCallStrings {
    tools: Vec<CString>,
    arguments: Vec<CString>,
}

impl ArmorCallStrings {
    fn new(calls: &[ArmorCall]) -> Result<Self, ArmorError> {
        // A parallel tool group has a single prompt and a single token budget.
        if calls.len() > HM_ARMOR_MAX_CHOICE_CALLS {
            return Err(ArmorError::OverTokenBudget(format!(
                "too_many_calls: {} calls exceed single-pass cap {HM_ARMOR_MAX_CHOICE_CALLS}",
                calls.len()
            )));
        }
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
        if cancel.is_cancelled() {
            return Err(ArmorError::Cancelled);
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(ArmorError::TimedOut);
        }
        let timeout_ms = u32::try_from(remaining.as_millis().max(1)).unwrap_or(u32::MAX);
        let strings = ArmorCallStrings::new(&job.calls)?;
        let c_calls = strings.c_calls();
        let mut verdicts = vec![
            HmArmorCallVerdict {
                verdict: -1,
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
        if cancel.is_cancelled() {
            return Err(ArmorError::Cancelled);
        }
        let strings = ArmorCallStrings::new(&job.calls)?;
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

#[path = "audio_resync.rs"]
pub mod audio_resync;
#[path = "audio_route.rs"]
pub mod audio_route;
#[path = "audio_stream.rs"]
pub mod audio_stream;
#[path = "audio_transport.rs"]
pub mod audio_transport;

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

    fn transcribe_with_language(
        &self,
        user_id: u32,
        model: &str,
        filename: &str,
        bytes: &[u8],
        _language: Option<&str>,
    ) -> Result<AudioResult, AudioError> {
        self.transcribe(user_id, model, filename, bytes)
    }

    fn is_available(&self) -> bool {
        true
    }

    /// Explicit request path carrying language, transcript mode, and upload
    /// metadata. Backends that cannot honor those options fail closed instead
    /// of silently dropping them.
    fn transcribe_with_options(
        &self,
        _request: audio_stream::AudioRequest,
    ) -> Result<AudioResult, AudioError> {
        Err(AudioError::Failed(
            "audio backend does not support explicit stream options".to_owned(),
        ))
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
    worker_gate: audio_stream::AudioWorkerGate,
    _lib: DlLibrary,
}

// SAFETY: the legacy v1 worker handle is non-thread-safe and every call holds
// this instance's `worker_gate`; each node owns its own handle/gate (there is
// no gateway-global lock), and the library stays loaded until `Drop` runs
// after the last caller.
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
            worker_gate: audio_stream::AudioWorkerGate::new(),
            _lib: lib,
        })
    }
}

impl AudioBackend for LiveAudioBackend {
    fn transcribe(
        &self,
        user_id: u32,
        model: &str,
        filename: &str,
        bytes: &[u8],
    ) -> Result<AudioResult, AudioError> {
        self.transcribe_with_language(user_id, model, filename, bytes, None)
    }

    fn transcribe_with_language(
        &self,
        _user_id: u32,
        _model: &str,
        _filename: &str,
        bytes: &[u8],
        language: Option<&str>,
    ) -> Result<AudioResult, AudioError> {
        if bytes.is_empty() {
            return Err(AudioError::Failed("audio upload is empty".to_owned()));
        }
        let lang_cstr = match language.map(str::trim).filter(|lang| !lang.is_empty()) {
            Some(lang) => {
                if lang.len() > 32 || !lang.bytes().all(|b| b.is_ascii_graphic()) {
                    return Err(AudioError::Failed("invalid audio language code".to_owned()));
                }
                Some(c_string(lang, "audio language").map_err(AudioError::Failed)?)
            }
            None => None,
        };
        let _guard = self.worker_gate.enter().map_err(AudioError::Failed)?;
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
            language: lang_cstr
                .as_ref()
                .map_or(std::ptr::null(), |lang| lang.as_ptr()),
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
    mod vision_slice_tests;
    use super::*;
    use std::sync::atomic::AtomicI32;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum ProbeEvent {
        Scoped(u32, u64),
        Purged(u64),
        Step(u32),
    }

    struct ProbeState {
        scoped: Mutex<Vec<(u32, u64)>>,
        purged: Mutex<Vec<u64>>,
        events: Mutex<Vec<ProbeEvent>>,
        indices: Mutex<HashMap<u32, u32>>,
        purge_status: AtomicI32,
        block_first: bool,
        step_calls: AtomicU64,
        started: Mutex<bool>,
        started_cv: Condvar,
        released: Mutex<bool>,
        released_cv: Condvar,
    }

    impl ProbeState {
        fn new(block_first: bool) -> Self {
            Self {
                scoped: Mutex::new(Vec::new()),
                purged: Mutex::new(Vec::new()),
                events: Mutex::new(Vec::new()),
                indices: Mutex::new(HashMap::new()),
                purge_status: AtomicI32::new(0),
                block_first,
                step_calls: AtomicU64::new(0),
                started: Mutex::new(false),
                started_cv: Condvar::new(),
                released: Mutex::new(false),
                released_cv: Condvar::new(),
            }
        }
    }

    struct ProbeSink;

    impl TokenSink for ProbeSink {
        fn emit(&self, _token_id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
            true
        }
    }

    fn probe_image() -> ImageRecord {
        ImageRecord {
            digest: [9u8; 32],
            media_type: "image/png".to_owned(),
            data: vec![1, 2, 3, 4],
            detail: None,
        }
    }

    fn probe_request(user_id: u32, scope_hash: u64, image: ImageRecord) -> BatchRequest {
        BatchRequest {
            user_id,
            scope_hash,
            model: "probe-model".to_owned(),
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
            images: vec![image],
            session: None,
            template: None,
            prefix_boundaries: Vec::new(),
            system_tools_page: None,
        }
    }

    unsafe extern "C" fn probe_step(
        ctx: *mut c_void,
        batch: *const HmStepBatch,
        cb: HmTokenCb,
        user_data: *mut c_void,
    ) -> c_int {
        let state = unsafe { &*(ctx as *const ProbeState) };
        let batch = unsafe { &*batch };
        let has_work =
            (0..batch.n_slots as usize).any(|idx| batch.slots[idx].kind != HM_STEP_KIND_CANCEL);
        if !has_work {
            return 0;
        }
        let call = state.step_calls.fetch_add(1, Ordering::AcqRel);
        if call == 0 && state.block_first {
            {
                let mut started = state.started.lock().expect("started");
                *started = true;
                state.started_cv.notify_all();
            }
            let mut released = state.released.lock().expect("released");
            while !*released {
                released = state.released_cv.wait(released).expect("release wait");
            }
        }
        let flags = if call == 0 && state.block_first {
            0
        } else {
            HM_TOKEN_FLAG_FINAL
        };
        for idx in 0..batch.n_slots as usize {
            let slot = batch.slots[idx];
            if slot.kind == HM_STEP_KIND_CANCEL {
                continue;
            }
            state
                .events
                .lock()
                .expect("events")
                .push(ProbeEvent::Step(slot.seq_id));
            let index = {
                let mut indices = state.indices.lock().expect("indices");
                let entry = indices.entry(slot.seq_id).or_insert(0);
                let value = *entry;
                *entry += 1;
                value
            };
            let event = HmTokenEvent {
                seq_id: slot.seq_id,
                token_id: 7,
                index,
                flags,
                step_id: batch.step_id,
                text: std::ptr::null(),
                text_len: 0,
                slot_index: idx as u32,
            };
            if unsafe { cb(user_data, &event) } != 0 {
                return 9;
            }
        }
        0
    }

    unsafe extern "C" fn probe_set_images_scoped(
        ctx: *mut c_void,
        seq_id: u32,
        scope_hash: u64,
        _images: *const HmRuntimeImage,
        _n_images: u32,
    ) -> c_int {
        let state = unsafe { &*(ctx as *const ProbeState) };
        state
            .scoped
            .lock()
            .expect("scoped")
            .push((seq_id, scope_hash));
        state
            .events
            .lock()
            .expect("events")
            .push(ProbeEvent::Scoped(seq_id, scope_hash));
        0
    }

    unsafe extern "C" fn probe_purge_scope(ctx: *mut c_void, scope_hash: u64) -> c_int {
        let state = unsafe { &*(ctx as *const ProbeState) };
        state.purged.lock().expect("purged").push(scope_hash);
        state
            .events
            .lock()
            .expect("events")
            .push(ProbeEvent::Purged(scope_hash));
        state.purge_status.load(Ordering::Acquire)
    }

    fn probe_backend(state: &ProbeState) -> Arc<FfiBackend> {
        let ctx = (state as *const ProbeState as *mut ProbeState).cast::<c_void>();
        // SAFETY: `state` outlives the backend in every test below; callbacks
        // only touch `ProbeState` fields and never unwind across FFI.
        Arc::new(
            unsafe { FfiBackend::new(ctx, probe_step) }
                .with_set_seq_images_scoped(probe_set_images_scoped)
                .with_purge_scope(probe_purge_scope),
        )
    }

    #[test]
    fn positive_fatal_engine_status_codes_are_recognized() {
        for status in [2, 4, 9, 10] {
            assert!(
                status_is_fatal(status),
                "engine status {status} must be fatal"
            );
        }
        assert!(!status_is_fatal(0));
    }

    #[test]
    fn prefix_scope_hash_never_returns_zero_sentinel() {
        for user in 0..128u32 {
            for model_idx in 0..64u64 {
                let model_id = model_scope_id(&format!("probe-model-{model_idx}"));
                let mut tokenizer = [0u8; 32];
                tokenizer[0] = user as u8;
                tokenizer[1] = model_idx as u8;
                assert_ne!(
                    prefix_scope_hash(user, model_id, &tokenizer),
                    0,
                    "scope hash must never collide with the 0 disabled sentinel"
                );
            }
        }
    }

    #[test]
    fn purge_queue_scrub_cancels_active_and_queued_before_scope_purge() {
        let state = Box::new(ProbeState::new(true));
        let backend = probe_backend(&state);
        let image = probe_image();
        let (tx_a, rx_a) = std::sync::mpsc::channel();
        let (tx_b, rx_b) = std::sync::mpsc::channel();

        Backend::submit_async(
            backend.clone(),
            DispatchTicket { _private: () },
            Arc::new(probe_request(11, 0xAAAA_1111_2222_3333, image.clone())),
            Arc::new(ProbeSink),
            None,
            Box::new(move |outcome| {
                let _ = tx_a.send(outcome.result);
            }),
        )
        .expect("active request queued");

        {
            let mut started = state.started.lock().expect("started");
            while !*started {
                let (guard, timeout) = state
                    .started_cv
                    .wait_timeout(started, Duration::from_secs(5))
                    .expect("start wait");
                started = guard;
                assert!(
                    !timeout.timed_out(),
                    "active request never reached engine step"
                );
            }
        }

        // Submit B while the worker is blocked inside A's step: B stays queued
        // with a second scope for the same user.
        Backend::submit_async(
            backend.clone(),
            DispatchTicket { _private: () },
            Arc::new(probe_request(11, 0xBBBB_4444_5555_6666, image)),
            Arc::new(ProbeSink),
            None,
            Box::new(move |outcome| {
                let _ = tx_b.send(outcome.result);
            }),
        )
        .expect("queued request queued");

        let purge_backend = backend.clone();
        let purge = std::thread::spawn(move || Backend::purge_sessions(purge_backend.as_ref(), 11));

        // Wait until the purge control is actually queued behind the active
        // step, then release the engine step so the worker must process it.
        {
            let mut queue = backend.queue.lock();
            while queue.controls.is_empty() {
                let (guard, timeout) = backend
                    .queue
                    .cv
                    .wait_timeout(queue, Duration::from_secs(5))
                    .expect("control wait");
                queue = guard;
                assert!(!timeout.timed_out(), "purge control was never queued");
            }
        }
        {
            let mut released = state.released.lock().expect("released");
            *released = true;
            state.released_cv.notify_all();
        }
        let _ = purge.join().expect("purge join");

        let result_a = rx_a
            .recv_timeout(Duration::from_secs(5))
            .expect("active completion");
        let result_b = rx_b
            .recv_timeout(Duration::from_secs(5))
            .expect("queued completion");
        let events = state.events.lock().expect("events").clone();
        let purged = state.purged.lock().expect("purged").clone();
        let scoped = state.scoped.lock().expect("scoped").clone();
        drop(backend);

        assert!(
            matches!(result_a, Err(BackendError::Cancelled)),
            "active request must be cancelled before purge: {result_a:?}"
        );
        assert!(
            result_b.is_err(),
            "queued request must fail before purge acknowledgement: {result_b:?}"
        );
        assert!(
            scoped
                .iter()
                .all(|&(_, scope)| scope == 0xAAAA_1111_2222_3333),
            "queued request must not apply images after purge: {scoped:?}"
        );
        assert!(
            purged.contains(&0xAAAA_1111_2222_3333) && purged.contains(&0xBBBB_4444_5555_6666),
            "scopes recorded at submission (active and queued) must both be purged: {purged:?}"
        );
        let first_purge = events
            .iter()
            .position(|event| matches!(event, ProbeEvent::Purged(_)))
            .expect("purge event");
        assert!(
            events[first_purge + 1..]
                .iter()
                .all(|event| !matches!(event, ProbeEvent::Scoped(..) | ProbeEvent::Step(..))),
            "no scoped bind or engine work may run after purge starts: {events:?}"
        );
    }

    #[test]
    fn purge_error_status_is_fatal_and_scopes_retained_for_retry() {
        for status in [5, 9] {
            let state = Box::new(ProbeState::new(false));
            state.purge_status.store(status, Ordering::Release);
            let backend = probe_backend(&state);
            let scope = 0xCCCC_1111_2222_3333;
            backend
                .submit_batch(
                    &DispatchTicket { _private: () },
                    &probe_request(11, scope, probe_image()),
                    &ProbeSink,
                )
                .expect("vision request");
            let _ = Backend::purge_sessions(backend.as_ref(), 11);
            assert!(
                !backend.is_available(),
                "nonzero purge status {status} must latch the backend broken"
            );
            let first_calls = state.purged.lock().expect("purged").clone();
            assert_eq!(
                first_calls.iter().filter(|&&value| value == scope).count(),
                1,
                "scope purge must be attempted with status {status}: {first_calls:?}"
            );

            state.purge_status.store(0, Ordering::Release);
            let _ = Backend::purge_sessions(backend.as_ref(), 11);
            let all_calls = state.purged.lock().expect("purged").clone();
            assert!(
                all_calls.iter().filter(|&&value| value == scope).count() >= 2,
                "failed purge must retain user_scopes until a successful retry: {all_calls:?}"
            );
            drop(backend);
        }
    }

    #[test]
    fn zero_scope_image_request_fails_closed_or_remaps_before_purge() {
        let state = Box::new(ProbeState::new(false));
        let backend = probe_backend(&state);
        let result = backend.submit_batch(
            &DispatchTicket { _private: () },
            &probe_request(11, 0, probe_image()),
            &ProbeSink,
        );
        let scoped = state.scoped.lock().expect("scoped").clone();
        if result.is_ok() {
            assert!(
                scoped.iter().all(|&(_, scope)| scope != 0),
                "scope 0 must never reach the scoped vision hook: {scoped:?}"
            );
            let _ = Backend::purge_sessions(backend.as_ref(), 11);
            let purged = state.purged.lock().expect("purged").clone();
            for (_, scope) in &scoped {
                assert!(
                    purged.contains(scope),
                    "admitted remapped scope {scope:#x} must be purged: {purged:?}"
                );
            }
        } else {
            assert!(
                scoped.is_empty(),
                "rejected scope-0 request must not bind images: {scoped:?}"
            );
        }
        drop(backend);
    }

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
            ArmorError::PreRailDenied,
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
    fn single_pass_choice_budget_is_not_reset_between_calls() {
        let call = ArmorCall {
            name: "list".into(),
            arguments_json: "{}".into(),
        };
        for n in [1, 8, 9, 16] {
            let strings =
                ArmorCallStrings::new(&vec![call.clone(); n]).expect("one choice per call");
            assert_eq!(strings.c_calls().len(), n);
        }
        assert!(matches!(
            ArmorCallStrings::new(&vec![call; 17]),
            Err(ArmorError::OverTokenBudget(_))
        ));
    }

    #[test]
    fn armor_status_codes_map_to_distinct_fail_closed_errors() {
        let mut err = [0 as c_char; 512];
        assert_eq!(
            armor_error_from_status(-12, "preflight", &err),
            ArmorError::PreRailDenied
        );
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
    fn ffi_constants_match_abi_v3_and_256_agent_limits() {
        assert_eq!(HM_ENGINE_ABI_VERSION, 3);
        assert_eq!(HM_RUNTIME_ABI_VERSION, 3);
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
            for idx in 0..batch.n_slots as usize {
                let slot = &batch.slots[idx];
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

        let ticket = DispatchTicket { _private: () };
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
    fn status_is_fatal_covers_positive_engine_error_codes() {
        assert!(!status_is_fatal(0));
        assert!(!status_is_fatal(1));
        assert!(status_is_fatal(2));
        assert!(status_is_fatal(3));
        assert!(status_is_fatal(4));
        assert!(status_is_fatal(5));
        assert!(!status_is_fatal(6));
        assert!(!status_is_fatal(7));
        assert!(!status_is_fatal(8));
        assert!(status_is_fatal(9));
        assert!(status_is_fatal(10));
        assert!(status_is_fatal(-4));
        assert!(!status_is_fatal(-1));
    }

    #[test]
    fn purge_scope_positive_load_and_protocol_errors_latch_broken() {
        for (err_code, fail_at) in [(5, 1), (9, 1), (5, 2), (9, 2)] {
            struct FailPurgeState {
                fail_at: usize,
                err_code: c_int,
                calls: Vec<u64>,
            }

            unsafe extern "C" fn step_once(
                _ctx: *mut c_void,
                batch: *const HmStepBatch,
                cb: HmTokenCb,
                user_data: *mut c_void,
            ) -> c_int {
                let batch = unsafe { &*batch };
                for idx in 0..batch.n_slots as usize {
                    let slot = &batch.slots[idx];
                    if slot.kind == HM_STEP_KIND_CANCEL {
                        continue;
                    }
                    let ev = HmTokenEvent {
                        seq_id: slot.seq_id,
                        token_id: 9,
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

            unsafe extern "C" fn fail_purge(ctx: *mut c_void, scope_hash: u64) -> c_int {
                let state = unsafe { &mut *(ctx as *mut FailPurgeState) };
                state.calls.push(scope_hash);
                if state.calls.len() == state.fail_at {
                    state.err_code
                } else {
                    0
                }
            }

            struct NoopSink;
            impl TokenSink for NoopSink {
                fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                    true
                }
            }

            let mut state = Box::new(FailPurgeState {
                fail_at,
                err_code,
                calls: Vec::new(),
            });
            let ctx_ptr = (&mut *state as *mut FailPurgeState).cast::<c_void>();
            let backend =
                unsafe { FfiBackend::new(ctx_ptr, step_once) }.with_purge_scope(fail_purge);
            let ticket = DispatchTicket { _private: () };
            let req = BatchRequest {
                user_id: 41,
                scope_hash: 0xDEAD_BEEF_1234_5678,
                model: "test".to_owned(),
                model_id: 1,
                tokenizer_hash: [0u8; 32],
                input_tokens: vec![1, 2, 3],
                max_tokens: 2,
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
                .submit_batch(&ticket, &req, &NoopSink)
                .expect("initial request succeeds");
            if fail_at == 2 {
                let mut other = req.clone();
                other.scope_hash += 1;
                backend.submit_batch(&ticket, &other, &NoopSink).unwrap();
            }
            assert!(backend.is_available());
            let _ = backend.purge_sessions(41);
            assert!(
                !backend.is_available(),
                "positive purge_scope status {err_code} must latch backend broken"
            );
            let after = backend.submit_batch(&ticket, &req, &NoopSink);
            assert!(matches!(after, Err(BackendError::Unavailable)));
            let _ = backend.purge_sessions(41);
            drop(backend);
            assert_eq!(state.calls.len(), fail_at * 2);
            let expected: Vec<_> = (0..fail_at).map(|n| req.scope_hash + n as u64).collect();
            for round in state.calls.chunks_exact_mut(fail_at) {
                round.sort_unstable();
                assert_eq!(round, &expected[..]);
            }
        }
    }

    #[test]
    fn per_user_scope_cap_fails_closed_at_64() {
        struct CapState {
            purged: Vec<u64>,
        }

        unsafe extern "C" fn step_once(
            _ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            user_data: *mut c_void,
        ) -> c_int {
            let batch = unsafe { &*batch };
            for idx in 0..batch.n_slots as usize {
                let slot = &batch.slots[idx];
                if slot.kind == HM_STEP_KIND_CANCEL {
                    continue;
                }
                let ev = HmTokenEvent {
                    seq_id: slot.seq_id,
                    token_id: 5,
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

        unsafe extern "C" fn record_purge(ctx: *mut c_void, scope_hash: u64) -> c_int {
            let state = unsafe { &mut *(ctx as *mut CapState) };
            state.purged.push(scope_hash);
            0
        }

        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }

        let mut state = Box::new(CapState { purged: Vec::new() });
        let ctx_ptr = (&mut *state as *mut CapState).cast::<c_void>();
        let backend = unsafe { FfiBackend::new(ctx_ptr, step_once) }.with_purge_scope(record_purge);
        let ticket = DispatchTicket { _private: () };
        let make_req = |scope_hash: u64| BatchRequest {
            user_id: 77,
            scope_hash,
            model: "test".to_owned(),
            model_id: 1,
            tokenizer_hash: [0u8; 32],
            input_tokens: vec![1, 2, 3],
            max_tokens: 2,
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
        for i in 1..=(MAX_TRACKED_SCOPES_PER_USER as u64) {
            backend
                .submit_batch(&ticket, &make_req(0x1000 + i), &NoopSink)
                .expect("scope within 64 cap succeeds");
        }
        let overflow = backend.submit_batch(&ticket, &make_req(0x9999), &NoopSink);
        assert!(
            matches!(overflow, Err(BackendError::Rejected(_))),
            "65th distinct scope must fail closed: {overflow:?}"
        );
        let _ = backend.purge_sessions(77);
        drop(backend);
        assert_eq!(state.purged.len(), MAX_TRACKED_SCOPES_PER_USER);
        assert!(!state.purged.contains(&0x9999));
    }

    #[test]
    fn scoped_vision_without_purge_scope_fails_closed() {
        struct SkewState {
            scoped_called: bool,
        }

        unsafe extern "C" fn step_once(
            _ctx: *mut c_void,
            _batch: *const HmStepBatch,
            _cb: HmTokenCb,
            _user_data: *mut c_void,
        ) -> c_int {
            0
        }

        unsafe extern "C" fn mock_scoped(
            ctx: *mut c_void,
            _seq_id: u32,
            _scope_hash: u64,
            _images: *const HmRuntimeImage,
            _n_images: u32,
        ) -> c_int {
            let state = unsafe { &mut *(ctx as *mut SkewState) };
            state.scoped_called = true;
            0
        }

        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }

        let mut state = Box::new(SkewState {
            scoped_called: false,
        });
        let ctx_ptr = (&mut *state as *mut SkewState).cast::<c_void>();
        let backend =
            unsafe { FfiBackend::new(ctx_ptr, step_once) }.with_set_seq_images_scoped(mock_scoped);
        let ticket = DispatchTicket { _private: () };
        let req = BatchRequest {
            user_id: 12,
            scope_hash: 0xABCD,
            model: "test".to_owned(),
            model_id: 1,
            tokenizer_hash: [0u8; 32],
            input_tokens: vec![1, 2, 3],
            max_tokens: 2,
            sampling: SamplingParams::default(),
            armor_enabled: false,
            prefix: None,
            seed: None,
            cancel: Arc::new(AtomicBool::new(false)),
            prefill_chunk: 64,
            images: vec![ImageRecord {
                digest: [1u8; 32],
                media_type: "image/png".to_owned(),
                data: vec![1, 2, 3],
                detail: None,
            }],
            session: None,
            template: None,
            prefix_boundaries: Vec::new(),
            system_tools_page: None,
        };
        let result = backend.submit_batch(&ticket, &req, &NoopSink);
        assert!(matches!(result, Err(BackendError::Rejected(_))));
        drop(backend);
        assert!(!state.scoped_called);
    }

    #[test]
    fn purge_cancels_active_and_queued_jobs_before_purge_scope() {
        struct BarrierState {
            entered_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
            release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            events: Mutex<Vec<String>>,
        }

        unsafe extern "C" fn mock_step(
            ctx: *mut c_void,
            batch: *const HmStepBatch,
            cb: HmTokenCb,
            user_data: *mut c_void,
        ) -> c_int {
            let state = unsafe { &*(ctx as *const BarrierState) };
            let batch = unsafe { &*batch };
            let mut has_cancel = false;
            for slot in batch.slots.iter().take(batch.n_slots as usize) {
                if slot.kind == HM_STEP_KIND_CANCEL {
                    has_cancel = true;
                    state
                        .events
                        .lock()
                        .unwrap()
                        .push(format!("cancel:{}", slot.seq_id));
                }
            }
            if !has_cancel {
                if let Some(tx) = state.entered_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = state.release_rx.lock().unwrap().take() {
                    let _ = rx.recv_timeout(Duration::from_secs(5));
                }
                for idx in 0..batch.n_slots as usize {
                    let slot = &batch.slots[idx];
                    if slot.kind == HM_STEP_KIND_CANCEL {
                        continue;
                    }
                    state
                        .events
                        .lock()
                        .unwrap()
                        .push(format!("step:{}", slot.seq_id));
                    // Emit non-final token so sequence remains active for next loop iteration.
                    let ev = HmTokenEvent {
                        seq_id: slot.seq_id,
                        token_id: 42,
                        index: 0,
                        flags: 0,
                        step_id: batch.step_id,
                        text: std::ptr::null(),
                        text_len: 0,
                        slot_index: idx as u32,
                    };
                    let _ = unsafe { cb(user_data, &ev) };
                }
            }
            0
        }

        unsafe extern "C" fn mock_purge(ctx: *mut c_void, scope_hash: u64) -> c_int {
            let state = unsafe { &*(ctx as *const BarrierState) };
            state
                .events
                .lock()
                .unwrap()
                .push(format!("purge:{scope_hash:#x}"));
            0
        }

        struct NoopSink;
        impl TokenSink for NoopSink {
            fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
                true
            }
        }

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let state = Box::new(BarrierState {
            entered_tx: Mutex::new(Some(entered_tx)),
            release_rx: Mutex::new(Some(release_rx)),
            events: Mutex::new(Vec::new()),
        });
        let ctx_ptr = (&*state as *const BarrierState as *mut BarrierState).cast::<c_void>();
        let backend = Arc::new(
            unsafe { FfiBackend::new(ctx_ptr, mock_step) }
                .with_purge_scope(mock_purge)
                .with_max_batch_seqs(4),
        );
        let ticket = DispatchTicket { _private: () };
        let make_req = |user_id: u32, scope_hash: u64| {
            Arc::new(BatchRequest {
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
            })
        };

        let (tx1, rx1) = std::sync::mpsc::channel();
        backend
            .clone()
            .submit_async(
                ticket.clone(),
                make_req(11, 0x1111),
                Arc::new(NoopSink),
                None,
                Box::new(move |out| {
                    let _ = tx1.send(out.result);
                }),
            )
            .expect("submit active job");
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("active job entered step_batch");

        // Enqueue a second job for user 11 while job 1 is mid-step.
        let (tx2, rx2) = std::sync::mpsc::channel();
        backend
            .clone()
            .submit_async(
                ticket.clone(),
                make_req(11, 0x1111),
                Arc::new(NoopSink),
                None,
                Box::new(move |out| {
                    let _ = tx2.send(out.result);
                }),
            )
            .expect("submit queued job");

        // Trigger purge from a second thread, wait until the purge control is queued,
        // then release the blocked engine step.
        let purge_backend = backend.clone();
        let purge_thread = std::thread::spawn(move || purge_backend.purge_sessions(11));
        {
            let mut queue = backend.queue.lock();
            while queue.controls.is_empty() {
                let (guard, timeout) = backend
                    .queue
                    .cv
                    .wait_timeout(queue, Duration::from_secs(5))
                    .expect("wait for purge control");
                queue = guard;
                assert!(!timeout.timed_out(), "purge control was never queued");
            }
        }
        let _ = release_tx.send(());
        purge_thread.join().expect("purge thread completes");

        let res1 = rx1
            .recv_timeout(Duration::from_secs(5))
            .expect("active result");
        let res2 = rx2
            .recv_timeout(Duration::from_secs(5))
            .expect("queued result");
        assert!(
            matches!(res1, Err(BackendError::Cancelled)),
            "in-flight sequence must be cancelled by purge: {res1:?}"
        );
        assert!(
            matches!(res2, Err(BackendError::Cancelled)),
            "queued pre-purge job must be cancelled by purge fence: {res2:?}"
        );
        assert!(backend.is_available());
        drop(backend);

        let events = state.events.lock().unwrap().clone();
        let cancel_pos = events
            .iter()
            .position(|ev| ev == "cancel:1")
            .expect("active seq 1 must receive HM_STEP_KIND_CANCEL");
        let purge_pos = events
            .iter()
            .position(|ev| ev == "purge:0x1111")
            .expect("scope 0x1111 must be purged");
        assert!(
            cancel_pos < purge_pos,
            "active cancel must execute before purge_scope: {events:?}"
        );
        assert!(
            !events.iter().any(|ev| ev == "step:2"),
            "queued job must never enter engine step_batch: {events:?}"
        );
    }
}
