#![allow(dead_code, unused_variables, unused_mut, unused_imports, non_snake_case, private_interfaces)]
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::os::raw::c_int;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub type HmTokenCb = unsafe extern "C" fn(ctx: *mut c_void, event: *const HmTokenEvent) -> i32;
pub type HmStepBatchFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    cb_ctx: *mut c_void,
) -> i32;
pub type HmStagePrefillTokensFn = unsafe extern "C" fn(
    engine: *mut c_void,
    ring_slot: u32,
    tokens: *const u32,
    count: u32,
) -> c_int;
pub type HmEngineHealthFn = unsafe extern "C" fn(engine: *const c_void) -> c_int;

// MixedBudget::fixed_and_min/grant use `crate::ffi::{...}` exactly as in the
// real control-plane crate; expose those constants under the same path.
pub mod ffi {
    pub use super::{
        HM_MIXED_PREFILL_CHUNK_MAX, HM_MIXED_PREFILL_CHUNK_MIN, HM_STEP_PREFILL_RING_TOKENS,
    };
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HmStepSlot {
    pub seq_id: u32,
    pub pos: u32,
    pub token_offset: u16,
    pub token_count: u16,
    pub kind: u8,
    pub flags: u8,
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
            total_prompt_tokens: 0,
            late_flags: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HmStepBatch {
    pub step_id: u64,
    pub flags: u16,
    pub n_slots: u32,
    pub n_inline_tokens: u32,
    pub token_ring_slot: u32,
    pub token_ring_offset: u32,
    pub token_ring_count: u32,
    pub slots: Vec<HmStepSlot>,
    pub inline_tokens: Vec<u32>,
}

pub struct AlignedBatch {
    pub batch: HmStepBatch,
}

impl AlignedBatch {
    pub fn new() -> Self {
        Self {
            batch: HmStepBatch {
                slots: vec![HmStepSlot::empty(); HM_STEP_MAX_SLOTS],
                inline_tokens: vec![0u32; HM_STEP_INLINE_TOKENS],
                ..Default::default()
            },
        }
    }

    pub fn reset(&mut self, step_id: u64, n_slots: usize, n_inline: usize) {
        self.batch.step_id = step_id;
        self.batch.flags = 0;
        self.batch.n_slots = n_slots as u32;
        self.batch.n_inline_tokens = n_inline as u32;
        self.batch.token_ring_slot = 0;
        self.batch.token_ring_offset = 0;
        self.batch.token_ring_count = 0;
        let slot_n = n_slots.min(self.batch.slots.len());
        for slot in &mut self.batch.slots[..slot_n] {
            *slot = HmStepSlot::empty();
        }
        let inline_n = n_inline.min(self.batch.inline_tokens.len());
        for token in &mut self.batch.inline_tokens[..inline_n] {
            *token = 0;
        }
    }
}

#[derive(Clone, Copy)]
pub struct EngineHandle {
    pub ctx: *mut c_void,
    pub step_batch: HmStepBatchFn,
}

pub struct FabricGate;
pub struct FabricStepGuard;

impl FabricGate {
    pub fn new() -> Self {
        FabricGate
    }
    pub fn begin_step(&self) -> FabricStepGuard {
        FabricStepGuard
    }
}

pub struct FakeSpec;

impl FakeSpec {
    pub fn commit_tokens(&mut self, _scope: u64, _tokens: &[u32]) {}
}

pub struct PendingCancel;

#[derive(Clone, Copy, Default)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
}

pub struct BatchRequest {
    pub input_tokens: Vec<u32>,
    pub prefill_chunk: u32,
    pub images: Vec<()>,
    pub sampling: SamplingParams,
}

pub struct Job {
    pub request: Arc<BatchRequest>,
    pub sink: Arc<dyn TokenSink>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchResult {
    pub finish_reason: FinishReason,
}

pub struct ActiveSeq {
    pub progress_at: Instant,
    pub window: DecodeWindow,
    pub tool_reserved: bool,
    pub job: Job,
    pub seq_id: u32,
    pub scope: u64,
    pub cohort: u64,
    pub emitted_base: u64,
    pub prefix_tokens: usize,
    pub expanded_extra: usize,
    pub total: usize,
    pub gen_start: u32,
    pub input_len: usize,
    pub max_tokens: u32,
    pub last_token_id: u32,
    pub last_pos: u32,
    pub next_index: u64,
    pub count: u64,
    pub touched_engine: bool,
    pub terminal: Option<Result<BatchResult, BackendError>>,
    pub terminal_seq: u64,
    pub prefill_offset: usize,
    pub prefill_done: bool,
    pub prefill_mixed: bool,
    pub prefill_yoco: bool,
    pub resumed: bool,
}

impl ActiveSeq {
    pub fn finish_result(&self, finish_reason: FinishReason) -> BatchResult {
        BatchResult { finish_reason }
    }

    pub fn note_emitted(&mut self, _tokens: &[u32], _track_suffix: bool) {}
}

pub struct FfiExtensions {
    pub stage_prefill_tokens: Option<HmStagePrefillTokensFn>,
}

impl Default for FfiExtensions {
    fn default() -> Self {
        Self {
            stage_prefill_tokens: None,
        }
    }
}

pub struct Sink {
    pub limit: usize,
    pub accepted: AtomicUsize,
    pub tokens: Mutex<Vec<(u32, u32, u32)>>,
}

impl Sink {
    pub fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            accepted: AtomicUsize::new(0),
            tokens: Mutex::new(Vec::new()),
        })
    }
    pub fn count(&self) -> usize {
        self.tokens.lock().unwrap().len()
    }
}

impl TokenSink for Sink {
    fn emit(&self, token_id: u32, _text: &str, index: u32, flags: u32) -> bool {
        let n = self.accepted.fetch_add(1, Ordering::Relaxed);
        if n >= self.limit {
            return false;
        }
        self.tokens.lock().unwrap().push((token_id, index, flags));
        true
    }
}

#[derive(Clone, Debug)]
pub struct CallSlot {
    pub seq_id: u32,
    pub kind: u8,
    pub flags: u8,
    pub pos: u32,
    pub token_count: u16,
    pub token_offset: u16,
}

#[derive(Clone, Debug)]
pub struct CallLog {
    pub step_id: u64,
    pub slots: Vec<CallSlot>,
    pub token_ring_count: u32,
    pub inline_count: u32,
}

pub struct MockState {
    pub emitted: HashMap<u32, u32>,
    pub calls: Vec<CallLog>,
    pub stage_calls: usize,
    pub stage_status: c_int,
    pub decode_tokens: usize,
    pub prefill_emit: usize,
    pub final_last: bool,
    pub fail_status: c_int,
    pub protocol_bad_step: bool,
    pub protocol_bad_index: bool,
}

impl MockState {
    pub fn new() -> Self {
        Self {
            emitted: HashMap::new(),
            calls: Vec::new(),
            stage_calls: 0,
            stage_status: 0,
            decode_tokens: 1,
            prefill_emit: 1,
            final_last: false,
            fail_status: 0,
            protocol_bad_step: false,
            protocol_bad_index: false,
        }
    }
}

pub unsafe extern "C" fn mock_stage(
    ctx: *mut c_void,
    _slot: u32,
    _tokens: *const u32,
    _count: u32,
) -> c_int {
    let mock = unsafe { &mut *(ctx as *mut MockState) };
    mock.stage_calls += 1;
    mock.stage_status
}

pub unsafe extern "C" fn mock_step(
    ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    cb_ctx: *mut c_void,
) -> c_int {
    let mock = unsafe { &mut *(ctx as *mut MockState) };
    let batch = unsafe { &*batch };
    let mut log = CallLog {
        step_id: batch.step_id,
        slots: Vec::new(),
        token_ring_count: batch.token_ring_count,
        inline_count: batch.n_inline_tokens,
    };
    for i in 0..batch.n_slots as usize {
        let slot = &batch.slots[i];
        log.slots.push(CallSlot {
            seq_id: slot.seq_id,
            kind: slot.kind,
            flags: slot.flags,
            pos: slot.pos,
            token_count: slot.token_count,
            token_offset: slot.token_offset,
        });
    }
    mock.calls.push(log);
    if mock.fail_status != 0 {
        return mock.fail_status;
    }
    let mut status = 0;
    for i in 0..batch.n_slots as usize {
        let slot = &batch.slots[i];
        if slot.kind == HM_STEP_KIND_CANCEL {
            continue;
        }
        let count = if slot.kind == HM_STEP_KIND_DECODE {
            mock.decode_tokens
        } else if slot.kind == HM_STEP_KIND_PREFILL {
            if slot.flags & HM_STEP_FLAG_EMIT != 0 {
                mock.prefill_emit
            } else {
                0
            }
        } else {
            0
        };
        for j in 0..count {
            let next = mock.emitted.entry(slot.seq_id).or_insert(0);
            let index = *next;
            *next += 1;
            let event = HmTokenEvent {
                seq_id: slot.seq_id,
                token_id: 100 + j as u32,
                index: if mock.protocol_bad_index { index + 7 } else { index },
                flags: if mock.final_last && j + 1 == count {
                    HM_TOKEN_FLAG_FINAL
                } else {
                    0
                },
                step_id: if mock.protocol_bad_step {
                    batch.step_id + 1000
                } else {
                    batch.step_id
                },
                text: std::ptr::null(),
                text_len: 0,
                slot_index: i as u32,
            };
            // Mirror kernels/runtime/src/forward.cpp: TokenSink::emit sets
            // status = HM_ENGINE_E_PROTOCOL on a nonzero callback return and
            // stops delivering further events for the step.
            let rc = unsafe { cb(cb_ctx, &event) };
            if rc != 0 {
                status = -2;
                break;
            }
        }
        if status != 0 {
            break;
        }
    }
    status
}

pub unsafe extern "C" fn discard_token_callback(_ctx: *mut c_void, _event: *const HmTokenEvent) -> i32 {
    0
}

static LIVE_EVENT_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn next_live_event_seq() -> Option<u64> {
    LIVE_EVENT_SEQ
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .ok()
}
