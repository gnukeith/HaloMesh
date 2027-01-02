//! ALCH mixed-batch scheduling helpers, parity-safe overlap planner, ITL
//! conservation preconditions, ProjectionSlice shape audit, PrefillState FSM
//! isolation checks, and tight exact YOCO cone helpers (Track A3).
//!
//! Hard safety invariants:
//! - ALCH fused mixed batching is DISABLED by default and MUST NOT activate
//!   until ALL preconditions pass:
//!     1. `explicit_enable == true`
//!     2. actual measured decode step `T_dec > 0` and `T_dec <= max_decode_step_ms`
//!        (default `55.0 ms`; strict ITL conservation law `rho = T_dec / 72 ms < 1`)
//!     3. `canonical_parity_proven == true` (`c=1024` and `M=1024+b` launch shapes
//!        diverge from the canonical `M=4096` parity reference)
//!     4. suspension arena reserved `>= 48 MiB` (`40 MiB h_bf16 + 8 MiB cand_ids`)
//!     5. every cluster rank retains strictly `> 3 GiB` real available RAM after
//!        concurrent workloads and the suspension arena
//! - Pure safe host scheduling helpers; no device, weight, or cluster access.

pub const ALCH_WORLD_SIZE: usize = 3;
pub const ALCH_LAYERS: u32 = 40;
pub const ALCH_WINDOW: u32 = 128;
pub const ALCH_EXPERTS: u32 = 384;
pub const ALCH_TOPK: u32 = 6;
pub const ALCH_CANONICAL_SLICE_ROWS: u32 = 4096;
pub const ALCH_TEXT_CHUNK_ROWS: u32 = 1024;
pub const ALCH_VISION_MAX_CHUNK_ROWS: u32 = 512;
pub const ALCH_MIN_SARATHI_SAFE_CHUNK: u32 = 512;
pub const ALCH_OVERLAP_MIN_CHUNK: u32 = 2048;
pub const ALCH_OVERLAP_MAX_CHUNK: u32 = 4096;
pub const ALCH_MIN_SUSPENSION_ARENA_BYTES: u64 = 48 * 1024 * 1024;
pub const ALCH_HARD_HEADROOM_FLOOR_BYTES: u64 = 3 * 1024 * 1024 * 1024;
pub const ALCH_DEFAULT_TARGET_ITL_MS: f64 = 75.0;
pub const ALCH_DEFAULT_ITL_CAP_MS: f64 = 72.0;
pub const ALCH_DEFAULT_MAX_DECODE_MS: f64 = 55.0;
pub const ALCH_TIGHT_YOCO_4K_ROW_LAYERS: u32 = 21_736;
pub const ALCH_CURRENT_YOCO_4K_ROW_LAYERS: u32 = 24_320;

const DENSE_LAYER_BYTES: f64 = 108.4e6;
const EXPERT_LAYER_BYTES: f64 = 6.267e6;
const EFF_YOCO_LAYERS_4K: f64 = 26.94;
const DEFAULT_MARGINAL_LAYER_MS: f64 = 9.92;
const DEFAULT_ENGRAM_EXTRA_MS: f64 = 8.0;
const DEFAULT_IDX20_EXTRA_MS: f64 = 12.0;

pub const ALCH_BLOCK_NONE: u32 = 0;
pub const ALCH_BLOCK_DISABLED: u32 = 1 << 0;
pub const ALCH_BLOCK_NO_DECODE_MEASUREMENT: u32 = 1 << 1;
pub const ALCH_BLOCK_DECODE_CONSERVATION_VIOLATED: u32 = 1 << 2;
pub const ALCH_BLOCK_DECODE_TOO_SLOW: u32 = 1 << 3;
pub const ALCH_BLOCK_PARITY_UNPROVEN: u32 = 1 << 4;
pub const ALCH_BLOCK_ARENA_UNRESERVED: u32 = 1 << 5;
pub const ALCH_BLOCK_NO_MEM_PROBE: u32 = 1 << 6;
pub const ALCH_BLOCK_MEM_HEADROOM_FLOOR: u32 = 1 << 7;
pub const ALCH_BLOCK_UNSAFE_SHAPE: u32 = 1 << 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlchError {
    Invalid,
    Blocked,
    BadTransition,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlchMode {
    Disabled,
    ParitySafeOverlap,
    LayeredFusion,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlchPrefillState {
    Idle,
    New,
    Yoco,
    Budgeted,
    Suspended,
    Done,
    Aborted,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AlchGateInput {
    pub explicit_enable: bool,
    pub canonical_parity_proven: bool,
    pub has_real_decode_measurement: bool,
    pub has_real_memory_probe: bool,
    pub measured_decode_step_ms: f64,
    pub max_decode_step_ms: f64,
    pub target_itl_cap_ms: f64,
    pub suspension_arena_bytes: u64,
    pub real_avail_bytes: [u64; ALCH_WORLD_SIZE],
    pub concurrent_workload_bytes: [u64; ALCH_WORLD_SIZE],
}

#[derive(Debug, Clone, Copy)]
pub struct AlchGateVerdict {
    pub enabled: bool,
    pub block_mask: u32,
    pub rho: f64,
    pub headroom_ms: f64,
    pub max_decode_ms: f64,
    pub target_itl_cap_ms: f64,
    pub post_avail_bytes: [i64; ALCH_WORLD_SIZE],
    pub headroom_ok: [bool; ALCH_WORLD_SIZE],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlchShapeAudit {
    pub original_slice: u32,
    pub prefill_rows: u32,
    pub decode_rows: u32,
    pub canonical_launch: u32,
    pub prefill_only_launch: u32,
    pub fused_launch: u32,
    pub matches_canonical_prefill: bool,
    pub matches_canonical_fused: bool,
    pub requires_parity_proof: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct AlchOverlapInput {
    pub measured_decode_step_ms: f64,
    pub target_itl_cap_ms: f64,
    pub pending_prefill_tokens: u32,
    pub active_decoders: u32,
    pub requested_chunk_rows: u32,
    pub has_vision_rows: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct AlchOverlapPlan {
    pub mode: AlchMode,
    pub chunk_rows: u32,
    pub yield_layer_width: u32,
    pub separate_launch_shapes: bool,
    pub can_meet_75ms_itl: bool,
    pub expected_p99_floor_ms: f64,
    pub expected_moe_experts: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct AlchFusedStepInput {
    pub gate: AlchGateInput,
    pub pending_prefill_tokens: u32,
    pub active_decoders: u32,
    pub current_layer: u32,
    pub requested_chunk_rows: u32,
    pub has_vision_rows: bool,
    pub marginal_layer_ms: f64,
    pub engram_layer_extra_ms: f64,
    pub idx20_extra_ms: f64,
    pub prompt_total_tokens: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct AlchFusedStepPlan {
    pub mode: AlchMode,
    pub verdict: AlchGateVerdict,
    pub chunk_rows: u32,
    pub layers_this_step: u32,
    pub projected_step_ms: f64,
    pub shape_audit_bf16: AlchShapeAudit,
    pub shape_audit_fp8: AlchShapeAudit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlchPrefillFsm {
    pub state: AlchPrefillState,
    pub seq_id: u32,
    pub current_layer: u32,
    pub chunk_rows: u32,
    pub arena_generation: u32,
    pub arena_reserved: bool,
    pub yoco_active: bool,
}

impl Default for AlchPrefillFsm {
    fn default() -> Self {
        Self::new()
    }
}

fn clamp_i128_to_i64(v: i128) -> i64 {
    if v > i128::from(i64::MAX) {
        i64::MAX
    } else if v < i128::from(i64::MIN) {
        i64::MIN
    } else {
        v as i64
    }
}

fn is_engram_layer(layer: u32) -> bool {
    layer == 1 || layer == 14
}

/// Evaluate strict ALCH activation preconditions. Fails closed by default.
pub fn check_preconditions(input: &AlchGateInput) -> Result<AlchGateVerdict, AlchError> {
    let mut mask = ALCH_BLOCK_NONE;
    if !input.explicit_enable {
        mask |= ALCH_BLOCK_DISABLED;
    }
    if !input.canonical_parity_proven {
        mask |= ALCH_BLOCK_PARITY_UNPROVEN;
    }

    if !input.target_itl_cap_ms.is_finite()
        || input.target_itl_cap_ms < 0.0
        || !input.max_decode_step_ms.is_finite()
        || input.max_decode_step_ms < 0.0
    {
        return Err(AlchError::Invalid);
    }
    let cap_ms = if input.target_itl_cap_ms == 0.0 {
        ALCH_DEFAULT_ITL_CAP_MS
    } else {
        input.target_itl_cap_ms
    };
    let max_dec_ms = if input.max_decode_step_ms == 0.0 {
        ALCH_DEFAULT_MAX_DECODE_MS
    } else {
        input.max_decode_step_ms
    };
    if cap_ms <= 1.0 || max_dec_ms <= 0.0 || max_dec_ms >= cap_ms {
        return Err(AlchError::Invalid);
    }

    let (rho, headroom_ms) = if !input.has_real_decode_measurement
        || !input.measured_decode_step_ms.is_finite()
        || input.measured_decode_step_ms <= 0.0
    {
        mask |= ALCH_BLOCK_NO_DECODE_MEASUREMENT;
        (f64::INFINITY, 0.0)
    } else {
        let r = input.measured_decode_step_ms / cap_ms;
        let h = (cap_ms - input.measured_decode_step_ms).max(0.0);
        if r >= 1.0 {
            mask |= ALCH_BLOCK_DECODE_CONSERVATION_VIOLATED | ALCH_BLOCK_DECODE_TOO_SLOW;
        } else if input.measured_decode_step_ms > max_dec_ms {
            mask |= ALCH_BLOCK_DECODE_TOO_SLOW;
        }
        (r, h)
    };

    if input.suspension_arena_bytes < ALCH_MIN_SUSPENSION_ARENA_BYTES {
        mask |= ALCH_BLOCK_ARENA_UNRESERVED;
    }

    if !input.has_real_memory_probe || input.real_avail_bytes.contains(&0) {
        mask |= ALCH_BLOCK_NO_MEM_PROBE;
    }

    let arena_charge = input.suspension_arena_bytes.max(ALCH_MIN_SUSPENSION_ARENA_BYTES);
    let mut post_avail_bytes = [0i64; ALCH_WORLD_SIZE];
    let mut headroom_ok = [false; ALCH_WORLD_SIZE];
    for r in 0..ALCH_WORLD_SIZE {
        let post = i128::from(input.real_avail_bytes[r])
            - i128::from(input.concurrent_workload_bytes[r])
            - i128::from(arena_charge);
        post_avail_bytes[r] = clamp_i128_to_i64(post);
        if post > i128::from(ALCH_HARD_HEADROOM_FLOOR_BYTES) {
            headroom_ok[r] = true;
        } else {
            headroom_ok[r] = false;
            mask |= ALCH_BLOCK_MEM_HEADROOM_FLOOR;
        }
    }

    Ok(AlchGateVerdict {
        enabled: mask == ALCH_BLOCK_NONE,
        block_mask: mask,
        rho,
        headroom_ms,
        max_decode_ms: max_dec_ms,
        target_itl_cap_ms: cap_ms,
        post_avail_bytes,
        headroom_ok,
    })
}

/// Exact `ProjectionSlice::launch(live, original, fp8)` mirror.
pub fn projection_launch(live: u32, original: u32, fp8: bool) -> u32 {
    let limit = if fp8 { 64 } else { 16 };
    if live == 0 || live >= original || live > limit || (!fp8 && original <= limit) {
        live
    } else {
        original.min(limit + 1)
    }
}

/// Audit whether sub-4096 prefill or fused mixed rows diverge from canonical launch shapes.
pub fn audit_mixed_shape(
    prefill_rows: u32,
    decode_rows: u32,
    original_slice: u32,
    fp8: bool,
) -> Result<AlchShapeAudit, AlchError> {
    if original_slice == 0 {
        return Err(AlchError::Invalid);
    }
    let fused_rows = prefill_rows.checked_add(decode_rows).ok_or(AlchError::Invalid)?;
    let canonical_launch = projection_launch(original_slice, original_slice, fp8);
    let prefill_only_launch = projection_launch(prefill_rows, original_slice, fp8);
    let fused_launch = projection_launch(fused_rows, original_slice, fp8);
    let matches_canonical_prefill = prefill_only_launch == canonical_launch;
    let matches_canonical_fused = fused_launch == canonical_launch;
    Ok(AlchShapeAudit {
        original_slice,
        prefill_rows,
        decode_rows,
        canonical_launch,
        prefill_only_launch,
        fused_launch,
        matches_canonical_prefill,
        matches_canonical_fused,
        requires_parity_proof: !matches_canonical_prefill || !matches_canonical_fused,
    })
}

/// Exact MoE active-expert expectation: `384 * (1 - (383/384)^(6 * rows))`.
pub fn moe_expected_experts(total_rows: u32) -> f64 {
    if total_rows == 0 {
        return 0.0;
    }
    let slots = f64::from(ALCH_TOPK) * f64::from(total_rows);
    let miss = (383.0_f64 / 384.0_f64).powf(slots);
    f64::from(ALCH_EXPERTS) * (1.0 - miss)
}

/// Modeled extra 4K MoE weight read (GB) for chunk size `c` with `active_decoders`.
pub fn sarathi_extra_4k_gb(chunk_rows: u32, active_decoders: u32) -> f64 {
    if chunk_rows == 0 {
        return 0.0;
    }
    let u_mix = moe_expected_experts(active_decoders.saturating_add(chunk_rows));
    let u_dec = moe_expected_experts(active_decoders);
    let n_chunks = (4096.0 / f64::from(chunk_rows)).ceil();
    let bytes_layer = DENSE_LAYER_BYTES + u_mix * EXPERT_LAYER_BYTES;
    let bytes_dec = DENSE_LAYER_BYTES + u_dec * EXPERT_LAYER_BYTES;
    let extra_bytes = n_chunks
        * (EFF_YOCO_LAYERS_4K * bytes_layer
            + (f64::from(ALCH_LAYERS) - EFF_YOCO_LAYERS_4K) * bytes_dec)
        - n_chunks * f64::from(ALCH_LAYERS) * bytes_dec;
    extra_bytes / 1e9
}

/// Plan a parity-safe overlap step (separate canonical launch shapes, no row fusion).
pub fn plan_overlap_step(input: &AlchOverlapInput) -> Result<AlchOverlapPlan, AlchError> {
    if input.pending_prefill_tokens == 0
        || !input.measured_decode_step_ms.is_finite()
        || input.measured_decode_step_ms <= 0.0
    {
        return Err(AlchError::Invalid);
    }
    if !input.target_itl_cap_ms.is_finite() || input.target_itl_cap_ms < 0.0 {
        return Err(AlchError::Invalid);
    }
    let cap_ms = if input.target_itl_cap_ms == 0.0 {
        ALCH_DEFAULT_ITL_CAP_MS
    } else {
        input.target_itl_cap_ms
    };
    if cap_ms <= 1.0 {
        return Err(AlchError::Invalid);
    }

    let chunk = if input.has_vision_rows {
        let c = if input.requested_chunk_rows == 0 {
            ALCH_VISION_MAX_CHUNK_ROWS
        } else {
            input.requested_chunk_rows
        };
        if c > ALCH_VISION_MAX_CHUNK_ROWS {
            return Err(AlchError::Invalid);
        }
        c
    } else {
        let c = if input.requested_chunk_rows == 0 {
            if input.pending_prefill_tokens >= ALCH_OVERLAP_MAX_CHUNK {
                ALCH_OVERLAP_MAX_CHUNK
            } else {
                ALCH_OVERLAP_MIN_CHUNK
            }
        } else {
            input.requested_chunk_rows
        };
        if !(ALCH_MIN_SARATHI_SAFE_CHUNK..=ALCH_OVERLAP_MAX_CHUNK).contains(&c) {
            return Err(AlchError::Invalid);
        }
        c
    };

    let eff_chunk = chunk.min(input.pending_prefill_tokens);
    let can_meet = input.measured_decode_step_ms < cap_ms;
    let yield_layer_width = if !can_meet {
        4
    } else {
        let headroom = cap_ms - input.measured_decode_step_ms;
        if headroom >= 25.0 && eff_chunk <= ALCH_OVERLAP_MIN_CHUNK {
            4
        } else if headroom >= 15.0 {
            2
        } else {
            1
        }
    };

    Ok(AlchOverlapPlan {
        mode: AlchMode::ParitySafeOverlap,
        chunk_rows: eff_chunk,
        yield_layer_width,
        separate_launch_shapes: true,
        can_meet_75ms_itl: can_meet,
        expected_p99_floor_ms: input.measured_decode_step_ms,
        expected_moe_experts: moe_expected_experts(eff_chunk),
    })
}

/// Plan an ALCH layered-fusion step. Returns `Ok(plan)` with
/// `plan.mode == AlchMode::Disabled` and `!plan.verdict.enabled` whenever any
/// precondition or shape guard fails (exposing `plan.verdict.block_mask` and
/// both BF16/FP8 shape audits with zero heap allocation).
pub fn plan_fused_step(input: &AlchFusedStepInput) -> Result<AlchFusedStepPlan, AlchError> {
    if input.pending_prefill_tokens == 0 || input.current_layer >= ALCH_LAYERS {
        return Err(AlchError::Invalid);
    }
    let mut verdict = check_preconditions(&input.gate)?;

    let default_chunk = if input.has_vision_rows {
        ALCH_VISION_MAX_CHUNK_ROWS
    } else {
        ALCH_TEXT_CHUNK_ROWS
    };
    let req_chunk = if input.requested_chunk_rows == 0 {
        default_chunk
    } else {
        input.requested_chunk_rows
    };

    let bad_shape = if input.has_vision_rows {
        req_chunk == 0 || req_chunk > ALCH_VISION_MAX_CHUNK_ROWS
    } else {
        !(ALCH_MIN_SARATHI_SAFE_CHUNK..=ALCH_TEXT_CHUNK_ROWS).contains(&req_chunk)
    };
    if bad_shape {
        verdict.block_mask |= ALCH_BLOCK_UNSAFE_SHAPE;
        verdict.enabled = false;
    }

    let eff_chunk = req_chunk.min(input.pending_prefill_tokens);
    let shape_audit_bf16 =
        audit_mixed_shape(eff_chunk, input.active_decoders, ALCH_CANONICAL_SLICE_ROWS, false)?;
    let shape_audit_fp8 =
        audit_mixed_shape(eff_chunk, input.active_decoders, ALCH_CANONICAL_SLICE_ROWS, true)?;

    if !verdict.enabled {
        return Ok(AlchFusedStepPlan {
            mode: AlchMode::Disabled,
            verdict,
            chunk_rows: 0,
            layers_this_step: 0,
            projected_step_ms: input.gate.measured_decode_step_ms,
            shape_audit_bf16,
            shape_audit_fp8,
        });
    }

    if !input.marginal_layer_ms.is_finite()
        || input.marginal_layer_ms < 0.0
        || !input.engram_layer_extra_ms.is_finite()
        || input.engram_layer_extra_ms < 0.0
        || !input.idx20_extra_ms.is_finite()
        || input.idx20_extra_ms < 0.0
    {
        return Err(AlchError::Invalid);
    }
    let base_layer_ms = if input.marginal_layer_ms == 0.0 {
        DEFAULT_MARGINAL_LAYER_MS
    } else {
        input.marginal_layer_ms
    };
    let engram_extra = if input.engram_layer_extra_ms == 0.0 {
        DEFAULT_ENGRAM_EXTRA_MS
    } else {
        input.engram_layer_extra_ms
    };
    let idx20_extra = if input.idx20_extra_ms == 0.0 {
        DEFAULT_IDX20_EXTRA_MS
    } else {
        input.idx20_extra_ms
    };

    let layer_marginal = |layer: u32| -> f64 {
        let mut cost = base_layer_ms * (f64::from(eff_chunk) / f64::from(ALCH_TEXT_CHUNK_ROWS));
        if is_engram_layer(layer) {
            cost += engram_extra;
        }
        if layer == 20 && input.prompt_total_tokens >= 16_384 {
            cost += idx20_extra;
        }
        cost
    };

    let max_g = 3u32.min(ALCH_LAYERS - input.current_layer);
    let mut chosen_g = 0u32;
    let mut accum = 0.0_f64;
    for k in 0..max_g {
        let l = input.current_layer + k;
        let lc = layer_marginal(l);
        if accum + lc <= verdict.headroom_ms {
            accum += lc;
            chosen_g = k + 1;
            if is_engram_layer(l) || (l == 20 && input.prompt_total_tokens >= 16_384) {
                break;
            }
        } else {
            break;
        }
    }

    if chosen_g == 0 {
        verdict.block_mask |= ALCH_BLOCK_DECODE_TOO_SLOW;
        verdict.enabled = false;
        return Ok(AlchFusedStepPlan {
            mode: AlchMode::Disabled,
            verdict,
            chunk_rows: 0,
            layers_this_step: 0,
            projected_step_ms: input.gate.measured_decode_step_ms,
            shape_audit_bf16,
            shape_audit_fp8,
        });
    }

    Ok(AlchFusedStepPlan {
        mode: AlchMode::LayeredFusion,
        verdict,
        chunk_rows: eff_chunk,
        layers_this_step: chosen_g,
        projected_step_ms: input.gate.measured_decode_step_ms + accum,
        shape_audit_bf16,
        shape_audit_fp8,
    })
}

/// Fail-closed wrapper around `plan_fused_step` that returns `Err(AlchError::Blocked)`
/// unless ALCH layered fusion is actively permitted.
pub fn require_fused_step(input: &AlchFusedStepInput) -> Result<AlchFusedStepPlan, AlchError> {
    let plan = plan_fused_step(input)?;
    if plan.mode == AlchMode::LayeredFusion && plan.verdict.enabled {
        Ok(plan)
    } else {
        Err(AlchError::Blocked)
    }
}

impl AlchPrefillFsm {
    pub const fn new() -> Self {
        Self {
            state: AlchPrefillState::Idle,
            seq_id: 0,
            current_layer: 0,
            chunk_rows: 0,
            arena_generation: 0,
            arena_reserved: false,
            yoco_active: false,
        }
    }

    pub fn transition(
        &mut self,
        next_state: AlchPrefillState,
        seq_id: u32,
        layer: u32,
        chunk_rows: u32,
    ) -> Result<(), AlchError> {
        if layer > ALCH_LAYERS {
            return Err(AlchError::Invalid);
        }
        let ok = match self.state {
            AlchPrefillState::Idle => next_state == AlchPrefillState::New && seq_id != 0,
            AlchPrefillState::New => matches!(
                next_state,
                AlchPrefillState::Yoco | AlchPrefillState::Budgeted | AlchPrefillState::Aborted
            ),
            AlchPrefillState::Yoco => {
                matches!(next_state, AlchPrefillState::Done | AlchPrefillState::Aborted)
            }
            AlchPrefillState::Budgeted => matches!(
                next_state,
                AlchPrefillState::Suspended | AlchPrefillState::Done | AlchPrefillState::Aborted
            ),
            AlchPrefillState::Suspended => matches!(
                next_state,
                AlchPrefillState::Budgeted | AlchPrefillState::Aborted
            ),
            AlchPrefillState::Done | AlchPrefillState::Aborted => {
                next_state == AlchPrefillState::Idle
            }
        };
        if !ok {
            return Err(AlchError::BadTransition);
        }
        if self.state != AlchPrefillState::Idle
            && next_state != AlchPrefillState::Idle
            && seq_id != self.seq_id
        {
            return Err(AlchError::BadTransition);
        }
        if next_state == AlchPrefillState::Suspended
            && (layer == 0 || layer >= ALCH_LAYERS || chunk_rows == 0)
        {
            return Err(AlchError::BadTransition);
        }

        self.state = next_state;
        match next_state {
            AlchPrefillState::Idle => {
                self.seq_id = 0;
                self.current_layer = 0;
                self.chunk_rows = 0;
                self.arena_reserved = false;
                self.yoco_active = false;
            }
            AlchPrefillState::New => {
                self.seq_id = seq_id;
                self.current_layer = 0;
                self.chunk_rows = chunk_rows;
                self.arena_reserved = false;
                self.yoco_active = false;
            }
            AlchPrefillState::Yoco => {
                self.yoco_active = true;
                self.current_layer = layer;
                self.chunk_rows = chunk_rows;
            }
            AlchPrefillState::Suspended => {
                self.current_layer = layer;
                self.chunk_rows = chunk_rows;
                self.arena_reserved = true;
                self.arena_generation = self.arena_generation.wrapping_add(1);
            }
            AlchPrefillState::Budgeted => {
                self.current_layer = layer;
                self.chunk_rows = chunk_rows;
            }
            AlchPrefillState::Done | AlchPrefillState::Aborted => {
                self.current_layer = layer;
                self.arena_reserved = false;
                self.yoco_active = false;
            }
        }
        Ok(())
    }

    /// Returns `false` if a decode step or speculative rollback for `decode_seq_id`
    /// would touch a suspended prefill's arena or sequence state.
    pub fn decode_isolation_ok(&self, decode_seq_id: u32, writes_suspension_arena: bool) -> bool {
        if self.state != AlchPrefillState::Suspended && !self.arena_reserved {
            return true;
        }
        if writes_suspension_arena || decode_seq_id == self.seq_id {
            return false;
        }
        true
    }
}

pub fn tight_yoco_layer39_full_rows(total_tokens: u32) -> u32 {
    u32::from(total_tokens > 0)
}

pub fn tight_yoco_late_row_layers(total_tokens: u32) -> u32 {
    if total_tokens == 0 {
        return 0;
    }
    let mut sum = tight_yoco_layer39_full_rows(total_tokens);
    for k in 0..=17u32 {
        let need = ALCH_WINDOW + (ALCH_WINDOW - 1) * k;
        sum = sum.saturating_add(total_tokens.min(need));
    }
    sum
}

pub fn prefix_cut_min_reuse_prob() -> f64 {
    f64::from(ALCH_TIGHT_YOCO_4K_ROW_LAYERS)
        / (50_694.0 + f64::from(ALCH_TIGHT_YOCO_4K_ROW_LAYERS))
}

pub fn prefix_cut_worthwhile(expected_reuse_prob: f64) -> bool {
    expected_reuse_prob.is_finite()
        && (0.0..=1.0).contains(&expected_reuse_prob)
        && expected_reuse_prob > prefix_cut_min_reuse_prob()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    fn passing_gate() -> AlchGateInput {
        AlchGateInput {
            explicit_enable: true,
            canonical_parity_proven: true,
            has_real_decode_measurement: true,
            has_real_memory_probe: true,
            measured_decode_step_ms: 42.0,
            max_decode_step_ms: 55.0,
            target_itl_cap_ms: 72.0,
            suspension_arena_bytes: 48 * MIB,
            real_avail_bytes: [4 * GIB, 4 * GIB, 4 * GIB],
            concurrent_workload_bytes: [0, 0, 0],
        }
    }

    #[test]
    fn default_gate_fails_closed_and_live_decode_blocked() {
        let v = check_preconditions(&AlchGateInput::default()).unwrap();
        assert!(!v.enabled);
        assert_ne!(v.block_mask & ALCH_BLOCK_DISABLED, 0);
        assert_ne!(v.block_mask & ALCH_BLOCK_PARITY_UNPROVEN, 0);
        assert_ne!(v.block_mask & ALCH_BLOCK_NO_DECODE_MEASUREMENT, 0);
        assert_ne!(v.block_mask & ALCH_BLOCK_ARENA_UNRESERVED, 0);
        assert_ne!(v.block_mask & ALCH_BLOCK_NO_MEM_PROBE, 0);
        assert_ne!(v.block_mask & ALCH_BLOCK_MEM_HEADROOM_FLOOR, 0);

        for live_dec in [83.2, 87.2, 105.0] {
            let mut g = passing_gate();
            g.measured_decode_step_ms = live_dec;
            let v = check_preconditions(&g).unwrap();
            assert!(!v.enabled);
            assert!(v.rho > 1.0);
            assert_eq!(v.headroom_ms, 0.0);
            assert_ne!(v.block_mask & ALCH_BLOCK_DECODE_CONSERVATION_VIOLATED, 0);
        }
    }

    #[test]
    fn strict_3gib_floor_and_parity_arena_boundaries() {
        let mut g = passing_gate();
        g.real_avail_bytes[1] = 3 * GIB + 48 * MIB;
        let v = check_preconditions(&g).unwrap();
        assert!(!v.enabled);
        assert!(!v.headroom_ok[1]);
        assert_eq!(v.block_mask, ALCH_BLOCK_MEM_HEADROOM_FLOOR);

        g.real_avail_bytes[1] = 3 * GIB + 48 * MIB + 1;
        let v = check_preconditions(&g).unwrap();
        assert!(v.enabled);
        assert_eq!(v.block_mask, ALCH_BLOCK_NONE);

        g.canonical_parity_proven = false;
        let v = check_preconditions(&g).unwrap();
        assert!(!v.enabled);
        assert_eq!(v.block_mask, ALCH_BLOCK_PARITY_UNPROVEN);

        g.canonical_parity_proven = true;
        g.max_decode_step_ms = f64::NAN;
        assert_eq!(check_preconditions(&g).unwrap_err(), AlchError::Invalid);
        g.max_decode_step_ms = -1.0;
        assert_eq!(check_preconditions(&g).unwrap_err(), AlchError::Invalid);
    }

    #[test]
    fn shape_audit_sarathi_and_yoco_anchors() {
        assert_eq!(projection_launch(4096, 4096, false), 4096);
        assert_eq!(projection_launch(1024, 4096, false), 1024);
        assert_eq!(projection_launch(1031, 4096, false), 1031);
        assert_eq!(projection_launch(16, 4096, false), 17);
        assert_eq!(projection_launch(16, 4096, true), 65);
        assert_eq!(projection_launch(64, 4096, true), 65);

        let a = audit_mixed_shape(1024, 7, 4096, false).unwrap();
        assert!(!a.matches_canonical_prefill);
        assert!(!a.matches_canonical_fused);
        assert!(a.requires_parity_proof);

        assert!((moe_expected_experts(23) - 116.1).abs() < 0.2);
        assert!((moe_expected_experts(71) - 257.6).abs() < 0.2);
        assert!(sarathi_extra_4k_gb(16, 7) > 3000.0);
        assert!(sarathi_extra_4k_gb(1024, 7) < 300.0);

        assert_eq!(tight_yoco_layer39_full_rows(4096), 1);
        assert_eq!(tight_yoco_late_row_layers(4096), ALCH_TIGHT_YOCO_4K_ROW_LAYERS);
        assert!(!prefix_cut_worthwhile(0.30));
        assert!(prefix_cut_worthwhile(0.31));
    }

    #[test]
    fn fsm_isolation_and_fused_planner_invariants() {
        let mut fsm = AlchPrefillFsm::new();
        assert_eq!(
            fsm.transition(AlchPrefillState::Suspended, 1, 10, 1024),
            Err(AlchError::BadTransition)
        );
        fsm.transition(AlchPrefillState::New, 42, 0, 1024).unwrap();
        fsm.transition(AlchPrefillState::Budgeted, 42, 0, 1024).unwrap();
        fsm.transition(AlchPrefillState::Suspended, 42, 12, 1024).unwrap();
        assert!(fsm.decode_isolation_ok(99, false));
        assert!(!fsm.decode_isolation_ok(99, true));
        assert!(!fsm.decode_isolation_ok(42, false));

        let mut rng: u64 = 0xA3C0_DE17_2026;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let chunks = [0u32, 64, 512, 513, 1024, 2048];
        for _ in 0..2048 {
            let mut g = AlchGateInput {
                explicit_enable: (next() & 1) != 0,
                canonical_parity_proven: (next() & 1) != 0,
                has_real_decode_measurement: (next() % 5) != 0,
                has_real_memory_probe: (next() % 5) != 0,
                measured_decode_step_ms: (next() % 1200) as f64 * 0.1,
                max_decode_step_ms: 55.0,
                target_itl_cap_ms: 72.0,
                suspension_arena_bytes: (next() % 96) * MIB,
                real_avail_bytes: [0; ALCH_WORLD_SIZE],
                concurrent_workload_bytes: [0; ALCH_WORLD_SIZE],
            };
            for r in 0..ALCH_WORLD_SIZE {
                g.real_avail_bytes[r] = (next() % 10) * GIB + (next() % 256) * MIB;
                g.concurrent_workload_bytes[r] = (next() % 4) * GIB;
            }
            let input = AlchFusedStepInput {
                gate: g,
                pending_prefill_tokens: 1 + (next() % 8192) as u32,
                active_decoders: 1 + (next() % 16) as u32,
                current_layer: (next() % u64::from(ALCH_LAYERS)) as u32,
                requested_chunk_rows: chunks[(next() % 6) as usize],
                has_vision_rows: (next() & 1) != 0,
                marginal_layer_ms: 0.0,
                engram_layer_extra_ms: 0.0,
                idx20_extra_ms: 0.0,
                prompt_total_tokens: if (next() & 1) != 0 { 4096 } else { 65_536 },
            };
            let p = plan_fused_step(&input).expect("valid inputs never return Invalid");
            if p.mode == AlchMode::LayeredFusion {
                assert!(require_fused_step(&input).is_ok());
                assert!(p.verdict.enabled);
                assert!(p.projected_step_ms <= 72.0 + 1e-9);
                assert!((1..=3).contains(&p.layers_this_step));
                if input.has_vision_rows {
                    assert!(p.chunk_rows <= ALCH_VISION_MAX_CHUNK_ROWS);
                } else {
                    assert!(p.chunk_rows <= ALCH_TEXT_CHUNK_ROWS);
                }
                for r in 0..ALCH_WORLD_SIZE {
                    assert!(p.verdict.post_avail_bytes[r] > ALCH_HARD_HEADROOM_FLOOR_BYTES as i64);
                }
            } else {
                assert_eq!(p.mode, AlchMode::Disabled);
                assert!(!p.verdict.enabled);
                assert_ne!(p.verdict.block_mask, 0);
                assert_eq!(require_fused_step(&input).unwrap_err(), AlchError::Blocked);
            }
        }
    }
}
