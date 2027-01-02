#!/usr/bin/env python3
"""D46 corrected admission/residency/prediction model for the actual arm-1 launch.

Source pins:
  * control plane: HaloMesh-dspine2 db0143abed1c91c5c69f984f0cd69f7df934949d
    + lab/cand-c-v3d/cand_c_v3d_overlay_vs_b8.patch
  * runtime: research128/cand-c-v7b-cross/src/kernels

Everything here is source-derived arithmetic or an explicitly labelled estimate.
No device, SSH, network, HIP, cargo, model weights, or user data is touched.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

GIB = 1 << 30
MIB = 1 << 20

# ---------------------------------------------------------------------------
# Source constants (control-plane v3d and cand-c-v7b runtime)
# ---------------------------------------------------------------------------
KV_PAGE_BYTES = 113_920          # halomesh_engine.h:24 HM_KV_PAGE_BYTES
KV_PAGE_CAP = 37_701             # halomesh_engine.h:25 HM_KV_PAGE_SLOTS
PAGE_TOKENS = 128                # runtime_internal.hpp kWindow / prefix.rs PAGE_TOKENS
PAGE_ROWS = 320                  # HM_PAGE_ROWS
LATENT_BYTES_PER_ROW = 288
INDEX_BYTES_PER_ROW = 68
CONTEXT_MAX = 1_048_576          # ffi.rs HM_CONTEXT_MAX; main.rs parse_context_env default
PAGE_TABLE_STRIDE = CONTEXT_MAX // PAGE_TOKENS  # 8192
MAX_SEQ_SLOTS = 256              # halomesh_engine.h HM_STEP_MAX_SLOTS
MAX_BATCH_SEQS_DEFAULT = 64      # ffi.rs DEFAULT_MAX_BATCH_SEQS
SCHEDULER_MAX_SEQS = 256         # scheduler.rs DEFAULT_MAX_SEQS
PREFIX_SLOTS = 128               # runtime_internal.hpp kPrefixSlots
PREFIX_TAIL_TOKENS = 32_768
SPEC_MAX_DRAFTS = 512            # runtime_internal.hpp kSpecMaxDrafts
SPEC_MAX_ROWS = SPEC_MAX_DRAFTS + 1
SPEC_BATCH_ROWS = 576            # runtime_internal.hpp kSpecBatchRows
MAX_DRAFTS_BLOCK = 8             # runtime_internal.hpp kMaxDraftBlock
DSPINE2_K_DEFAULT = 8            # runtime_internal.hpp kDspine2Block / e.dspine2_k default
DSPINE2_HYBRID_MAX_ROWS = 16     # runtime_internal.hpp kDspine2HybridMaxRows
DSPINE2_HYBRID_MAX_DRAFTS = 15
DRAFT_PROBE_STEPS = 4            # runtime_internal.hpp kDraftProbeSteps
MAX_ROWS = 8192                  # halomesh_engine.h HM_STEP_PREFILL_RING_TOKENS
PREFILL_RING_TOKENS = MAX_ROWS
LAYERS = 40                      # runtime_internal.hpp kLayers
WINDOW = 128
WINDOW_BYTES = 528
KVDIM = 512
KINDEX_TOP_K = 512
KVOCAB = 129_280
HIDDEN = 5120
RDMA_SLOTS = 8                   # halomesh_transport.h HM_RDMA_RING_DEPTH
HM_RDMA_MAX_SLOTS = 64
LIVE_PREFIX_GRANULARITY = 128
LIVE_PREFIX_MIN_TOKENS = 129
COLD_PREFILL = 409_600
SHORT_PREFILL = 1_024
ADAPTIVE_STARVATION_GAP_SECS = 10
MIXED_PREFILL_MIN_HARD = 16
MIXED_PREFILL_MAX_HARD = 512
SOLO_PREFILL_DEFAULT = 4096
MAX_TOKENS_DEFAULT_HTTP = 32_768 # http.rs default_max_tokens
MAX_TOKENS_LIMIT_HTTP = 384_000
MAX_BODY_BYTES_HTTP = 16 * MIB
MAX_PARKED_SESSIONS_DEFAULT = 128 # session.rs
SESSION_TTL_SECS_DEFAULT = 300
PREFIX_PRELOAD_MAX_FILES = 64     # runtime_internal.hpp preload defaults
PREFIX_PRELOAD_BYTES = 512 * MIB
ENGRAM_ROW_BYTES = 272            # HM_ENGRAM_ROW_SLOT_BYTES
ENGRAM_BLOCK_BYTES = 4096
ENGRAM_RESERVE = 256 * MIB
ENGRAM_TIER1_CAP = 10_000_000     # engine.cpp engram_policy cap
ENGRAM_TIER1_BUDGET_BYTES_PER_ROW = 384  # runtime_internal.hpp kTier1BytesPerRow
ENGRAM_LAYERS = 2
ENGRAM_LAYER_IDS = (1, 14)
ENGRAM_OWNER_ROTATION = 2
ENGRAM_PRIMES = (
    (16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
     16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
     16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463),
    (16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
     16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
     16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889),
)
ENGRAM_QD = 64
ENGRAM_READER_STAGING_BYTES = 2 * ENGRAM_QD * ENGRAM_BLOCK_BYTES
ENGRAM_TOKEN_MAP_BYTES = KVOCAB * 4
ENGRAM_PREFETCH_JOB_IDS_BYTES = 2 * 2 * MAX_ROWS * 8 * 8

# Runtime workspace / prefix constants (runtime_internal.hpp, workspace.cpp)
RING_STATE_BYTES = WINDOW_BYTES * LAYERS * WINDOW            # 2,703,360
RING_ALIGNMENT_BYTES = 1_966
ACTIVE_WINDOW_RING_BYTES = RING_STATE_BYTES + RING_ALIGNMENT_BYTES
COMPRESSOR_STATE_BYTES = 3 * 4 * KVDIM * 4
ACTIVE_SEQ_STATE_BYTES = ACTIVE_WINDOW_RING_BYTES + COMPRESSOR_STATE_BYTES  # 2,729,902
CHECKPOINT_BYTES = ACTIVE_SEQ_STATE_BYTES
PAGE_PAYLOAD_BYTES = KV_PAGE_BYTES
PREFIX_SLOTS = 128
PREFIX_DRAFT_OFFSET = RING_STATE_BYTES + COMPRESSOR_STATE_BYTES
DFLY_WINDOW_BYTES = 3 * WINDOW * KVDIM * 2
PREFIX_DFLY_WINDOW = PREFIX_DRAFT_OFFSET + HIDDEN * 2 + 3 * KINDEX_TOP_K * 4
PREFIX_BYTES_EXT = PREFIX_DRAFT_OFFSET + (PREFIX_DFLY_WINDOW - PREFIX_DRAFT_OFFSET) + DFLY_WINDOW_BYTES
PREFIX_STORAGE_TOTAL = PREFIX_SLOTS * PREFIX_BYTES_EXT
WINDOW_RING_TOTAL = MAX_SEQ_SLOTS * RING_STATE_BYTES
PAGE_TABLE_DEV_TOTAL = MAX_SEQ_SLOTS * PAGE_TABLE_STRIDE * 4
COMPRESSOR_DEV_TOTAL = MAX_SEQ_SLOTS * COMPRESSOR_STATE_BYTES

GATHER_BYTES = 4096 * 1280 * 2       # kGatherBytes = kAttnBatchRows*kQLora*2
ATTENTION_BATCH_BYTES = 14_368       # sizeof(AttentionBatch): 256*56 + 32
ENGRAM_LANDING_BYTES = 2 * 2 * (MAX_ROWS * 8 * ENGRAM_ROW_BYTES)  # 71,303,168
STAGING_BYTES_DUAL = (
    MAX_ROWS * 6 * 4 * 4
    + 2 * LAYERS * ATTENTION_BATCH_BYTES
    + MAX_ROWS * 2 * 4
    + ENGRAM_LANDING_BYTES
    + GATHER_BYTES * (1 + 1)
    + 4096
    + 4096
)                                    # 94,284,288
DSPINE2_HOST_STAGE_BYTES = (
    (16 * 8 * 1024) * (4 + 4)
    + (16 * 8 * 1024) * 4
    + (16 * 8 * 1024) * 4
    + 2 * (16 * 7 * 1024) * 4
    + (16 * 1024) * 4
)                                    # 3,080,192
DSPINE2_VECTOR_RESERVE_BYTES = (
    (16 * 8 * 1024) * 8 * 3 + 2 * (16 * 8 * 1024) * 4 * 3
)                                    # 6,291,456
DSPINE2_HOST_FIXED_BYTES = DSPINE2_HOST_STAGE_BYTES + DSPINE2_VECTOR_RESERVE_BYTES

# v7b runtime additions
DIST_INDEX_HALF_CAP = 1703
DIST_INDEX_LAYER20_CAP = 341
DIST_INDEX_HALF_ID_WORDS = 512       # kTopTokens
DIST_INDEX_LAYER20_ID_WORDS = 512 + 2048  # kTopTokens + kTopBlocks
DIST_INDEX_PEER_SLOT_WORDS = max(
    DIST_INDEX_HALF_CAP * DIST_INDEX_HALF_ID_WORDS,
    DIST_INDEX_LAYER20_CAP * DIST_INDEX_LAYER20_ID_WORDS,
)
DIST_INDEX_SCRATCH_WORDS = 2 * DIST_INDEX_PEER_SLOT_WORDS  # 1,745,920
DIST_INDEX_HOST_BYTES = DIST_INDEX_SCRATCH_WORDS * 4       # 6,983,680 per Engine
DECODE_GRAPH_ROWS = 16               # runtime_internal.hpp kDecodeRows 1..16
DECODE_GRAPH_BYTES = 16              # two pointers in struct DecodeGraph
MR_FFN_LAYERS = 40
MR_FFN_MAX_ROW_SHAPES = 24
MR_FFN_KEY_BYTES = 80                # LP64 layout of MrFfnKey
MR_FFN_CELL_BYTES = 104              # MrFfnKey 80 + DecodeGraph 16 + State 1, padded to 8
RDMA_PAYLOAD_BYTES = 4096 * HIDDEN * 4  # kRdmaMaxPayload = 80 MiB
RDMA_FIXED_BYTES = (
    4 * RDMA_SLOTS * RDMA_PAYLOAD_BYTES
    + (2 * 5 + 64) * 4096
)                                    # 2,684,657,664
EXPERT_DESC_AND_ERROR_BYTES = 3_024_916  # reported peak-176 loader-b ledger (3,024,912 + 4B err)
SNAPSHOT_HOST_BUFFER_BYTES = 32 * MIB
SUFFIX_SPECULATOR_BYTES_PER_USER_EST = 21_495_808  # peak-review-120 estimate, not fresh trace
SOFTWARE_CACHE_128K_HOST_EST = 3_153_920
DEFAULT_USER_QUOTA_DIVISOR = 4

# Stale measured anchor conditions from lab/peak-review-120 (reported, not remeasured).
HEADROOM_ANCHOR = {
    "source": "lab/peak-review-120/REPORT.md Sec 3.2 (Native B postlow base)",
    "pool_mib": 1024,
    "pool_hip_graphs": False,
    "engram_hot_rank0": 9_126_805_504,  # 8.5 GiB
    "postlow_base_gib": 4.788281,
    "floor_bytes": 3 * GIB,
    "reported_engram_anon_gib": {0: 8.2407, 1: 8.6990, 2: 8.6991},
    "anchor_config_note": "pool 1024 MiB, Engram 8.5/9/9 GiB, HIP_GRAPHS=0, snapshot unset",
}


@dataclass(frozen=True)
class DeploymentConfig:
    name: str
    kv_pool_bytes: int = 4 << 30
    node_budget_bytes: int = 134_217_728_000
    backbone_bytes: int = 99_000_000_000
    drafter_bytes: int = 6_500_000_000
    gateway_engram_hot_bytes: int = 8_053_063_680   # 7.5 GiB
    worker_engram_hot_bytes: int = 8_589_934_592    # 8.0 GiB
    hip_graphs: bool = True
    dist_index: bool = True
    mr_ffn_mode: int = 1
    dspine2_batch_save: bool = True
    prefill_pingpong: bool = True
    adaptive_mixed_all: bool = True
    spec_enabled: bool = True
    batch_spec_adaptive: bool = True
    spec_max_active: int = 8
    spec_multi_k: int = 3
    dspine2_k: int = DSPINE2_K_DEFAULT
    # Not enumerated in the arm-1 prompt: D40 launcher template used 512/512;
    # source defaults are 128/128 (tested via SOURCE_SUFFIX_DEFAULT below).
    cp_suffix_max_k: int = 512
    runtime_suffix_max_k: int = 512
    user_quota_override: int | None = None
    snapshot_dir_set: bool = False
    max_context_tokens: int = CONTEXT_MAX
    max_tokens_default: int = MAX_TOKENS_DEFAULT_HTTP
    max_tokens_scenario: int = 8_192
    max_batch_seqs: int = MAX_BATCH_SEQS_DEFAULT
    mixed_prefill_min: int = 128
    mixed_prefill_max: int = 512
    step_budget_ms: int = 250
    solo_prefill_chunk: int = 8_192
    gateway_reserves_engram: bool = False


ACTUAL_ARM1 = DeploymentConfig(name="arm1 actual launch config")
SOURCE_SUFFIX_DEFAULT = replace(
    ACTUAL_ARM1, name="arm1 with source-default suffix caps", cp_suffix_max_k=128,
    runtime_suffix_max_k=128,
)
CURRENT_1GIB_REFERENCE = DeploymentConfig(
    name="D40 solo-204 reference (1 GiB, graphs off, 8.5/9/9 Engram, snapshot set)",
    kv_pool_bytes=1 << 30,
    node_budget_bytes=106_573_741_824,
    gateway_engram_hot_bytes=9_126_805_504,
    worker_engram_hot_bytes=9_663_676_416,
    hip_graphs=False,
    dist_index=False,
    mr_ffn_mode=0,
    spec_max_active=3,
    spec_multi_k=4,
    snapshot_dir_set=True,
)


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def pad256(n: int) -> int:
    return (n + 255) // 256 * 256


def share3(n: int, rank: int) -> int:
    return n // 3 + int(rank < n % 3)


# ---------------------------------------------------------------------------
# Logical budget and physical KV pool
# ---------------------------------------------------------------------------
def logical_kv_accounting(cfg: DeploymentConfig) -> dict:
    if cfg.backbone_bytes + cfg.drafter_bytes > cfg.node_budget_bytes:
        raise ValueError("broken node budget invariant")
    base = cfg.node_budget_bytes - cfg.backbone_bytes - cfg.drafter_bytes
    reserved_engram = cfg.gateway_engram_hot_bytes if cfg.gateway_reserves_engram else 0
    kv_limit = base - reserved_engram
    quota = cfg.user_quota_override if cfg.user_quota_override is not None else max(kv_limit // 4, 1)
    enforced_kv_limit = base - cfg.gateway_engram_hot_bytes
    enforced_quota = cfg.user_quota_override if cfg.user_quota_override is not None else max(
        enforced_kv_limit // 4, 1
    )
    return {
        "node_budget_bytes": cfg.node_budget_bytes,
        "backbone_bytes": cfg.backbone_bytes,
        "drafter_bytes": cfg.drafter_bytes,
        "gateway_engram_hot_bytes": cfg.gateway_engram_hot_bytes,
        "gateway_engram_reserved_actual": reserved_engram,
        "kv_limit_bytes": kv_limit,
        "user_quota_bytes": quota,
        "kv_limit_if_gateway_reserved_engram_bytes": enforced_kv_limit,
        "user_quota_if_gateway_reserved_engram_bytes": enforced_quota,
    }


def kv_pool_pages(pool_bytes: int) -> int:
    return min(KV_PAGE_CAP, pool_bytes // KV_PAGE_BYTES)


def kv_pool_allocated_bytes(pool_bytes: int, hip_graphs: bool) -> int:
    return (kv_pool_pages(pool_bytes) + int(hip_graphs)) * KV_PAGE_BYTES


def kv_pool_2mib_bo_mib(pool_bytes: int, hip_graphs: bool) -> int:
    """2 MiB GTT BO alignment projection used by peak-review-120 / N2 cliff."""
    allocated = kv_pool_allocated_bytes(pool_bytes, hip_graphs)
    return ceil_div(allocated, 2 * MIB) * 2


# ---------------------------------------------------------------------------
# Page geometry, rollback bound, per-stream state
# ---------------------------------------------------------------------------
def spec_verify_plan_rows(pending_draft_count: int, start_pos: int, emitted: int,
                          max_tokens: int) -> int:
    """Port of spec.cpp:202-216 spec_verify_plan().rows (V including bonus row)."""
    k = min(pending_draft_count, SPEC_MAX_DRAFTS)
    out_rem = SPEC_MAX_ROWS if max_tokens == 0 else (
        max_tokens - emitted if emitted < max_tokens else 0
    )
    ctx_rem = max(0, CONTEXT_MAX - start_pos)
    return min(k + 1, SPEC_MAX_ROWS, ctx_rem, out_rem)


def pages_for(prompt: int, max_tokens: int = 8_192,
              rollback_tokens: int = 0, context_max: int = CONTEXT_MAX) -> int:
    """Source-tight page bound; no implicit rollback constant.

    With max_tokens > 0: prefill emits token 0, so processed_peak = prompt +
    max_tokens - 1 and pages = ceil(processed_peak / 128). Verify transient rows
    satisfy processed + V <= prompt + max_tokens - 1, so rollback needs no extra
    permanent pages. rollback_tokens is an explicit conservative modeling knob.
    """
    if min(prompt, max_tokens, rollback_tokens) < 0:
        raise ValueError("negative token count")
    if prompt + max_tokens > context_max and max_tokens:
        raise ValueError("outside context")
    if max_tokens == 0:
        if rollback_tokens:
            raise ValueError("rollback extra requires finite max_tokens")
        return ceil_div(context_max, PAGE_TOKENS)
    if rollback_tokens:
        return ceil_div(prompt + max_tokens + rollback_tokens, PAGE_TOKENS)
    return ceil_div(prompt + max_tokens - 1, PAGE_TOKENS)


def simulate_decode_pages(prompt: int, max_tokens: int, drafts_per_step: list[int]) -> int:
    """Execute the source processed/emitted/page invariant for a draft schedule."""
    processed = prompt
    emitted = 1  # prefill emits the first token
    peak_pages = ceil_div(prompt, PAGE_TOKENS)
    for pending in drafts_per_step:
        if emitted >= max_tokens:
            break
        rows = spec_verify_plan_rows(pending, processed, emitted, max_tokens)
        if rows <= 0:
            break
        peak_pages = max(peak_pages, ceil_div(processed + rows, PAGE_TOKENS))
        accepted = min(rows, max_tokens - emitted)
        processed += accepted
        emitted += accepted
        peak_pages = max(peak_pages, ceil_div(processed, PAGE_TOKENS))
    return peak_pages


def kv_layout(pages: int) -> dict:
    latent = pages * PAGE_ROWS * LATENT_BYTES_PER_ROW
    index = pages * PAGE_ROWS * INDEX_BYTES_PER_ROW
    return {"pages": pages, "latent": latent, "index": index, "kv": latent + index}


def prefix_target_tokens(count: int) -> int:
    return ((count - 1) // PAGE_TOKENS) * PAGE_TOKENS if count > 1 else 0


def per_stream_ledger(prompt: int = 409_600, max_tokens: int = 8_192,
                      rollback_tokens: int = 0, sampled: bool = True) -> dict:
    pages_exact = pages_for(prompt, max_tokens, 0)
    pages_extra = pages_for(prompt, max_tokens, rollback_tokens)
    target = prefix_target_tokens(prompt)
    prefix_pages = target // PAGE_TOKENS
    prefix_tail = min(PREFIX_TAIL_TOKENS, target)
    seq_host = PAGE_TABLE_STRIDE * 4 + 3 * 65_536 * 4
    sparse = 8 * 12_296 if sampled else 0
    return {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "rollback_tokens": rollback_tokens,
        "pages_exact": pages_exact,
        "pages_with_explicit_rollback": pages_extra,
        "layout_exact": kv_layout(pages_exact),
        "layout_with_explicit_rollback": kv_layout(pages_extra),
        "seq_host_greedy": seq_host,
        "seq_host_sampled": seq_host + sparse,
        "prefix_target_tokens": target,
        "prefix_checkpoint_pages": prefix_pages,
        "prefix_checkpoint_host": prefix_tail * 4 + prefix_pages * 4,
        "prefix_checkpoint_gpu_state": PREFIX_BYTES_EXT,
        "eng_hist_bytes": 3 * 8,
        "control_plane_lease_bytes": ACTIVE_SEQ_STATE_BYTES,
    }


def software_checkpoint_charge(prompt: int = 409_600) -> dict:
    full_blocks = prompt // PAGE_TOKENS
    delta = CHECKPOINT_BYTES + full_blocks * PAGE_PAYLOAD_BYTES
    return {
        "prompt": prompt,
        "full_pages": full_blocks,
        "tail_tokens": prompt % PAGE_TOKENS,
        "charge_bytes": delta,
        "charge_mib": delta / MIB,
        "host_est_bytes": estimate_software_cache_host(prompt),
    }


def estimate_software_cache_host(prompt: int) -> int:
    return round(SOFTWARE_CACHE_128K_HOST_EST * prompt / 131_072)


# ---------------------------------------------------------------------------
# Engram policy and corrected struct-layout estimate
# ---------------------------------------------------------------------------
def _next_pow2_at_least(n: int, minimum: int = 8) -> int:
    cap = minimum
    while cap < n:
        cap <<= 1
    return cap


def engram_column_owner(col: int) -> int:
    ngram_idx, head = divmod(col, 8)
    return (head + ngram_idx + ENGRAM_OWNER_ROTATION) % 3


def engram_local_columns(rank: int) -> list[int]:
    return [c for c in range(24) if engram_column_owner(c) == rank]


def engram_local_starts(layer: int, rank: int) -> dict[int, int]:
    cursor = 0
    starts = {}
    for col in engram_local_columns(rank):
        starts[col] = cursor
        cursor += ENGRAM_PRIMES[layer][col]
    return starts


def engram_policy(rank: int, hot_bytes: int) -> dict:
    out = {"rank": rank, "hot_bytes": hot_bytes, "family": None, "pin_rows": 0,
           "pin_bytes": 0, "tier1_rows": 0, "remaining_after_pin": 0}
    if hot_bytes <= ENGRAM_RESERVE:
        return out
    budget = hot_bytes - ENGRAM_RESERVE
    starts = engram_local_starts(0, rank)
    local_cols = engram_local_columns(rank)
    for family in (1, 2, 0):
        first = 0
        rows = 0
        contiguous = True
        for col in local_cols:
            if col // 8 != family:
                continue
            if not rows:
                first = starts[col]
            if first + rows != starts[col]:
                contiguous = False
            rows += ENGRAM_PRIMES[0][col]
        if not rows or not contiguous or rows > budget // ENGRAM_ROW_BYTES:
            continue
        out.update({"family": family, "pin_rows": rows, "pin_bytes": rows * ENGRAM_ROW_BYTES,
                    "first_local_row": first})
        budget -= rows * ENGRAM_ROW_BYTES
        break
    tier1 = min(budget // 2 // ENGRAM_TIER1_BUDGET_BYTES_PER_ROW, ENGRAM_TIER1_CAP)
    if tier1 < 2:
        tier1 = 0
    out["tier1_rows"] = tier1
    out["remaining_after_pin"] = budget
    return out


def engram_tier1_alloc_estimate(tier1_rows: int) -> dict:
    """Exact-layout estimate for S3-FIFO cache (two layers) per engram_io.cpp.

    Struct sizes on LP64: CacheSlot 296 B (round up from 290), GhostEntry 24 B
    (round up from 20), TableEntry 16 B. OpenMap doubles to a power of two
    (>= 2*capacity+8), not the raw minimum. free_stack/ghost_free reserve capacity.
    """
    if not tier1_rows:
        return {"two_layers": 0}
    capacity = tier1_rows
    small_cap = capacity // 10
    ghost = max(1, capacity // 4)
    slot = 296
    ghost_entry = 24
    map_entry = 16
    map_entries = _next_pow2_at_least(capacity * 2 + 8)
    ghost_map_entries = _next_pow2_at_least(ghost * 2 + 8)
    per_layer = (
        capacity * slot
        + capacity * 4
        + map_entries * map_entry
        + ghost * ghost_entry
        + ghost * 4
        + ghost_map_entries * map_entry
    )
    return {
        "capacity_rows": capacity,
        "small_rows": small_cap,
        "ghost_rows": ghost,
        "slot_bytes": slot,
        "ghost_entry_bytes": ghost_entry,
        "map_entry_bytes": map_entry,
        "map_entries": map_entries,
        "ghost_map_entries": ghost_map_entries,
        "per_layer": per_layer,
        "two_layers": 2 * per_layer,
    }


def engram_rank_ledger(rank: int, hot_bytes: int) -> dict:
    policy = engram_policy(rank, hot_bytes)
    t1 = engram_tier1_alloc_estimate(policy["tier1_rows"])
    total = policy["pin_bytes"] + t1["two_layers"]
    return {**policy, **t1, "engram_anon_est_bytes": total,
            "engram_anon_est_gib": total / GIB}


# ---------------------------------------------------------------------------
# Runtime workspace / fixed per-rank allocations
# ---------------------------------------------------------------------------
def workspace_arena(rank: int, dual: bool = True) -> dict:
    """Port of workspace.cpp workspace_layout for DSpine2, LP64."""
    rows, hidden, slots, window = MAX_ROWS, HIDDEN, MAX_SEQ_SLOTS, WINDOW
    batch, inter, lanes = rows // 2, 768, 1 + int(dual)
    tail = share3(hidden // 32, rank) * 32
    width = slots * 127 + 576 * 513
    grouped = batch * (2 * (6 * hidden + 7 * inter) + 4 * (7 * 24 + 7))
    grouped += 4 + (384 + 6 * batch // 32) * 12
    schedule = ((1 + 64 + 512 * 66 + 1) * 4 + 15) // 16 * 16
    jobs = 64 * 7
    dedup = schedule + jobs * hidden * 2 + (jobs * inter + 64 * hidden) // 32 * 68
    strides = [40960] * 2 + [10240] * 3 + [1024, 2560, 24 * 1024, 24 * 528, 528,
               512 * 4, 2048 * 4, 4 * 10240, 10240, 96, 96, 96, 16, 24, 24, 384 * 4,
               20480, 32 * 68, 32 * 4, 4, 8192, 4, 4, 4, 1, 1, 1024, 1024, 256,
               2048, 2048, 2048, 2048, 4, 4]
    private = [(batch + window) * 528, 1 << 20, grouped, dedup, 384 * 4, 385 * 4,
               batch * 6 * 4, 128 << 20, 4 << 20, 32 << 20, 64 << 20, 256 << 10,
               batch * 640 * 4, 64 * 8192 * 4, 256, 256 * 2048 * 2, 256 * 25600 * 2]
    side = 3 * window * 1024
    bias = (LAYERS * 384 + 3 * 128) * 4
    parts = {
        "row arrays": sum(pad256(rows * s) for s in strides),
        "lane scratch": lanes * sum(map(pad256, private)),
        "attention and control": pad256(64) + pad256(width * 1024) + pad256(width * 4)
                               + 2 * pad256(bias),
        "rings, tables and saved picks": slots * (
            RING_STATE_BYTES + COMPRESSOR_STATE_BYTES + side + 10240 + 3 * 512 * 4 + 8192 * 4
        ) + 576 * 3 * 512 * 4,
        "DSpine work": 16 * 8 * (512 + 2 * 1024) * 4 + 2 * pad256(16 * 7 * tail * 2)
                        + pad256(16 * 7 * 4) + side,
        "rollback and logits": pad256(LAYERS * 576 * 528 + slots * COMPRESSOR_STATE_BYTES)
                               + 3 * 2 * 576 * 512 * 4 + 64 * 43104 * 4,
        "dfly_global_kv_bf16_side": (2048 * window * KVDIM * 2),
        "prefix": PREFIX_SLOTS * PREFIX_BYTES_EXT,
    }
    parts["total"] = sum(parts.values())
    return parts


def dspine_caches(rank: int) -> dict:
    tail = share3(5120 // 32, rank) * 32
    core = share3(8192 // 32, rank) * 32
    parts = {
        "core_head_bal": core * HIDDEN * 2,
        "core_embed_rep": 8192 * HIDDEN * 2,
        "tail_gu_h": 2 * tail * HIDDEN * 2,
        "tail_gu_e_cache": KVOCAB * 2 * tail * 2,
        "fp32_controls": 512 * 4,
    }
    parts["total"] = sum(parts.values())
    return parts


def staging_bytes(dual: bool = True) -> int:
    return (MAX_ROWS * 6 * 4 * 4 + 2 * LAYERS * ATTENTION_BATCH_BYTES + MAX_ROWS * 2 * 4
            + ENGRAM_LANDING_BYTES + GATHER_BYTES * (1 + int(dual)) + 4096 + 4096)


def dist_index_host_bytes(dual: bool = True, enabled: bool = True) -> int:
    engines = 2 if dual else 1
    return DIST_INDEX_HOST_BYTES * engines if enabled else 0


def mr_ffn_host_bytes(mode: int, hip_graphs: bool = True, fabric_slots: int = RDMA_SLOTS) -> int:
    if mode == 0 or not hip_graphs:
        return 0
    shapes = 1 if mode == 1 else MR_FFN_MAX_ROW_SHAPES if mode == 2 else None
    if shapes is None:
        raise ValueError(mode)
    return fabric_slots * MR_FFN_LAYERS * shapes * MR_FFN_CELL_BYTES


def graph_handle_bytes(hip_graphs: bool) -> int:
    if not hip_graphs:
        return 0
    handles = (DECODE_GRAPH_ROWS * 2 * LAYERS + DECODE_GRAPH_ROWS * LAYERS) * RDMA_SLOTS
    return handles * DECODE_GRAPH_BYTES


def runtime_fixed_ledger(rank: int, cfg: DeploymentConfig) -> dict:
    pages = kv_pool_pages(cfg.kv_pool_bytes)
    dual = cfg.prefill_pingpong
    parts = {
        "workspace_arena": workspace_arena(rank, dual)["total"],
        "staging": staging_bytes(dual),
        "kv_pool_alloc": kv_pool_allocated_bytes(cfg.kv_pool_bytes, cfg.hip_graphs),
        "kv_usable_bytes": pages * KV_PAGE_BYTES,
        "kv_guard_page_bytes": int(cfg.hip_graphs) * KV_PAGE_BYTES,
        "kv_refcount_and_freelist": 2 * pages * 4,
        "dspine_caches": dspine_caches(rank)["total"],
        "dspine_host_stage_and_reserves": DSPINE2_HOST_FIXED_BYTES,
        "rdma_fixed": RDMA_FIXED_BYTES,
        "expert_descriptors_and_error": EXPERT_DESC_AND_ERROR_BYTES,
        "dist_index_host": dist_index_host_bytes(dual, cfg.dist_index),
        "mr_ffn_host": mr_ffn_host_bytes(cfg.mr_ffn_mode, cfg.hip_graphs),
        "decode_graph_handles": graph_handle_bytes(cfg.hip_graphs),
        "snapshot_host_buffer": SNAPSHOT_HOST_BUFFER_BYTES if cfg.snapshot_dir_set else 0,
        "engram_reader_staging": ENGRAM_READER_STAGING_BYTES,
        "engram_token_map": ENGRAM_TOKEN_MAP_BYTES,
        "engram_prefetch_job_ids": ENGRAM_PREFETCH_JOB_IDS_BYTES,
    }
    parts["total_excl_model_weights_and_engram_caches"] = sum(
        v for k, v in parts.items() if k not in ("kv_usable_bytes", "kv_guard_page_bytes")
    )
    return parts


def projected_rank_ledger(rank: int, cfg: DeploymentConfig) -> dict:
    hot = cfg.gateway_engram_hot_bytes if rank == 0 else cfg.worker_engram_hot_bytes
    fixed = runtime_fixed_ledger(rank, cfg)
    engram = engram_rank_ledger(rank, hot)
    return {
        "rank": rank,
        "engram_hot_bytes": hot,
        "fixed": fixed,
        "engram_est": engram,
        "projected_total_excl_weights_est": (
            fixed["total_excl_model_weights_and_engram_caches"]
            + engram["engram_anon_est_bytes"]
        ),
    }


def config_host_additions(cfg: DeploymentConfig) -> dict:
    """Host allocations present in actual config but absent in the stale anchor."""
    parts = {
        "dist_index_host": dist_index_host_bytes(cfg.prefill_pingpong, cfg.dist_index),
        "mr_ffn_host": mr_ffn_host_bytes(cfg.mr_ffn_mode, cfg.hip_graphs),
        "decode_graph_handles": graph_handle_bytes(cfg.hip_graphs),
    }
    parts["total"] = sum(parts.values())
    parts["total_gib"] = parts["total"] / GIB
    return parts


# ---------------------------------------------------------------------------
# Host dynamic delta, quota, projection from stale anchor
# ---------------------------------------------------------------------------
def host_delta_estimate(streams: int, users: int = 1, cfg: DeploymentConfig = ACTUAL_ARM1,
                        prompt: int = 409_600, max_tokens: int = 8_192,
                        sampled: bool = True) -> dict:
    if streams < 0 or users < 0:
        raise ValueError("negative count")
    s = per_stream_ledger(prompt, max_tokens, 0, sampled)
    acct = logical_kv_accounting(cfg)
    cp = software_checkpoint_charge(prompt)
    quota = acct["kv_limit_bytes"] // DEFAULT_USER_QUOTA_DIVISOR if cfg.user_quota_override is None else cfg.user_quota_override
    retained = min(streams, quota // cp["charge_bytes"]) if cp["charge_bytes"] else 0
    parts = {
        "seq_state": streams * (s["seq_host_sampled"] if sampled else s["seq_host_greedy"]),
        "prefix_checkpoint_host": streams * s["prefix_checkpoint_host"],
        "token_vector_triple": streams * 3 * prompt * 4,
        "suffix_speculator_scopes": users * SUFFIX_SPECULATOR_BYTES_PER_USER_EST,
        "snapshot_host_buffer": SNAPSHOT_HOST_BUFFER_BYTES if cfg.snapshot_dir_set else 0,
        "software_checkpoint_host_est": retained * cp["host_est_bytes"],
    }
    parts["total"] = sum(parts.values())
    parts["total_gib"] = parts["total"] / GIB
    parts["software_checkpoints_retained"] = retained
    return parts


def headroom_projection(cfg: DeploymentConfig = ACTUAL_ARM1, streams: int = 8,
                        users: int = 1, sampled: bool = True) -> dict:
    """Adjust the stale peak-review-120 anchor to actual arm 1. Never measured."""
    anchor = HEADROOM_ANCHOR
    anchor_eng = engram_rank_ledger(0, anchor["engram_hot_rank0"])["engram_anon_est_gib"]
    actual_eng = engram_rank_ledger(0, cfg.gateway_engram_hot_bytes)["engram_anon_est_gib"]
    actual_bo_mib = kv_pool_2mib_bo_mib(cfg.kv_pool_bytes, cfg.hip_graphs)
    pool_delta_gib = -(actual_bo_mib - anchor["pool_mib"]) / 1024.0
    anchor_raw = kv_pool_allocated_bytes(1 << 30, anchor["pool_hip_graphs"])
    actual_raw = kv_pool_allocated_bytes(cfg.kv_pool_bytes, cfg.hip_graphs)
    pool_delta_raw_gib = -(actual_raw - anchor_raw) / GIB
    eng_delta_gib = anchor_eng - actual_eng
    additions = config_host_additions(cfg)
    dyn = host_delta_estimate(streams, users, cfg, sampled=sampled)
    projection = (
        anchor["postlow_base_gib"]
        + pool_delta_gib
        + eng_delta_gib
        - additions["total_gib"]
        - dyn["total_gib"]
    )
    projection_raw = (
        anchor["postlow_base_gib"]
        + pool_delta_raw_gib
        + eng_delta_gib
        - additions["total_gib"]
        - dyn["total_gib"]
    )
    floor = anchor["floor_bytes"] / GIB
    return {
        "classification": "projection_from_stale_anchor_not_measured",
        "measured": False,
        "anchor": anchor,
        "anchor_pool_mib": anchor["pool_mib"],
        "anchor_engram_est_gib": anchor_eng,
        "actual_engram_est_gib": actual_eng,
        "actual_2mib_bo_mib": actual_bo_mib,
        "pool_delta_2mib_gib": pool_delta_gib,
        "pool_delta_raw_gib": pool_delta_raw_gib,
        "engram_delta_gib": eng_delta_gib,
        "config_host_additions": additions,
        "dynamic_host_delta": dyn,
        "projected_remaining_gib_2mib": projection,
        "projected_remaining_gib_raw": projection_raw,
        "floor_gib": floor,
        "margin_vs_floor_gib_2mib": projection - floor,
        "passes_floor_projection": projection >= floor,
    }


# ---------------------------------------------------------------------------
# Admission gates and physical scaling limit
# ---------------------------------------------------------------------------
def admission_gates(cfg: DeploymentConfig, streams: int = 8,
                    max_tokens: int = 8_192, rollback_tokens: int = 0,
                    prompt: int = 409_600) -> list[dict]:
    s = per_stream_ledger(prompt, max_tokens, rollback_tokens)
    per_pages = s["pages_with_explicit_rollback"]
    need_pages = per_pages * streams
    usable = kv_pool_pages(cfg.kv_pool_bytes)
    acct = logical_kv_accounting(cfg)
    cp = software_checkpoint_charge(prompt)
    retained = acct["user_quota_bytes"] // cp["charge_bytes"]
    lease = streams * ACTIVE_SEQ_STATE_BYTES
    gates = [
        {"name": "HTTP/runtime context prompt+max_tokens<=context",
         "pass": prompt + max_tokens <= cfg.max_context_tokens,
         "detail": f"{prompt}+{max_tokens}<={cfg.max_context_tokens}"},
        {"name": "per-sequence page table (8192 pages)",
         "pass": per_pages <= PAGE_TABLE_STRIDE,
         "detail": f"{per_pages}<={PAGE_TABLE_STRIDE}"},
        {"name": "runtime physical KV page pool",
         "pass": need_pages <= usable,
         "detail": f"{need_pages} needed <= {usable} usable pages; margin {usable - need_pages} pages "
                   f"({(usable - need_pages) * KV_PAGE_BYTES} B)"},
        {"name": "control-plane logical active leases",
         "pass": lease <= acct["kv_limit_bytes"],
         "detail": f"{lease} <= {acct['kv_limit_bytes']} (actual engram_used=0)"},
        {"name": "worker max_batch_seqs",
         "pass": streams <= cfg.max_batch_seqs,
         "detail": f"{streams} <= {cfg.max_batch_seqs}"},
        {"name": "scheduler max_seqs",
         "pass": streams <= SCHEDULER_MAX_SEQS,
         "detail": f"{streams} <= {SCHEDULER_MAX_SEQS}"},
        {"name": "runtime step slots",
         "pass": streams <= MAX_SEQ_SLOTS,
         "detail": f"{streams} <= {MAX_SEQ_SLOTS}"},
        {"name": "runtime prefix slots",
         "pass": streams <= PREFIX_SLOTS,
         "detail": f"{streams} <= {PREFIX_SLOTS}"},
        {"name": "parked session slots",
         "pass": streams <= MAX_PARKED_SESSIONS_DEFAULT,
         "detail": f"{streams} <= {MAX_PARKED_SESSIONS_DEFAULT}"},
        {"name": "software PrefixCache user quota retention (soft, silent publish drop)",
         "pass": retained >= streams, "soft": True,
         "detail": f"quota={acct['user_quota_bytes']} charge={cp['charge_bytes']} "
                   f"retained_max={retained}; {streams} checkpoints need {streams * cp['charge_bytes']} B"},
        {"name": "mixed prefill+decode slot row budget (dynamic, not admission)",
         "pass": cfg.mixed_prefill_max + streams <= SPEC_BATCH_ROWS, "soft": True,
         "detail": f"{cfg.mixed_prefill_max}+{streams}<={SPEC_BATCH_ROWS}; pass disables spec verify if false"},
    ]
    return gates


def first_hard_gate(cfg: DeploymentConfig, streams: int = 8, max_tokens: int = 8_192,
                    rollback_tokens: int = 0) -> dict:
    gates = admission_gates(cfg, streams, max_tokens, rollback_tokens)
    for idx, gate in enumerate(gates):
        if not gate["pass"] and not gate.get("soft"):
            return {"first_fail_index": idx, **gate, "gates": gates}
    return {"first_fail_index": None, "name": None, "gates": gates}


def first_physical_pool_failure(cfg: DeploymentConfig, max_tokens: int = 8_192,
                                rollback_tokens: int = 0, prompt: int = 409_600) -> dict:
    per = pages_for(prompt, max_tokens, rollback_tokens)
    usable = kv_pool_pages(cfg.kv_pool_bytes)
    max_fit = usable // per
    failing_stream = max_fit + 1
    allocated = max_fit * per
    available = usable - allocated
    return {
        "ctx": {"prompt": prompt, "max_tokens": max_tokens},
        "per_stream_pages": per,
        "usable_pages": usable,
        "max_fit_streams": max_fit,
        "failing_stream_1based": failing_stream,
        "failing_page_within_stream_1based": available + 1,
        "needed_for_failing_stream": failing_stream * per,
        "short_pages": failing_stream * per - usable,
    }


def shared_aligned_prefix_tokens(a: list[int], b: list[int]) -> int:
    limit = max(0, min(len(a), len(b)) - 1) // LIVE_PREFIX_GRANULARITY * LIVE_PREFIX_GRANULARITY
    matched = 0
    while matched + LIVE_PREFIX_GRANULARITY <= limit and (
        a[matched:matched + LIVE_PREFIX_GRANULARITY]
        == b[matched:matched + LIVE_PREFIX_GRANULARITY]
    ):
        matched += LIVE_PREFIX_GRANULARITY
    return matched


def should_defer_for_live_prefix(active_tokens: list[int], active_prefix_tokens: int,
                                 active_prefill_done: bool, active_scope: int,
                                 request_tokens: list[int], request_scope: int,
                                 request_has_images: bool = False) -> bool:
    if (active_prefill_done or active_scope != request_scope or request_has_images
            or len(request_tokens) < LIVE_PREFIX_MIN_TOKENS
            or len(active_tokens) < LIVE_PREFIX_MIN_TOKENS):
        return False
    return (shared_aligned_prefix_tokens(active_tokens, request_tokens)
            > active_prefix_tokens)


def admission_model(histories: list[list[int]], scope: int = 7,
                    max_batch_seqs: int = MAX_BATCH_SEQS_DEFAULT) -> dict:
    active: list[list[int]] = []
    deferred = 0
    for tokens in histories:
        if len(active) >= max_batch_seqs:
            break
        if any(should_defer_for_live_prefix(a, 0, False, scope, tokens, scope) for a in active):
            deferred += 1
            continue
        active.append(tokens)
    return {"admitted": len(active), "deferred": deferred, "active": len(active)}


def cohort_key(scope: int, tokens: list[int]) -> tuple:
    return (scope, tuple(tokens[:LIVE_PREFIX_GRANULARITY]))


def choose_prefill_rank_key(seq: dict, cursor: int, has_decode: bool,
                            cold: int | None, adaptive_mixed_all: bool) -> tuple:
    total = seq["total"]
    offset = seq["prefill_offset"]
    remaining = max(0, total - offset)
    prioritize_short = cold is not None and seq["prefill_offset"] > 0
    if has_decode:
        if adaptive_mixed_all:
            non_short = total >= SHORT_PREFILL
            priority = (
                prioritize_short and non_short,
                (1 if (non_short and seq["index"] != cold) else 0),
                remaining,
            )
        else:
            priority = (prioritize_short and total > SHORT_PREFILL, 0, 0)
    else:
        priority = (offset == 0, 0, remaining)
    return (
        not seq.get("prefill_yoco", False),
        priority,
        seq["seq_id"] < cursor,
        seq["seq_id"],
        seq["index"],
    )


def adaptive_primary_eligible(total: int, adaptive_mixed_all: bool) -> bool:
    return total >= (SHORT_PREFILL if adaptive_mixed_all else COLD_PREFILL)


def prefill_can_yoco(active_len: int, has_other_ready: bool, remaining: int,
                     solo_prefill_chunk: int, full_chunk: bool = True,
                     prefill_yoco: bool = False, has_images: bool = False,
                     has_pending_cancels: bool = False, resumed: bool = False) -> bool:
    if prefill_yoco:
        return True
    return (
        full_chunk
        and not has_images
        and not has_pending_cancels
        and (not resumed or remaining > LIVE_PREFIX_GRANULARITY)
        and ((active_len == 1 and not has_other_ready) or remaining <= solo_prefill_chunk)
    )


def decode_wide_eligible(n_decodes: int, all_greedy: bool) -> bool:
    return 2 <= n_decodes <= 3 and all_greedy


def decode_window_tracked(primary_exists: bool, chosen_prefill_yoco: bool) -> bool:
    return primary_exists and not chosen_prefill_yoco


def pure_decode_record_if_active(window_step: int, step_id: int) -> bool:
    """run_decode_batch calls DecodeWindow::record_if_active; no begin_step."""
    return window_step == step_id


def dynamic_limits(cfg: DeploymentConfig = ACTUAL_ARM1) -> dict:
    return {
        "max_batch_seqs_worker": cfg.max_batch_seqs,
        "scheduler_max_seqs": SCHEDULER_MAX_SEQS,
        "hm_step_max_slots": MAX_SEQ_SLOTS,
        "runtime_prefix_slots": PREFIX_SLOTS,
        "parked_sessions_default": MAX_PARKED_SESSIONS_DEFAULT,
        "session_ttl_secs_default": SESSION_TTL_SECS_DEFAULT,
        "max_context_tokens": cfg.max_context_tokens,
        "http_max_tokens_default": MAX_TOKENS_DEFAULT_HTTP,
        "http_max_tokens_limit": MAX_TOKENS_LIMIT_HTTP,
        "http_max_body_bytes": MAX_BODY_BYTES_HTTP,
        "page_table_stride_pages": PAGE_TABLE_STRIDE,
        "max_staged_rows": MAX_ROWS,
        "prefill_ring_tokens": PREFILL_RING_TOKENS,
        "spec_batch_rows": SPEC_BATCH_ROWS,
        "spec_max_drafts": SPEC_MAX_DRAFTS,
        "spec_max_rows": SPEC_MAX_ROWS,
        "dspine2_k_default": cfg.dspine2_k,
        "dspine2_hybrid_max_rows": DSPINE2_HYBRID_MAX_ROWS,
        "rdma_ring_slots": RDMA_SLOTS,
        "mixed_prefill_min": cfg.mixed_prefill_min,
        "mixed_prefill_max": cfg.mixed_prefill_max,
        "mixed_prefill_hard_min": MIXED_PREFILL_MIN_HARD,
        "step_budget_ms": cfg.step_budget_ms,
        "solo_prefill_chunk": cfg.solo_prefill_chunk,
        "snapshot_preload_files": PREFIX_PRELOAD_MAX_FILES,
        "snapshot_preload_bytes": PREFIX_PRELOAD_BYTES,
        "engram_tier1_cap_rows_per_layer": ENGRAM_TIER1_CAP,
    }


# ---------------------------------------------------------------------------
# Speculative drafting caps and step budget allocator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PredictionSpec:
    kind: str                         # learned | suffix_cp | suffix_internal | plain
    match_len: int = 0
    wide: bool = False
    template: bool = False
    ema_accept: float = 3.0
    backed_off: bool = False
    probe_due: bool = False
    seed_len: int | None = None       # external/internal continuation cap if known
    history_span: int = 1 << 30


def decode_wide_allowed(n_decodes: int, pure_decode_batch: bool, all_greedy: bool) -> bool:
    """run_decode_batch sets wide; run_mixed_batch always seeds wide=false."""
    return pure_decode_batch and decode_wide_eligible(n_decodes, all_greedy)


def concurrent_suffix_limit(match_len: int, wide: bool) -> int:
    if match_len <= 5:
        return 0
    if match_len <= 9:
        return 31 if wide else 8
    return 32


def cp_continuation_cap(match_len: int, max_spec: int) -> int:
    """speculation.rs ScopeStore.find_continuation graded_cap (active=1 path)."""
    if match_len <= 5:
        return min(max_spec, 12)
    if match_len <= 9:
        return min(max_spec, 48)
    if match_len <= 15:
        return min(max_spec, 256)
    return max_spec


def cp_seed_cap(active_decodes: int, match_len: int = 10, wide: bool = False,
                template: bool = False, max_spec: int = 512) -> int:
    """Port of ffi.rs seed_drafts_for() pre-runtime concurrent caps."""
    if template:
        return min(max_spec, 32) if active_decodes >= 2 else max_spec
    if active_decodes >= 2:
        return min(max_spec, concurrent_suffix_limit(match_len, wide))
    if match_len < 4:
        return 0
    return cp_continuation_cap(match_len, max_spec)


def ngram_internal_cap(match_len: int) -> int:
    """Port of spec.cpp ngram_draft() cap from best matched tokens."""
    if match_len >= 10:
        return SPEC_MAX_DRAFTS
    if match_len >= 6:
        return 48
    return 24


def draft_cap(active: int, adaptive: bool, max_active: int, multi_k: int,
              suffix_hit: bool, backed_off: bool, probe_due: bool,
              ema_accept: float) -> int:
    """Port of runtime_internal.hpp SeqState::draft_cap (lines ~653-676)."""
    if not adaptive or active <= 1:
        return SPEC_MAX_DRAFTS
    if suffix_hit:
        if backed_off:
            return 1 if probe_due else 0
        return SPEC_MAX_DRAFTS if active <= max_active else 16
    if active > max_active:
        return 0
    limit = min(MAX_DRAFTS_BLOCK, multi_k)
    if not limit:
        return 0
    if backed_off:
        return 1 if probe_due else 0
    if ema_accept < 1.75:
        return min(limit, 1)
    if ema_accept <= 2.3:
        return min(limit, 2)
    return min(limit, max(2, int(ema_accept * 2)))


def allocate_drafts(limits: list[int], weights: list[float], budget: int) -> list[int]:
    """Port of spec.cpp allocate_drafts()."""
    demand = sum(limits)
    if demand <= budget:
        return list(limits)
    granted = [0] * len(limits)
    remaining = budget
    for i, limit in enumerate(limits):
        if limit and remaining:
            granted[i] = 1
            remaining -= 1
    while remaining:
        best = None
        for i, limit in enumerate(limits):
            if granted[i] == limit:
                continue
            if best is None or weights[i] * (1 + granted[best]) > weights[best] * (1 + granted[i]):
                best = i
        if best is None:
            break
        granted[best] += 1
        remaining -= 1
    return granted


def _spec_draft_limit(raw_limit: int, remaining_tokens: int, context_remaining: int) -> int:
    rows = min(raw_limit + 1, SPEC_MAX_ROWS, max(0, remaining_tokens),
               max(0, context_remaining))
    return max(0, rows - 1)


def effective_draft_caps(cfg: DeploymentConfig, specs: list[PredictionSpec],
                         prefill_rows: int = 0, remaining_tokens: int = 1 << 30,
                         context_remaining: int = 1 << 30,
                         adaptive: bool | None = None,
                         max_active: int | None = None,
                         multi_k: int | None = None) -> dict:
    """Compute per-session effective draft caps for one source step.

    Returns caps, pre-budget requests, budget share, and hybrid extension note.
    All calculations mirror ffi.rs seed_drafts_for, spec.cpp plan_drafts,
    engine.cpp batch_draft_counts/step_plan_build and the shared allocator.
    """
    adaptive = cfg.batch_spec_adaptive if adaptive is None else adaptive
    max_active = cfg.spec_max_active if max_active is None else max_active
    multi_k = cfg.spec_multi_k if multi_k is None else multi_k
    decoders = len(specs)
    if not cfg.spec_enabled or decoders == 0:
        return {"effective": [0] * decoders, "limits": [0] * decoders,
                "budget": None, "verify": False, "total_rows": prefill_rows}

    raw: list[int] = []
    effective_suffix: list[bool] = []
    effective_kind: list[str] = []
    for spec in specs:
        kind = spec.kind
        suffix_hit = False
        limit = 0
        if kind == "suffix_cp":
            cap = cp_seed_cap(decoders, spec.match_len, spec.wide, spec.template,
                              cfg.cp_suffix_max_k)
            seed_len = spec.seed_len if spec.seed_len is not None else (1 << 30)
            if cfg.runtime_suffix_max_k <= 0:
                cap = 0
            limit = min(cap, cfg.runtime_suffix_max_k, SPEC_MAX_DRAFTS, seed_len)
            suffix_hit = limit > 0
        elif kind == "suffix_internal":
            if cfg.runtime_suffix_max_k > 0 and spec.match_len >= 4:
                cap = ngram_internal_cap(spec.match_len)
                n = min(cfg.runtime_suffix_max_k, cap, spec.history_span,
                        spec.seed_len if spec.seed_len is not None else (1 << 30))
                adopted = n >= 6 or (n >= 4 and spec.ema_accept < n)
                if adopted:
                    limit = n
                    suffix_hit = True
                else:
                    kind = "learned"
            else:
                kind = "learned"
        if kind == "learned":
            if decoders == 1 and prefill_rows == 0:
                cap = SPEC_MAX_DRAFTS  # draft_cap active<=1 returns 512; proposal active=1
            else:
                cap = draft_cap(decoders, adaptive, max_active, multi_k, False,
                                spec.backed_off, spec.probe_due, spec.ema_accept)
            limit = min(cap, cfg.dspine2_k, max(0, remaining_tokens))
        if kind in ("suffix_cp", "suffix_internal"):
            if decoders == 1 and prefill_rows == 0:
                cap = SPEC_MAX_DRAFTS
            else:
                cap = draft_cap(decoders, adaptive, max_active, multi_k, True,
                                spec.backed_off, spec.probe_due, spec.ema_accept)
            limit = min(limit, cap, max(0, remaining_tokens))
        if kind == "plain":
            limit = 0
        raw.append(limit)
        effective_suffix.append(suffix_hit)
        effective_kind.append(kind)

    drafts = [_spec_draft_limit(raw[i], remaining_tokens, context_remaining)
              for i in range(decoders)]

    single_pure = decoders == 1 and prefill_rows == 0
    if single_pure:
        verify = drafts[0] > 0
        return {"effective": drafts, "limits": drafts, "budget": None, "verify": verify,
                "total_rows": prefill_rows + decoders + (drafts[0] if verify else 0),
                "suffix_hit": effective_suffix, "kinds": effective_kind}

    n_slots = decoders + (1 if prefill_rows > 0 else 0)
    if n_slots < 2:
        return {"effective": [0] * decoders, "limits": drafts, "budget": None, "verify": False,
                "total_rows": prefill_rows + decoders, "suffix_hit": effective_suffix,
                "kinds": effective_kind}
    if not any(d > 0 for d in drafts) or prefill_rows + decoders >= SPEC_BATCH_ROWS:
        return {"effective": [0] * decoders, "limits": drafts, "budget": None, "verify": False,
                "total_rows": prefill_rows + decoders, "suffix_hit": effective_suffix,
                "kinds": effective_kind}

    budget = SPEC_BATCH_ROWS - prefill_rows - decoders
    weights = []
    for i, spec in enumerate(specs):
        if not adaptive:
            weights.append(1.0)
        elif effective_suffix[i]:
            weights.append(float(max(1, drafts[i])))
        else:
            weights.append(max(1.0, spec.ema_accept))
    granted = allocate_drafts(drafts, weights, budget)
    return {
        "effective": granted,
        "limits": drafts,
        "budget": budget,
        "verify": True,
        "total_rows": prefill_rows + decoders + sum(granted),
        "suffix_hit": effective_suffix,
        "kinds": effective_kind,
    }


def hybrid_extension_bounds(cfg: DeploymentConfig, learned_ks: list[int],
                            backed_off: list[bool] | None = None,
                            adaptive: bool | None = None,
                            remaining_margin: int = 1 << 30) -> dict:
    """Upper-bound DSpine2 hybrid suffix extension for learned deferred offers.

    Applies only when suffix_limit != 0; shared 16-row cap counts all learned
    deferred slots (1 anchor + granted drafts) plus extensions.
    """
    adaptive = cfg.batch_spec_adaptive if adaptive is None else adaptive
    backed_off = backed_off or [False] * len(learned_ks)
    if cfg.runtime_suffix_max_k <= 0:
        return {"active": False, "initial_rows": 0, "room": 0,
                "max_extensions": [0] * len(learned_ks),
                "max_total_drafts": list(learned_ks), "max_total_rows": sum(1 + k for k in learned_ks)}
    active_ks = [k if k > 0 else 0 for k in learned_ks]
    initial_rows = sum(1 + k for k in active_ks if k > 0)
    room = max(0, DSPINE2_HYBRID_MAX_ROWS - initial_rows) if any(active_ks) else 0
    shared_room = room
    ext = []
    total_drafts = []
    for k, off in zip(active_ks, backed_off):
        if k <= 0:
            ext.append(0)
            total_drafts.append(0)
            continue
        if adaptive and off:
            e = 0
        else:
            max_by_slot = DSPINE2_HYBRID_MAX_DRAFTS - k
            max_by_ctx = max(0, remaining_margin - k)
            e = min(shared_room, max_by_slot, cfg.runtime_suffix_max_k, max_by_ctx)
        shared_room -= e
        ext.append(max(0, e))
        total_drafts.append(k + max(0, e))
    return {
        "active": room > 0,
        "initial_rows": initial_rows,
        "room": room,
        "max_extensions": ext,
        "max_total_drafts": total_drafts,
        "max_total_rows": initial_rows + sum(ext),
    }


def main() -> None:
    import json
    cfg = ACTUAL_ARM1
    print("logical:", json.dumps(logical_kv_accounting(cfg), indent=2))
    print("pool:", kv_pool_pages(cfg.kv_pool_bytes), kv_pool_allocated_bytes(cfg.kv_pool_bytes, True),
          "2MiB BO MiB", kv_pool_2mib_bo_mib(cfg.kv_pool_bytes, True))
    for streams in (8,):
        for mt in (8_192, 32_768):
            print("gate", streams, mt, first_hard_gate(cfg, streams, mt)["name"],
                  first_physical_pool_failure(cfg, mt))
    for rank in (0, 1, 2):
        p = projected_rank_ledger(rank, cfg)
        print("rank", rank, p["fixed"]["total_excl_model_weights_and_engram_caches"],
              p["engram_est"]["family"], p["engram_est"]["tier1_rows"],
              p["engram_est"]["engram_anon_est_bytes"],
              p["projected_total_excl_weights_est"])
    print("projection:", json.dumps(headroom_projection(cfg, 8), indent=2))


if __name__ == "__main__":
    main()
