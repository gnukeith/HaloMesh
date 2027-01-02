#!/usr/bin/env python3
"""D40 residency and scheduling model for cand-c-v3d control plane + cand-c-v7b runtime.

This is a byte-arithmetic and policy model grounded in the two read-only trees:
  * control-plane: b8 db0143abed1c91c5c69f984f0cd69f7df934949d + cand-c-v3d overlay
  * runtime: study research128/cand-c-v7b-cross/src

All sizes are derived from cited source constants. Hardware anchor values are
inputs copied from study reports and are labelled as reported, not remeasured.
No device, model weights, network, or user data are touched.
"""

from __future__ import annotations

from dataclasses import dataclass

GIB = 1 << 30
MIB = 1 << 20
KIB = 1 << 10

# ---------------------------------------------------------------------------
# Source constants (control plane: ffi.rs / prefix.rs / scheduler.rs / core)
# ---------------------------------------------------------------------------
KV_PAGE_BYTES = 113_920          # halomesh_engine.h:24, HM_KV_PAGE_BYTES
KV_PAGE_SLOTS = 37_701           # halomesh_engine.h:25, floor(4 GiB / 113_920)
PAGE_TOKENS = 128                # HM_PAGE_TOKENS
PAGE_ROWS = 320                  # HM_PAGE_ROWS
LATENT_BYTES_PER_ROW = 288       # HM_LATENT_BYTES
INDEX_BYTES_PER_ROW = 68         # HM_KEY_BYTES
LATENT_PAGE_BYTES = PAGE_ROWS * LATENT_BYTES_PER_ROW   # 92,160
INDEX_PAGE_BYTES = PAGE_ROWS * INDEX_BYTES_PER_ROW     # 21,760
CONTEXT_MAX = 1_048_576          # HM_CONTEXT_MAX
PAGE_TABLE_STRIDE = CONTEXT_MAX // PAGE_TOKENS        # 8192
MAX_SEQ_SLOTS = 256              # HM_STEP_MAX_SLOTS / kMaxSeqSlots
MAX_BATCH_SEQS_DEFAULT = 64      # ffi.rs DEFAULT_MAX_BATCH_SEQS
MAX_BATCH_SEQS_HARD = 256        # HM_MAX_BATCH_SEQS
PREFIX_SLOTS = 128               # runtime_internal.hpp kPrefixSlots
PREFIX_TARGETS = 8
PREFIX_TAIL_TOKENS = 32_768      # prefix.cpp reserve_prefix tail cap
SPEC_MAX_DRAFTS = 512            # runtime_internal.hpp kSpecMaxDrafts
SPEC_MAX_ROWS = SPEC_MAX_DRAFTS + 1
SPEC_BATCH_ROWS = 576
MAX_DRAFTS_BLOCK = 8
MAX_ROWS = 8192
LAYERS = 40
WINDOW = 128
WINDOW_BYTES = 528               # HM_WINDOW_BYTES
KVDIM = 512
KINDEX_TOP_K = 512
KINDEX_DIM = 128
KVOCAB = 129_280
HIDDEN = 5120
LIVE_PREFIX_GRANULARITY = 128
LIVE_PREFIX_MIN_TOKENS = 129
COLD_PREFILL = 409_600
SHORT_PREFILL = 1_024
ADAPTIVE_STARVATION_GAP_SECS = 10
MIXED_PREFILL_MIN = 16
MIXED_PREFILL_MAX = 512
DEFAULT_SOLO_PREFILL_CHUNK = 4096

# prefix.rs byte constants
RING_STATE_BYTES = WINDOW_BYTES * LAYERS * WINDOW            # 2,703,360
RING_ALIGNMENT_BYTES = 1_966
ACTIVE_WINDOW_RING_BYTES = RING_STATE_BYTES + RING_ALIGNMENT_BYTES  # 2,705,326
COMPRESSOR_STATE_BYTES = 3 * 4 * KVDIM * 4                   # 24,576
ACTIVE_SEQ_STATE_BYTES = ACTIVE_WINDOW_RING_BYTES + COMPRESSOR_STATE_BYTES  # 2,729,902
CHECKPOINT_BYTES = ACTIVE_SEQ_STATE_BYTES
PAGE_PAYLOAD_BYTES = KV_PAGE_BYTES

# runtime prefix bytes for ext (dfly/dspine2) draft layout
SPEC_SNAP_WIN_BYTES = RING_STATE_BYTES
SPEC_SNAP_COMP_BYTES = COMPRESSOR_STATE_BYTES
PREFIX_DRAFT_OFFSET = SPEC_SNAP_WIN_BYTES + SPEC_SNAP_COMP_BYTES  # 2,727,936
PREFIX_PRELOAD_MAX_FILES = 64
PREFIX_PRELOAD_BYTES = 512 * MIB
SNAPSHOT_HOST_BUFFER_BYTES = 32 * MIB
DFLY_WINDOW_BYTES = 3 * WINDOW * KVDIM * 2                    # 393,216
PREFIX_DFLY_WINDOW = PREFIX_DRAFT_OFFSET + HIDDEN * 2 + 3 * KINDEX_TOP_K * 4
PREFIX_DFLY_BYTES = PREFIX_DFLY_WINDOW - PREFIX_DRAFT_OFFSET + DFLY_WINDOW_BYTES  # 409,600
PREFIX_BYTES_EXT = PREFIX_DRAFT_OFFSET + PREFIX_DFLY_BYTES    # 3,137,536
PREFIX_STORAGE_TOTAL = PREFIX_SLOTS * PREFIX_BYTES_EXT        # 401,604,608

# runtime seq-slot fixed state
WINDOW_RING_TOTAL = MAX_SEQ_SLOTS * SPEC_SNAP_WIN_BYTES       # 692,060,160
PAGE_TABLE_DEV_TOTAL = MAX_SEQ_SLOTS * PAGE_TABLE_STRIDE * 4  # 8,388,608
COMPRESSOR_DEV_TOTAL = MAX_SEQ_SLOTS * COMPRESSOR_STATE_BYTES # 6,291,456

# staging and shared allocations
ENGRAM_ROW_BYTES = 272           # HM_ENGRAM_ROW_SLOT_BYTES
ENGRAM_BLOCK_BYTES = 4096        # HM_ENGRAM_BLOCK_BYTES
ENGRAM_COLS_PER_RANK = 8
ENGRAM_LAYERS = 2
ENGRAM_RESERVE = 256 * MIB       # kEngramReserve
TIER1_BYTES_PER_ROW = 384        # kTier1BytesPerRow (budget estimate)
ENGRAM_LANDING_BYTES = 2 * 2 * (MAX_ROWS * 8 * ENGRAM_ROW_BYTES)  # 71,303,168
GATHER_BYTES = 4096 * 1280 * 2   # 10,485,760
ATTENTION_BATCH_BYTES = 14_368   # sizeof(AttentionBatch), staged 2*kLayers
STAGING_BYTES_DUAL = (
    MAX_ROWS * 6 * 4 * 4
    + 2 * LAYERS * ATTENTION_BATCH_BYTES
    + MAX_ROWS * 2 * 4
    + ENGRAM_LANDING_BYTES
    + GATHER_BYTES * (1 + 1)
    + 4096
    + 4096
)                                # 94,284,288 with dual lane + spin sync

# v7b runtime additions
DIST_INDEX_HOST_SCRATCH_WORDS = 1_745_920   # 2 * kPeerSlotWords (dist_index.hpp)
DIST_INDEX_HOST_BYTES = DIST_INDEX_HOST_SCRATCH_WORDS * 4  # 6,983,680 per Engine
DECODE_GRAPH_HANDLES = 16 * 2 * LAYERS * 8  # std::size(kDecodeRows)=16, rc.slots=8
LONG_ATTN_GRAPH_HANDLES = 16 * LAYERS * 8
DECODE_GRAPH_BYTES = 16
MR_FFN_LEGACY_CELLS = 8 * LAYERS          # 320
MR_FFN_ROWKEYED_CELLS = 8 * LAYERS * 24   # 7,680
MR_FFN_CELL_BYTES_EST = 104               # MrFfnKey(80)+graph(16)+flags/pad

# stable fixed values verified against peak-176 / a02 source ledger
RDMA_FIXED_BYTES = 4 * 8 * (80 << 20) + (10 + 64) * 4096  # 2,684,657,664
EXPERT_DESC_AND_ERROR_BYTES = 3_024_916  # reported loader-b source ledger (peak-176)
STAGING_BYTES = STAGING_BYTES_DUAL
DSPINE_HOST_STAGE_BYTES = (
    (16 * 8 * 1024) * (4 + 4)
    + (16 * 8 * 1024) * 4
    + (16 * 8 * 1024) * 4
    + 2 * (16 * 7 * 1024) * 4
    + (16 * 1024) * 4
)                                # kDspine2HostStageBytes = 3,080,192
DSPINE_VECTOR_RESERVE_BYTES = (
    (16 * 8 * 1024) * 8 * 3 + 2 * (16 * 8 * 1024) * 4 * 3
)                                # 3,145,728 + 3,145,728 = 6,291,456
DSPINE_HOST_FIXED_BYTES = DSPINE_HOST_STAGE_BYTES + DSPINE_VECTOR_RESERVE_BYTES  # 9,371,648

# Engram policy constants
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
ENGRAM_READER_STAGING_BYTES = 2 * ENGRAM_QD * ENGRAM_BLOCK_BYTES  # 524,288
ENGRAM_TOKEN_MAP_BYTES = KVOCAB * 4                               # 517,120
ENGRAM_PREFETCH_JOB_IDS_BYTES = 2 * 2 * MAX_ROWS * 8 * 8          # 2,097,152

# measured report anchors (inputs, not remeasured here)
REPORTED_ANCHORS = {
    "source": "lab/peak-review-120/REPORT.md Sec 3.2 (Production A measured postlow reconciled through DRM fdinfo)",
    "floor_bytes": 3 * GIB,
    "postlow_base_gib_1024mib": {0: 4.788281, 1: 7.348203, 2: 7.443261},
    "exact_1u_double_charge_gib_rank0": 0.296877,
    "reported_engram_anon_gib": {0: 8.2407, 1: 8.6990, 2: 8.6991},
    "a02_live_available_bytes_rank0_4gib": 2_037_207_040,
}


@dataclass(frozen=True)
class DeploymentConfig:
    name: str
    kv_pool_bytes: int
    logical_kv_limit: int
    hip_graphs: bool = False
    dist_index: bool = False
    mr_ffn_mode: int = 0
    prefill_pingpong: bool = True
    engram_hot_bytes: tuple[int, int, int] = (9_126_805_504, 9_663_676_416, 9_663_676_416)
    user_quota_override: int | None = None
    snapshot_dir_set: bool = False
    max_tokens_default: int = 32_768
    max_context_tokens: int = CONTEXT_MAX


CURRENT_1GIB = DeploymentConfig(
    name="solo-204 exact template (1 GiB physical+logical KV)",
    kv_pool_bytes=1 << 30,
    logical_kv_limit=1 << 30,
    hip_graphs=False,
    snapshot_dir_set=True,
    engram_hot_bytes=(9_126_805_504, 9_663_676_416, 9_663_676_416),  # 8.5/9/9 GiB binary
)
MIN_POOL_8X400K = DeploymentConfig(
    name="minimum physical pool for 8x409600 (26,112 pages, source-tight)",
    kv_pool_bytes=26_112 * KV_PAGE_BYTES,
    logical_kv_limit=26_112 * KV_PAGE_BYTES,
    hip_graphs=False,
)
THREE_GIB_POOL = DeploymentConfig(
    name="3 GiB physical+logical KV",
    kv_pool_bytes=3 * GIB,
    logical_kv_limit=3 * GIB,
    hip_graphs=False,
)
FOUR_GIB_POOL = DeploymentConfig(
    name="4 GiB physical+logical KV",
    kv_pool_bytes=4 * GIB,
    logical_kv_limit=4 * GIB,
    hip_graphs=False,
)


def pad(n: int, alignment: int = 256) -> int:
    return (n + alignment - 1) // alignment * alignment


def share(n: int, rank: int) -> int:
    return n // 3 + int(rank < n % 3)


# ---------------------------------------------------------------------------
# Page geometry and KV/MLA/index
# ---------------------------------------------------------------------------
def pages_for(prompt: int, max_tokens: int = 8192, speculative_rollback_tokens: int = 0) -> int:
    """Pages bound for admitted context plus optional conservative rollback reserve.

    With rollback=0 this is the source-tight bound from kv-174 F11 and
    spec_verify_plan: the last processed decode row is at prompt+max_tokens-2,
    so pages = ceil((prompt + max_tokens - 1)/128). With rollback>0 it is the
    earlier a02/peak-176 conservative formula ceil((prompt+max_tokens+rollback)/128).
    """
    if min(prompt, max_tokens, speculative_rollback_tokens) < 0:
        raise ValueError("negative token count")
    if prompt + max_tokens + speculative_rollback_tokens > CONTEXT_MAX + speculative_rollback_tokens:
        raise ValueError("outside context")
    if speculative_rollback_tokens:
        return (prompt + max_tokens + speculative_rollback_tokens + PAGE_TOKENS - 1) // PAGE_TOKENS
    if max_tokens:
        return (prompt + max_tokens - 1 + PAGE_TOKENS - 1) // PAGE_TOKENS
    return (prompt + PAGE_TOKENS - 1) // PAGE_TOKENS


def kv_layout(pages: int) -> dict[str, int]:
    latent = pages * LATENT_PAGE_BYTES
    index = pages * INDEX_PAGE_BYTES
    return {"pages": pages, "latent": latent, "index": index, "kv": latent + index,
            "page_table_entries": pages}


def kv_pool_pages(pool_bytes: int) -> int:
    return min(KV_PAGE_SLOTS, pool_bytes // KV_PAGE_BYTES)


def kv_pool_allocated_bytes(pool_bytes: int, hip_graphs: bool = False) -> int:
    return (kv_pool_pages(pool_bytes) + int(hip_graphs)) * KV_PAGE_BYTES


def simulate_page_admission(usable_pages: int, per_stream_pages: int, streams: int) -> dict:
    """Orderly allocation model: streams acquire pages until free list exhausts."""
    allocated = 0
    for stream in range(1, streams + 1):
        if allocated + per_stream_pages > usable_pages:
            available_for_this = usable_pages - allocated
            return {
                "fits": False,
                "usable_pages": usable_pages,
                "needed_pages": per_stream_pages * streams,
                "short_pages": per_stream_pages * streams - usable_pages,
                "short_bytes": (per_stream_pages * streams - usable_pages) * KV_PAGE_BYTES,
                "failing_stream_1based": stream,
                "failing_page_within_stream_1based": available_for_this + 1,
                "allocated_before_failure": allocated,
            }
        allocated += per_stream_pages
    return {
        "fits": True,
        "usable_pages": usable_pages,
        "needed_pages": per_stream_pages * streams,
        "margin_pages": usable_pages - allocated,
        "margin_bytes": (usable_pages - allocated) * KV_PAGE_BYTES,
        "failing_stream_1based": None,
        "failing_page_within_stream_1based": None,
        "allocated_before_failure": allocated,
    }


# ---------------------------------------------------------------------------
# Runtime workspace and fixed per-rank ledgers
# ---------------------------------------------------------------------------
def workspace_arena(rank: int, dual: bool = True) -> dict[str, int]:
    """Port of kernels/runtime/src/workspace.cpp:15-145 for DSpine2, LP64."""
    rows, hidden, slots, window = MAX_ROWS, HIDDEN, MAX_SEQ_SLOTS, WINDOW
    batch, inter, lanes = rows // 2, 768, 1 + int(dual)
    tail = share(hidden // 32, rank) * 32
    width = slots * 127 + 576 * 513
    grouped = batch * (2 * (6 * hidden + 7 * inter) + 4 * (7 * 24 + 7))
    grouped += 4 + (384 + 6 * batch // 32) * 12
    schedule = pad((1 + 64 + 512 * 66 + 1) * 4, 16)
    jobs = 64 * 7
    dedup = schedule + jobs * hidden * 2 + (jobs * inter + 64 * hidden) // 32 * 68
    strides = [40960] * 2 + [10240] * 3 + [1024, 2560, 24 * 1024, 24 * 528, 528,
               512 * 4, 2048 * 4, 4 * 10240, 10240, 96, 96, 96, 16, 24, 24, 384 * 4,
               20480, 32 * 68, 32 * 4, 4, 8192, 4, 4, 4, 1, 1, 1024, 1024, 256,
               2048, 2048, 2048, 2048, 4, 4]
    private = [(batch + window) * 528, 1 << 20, grouped, dedup, 384 * 4, 385 * 4,
               batch * 6 * 4, 128 << 20, 4 << 20, 32 << 20, 64 << 20, 256 << 10,
               batch * 640 * 4, 64 * 8192 * 4, 256, 256 * 2048 * 2, 256 * 25600 * 2]
    win, comp, side = SPEC_SNAP_WIN_BYTES, SPEC_SNAP_COMP_BYTES, 3 * window * 1024
    bias = (40 * 384 + 3 * 128) * 4
    parts = {
        "row arrays": sum(pad(rows * s) for s in strides),
        "lane scratch": lanes * sum(map(pad, private)),
        "attention and control": pad(64) + pad(width * 1024) + pad(width * 4) + 2 * pad(bias),
        "rings, tables and saved picks": slots * (
            win + comp + side + 10240 + 3 * 512 * 4 + 8192 * 4
        ) + 576 * 3 * 512 * 4,
        "DSpine work": 16 * 8 * (512 + 2 * 1024) * 4 + 2 * pad(16 * 7 * tail * 2)
                        + pad(16 * 7 * 4) + side,
        "rollback and logits": pad(40 * 576 * 528 + slots * comp)
                               + 3 * 2 * 576 * 512 * 4 + 64 * 43104 * 4,
        "BF16 side": 2048 * window * 1024,
        "prefix": PREFIX_SLOTS * PREFIX_BYTES_EXT,
    }
    parts["total"] = sum(parts.values())
    return parts


def dspine_caches(rank: int) -> dict[str, int]:
    tail = share(5120 // 32, rank) * 32
    core = share(8192 // 32, rank) * 32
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
    return DIST_INDEX_HOST_BYTES * ((2 if dual else 1) if enabled else 0)


def mr_ffn_host_bytes(mode: int) -> int:
    if mode == 0:
        return 0
    if mode == 1:
        return MR_FFN_LEGACY_CELLS * MR_FFN_CELL_BYTES_EST
    if mode == 2:
        return MR_FFN_ROWKEYED_CELLS * MR_FFN_CELL_BYTES_EST
    raise ValueError(mode)


def graph_handle_bytes(hip_graphs: bool) -> int:
    if not hip_graphs:
        return 0
    return (DECODE_GRAPH_HANDLES + LONG_ATTN_GRAPH_HANDLES) * DECODE_GRAPH_BYTES


def runtime_fixed_ledger(rank: int, cfg: DeploymentConfig) -> dict[str, int]:
    pages = kv_pool_pages(cfg.kv_pool_bytes)
    dual = cfg.prefill_pingpong
    arena = workspace_arena(rank, dual)
    caches = dspine_caches(rank)
    parts = {
        "workspace_arena": arena["total"],
        "staging": staging_bytes(dual),
        "kv_pool_alloc": kv_pool_allocated_bytes(cfg.kv_pool_bytes, cfg.hip_graphs),
        "kv_refcount_and_freelist": 2 * (pages + int(cfg.hip_graphs)) * 4,
        "dspine_caches": caches["total"],
        "dspine_host_stage_and_reserves": DSPINE_HOST_FIXED_BYTES,
        "rdma_fixed": RDMA_FIXED_BYTES,
        "expert_descriptors_and_error": EXPERT_DESC_AND_ERROR_BYTES,
        "dist_index_host": dist_index_host_bytes(dual, cfg.dist_index),
        "mr_ffn_host": mr_ffn_host_bytes(cfg.mr_ffn_mode),
        "decode_graph_handles": graph_handle_bytes(cfg.hip_graphs),
        "snapshot_host_buffer": SNAPSHOT_HOST_BUFFER_BYTES if cfg.snapshot_dir_set else 0,
        "engram_reader_staging": ENGRAM_READER_STAGING_BYTES,
        "engram_token_map": ENGRAM_TOKEN_MAP_BYTES,
        "engram_prefetch_job_ids": ENGRAM_PREFETCH_JOB_IDS_BYTES,
    }
    parts["total_excl_model_weights_and_engram_caches"] = sum(parts.values())
    return parts


# ---------------------------------------------------------------------------
# Engram allocation policy and struct-layout estimate
# ---------------------------------------------------------------------------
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
    """Port of engine.cpp engram_policy (layer 0, preference families 1,2,0)."""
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
    tier1 = min(budget // 2 // TIER1_BYTES_PER_ROW, 10_000_000)
    if tier1 < 2:
        tier1 = 0
    out["tier1_rows"] = tier1
    out["remaining_after_pin"] = budget
    return out


def engram_tier1_alloc_estimate(tier1_rows: int) -> dict[str, int]:
    """Exact struct-layout estimate for both layer caches (S3-FIFO OpenMap etc.)."""
    if not tier1_rows:
        return {"two_layers": 0}
    capacity = tier1_rows
    ghost = max(1, capacity // 4)
    # CacheSlot layout: u64 key, 272 payload, u8 freq, u8 queue, pad2, i32 prev,
    # i32 next (292), then 4 bytes trailing padding to 8-byte struct alignment -> 296.
    slot = ((8 + ENGRAM_ROW_BYTES + 1 + 1 + 2 + 4 + 4 + 7) // 8) * 8
    # GhostEntry: u64 key, bool, pad3, i32 prev, i32 next -> 24
    ghost_entry = 8 + 1 + 3 + 4 + 4
    # OpenMap TableEntry: u64 key, u32 value, u8 state, pad3 -> 16
    map_entry = 8 + 4 + 1 + 3
    per_layer = (
        capacity * slot
        + capacity * 4                         # free_stack reserve
        + (capacity * 2 + 8) * map_entry       # OpenMap entries
        + ghost * ghost_entry
        + ghost * 4                            # ghost_free reserve
        + (ghost * 2 + 8) * map_entry          # ghost_map
    )
    return {
        "slot_bytes": slot,
        "ghost_entry_bytes": ghost_entry,
        "map_entry_bytes": map_entry,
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
# Per-stream state and control-plane accounting
# ---------------------------------------------------------------------------
def per_stream_ledger(prompt: int = 409_600, max_tokens: int = 8192,
                      speculative_rollback_tokens: int = 9,
                      sampled: bool = True) -> dict:
    pages_exact = pages_for(prompt, max_tokens, 0)
    pages_conservative = pages_for(prompt, max_tokens, speculative_rollback_tokens)
    layout = kv_layout(pages_exact)
    # host SeqState: pages vector 8192*4 + TokenHistory three * 65536 * 4
    seq_host = PAGE_TABLE_STRIDE * 4 + 3 * 65_536 * 4
    # DSpine2 sampled pending_q_sparse: 8 rows * 12,296 B
    sparse = 8 * 12_296
    seq_host_sampled = seq_host + sparse
    # PrefixCheckpoint host vector: tail up to 32,768 ids + pages up to 3200/4096 ids
    prefix_pages = (prompt // PAGE_TOKENS)
    prefix_host = PREFIX_TAIL_TOKENS * 4 + prefix_pages * 4
    return {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "pages_exact": pages_exact,
        "pages_conservative": pages_conservative,
        "rollback_extra_pages": pages_conservative - pages_exact,
        **layout,
        "conservative_kv_layout": kv_layout(pages_conservative),
        "seq_host_greedy": seq_host,
        "seq_host_sampled": seq_host_sampled,
        "prefix_checkpoint_host": prefix_host,
        "prefix_checkpoint_gpu_state": PREFIX_BYTES_EXT,
        "eng_hist_bytes": 3 * 8,
        "control_plane_lease_bytes": ACTIVE_SEQ_STATE_BYTES,
    }


def software_checkpoint_charge(prompt: int = 409_600) -> dict:
    blocks = prompt // PAGE_TOKENS
    delta = CHECKPOINT_BYTES + blocks * PAGE_PAYLOAD_BYTES
    return {
        "prompt": prompt,
        "full_pages": blocks,
        "charge_bytes": delta,
        "charge_mib": delta / MIB,
        "control_plane_cache_host_est_bytes": estimate_software_cache_host(prompt),
    }


def estimate_software_cache_host(prompt: int) -> int:
    """Approximate prefix.rs host copies per full checkpoint.

    Checkpoint.tokens + RadixNode edge + three copies of every 128-token block
    (Page.tokens, Page.key.tokens, page index key). Peak-review-120 gives
    3,153,920 B for a 128K checkpoint; scale that measured source model by
    prompt/131072. This is an estimate, not a fresh heap trace.
    """
    return round(3_153_920 * prompt / 131_072)


# ---------------------------------------------------------------------------
# Cold-arrival / prefix / scheduler policy models
# ---------------------------------------------------------------------------
def shared_aligned_prefix_tokens(a: list[int], b: list[int]) -> int:
    gran = LIVE_PREFIX_GRANULARITY
    limit = max(0, min(len(a), len(b)) - 1) // gran * gran
    matched = 0
    while matched + gran <= limit and a[matched:matched + gran] == b[matched:matched + gran]:
        matched += gran
    return matched


def should_defer_for_live_prefix(active_input: list[int], active_prefix_tokens: int,
                                 active_prefill_done: bool, active_scope: int,
                                 request_input: list[int], request_scope: int,
                                 request_has_images: bool = False) -> bool:
    if (active_prefill_done or active_scope != request_scope
            or request_has_images or len(request_input) < LIVE_PREFIX_MIN_TOKENS
            or len(active_input) < LIVE_PREFIX_MIN_TOKENS):
        return False
    return (shared_aligned_prefix_tokens(active_input, request_input)
            > active_prefix_tokens)


def admission_model(histories: list[list[int]], scope: int = 7) -> dict:
    """Sequential pop_matching model for simultaneous cold arrivals, no decoder."""
    active: list[dict] = []
    admitted = 0
    deferred_events = 0
    for tokens in histories:
        blocked = any(
            should_defer_for_live_prefix(s["tokens"], 0, False, scope, tokens, scope)
            for s in active
        )
        if blocked:
            deferred_events += 1
            continue
        active.append({"tokens": tokens, "prefix_tokens": 0, "prefill_done": False})
        admitted += 1
    return {"admitted": admitted, "deferred": deferred_events, "active": len(active)}


def cohort_key(scope: int, tokens: list[int]) -> tuple:
    # structural stand-in: first 128 tokens
    return (scope, tuple(tokens[:128]))


def choose_prefill_rank_key(seq: dict, cursor: int, has_decode: bool,
                            cold: int | None, adaptive_mixed_all: bool) -> tuple:
    """Port of EngineWorker::choose_prefill's min_by_key tuple."""
    total = seq["total"]
    offset = seq["prefill_offset"]
    remaining = max(0, total - offset)
    prioritize_short = cold is not None and offset > 0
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
    return (not seq.get("prefill_yoco", False), priority,
            seq["seq_id"] < cursor, seq["seq_id"], seq["index"])


def adaptive_primary_eligible(total: int, adaptive_mixed_all: bool) -> bool:
    return total >= (SHORT_PREFILL if adaptive_mixed_all else COLD_PREFILL)


def prefill_can_yoco(active_len: int, has_other_ready: bool, remaining: int,
                     solo_prefill_chunk: int, full_chunk: bool = True,
                     prefill_yoco: bool = False, has_images: bool = False,
                     has_pending_cancels: bool = False, resumed: bool = False) -> bool:
    """Port of run_prefill_batch can_yoco (ffi.rs:4440-4453)."""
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
    """run_decode_batch wide flag (ffi.rs:3900-3904)."""
    return 2 <= n_decodes <= 3 and all_greedy


def decode_window_tracked(primary_exists: bool, chosen_prefill_yoco: bool) -> bool:
    """run_mixed_batch calls begin_step/record only if cold survives both filters."""
    return primary_exists and not chosen_prefill_yoco


def concurrent_suffix_limit(match_len: int, wide: bool) -> int:
    if match_len <= 5:
        return 0
    if match_len <= 9:
        return 31 if wide else 8
    return 32


def cp_seed_cap(active_decodes: int, match_len: int, wide: bool,
                template: bool = False, max_spec: int = 512) -> int:
    if template:
        return min(max_spec, 32) if active_decodes >= 2 else max_spec
    if active_decodes >= 2:
        return min(max_spec, concurrent_suffix_limit(match_len, wide))
    return max_spec


def runtime_draft_cap(active: int, adaptive: bool = True, max_active: int = 3,
                      multi_k: int = 4, suffix_hit: bool = False,
                      backed_off: bool = False, probe_due: bool = False,
                      ema_accept: float = 3.0) -> int:
    """Port of SeqState::draft_cap (runtime_internal.hpp:653-676)."""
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


def prefix_target(prompt_tokens: int) -> int:
    """Engine checkpoint target: floor((count-1)/128)*128."""
    return max(0, (prompt_tokens - 1) // PAGE_TOKENS * PAGE_TOKENS)


def find_prefix_replay(checkpoint_tokens: int, request_tokens: int) -> dict:
    """Strict n*kWindow < count match (prefix.cpp find_prefix)."""
    if checkpoint_tokens % PAGE_TOKENS:
        raise ValueError("checkpoint not page aligned")
    pages = checkpoint_tokens // PAGE_TOKENS
    matched = pages > 0 and checkpoint_tokens < request_tokens
    return {
        "checkpoint_tokens": checkpoint_tokens,
        "request_tokens": request_tokens,
        "pages": pages,
        "matched": matched,
        "matched_tokens": checkpoint_tokens if matched else 0,
        "replay_rows": request_tokens - checkpoint_tokens if matched else request_tokens,
    }


def dspine2_hybrid_room(streams: int, pending_drafts_each: int) -> dict:
    rows = streams * (1 + pending_drafts_each)
    return {
        "streams": streams,
        "pending_drafts_each": pending_drafts_each,
        "cur_rows": rows,
        "max_rows": 16,
        "local_room": max(0, 16 - rows),
    }


# ---------------------------------------------------------------------------
# Headroom scenarios using reported anchors
# ---------------------------------------------------------------------------
def eight_stream_host_delta_estimate(users: int = 1, cfg: DeploymentConfig = CURRENT_1GIB) -> dict:
    """Source-derived host-only delta estimate for 8 independent 409,600 streams.

    Excludes HTTP/JSON body copies and OS page cache; includes SeqState sampled,
    prefix checkpoint host tail/pages (8), triple plan/task/request token copy
    vectors per stream, SuffixSpeculator per unique user, and the snapshot host
    buffer when enabled. This is an estimate, not a measured RSS sample.
    """
    streams = 8
    s = per_stream_ledger()
    seq = streams * s["seq_host_sampled"]
    prefix_host = streams * s["prefix_checkpoint_host"]
    token_vectors = streams * 3 * 409_600 * 4
    speculator = users * 21_495_808  # peak-review-120 source model per unique user
    snapshot = SNAPSHOT_HOST_BUFFER_BYTES if cfg.snapshot_dir_set else 0
    soft_cp = 0
    # Current software PrefixCache quota cannot retain a 409,600 checkpoint at 1 GiB.
    quota = cfg.user_quota_override if cfg.user_quota_override is not None else cfg.logical_kv_limit // 4
    charge = software_checkpoint_charge()["charge_bytes"]
    retained = 0
    for i in range(1, streams + 1):
        if i * charge <= quota:
            retained = i
    soft_cp = retained * estimate_software_cache_host(409_600)
    parts = {
        "seq_state_sampled": seq,
        "prefix_checkpoint_host": prefix_host,
        "token_vector_triple": token_vectors,
        "suffix_speculator_scopes": speculator,
        "snapshot_host_buffer": snapshot,
        "software_checkpoint_host_est": soft_cp,
    }
    parts["total"] = sum(parts.values())
    parts["total_gib"] = parts["total"] / GIB
    return parts


def headroom_rank0_gib(pool_mib: int, host_delta_gib: float,
                       rank: int = 0) -> dict:
    """Derived from reported Production A postlow base at 1024 MiB and resident GTT."""
    base_1024 = REPORTED_ANCHORS["postlow_base_gib_1024mib"][rank]
    base_pool = base_1024 - (pool_mib - 1024) / 1024.0
    remaining = base_pool - host_delta_gib
    floor = 3.0
    return {
        "rank": rank,
        "pool_mib": pool_mib,
        "postlow_base_gib_derived": base_pool,
        "host_delta_gib_est": host_delta_gib,
        "remaining_gib_est": remaining,
        "floor_gib": floor,
        "margin_above_floor_gib_est": remaining - floor,
        "passes_floor": remaining >= floor,
    }


# ---------------------------------------------------------------------------
# Gate enumeration and first hard gate
# ---------------------------------------------------------------------------
def gates_for_8x400k(cfg: DeploymentConfig, max_tokens: int = 8192,
                     rollback_tokens: int = 0, streams: int = 8) -> list[dict]:
    per = per_stream_ledger(max_tokens=max_tokens, speculative_rollback_tokens=9)
    per_pages = (per["pages_conservative"] if rollback_tokens
                 else per["pages_exact"])
    need_pages = per_pages * streams
    usable = kv_pool_pages(cfg.kv_pool_bytes)
    active_lease = streams * ACTIVE_SEQ_STATE_BYTES
    cp_charge = software_checkpoint_charge()["charge_bytes"]
    quota = cfg.user_quota_override if cfg.user_quota_override is not None else cfg.logical_kv_limit // 4
    retained = quota // cp_charge
    gates = [
        {"name": "HTTP/runtime context: prompt+max_tokens<=1,048,576",
         "pass": 409_600 + max_tokens <= cfg.max_context_tokens,
         "detail": f"{409_600 + max_tokens} <= {cfg.max_context_tokens}"},
        {"name": "per-sequence page table (8,192 pages)",
         "pass": per_pages <= PAGE_TABLE_STRIDE,
         "detail": f"{per_pages} <= {PAGE_TABLE_STRIDE}"},
        {"name": "runtime physical KV page pool",
         "pass": need_pages <= usable,
         "detail": f"{need_pages} needed <= {usable} usable pages; margin {usable - need_pages}"},
        {"name": "control-plane logical active leases",
         "pass": active_lease <= cfg.logical_kv_limit,
         "detail": f"{streams}*{ACTIVE_SEQ_STATE_BYTES}={active_lease} <= {cfg.logical_kv_limit}"},
        {"name": "worker active slots / batch seq cap",
         "pass": streams <= min(MAX_BATCH_SEQS_DEFAULT, MAX_SEQ_SLOTS),
         "detail": f"{streams} <= {min(MAX_BATCH_SEQS_DEFAULT, MAX_SEQ_SLOTS)}"},
        {"name": "runtime prefix slots",
         "pass": streams <= PREFIX_SLOTS,
         "detail": f"{streams} <= {PREFIX_SLOTS}"},
        {"name": "parked session slots",
         "pass": streams <= 128,
         "detail": f"{streams} <= 128"},
        {"name": "software PrefixCache user quota retention (soft, not execution gate)",
         "pass": retained >= streams, "soft": True,
         "detail": f"quota={quota} charge={cp_charge} retained={retained} < {streams}"},
    ]
    return gates


def first_hard_gate(cfg: DeploymentConfig, **kwargs) -> dict:
    gates = gates_for_8x400k(cfg, **kwargs)
    for index, gate in enumerate(gates):
        if not gate["pass"] and not gate.get("soft"):
            return {"first_fail_index": index, **gate, "gates": gates}
    return {"first_fail_index": None, "name": None, "gates": gates}


def source_and_headroom_gates(cfg: DeploymentConfig, max_tokens: int = 8192,
                              rollback_tokens: int = 0, streams: int = 8,
                              users: int = 1) -> list[dict]:
    """Source gates plus the derived rank-0 3 GiB headroom gate."""
    gates = gates_for_8x400k(cfg, max_tokens=max_tokens, rollback_tokens=rollback_tokens,
                             streams=streams)
    hd = eight_stream_host_delta_estimate(users=users, cfg=cfg)
    pool_mib_aligned = ((cfg.kv_pool_bytes + (2 * MIB) - 1) // (2 * MIB)) * 2
    # kv_pool_bytes is the worker pool env value; BO is 2 MiB aligned on this GTT.
    hr = headroom_rank0_gib(pool_mib_aligned, hd["total_gib"], rank=0)
    gates.append({
        "name": "host RAM 3 GiB floor (derived from reported anchor, not remeasured)",
        "pass": hr["passes_floor"],
        "detail": (f"pool {pool_mib_aligned} MiB derived postlow base "
                   f"{hr['postlow_base_gib_derived']:.3f} GiB - 8-stream host est "
                   f"{hd['total_gib']:.4f} GiB = {hr['remaining_gib_est']:.3f} GiB "
                   f"(margin {hr['margin_above_floor_gib_est']:+.3f} GiB)"),
        "derived": True,
        "headroom": hr,
    })
    return gates


def first_hard_gate_with_headroom(cfg: DeploymentConfig, **kwargs) -> dict:
    gates = source_and_headroom_gates(cfg, **kwargs)
    for index, gate in enumerate(gates):
        if not gate["pass"] and not gate.get("soft"):
            return {"first_fail_index": index, **gate, "gates": gates}
    return {"first_fail_index": None, "name": None, "gates": gates}


def main() -> None:
    import json
    s = per_stream_ledger()
    print("Per-stream 409,600 + 8,192 (rollback 9):", json.dumps(s, indent=2))
    for cfg in (CURRENT_1GIB, MIN_POOL_8X400K, THREE_GIB_POOL, FOUR_GIB_POOL):
        g = first_hard_gate(cfg)
        print(f"\n{cfg.name}: first hard gate -> {g['name']} ({g.get('detail')})")
        for gate in g["gates"]:
            print(("PASS " if gate["pass"] else "FAIL "), gate["name"], "-", gate["detail"])
    for rank, hot in enumerate(CURRENT_1GIB.engram_hot_bytes):
        e = engram_rank_ledger(rank, hot)
        print(f"\nEngram rank {rank}: family={e['family']} pin_rows={e['pin_rows']} "
              f"tier1_rows={e['tier1_rows']} est={e['engram_anon_est_gib']:.4f} GiB "
              f"reported={REPORTED_ANCHORS['reported_engram_anon_gib'][rank]} GiB")
    for pool in (1024, 2838, 3072, 4096):
        hd = eight_stream_host_delta_estimate(users=1)
        print(f"\nHeadroom pool={pool} MiB 8-stream host delta est={hd['total_gib']:.4f} GiB:",
              json.dumps(headroom_rank0_gib(pool, hd["total_gib"]), indent=2))


if __name__ == "__main__":
    main()
