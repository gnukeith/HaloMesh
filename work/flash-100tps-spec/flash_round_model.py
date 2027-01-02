#!/usr/bin/env python3
"""First-principles 3-rank Mistral 5 Flash speculative round model.

Pure standard library. All weight and state bytes come from the verified
0-byte-residual Mistral 5 Flash tensor ledger. No model files, GPU, or network
access are used.

Conventions:
  * Decimal GB = 1,000,000,000 bytes.
  * 3-rank aggregate DRAM bandwidth is 3 * 212 = 636 GB/s.
  * M = target verify window rows = 1 known root/anchor row + (M - 1) draft
    rows. Max committed tokens per round is M (drafts accepted + bonus), which
    matches the verified M=4 -> U(4)=38.8433 anchors and native MTP-3 M=4.
  * tau = expected emitted tokens per round (accepted drafts + bonus), so
    committed tok/s = tau / (t_verify_ms + t_draft_ms) * 1000.
  * s = exact-zero fraction of squared_relu intermediate neurons.
  * DF11 fixed+head: 10.677 bits/weight (66.731% of raw BF16).
  * Dense squared_relu down_proj (half of the 3.610 GB dense FFN ledger) is
    also gated by the exact-zero W2 bitmask after DF11 compression.
  * Routed W1 is raw MXFP4. Routed W2 uses the LD-DEC1 bitmask byte formula
    with exact sibling C-token union per expert and list/mask metadata.
  * GDP/DSA: LA-DEC3 verify + replay state traffic (3 * 52.4288 MB states by
    default, 157.2864 MB) and LA-DEC4 12-layer FP8 DSA mixer traffic at the
    selected context length.
  * RDMA + launch overhead is an explicit per-round constant (3..6 ms).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

# ---------------------------------------------------------------------------
# Exact verified Mistral 5 Flash ledger (bytes)
# ---------------------------------------------------------------------------

FIXED_TRUNK_BYTES = 26_942_044_246
LM_HEAD_BYTES = 2_952_790_016
FIXED_PLUS_HEAD_BYTES = FIXED_TRUNK_BYTES + LM_HEAD_BYTES
assert FIXED_PLUS_HEAD_BYTES == 29_894_834_262

TRUNK_MOE_LAYERS = 36
TRUNK_EXPERTS = 512
TRUNK_TOPK = 10
W1_PER_EXPERT_BYTES = 5_849_088
W2_PER_EXPERT_BYTES = 5_849_088
EXPERT_BYTES = W1_PER_EXPERT_BYTES + W2_PER_EXPERT_BYTES
assert EXPERT_BYTES == 11_698_176

TRUNK_ROUTED_W1_BYTES = 107_810_390_016
TRUNK_ROUTED_W2_BYTES = 107_810_390_016
TRUNK_ROUTED_BYTES = TRUNK_ROUTED_W1_BYTES + TRUNK_ROUTED_W2_BYTES
assert TRUNK_ROUTED_BYTES == 215_620_780_032
assert TRUNK_MOE_LAYERS * TRUNK_EXPERTS * W1_PER_EXPERT_BYTES == TRUNK_ROUTED_W1_BYTES
assert TRUNK_MOE_LAYERS * TRUNK_EXPERTS * W2_PER_EXPERT_BYTES == TRUNK_ROUTED_W2_BYTES

MTP_SHARED_DENSE_BYTES = 405_284_352
MTP_ROUTED_BYTES = 5_989_466_112
MTP_EXPERTS = 512
MTP_TOPK = 10
assert MTP_EXPERTS * EXPERT_BYTES == MTP_ROUTED_BYTES

GDP_STATE_BYTES = 52_428_800  # 40 layers * 40 heads * 128 * 64 * 4 B = 50 MiB exact
GDP_CONV_HISTORY_BYTES = 6_758_400  # 40 layers * 28160 * 3 * 2 B (committed 3-tap)
DSA_LAYERS = 12
DSA_KV_BYTES_PER_TOKEN_LAYER = 528  # fp8_ds_mla: K256 + V256 + 4 * fp32 = 528 B
DSA_IDX_BYTES_PER_TOKEN_LAYER = 132  # 128 B fp8 indexer key + 4 B fp32 scale
DSA_TOPK = 2048
MTP_KV_BF16_BYTES_PER_TOKEN = 1024  # one MTP layer, fp8_kv_cache=false
MTP_TOPK_DSA = 2048

# Fixed-trunk component split (verified GB values sum to 26.942 GB). Convert
# proportionally to bytes and place rounding residual in norms/router so the
# byte ledger closes with zero residual.
_TRUNK_SPLIT_GB = {
    "gdp_dsa_mixers": 17.360,
    "shared_latent": 5.813,
    "dense_ffn": 3.610,
    "indexer": 0.157,
    "norms_router": 0.002,
}
TRUNK_SPLIT_BYTES = {
    key: int(round(FIXED_TRUNK_BYTES * gb / 26.942))
    for key, gb in _TRUNK_SPLIT_GB.items()
}
TRUNK_SPLIT_BYTES["norms_router"] += FIXED_TRUNK_BYTES - sum(TRUNK_SPLIT_BYTES.values())
assert sum(TRUNK_SPLIT_BYTES.values()) == FIXED_TRUNK_BYTES
GDP_DSA_MIXERS_BYTES = TRUNK_SPLIT_BYTES["gdp_dsa_mixers"]
SHARED_LATENT_BYTES = TRUNK_SPLIT_BYTES["shared_latent"]
DENSE_FFN_BYTES = TRUNK_SPLIT_BYTES["dense_ffn"]
INDEXER_BYTES = TRUNK_SPLIT_BYTES["indexer"]
NORMS_ROUTER_BYTES = TRUNK_SPLIT_BYTES["norms_router"]

# Half of the 3.610 GB dense BF16 FFN is down_proj (W2), the squared_relu
# down_proj target of the exact-zero bitmask skip.
DENSE_FFN_W2_BYTES = DENSE_FFN_BYTES // 2
DENSE_FFN_W1_BYTES = DENSE_FFN_BYTES - DENSE_FFN_W2_BYTES

# ---------------------------------------------------------------------------
# Compression, KV, and hardware parameters
# ---------------------------------------------------------------------------

TOTAL_BW_GB_S = 636.0  # 3 * 212 GB/s aggregate
DF11_BPW = 10.677
DF11_RATIO = DF11_BPW / 16.0
FLASH_DIM = 5632
FLASH_VOCAB = 262_144
CORE8192_K = 8192
CORE8192_HEAD_BYTES = CORE8192_K * FLASH_DIM * 2  # 92,274,688 B raw BF16 slice
DEFAULT_CONTEXT_TOKENS = 131_072
DEFAULT_GDP_STATES = 3  # LA-DEC3 verify read + replay read + replay write
DEFAULT_DRAFT_STEP_OVERHEAD_MS = 0.5

# TP=3 W2 shard geometry from LD-DEC1: (N output rows, K input neurons, 32-neuron groups)
W2_RANK_SHARDS = (
    (1536, 2400, 75),
    (1536, 2400, 75),
    (1536, 2368, 74),
)
assert sum(k for _, k, _ in W2_RANK_SHARDS) == 7168
assert sum(g for _, _, g in W2_RANK_SHARDS) == 224
assert sum(n // 2 * k for n, k, _ in W2_RANK_SHARDS) + 1536 * 224 == W2_PER_EXPERT_BYTES


# ---------------------------------------------------------------------------
# Core byte and timing model
# ---------------------------------------------------------------------------


def expected_unique_experts(
    m_rows: int,
    n_experts: int = TRUNK_EXPERTS,
    topk: int = TRUNK_TOPK,
) -> float:
    """Expected distinct experts activated by m_rows independent top-k rows.

    U(M) = N * (1 - (1 - k/N)^M), clamped to [k, min(N, M*k)].
    """
    if m_rows < 1 or n_experts <= 0 or topk <= 0 or topk > n_experts:
        raise ValueError("invalid routing shape")
    p = topk / n_experts
    u = n_experts * (1.0 - (1.0 - p) ** m_rows)
    return max(float(topk), min(float(min(n_experts, m_rows * topk)), u))


def w2_expert_cluster_bytes(c_tokens: int, zero_rate: float) -> float:
    """Expected LA-DEC1 gated W2 cluster bytes for one expert hit by c_tokens.

    Each TP=3 rank owns a 32-neuron-group-aligned input-neuron shard. Dense
    per-expert W2 cluster total is exactly 5,849,088 B. Active neurons read
    768 B nibbles each; active 32-neuron groups read 1,536 B scales each; each
    rank also carries 64 B list counts, one g-list byte per active neuron, and
    one uint32 active mask per 32-neuron group.
    """
    if c_tokens < 1:
        return 0.0
    if not (0.0 <= zero_rate <= 1.0):
        raise ValueError("zero_rate must be in [0, 1]")
    total = 0.0
    for n_out, k_in, groups in W2_RANK_SHARDS:
        if zero_rate == 0.0:
            active_neurons = float(k_in)
            active_groups = float(groups)
        elif zero_rate == 1.0:
            active_neurons = 0.0
            active_groups = 0.0
        else:
            active_neurons = k_in * (1.0 - zero_rate ** c_tokens)
            active_groups = groups * (1.0 - zero_rate ** (32 * c_tokens))
        total += (n_out / 2.0) * active_neurons
        total += float(n_out) * active_groups
        total += 64.0 + active_neurons + 4.0 * groups
    return total


def routed_w1_bytes(
    m_rows: int,
    *,
    layers: int = TRUNK_MOE_LAYERS,
    experts: int = TRUNK_EXPERTS,
    topk: int = TRUNK_TOPK,
) -> float:
    return layers * expected_unique_experts(m_rows, experts, topk) * W1_PER_EXPERT_BYTES


def routed_w2_bytes(
    m_rows: int,
    zero_rate: float,
    *,
    layers: int = TRUNK_MOE_LAYERS,
    experts: int = TRUNK_EXPERTS,
    topk: int = TRUNK_TOPK,
) -> float:
    """Expected gated W2 bytes across layers for m_rows verify rows.

    For each expert, C ~ Binomial(m_rows, topk/experts). C=0 experts are not
    read. The expected per-expert gated byte count is summed over C >= 1.
    """
    if m_rows < 1:
        raise ValueError("m_rows must be >= 1")
    p = topk / experts
    expected_per_expert = 0.0
    for c in range(1, m_rows + 1):
        prob = math.comb(m_rows, c) * (p ** c) * ((1.0 - p) ** (m_rows - c))
        expected_per_expert += prob * w2_expert_cluster_bytes(c, zero_rate)
    return experts * layers * expected_per_expert


def fixed_df11_bytes(
    m_rows: int,
    zero_rate: float,
    *,
    dense_w2_skip: bool = True,
) -> float:
    """DF11-compressed fixed trunk + lm_head bytes.

    Dense squared_relu W2 is read only for neurons active in at least one of
    the m_rows verify rows: active fraction = 1 - s^m_rows.
    """
    other = (FIXED_PLUS_HEAD_BYTES - DENSE_FFN_W2_BYTES) * DF11_RATIO
    if dense_w2_skip:
        active_fraction = 1.0 - zero_rate ** m_rows
    else:
        active_fraction = 1.0
    return other + DENSE_FFN_W2_BYTES * DF11_RATIO * active_fraction


def dsa_kv_bytes(
    m_rows: int,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
) -> float:
    """12-layer FP8 DSA mixer traffic per round.

    Reads the 12-layer indexer K cache once per round (each K row is shared
    across the M queries in the fused M-row indexer) plus up to top-2048 full
    FP8 KV rows per query per layer.
    """
    if m_rows < 1 or context_tokens < 1:
        raise ValueError("invalid DSA shape")
    idx_scan = DSA_LAYERS * context_tokens * DSA_IDX_BYTES_PER_TOKEN_LAYER
    topk_rows = min(context_tokens, DSA_TOPK)
    kv_topk = DSA_LAYERS * m_rows * topk_rows * DSA_KV_BYTES_PER_TOKEN_LAYER
    return float(idx_scan + kv_topk)


def gdp_state_traffic_bytes(gdp_states: int = DEFAULT_GDP_STATES) -> float:
    """GDP verify + rollback state traffic.

    LA-DEC3: verify read = 1 state (52.4288 MB); verify + replay a>0 = 3
    states (157.2864 MB); all-accepted final-state arm = 2 states. Adds the
    3-tap conv history (6.7584 MB) once.
    """
    if gdp_states < 1 or gdp_states > 3:
        raise ValueError("gdp_states must be 1..3")
    return float(gdp_states * GDP_STATE_BYTES + GDP_CONV_HISTORY_BYTES)


@dataclass(frozen=True)
class TargetBytes:
    fixed_df11: float
    routed_w1: float
    routed_w2: float
    gdp_state: float
    dsa_kv: float
    dense_w2_skip_saved: float

    @property
    def total(self) -> float:
        return (
            self.fixed_df11
            + self.routed_w1
            + self.routed_w2
            + self.gdp_state
            + self.dsa_kv
        )


def target_bytes(
    m_rows: int,
    zero_rate: float,
    *,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
    gdp_states: int = DEFAULT_GDP_STATES,
    dense_w2_skip: bool = True,
) -> TargetBytes:
    fixed = fixed_df11_bytes(m_rows, zero_rate, dense_w2_skip=dense_w2_skip)
    fixed_no_skip = fixed_df11_bytes(m_rows, zero_rate, dense_w2_skip=False)
    return TargetBytes(
        fixed_df11=fixed,
        routed_w1=routed_w1_bytes(m_rows),
        routed_w2=routed_w2_bytes(m_rows, zero_rate),
        gdp_state=gdp_state_traffic_bytes(gdp_states),
        dsa_kv=dsa_kv_bytes(m_rows, context_tokens),
        dense_w2_skip_saved=fixed_no_skip - fixed,
    )


def target_verify_ms(
    m_rows: int,
    zero_rate: float,
    *,
    dram_eff: float = 1.0,
    overhead_ms: float = 4.5,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
    gdp_states: int = DEFAULT_GDP_STATES,
    dense_w2_skip: bool = True,
) -> float:
    if not (0.0 < dram_eff <= 1.0):
        raise ValueError("dram_eff must be in (0, 1]")
    bw_gb_s = TOTAL_BW_GB_S * dram_eff
    total_bytes = target_bytes(
        m_rows,
        zero_rate,
        context_tokens=context_tokens,
        gdp_states=gdp_states,
        dense_w2_skip=dense_w2_skip,
    ).total
    return total_bytes / (bw_gb_s * 1e9) * 1000.0 + overhead_ms


# ---------------------------------------------------------------------------
# Draft-side byte and time model
# ---------------------------------------------------------------------------


def mtp_dsa_kv_bytes(context_tokens: int = DEFAULT_CONTEXT_TOKENS) -> float:
    """One MTP DSA layer pass traffic: FP8 indexer scan + top-2048 BF16 KV."""
    if context_tokens < 1:
        raise ValueError("context_tokens must be >= 1")
    idx = context_tokens * DSA_IDX_BYTES_PER_TOKEN_LAYER
    kv = min(context_tokens, MTP_TOPK_DSA) * MTP_KV_BF16_BYTES_PER_TOKEN
    return float(idx + kv)


def mtp_pass_bytes(
    rows: int,
    zero_rate: float,
    *,
    raw_bf16: bool = False,
    relu2_w2: bool = True,
    head_mode: str = "core8192",
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
) -> float:
    """Bytes read by one sequential MTP-layer draft pass over `rows` frontier rows.

    head_mode:
      * full_bf16   : full 262,144 x 5,632 BF16 lm_head (2.953 GB)
      * full_df11   : full lm_head DF11-compressed (1.970 GB)
      * core8192    : Tier-1 8,192 x 5,632 BF16 shortlist slice (92.27 MB)
    """
    if rows < 1:
        raise ValueError("rows must be >= 1")
    dense = float(MTP_SHARED_DENSE_BYTES)
    if not raw_bf16:
        dense *= DF11_RATIO
    u = expected_unique_experts(rows, MTP_EXPERTS, MTP_TOPK)
    w1 = u * W1_PER_EXPERT_BYTES
    if relu2_w2:
        w2 = routed_w2_bytes(
            rows,
            zero_rate,
            layers=1,
            experts=MTP_EXPERTS,
            topk=MTP_TOPK,
        )
    else:
        w2 = u * W2_PER_EXPERT_BYTES
    if head_mode == "full_bf16":
        head = float(LM_HEAD_BYTES)
    elif head_mode == "full_df11":
        head = LM_HEAD_BYTES * DF11_RATIO
    elif head_mode == "core8192":
        head = float(CORE8192_HEAD_BYTES)
    else:
        raise ValueError(f"unknown head_mode: {head_mode}")
    return dense + w1 + w2 + head + mtp_dsa_kv_bytes(context_tokens)


def draft_time_ms(
    pass_rows: Sequence[int],
    zero_rate: float,
    *,
    dram_eff: float = 1.0,
    raw_bf16: bool = False,
    relu2_w2: bool = True,
    head_mode: str = "core8192",
    step_overhead_ms: float = DEFAULT_DRAFT_STEP_OVERHEAD_MS,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
) -> float:
    if not pass_rows:
        return 0.0
    bw_gb_s = TOTAL_BW_GB_S * dram_eff
    dram_bytes = sum(
        mtp_pass_bytes(
            rows,
            zero_rate,
            raw_bf16=raw_bf16,
            relu2_w2=relu2_w2,
            head_mode=head_mode,
            context_tokens=context_tokens,
        )
        for rows in pass_rows
    )
    return dram_bytes / (bw_gb_s * 1e9) * 1000.0 + len(pass_rows) * step_overhead_ms


@dataclass(frozen=True)
class DraftScheme:
    name: str
    verify_rows: int
    tau_ref: float
    pass_rows: tuple[int, ...]
    raw_bf16: bool = False
    relu2_w2: bool = True
    head_mode: str = "core8192"
    step_overhead_ms: float = DEFAULT_DRAFT_STEP_OVERHEAD_MS
    fixed_draft_ms: float = 0.0  # e.g. suffix lookup
    note: str = ""


SCHEMES: tuple[DraftScheme, ...] = (
    DraftScheme(
        name="native-mtp3-raw-fullhead",
        verify_rows=4,
        tau_ref=2.88,
        pass_rows=(1, 1, 1),
        raw_bf16=True,
        relu2_w2=False,
        head_mode="full_bf16",
        note="3 sequential MTP passes/token, raw BF16 dense + full head",
    ),
    DraftScheme(
        name="mtp3-df11-relu2-fullhead",
        verify_rows=4,
        tau_ref=2.88,
        pass_rows=(1, 1, 1),
        raw_bf16=False,
        relu2_w2=True,
        head_mode="full_df11",
        note="3 sequential MTP passes/token, DF11 + relu2 + DF11 full head",
    ),
    DraftScheme(
        name="mtp3-df11-relu2-core8192",
        verify_rows=4,
        tau_ref=2.88,
        pass_rows=(1, 1, 1),
        raw_bf16=False,
        relu2_w2=True,
        head_mode="core8192",
        note="3 sequential MTP passes/token, Tier-1 Core-8192 draft head",
    ),
    DraftScheme(
        name="tree-m4-front-2-1",
        verify_rows=4,
        tau_ref=3.20,
        pass_rows=(1, 2),
        raw_bf16=False,
        relu2_w2=True,
        head_mode="core8192",
        note="branching tree M=4 rows (1 anchor + 3 draft nodes), 2 depth passes",
    ),
    DraftScheme(
        name="tree-m5-front-2-2",
        verify_rows=5,
        tau_ref=3.50,
        pass_rows=(1, 2),
        raw_bf16=False,
        relu2_w2=True,
        head_mode="core8192",
        note="branching tree M=5 rows (1 anchor + 4 draft nodes), 2 depth passes",
    ),
    DraftScheme(
        name="tree-m6-front-2-2-1",
        verify_rows=6,
        tau_ref=3.80,
        pass_rows=(1, 2, 2),
        raw_bf16=False,
        relu2_w2=True,
        head_mode="core8192",
        note="branching tree M=6 rows (1 anchor + 5 draft nodes), 3 depth passes",
    ),
    DraftScheme(
        name="spine-m5-core8192-tau3.4",
        verify_rows=5,
        tau_ref=3.40,
        pass_rows=(1, 1, 1, 1),
        raw_bf16=False,
        relu2_w2=True,
        head_mode="core8192",
        note="MTP-3 + 1 Core-8192 Token-Spine step (4 sequential passes)",
    ),
    DraftScheme(
        name="spine-m5-core8192-tau4.2",
        verify_rows=5,
        tau_ref=4.20,
        pass_rows=(1, 1, 1, 1),
        raw_bf16=False,
        relu2_w2=True,
        head_mode="core8192",
        note="MTP-3 + 1 Core-8192 Token-Spine step (4 sequential passes)",
    ),
)

HYBRID_SCHEMES: tuple[DraftScheme, ...] = (
    DraftScheme(
        name="hybrid-prose-mtp3-fallback",
        verify_rows=4,
        tau_ref=2.88,
        pass_rows=(1, 1, 1),
        head_mode="core8192",
        fixed_draft_ms=0.2,
        note="unfamiliar prose: miss -> MTP-3 Core-8192 fallback",
    ),
    DraftScheme(
        name="hybrid-code-suffix-4",
        verify_rows=5,
        tau_ref=4.00,
        pass_rows=(),
        head_mode="core8192",
        fixed_draft_ms=0.15,
        note="code: 4-token suffix match + target verify (M=5 rows)",
    ),
    DraftScheme(
        name="hybrid-edit-suffix-7",
        verify_rows=8,
        tau_ref=7.00,
        pass_rows=(),
        head_mode="core8192",
        fixed_draft_ms=0.15,
        note="editing/boilerplate: 7-token suffix match (M=8 rows)",
    ),
)


# ---------------------------------------------------------------------------
# 100 tok/s requirement formulas
# ---------------------------------------------------------------------------


def tok_s(tau: float, verify_ms: float, draft_ms: float = 0.0) -> float:
    total_ms = verify_ms + draft_ms
    if total_ms <= 0.0:
        raise ValueError("round time must be positive")
    return tau / (total_ms / 1000.0)


def min_tau_for_100(verify_ms: float, draft_ms: float = 0.0) -> float:
    """Infimum tau required to strictly exceed 100.0 committed tok/s."""
    return 0.1 * (verify_ms + draft_ms)


def max_draft_ms_for_100(tau: float, verify_ms: float) -> float:
    """Maximum total draft time that still exceeds 100.0 tok/s.

    Negative means even a zero-cost draft cannot reach 100 tok/s at this tau
    and target verify time.
    """
    return 10.0 * tau - verify_ms


def scheme_draft_ms(
    scheme: DraftScheme,
    zero_rate: float,
    *,
    dram_eff: float = 1.0,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
) -> float:
    mtp_ms = draft_time_ms(
        scheme.pass_rows,
        zero_rate,
        dram_eff=dram_eff,
        raw_bf16=scheme.raw_bf16,
        relu2_w2=scheme.relu2_w2,
        head_mode=scheme.head_mode,
        step_overhead_ms=scheme.step_overhead_ms,
        context_tokens=context_tokens,
    )
    return mtp_ms + scheme.fixed_draft_ms


# ---------------------------------------------------------------------------
# Report-style table builders
# ---------------------------------------------------------------------------


def check_calibration() -> None:
    assert abs(expected_unique_experts(4) - 38.84330928325653) < 1e-12
    assert abs(routed_w2_bytes(4, 0.0) / 1e9 - 8.1907) < 5e-4
    for s, expected_gb in (
        (0.0, 8.1907),
        (0.5, 4.3937),
        (0.7, 2.8431),
        (0.85, 1.6655),
        (0.90, 1.2580),
        (0.95, 0.7880),
    ):
        got = routed_w2_bytes(4, s) / 1e9
        assert abs(got - expected_gb) < 1e-4, (s, got, expected_gb)
    assert abs(fixed_df11_bytes(4, 0.0) / 1e9 - 19.949) < 0.01
    assert DENSE_FFN_W1_BYTES + DENSE_FFN_W2_BYTES == DENSE_FFN_BYTES
    assert CORE8192_HEAD_BYTES == 92_274_688


def print_ledger() -> None:
    print("== Verified 0-byte-residual Mistral 5 Flash ledger ==")
    print(f"fixed_trunk            {FIXED_TRUNK_BYTES:,} B ({FIXED_TRUNK_BYTES/1e9:.6f} GB)")
    for key, val in TRUNK_SPLIT_BYTES.items():
        print(f"  {key:20s} {val:,} B ({val/1e9:.3f} GB)")
    print(f"lm_head                {LM_HEAD_BYTES:,} B ({LM_HEAD_BYTES/1e9:.6f} GB)")
    print(f"fixed_trunk + lm_head  {FIXED_PLUS_HEAD_BYTES:,} B ({FIXED_PLUS_HEAD_BYTES/1e9:.6f} GB)")
    print(f"routed W1 (36x512)     {TRUNK_ROUTED_W1_BYTES:,} B ({TRUNK_ROUTED_W1_BYTES/1e9:.3f} GB)")
    print(f"routed W2 (36x512)     {TRUNK_ROUTED_W2_BYTES:,} B ({TRUNK_ROUTED_W2_BYTES/1e9:.3f} GB)")
    print(f"routed total           {TRUNK_ROUTED_BYTES:,} B ({TRUNK_ROUTED_BYTES/1e9:.3f} GB)")
    print(f"mtp shared/dense       {MTP_SHARED_DENSE_BYTES:,} B ({MTP_SHARED_DENSE_BYTES/1e9:.3f} GB)")
    print(f"mtp routed             {MTP_ROUTED_BYTES:,} B ({MTP_ROUTED_BYTES/1e9:.3f} GB)")
    print(f"GDP state (50 MiB)     {GDP_STATE_BYTES:,} B ({GDP_STATE_BYTES/1e6:.2f} MB)")
    print(f"DF11 ratio             {DF11_BPW:.3f} b/w = {DF11_RATIO*100:.3f}% of BF16")
    print(
        f"DF11 fixed+head        {fixed_df11_bytes(4, 0.0)/1e9:.3f} GB "
        f"({fixed_df11_bytes(4, 0.0)/(TOTAL_BW_GB_S*1e9)*1000:.2f} ms @636 GB/s)"
    )
    print()


def print_u_curve() -> None:
    print("== 512-expert top-10 union U(M) and bitmask W2 bytes ==")
    print("M | U(M)  | W1 GB | W2 s=0.50 | W2 s=0.85 | W2 s=0.90 | W2 s=0.95")
    for m in range(1, 9):
        u = expected_unique_experts(m)
        print(
            f"{m} | {u:5.2f} | {routed_w1_bytes(m)/1e9:5.3f} | "
            f"{routed_w2_bytes(m, 0.50)/1e9:9.3f} | {routed_w2_bytes(m, 0.85)/1e9:9.3f} | "
            f"{routed_w2_bytes(m, 0.90)/1e9:9.3f} | {routed_w2_bytes(m, 0.95)/1e9:9.3f}"
        )
    print()
    print("Marginal target verify cost per extra verify row (636 GB/s eff=1.0):")
    for m in range(4, 9):
        prev = target_verify_ms(m - 1, 0.90, dram_eff=1.0, overhead_ms=0.0)
        cur = target_verify_ms(m, 0.90, dram_eff=1.0, overhead_ms=0.0)
        du = expected_unique_experts(m) - expected_unique_experts(m - 1)
        print(
            f"  M {m-1}->{m}: dU={du:5.2f}, verify {prev:5.2f}->{cur:5.2f} ms "
            f"(+{cur-prev:5.2f} ms at s=0.90, eff=100%, no overhead)"
        )
    print()


def print_sensitivity_tables() -> None:
    s_values = (0.0, 0.50, 0.70, 0.85, 0.90, 0.95)
    eff_values = (1.00, 0.90, 0.80)
    overheads = (3.0, 4.5, 6.0)
    ctx = DEFAULT_CONTEXT_TOKENS

    for m in (4, 5, 6, 8):
        print(f"== 100 tok/s sensitivity, M={m} verify rows (max tau={m}), ctx={ctx} ==")
        print("s    | eff  | overhead_ms | verify_ms | tau_min(0 draft) | max_t_draft@tau=M | tau=2.88 t_draft_max | tau=3.80 t_draft_max | tau=4.20 t_draft_max")
        for s in s_values:
            for eff in eff_values:
                for ov in overheads:
                    tv = target_verify_ms(m, s, dram_eff=eff, overhead_ms=ov, context_tokens=ctx)
                    tmin = min_tau_for_100(tv)
                    td_max_full = max_draft_ms_for_100(float(m), tv)
                    td288 = max_draft_ms_for_100(2.88, tv)
                    td380 = max_draft_ms_for_100(3.80, tv)
                    td420 = max_draft_ms_for_100(4.20, tv)
                    print(
                        f"{s:4.2f} | {eff:4.2f} | {ov:11.1f} | {tv:9.2f} | "
                        f"{tmin:16.3f} | {td_max_full:18.3f} | {td288:21.3f} | "
                        f"{td380:21.3f} | {td420:21.3f}"
                    )
        print()


def print_breakdown_table() -> None:
    s_values = (0.0, 0.50, 0.70, 0.85, 0.90, 0.95)
    print("== Target verify bytes and ms breakdown (M=4, eff=100%, overhead=0, ctx=131072) ==")
    print("s    | fixed_GB | denseW2_save_GB | W1_GB | W2_GB | GDP_GB | DSA_GB | total_GB | DRAM_ms")
    for s in s_values:
        b = target_bytes(4, s)
        dram_ms = b.total / (TOTAL_BW_GB_S * 1e9) * 1000.0
        print(
            f"{s:4.2f} | {b.fixed_df11/1e9:8.3f} | {b.dense_w2_skip_saved/1e9:15.3f} | "
            f"{b.routed_w1/1e9:5.3f} | {b.routed_w2/1e9:5.3f} | "
            f"{b.gdp_state/1e9:6.3f} | {b.dsa_kv/1e9:6.3f} | {b.total/1e9:8.3f} | {dram_ms:7.2f}"
        )
    print()


def print_m4_m6_compact() -> None:
    """Compact sensitivity grid for REPORT.md."""
    s_values = (0.0, 0.50, 0.70, 0.85, 0.90, 0.95)
    eff_values = (1.00, 0.90, 0.80)
    overheads = (3.0, 4.5, 6.0)
    for m in (4, 6):
        print(f"== Compact M={m}: verify_ms / tau_min(0 draft) across s, eff, overhead ==")
        print("s    | eff  | ov=3.0 (ms / tau) | ov=4.5 (ms / tau) | ov=6.0 (ms / tau) | tau@3.80 draft_max(ov=4.5)")
        for s in s_values:
            for eff in eff_values:
                cells = []
                for ov in overheads:
                    tv = target_verify_ms(m, s, dram_eff=eff, overhead_ms=ov)
                    cells.append(f"{tv:5.2f} / {min_tau_for_100(tv):5.2f}")
                tv45 = target_verify_ms(m, s, dram_eff=eff, overhead_ms=4.5)
                print(
                    f"{s:4.2f} | {eff:4.2f} | {cells[0]:17s} | {cells[1]:17s} | {cells[2]:17s} | "
                    f"{max_draft_ms_for_100(3.80, tv45):8.2f}"
                )
        print()


def print_scheme_results() -> None:
    s_values = (0.0, 0.50, 0.70, 0.85, 0.90, 0.95)
    print("== Draft schemes: draft cost and 100 tok/s verdict (ctx=131072) ==")
    print("tau_ref values are scenario inputs, not Flash weight measurements; real MTP-3/tree/suffix tau must be measured.")
    print("scheme | M | tau_ref | s | eff | overhead | verify_ms | draft_ms | tok/s | tau_min | draft_max_for_100 | verdict")
    for scheme in SCHEMES + HYBRID_SCHEMES:
        for s in (0.85, 0.90, 0.95):
            for eff in (1.00, 0.90, 0.80):
                for ov in (3.0, 4.5, 6.0):
                    tv = target_verify_ms(
                        scheme.verify_rows,
                        s,
                        dram_eff=eff,
                        overhead_ms=ov,
                    )
                    td = scheme_draft_ms(scheme, s, dram_eff=eff)
                    tps = tok_s(scheme.tau_ref, tv, td)
                    tmin = min_tau_for_100(tv, td)
                    tdmax = max_draft_ms_for_100(scheme.tau_ref, tv)
                    verdict = "HIT100" if tps > 100.0 else "below"
                    print(
                        f"{scheme.name} | {scheme.verify_rows} | {scheme.tau_ref:4.2f} | {s:4.2f} | {eff:4.2f} | {ov:6.1f} | "
                        f"{tv:7.2f} | {td:7.2f} | {tps:6.2f} | {tmin:6.2f} | {tdmax:7.2f} | {verdict}"
                    )
    print()
    print("== Draft cost detail at s=0.90, eff=1.0, ctx=131072 ==")
    for scheme in SCHEMES + HYBRID_SCHEMES:
        td = scheme_draft_ms(scheme, 0.90, dram_eff=1.0)
        tv = target_verify_ms(scheme.verify_rows, 0.90, dram_eff=1.0, overhead_ms=4.5)
        print(
            f"{scheme.name:32s} M={scheme.verify_rows} tau_ref={scheme.tau_ref:4.2f} "
            f"passes={scheme.pass_rows} draft_ms={td:6.2f} verify_ms={tv:6.2f} "
            f"tok/s={tok_s(scheme.tau_ref, tv, td):6.2f} | {scheme.note}"
        )
    print()


def print_formulas_and_thresholds() -> None:
    print("== Exact 100 tok/s equations ==")
    print("tok/s = tau * 1000 / (t_verify_ms + t_draft_ms)")
    print("to strictly exceed 100.0: tau > 0.1 * (t_verify_ms + t_draft_ms)")
    print("minimum tau at zero draft: tau_min = 0.1 * t_verify_ms")
    print("maximum draft time: t_draft_max = 10 * tau - t_verify_ms")
    print()
    print("Best-case feasibility check: s=0.95, eff=1.0, overhead=3.0 ms, t_draft=0, ctx=131072")
    for m in range(1, 9):
        tv = target_verify_ms(m, 0.95, dram_eff=1.0, overhead_ms=3.0)
        tmin = min_tau_for_100(tv)
        print(
            f"  M={m}: verify={tv:5.2f} ms, tau_min={tmin:5.2f}, max_tau={m}, "
            f"{'feasible' if tmin < m else 'INFEASIBLE at t_draft=0'}, "
            f"max tok/s at full accept={tok_s(float(m), tv):5.2f}"
        )
    print()
    print("Reference-grid range of tau_min(0 draft) across s in {0.0..0.95}, eff in {1.0,0.9,0.8}, ov in {3,4.5,6}:")
    for m in (4, 5, 6, 8):
        vals = [
            min_tau_for_100(target_verify_ms(m, s, dram_eff=e, overhead_ms=o))
            for s in (0.0, 0.50, 0.70, 0.85, 0.90, 0.95)
            for e in (1.0, 0.9, 0.8)
            for o in (3.0, 4.5, 6.0)
        ]
        print(f"  M={m}: tau_min range {min(vals):.2f} .. {max(vals):.2f} (max_tau={m})")
    print()


def main() -> int:
    check_calibration()
    print_ledger()
    print_u_curve()
    print_breakdown_table()
    print_sensitivity_tables()
    print_m4_m6_compact()
    print_scheme_results()
    print_formulas_and_thresholds()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
