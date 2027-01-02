#!/usr/bin/env python3
"""First-principles lossless speculative-decoding & bandwidth feasibility model.

Models two MoE targets on a 3-node unified-memory cluster (gfx1151, RDNA 3.5):
  1. Mistral 5 Flash 422B (NemoChonk): 36 MoE layers, 512 MXFP4 experts (top-10),
     2-matrix squared_relu FFN (up_proj + down_proj), 11.70 MB/expert, vocab 262,144,
     native 1-layer MoE MTP-3 head.
  2. DeepSeek V4.1 Flash 1214: 40 MoE layers, 384 MXFP4 experts (top-6),
     3-matrix SwiGLU FFN (w1 + w3 + w2), 18.80 MB/expert, vocab 129,280,
     native DSpark (3-layer) and external DSpine2-b8 / DFly2-b6 drafters.

Every physical claim separates:
  - Tier 0 (bit-exact weight/layout compression and exact-zero activation skipping)
  - Tier 1 (lossless target-verified proposals: MTP-3, recursive/tree MTP, DSpine2, DFly2)
  - Quarantined Tier 2 (lossy techniques such as MoE-Spec expert dropping; never used in recipes)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


@dataclass(frozen=True)
class ModelSpec:
    name: str
    n_moe_layers: int
    n_experts: int
    topk: int
    hidden_dim: int
    expert_inter: int
    expert_latent: int  # 0 when experts read hidden_dim directly
    n_expert_mats: int  # 2 for squared_relu (up, down); 3 for SwiGLU (w1, w3, w2)
    vocab_size: int
    has_exact_zero_ffn: bool  # True for ReLU / squared_relu; False for SwiGLU
    down_proj_fraction: float  # Fraction of expert bytes skippable on zero activations
    non_routed_bf16_gb: float  # Base uncompressed non-routed BF16 bytes read per step
    non_routed_fixed_gb: float  # Non-BF16 (FP8/norms/KV/metadata) bytes read per step

    @property
    def expert_bytes(self) -> int:
        """Exact MXFP4 (E2M1 + E8M0 per 32 weights = 4.25 bpw) bytes per expert."""
        in_dim = self.expert_latent if self.expert_latent > 0 else self.hidden_dim
        params_per_expert = self.n_expert_mats * in_dim * self.expert_inter
        if params_per_expert % 32 != 0:
            raise ValueError("expert parameter count must be divisible by MXFP4 block size 32")
        return params_per_expert * 17 // 32

    @property
    def lm_head_bf16_gb(self) -> float:
        return (self.vocab_size * self.hidden_dim * 2) / 1e9

    @property
    def down_proj_row_bytes(self) -> int:
        """Bytes for one intermediate neuron row of transposed down_proj."""
        in_dim = self.expert_latent if self.expert_latent > 0 else self.hidden_dim
        return in_dim * 17 // 32


# Verified from mistralai/NemoChonk-Flash-422B-A24B-Preview params.json & index JSON.
# Note: non_routed_bf16_gb = 31.20 GB is the checkpoint residual (258.26 GB total
# - 215.62 GB main routed - 5.99 GB MTP routed - 2.95 GB embed - ~2.0 GB vision - ~0.5 GB MTP dense).
MISTRAL5_FLASH = ModelSpec(
    name="Mistral 5 Flash 422B",
    n_moe_layers=36,
    n_experts=512,
    topk=10,
    hidden_dim=5632,
    expert_inter=7168,
    expert_latent=1536,
    n_expert_mats=2,
    vocab_size=262_144,
    has_exact_zero_ffn=True,
    down_proj_fraction=0.5,
    non_routed_bf16_gb=31.20,
    non_routed_fixed_gb=0.0,
)

# DeepSeek V4.1 Flash 1214 using the task's 14.51 GB shared + 18.80 MB/expert budget.
# Split conservatively into 70% BF16-compressible (10.157 GB) and 30% FP8/KV/fixed (4.353 GB);
# sensitivity sweeps also evaluate f_bf16 = 0.0 and 0.85.
DEEPSEEK_V41_FLASH = ModelSpec(
    name="DeepSeek V4.1 Flash 1214",
    n_moe_layers=40,
    n_experts=384,
    topk=6,
    hidden_dim=5120,
    expert_inter=2304,
    expert_latent=0,
    n_expert_mats=3,
    vocab_size=129_280,
    has_exact_zero_ffn=False,
    down_proj_fraction=0.0,
    non_routed_bf16_gb=14.51 * 0.70,
    non_routed_fixed_gb=14.51 * 0.30,
)


def expected_unique_experts(
    n_experts: int, topk: int, m_rows: int, alpha: float = 0.0
) -> float:
    """Expected distinct experts activated per MoE layer across M verify rows.

    Independent uniform occupancy gives U_ind = N * (1 - (1 - k/N)^M).
    Correlation parameter alpha matches HaloMesh PERF_LEDGER.md:
      U = (1 - alpha) * U_ind, clamped to [topk, min(N, M * topk)].
    """
    if m_rows < 1:
        raise ValueError("m_rows must be >= 1")
    if not (0.0 <= alpha < 1.0):
        raise ValueError("alpha must be in [0, 1)")
    p = topk / n_experts
    u_ind = n_experts * (1.0 - (1.0 - p) ** m_rows)
    u = (1.0 - alpha) * u_ind
    return max(float(topk), min(float(min(n_experts, m_rows * topk)), u))


def down_proj_active_fraction(
    n_experts: int,
    topk: int,
    m_rows: int,
    zero_rate: float,
    alpha: float = 0.0,
) -> float:
    """Expected fraction of down_proj neurons that are non-zero for >=1 token hitting an expert.

    Under independent routing with p = topk / n_experts and per-token exact zero rate s,
    let m_e ~ Binomial(m_rows, p). Conditional on m_e >= 1:
      E[1 - s^{m_e} | m_e >= 1] = (1 - (1 - p*(1 - s))^M) / (1 - (1 - p)^M).
    When alpha > 0, average multiplicity increases to m_eff = m_rows * topk / U,
    giving conservative estimate 1 - s^{m_eff}.
    """
    if m_rows < 1:
        raise ValueError("m_rows must be >= 1")
    if not (0.0 <= zero_rate <= 1.0):
        raise ValueError("zero_rate must be in [0, 1]")
    if zero_rate == 0.0:
        return 1.0
    if zero_rate == 1.0:
        return 0.0
    if alpha == 0.0:
        p = topk / n_experts
        num = 1.0 - (1.0 - p * (1.0 - zero_rate)) ** m_rows
        den = 1.0 - (1.0 - p) ** m_rows
        return num / den
    u = expected_unique_experts(n_experts, topk, m_rows, alpha=alpha)
    m_eff = (m_rows * topk) / u
    return 1.0 - (zero_rate ** m_eff)


def routed_bytes_gb(
    spec: ModelSpec,
    m_rows: int,
    *,
    alpha: float = 0.0,
    zero_rate: float = 0.0,
    cache_line_eff: float = 0.90,
    e8m0_savings_frac: float = 0.0,
) -> float:
    """Total routed expert bytes read across all MoE layers for M verification rows (decimal GB).

    Args:
      zero_rate: exact zero fraction for ReLU/squared_relu intermediate activations (Tier 0).
        Raises ValueError if > 0 on a non-zero-activation FFN (e.g., SwiGLU).
      cache_line_eff: fraction of skipped down_proj neuron bytes actually saved from DRAM
        (accounts for 64B cache-line rounding on 816B neuron rows; 816/(816+64) = 0.927).
      e8m0_savings_frac: fraction of E8M0 scale plane (1/17 of MXFP4 bytes) eliminated
        losslessly via entropy coding (e.g., 0.50 -> saves 2.94% of MXFP4 bytes).
    """
    if zero_rate > 0.0 and not spec.has_exact_zero_ffn:
        raise ValueError(f"{spec.name} does not have exact-zero activations; skipping would be lossy")
    if not (0.0 < cache_line_eff <= 1.0):
        raise ValueError("cache_line_eff must be in (0, 1]")
    if not (0.0 <= e8m0_savings_frac <= 1.0):
        raise ValueError("e8m0_savings_frac must be in [0, 1]")

    u = expected_unique_experts(spec.n_experts, spec.topk, m_rows, alpha=alpha)
    raw_exp_bytes = float(spec.expert_bytes)
    e8m0_scale_mult = 1.0 - (e8m0_savings_frac / 17.0)

    if zero_rate > 0.0:
        active_frac = down_proj_active_fraction(
            spec.n_experts, spec.topk, m_rows, zero_rate, alpha=alpha
        )
        skipped_raw = spec.down_proj_fraction * (1.0 - active_frac) * cache_line_eff
        # Include 1-bit/neuron exact active bitmask overhead (7168 bits = 896 B/expert).
        bitmask_bytes = math.ceil(spec.expert_inter / 8)
        eff_exp_bytes = raw_exp_bytes * e8m0_scale_mult * (1.0 - skipped_raw) + bitmask_bytes
    else:
        eff_exp_bytes = raw_exp_bytes * e8m0_scale_mult

    return spec.n_moe_layers * u * eff_exp_bytes / 1e9


def chain_tau(accept_prob: float, draft_k: int) -> float:
    """Expected emitted tokens (including anchor/bonus) for a linear chain of K drafts."""
    if draft_k < 0:
        raise ValueError("draft_k must be >= 0")
    if not (0.0 <= accept_prob <= 1.0):
        raise ValueError("accept_prob must be in [0, 1]")
    return sum(accept_prob ** i for i in range(draft_k + 1))


def calibrated_tree_tau(
    base_accept_prob: float,
    depth: int,
    branch_widths: Iterable[int],
    top2_capture_ratio: float = 0.35,
    topk_decay: float = 0.55,
) -> tuple[float, int]:
    """Conservative expected accepted tokens and total verify nodes M for a branching tree.

    Models a root anchor plus `depth` levels where level d has branching factor b_d >= 1
    relative to its parent (total nodes M = 1 + sum_{d=1..depth} prod_{j<=d} b_j).
    At each level d, capturing b_d distinct candidates instead of 1 recovers a decaying
    share of the remaining mismatch probability (1 - p1):
      p_eff(d) = p1 + (1 - p1) * top2_capture_ratio * sum_{r=0..b_d-2} topk_decay^r,
    capped at 0.99.

    NOTE: This is an analytical sensitivity model, NOT a substitute for real logit traces.
    Calibrated against arXiv:2609.24698 Table 1 (DeepSeek-V4-Flash ShareGPT/GSM8K/MBPP).
    """
    widths = list(branch_widths)
    if len(widths) != depth:
        raise ValueError("branch_widths length must equal depth")
    if not (0.0 <= base_accept_prob <= 1.0):
        raise ValueError("base_accept_prob must be in [0, 1]")
    nodes = 1
    frontier = 1
    survival = 1.0
    tau = 1.0
    for b in widths:
        if b < 1:
            raise ValueError("branch widths must be >= 1")
        frontier *= b
        nodes += frontier
        extra_gain = 0.0
        for r in range(b - 1):
            extra_gain += top2_capture_ratio * (topk_decay ** r)
        p_eff = min(0.99, base_accept_prob + (1.0 - base_accept_prob) * extra_gain)
        survival *= p_eff
        tau += survival
    return tau, nodes


def step_tok_per_s(tau: float, t_verify_ms: float, t_draft_ms: float = 0.0, t_extra_ms: float = 0.0) -> float:
    total_ms = t_verify_ms + t_draft_ms + t_extra_ms
    if total_ms <= 0.0:
        raise ValueError("total step time must be > 0")
    return tau / (total_ms / 1000.0)


def ldu_aa2_flash_round_ms(
    m_rows: int,
    *,
    codec: str = "df11",
    bw_gb_s: float = 636.0,
    alpha: float = 0.0,
    zero_rate: float = 0.0,
    cache_line_eff: float = 0.90,
    e8m0_savings_frac: float = 0.0,
) -> float:
    """Mistral 5 Flash target verify time anchored to LDU-AA2 M=4 timings on 636 GB/s.

    Anchors (M=4, zero_rate=0, e8m0_savings_frac=0, alpha=0, bw=636 GB/s):
      - 'bf16':     58.0 ms
      - 'bf12_csr': 46.3 ms
      - 'df11':     42.5 ms
    Scales non-routed component linearly by (636 / bw_gb_s) and replaces routed MXFP4
    time with the exact modeled bytes at m_rows, alpha, zero_rate, and e8m0_savings_frac.
    """
    anchors = {"bf16": 58.0, "bf12_csr": 46.3, "df11": 42.5}
    if codec not in anchors:
        raise ValueError(f"unknown codec: {codec}")
    base_m4_ms = anchors[codec]
    base_routed_m4_ms = routed_bytes_gb(MISTRAL5_FLASH, 4) / 636.0 * 1000.0
    non_routed_ms_636 = base_m4_ms - base_routed_m4_ms
    # Defensive sanity check: non-routed anchor time must stay positive.
    if non_routed_ms_636 <= 0.0:
        raise ValueError("routed M=4 exceeds LDU-AA2 anchor")
    new_routed_ms = (
        routed_bytes_gb(
            MISTRAL5_FLASH,
            m_rows,
            alpha=alpha,
            zero_rate=zero_rate,
            cache_line_eff=cache_line_eff,
            e8m0_savings_frac=e8m0_savings_frac,
        )
        / bw_gb_s
        * 1000.0
    )
    return non_routed_ms_636 * (636.0 / bw_gb_s) + new_routed_ms


def first_principles_round_ms(
    spec: ModelSpec,
    m_rows: int,
    *,
    bf16_bpw: float = 16.0,
    bw_gb_s: float = 636.0,
    alpha: float = 0.0,
    zero_rate: float = 0.0,
    cache_line_eff: float = 0.90,
    e8m0_savings_frac: float = 0.0,
    overhead_ms: float = 0.0,
) -> float:
    """Pure first-principles DRAM-floor verify time from params.json / prompt bytes."""
    if not (8.0 <= bf16_bpw <= 16.0):
        raise ValueError("bf16_bpw must be in [8, 16]")
    non_routed_gb = spec.non_routed_bf16_gb * (bf16_bpw / 16.0) + spec.non_routed_fixed_gb
    r_gb = routed_bytes_gb(
        spec,
        m_rows,
        alpha=alpha,
        zero_rate=zero_rate,
        cache_line_eff=cache_line_eff,
        e8m0_savings_frac=e8m0_savings_frac,
    )
    return (non_routed_gb + r_gb) / bw_gb_s * 1000.0 + overhead_ms


def flash_extra_mtp_pass_ms(
    *,
    bw_gb_s: float = 636.0,
    lm_head_shortlist_k: int = 8192,
    codec_bpw: float = 11.0,
    zero_rate: float = 0.0,
    launch_overhead_ms: float = 0.15,
) -> float:
    """Cost of 1 extra recursive MTP-3 layer rollout on Mistral 5 Flash (mtp_layers.0).

    Components (verified from NemoChonk consolidated.safetensors.index.json):
      - 1 MoE layer (top-10 of 512 MXFP4 experts at M=1 = 117.0 MB raw)
      - 1 DSA attention + shared expert + latent projections (~0.19 GB BF16, compressed by codec)
      - LM head (full 262,144 x 5632 BF16 = 2.953 GB vs Tier-1 Core-K shortlist)
    """
    routed_gb = (
        MISTRAL5_FLASH.topk
        * MISTRAL5_FLASH.expert_bytes
        * (1.0 - (0.5 * zero_rate * 0.90 if zero_rate > 0 else 0.0))
        / 1e9
    )
    dense_gb = 0.19 * (codec_bpw / 16.0)
    if lm_head_shortlist_k >= MISTRAL5_FLASH.vocab_size:
        head_gb = MISTRAL5_FLASH.lm_head_bf16_gb * (codec_bpw / 16.0)
    else:
        head_gb = (lm_head_shortlist_k * MISTRAL5_FLASH.hidden_dim * 2) / 1e9
    return (routed_gb + dense_gb + head_gb) / bw_gb_s * 1000.0 + launch_overhead_ms


def build_summary_report() -> str:
    lines: list[str] = []
    add = lines.append

    add("=== Parallel Draft & Lossless Compression Frontier Model ===")
    add(f"Flash expert bytes:    {MISTRAL5_FLASH.expert_bytes:,} B ({MISTRAL5_FLASH.expert_bytes/1e6:.3f} MB), down_proj row={MISTRAL5_FLASH.down_proj_row_bytes} B")
    add(f"DeepSeek expert bytes: {DEEPSEEK_V41_FLASH.expert_bytes:,} B ({DEEPSEEK_V41_FLASH.expert_bytes/1e6:.3f} MB)")
    add(f"MTP-3 baseline check:  a=0.784, K=3 -> tau(4)={chain_tau(0.784, 3):.4f}, P(all3)={0.784**3:.4f}")
    add(f"DeepSeek M=1 baseline: {first_principles_round_ms(DEEPSEEK_V41_FLASH, 1):.2f} ms -> {step_tok_per_s(1.0, first_principles_round_ms(DEEPSEEK_V41_FLASH, 1)):.2f} tok/s (3x={3*step_tok_per_s(1.0, first_principles_round_ms(DEEPSEEK_V41_FLASH, 1)):.1f}, 5x={5*step_tok_per_s(1.0, first_principles_round_ms(DEEPSEEK_V41_FLASH, 1)):.1f}, 10x={10*step_tok_per_s(1.0, first_principles_round_ms(DEEPSEEK_V41_FLASH, 1)):.1f})")

    add("\n--- 1. LDU-AA2 vs First-Principles Calibration Check (Mistral 5 Flash, M=4, 636 GB/s) ---")
    r_m4 = routed_bytes_gb(MISTRAL5_FLASH, 4)
    add(f"Routed M=4 (U_ind={expected_unique_experts(512, 10, 4):.2f}/512): {r_m4:.2f} GB = {r_m4/636*1000:.2f} ms @636 GB/s")
    for codec, bpw in [("bf16", 16.0), ("bf12_csr", 12.0), ("df11", 11.0)]:
        anc = ldu_aa2_flash_round_ms(4, codec=codec)
        fp636 = first_principles_round_ms(MISTRAL5_FLASH, 4, bf16_bpw=bpw, bw_gb_s=636.0)
        fp731 = first_principles_round_ms(MISTRAL5_FLASH, 4, bf16_bpw=bpw, bw_gb_s=730.8)
        add(f"  {codec:8s}: LDU-AA2 anchor={anc:5.2f} ms (non-routed={anc - r_m4/636*1000:5.2f} ms) | params.json 31.2GB @636={fp636:5.2f} ms | @730.8={fp731:5.2f} ms")

    add("\n--- 2. Exact Zero-Neuron Skipping Sensitivity (Flash squared_relu down_proj, Tier-0 Lossless) ---")
    add("zero_s | M=4 routed GB | DF11 M=4 ms | tok/s (tau=2.88) | tok/s (tau=3.40) | tok/s (tau=4.00)")
    for s in [0.0, 0.50, 0.70, 0.80, 0.85, 0.90, 0.92]:
        rg = routed_bytes_gb(MISTRAL5_FLASH, 4, zero_rate=s)
        t_df11 = ldu_aa2_flash_round_ms(4, codec="df11", zero_rate=s)
        add(
            f"  {s:4.2f} | {rg:13.2f} | {t_df11:11.2f} | {step_tok_per_s(2.88, t_df11):16.2f} | "
            f"{step_tok_per_s(3.40, t_df11):16.2f} | {step_tok_per_s(4.00, t_df11):16.2f}"
        )

    add("\n--- 3. First-Principles params.json Check (Flash M=4, 31.2 GB BF16, DF11 11 bpw + ReLU^2 skip) ---")
    for bw in [636.0, 730.8]:
        for s in [0.0, 0.85, 0.90]:
            t_fp = first_principles_round_ms(MISTRAL5_FLASH, 4, bf16_bpw=11.0, bw_gb_s=bw, zero_rate=s)
            add(f"  bw={bw:5.1f} GB/s, zero_s={s:.2f}: M=4={t_fp:5.2f} ms | tau=2.88 -> {step_tok_per_s(2.88, t_fp):5.1f} tok/s | tau=4.0 -> {step_tok_per_s(4.0, t_fp):5.1f} tok/s | tau=4.8 -> {step_tok_per_s(4.8, t_fp):5.1f} tok/s")

    add("\n--- 4. Mistral 5 Flash: E8M0 Lossless Entropy Coding Ceiling (1/17 of MXFP4) ---")
    for ef in [0.0, 0.30, 0.50, 0.80]:
        t = ldu_aa2_flash_round_ms(4, codec="df11", e8m0_savings_frac=ef)
        add(f"  E8M0 saved={ef*100:4.0f}% -> saved {42.5 - t:4.2f} ms on DF11 M=4 ({t:.2f} ms, tau=2.88 -> {step_tok_per_s(2.88, t):.2f} tok/s)")

    add("\n--- 5. Mistral 5 Flash: Extra MTP-3 Pass Latency (Full 262K LM Head vs Core-8192 Shortlist) ---")
    add(f"  Full LM head (BF16):       {flash_extra_mtp_pass_ms(lm_head_shortlist_k=262144, codec_bpw=16.0):.2f} ms/depth")
    add(f"  Full LM head (DF11):       {flash_extra_mtp_pass_ms(lm_head_shortlist_k=262144, codec_bpw=11.0):.2f} ms/depth")
    add(f"  Core-8192 shortlist (no z):{flash_extra_mtp_pass_ms(lm_head_shortlist_k=8192, codec_bpw=11.0, zero_rate=0.0):.2f} ms/depth")
    add(f"  Core-8192 + ReLU2 s=0.90:  {flash_extra_mtp_pass_ms(lm_head_shortlist_k=8192, codec_bpw=11.0, zero_rate=0.90):.2f} ms/depth")

    add("\n--- 6. Expert Union Explosion Audit (Why DDTree B=16..64 Hurts MoE Without Zero-Skip) ---")
    add("M  | Flash U_ind | Flash rGB | Flash DF11 ms | Flash DF11+s0.88 | DS U_ind | DS total GB | DS ms @636")
    for m in [1, 4, 6, 8, 9, 12, 16, 32, 64]:
        fu = expected_unique_experts(512, 10, m)
        fr = routed_bytes_gb(MISTRAL5_FLASH, m)
        ft = ldu_aa2_flash_round_ms(m, codec="df11")
        fts = ldu_aa2_flash_round_ms(m, codec="df11", zero_rate=0.88)
        du = expected_unique_experts(384, 6, m)
        dt = DEEPSEEK_V41_FLASH.non_routed_bf16_gb + DEEPSEEK_V41_FLASH.non_routed_fixed_gb + routed_bytes_gb(DEEPSEEK_V41_FLASH, m)
        add(f"{m:2d} | {fu:11.2f} | {fr:9.2f} | {ft:13.2f} | {fts:16.2f} | {du:8.2f} | {dt:11.2f} | {dt/636*1000:10.2f}")

    add("\n--- 7. Mistral 5 Flash Recipe Matrix (Unfamiliar Prose, 636 GB/s, LDU-AA2 DF11 Anchor) ---")
    flash_scenarios = [
        ("A. Native MTP-3 (DF11, no skip)", 4, 2.88, 0.0, 0.0, "df11", 0.0),
        ("B. Native MTP-3 (BF12+CSR, no skip)", 4, 2.88, 0.0, 0.0, "bf12_csr", 0.0),
        ("C. DF11 + ReLU2 skip s=0.85 (MTP-3, no extra draft)", 4, 2.88, 0.85, 0.0, "df11", 0.0),
        ("D. DF11 + ReLU2 skip s=0.90 (MTP-3, no extra draft)", 4, 2.88, 0.90, 0.0, "df11", 0.0),
        ("E. DF11 + no skip + 1x Core-8192 MTP tree M=6 (+15% tau)", 6, 2.88 * 1.15, 0.0, flash_extra_mtp_pass_ms(zero_rate=0.0), "df11", 0.0),
        ("F. DF11 + ReLU2 s=0.85 + 1x Core-8192 MTP tree M=6", 6, 2.88 * 1.15, 0.85, flash_extra_mtp_pass_ms(zero_rate=0.85), "df11", 0.0),
        ("G. DF11 + ReLU2 s=0.85 + parallel B=7 DSpine2 (tau=3.60, 2.0ms)", 8, 3.60, 0.85, 2.0, "df11", 0.0),
        ("H. DF11 + ReLU2 s=0.85 + 1x MTP roll M=5 (a=0.784, tau=3.26)", 5, chain_tau(0.784, 4), 0.85, flash_extra_mtp_pass_ms(zero_rate=0.85), "df11", 0.0),
        ("I. DF11 + ReLU2 s=0.90 + 1x MTP roll M=5 (a=0.784, tau=3.26)", 5, chain_tau(0.784, 4), 0.90, flash_extra_mtp_pass_ms(zero_rate=0.90), "df11", 0.0),
        ("J. BF12+CSR + ReLU2 s=0.85 + 1x MTP roll M=5 (tau=3.26)", 5, chain_tau(0.784, 4), 0.85, flash_extra_mtp_pass_ms(codec_bpw=12.0, zero_rate=0.85), "bf12_csr", 0.0),
        ("K. DF11 + ReLU2 s=0.88 + 2x MTP roll M=6 (tau=3.55)", 6, chain_tau(0.784, 5), 0.88, 2 * flash_extra_mtp_pass_ms(zero_rate=0.88), "df11", 0.0),
        ("L. DF11 + no skip + DSpine2-class B=7 (tau=4.02, 2.5ms)", 8, 4.018, 0.0, 2.5, "df11", 0.0),
        ("M. DF11 + ReLU2 s=0.85 + DSpine2-class B=7 (tau=4.02, 2.5ms)", 8, 4.018, 0.85, 2.5, "df11", 0.0),
        ("N. DF11 + ReLU2 s=0.90 + DSpine2-class B=7 (tau=4.02, 2.5ms)", 8, 4.018, 0.90, 2.5, "df11", 0.0),
        ("O. DF11 + ReLU2 s=0.85 + E8M0=50% + 1x MTP roll M=5", 5, chain_tau(0.784, 4), 0.85, flash_extra_mtp_pass_ms(zero_rate=0.85), "df11", 0.50),
        ("P. DF11 + no skip + MTP-3 + DDTree-style M=16 (tau=4.5)", 16, 4.5, 0.0, 1.0, "df11", 0.0),
        ("Q. DF11 + ReLU2 s=0.90 + DDTree-style M=16 (tau=4.5)", 16, 4.5, 0.90, 1.0, "df11", 0.0),
    ]
    for label, m, tau, s, td, codec, ef in flash_scenarios:
        tv = ldu_aa2_flash_round_ms(m, codec=codec, zero_rate=s, e8m0_savings_frac=ef)
        tps = step_tok_per_s(tau, tv, td)
        mark = " >=100!" if tps >= 100.0 else ""
        add(f"  {label:62s} | M={m:2d} | tau={tau:4.2f} | tv={tv:5.2f} | td={td:4.2f} | {tps:6.2f} tok/s{mark}")

    add("\n--- 8. DeepSeek V4.1 Flash 1214 Recipe Matrix (636 GB/s, Base AR = 33.43 tok/s, 3x=100.3, 5x=167.2) ---")
    ds_scenarios = [
        ("A. AR baseline (M=1, uncompressed)", 1, 1.0, 16.0, 0.0, 0.0, 0.0),
        ("B. DSpark B=5 M=6 (uncomp, tau=3.22 RAG&Chat, 4.1ms)", 6, 3.218, 16.0, 4.1, 0.0, 0.0),
        ("C. DSpark B=5 M=6 (DF11 70%BF16, tau=3.22, 4.1ms)", 6, 3.218, 11.0, 4.1, 0.0, 0.0),
        ("D. DSpine2 B=5 M=6 (DF11 70%BF16, tau=3.69, 4.5ms)", 6, 3.686, 11.0, 4.5, 0.0, 0.0),
        ("E. DSpine2 B=8 M=9 (uncomp, tau=4.13 RAG&Chat, 4.5ms)", 9, 4.125, 16.0, 4.5, 0.0, 0.0),
        ("F. DSpine2 B=8 M=9 (DF11 70%BF16, tau=4.13, 4.5ms)", 9, 4.125, 11.0, 4.5, 0.0, 0.0),
        ("G. DSpine2 B=8 M=9 (DF11 70%BF16, tau=4.42 Wtd, 4.5ms)", 9, 4.418, 11.0, 4.5, 0.0, 0.0),
        ("H. DSpine2 B=8 M=9 (BF12 70%BF16, tau=4.13, 4.5ms)", 9, 4.125, 12.0, 4.5, 0.0, 0.0),
        ("I. DSpine2 B=8 M=9 (no BF16 comp, tau=4.42, 4.5ms)", 9, 4.418, 16.0, 4.5, 0.0, 0.0),
        ("J. DSpine2 B=8 M=9 (DF11 + E8M0=50%, tau=4.13, 4.5ms)", 9, 4.125, 11.0, 4.5, 0.50, 0.0),
        ("K. Hypothetical B=8 M=9 full-accept (DF11, tau=9.0, 4.5ms)", 9, 9.00, 11.0, 4.5, 0.0, 0.0),
        ("L. Hypothetical B=8 M=9 alpha=0.5 (DF11, tau=5.5, 4.5ms)", 9, 5.50, 11.0, 4.5, 0.0, 0.50),
        ("M. Hypothetical B=12 M=13 full-accept (DF11, tau=13.0, 5.0ms)", 13, 13.0, 11.0, 5.0, 0.0, 0.0),
        ("N. Hypothetical tree M=16 tau=6.0 (DF11, 5.0ms)", 16, 6.00, 11.0, 5.0, 0.0, 0.0),
        ("O. Hypothetical B=8 M=9 full-accept (DF11, tau=9.0, 0ms draft)", 9, 9.00, 11.0, 0.0, 0.0, 0.0),
        ("P. DSpine2 B=8 M=9 (DF11, live V18 7.5ms draft, tau=4.13)", 9, 4.125, 11.0, 7.5, 0.0, 0.0),
    ]
    base_ds = step_tok_per_s(1.0, first_principles_round_ms(DEEPSEEK_V41_FLASH, 1))
    for label, m, tau, bpw, td, ef, alpha in ds_scenarios:
        tv = first_principles_round_ms(
            DEEPSEEK_V41_FLASH, m, bf16_bpw=bpw, e8m0_savings_frac=ef, alpha=alpha
        )
        tps = step_tok_per_s(tau, tv, td)
        mult = tps / base_ds
        add(f"  {label:62s} | tv={tv:6.2f} | td={td:3.1f} | {tps:6.2f} tok/s ({mult:4.2f}x)")

    add("\n--- 9. Required tau to Hit 3x (100.3 tok/s) and 5x (167.2 tok/s) on DeepSeek V4.1 Flash ---")
    for label, m, bpw, td, alpha in [
        ("M=6, uncomp, td=4.1ms", 6, 16.0, 4.1, 0.0),
        ("M=6, DF11(70%BF16), td=4.1ms", 6, 11.0, 4.1, 0.0),
        ("M=9, uncomp, td=4.5ms", 9, 16.0, 4.5, 0.0),
        ("M=9, DF11(70%BF16), td=4.5ms", 9, 11.0, 4.5, 0.0),
        ("M=9, DF11(70%BF16), td=4.5ms, alpha=0.3", 9, 11.0, 4.5, 0.3),
        ("M=16, DF11(70%BF16), td=5.0ms", 16, 11.0, 5.0, 0.0),
    ]:
        tv = first_principles_round_ms(DEEPSEEK_V41_FLASH, m, bf16_bpw=bpw, alpha=alpha)
        t_tot_s = (tv + td) / 1000.0
        tau_3x = (3.0 * base_ds) * t_tot_s
        tau_5x = (5.0 * base_ds) * t_tot_s
        tau_10x = (10.0 * base_ds) * t_tot_s
        f3 = "OK" if tau_3x <= m else "INFEASIBLE (>M)"
        f5 = "OK" if tau_5x <= m else "INFEASIBLE (>M)"
        f10 = "OK" if tau_10x <= m else "INFEASIBLE (>M)"
        add(f"  {label:42s} | tv+td={tv+td:6.2f} ms | 3x needs {tau_3x:5.2f} ({f3}) | 5x needs {tau_5x:5.2f} ({f5}) | 10x needs {tau_10x:5.2f} ({f10})")

    return "\n".join(lines)


if __name__ == "__main__":
    print(build_summary_report())
