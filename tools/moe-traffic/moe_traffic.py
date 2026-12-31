#!/usr/bin/env python3
"""HALO-19 standalone MoE routed-traffic analyzer, verify-yield model, and
go/no-go evaluator for HaloMesh Spellbreak (DeepSeek V4.1 Flash 1214) TP3.

Stdlib only. All geometry and byte counts are transcribed from the installed
release tree e8c43d42 (snapshot commit 1f4fec33) and from the prior study
models (a39/a43/a44) with their exact formulas reproduced and checked by
test_moe_traffic.py. No model files, GPU, network, or cluster access.

Sources (installed e8c43d42 unless noted):
  kernels/runtime/src/runtime_internal.hpp:30-92  geometry, kSpecBatchRows=576,
      kSpecMaxRows=513, kMoeInter=2304, kExperts=384, kTopK=6, kMtpExperts=128
  kernels/runtime/src/runtime_internal.hpp:205,1284  kDedupChunkRows=64,
      grouped_min=65, spec_max_active=3, spec_multi_k=2
  kernels/runtime/src/runtime_internal.hpp:553-570  draft_cap
  kernels/runtime/src/forward.cpp:1228-1375  do_ffn dispatch (grouped >=65,
      fused_dedup <=16, 64-row dedup tiles, persistent m=1)
  kernels/hip/linear.hip:2048-2464  dedup_rows / dedup_long / launch_dedup
  kernels/hip/linear.hip:1458-1879  grouped schedule / WMMA grouped_tile
  kernels/hip/router.hpp:8-62, kernels/runtime/src/runtime_ops.hip:48-53,1453-1496
      route_row / k_moe_route / softplus_dev
  kernels/hip/selection.hpp:86-100  expert_order (ascending expert ID)
  kernels/runtime/src/loader.cpp:424-674  TP3 sharding (expert w1/w3 rows,
      w2 columns, shared FP8, gate rowsany, head row32, etc.)
  control-plane/src/scheduler.rs:32-63,314-320,502-546  DRR/lead cap/verify hints
  a39 lab/rdma-wire-overlap-audit/rdma_traffic_audit.py  wire ledger
  a43 lab/decode-multistream-roofline-audit/decode_roofline_audit.py  bytes/ms
  a44 lab/a44-ep3-hybrid-decode-frontier/REPORT.md  union/skew tables
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

# ---------------------------------------------------------------------------
# Geometry and reference constants (all source-cited above)
# ---------------------------------------------------------------------------
HIDDEN = 5120
LAYERS = 40
EXPERTS = 384
TOPK = 6
MOE_INTER = 2304
SHARD_INTER = MOE_INTER // 3          # 768 per rank (TP3)
TP = 3
VOCAB = 129280
KV_DIM = 512
WINDOW = 128
MTP_EXPERTS = 128
MTP_TOPK = 3
SPEC_BATCH_ROWS = 576
SPEC_MAX_ROWS = 513                   # kSpecMaxDrafts + 1 (512 + 1)
DEDUP_CHUNK_ROWS = 64                 # kDedupChunkRows
GROUPED_MIN_DEFAULT = 65              # grouped_min
DEDUP_TEMPLATE_MAX = 64               # hm_moe_decode_dedup validates m <= 64

# One local expert shard per rank: 3 matrices x 5120 x 768 coefficients.
EXPERT_COEFFS = 3 * HIDDEN * SHARD_INTER            # 11,796,480
EXPERT_LOGICAL_BYTES = EXPERT_COEFFS * 17 // 32     # 6,266,880 (MXFP4 + 1 B/32 scales)
EXPERT_U2_BYTES = EXPERT_COEFFS * 65 // 128 + 168   # 5,990,568 (4-bit packed scales + 168 B
#   zero-exception header/pages/records per rank shard; a44 lines 18, 44: 17,971,704 / 3)

# a43 reference rates
BW_GBS = 243.6                       # measured single-rank streaming (a29/a43)
TFLOPS = 50.54                       # BF16 reference (a43)
# a39 wire proxies
RXE_LAT_US = 8.07
RXE_GBS = 51.22 / 16.0               # 3.20125 GB/s per direction
HW_LAT_US = 8.0
HW_GBS = 11.0
STRIPE_MIN = 262144                  # HM_RDMA_STRIPE_MIN_BYTES
WIRE_CUTOFF = 65536                  # bf16_mode threshold (runtime_internal.hpp:112-116)
SPIN_LIMIT = 65536                   # collectives.cpp gpu_sync_finish spin bound
PICKS_INLINE = 16                    # greedy pick group size

# a43 launch counts per rank (on/off) and per-M launch ranges
LAUNCHES_ON = {1: 684, 2: 804, 4: 804, 6: 804, 8: 804, 9: 804, 16: 804,
               24: 1005, 32: 1005, 40: 1005, 48: 1005, 56: 1005, 64: 1005, 72: 1005}
LAUNCHES_OFF = {1: 963, 2: 1123, 4: 1123, 6: 1123, 8: 1123, 9: 1203, 16: 1203,
                24: 1203, 32: 1203, 40: 1203, 48: 1203, 56: 1203, 64: 1125, 72: 1085}


def split32(n: int, rank: int) -> int:
    """a39 split32: split n in 32-element units across 3 ranks."""
    units = n // 32
    return (units // 3 + (rank < units % 3)) * 32


def groups(rank: int) -> int:
    """a43 groups(): 40 layers split 2/3 attention groups by layer % 3."""
    return sum(2 if l % 3 == rank else 3 for l in range(LAYERS))


def fp8(n: int) -> int:
    """FP8 E4M3 data plus one UE8M0 byte per 32x32 tile (a43 fp8())."""
    return n + n // 1024


def matrices(rank: int, end: int = 1024) -> dict[str, int]:
    """Per-rank fixed logical bytes per step (a43 matrices(), excluding routed)."""
    qkv = LAYERS * (1280 + 512) * HIDDEN + groups(rank) * 4096 * 1280
    out = groups(rank) * 1024 * (4096 + HIDDEN)
    hc = 80 * 24 * 4 * HIDDEN
    router = LAYERS * EXPERTS * HIDDEN
    shared = LAYERS * EXPERT_COEFFS
    eng = 2 * 25600 * 2048
    head = split32(VOCAB, rank) * HIDDEN
    queries = 5 if end == 1024 else 8
    iq = queries * 4096 * 1280
    ib = queries * 32 * HIDDEN + 4 * 128 * 512 + 7 * 512 * HIDDEN
    return {
        "QKV": fp8(qkv), "O": fp8(out), "HC": 4 * hc, "gate": 2 * router,
        "shared": fp8(shared), "Engram": fp8(eng),
        "index+compress": fp8(iq) + 2 * ib, "head": 2 * head,
    }


def fixed_bytes(rank: int, end: int = 1024) -> int:
    return sum(matrices(rank, end).values())


def embed_engram_row_bytes(rank: int) -> int:
    return 2 * split32(HIDDEN, rank) + 16 * 272


def kv_index_bytes(m: int, end: int, rank: int, distributed: bool = True):
    """a43 kv(): (window+latent bytes, index bytes) for m rows at context end."""
    half, full = end // 2, end
    window = m * LAYERS * WINDOW * 528
    latent = m * 38 * 512 * 288
    owned = split32(m, rank) if distributed and end >= 65536 and m >= 3 else m
    keys = owned * (3 * half * (half > 512) + full) + 4 * m * min(full, 16384)
    return window + latent, 68 * keys


# ---------------------------------------------------------------------------
# Routing-union models
# ---------------------------------------------------------------------------
def union_iid(m: int, experts: int = EXPERTS, topk: int = TOPK) -> float:
    """Independent uniform top-k subset per row: E[U] = N(1-(1-k/N)^M)."""
    return experts * (1.0 - (1.0 - topk / experts) ** m)


def union_pools(m: int, pools: Sequence[tuple[int, int]] = ((32, 4), (352, 2))) -> float:
    """a43 hot stress: per row 4 distinct of 32 plus 2 distinct of 352."""
    return sum(n * (1.0 - (1.0 - k / n) ** m) for n, k in pools)


def union_sticky(m: int, slots: int, repeat: float, experts: int = EXPERTS,
                 topk: int = TOPK) -> float:
    """a44 line 55: each owner repeats its whole set with prob r, else redraws."""
    if m < slots or slots <= 0:
        raise ValueError((m, slots))
    q = 1.0 - topk / experts
    return experts * (1.0 - q ** slots * (1.0 - (1.0 - repeat) * topk / experts) ** (m - slots))


class ZipfUnion:
    """Exact Plackett-Luce Zipf prior (a44 lines 28, 55): each row draws top-6
    by independent exponential clocks with rates (id+1)^-z. Inclusion
    probabilities are computed once by quadrature over the exponential race;
    E[U(M)] = sum_i (1-(1-p_i)^M)."""

    def __init__(self, z: float, experts: int = EXPERTS, topk: int = TOPK,
                 nodes: int = 3000):
        self.z = z
        self.experts = experts
        self.topk = topk
        w = [(i + 1) ** (-z) for i in range(experts)]
        wmin = w[-1]
        r = [x / wmin for x in w]
        p = [0.0] * experts
        h = 1.0 / nodes
        k = topk
        for s in range(1, nodes + 1):
            v = s * h
            wgt = (1.0 / 3 if s == nodes else (4.0 / 3 if s % 2 else 2.0 / 3)) * h
            lv = math.log(v)
            q = [-math.expm1(ri * lv) for ri in r]
            dp = [1.0] + [0.0] * k
            for qj in q:
                if qj <= 0.0:
                    continue
                if qj >= 1.0:
                    for d in range(k, 0, -1):
                        dp[d] = dp[d - 1]
                    dp[0] = 0.0
                    continue
                for d in range(k, 0, -1):
                    dp[d] = dp[d] * (1.0 - qj) + dp[d - 1] * qj
                dp[0] *= (1.0 - qj)
            for i in range(experts):
                qi = q[i]
                if qi < 0.5:
                    o = 1.0 - qi
                    e = dp[0] / o
                    P = e
                    for d in range(1, k):
                        e = (dp[d] - qi * e) / o
                        P += e
                else:
                    e = dp[k] / qi if qi > 0 else 0.0
                    P = e
                    for d in range(k - 1, 0, -1):
                        e = (dp[d] - (1.0 - qi) * e) / qi
                        P += e
                p[i] += wgt * r[i] * math.exp((r[i] - 1.0) * lv) * P
        self.inclusion = p

    def __call__(self, m: int) -> float:
        return sum(1.0 - (1.0 - pi) ** m for pi in self.inclusion)


# a44 published Maya marginal-histogram prior (pinned in a44; values copied from
# REPORT.md line 113) for M in {1,4,8,16,32,40,64}; interpolated/extrapolated.
MAYA_TABLE = {1: 6.000, 4: 22.601, 8: 42.124, 16: 74.700, 32: 123.390,
              40: 142.370, 64: 185.676}


def union_maya_table(m: int) -> float:
    """Piecewise-linear interpolation of a44's Maya U(M) table for 1..64;
    log-saturation extrapolation beyond 64 (explicitly labeled interpolated)."""
    if m <= 1:
        return 6.0
    if m in MAYA_TABLE:
        return MAYA_TABLE[m]
    if m < 64:
        lo = max(k for k in MAYA_TABLE if k < m)
        hi = min(k for k in MAYA_TABLE if k > m)
        t = (m - lo) / (hi - lo)
        return MAYA_TABLE[lo] + t * (MAYA_TABLE[hi] - MAYA_TABLE[lo])
    # survival fraction (1-U/384) decays exponentially from M=40..64
    s40, s64 = 1.0 - MAYA_TABLE[40] / EXPERTS, 1.0 - MAYA_TABLE[64] / EXPERTS
    rate = -math.log(s64 / s40) / 24.0
    return EXPERTS * (1.0 - s40 * math.exp(-rate * (m - 40)))


class TableUnion:
    """Lookup/interpolated union prior from explicit (M, U) points."""

    def __init__(self, points: dict[int, float]):
        self.points = dict(sorted(points.items()))

    def __call__(self, m: int) -> float:
        pts = self.points
        if m <= next(iter(pts)):
            return float(pts[next(iter(pts))])
        keys = list(pts)
        if m >= keys[-1]:
            return float(pts[keys[-1]])
        for a, b in zip(keys, keys[1:]):
            if a <= m <= b:
                t = (m - a) / (b - a)
                return pts[a] + t * (pts[b] - pts[a])
        raise ValueError(m)


# ---------------------------------------------------------------------------
# Traffic model
# ---------------------------------------------------------------------------
@dataclass
class Work:
    rank: int
    m: int
    end: int
    union: float
    expert_bytes: int = EXPERT_LOGICAL_BYTES
    fixed: int = 0
    routed: int = 0
    embed_engram: int = 0
    kv: int = 0
    index: int = 0
    activation_reread: int = 0

    @property
    def total(self) -> int:
        return (self.fixed + self.routed + self.embed_engram + self.kv +
                self.index + self.activation_reread)


def step_work(m: int, rank: int, end: int, union: float,
              expert_bytes: int = EXPERT_LOGICAL_BYTES,
              activation_reread: bool = False) -> Work:
    """Per-rank logical bytes per step (a43 work() + optional dedup activation
    re-reads across column CTAs; see REPORT for the derivation)."""
    fixed = fixed_bytes(rank, end)
    routed = int(round(LAYERS * union * expert_bytes))
    embed_engram = m * embed_engram_row_bytes(rank)
    kv, index = kv_index_bytes(m, end, rank, distributed=True)
    reread = 0
    if activation_reread:
        # dedup_project CTAs per layer:
        #  W13: 768/32 = 24 CTAs each read jobs x 160 blocks x 68 B
        #  W2 : 5120/32 = 160 CTAs each read jobs x 24 blocks x 68 B
        # jobs = 6*M routed + M shared (shared handled once for all rows).
        jobs = m * TOPK
        reread = (24 * jobs * (HIDDEN // 32) * 68 + 160 * jobs * (SHARD_INTER // 32) * 68
                  + m * (HIDDEN // 32) * 68 + m * (SHARD_INTER // 32) * 68) * LAYERS
    return Work(rank, m, end, union, expert_bytes, fixed, routed, embed_engram,
                kv, index, reread)


def max_work(m: int, end: int, union: float, expert_bytes: int = EXPERT_LOGICAL_BYTES,
             activation_reread: bool = False) -> Work:
    return max((step_work(m, r, end, union, expert_bytes, activation_reread)
                for r in range(TP)), key=lambda w: w.total)


# ---------------------------------------------------------------------------
# RDMA wire ledger (a39 rdma_traffic_audit.py decode() re-implemented)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Call:
    kind: str
    phases: tuple = ()
    stream: int = 0
    event: int = 0
    spins: int = 0
    ar: bool = False


EDGES = ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1))


def split3(n: int) -> tuple[int, int, int]:
    return tuple(n // 3 + (r < n % 3) for r in range(3))


def gather(kind: str, sizes: Sequence[int], **waits) -> Call:
    return Call(kind, (tuple(sizes[i] for i, _ in EDGES),), **waits)


def reduce_call(kind: str, n: int, mode: str = "F", pipe: bool = False) -> Call:
    if n <= 0 or n % 32 or mode not in ("B", "F", "P"):
        raise ValueError((n, mode))
    wire = n * (2 if mode == "B" else 4)
    if wire < WIRE_CUTOFF:
        phases = ((wire,) * 6,)
    else:
        shards = tuple(64 * x for x in split3(wire // 64))
        d = 2 if mode == "F" else 1
        phases = (tuple(shards[j] for _, j in EDGES),
                  tuple(shards[i] // d for i, _ in EDGES))
    return Call(kind, phases, int(not pipe and n > SPIN_LIMIT),
                spins=int(not pipe and n <= SPIN_LIMIT), ar=True)


def control_calls(rows: int, slots: int, verify: bool) -> list[Call]:
    out = [gather("command", (12,) * 3)]
    # runtime_internal.hpp kPlanHeaderWords/kPlanSlotWords: a39 control() uses
    # 4*(18 + 27*S + (7+verify)*M) bytes.
    size = 4 * (18 + 27 * slots + (7 + int(verify)) * rows)
    out.append(gather("plan", (size, 8, 8)))
    return out


def embedding_call(rows: int) -> Call:
    return reduce_call("embed", rows * HIDDEN, "B")


def index_calls(layer: int, rows: int, end: int) -> list[Call]:
    if layer not in (2, 8, 14, 20):
        return []
    if rows < 3:
        return []
    if end // (1 if layer == 20 else 2) < 32768:
        return []
    stride = 4 * (1 + 512 + (2048 if layer == 20 else 0))
    owners = split3(rows)
    # a39 index(): CAP = LANE * kQLora * 2 = 4096*1280*2; cap = CAP//stride//3.
    cap = (4096 * 1280 * 2) // stride // 3
    out = []
    for offset in range(0, owners[0], cap):
        sizes = tuple(max(4, min(cap, x - offset) * stride) for x in owners)
        out.append(gather("index", sizes, stream=2))
    return out


def layer_calls(layer: int, rows: int, end: int) -> list[Call]:
    out: list[Call] = []
    if layer in (1, 14):
        tile = 256
        for off in range(0, rows, tile):
            out.append(reduce_call("engram", min(rows - off, tile) * 25600, "F"))
    out.extend(index_calls(layer, rows, end))
    out.append(reduce_call("attention", rows * HIDDEN, "B"))
    out.append(reduce_call("ffn", rows * HIDDEN, "F"))
    return out


def save_calls(rows: int) -> list[Call]:
    rows = min(WINDOW, rows)
    return [reduce_call("save_aux", rows * HIDDEN, "F"),
            reduce_call("save_swa", rows * 3 * KV_DIM, "F")]


def decode_wire_calls(slots: int, m: int, end: int = 1024) -> list[Call]:
    """a39 decode() generalized to any slot count and verify row count."""
    if not (1 <= slots <= m):
        raise ValueError((slots, m))
    calls: list[Call] = []
    calls.extend(control_calls(m, slots, m > slots))
    calls.append(embedding_call(m))
    for layer in range(LAYERS):
        calls.extend(layer_calls(layer, m, end))
    calls.append(Call("check", spins=1))
    for start in range(0, m, PICKS_INLINE):
        calls.append(gather("pick", (6 * min(PICKS_INLINE, m - start),) * 3,
                            spins=int(start == 0)))
    for i in range(slots):
        calls.extend(save_calls(m // slots + (i < m % slots)))
    calls.append(Call("finish", spins=1))
    return calls


def wire_stats(calls: Iterable[Call]) -> dict:
    calls = list(calls)
    phases = [p for c in calls for p in c.phases]
    wide = sum(6 * (min(p) >= STRIPE_MIN) if c.ar else sum(x >= STRIPE_MIN for x in p)
               for c in calls for p in c.phases)
    edges = [sum(p[i] for p in phases) for i in range(6)]
    messages = len(phases) * 6
    peak = sum(max(p) for p in phases)
    out = dict(calls=sum(bool(c.phases) for c in calls),
               ar=sum(c.ar for c in calls), phases=len(phases),
               messages=messages, wr2=messages + wide, wr4=messages + 3 * wide,
               payload=sum(edges), peak=peak,
               stream=sum(c.stream for c in calls),
               event=sum(c.event for c in calls),
               spin=sum(c.spins for c in calls))
    for name, us, gb in (("rxe", RXE_LAT_US, RXE_GBS), ("hw8", HW_LAT_US, HW_GBS)):
        out[name + "_ms"] = len(phases) * us / 1000.0 + peak / (gb * 1e6)
    return out


# ---------------------------------------------------------------------------
# DSpine2 proposal + saves (a43 draft_cost / cycle save formulas)
# ---------------------------------------------------------------------------
def dspine2_proposal_ms(slots: int, k: int, bw: float = BW_GBS) -> dict:
    """a43 draft_cost('D', S, K, rank): GPU read-time of one learned group.
    Returns trunk/rest/context bytes and max-rank ms; no wire (added by caller)."""
    if not (1 <= k <= 8):
        raise ValueError(k)
    rows = 8 * slots
    trunks, rests, ctxs = [], [], []
    for r in range(TP):
        h = split32(HIDDEN, r)
        t = split32(512, r)
        double = split32(2 * HIDDEN, r)
        head = split32(VOCAB, r) * HIDDEN
        att = 3 * (1280 + 512) * HIDDEN + 8 * (4096 * 1280 + 1024 * (4096 + HIDDEN))
        shared = 3 * EXPERT_COEFFS
        hc = 6 * 24 * 4 * HIDDEN
        gates = 3 * 128 * HIDDEN
        unique = MTP_EXPERTS * (1.0 - (1.0 - 3.0 / MTP_EXPERTS) ** rows)
        routed = 3 * unique * EXPERT_LOGICAL_BYTES
        trunk = fp8(att + shared) + 4 * hc + 2 * gates + routed
        entry = (HIDDEN + 7 * 512) * double + 7 * HIDDEN * t
        bridge = 2 * (4 * HIDDEN * t + 3 * 512 * h + split32(8192, r) * HIDDEN)
        hoist = 2 * h * HIDDEN if k > 1 else 0
        tail = (k - 1) * (HIDDEN * h + slots * (2 * h + HIDDEN * 1024 / 3))
        other = 2 * (entry + bridge + hoist + head + tail) + 2 * rows * h
        context = 3 * slots * 904 * 1024
        trunks.append(trunk)
        rests.append(other)
        ctxs.append(context)
    total = max(trunks[r] + rests[r] + ctxs[r] for r in range(TP))
    return {"trunk_bytes": max(trunks), "rest_bytes": max(rests),
            "context_bytes": max(ctxs), "gpu_ms": total / (bw * 1e6)}


def dspine2_save_ms(slots: int, alpha: float, bw: float = BW_GBS) -> float:
    """a43 cycle(): predecessor save per committed run (two reductions per run)."""
    saves = []
    for r in range(TP):
        saves.append(6 * HIDDEN * split32(1024, r) + 3 * 512 * split32(HIDDEN, r))
    return max(2 * slots * max(saves) / (bw * 1e6),
               2 * slots * alpha * max(saves) / (TFLOPS * 1e9))


# ---------------------------------------------------------------------------
# Yield / acceptance model
# ---------------------------------------------------------------------------
def commits_distribution(survival: Sequence[float]) -> dict[int, float]:
    """Chain of len(survival) drafts; survival[j] = P(accept draft j+1 |
    drafts 1..j accepted). Returns {committed tokens a: probability}, a in 1..k+1."""
    k = len(survival)
    dist: dict[int, float] = {}
    prefix = 1.0
    for j, s in enumerate(survival):
        if not (0.0 <= s <= 1.0):
            raise ValueError(s)
        dist[j + 1] = prefix * (1.0 - s)
        prefix *= s
    dist[k + 1] = prefix
    return dist


def expected_commits(survival: Sequence[float]) -> float:
    prefix, total = 1.0, 1.0
    for s in survival:
        prefix *= s
        total += prefix
    return total


def constant_survival(k: int, p: float) -> list[float]:
    return [p] * k


def decaying_survival(k: int, p1: float, decay: float) -> list[float]:
    return [max(0.0, min(1.0, p1 * (decay ** j))) for j in range(k)]


# Draft-source profiles at S4/S8 (lossless Tier-1 proposals; caps from
# runtime_internal.hpp:553-570 and ffi.rs external seeding summarized in
# HALO-13 R/E2: max3 arm suffix cap 16 at S4/S8, learned 0 above 3 active;
# max8 arm learned <=4, suffix <=32 concurrent).
def source_profiles(slots: int) -> dict[str, list[dict]]:
    """Return named lossless proposal profiles with survival vectors and caps."""
    learned_cap_current = 0 if slots > 3 else 4   # max3 arm draft_cap active>3 -> 0
    learned_cap_max8 = 4 if slots > 3 else 8      # multi_k=4 (launcher) at S4/S8
    suffix_cap_max3 = 16 if slots > 3 else 512
    suffix_cap_max8 = 32 if slots > 3 else 512
    profiles: dict[str, list[dict]] = {}
    profiles["OFF"] = [dict(name="OFF", k=0, survival=[], cap=0)]
    learned = []
    for p, decay in ((0.55, 1.0), (0.75, 1.0), (0.93, 1.0), (0.75, 0.9)):
        k = min(8, learned_cap_max8)
        learned.append(dict(name=f"learned_dspine2 p={p} decay={decay} k<={k}",
                            k=k, survival=decaying_survival(k, p, decay),
                            cap=learned_cap_max8, cap_current=learned_cap_current))
    profiles["LEARNED_DSPINE2"] = learned
    suffix = []
    for L in (4, 8, 16, 32):
        for p in (0.90, 0.97, 1.0):
            k = min(L, suffix_cap_max3)
            suffix.append(dict(name=f"SUFFIX L={L} p={p} max3", k=k,
                               survival=constant_survival(k, p), cap=suffix_cap_max3))
            if suffix_cap_max8 != suffix_cap_max3:
                k8 = min(L, suffix_cap_max8)
                suffix.append(dict(name=f"SUFFIX L={L} p={p} max8", k=k8,
                                   survival=constant_survival(k8, p), cap=suffix_cap_max8))
    profiles["SUFFIX"] = suffix
    template = []
    for L in (4, 8, 16):
        for p in (0.85, 0.95):
            k = min(L, suffix_cap_max3)
            template.append(dict(name=f"TEMPLATE L={L} p={p} max3", k=k,
                                 survival=constant_survival(k, p), cap=suffix_cap_max3))
    profiles["TEMPLATE"] = template
    pool = []
    for L in (8, 16, 32):
        for p in (0.85, 0.95):
            k = min(L, suffix_cap_max3)
            pool.append(dict(name=f"POOL L={L} p={p} max3", k=k,
                             survival=constant_survival(k, p), cap=suffix_cap_max3))
    profiles["POOL"] = pool
    return profiles


# ---------------------------------------------------------------------------
# Step time model and rate/rolling evaluation
# ---------------------------------------------------------------------------
@dataclass
class StepModel:
    slots: int
    k: int
    end: int = 1024
    union_fn: Callable[[int], float] = union_iid
    survival: Sequence[float] = ()
    expert_bytes: int = EXPERT_LOGICAL_BYTES
    activation_reread: bool = False
    wire_mode: str = "rxe"          # "rxe" | "hw8" | "none"
    overlap_wire: bool = False
    include_draft: bool = False
    include_saves: bool = True
    launch_us: float = 0.0
    draft_wire_mode: str = "rxe"
    draft_wire_overlap: bool = False

    @property
    def m(self) -> int:
        return self.slots * (1 + self.k)

    def evaluate(self) -> dict:
        m, S, k = self.m, self.slots, self.k
        if m > SPEC_BATCH_ROWS:
            raise ValueError(f"M={m} exceeds kSpecBatchRows={SPEC_BATCH_ROWS}")
        U = self.union_fn(m)
        work = max_work(m, self.end, U, self.expert_bytes, self.activation_reread)
        mem_ms = work.total / (BW_GBS * 1e6)
        dist = commits_distribution(self.survival) if self.survival else {1: 1.0}
        e_a = sum(a * p for a, p in dist.items())
        # wire for target step (verify=True when m > S)
        wstats = wire_stats(decode_wire_calls(S, m, self.end))
        wire_ms = 0.0 if self.wire_mode == "none" else wstats[self.wire_mode + "_ms"]
        target_ms = mem_ms + (0.0 if self.overlap_wire else wire_ms)
        target_overlap_ms = max(mem_ms, wire_ms)
        draft_ms = 0.0
        draft_wire_ms = 0.0
        if self.include_draft and k > 0:
            d = dspine2_proposal_ms(S, min(k, 8))
            draft_ms = d["gpu_ms"]
            if self.draft_wire_mode != "none":
                # a43 draft() ledger is fixed per S,K; approximate with a39-style
                # reductions for S slots and depth min(k,8) using a43 table shape.
                draft_wire_ms = draft_wire_for(S, min(k, 8))[self.draft_wire_mode + "_ms"]
        save_ms = dspine2_save_ms(S, e_a) if self.include_saves else 0.0
        launches = LAUNCHES_ON.get(m) if self.launch_us else 0
        launch_ms = (launches or 0) * self.launch_us / 1000.0
        draft_total = draft_ms + (0.0 if self.draft_wire_overlap else draft_wire_ms)
        total_ms = target_ms + draft_total + save_ms + launch_ms
        total_overlap_ms = target_overlap_ms + max(draft_ms, draft_wire_ms) + save_ms + launch_ms
        rate = 1000.0 * e_a / total_ms
        rate_overlap = 1000.0 * e_a / total_overlap_ms
        n_steps = rolling_min_steps(total_ms)
        fail = rolling_failure_prob(total_ms, dist, 400)
        return dict(
            slots=S, k=k, m=m, U=U, work_bytes=work.total,
            fixed_bytes=work.fixed, routed_bytes=work.routed,
            kv_index_bytes=work.kv + work.index,
            activation_reread_bytes=work.activation_reread,
            mem_ms=mem_ms, wire_ms=wire_ms, target_ms=target_ms,
            draft_ms=draft_ms, draft_wire_ms=draft_wire_ms, save_ms=save_ms,
            launch_ms=launch_ms, total_ms=total_ms,
            total_overlap_ms=total_overlap_ms,
            expected_commits=e_a, commits_dist=dist,
            yield_per_row=e_a / (1 + k),
            rate_tok_s=rate, rate_overlap_tok_s=rate_overlap,
            aggregate_tok_s=rate * S,
            rolling_min_steps=n_steps,
            rolling_mean_tokens=e_a * n_steps,
            rolling_fail_prob=fail,
            passes_40_mean=rate >= 40.0,
            passes_400_rolling=(fail < 1e-3),
            wire_stats=wstats,
        )


def draft_wire_for(slots: int, k: int) -> dict:
    """Approximate a43 proposal-group wire for DSpine2 at S slots, K<=8:
    uses a39 draft() shapes scaled by slots/8 (a43 table gives exact values at
    S=1,2,4,8; this helper reproduces them from the a39 call shapes)."""
    b = slots
    calls: list[Call] = [reduce_call("draft_embed", 8 * b * HIDDEN, "B"),
                         reduce_call("entry", b * (HIDDEN + 7 * 512), "F"),
                         reduce_call("context", 7 * b * HIDDEN, "F")]
    for stage in range(3):
        calls.append(reduce_call("draft_attention", 8 * b * HIDDEN, "F"))
        if stage:
            calls.append(reduce_call("read", 7 * b * HIDDEN, "F"))
            calls.append(gather("top16", (7 * b * 16 * 8,) * 3, spins=1))
            calls.append(reduce_call("qkv", 3 * 8 * b * 512, "F"))
            calls.append(reduce_call("write", 7 * b * HIDDEN, "F"))
        calls.append(reduce_call("draft_ffn", 8 * b * HIDDEN, "F"))
    calls.append(gather("top1024", (8 * b * 1024 * 8,) * 3, spins=1))
    for j in range(k):
        if j:
            calls.append(reduce_call("down", b * HIDDEN, "F"))
            calls.append(reduce_call("scores", b * 1024, "P"))
        calls.append(gather("agree", (72,) * 3))
    return wire_stats(calls)


# ---------------------------------------------------------------------------
# Rolling 10 s window (exact for constant step period T ms)
# ---------------------------------------------------------------------------
def rolling_min_steps(step_ms: float, window_s: float = 10.0) -> int:
    """Minimum number of step boundaries inside any half-open window of
    window_s seconds when commits occur every step_ms: floor(10000/step_ms)."""
    if step_ms <= 0:
        raise ValueError(step_ms)
    return int(math.floor(window_s * 1000.0 / step_ms + 1e-12))


def rolling_failure_prob(step_ms: float, dist: dict[int, float], target: int = 400,
                         window_s: float = 10.0, cap: int | None = None) -> float:
    """P(sum of commits in the worst N-step window < target), N =
    floor(10000/step_ms), for i.i.d. per-step commits with distribution dist.
    Exact dynamic programming on the sum, truncated at target."""
    n = rolling_min_steps(step_ms, window_s)
    if n <= 0:
        return 1.0
    if cap is None:
        cap = target
    # DP over steps: dp[s] = P(sum == s) for s < target; dp[target] = P(sum >= target)
    dp = [0.0] * (cap + 1)
    dp[0] = 1.0
    for _ in range(n):
        ndp = [0.0] * (cap + 1)
        for s, ps in enumerate(dp):
            if ps == 0.0:
                continue
            for a, pa in dist.items():
                ns = min(cap, s + a)
                ndp[ns] += ps * pa
        dp = ndp
    return max(0.0, 1.0 - dp[cap])


def deterministic_rolling_tokens(step_ms: float, commits_per_step: int,
                                 window_s: float = 10.0) -> int:
    return commits_per_step * rolling_min_steps(step_ms, window_s)


# ---------------------------------------------------------------------------
# Go/no-go thresholds and sweeps
# ---------------------------------------------------------------------------
REGIMES: dict[str, Callable[[int], float]] = {
    "iid_uniform": union_iid,
    "hot_4of32_2of352": union_pools,
    "sticky_r0.5303_S8": lambda m: union_sticky(m, 8, 0.5303),
    "zipf_z1": ZipfUnion(1.0),
    "maya_a44_table": union_maya_table,
}


def best_k_for_regime(slots: int, p: float | None, union_fn: Callable[[int], float],
                      k_max: int = 71, end: int = 1024,
                      expert_bytes: int = EXPERT_LOGICAL_BYTES,
                      include_draft: bool = False, wire_mode: str = "rxe",
                      overlap_wire: bool = False, activation_reread: bool = False,
                      survival_fn: Callable[[int], Sequence[float]] | None = None
                      ) -> dict:
    """Best per-stream rate over k=0..k_max (M=S(1+k) <= 576)."""
    best = None
    rows = []
    for k in range(0, k_max + 1):
        if slots * (1 + k) > SPEC_BATCH_ROWS:
            break
        surv = (survival_fn(k) if survival_fn else
                (constant_survival(k, p) if p is not None else []))
        sm = StepModel(slots=slots, k=k, end=end, union_fn=union_fn,
                       survival=surv, expert_bytes=expert_bytes,
                       activation_reread=activation_reread, wire_mode=wire_mode,
                       overlap_wire=overlap_wire, include_draft=include_draft)
        r = sm.evaluate()
        rows.append(r)
        if best is None or r["rate_tok_s"] > best["rate_tok_s"]:
            best = r
    assert best is not None
    best = dict(best)
    best["all"] = rows
    return best


def required_union(slots: int, k: int, p: float, target_rate: float = 40.0,
                   end: int = 1024, expert_bytes: int = EXPERT_LOGICAL_BYTES,
                   wire_mode: str = "rxe", overlap_wire: bool = False,
                   include_draft: bool = False, include_saves: bool = True,
                   launch_us: float = 0.0, activation_reread: bool = False) -> float:
    """U(M) at which a regime reaches target_rate tok/s/stream (mean)."""
    m = slots * (1 + k)
    surv = constant_survival(k, p)
    e_a = expected_commits(surv)
    budget_ms = 1000.0 * e_a / target_rate
    # non-routed part (at U=0) including wire/draft/save/launch
    base = StepModel(slots=slots, k=k, end=end, union_fn=lambda _m: 0.0,
                     survival=surv, expert_bytes=expert_bytes,
                     activation_reread=activation_reread, wire_mode=wire_mode,
                     overlap_wire=overlap_wire, include_draft=include_draft,
                     include_saves=include_saves, launch_us=launch_us).evaluate()
    # wire doesn't depend on U; recompute with overlap semantics
    if overlap_wire:
        fixed_ms = max(base["mem_ms"], base["wire_ms"]) + base["draft_ms"] + \
            base["save_ms"] + base["launch_ms"]
        # conservative: max(mem(U), wire) = budget -> mem(U) = budget - rest
        rest = base["draft_ms"] + base["save_ms"] + base["launch_ms"]
        mem_budget = budget_ms - rest
        # if wire > mem_budget then wire binds; mem_budget must be >= wire to matter
        mem_budget = max(mem_budget, 0.0)
    else:
        fixed_ms = base["mem_ms"] + base["wire_ms"] + base["draft_ms"] + \
            base["save_ms"] + base["launch_ms"]
        mem_budget = budget_ms - (base["wire_ms"] + base["draft_ms"] +
                                  base["save_ms"] + base["launch_ms"])
    # mem_ms(U) = (bytes_at_U0 + LAYERS*U*EXPERT) / (BW*1e6)
    bytes_u0 = base["work_bytes"] - base["routed_bytes"]
    # base routed_bytes used U=0 -> 0; solve:
    bytes_budget = mem_budget * BW_GBS * 1e6
    routed_budget = bytes_budget - bytes_u0
    if routed_budget <= 0:
        return 0.0
    return routed_budget / (LAYERS * expert_bytes)


def regime_verdict_table(slots: int = 8, p_values: Sequence[float] = (0.93, 0.96, 1.0),
                         k_values: Sequence[int] = (0, 1, 2, 4, 8, 16, 32, 71),
                         end: int = 1024, include_draft: bool = False) -> list[dict]:
    """For each (k, p): required U for 40 tok/s/stream vs each regime's U(M)."""
    out = []
    for k in k_values:
        m = slots * (1 + k)
        if m > SPEC_BATCH_ROWS:
            continue
        for p in p_values:
            req = required_union(slots, k, p, 40.0, end, include_draft=include_draft)
            row = dict(slots=slots, k=k, m=m, p=p, required_U=req)
            for name, fn in REGIMES.items():
                U = fn(m)
                row[f"U_{name}"] = U
                row[f"pass_{name}"] = U <= req
            out.append(row)
    return out


# ---------------------------------------------------------------------------
# Route-union trace schema route-union-trace/1
# ---------------------------------------------------------------------------
ROUTE_TRACE_SCHEMA = "route-union-trace/1"
ROUTE_TRACE_LAYERS = LAYERS
UNION_BITMAP_BYTES = (EXPERTS + 7) // 8      # 48 bytes = 384 bits
VALID_PATHS = ("persistent", "dedup", "dedup_wide", "grouped")
MAX_RECORD_BYTES = 16384
MAX_STEPS_DEFAULT = 2048


def encode_union_bitmap(expert_ids: Iterable[int]) -> str:
    bits = bytearray(UNION_BITMAP_BYTES)
    for e in expert_ids:
        if not 0 <= e < EXPERTS:
            raise ValueError(f"expert id {e} out of range")
        bits[e // 8] |= 1 << (e % 8)
    return base64.b64encode(bytes(bits)).decode("ascii")


def decode_union_bitmap(b64: str) -> list[int]:
    raw = base64.b64decode(b64.encode("ascii"), validate=True)
    if len(raw) != UNION_BITMAP_BYTES:
        raise ValueError(f"bitmap must be {UNION_BITMAP_BYTES} bytes, got {len(raw)}")
    out = []
    for byte_i, byte in enumerate(raw):
        for bit in range(8):
            if byte & (1 << bit):
                out.append(byte_i * 8 + bit)
    return out


def make_layer_record(layer: int, expert_ids: Sequence[int], path: str,
                      timing_ns: int | None = None,
                      dram_read_bytes: int | None = None,
                      l2_miss_bytes: int | None = None,
                      kernel_template: str | None = None) -> dict:
    ids = sorted(set(expert_ids))
    if not (0 <= layer < LAYERS):
        raise ValueError(layer)
    if path not in VALID_PATHS:
        raise ValueError(path)
    # job histogram: caller may pass duplicated ids as job list (6*M entries);
    # the bitmap is over distinct ids; max jobs and slab counts come from jobs.
    jobs = list(expert_ids)
    counts: dict[int, int] = {}
    for e in jobs:
        counts[e] = counts.get(e, 0) + 1
    rec = {
        "layer": layer,
        "path": path,
        "union_count": len(ids),
        "union_bitmap_b64": encode_union_bitmap(ids),
        "jobs_total": len(jobs),
        "max_jobs_per_expert": max(counts.values()) if counts else 0,
        "experts_gt16_jobs": sum(1 for c in counts.values() if c > 16),
        "experts_gt64_jobs": sum(1 for c in counts.values() if c > 64),
        "slab_reads_64": sum((c + 63) // 64 for c in counts.values()),
    }
    if timing_ns is not None:
        rec["timing_ns"] = int(timing_ns)
    if dram_read_bytes is not None:
        rec["dram_read_bytes"] = int(dram_read_bytes)
    if l2_miss_bytes is not None:
        rec["l2_miss_bytes"] = int(l2_miss_bytes)
    if kernel_template is not None:
        rec["kernel_template"] = kernel_template
    return rec


def make_step_record(run_id: str, step: int, rank: int, slots: int,
                     verify_row_count: int, layer_records: Sequence[dict],
                     committed_tokens_per_slot: Sequence[int],
                     draft_source: str = "none", suffix_store_hits: int = 0,
                     draft_width_requested: int = 0, draft_width_executed: int = 0,
                     rejected_count: int = 0, journal_restore_count: int = 0,
                     step_timings_ns: dict | None = None,
                     model_revision: str | None = None) -> dict:
    if len(layer_records) != LAYERS:
        raise ValueError(f"expected {LAYERS} layer records")
    if len(committed_tokens_per_slot) != slots:
        raise ValueError("committed_tokens_per_slot length must equal slots")
    if verify_row_count != slots * (1 + draft_width_executed) and draft_width_executed:
        # mixed prefill rows are allowed; keep explicit verify_row_count
        pass
    rec = {
        "schema": ROUTE_TRACE_SCHEMA,
        "record_type": "step_routes",
        "run_id": run_id,
        "step": int(step),
        "rank": int(rank),
        "model_revision": model_revision or "afcf905916fad4c5d1562438c862ba06a68af461",
        "slots": int(slots),
        "verify_row_count": int(verify_row_count),
        "draft_source": draft_source,
        "suffix_store_hits": int(suffix_store_hits),
        "draft_width_requested": int(draft_width_requested),
        "draft_width_executed": int(draft_width_executed),
        "committed_tokens_per_slot": list(committed_tokens_per_slot),
        "rejected_count": int(rejected_count),
        "journal_restore_count": int(journal_restore_count),
        "layers": list(layer_records),
        "step_timings_ns": step_timings_ns or {},
    }
    return rec


def validate_step_record(rec: dict) -> list[str]:
    errs: list[str] = []
    if rec.get("schema") != ROUTE_TRACE_SCHEMA:
        errs.append("schema mismatch")
    if rec.get("record_type") != "step_routes":
        errs.append("record_type must be step_routes")
    for key in ("run_id", "step", "rank", "slots", "verify_row_count",
                "draft_source", "committed_tokens_per_slot", "layers"):
        if key not in rec:
            errs.append(f"missing {key}")
    if errs:
        return errs
    if rec["rank"] not in (0, 1, 2):
        errs.append("rank must be 0..2")
    if rec["draft_source"] not in ("none", "template", "suffix_store",
                                   "native_ngram", "learned", "mixed"):
        errs.append("draft_source enum")
    layers = rec["layers"]
    if len(layers) != ROUTE_TRACE_LAYERS:
        errs.append(f"expected {ROUTE_TRACE_LAYERS} layer records")
        return errs
    seen_layers = set()
    for lr in layers:
        if lr.get("layer") in seen_layers or not (0 <= lr.get("layer", -1) < LAYERS):
            errs.append("layer index invalid/duplicate")
            break
        seen_layers.add(lr["layer"])
        if lr.get("path") not in VALID_PATHS:
            errs.append("layer path enum")
        try:
            ids = decode_union_bitmap(lr.get("union_bitmap_b64", ""))
        except Exception as exc:  # noqa: BLE001
            errs.append(f"bitmap: {exc}")
            continue
        if len(ids) != lr.get("union_count"):
            errs.append("union_count != popcount")
        if lr.get("jobs_total", 0) < lr.get("union_count", 0):
            errs.append("jobs_total < union_count")
        if lr.get("jobs_total", 0) > 6 * SPEC_BATCH_ROWS + SPEC_BATCH_ROWS:
            errs.append("jobs_total exceeds bounded live rows")
        for k in ("timing_ns", "dram_read_bytes", "l2_miss_bytes"):
            if k in lr and (not isinstance(lr[k], int) or lr[k] < 0):
                errs.append(f"{k} must be non-negative int")
    if len(rec["committed_tokens_per_slot"]) != rec["slots"]:
        errs.append("committed_tokens_per_slot length != slots")
    if any((not isinstance(x, int) or x < 0 or x > SPEC_MAX_ROWS)
           for x in rec["committed_tokens_per_slot"]):
        errs.append("committed token count out of range")
    try:
        if len(json.dumps(rec).encode()) > MAX_RECORD_BYTES:
            errs.append("record exceeds 16 KiB bound")
    except Exception:  # noqa: BLE001
        errs.append("not JSON serializable")
    return errs


def replay_route_trace(records: Iterable[dict], expert_bytes: int = EXPERT_U2_BYTES,
                       bw: float = BW_GBS) -> dict:
    """Replay route-union-trace/1 step records: empirical U(M), per-layer
    distribution, slab re-reads, logical bytes/time at the measured union."""
    steps = 0
    layer_union: dict[int, list[int]] = {l: [] for l in range(LAYERS)}
    by_m: dict[int, list[float]] = {}
    timings: list[int] = []
    dram: list[int] = []
    slab_extra = 0
    total_layers = 0
    commits: list[int] = []
    for rec in records:
        errs = validate_step_record(rec)
        if errs:
            raise ValueError(f"invalid route trace record: {errs}")
        steps += 1
        m = rec["verify_row_count"]
        us = [lr["union_count"] for lr in rec["layers"]]
        by_m.setdefault(m, []).append(sum(us) / len(us))
        for lr in rec["layers"]:
            layer_union[lr["layer"]].append(lr["union_count"])
            total_layers += 1
            # extra slabs beyond one per active expert (only when jobs > 64)
            slab_extra += max(0, lr.get("slab_reads_64", lr["union_count"]) - lr["union_count"])
            if "timing_ns" in lr:
                timings.append(lr["timing_ns"])
            if "dram_read_bytes" in lr:
                dram.append(lr["dram_read_bytes"])
        commits.extend(rec["committed_tokens_per_slot"])
    summary = dict(
        schema=ROUTE_TRACE_SCHEMA, steps=steps,
        mean_union_by_m={str(m): sum(v) / len(v) for m, v in sorted(by_m.items())},
        mean_union_all_layers=(sum(sum(v) for v in layer_union.values()) /
                               max(1, total_layers)),
        slab_extra_reads=slab_extra,
        mean_layer_timing_ns=(sum(timings) / len(timings)) if timings else None,
        mean_layer_dram_bytes=(sum(dram) / len(dram)) if dram else None,
        mean_commits_per_slot=(sum(commits) / len(commits)) if commits else None,
    )
    # bytes/time estimate at measured per-M union (rank-max fixed model)
    est = {}
    for m, vals in sorted(by_m.items()):
        U = sum(vals) / len(vals)
        work = max_work(int(m), 1024, U, expert_bytes)
        est[str(m)] = dict(
            mean_union=U, work_bytes=work.total,
            mem_ms=work.total / (bw * 1e6),
            routed_bytes=work.routed,
        )
    summary["estimate_by_m"] = est
    return summary


# ---------------------------------------------------------------------------
# Compact binary step payload (route-union-trace/1 hardware capture)
# ---------------------------------------------------------------------------
BINARY_STEP_BYTES = 4 + LAYERS * (UNION_BITMAP_BYTES + 3)   # 2044 <= 2048
PATH_CODES = {name: i for i, name in enumerate(VALID_PATHS)}
PATH_BY_CODE = {i: name for name, i in PATH_CODES.items()}


def encode_step_binary(verify_row_count: int, layer_records: Sequence[dict]) -> bytes:
    """Pack one rank-step into 2,044 bytes: 4 B header (R, version 1, M u16)
    + 40 layers x (48 B union bitmap + 3 B counts: 9b slab_reads_64, 12b
    max_jobs_per_expert, 2b path code, 1b reserved). union_count is popcount
    and jobs_total is 6*M; per-expert histogram stays in the JSONL extension."""
    if not (0 <= verify_row_count <= SPEC_BATCH_ROWS):
        raise ValueError(verify_row_count)
    if len(layer_records) != LAYERS:
        raise ValueError("expected 40 layer records")
    out = bytearray(BINARY_STEP_BYTES)
    out[0] = 0x52
    out[1] = 1
    out[2] = verify_row_count & 0xFF
    out[3] = (verify_row_count >> 8) & 0xFF
    pos = 4
    seen = set()
    for lr in layer_records:
        layer = lr.get("layer")
        if not isinstance(layer, int) or not (0 <= layer < LAYERS) or layer in seen:
            raise ValueError(f"bad layer {layer!r}")
        seen.add(layer)
        raw = base64.b64decode(lr["union_bitmap_b64"].encode("ascii"), validate=True)
        if len(raw) != UNION_BITMAP_BYTES:
            raise ValueError("bitmap length")
        slab = int(lr.get("slab_reads_64", 0))
        max_jobs = int(lr.get("max_jobs_per_expert", 0))
        path = PATH_CODES.get(lr.get("path"))
        if path is None:
            raise ValueError(f"path {lr.get('path')!r}")
        if not (0 <= slab < 512) or not (0 <= max_jobs < 4096):
            raise ValueError((slab, max_jobs))
        packed = slab | (max_jobs << 9) | (path << 21)
        out[pos:pos + UNION_BITMAP_BYTES] = raw
        out[pos + UNION_BITMAP_BYTES] = packed & 0xFF
        out[pos + UNION_BITMAP_BYTES + 1] = (packed >> 8) & 0xFF
        out[pos + UNION_BITMAP_BYTES + 2] = (packed >> 16) & 0xFF
        pos += UNION_BITMAP_BYTES + 3
    return bytes(out)


def decode_step_binary(data: bytes, *, run_id: str = "binary", step: int = 0,
                       rank: int = 0, slots: int = 1,
                       draft_source: str = "none",
                       committed_tokens_per_slot: Sequence[int] | None = None,
                       step_timings_ns: dict | None = None) -> dict:
    """Inverse of encode_step_binary; returns a route-union-trace/1 step record
    accepted by validate_step_record/replay_route_trace."""
    if len(data) != BINARY_STEP_BYTES or data[0] != 0x52 or data[1] != 1:
        raise ValueError("bad binary step header/length")
    m = data[2] | (data[3] << 8)
    layers = []
    pos = 4
    for layer in range(LAYERS):
        raw = data[pos:pos + UNION_BITMAP_BYTES]
        packed = data[pos + 48] | (data[pos + 49] << 8) | (data[pos + 50] << 16)
        pos += UNION_BITMAP_BYTES + 3
        slab = packed & 0x1FF
        max_jobs = (packed >> 9) & 0xFFF
        path = PATH_BY_CODE.get((packed >> 21) & 0x3)
        if path is None:
            raise ValueError("bad path code")
        union_count = sum(bin(b).count("1") for b in raw)
        layers.append({
            "layer": layer,
            "path": path,
            "union_count": union_count,
            "union_bitmap_b64": base64.b64encode(bytes(raw)).decode("ascii"),
            "jobs_total": TOPK * m,
            "max_jobs_per_expert": max_jobs,
            "slab_reads_64": slab,
        })
    if committed_tokens_per_slot is None:
        committed_tokens_per_slot = [1] * slots
    return {
        "schema": ROUTE_TRACE_SCHEMA,
        "record_type": "step_routes",
        "run_id": run_id,
        "step": int(step),
        "rank": int(rank),
        "model_revision": "afcf905916fad4c5d1562438c862ba06a68af461",
        "slots": int(slots),
        "verify_row_count": m,
        "draft_source": draft_source,
        "suffix_store_hits": 0,
        "draft_width_requested": 0,
        "draft_width_executed": 0,
        "committed_tokens_per_slot": list(committed_tokens_per_slot),
        "rejected_count": 0,
        "journal_restore_count": 0,
        "layers": layers,
        "step_timings_ns": step_timings_ns or {},
    }


# ---------------------------------------------------------------------------
# Wave 3 observed-rate replay (HALO-13 delivery-analyzer output)
# ---------------------------------------------------------------------------
def replay_wave3_rescore(path: str) -> list[dict]:
    """For each observed steady S4/S8 run, compare slowest-stream rate against
    modeled rates under regimes and report the gap/implied requirement."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    out = []
    for run in data.get("runs", []):
        S = run.get("stream_count", 0)
        if S not in (2, 4, 8):
            continue
        slowest = run.get("slowest_stream_tok_s")
        if slowest is None:
            continue
        # modeled best rate at p=0.93, k<=8, IID vs hot, no draft/saves/wire
        iid = best_k_for_regime(S, 0.93, union_iid, k_max=min(8, 576 // S - 1),
                                include_draft=False, wire_mode="none")
        hot = best_k_for_regime(S, 0.93, union_pools, k_max=min(8, 576 // S - 1),
                                include_draft=False, wire_mode="none")
        out.append(dict(
            run_id=run.get("run_id"), slots=S, slowest_tok_s=slowest,
            aggregate_tok_s=run.get("aggregate_tok_s"),
            worst_rolling_tokens=(run.get("worst_active_rolling_10s") or {}).get("tokens"),
            gap_to_40=40.0 / slowest if slowest else None,
            model_iid_best_rate_at_p093=iid["rate_tok_s"],
            model_hot_best_rate_at_p093=hot["rate_tok_s"],
            model_iid_k=iid["k"], model_hot_k=hot["k"],
            observed_over_model_iid=slowest / iid["rate_tok_s"] if iid["rate_tok_s"] else None,
        ))
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def md_table(header: Sequence[str], rows: Sequence[Sequence]) -> str:
    out = ["| " + " | ".join(header) + " |",
           "|" + "---|" * len(header)]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def cmd_tables(args: argparse.Namespace) -> int:
    print("## Union curves U(M) (experts per layer)\n")
    ms = [1, 2, 4, 8, 16, 24, 32, 40, 48, 64, 72, 96, 128, 136, 264, 513, 576]
    rows = []
    for m in ms:
        rows.append([m, f"{union_iid(m):.2f}", f"{union_pools(m):.2f}",
                     f"{REGIMES['zipf_z1'](m):.2f}", f"{union_maya_table(m):.2f}",
                     f"{union_sticky(m, 8, 0.5303) if m >= 8 else union_iid(m):.2f}"])
    print(md_table(["M", "IID", "Hot", "Zipf z=1", "Maya a44", "Sticky r=.5303 S8"], rows))
    print("\n## Step time and rate, S=8 (logical expert bytes, RXE wire, no draft)\n")
    rows = []
    for k in (0, 1, 2, 4, 8, 15, 31, 71):
        m = 8 * (1 + k)
        if m > SPEC_BATCH_ROWS:
            continue
        for p in (0.93, 1.0):
            surv = constant_survival(k, p)
            r = StepModel(slots=8, k=k, survival=surv).evaluate()
            rows.append([m, k, p, f"{r['U']:.1f}", f"{r['mem_ms']:.1f}",
                         f"{r['wire_ms']:.2f}", f"{r['total_ms']:.1f}",
                         f"{r['expected_commits']:.2f}", f"{r['rate_tok_s']:.1f}",
                         f"{r['rolling_mean_tokens']:.0f}",
                         f"{r['rolling_fail_prob']:.2e}",
                         "yes" if r["passes_40_mean"] else "no"])
    print(md_table(["M", "k", "p", "U", "mem ms", "wire ms", "total ms", "E[a]",
                    "tok/s/stream", "rolling mean", "roll fail p", ">=40 mean"], rows))
    print("\n## Required U(M) for 40 tok/s/stream (S=8, mean; U2 expert bytes)\n")
    rows = []
    for k in (0, 1, 2, 4, 8, 16, 32, 71):
        m = 8 * (1 + k)
        if m > SPEC_BATCH_ROWS:
            continue
        for p in (0.93, 0.96, 1.0):
            req = required_union(8, k, p, 40.0)
            rows.append([m, k, p, f"{req:.1f}", f"{union_iid(m):.1f}",
                         "PASS" if union_iid(m) <= req else "fail",
                         f"{union_pools(m):.1f}",
                         "PASS" if union_pools(m) <= req else "fail",
                         f"{REGIMES['zipf_z1'](m):.1f}",
                         "PASS" if REGIMES["zipf_z1"](m) <= req else "fail",
                         f"{union_maya_table(m):.1f}",
                         "PASS" if union_maya_table(m) <= req else "fail"])
    print(md_table(["M", "k", "p", "req U", "IID U", "IID", "Hot U", "Hot",
                    "Zipf U", "Zipf", "Maya U", "Maya"], rows))
    print("\n## Verify-row yield by source at S=8 (IID routes, U2, RXE wire)\n")
    rows = []
    for family, profiles in source_profiles(8).items():
        for prof in profiles:
            k = prof["k"]
            if 8 * (1 + k) > SPEC_BATCH_ROWS:
                continue
            r = StepModel(slots=8, k=k, survival=prof["survival"],
                          expert_bytes=EXPERT_U2_BYTES).evaluate()
            last = prof["survival"][-1] if prof["survival"] else None
            rows.append([family, prof["name"], k, r["m"], f"{r['U']:.1f}",
                         f"{r['expected_commits']:.2f}", f"{r['yield_per_row']:.3f}",
                         f"{r['total_ms']:.1f}", f"{r['rate_tok_s']:.1f}",
                         f"{last:.2f}" if last is not None else "-"])
    print(md_table(["family", "profile", "k", "M", "U", "E[a]", "yield/row",
                    "T ms", "tok/s/stream", "last row accept"], rows))
    print("\n## Marginal draft-row break-even at S=8 (IID, p=0.93, no draft/wire)\n")
    rows = []
    for k in (0, 1, 2, 4, 8, 15, 31, 47, 71):
        m0 = 8 * (1 + k)
        m1 = m0 + 8
        if m1 > SPEC_BATCH_ROWS:
            continue
        t0 = StepModel(slots=8, k=k, survival=constant_survival(k, 0.93)).evaluate()
        t1 = StepModel(slots=8, k=k + 1, survival=constant_survival(k + 1, 0.93)).evaluate()
        dt = t1["total_ms"] - t0["total_ms"]
        marginal_commit = 0.93 ** (k + 1)
        rows.append([k + 1, m0, m1, f"{t0['U']:.1f}", f"{t1['U']:.1f}",
                     f"{dt:.2f}", f"{marginal_commit:.3f}",
                     f"{marginal_commit * 25.0:.2f}",
                     f"{0.04 * dt:.3f}",
                     "positive" if marginal_commit > 0.04 * dt else "negative at 40"])
    print(md_table(["new k", "M0", "M1", "U0", "U1", "dT ms", "marginal accept",
                    "value ms@40", "break-even accept@40", "verdict"], rows))
    return 0


def cmd_verdict(args: argparse.Namespace) -> int:
    print("## Go/no-go summary (S=8, mean 40 tok/s/stream and rolling 400/10 s)\n")
    for regime in ("iid_uniform", "hot_4of32_2of352", "zipf_z1", "maya_a44_table"):
        fn = REGIMES[regime]
        for p in (0.93, 0.96, 1.0):
            best = best_k_for_regime(8, p, fn, k_max=71, wire_mode="rxe")
            print(f"{regime:22s} p={p:.2f}: best k={best['k']:2d} M={best['m']:3d} "
                  f"E[a]={best['expected_commits']:.2f} T={best['total_ms']:.1f} ms "
                  f"rate={best['rate_tok_s']:.1f} tok/s/stream "
                  f"roll400={'PASS' if best['passes_400_rolling'] else 'FAIL'} "
                  f"(fail p={best['rolling_fail_prob']:.2e})")
    return 0


def _bisect(lo: float, hi: float, f: Callable[[float], bool], iters: int = 40):
    if not f(hi):
        return None
    if f(lo):
        return lo
    for _ in range(iters):
        mid = (lo + hi) / 2
        if f(mid):
            hi = mid
        else:
            lo = mid
    return hi


def cmd_thresholds(args: argparse.Namespace) -> int:
    print("## A. Required U(M) for mean 40 tok/s/stream, S=8, no draft, RXE (experts/layer)\n")
    rows = []
    for k in (0, 1, 2, 4, 8, 15, 16, 32, 71):
        m = 8 * (1 + k)
        if m > SPEC_BATCH_ROWS:
            continue
        for p in (0.93, 0.96, 1.0):
            vals = []
            for eb in (EXPERT_LOGICAL_BYTES, EXPERT_U2_BYTES):
                for ov in (False, True):
                    vals.append(required_union(8, k, p, 40.0, expert_bytes=eb,
                                               overlap_wire=ov, wire_mode="rxe"))
            rows.append([m, k, p] + [f"{v:.1f}" for v in vals])
    print(md_table(["M", "k", "p", "log serial", "log overlap", "U2 serial", "U2 overlap"], rows))

    print("\n## A2. Required U with learned DSpine2 draft cost (k<=8), U2, RXE\n")
    rows = []
    for k in (1, 2, 4, 8):
        m = 8 * (1 + k)
        for p in (0.93, 0.96, 1.0):
            vals = [required_union(8, k, p, 40.0, expert_bytes=EXPERT_U2_BYTES,
                                   overlap_wire=ov, wire_mode="rxe", include_draft=True)
                    for ov in (False, True)]
            rows.append([m, k, p, f"{vals[0]:.1f}", f"{vals[1]:.1f}"])
    print(md_table(["M", "k", "p", "U2 serial + draft", "U2 overlap + draft"], rows))

    print("\n## B. S=8 rates at k=7 (M=64, dedup band) and k=8 (M=72, grouped band), no draft\n")
    rows = []
    for k in (7, 8):
        m = 8 * (1 + k)
        for reg in ("iid_uniform", "hot_4of32_2of352", "zipf_z1", "maya_a44_table"):
            fn = REGIMES[reg]
            for p in (0.93, 0.96, 1.0):
                for label, eb, ov in (("log_ser", EXPERT_LOGICAL_BYTES, False),
                                      ("log_ovl", EXPERT_LOGICAL_BYTES, True),
                                      ("u2_ser", EXPERT_U2_BYTES, False),
                                      ("u2_ovl", EXPERT_U2_BYTES, True)):
                    r = StepModel(slots=8, k=k, union_fn=fn,
                                  survival=constant_survival(k, p),
                                  expert_bytes=eb, overlap_wire=ov,
                                  wire_mode="rxe").evaluate()
                    rows.append([m, k, reg, p, label, f"{r['U']:.1f}",
                                 f"{r['total_ms']:.1f}", f"{r['rate_tok_s']:.1f}",
                                 "PASS" if r["passes_400_rolling"] else "FAIL"])
    print(md_table(["M", "k", "regime", "p", "bytes/wire", "U", "T ms",
                    "tok/s/stream", "rolling 400"], rows))

    print("\n## C. Min acceptance p for mean>=40 and rolling 400 fail<=1e-3/1e-2 (U2, serial RXE, no draft)\n")
    rows = []
    for reg in ("iid_uniform", "hot_4of32_2of352", "zipf_z1", "maya_a44_table"):
        fn = REGIMES[reg]
        for k in (4, 7, 8, 15, 16, 32, 71):
            if 8 * (1 + k) > SPEC_BATCH_ROWS:
                continue
            r0 = StepModel(slots=8, k=k, union_fn=fn, survival=constant_survival(k, 1.0),
                           expert_bytes=EXPERT_U2_BYTES, wire_mode="rxe").evaluate()
            T, m, N = r0["total_ms"], r0["m"], r0["rolling_min_steps"]
            pmean = _bisect(0.0, 1.0, lambda p: expected_commits(constant_survival(k, p)) >= 0.04 * T)
            proll3 = _bisect(0.0, 1.0, lambda p: rolling_failure_prob(
                T, commits_distribution(constant_survival(k, p)), 400) <= 1e-3)
            proll2 = _bisect(0.0, 1.0, lambda p: rolling_failure_prob(
                T, commits_distribution(constant_survival(k, p)), 400) <= 1e-2)
            fmt = lambda x: "None" if x is None else f"{x:.4f}"
            rows.append([reg, k, m, f"{r0['U']:.1f}", f"{T:.1f}", N,
                         fmt(pmean), fmt(proll3), fmt(proll2)])
    print(md_table(["regime", "k", "M", "U", "T ms", "N steps",
                    "p mean40", "p roll 1e-3", "p roll 1e-2"], rows))

    print("\n## D. Rolling 400/10s margin: min steps N for fail<=0.01/0.001, T_max, implied min mean rate\n")
    rows = []
    for k in (4, 7, 8, 15, 16, 32, 71):
        for p in (0.93, 0.96, 0.99, 1.0):
            dist = commits_distribution(constant_survival(k, p))
            ea = expected_commits(constant_survival(k, p))

            def min_n(tol):
                for n in range(1, 400):
                    if rolling_failure_prob(10000.0 / n, dist, 400) <= tol:
                        return n
                return None

            def fmt(n):
                if n is None:
                    return "none"
                tmax = 10000.0 / n
                return f"N={n} Tmax={tmax:.1f}ms minrate={ea * 1000.0 / tmax:.1f}"

            rows.append([k, p, f"{ea:.2f}", fmt(min_n(0.01)), fmt(min_n(0.001))])
    print(md_table(["k", "p", "E[a]", "99% rolling", "99.9% rolling"], rows))
    return 0


def cmd_wave3(args: argparse.Namespace) -> int:
    rows = replay_wave3_rescore(args.rescore)
    print(json.dumps(rows, indent=1))
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    recs = []
    with open(args.trace, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    print(json.dumps(replay_route_trace(recs), indent=1))
    return 0


def cmd_go_no_go(args: argparse.Namespace) -> int:
    return cmd_verdict(args)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tables").set_defaults(func=cmd_tables)
    sub.add_parser("verdict").set_defaults(func=cmd_verdict)
    sub.add_parser("go-no-go").set_defaults(func=cmd_verdict)
    sub.add_parser("thresholds").set_defaults(func=cmd_thresholds)
    w = sub.add_parser("wave3")
    w.add_argument("--rescore", required=True)
    w.set_defaults(func=cmd_wave3)
    rp = sub.add_parser("replay")
    rp.add_argument("--trace", required=True)
    rp.set_defaults(func=cmd_replay)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
