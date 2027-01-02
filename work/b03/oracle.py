#!/usr/bin/env python3
"""B03 CPU oracle: expert-local reuse across simultaneous routed rows (v8).

Models the v8 MoE dispatch selector, per-rank logical weight reads, the
canonical per-row reduction order, and an expert-stationary row-streaming
(ESRS) regrouping. No GPU, no network, no model weights, no runtime edits.

Every number here is a *logical* source-layout read count or byte count.
It is not measured DRAM traffic and must never be reported as speed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- geometry
# reference-v8/kernels/runtime/src/runtime_internal.hpp:36-52,236-237
K_HIDDEN = 5120
K_MOE_INTER = 2304               # global expert intermediate width
LOCAL_INTER = K_MOE_INTER // 3   # 768 per rank (loader.cpp:609-640 split32)
EXPERTS = 384
TOPK = 6
GROUPED_MIN = 65                 # Engine::grouped_min (runtime_internal.hpp:1521)
GROUPED_CHUNK = 4096             # kMoeGroupedMaxRows = kAttnBatchRows
DEDUP_CHUNK = 64                 # kDedupChunkRows
SHARED = -1                      # sentinel expert id for the shared expert

# --------------------------------------------------------------- byte model
# Rank-local matrices only: w1/w3 = [768,5120], w2 = [5120,768].


def mxfp4_bytes(n, k):
    return n * k // 2 + n * (k // 32)


def fp8_bytes(n, k):
    return n * k + ((n + 31) // 32) * (k // 32)


def bf16_bytes(n, k):
    return 2 * n * k


ROUTED_MATRIX_RAW = mxfp4_bytes(LOCAL_INTER, K_HIDDEN)       # 2,088,960
ROUTED_BUNDLE_RAW = 3 * ROUTED_MATRIX_RAW                    # 6,266,880
_U2_CODES = 4 * ((LOCAL_INTER * (K_HIDDEN // 32) + 15) // 16)
ROUTED_MATRIX_U2 = LOCAL_INTER * K_HIDDEN // 2 + _U2_CODES   # 1,996,800
ROUTED_BUNDLE_U2 = 3 * ROUTED_MATRIX_U2                      # 5,990,400
SHARED_MATRIX_FP8 = fp8_bytes(LOCAL_INTER, K_HIDDEN)         # 3,936,000
SHARED_BUNDLE_FP8 = 3 * SHARED_MATRIX_FP8                    # 11,808,000
SHARED_MATRIX_BF16 = bf16_bytes(LOCAL_INTER, K_HIDDEN)      # 7,864,320
SHARED_BUNDLE_BF16 = 3 * SHARED_MATRIX_BF16                 # 23,592,960

NCOL = 4   # output columns carried by the float32 differential


# ------------------------------------------------------- ported v8 helpers
def expert_order(ids, experts=EXPERTS, topk=TOPK):
    """selection.hpp:97-111. Packs route slots in ascending expert ID order.

    Returns None when the ids are not topk distinct in-range values, which is
    exactly how v8 rejects a bad route."""
    order, nxt = 0, 0
    for i in range(topk):
        best, slot = experts, 0
        for j in range(topk):
            if ids[j] >= nxt and ids[j] < best:
                best, slot = ids[j], j
        if best == experts:
            return None
        order |= slot << (3 * i)
        nxt = best + 1
    return order


def order_slots(order, topk=TOPK):
    """Inverse of expert_order: the slot sequence the reducer walks."""
    return [(order >> (3 * i)) & 7 for i in range(topk)]


def expert_rows(m, experts=EXPERTS):
    """grouped.hpp:132-135."""
    if 6 * m <= 16 * experts:
        return 16
    return 32 if 6 * m < 32 * experts else 64


# -------------------------------------------------------------- route model
def gen_routes(rows, mode, seed=1, experts=EXPERTS, topk=TOPK, alpha=1.1):
    """Deterministic valid routes: topk distinct in-range ids per row."""
    rng = np.random.default_rng(seed)
    if mode == "skew":
        base = rng.choice(experts, size=topk, replace=False).tolist()
        return [list(base) for _ in range(rows)]
    if mode == "disjoint":
        need = rows * topk
        if need > experts:
            raise ValueError("disjoint routes need rows*topk <= experts")
        pool = rng.permutation(experts)[:need].tolist()
        return [pool[r * topk:(r + 1) * topk] for r in range(rows)]
    if mode == "uniform":
        return [rng.choice(experts, size=topk, replace=False).tolist()
                for _ in range(rows)]
    if mode == "zipf":
        w = np.array([1.0 / (i + 1) ** alpha for i in range(experts)])
        w /= w.sum()
        out = []
        for _ in range(rows):
            picked = []
            while len(picked) < topk:
                c = int(rng.choice(experts, p=w))
                if c not in picked:
                    picked.append(c)
            out.append(picked)
        return out
    raise ValueError(mode)


def routes_valid(routes, experts=EXPERTS, topk=TOPK):
    for ids in routes:
        if len(ids) != topk or len(set(ids)) != topk:
            return False
        if any(not (0 <= e < experts) for e in ids):
            return False
    return True


def route_weights(routes, seed=7):
    """router.hpp route_weight: raw/(total+1e-20)*1.5, raw > 0."""
    rng = np.random.default_rng(seed)
    out = []
    for ids in routes:
        raw = rng.uniform(0.2, 1.0, size=len(ids))
        total = float(raw.sum())
        out.append([float(v / (total + 1e-20) * 1.5) for v in raw])
    return out


# ------------------------------------------------------------------- plans
@dataclass
class JobList:
    """One expert's job list inside one dispatch."""
    expert: int              # SHARED for the shared expert
    jobs: list               # flattened slot indices (row*topk + slot)
    rows_per_read: int       # rows served by one weight staging
    staged_expert: object = None   # what the kernel actually staged


@dataclass
class Dispatch:
    path: str                # "m1" | "dedup" | "grouped"
    rows: list               # global row indices covered
    lists: list = field(default_factory=list)
    shared_rows_per_read: int = 1
    native_bf16_shared: bool = False
    shared_tile_rows: int = 0
    tile_rows: int = 0             # WMMA tile shape; ESRS must not change it
    claim_rows_per_read: object = None


def _grouped_dispatch(rows, routes, r0, cnt, rows_per_read=None, shared_rpr=None):
    """One grouped call over rows[r0:r0+cnt]."""
    m = cnt
    tile = rows_per_read if rows_per_read else expert_rows(m)
    buckets = {}
    for i in range(m):
        r = rows[r0 + i]
        for s in range(TOPK):
            buckets.setdefault(routes[r][s], []).append(r * TOPK + s)
    lists = [JobList(e, j, tile, e) for e, j in sorted(buckets.items())]
    shared_rpr = shared_rpr if shared_rpr else 64
    lists.append(JobList(SHARED, [rows[r0 + i] * TOPK for i in range(m)],
                         shared_rpr, SHARED))
    return Dispatch("grouped", rows[r0:r0 + cnt], lists, shared_rpr, False,
                    shared_rpr, expert_rows(m))


def plan_actual(rows, routes, grouped_min=GROUPED_MIN):
    """Mirrors forward.cpp do_ffn dispatch selection."""
    original = len(rows)
    plan = []
    if original >= grouped_min:
        for r0 in range(0, original, GROUPED_CHUNK):
            cnt = min(GROUPED_CHUNK, original - r0)
            plan.append(_grouped_dispatch(rows, routes, r0, cnt))
        return plan
    r0 = 0
    while r0 < original:
        pos = r0
        tile_original = min(DEDUP_CHUNK,
                            original - (pos // DEDUP_CHUNK) * DEDUP_CHUNK)
        tile_offset = pos % DEDUP_CHUNK
        cnt = min(tile_original - tile_offset, original - r0)
        if tile_original > 1:
            buckets = {}
            for i in range(cnt):
                r = rows[r0 + i]
                for s in range(TOPK):
                    buckets.setdefault(routes[r][s], []).append(r * TOPK + s)
            lists = [JobList(e, j, DEDUP_CHUNK, e)
                     for e, j in sorted(buckets.items())]
            # dedup shared: one FP8 launch (grid.y == 1) covering all m rows,
            # linear.hip:2480 -> dedup_project<First,true> / dedup_long<Shared>.
            lists.append(JobList(SHARED, [rows[r0 + i] * TOPK for i in range(cnt)],
                                 DEDUP_CHUNK, SHARED))
            plan.append(Dispatch("dedup", rows[r0:r0 + cnt], lists, DEDUP_CHUNK,
                                 False, 0, DEDUP_CHUNK))
        else:
            lists = []
            for i in range(cnt):
                r = rows[r0 + i]
                for s in range(TOPK):
                    lists.append(JobList(routes[r][s], [r * TOPK + s], 1,
                                         routes[r][s]))
                lists.append(JobList(SHARED, [r * TOPK], 1, SHARED))
            plan.append(Dispatch("m1", rows[r0:r0 + cnt], lists, 1, False, 1, 1))
        r0 += cnt
    return plan


def plan_esrs(rows, routes, r_max=256, grouped_min=GROUPED_MIN):
    """ESRS: same rows and routes, expert-stationary weight staging.

    Only the grouping changes. The tile shape used inside each projection is
    unchanged, so no intra-projection reduction order moves."""
    original = len(rows)
    if original < grouped_min:
        return plan_actual(rows, routes, grouped_min)
    plan = []
    for r0 in range(0, original, GROUPED_CHUNK):
        cnt = min(GROUPED_CHUNK, original - r0)
        plan.append(_grouped_dispatch(rows, routes, r0, cnt,
                                      rows_per_read=r_max, shared_rpr=r_max))
    return plan


def plan_esrs_overclaim(rows, routes, r_max=256, real_rpr=64):
    """Negative control: claims an R_max window but stages every 64 rows."""
    original = len(rows)
    plan = []
    for r0 in range(0, original, GROUPED_CHUNK):
        cnt = min(GROUPED_CHUNK, original - r0)
        d = _grouped_dispatch(rows, routes, r0, cnt, rows_per_read=real_rpr,
                              shared_rpr=real_rpr)
        d.claim_rows_per_read = r_max
        plan.append(d)
    return plan


# ------------------------------------------------------------ traffic model
def executed_reads(plan):
    """Reads actually performed by the modelled kernels."""
    routed, shared = 0, 0
    per_expert = {}
    for d in plan:
        for lst in d.lists:
            n = max(1, math.ceil(len(lst.jobs) / lst.rows_per_read))
            if lst.expert == SHARED:
                shared += n
            else:
                routed += n
                per_expert[lst.expert] = per_expert.get(lst.expert, 0) + n
    return {"routed_reads": routed, "shared_reads": shared,
            "distinct_experts": len(per_expert), "per_expert": per_expert}


def claimed_reads(plan):
    """Reads the plan believes it performs (equals executed for honest plans)."""
    routed, shared = 0, 0
    for d in plan:
        claim = d.claim_rows_per_read
        for lst in d.lists:
            per = claim if (claim and lst.rows_per_read != 1) else lst.rows_per_read
            n = max(1, math.ceil(len(lst.jobs) / per))
            if lst.expert == SHARED:
                shared += n
            else:
                routed += n
    return {"routed_reads": routed, "shared_reads": shared}


def read_bytes(reads, u2=False, native_bf16_shared=False):
    rb = ROUTED_BUNDLE_U2 if u2 else ROUTED_BUNDLE_RAW
    sb = SHARED_BUNDLE_BF16 if native_bf16_shared else SHARED_BUNDLE_FP8
    return reads["routed_reads"] * rb + reads["shared_reads"] * sb


# ----------------------------------------------------------- reduction order
def canonical_sequence(routes, row):
    """Ascending expert ID, then shared last (halomesh_kernels.h:154,170,178)."""
    order = expert_order(routes[row])
    if order is None:
        raise ValueError("invalid route")
    return [row * TOPK + s for s in order_slots(order)] + [SHARED]


def produced_slots(plan):
    """Map (row, slot) -> staged expert, from the executed plan."""
    out = {}
    for d in plan:
        for lst in d.lists:
            for j in lst.jobs:
                if lst.expert == SHARED:
                    out[(j // TOPK, SHARED)] = lst.staged_expert
                else:
                    out[(j // TOPK, j % TOPK)] = lst.staged_expert
    return out


def structural_violations(plan, routes):
    """Exact dispatch check, independent of float behaviour.

    Every row must end up with exactly its own topk routed slots staged
    against its own expert ids, plus one shared slot. A dropped or aliased
    slot is caught here even when it is numerically invisible in FP32."""
    produced = produced_slots(plan)
    bad = []
    for r, ids in enumerate(routes):
        for s in range(TOPK):
            got = produced.get((r, s))
            if got is None:
                bad.append(("missing", r, s, ids[s], None))
            elif got != ids[s]:
                bad.append(("wrong_expert", r, s, ids[s], got))
        if produced.get((r, SHARED)) != SHARED:
            bad.append(("shared", r, SHARED, SHARED, produced.get((r, SHARED))))
    extra = {k for k in produced if k[0] >= len(routes)}
    for k in sorted(extra):
        bad.append(("extra", k[0], k[1], None, produced[k]))
    return bad


def reduce_sequence(routes, row, mode="canonical"):
    """The addition sequence a reducer applies to one row."""
    order = expert_order(routes[row])
    if order is None:
        raise ValueError("invalid route")
    if mode == "canonical":
        return canonical_sequence(routes, row)
    if mode == "slot_order":       # mutant: topk slot order, shared last
        return [row * TOPK + s for s in range(TOPK)] + [SHARED]
    if mode == "shared_first":     # mutant: shared added first
        return [SHARED] + [row * TOPK + s for s in order_slots(order)]
    raise ValueError(mode)


# -------------------------------------------------------------- float model
def bf16(x):
    """Round float32 to BF16 (round-to-nearest-even) and expand back."""
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    return ((u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)).view(np.float32)


def _hash_floats(*keys, n=NCOL):
    """Deterministic per-key weights, independent of dispatch grouping."""
    out = np.empty(n, dtype=np.float32)
    for c in range(n):
        h = 0x9E3779B9
        for k in keys:
            h = (h ^ (int(k) + 0x7F4A7C15)) & 0xFFFFFFFF
            h = (h * 0x85EBCA6B) & 0xFFFFFFFF
            h ^= h >> 13
        h = (h + c * 0x27D4EB2F) & 0xFFFFFFFF
        out[c] = ((h & 0xFFFFFF) / float(0xFFFFFF)) * 2.0 - 1.0
    return out


def _silu(v):
    return v / (1.0 + np.exp(-v, dtype=np.float32))


def projected_swiglu(gate, up):
    """halomesh_kernels.h:41: SiLU(min(gate,10)) * clamp(up,-10,10)."""
    return _silu(np.minimum(gate, np.float32(10.0))) * np.clip(up, -10.0, 10.0)


def contribution(row, slot, staged_expert, routes, weights):
    """One per-slot W2 result, BF16-rounded.

    Opaque pure function of (row, expert, route). ESRS never changes any
    intra-projection order, so this is exactly the invariant under test."""
    if staged_expert == SHARED:
        e, route = EXPERTS, 1.0
    else:
        e = staged_expert
        route = weights[row][slot % TOPK]
    gate = _hash_floats(row, e, 11)
    up = _hash_floats(row, e, 23)
    mid = bf16(projected_swiglu(gate, up) * np.float32(route))
    w2 = bf16(_hash_floats(e, 5, 31))
    out = bf16(mid * w2)
    # Real W2 outputs span a wide dynamic range across experts. Without that
    # spread the seven-term FP32 sum is exact and the reduction order is
    # unobservable, which would make a wrong order silently pass.
    h = (int(row) * 73856093) ^ (int(e) * 19349663) ^ 0x5BD1E995
    h = (h ^ (h >> 15)) * 0x2C1B3C6D & 0xFFFFFFFF
    return (out * np.float32(2.0) ** np.float32((h % 41) - 20)).astype(np.float32)


def forward(plan, routes, weights, reduce_mode="canonical", panel_mode="honest"):
    """Execute a plan. panel_mode lets a mutant stage the wrong expert."""
    produced = produced_slots(plan)
    if panel_mode == "alias":
        produced = {k: (v - 1 if v != SHARED else v) for k, v in produced.items()}
    elif panel_mode == "drop":
        # Drop the largest-magnitude routed slot of row 0: the realistic
        # "silently skipped hot expert" failure.
        best, best_mag = None, -1.0
        for s in range(TOPK):
            if (0, s) not in produced:
                continue
            c = contribution(0, s, produced[(0, s)], routes, weights)
            mag = float(np.max(np.abs(c)))
            if mag > best_mag:
                best, best_mag = (0, s), mag
        if best is not None:
            produced.pop(best, None)
    elif panel_mode == "drop_small":
        produced.pop((0, 0), None)
    rows = sorted({r for (r, _s) in produced})
    y = {}
    for r in rows:
        seq = reduce_sequence(routes, r, reduce_mode)
        total = np.zeros(NCOL, dtype=np.float32)
        for tok in seq:
            slot = SHARED if tok == SHARED else tok % TOPK
            staged = produced.get((r, slot))
            if staged is None:
                continue
            total = (total + contribution(r, slot, staged, routes, weights)).astype(np.float32)
        y[r] = total
    return y


# -------------------------------------------------------------- sweep driver
def sweep(sessions_list=(1, 2, 4, 8),
          modes=("uniform", "zipf", "skew", "disjoint"),
          drafts=(0, 4, 8), r_max=256, seed=1):
    results = []
    for S in sessions_list:
        for D in drafts:
            rows = S * (D + 1)
            if rows > 576:
                continue
            row_ids = list(range(rows))
            for mode in modes:
                if mode == "disjoint" and rows * TOPK > EXPERTS:
                    continue
                routes = gen_routes(rows, mode, seed=seed)
                if not routes_valid(routes):
                    raise AssertionError("generated invalid routes")
                actual = plan_actual(row_ids, routes)
                esrs = plan_esrs(row_ids, routes, r_max=r_max)
                ra, re_ = executed_reads(actual), executed_reads(esrs)
                results.append({
                    "sessions": S, "drafts": D, "rows": rows, "mode": mode,
                    "path": actual[0].path,
                    "actual": ra, "esrs": re_,
                    "actual_bytes": read_bytes(ra), "esrs_bytes": read_bytes(re_),
                    "distinct": len({e for r in routes for e in r}),
                })
    return results


def block_skew(plan):
    """Rows actually served by one weight staging: (max/mean ratio, max).

    This is the block-level straggler measure. A staging window is
    min(len(jobs), rows_per_read)."""
    lens = [min(len(l.jobs), l.rows_per_read) for d in plan for l in d.lists]
    if not lens:
        return 1.0, 0
    return max(lens) / (sum(lens) / len(lens)), max(lens)
