#!/usr/bin/env python3
"""D74: TP-exact owner-route expert placement / numeric-order / bounded-buffer model.

Sources: reference-v8 (kHidden=5120,kMoeInter=2304,kExperts=384,kTopK=6,kLayers=40;
split32_extents; dedup_reduce order; reduce3 (A0+A1)+A2->bf16) and upstream EPLB/EP
placement mechanisms (DeepInfer per-step peak greedy, Maya/Strata hot swap/residency,
kt LPT+CPU lane, FreeToken TP expert shard).  Stdlib + numpy only, no hardware claims.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys

import numpy as np

# ---- reference-v8 shapes (runtime_internal.hpp:36-52, loader.cpp:603-640) ----
H = 5120
I_TOT = 2304
E = 384
TOPK = 6
L = 40
RANKS = 3
SLICE_I = I_TOT // RANKS  # 768
# bytes per full routed expert (w1/w3 [2304,2560]+scale [2304,160]; w2 [5120,1152]+scale [5120,72])
EXPERT_W = 3 * (I_TOT * (H // 2) + I_TOT * (H // 32))
# scale w2 is 5120*72 not 2304*160: overwrite exactly
EXPERT_BYTES = (2 * (I_TOT * (H // 2) + I_TOT * (H // 32))
                + (H * (I_TOT // 2) + H * (I_TOT // 32)))
EXPERT_SLICE_BYTES = EXPERT_BYTES // 3  # 6,266,880
SHARED_BYTES = (2 * (I_TOT * (H // 2) + I_TOT * (H // 32))
                + (H * (I_TOT // 3) + (H // 32) * (I_TOT // 32)))
SHARED_SLICE_BYTES = SHARED_BYTES // 3
FLOPS_ROUTE = 3 * 2 * H * I_TOT  # gate+up+down per route
ROUTE_REC_BYTES = RANKS * H * 4  # 3 fp32 slice vectors per route (exact return)

F32 = np.float32


def bf16_rne(x: np.ndarray) -> np.ndarray:
    """FP32 -> BF16 RNE uint16 bits, matching reduce3.hpp pack_rne (NaN quiet bit)."""
    a = np.asarray(x, dtype=np.float32)
    bits = a.view(np.uint32).astype(np.uint64)
    top = bits >> 16
    lsb = (bits >> 16) & 1
    bias = 0x7FFF + lsb
    rounded = ((bits + bias) >> 16) & 0xFFFF
    mag = bits & 0x7FFFFFFF
    nan = mag > 0x7F800000
    quiet = (top | 0x40) & 0xFFFF
    out = np.where(nan, quiet, rounded).astype(np.uint16)
    return out


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    b = np.asarray(bits, dtype=np.uint32) << 16
    return b.view(np.float32)


def hex_u16(bits: np.ndarray) -> str:
    return " ".join(f"{int(v):04x}" for v in np.asarray(bits).ravel())


# ---- numeric-order contract (v8 vs owner protocols) ----
def fold_row_v8(slices, shared):
    """slices [3,k,H] sorted by expert id; shared [3,H]. v8: per-slice route fold,
    shared last, then (A0+A1)+A2 -> bf16 RNE."""
    A = []
    for r in range(3):
        acc = np.zeros(slices.shape[-1], dtype=np.float32)
        for j in range(slices.shape[1]):
            acc = (acc + slices[r, j]).astype(np.float32)
        acc = (acc + shared[r]).astype(np.float32)
        A.append(acc)
    out = (A[0] + A[1]).astype(np.float32)
    out = (out + A[2]).astype(np.float32)
    return bf16_rne(out)


def fold_row_owner_exact(slices, shared, arrival_order=None):
    """Owner returns per-route 3-slice fp32 records. Buffer reorders arrival stream
    back to ascending expert id; combiner then runs the identical fold."""
    k = slices.shape[1]
    if arrival_order is not None:
        arr = slices[:, arrival_order]          # records in arrival order
        inv = np.argsort(arrival_order)         # original slot of each arrival
        slices = arr[:, inv]                    # reorder buffer output, sorted by id
    return fold_row_v8(slices, shared)


def fold_row_owner_prereduced(slices, shared):
    """Naive: owner returns (p0+p1)+p2 per route; combiner folds routes, shared pre-reduced."""
    k = slices.shape[1]
    y = np.stack([((slices[0, j] + slices[1, j]).astype(np.float32) + slices[2, j]).astype(np.float32)
                  for j in range(k)])
    acc = np.zeros(slices.shape[-1], dtype=np.float32)
    for j in range(k):
        acc = (acc + y[j]).astype(np.float32)
    s = ((shared[0] + shared[1]).astype(np.float32) + shared[2]).astype(np.float32)
    return bf16_rne((acc + s).astype(np.float32))


def numeric_tests(seed=20261230, trials=400, htoy=24):
    rng = np.random.default_rng(seed)
    exact_diff = 0
    pre_diff_trials = 0
    pre_diff_elems = 0
    total_elems = 0
    first_mismatch = None
    dist = []
    for t in range(trials):
        mode = t % 4
        if mode == 0:
            x = rng.standard_normal((3, TOPK, htoy)).astype(np.float32)
            s = rng.standard_normal((3, htoy)).astype(np.float32) * 0.25
        elif mode == 1:  # mixed scale: slices add across exponents
            x = (rng.standard_normal((3, TOPK, htoy)) *
                 np.array([1e3, 4.0, 1e-2], dtype=np.float32)[:, None, None]).astype(np.float32)
            s = (rng.standard_normal((3, htoy)) *
                 np.array([2e2, 1.0, 1e-1], dtype=np.float32)[:, None]).astype(np.float32)
        elif mode == 2:  # cancellation inside slices across routes
            base = rng.standard_normal((TOPK, htoy)).astype(np.float32) * 100.0
            x = np.stack([base, -base, rng.standard_normal((TOPK, htoy)).astype(np.float32) * 0.5])
            s = rng.standard_normal((3, htoy)).astype(np.float32)
        else:  # small deltas around powers of two in different slices
            x = (rng.integers(-3, 4, (3, TOPK, htoy)).astype(np.float32) *
                 np.array([1024.0, 0.5, 1.0 / 64], dtype=np.float32)[:, None, None]).astype(np.float32)
            s = np.zeros((3, htoy), dtype=np.float32)
        ref = fold_row_v8(x, s)
        exact = fold_row_owner_exact(x, s, arrival_order=rng.permutation(TOPK))
        exact_diff += int(np.count_nonzero(ref != exact))
        pre = fold_row_owner_prereduced(x, s)
        nd = int(np.count_nonzero(ref != pre))
        total_elems += ref.size
        if nd:
            pre_diff_trials += 1
            pre_diff_elems += nd
            if first_mismatch is None:
                idx = int(np.flatnonzero(ref != pre)[0])
                first_mismatch = {
                    "trial": t, "element": idx,
                    "v8_bf16": f"{int(ref[idx]):04x}", "pre_bf16": f"{int(pre[idx]):04x}",
                    "v8_f32": float(bf16_to_f32(ref[idx])), "pre_f32": float(bf16_to_f32(pre[idx])),
                    "slice_diag": [float(v) for v in (x[:, :, idx].sum(axis=1))],
                }
        dist.append((mode, t, int(nd)))
    # adversarial hand case: v8 exact f32 difference at 2^24; plus bf16-visible search
    adv_x = np.zeros((3, TOPK, 1), dtype=np.float32)
    adv_x[0, 0, 0] = np.float32(2 ** 24)
    adv_x[1, 0, 0] = np.float32(1.0)
    adv_x[1, 1, 0] = np.float32(1.0)
    adv_s = np.zeros((3, 1), dtype=np.float32)
    # raw fp32 outputs to show fp32 difference even when bf16 same
    def f32_raw(x, s):
        A = []
        for r in range(3):
            acc = np.float32(0)
            for j in range(TOPK):
                acc = np.float32(acc + x[r, j, 0])
            A.append(np.float32(acc + s[r, 0]))
        return np.float32(np.float32(A[0] + A[1]) + A[2])
    v8_raw = f32_raw(adv_x, adv_s)
    y = np.stack([np.float32(np.float32(adv_x[0, j, 0] + adv_x[1, j, 0]) + adv_x[2, j, 0])
                  for j in range(TOPK)])
    pre_raw = np.float32(0)
    for j in range(TOPK):
        pre_raw = np.float32(pre_raw + y[j])
    pre_raw = np.float32(pre_raw + np.float32(np.float32(adv_s[0, 0] + adv_s[1, 0]) + adv_s[2, 0]))
    return {
        "trials": trials, "elements": total_elems,
        "exact_protocol_mismatch_bits": exact_diff,
        "pre_reduced_mismatch_trials": pre_diff_trials,
        "pre_reduced_mismatch_elems": pre_diff_elems,
        "pre_reduced_elem_rate": pre_diff_elems / max(1, total_elems),
        "first_mismatch": first_mismatch,
        "adv_f32_v8": float(v8_raw), "adv_f32_pre": float(pre_raw),
        "adv_delta": float(v8_raw - pre_raw),
        "adv_v8_bf16": hex_u16(bf16_rne(np.array([v8_raw], dtype=np.float32))),
        "adv_pre_bf16": hex_u16(bf16_rne(np.array([pre_raw], dtype=np.float32))),
        "bf16_order_upper_ulp": 65536.0,  # at 2^24 bf16 ulp
    }


# ---- workload generation (explicit skew) ----
def draw_topk(rng, S, rows, probs):
    """S steps x (rows*topk) route ids, distinct experts per row."""
    out = []
    for _ in range(S):
        step = []
        for _r in range(rows):
            ids = rng.choice(E, size=TOPK, replace=False, p=probs)
            step.extend(int(v) for v in ids)
        out.append(step)
    return out


def make_workloads(seed=7, steps=48):
    rng = np.random.default_rng(seed)
    uni = np.full(E, 1.0 / E)
    hot1 = np.full(E, 0.7 / (E - 1))
    hot1[0] = 0.3
    hot1 /= hot1.sum()
    zipf_p = 1.0 / (np.arange(1, E + 1) ** 1.15)
    zipf_p /= zipf_p.sum()
    # 8-session-ish: top 16 experts get ~30% total (matches "hot set" sketch, explicit)
    hot16 = np.full(E, 0.70 / (E - 16))
    hot16[:16] = 0.30 / 16
    hot16 /= hot16.sum()
    workloads = {}

    def add(name, probs_per_step, rows, steps_n):
        # probs_per_step: callable(step)->array
        routes = []
        for s in range(steps_n):
            p = probs_per_step(s)
            routes.append(draw_topk(rng, 1, rows, p)[0])
        counts = np.zeros((steps_n, E), dtype=np.int32)
        for s, step in enumerate(routes):
            np.add.at(counts[s], step, 1)
        workloads[name] = {"routes": routes, "counts": counts, "rows": rows, "steps": steps_n}
    add("uniform_r8", lambda s: uni, 8, steps)
    add("hot1_r8", lambda s: hot1, 8, steps)
    add("zipf_r8", lambda s: zipf_p, 8, steps)
    add("hot16_r8", lambda s: hot16, 8, steps)
    add("uniform_r1", lambda s: uni, 1, steps)
    add("hot1_r1", lambda s: hot1, 1, steps)
    # moving hotspot among 4 experts, 12-step regimes
    def move_probs(s):
        p = np.full(E, 0.7 / (E - 1))
        p[(s // 12) % 4] = 0.3
        return p / p.sum()
    add("move4_r8", move_probs, 8, steps * 2)  # 96 steps
    # larger-row skew to expose compute vs read crossover
    add("hot1_r64", lambda s: hot1, 64, 16)
    return workloads


# ---- placement planners ----
def replica_assign(counts, R):
    """DeepInfer-style greedy per-step-peak replica choice on counts [S,E]."""
    copies = np.ones(E, dtype=np.int64)
    if R <= 0:
        return copies, 0.0
    # objective = sum_t max_e counts[t,e]/copies[e]
    counts_f = counts.astype(np.float64)
    obj = float((counts_f / copies[None, :]).max(axis=1).sum())
    for _ in range(R):
        loads = counts_f / copies[None, :]  # S,E
        top1_idx = loads.argmax(axis=1)
        top1 = loads.max(axis=1)
        tmp = loads.copy()
        tmp[np.arange(loads.shape[0]), top1_idx] = -1.0
        top2 = tmp.max(axis=1)
        excl = np.broadcast_to(top1[:, None], loads.shape).copy()
        excl[np.arange(loads.shape[0]), top1_idx] = top2
        added = counts_f / (copies[None, :] + 1)
        newmax = np.maximum(excl, added)
        objective = newmax.sum(axis=0)  # E
        objective[copies >= RANKS] = np.inf  # no two replicas of one expert on one rank
        e_best = int(np.argmin(objective))
        copies[e_best] += 1
        obj = float(objective[e_best])
    return copies, obj


def batch_greedy_place(vectors, weights, cap, refine=True, order=None, group=None):
    """vectors [P,S] per-slot per-step load; weights [P]; returns rank[P] (0..2).
    group (optional [P]) forbids two copies of one logical expert on one rank."""
    P, S = vectors.shape
    if order is None:
        order = np.argsort(-weights, kind="stable").tolist()
    else:
        order = list(order)
    loads = np.zeros((RANKS, S), dtype=np.float64)
    peaks = np.zeros(S, dtype=np.float64)
    occ = [0] * RANKS
    used = [set() for _ in range(RANKS)]
    rank_of = np.full(P, -1, dtype=np.int64)
    for idx in order:
        vec = vectors[idx]
        gi = None if group is None else int(group[idx])
        best_r = -1
        best_score = math.inf
        for r in range(RANKS):
            if occ[r] >= cap or (gi is not None and gi in used[r]):
                continue
            cand = np.maximum(peaks, loads[r] + vec)
            score = float(cand.sum())
            if score < best_score - 1e-12:
                best_score = score
                best_r = r
        if best_r < 0:
            best_r = int(np.argmin(occ))
        rank_of[idx] = best_r
        loads[best_r] += vec
        peaks = np.maximum(peaks, loads[best_r])
        occ[best_r] += 1
        if gi is not None:
            used[best_r].add(gi)
    # refine: single-slot moves until no strict decrease of sum_t max_r load (ties keep)
    if refine:
        def score():
            return float(loads.max(axis=0).sum())
        cur = score()
        for _ in range(8):
            improved = False
            for idx in range(P):
                r = int(rank_of[idx])
                vec = vectors[idx]
                best = None
                for r2 in range(RANKS):
                    if r2 == r or occ[r2] >= cap:
                        continue
                    old_r = loads[r].copy(); loads[r] -= vec
                    old_2 = loads[r2].copy(); loads[r2] += vec
                    sc = score()
                    if sc < cur - 1e-9:
                        best = (r2, sc, old_r, old_2)
                    loads[r] = old_r; loads[r2] = old_2
                    if best is not None:
                        break
                if best is not None:
                    r2, sc, _, _ = best
                    loads[r] -= vec; loads[r2] += vec
                    occ[r] -= 1; occ[r2] += 1; rank_of[idx] = r2
                    cur = sc; improved = True
            if not improved:
                break
        peaks = loads.max(axis=0)
    return rank_of, float(peaks.sum())


def plan_for(counts, R, kind):
    """Return dict: copies[E], slot_ranks[P], rep_ranks[E] (list), P."""
    S = counts.shape[0]
    if kind == "contiguous":
        copies = np.ones(E, dtype=np.int64)
        cmap = np.array([int(e * RANKS // E) for e in range(E)], dtype=np.int64)
        return {"kind": kind, "R": 0, "copies": copies, "slot_ranks": cmap,
                "slot_e": np.arange(E, dtype=np.int64),
                "slot_k": np.zeros(E, dtype=np.int64),
                "rep_ranks": [[int(cmap[e])] for e in range(E)], "P": E, "peak_obj": None, "cap": E // RANKS}
    if kind == "greedy_norep":
        copies = np.ones(E, dtype=np.int64)
        vec = counts.T.astype(np.float64)  # E,S
        w = vec.sum(axis=1)
        ranks, peak = batch_greedy_place(vec, w, E // RANKS)
        return {"kind": kind, "R": 0, "copies": copies, "slot_ranks": ranks,
                "slot_e": np.arange(E, dtype=np.int64),
                "slot_k": np.zeros(E, dtype=np.int64),
                "rep_ranks": [[int(ranks[e])] for e in range(E)], "P": E, "peak_obj": peak,
                "cap": E // RANKS}
    if kind == "elastic":
        assert R % RANKS == 0, "use multiples of 3 for equal capacity"
        copies, _ = replica_assign(counts, R)
        # slots: (e, replica k); vector = counts[:,e]/copies[e]
        slot_e = []
        slot_k = []
        for e in range(E):
            for k in range(int(copies[e])):
                slot_e.append(e); slot_k.append(k)
        P = len(slot_e)
        slot_e = np.array(slot_e, dtype=np.int64)
        slot_k = np.array(slot_k, dtype=np.int64)
        vec = (counts[:, slot_e].T.astype(np.float64) /
               copies[slot_e][:, None])
        w = vec.sum(axis=1)
        cap = math.ceil(P / RANKS)
        # place split vectors directly; order by logical expert total (base experts'
        # priority unchanged), copies adjacent. Then swap-refine top experts.
        tot = counts.sum(axis=0)
        order = sorted(range(P), key=lambda i: (-int(tot[slot_e[i]]), int(slot_e[i]), int(slot_k[i])))
        ranks, peak = batch_greedy_place(vec, w, cap, order=order, refine=False, group=slot_e)
        loads = np.zeros((RANKS, S), dtype=np.float64)
        groups_on = [set() for _ in range(RANKS)]
        for idx in range(P):
            r = int(ranks[idx])
            loads[r] += vec[idx]
            groups_on[r].add(int(slot_e[idx]))
        top = sorted(range(P), key=lambda i: (-int(tot[slot_e[i]]), int(slot_e[i]), int(slot_k[i])))[:160]
        def score():
            return float(loads.max(axis=0).sum())
        cur_score = score()
        for _ in range(3):
            improved = False
            for ai in range(len(top)):
                i = top[ai]; ri = int(ranks[i]); vi = vec[i]; gi = int(slot_e[i])
                for bi in range(ai + 1, len(top)):
                    j = top[bi]; rj = int(ranks[j]); gj = int(slot_e[j])
                    if ri == rj or gi == gj:
                        continue
                    if gj in groups_on[ri] or gi in groups_on[rj]:
                        continue
                    vj = vec[j]
                    old_ri, old_rj = loads[ri].copy(), loads[rj].copy()
                    loads[ri] = loads[ri] - vi + vj
                    loads[rj] = loads[rj] - vj + vi
                    sc = score()
                    if sc < cur_score - 1e-9:
                        ranks[i], ranks[j] = rj, ri
                        groups_on[ri].discard(gi); groups_on[ri].add(gj)
                        groups_on[rj].discard(gj); groups_on[rj].add(gi)
                        ri = rj; vi = vj; gi = gj
                        cur_score = sc; improved = True
                    else:
                        loads[ri] = old_ri; loads[rj] = old_rj
            if not improved:
                break
        peak = cur_score
        rep_ranks = [[] for _ in range(E)]
        for idx in range(P):
            rep_ranks[int(slot_e[idx])].append(int(ranks[idx]))
        return {"kind": kind, "R": R, "copies": copies, "slot_ranks": ranks,
                "slot_e": slot_e, "slot_k": slot_k, "rep_ranks": rep_ranks,
                "P": P, "peak_obj": peak, "cap": cap}
    raise ValueError(kind)


def evaluate_plan(plan, counts, rows, link_bw=20e9, bw=300e9, tflops=20e12):
    """Per-step metrics over a workload's counts [S,E]."""
    S = counts.shape[0]
    reps = plan["rep_ranks"]
    max_routes = []
    max_read = []
    sum_read = []
    peer_tx_max = []
    owner_routes = np.zeros((S, RANKS), dtype=np.int64)
    active_slots = np.zeros((S, RANKS), dtype=np.int64)
    wire_exact = []
    for s in range(S):
        c = counts[s]
        step_rank_load = [0, 0, 0]
        slot_seen = [set(), set(), set()]
        rr = np.zeros(RANKS, dtype=np.int64)
        for e in sorted(np.flatnonzero(c), key=lambda z: (len(reps[int(z)]) > 1, int(z))):
            k = int(c[e])
            pmap = reps[int(e)]
            if len(pmap) == 1:
                r = pmap[0]
                rr[r] += k
                slot_seen[r].add((int(e), r))
                continue
            # deterministic per-route water-fill: route by route to replica with
            # (lowest cumulative step rank load, rank), batched until next catches up.
            left = k
            tmp = {q: 0 for q in pmap}
            while left > 0:
                q = min(pmap, key=lambda z: (rr[z] + tmp[z], z))
                others = [rr[z] + tmp[z] for z in pmap if z != q]
                nxt = min(others) if others else rr[q] + tmp[q]
                take = min(left, max(1, nxt - (rr[q] + tmp[q]) + 1))
                tmp[q] += take
                left -= take
            for q, v in tmp.items():
                rr[q] += v
                if v:
                    slot_seen[q].add((int(e), q))
        owner_routes[s] = rr
        for r in range(RANKS):
            active_slots[s, r] = len(slot_seen[r])
        reads = active_slots[s] * EXPERT_BYTES + SHARED_SLICE_BYTES
        max_read.append(int(reads.max()))
        sum_read.append(int(reads.sum()))
        max_routes.append(int(rr.max()))
        # wire tx per rank (bytes) in one layer step:
        # TP: 2 peers * rows*H*4 (fp32 partial), per rank
        tp_tx = 2 * rows * H * 4
        # EP master=0: x bf16 to nonempty other owners + broadcast bf16 to 2 + shared gather (r1,r2 send fp32)
        ep_tx = np.zeros(RANKS, dtype=np.float64)
        ep_pre_tx = np.zeros(RANKS, dtype=np.float64)
        nonempty = [r for r in range(RANKS) if rr[r] > 0]
        others_needed = [r for r in nonempty if r != 0]
        ep_tx[0] += len(others_needed) * rows * H * 2 + 2 * rows * H * 2
        ep_pre_tx[0] += len(others_needed) * rows * H * 2 + 2 * rows * H * 2
        for r in (1, 2):
            ep_tx[r] += rows * H * 4  # shared slice fp32 to master
            ep_tx[r] += rr[r] * ROUTE_REC_BYTES  # 3 fp32 slices per owned route
            ep_pre_tx[r] += rows * H * 4
            ep_pre_tx[r] += rr[r] * H * 4  # 1 pre-reduced fp32 vector (inexact order)
        # routes owned by master are local; route records returned by others as above
        wire_exact.append((max(tp_tx, ep_tx.max()), tp_tx, float(ep_tx.max()), float(ep_tx.sum()),
                           float(ep_pre_tx.max())))
    # compute per-rank routes: TP each rank routes_total/3 (exact 1/3 slice of every route)
    total_routes = counts.sum(axis=1)
    tp_rank_routes = total_routes / 3.0
    ep_peak_routes = np.array(max_routes)
    ep_mean_routes = owner_routes.mean(axis=1)
    # active read: TP = distinct active experts globally * slice bytes + shared slice
    distinct = (counts > 0).sum(axis=1)
    tp_read = distinct * EXPERT_SLICE_BYTES + SHARED_SLICE_BYTES
    tp_wire = 2 * rows * H * 4
    ep_wire = np.array([w[2] for w in wire_exact])  # max rank tx
    ep_pre_wire = np.array([w[4] for w in wire_exact])
    def times(read, routes, wire):
        # routes array per-step load of bottleneck rank; all layers x40
        rd = read * L / bw
        comp = routes * FLOPS_ROUTE * L / tflops
        wr = wire * L / link_bw
        serial = float(np.mean(np.maximum(rd, comp) + wr))
        overlap = float(np.mean(np.maximum(np.maximum(rd, comp), wr)))
        return serial * 1e3, overlap * 1e3
    tp_ms_serial, tp_ms_ov = times(tp_read, tp_rank_routes, np.full(S, tp_wire))
    ep_ms_serial, ep_ms_ov = times(np.array(max_read), np.array(max_routes), ep_wire)
    ep_pre_ms_serial, ep_pre_ms_ov = times(np.array(max_read), np.array(max_routes), ep_pre_wire)
    return {
        "peak_routes_mean": float(ep_peak_routes.mean()),
        "routes_total_mean": float(total_routes.mean()),
        "peak_over_mean": float((ep_peak_routes / np.maximum(ep_mean_routes, 1e-9)).mean()),
        "max_read_bytes_mean": float(np.mean(max_read)),
        "sum_read_bytes_mean": float(np.mean(sum_read)),
        "max_read_over_tp": float(np.mean(max_read) / np.mean(tp_read)),
        "max_read_MB_layer": float(np.mean(max_read) / 1e6),
        "tp_read_MB_layer": float(np.mean(tp_read) / 1e6),
        "active_slots_mean": float(active_slots.sum(axis=1).mean()),
        "distinct_experts_mean": float(distinct.mean()),
        "wire_max_B_step": float(np.mean(ep_wire)),
        "wire_prered_max_B_step": float(np.mean(ep_pre_wire)),
        "wire_total_B_step": float(np.mean([w[3] for w in wire_exact])),
        "tp_wire_B_step": float(tp_wire),
        "tp_ms_serial": tp_ms_serial, "tp_ms_overlap": tp_ms_ov,
        "ep_ms_serial": ep_ms_serial, "ep_ms_overlap": ep_ms_ov,
        "ep_prered_ms_serial": ep_pre_ms_serial, "ep_prered_ms_overlap": ep_pre_ms_ov,
    }


def placement_study(workloads):
    rows = []
    plans_cache = {}
    for wname, w in workloads.items():
        counts = w["counts"]
        if wname in ("uniform_r8", "hot1_r8", "zipf_r8", "hot16_r8", "move4_r8"):
            pass
        for kind, R in (("contiguous", 0), ("greedy_norep", 0), ("elastic", 3), ("elastic", 6), ("elastic", 12)):
            key = (wname, kind, R)
            plan = plan_for(counts, R, kind)
            m = evaluate_plan(plan, counts, w["rows"])
            mem_extra = R * EXPERT_BYTES * L / 1e9  # cluster GB
            m.update({"workload": wname, "kind": kind, "R": R,
                      "mem_extra_GB": mem_extra,
                      "cap": plan.get("cap"), "P": plan["P"]})
            rows.append(m)
    return rows


# ---- bounded reorder-buffer arrival simulation ----
def buffer_study(workloads, link_bw=20e9, bw=300e9, tflops=20e12):
    """Simulate per-layer one step rows=8 on zipf_r8 with elastic R=3 (or R=0), measure
    worst-case reorder buffer occupancy (records per row) and stall at caps."""
    w = workloads["zipf_r8"]
    counts = w["counts"]
    plan = plan_for(counts, 3, "elastic")
    reps = plan["rep_ranks"]
    rows = w["rows"]
    # pick a mid step; build per-expert route rows list
    step = 20
    routes = w["routes"][step]
    per_exp = {}
    for i, e in enumerate(routes):
        per_exp.setdefault(e, []).append((i // TOPK, i % TOPK))
    # assign replica per route deterministically (lowest replica rank load then rank)
    rank_load = [0, 0, 0]
    owner_of_route = {}
    for e in sorted(per_exp):
        for (row, slot) in per_exp[e]:
            pmap = reps[e]
            r = min(pmap, key=lambda q: (rank_load[q], q))
            rank_load[r] += 1
            owner_of_route[(row, slot, e)] = r
    # owner service: sort active slot ids; each slot = read time + routes compute
    slot_service = {}
    for r in range(RANKS):
        active = {}
        for e in sorted(per_exp):
            for (row, slot) in per_exp[e]:
                if owner_of_route[(row, slot, e)] == r:
                    active.setdefault(e, 0)
                    active[e] += 1
        t = 0.0
        for e in sorted(active):
            t += EXPERT_BYTES / bw + active[e] * FLOPS_ROUTE / tflops
            slot_service[(r, e)] = t
    # arrival per route: service done + return link time serialized (route 61KB at link)
    ret_tx = {r: 0.0 for r in range(RANKS)}
    arrivals = {}
    for e in sorted(per_exp):
        for (row, slot) in per_exp[e]:
            r = owner_of_route[(row, slot, e)]
            base = slot_service[(r, e)]
            ret_tx[r] += ROUTE_REC_BYTES / link_bw
            arrivals[(row, slot, e)] = base + ret_tx[r]
    # per row: sorted expert ids; expected order
    row_routes = {}
    for row in range(rows):
        rr = routes[row * TOPK:(row + 1) * TOPK]
        row_routes[row] = sorted(rr)
    high = []
    max_occ_total = 0
    for row in range(rows):
        evs = sorted((arrivals[(row, slot, e)], e)
                     for slot, e in enumerate(routes[row * TOPK:(row + 1) * TOPK]))
        expected = row_routes[row]
        have = []
        next_i = 0
        mx = 0
        for t, e in evs:
            have.append(e)
            while next_i < len(expected) and expected[next_i] in have:
                have.remove(expected[next_i])
                next_i += 1
            mx = max(mx, len(have))
        high.append(mx)
        max_occ_total += mx
    # cap check: arrivals beyond cap backpressure (kept; counted) vs silent drop
    total_stalls = {cap: 0 for cap in range(1, TOPK + 1)}
    for cap in range(1, TOPK + 1):
        stalls = 0
        for row in range(rows):
            evs = sorted((arrivals[(row, slot, e)], e) for slot, e in enumerate(routes[row * TOPK:(row + 1) * TOPK]))
            expected = row_routes[row]
            have = []
            next_i = 0
            for t, e in evs:
                have.append(e)
                while next_i < len(expected) and expected[next_i] in have:
                    have.remove(expected[next_i])
                    next_i += 1
                if len(have) > cap:
                    # backpressure: record waits (keep in have) -> counted event
                    stalls += 1
        total_stalls[cap] = stalls
    worst = TOPK - 1
    # reverse arrival order stress: worst case for reorder buffer is TOPK-1 slots
    remp = []
    rv_caps = {cap: 0 for cap in range(1, TOPK + 1)}
    for row in range(rows):
        expected = sorted(routes[row * TOPK:(row + 1) * TOPK])
        have = []
        next_i = 0
        mx = 0
        for e in reversed(expected):
            have.append(e)
            while next_i < len(expected) and expected[next_i] in have:
                have.remove(expected[next_i]); next_i += 1
            mx = max(mx, len(have))
        remp.append(mx)
        for cap in rv_caps:
            if mx > cap:
                rv_caps[cap] += 1
    # chunked memory bound for exact protocol: W rows * (TOPK-1) records
    return {
        "rows": rows, "step": step, "rank_route_load": rank_load,
        "per_row_high_water": high, "max_occ_total": max_occ_total,
        "cap_stall_events": total_stalls,
        "reverse_order_per_row": remp, "reverse_cap_shortfall_rows": rv_caps,
        "worst_cap_per_row": worst,
        "record_bytes": ROUTE_REC_BYTES,
        "chunk64_max_MB": 64 * worst * ROUTE_REC_BYTES / 1e6,
        "full4096_max_MB": 4096 * worst * ROUTE_REC_BYTES / 1e6,
        "per_row_bound_MB": worst * ROUTE_REC_BYTES / 1e6,
    }


# ---- moving hotspot / swap cost / CPU-lane controls ----
def swap_and_cpu_study(workloads, link_bw=20e9, bw=300e9, tflops=20e12, period=12):
    w = workloads["move4_r8"]
    counts = w["counts"]
    S = counts.shape[0]
    # oracle global
    po = plan_for(counts, 3, "elastic")
    mo = evaluate_plan(po, counts, 8, link_bw, bw, tflops)
    # static from first period
    p0 = plan_for(counts[:period], 3, "elastic")
    m0 = evaluate_plan(p0, counts, 8, link_bw, bw, tflops)
    # periodic: replan each period from the previous window; count changed slot owners
    def slot_map(plan):
        m = {}
        for idx in range(plan["P"]):
            m[(int(plan["slot_e"][idx]), int(plan["slot_k"][idx]))] = int(plan["slot_ranks"][idx])
        return m
    plan = plan_for(counts[:period], 3, "elastic")
    moves = 0
    block_reads = []
    block_ms = []
    for start in range(0, S, period):
        seg = counts[start:start + period]
        m = evaluate_plan(plan, seg, 8, link_bw, bw, tflops)
        block_reads.append(m["max_read_MB_layer"])
        block_ms.append(m["ep_ms_serial"])
        if start + period < S:
            newp = plan_for(counts[start:start + period], 3, "elastic")
            cm = slot_map(plan); nm = slot_map(newp)
            for k, v in nm.items():
                if k in cm and cm[k] != v:
                    moves += 1
            plan = newp
    move_ms_total = moves * EXPERT_BYTES * L / link_bw * 1e3
    per_step_saved_ms = (m0["ep_ms_serial"] - mo["ep_ms_serial"])
    # CPU-free check on static no-replica hotspot: peak/mean and offload fraction
    pc = plan_for(counts, 0, "greedy_norep")
    mc = evaluate_plan(pc, counts, 8, link_bw, bw, tflops)
    peak = mc["peak_routes_mean"]; mean = mc["routes_total_mean"] / 3.0
    alpha = max(0.0, (peak - mean) / max(peak, 1e-9))
    route_gpu_ms = FLOPS_ROUTE / tflops * 1e3
    cpu_lane_ms = alpha * mc["routes_total_mean"] * route_gpu_ms * 2.64 * L
    # mispredicted placement: plan built on hot1 profile, deployed on moving trace
    ptrain = plan_for(workloads["hot1_r8"]["counts"], 6, "elastic")
    m_bad = evaluate_plan(ptrain, counts, 8, link_bw, bw, tflops)
    pgood = plan_for(counts, 0, "greedy_norep")
    m_good = evaluate_plan(pgood, counts, 8, link_bw, bw, tflops)
    return {
        "oracle_ms": mo["ep_ms_serial"], "static_ms": m0["ep_ms_serial"],
        "periodic_ms": float(np.mean(block_ms)),
        "oracle_max_read_MB": mo["max_read_MB_layer"],
        "static_max_read_MB": m0["max_read_MB_layer"],
        "periodic_max_read_MB": float(np.mean(block_reads)),
        "moves_total_periodic": moves, "move_ms_total": move_ms_total,
        "static_to_oracle_saved_ms_per_step": per_step_saved_ms,
        "greedy_norep_peak": peak, "mean": mean, "cpu_offload_fraction": alpha,
        "cpu_lane_extra_ms_per_step": cpu_lane_ms,
        "kt_cpu_gpu_ratio": 2.64,  # ktransformers placement.py defaults 6.6e-6/2.5e-6
        "mispred_hot1plan_on_move4_ms": m_bad["ep_ms_serial"],
        "mispred_local_greedy_ms": m_good["ep_ms_serial"],
        "mispred_penalty_pct": 100.0 * (m_bad["ep_ms_serial"] / m_good["ep_ms_serial"] - 1.0),
    }


def sensitivity(workloads, params=None):
    """TP vs EP(best elastic R in 0/3/6/12) predicted ms/step over bw/link grid."""
    w = workloads["zipf_r8"]
    counts = w["counts"]
    plans = {("tp",): None}
    for R in (0, 3, 6, 12):
        plans[("ep", R)] = plan_for(counts, R, "greedy_norep" if R == 0 else "elastic")
    out = []
    for link_gbps in (5, 10, 20, 40):
        for bw_gbs in (150, 300, 600):
            link = link_gbps * 1e9; bw = bw_gbs * 1e9
            res = {}
            for key, p in plans.items():
                if key[0] == "tp":
                    m = evaluate_plan(plan_for(counts, 0, "contiguous"), counts, 8, link, bw, 20e12)
                    res["tp"] = (m["tp_ms_serial"], m["tp_ms_overlap"], m["max_read_MB_layer"])
                else:
                    m = evaluate_plan(p, counts, 8, link, bw, 20e12)
                    res[f"ep{key[1]}"] = (m["ep_ms_serial"], m["ep_ms_overlap"], m["max_read_MB_layer"])
            best_r = min((k for k in res if k.startswith("ep")), key=lambda k: res[k][0])
            out.append({"link_GBs": link_gbps, "hbm_GBs": bw_gbs,
                        "tp_ms": res["tp"][0], "ep_best": best_r,
                        "ep_ms": res[best_r][0], "speedup": res["tp"][0] / res[best_r][0],
                        "tp_read_MB": res["tp"][2], "ep_read_MB": res[best_r][2],
                        "tp_ms_overlap": res["tp"][1], "ep_ms_overlap": res[best_r][1]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    num = numeric_tests(seed=args.seed)
    workloads = make_workloads(seed=7, steps=48)
    pl = placement_study(workloads)
    buf = buffer_study(workloads)
    sc = swap_and_cpu_study(workloads)
    sens = sensitivity(workloads)
    # compact report
    print("== constants ==")
    print(f"H={H} I={I_TOT} E={E} topk={TOPK} L={L} slice={SLICE_I} "
          f"expert_bytes={EXPERT_BYTES} slice_bytes={EXPERT_SLICE_BYTES} shared={SHARED_BYTES} "
          f"route_rec={ROUTE_REC_BYTES} flops_route={FLOPS_ROUTE}")
    print("== numeric order ==")
    print(json.dumps(num, sort_keys=True))
    print("== placement (per-layer per-step; link=20GB/s HBM=300GB/s eff=20TF/s) ==")
    hdr = ("workload kind R P cap memGB peakR readMB readTP sumMB peak/read slots dist "
           "wireKB preWKB tpWKB tp_ms ep_ms epPre_ms").split()
    print(" ".join(f"{h:>9}" for h in hdr))
    for m in pl:
        if m["workload"] in ("uniform_r8", "hot1_r8", "zipf_r8", "hot16_r8", "move4_r8",
                             "hot1_r1", "hot1_r64"):
            print(" ".join(f"{v:>9}" if isinstance(v, str) else
                           f"{v:9.2f}" if isinstance(v, float) else f"{v:9d}"
                           for v in (m["workload"], m["kind"], m["R"], m["P"],
                                     m["cap"] if m["cap"] is not None else -1,
                                     m["mem_extra_GB"], m["peak_routes_mean"],
                                     m["max_read_MB_layer"], m["tp_read_MB_layer"],
                                     m["sum_read_bytes_mean"] / 1e6,
                                     m["max_read_over_tp"], m["active_slots_mean"],
                                     m["distinct_experts_mean"],
                                     m["wire_max_B_step"] / 1e3,
                                     m["wire_prered_max_B_step"] / 1e3,
                                     m["tp_wire_B_step"] / 1e3,
                                     m["tp_ms_serial"], m["ep_ms_serial"],
                                     m["ep_prered_ms_serial"])))
    print("== buffer (zipf_r8 elastic R=3 step20 rows=8) ==")
    print(json.dumps(buf, sort_keys=True))
    print("== moving hotspot + CPU lane control ==")
    print(json.dumps(sc, sort_keys=True))
    print("== sensitivity zipf_r8 (serial ms/step; best EP R) ==")
    for row in sens:
        print(f"link {row['link_GBs']:>2} GB/s HBM {row['hbm_GBs']:>3} GB/s: "
              f"TP {row['tp_ms']:.2f} ms (ov {row['tp_ms_overlap']:.2f}) "
              f"{row['ep_best']} {row['ep_ms']:.2f} ms (ov {row['ep_ms_overlap']:.2f}) "
              f"x{row['speedup']:.2f} readTP/EP {row['tp_read_MB']:.1f}/{row['ep_read_MB']:.1f} MB")
    if args.json:
        blob = json.dumps({"numeric": num, "placement": pl, "buffer": buf,
                           "swap_cpu": sc, "sensitivity": sens}, sort_keys=True).encode()
        print("RESULT_SHA256", hashlib.sha256(blob).hexdigest())
    else:
        blob = repr((num, pl, buf, sc, sens)).encode()
        print("RESULT_SHA256", hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    main()
