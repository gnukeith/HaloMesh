#!/usr/bin/env python3
"""Host CPU speculative-decoding ablation model for HaloMesh DSpine2 and DFly2.

Models:
  * current DFly2 / DSpine2 policy (exact SeqState EMA/backoff port,
    Dinkelbach min_cum_prob port, 4-gram ngram, hybrid row cap 16, linear chain)
  * per-session EV-optimal adaptive K_i with depth hazard EMAs
  * SAM + prompt/repo prefix-tree hybrid fused with neural proposals
  * top-2 branching tree verification on low-margin early depths
  * optimized draft cost: unified greedy/sampled groups, GPU shortlist,
    zero-host-sync depth loop, sparse Q sampled shortlist

Every step returns a StepAccounting with disjoint buckets:
    total_ms = draft_ms + verify_ms + rollback_ms
where draft_ms = d_layer + d_head + d_tail + d_sync + d_rdma + d_other.
waste_ms is a memo subset of verify_ms (verify_row_ms * rejected rows).
All ms are simulator units calibrated against documented b8 step shape
(solo DSpine2 ~90ms for 9 rows, S=8 prose DFly2 ~111ms vs 71ms base, ~-14%).
Nothing here is a device measurement; REPORT.md labels L1/L2 per item.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import random
from collections import deque
from typing import Iterable, Sequence


# --------------------------------------------------------------------------
# Exact host ports of pinned policy code
# --------------------------------------------------------------------------

def dinkelbach_ratio(active_streams: int) -> float:
    """Port of dspine2_stream_min_cum_prob multiplier (dspine2.cpp:441-467)."""
    k_experts, k_topk, k_layers = 384, 6, 40
    alpha = 0.5303
    shared_eq = 14505089344.0 / (float(k_layers) * 18800640.0)
    step_p = (float(k_topk) * (1.0 - alpha)) / float(k_experts)

    def u_batch(s: int, m: float) -> float:
        u_seq = k_experts - (k_experts - k_topk) * math.pow(1.0 - step_p, m - 1.0)
        return k_experts * (1.0 - math.pow(1.0 - u_seq / k_experts, float(s)))

    def theta(s: int) -> float:
        u1, u2 = u_batch(s, 4.0), u_batch(s, 5.0)
        return (u2 - u1) / (shared_eq + u2)

    t1 = theta(1)
    best = t1
    for s in range(2, min(active_streams, 16) + 1):
        best = max(best, theta(s))
    return best / t1


def stream_min_cum_prob(base: float, active_streams: int) -> float:
    if not (base > 0.0) or not math.isfinite(base):
        return 0.0
    clamped = min(base, 1.0)
    if active_streams <= 1:
        return clamped
    return min(1.0, clamped * dinkelbach_ratio(active_streams))


@dataclasses.dataclass
class SeqCtrl:
    """SeqState fields runtime_internal.hpp:622-674 (identical in both trees)."""

    ema_accept: float = 3.0
    suffix_hit: bool = False
    reject_streak: int = 0
    backoff_steps: int = 0
    # adaptive per-depth state (new)
    hit_ema: list[float] = dataclasses.field(default_factory=list)
    hit_n: list[int] = dataclasses.field(default_factory=list)
    sel_ema: list[float] = dataclasses.field(default_factory=list)

    def backed_off(self) -> bool:
        return self.reject_streak >= 3 or (self.reject_streak > 0 and self.ema_accept < 1.25)

    def observe(self, rows: int, emitted: int) -> None:
        if rows <= 1:
            if self.backed_off() and self.backoff_steps < 65535:
                self.backoff_steps += 1
            return
        accepted_any = emitted > 1
        if accepted_any:
            self.reject_streak = 0
            self.backoff_steps = 0
        else:
            self.reject_streak = min(65535, self.reject_streak + 1)
            self.backoff_steps = 0
        if rows == 2 and emitted == rows and self.ema_accept > 2.0:
            pass  # censored perfect one-draft, skip EMA update
        else:
            self.ema_accept += 0.25 * (float(emitted) - self.ema_accept)
            if accepted_any and self.ema_accept < 1.25:
                self.ema_accept = 1.25
        # adaptive depth hazard update: emitted-1 accepted drafts prefix
        acc = max(0, emitted - 1)
        k = rows - 1
        if len(self.hit_ema) < k:
            self.hit_ema.extend([0.35] * (k - len(self.hit_ema)))
            self.hit_n.extend([0] * (k - len(self.hit_n)))
        for d in range(k):
            hit = 1.0 if d < acc else 0.0
            self.hit_ema[d] = 0.65 * self.hit_ema[d] + 0.35 * hit
            self.hit_n[d] += 1

    def draft_cap(self, active: int, adaptive: bool = True, max_active: int = 3,
                  multi_k: int = 2, engine_k: int = 8, block: int = 8) -> int:
        if not adaptive or active <= 1:
            return 512
        probe_due = self.backoff_steps % 4 == 3
        if self.suffix_hit:
            if self.backed_off():
                return 1 if probe_due else 0
            return 512 if active <= max_active else 16
        if active > max_active:
            return 0
        limit = min(block, multi_k)
        if limit == 0:
            return 0
        if self.backed_off():
            return 1 if probe_due else 0
        if self.ema_accept < 1.75:
            return min(limit, 1)
        if self.ema_accept <= 2.3:
            return min(limit, 2)
        return min(limit, max(2, int(self.ema_accept * 2.0)))


def current_prefix_k(k_cap: int, p_seq: Sequence[float], threshold: float) -> int:
    """Port of dspine2_pass1_prefix_lengths/greedy stop (dspine2.cpp:382-439).

    cum = 1; for j in 0..k_cap-1: cum *= p_seq[j]; chosen=j+1; if cum<thresh break.
    """
    if k_cap <= 0:
        return 0
    if not (threshold > 0.0):
        return k_cap
    cum = 1.0
    chosen = 1
    for j in range(k_cap):
        cum *= max(1e-9, p_seq[j])
        chosen = j + 1
        if cum < threshold:
            break
    return chosen


# --------------------------------------------------------------------------
# SAM + prompt/repo prefix tree
# --------------------------------------------------------------------------

class SuffixAutomaton:
    """O(1) amortized append, <=2*n states, exact longest repeated suffix copy.

    first_pos is the 1-based end offset of the earliest occurrence.
    """

    __slots__ = ("nexts", "link", "length", "first_pos", "last", "data")

    def __init__(self) -> None:
        self.nexts: list[dict[int, int]] = [{}]
        self.link = [-1]
        self.length = [0]
        self.first_pos = [0]
        self.last = 0
        self.data: list[int] = []

    @property
    def states(self) -> int:
        return len(self.nexts)

    def extend(self, token: int) -> None:
        self.data.append(int(token))
        n = len(self.data)
        cur = len(self.nexts)
        self.nexts.append({})
        self.length.append(self.length[self.last] + 1)
        self.link.append(0)
        self.first_pos.append(n)
        p = self.last
        while p >= 0 and token not in self.nexts[p]:
            self.nexts[p][token] = cur
            p = self.link[p]
        if p < 0:
            self.link[cur] = 0
        else:
            q = self.nexts[p][token]
            if self.length[p] + 1 == self.length[q]:
                self.link[cur] = q
            else:
                clone = len(self.nexts)
                self.nexts.append(dict(self.nexts[q]))
                self.length.append(self.length[p] + 1)
                self.link.append(self.link[q])
                self.first_pos.append(self.first_pos[q])
                while p >= 0 and self.nexts[p].get(token) == q:
                    self.nexts[p][token] = clone
                    p = self.link[p]
                self.link[q] = clone
                self.link[cur] = clone
        self.last = cur

    def longest_previous_occurrence(self, min_len: int = 1, max_copy: int = 64
                                    ) -> tuple[int, int, list[int]]:
        """Return (match_len, prev_end, continuation) for current suffix."""
        n = len(self.data)
        state = self.last
        while state > 0 and self.first_pos[state] >= n:
            state = self.link[state]
        if state <= 0:
            return 0, 0, []
        mlen = min(self.length[state], self.first_pos[state])
        if mlen < min_len:
            return 0, 0, []
        end = self.first_pos[state]
        cont = [int(t) for t in self.data[end:min(n, end + max_copy)]]
        return mlen, end, cont


class PromptRepoPrefixTree:
    """Shared prefix tree over prompt + repo token streams (per scope cache)."""

    def __init__(self) -> None:
        self.root: dict = {}
        self.ends: dict[int, list[int]] = {}  # node id -> counts? simple

    def build(self, streams: Iterable[Sequence[int]]) -> None:
        self.root = {}
        for s in streams:
            node = self.root
            for tok in s:
                node = node.setdefault(int(tok), {})
            node.setdefault(-1, {})  # end marker

    def extend_suffix(self, history: Sequence[int], min_len: int = 2,
                      max_ext: int = 16) -> tuple[int, list[int]]:
        """Longest suffix of history that is a prefix path in the tree."""
        if not history or not self.root:
            return 0, []
        best_mlen, best_ext = 0, []
        n = len(history)
        for start in range(max(0, n - 32), n):
            node = self.root
            ok = True
            for i in range(start, n):
                nxt = node.get(int(history[i]))
                if nxt is None:
                    ok = False
                    break
                node = nxt
            if not ok:
                continue
            mlen = n - start
            if mlen < min_len:
                continue
            ext: list[int] = []
            cur = node
            while len(ext) < max_ext:
                key = None
                for k in cur.keys():
                    if k != -1:
                        key = k
                        break
                if key is None:
                    break
                ext.append(int(key))
                cur = cur[key]
            score = mlen + len(ext)
            if score > best_mlen + len(best_ext):
                best_mlen = mlen
                best_ext = ext
        return best_mlen, best_ext


def brute_sam_verdict(data: Sequence[int], min_len: int = 1) -> tuple[int, int, list[int]]:
    """Brute force longest suffix match + continuation for tests."""
    n = len(data)
    best = (0, 0, [])
    for mlen in range(min(n - 1, 64), 0, -1):
        needle = data[n - mlen:n]
        for start in range(0, n - mlen):
            if list(data[start:start + mlen]) == list(needle):
                cont = []
                p = start + mlen
                while p < n and len(cont) < 64:
                    cont.append(int(data[p]))
                    p += 1
                if mlen >= min_len and (mlen + len(cont), mlen) > (best[0] + len(best[2]), best[0]):
                    best = (mlen, start, cont[:64])
                    break
        if best[0]:
            break
    return best


# --------------------------------------------------------------------------
# Cost model and profiles
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class CostModel:
    target_fixed_ms: float = 55.0
    target_seq_ms: float = 1.5
    target_row_ms: float = 0.75
    rollback_fixed_ms: float = 0.25
    rollback_row_ms: float = 0.06
    # DSpine2 draft
    ds2_backbone_fixed: float = 10.0
    ds2_backbone_row: float = 0.20
    ds2_entry_rdma: float = 0.7
    ds2_spine_sync: float = 0.25
    ds2_spine_rdma: float = 0.35
    ds2_spine_host: float = 0.08
    ds2_pass1_head_row: float = 0.06
    ds2_pass1_head_row_shortlist: float = 0.015
    ds2_pass1_sync: float = 0.30
    ds2_pass1_rdma: float = 0.35
    ds2_pass1_merge_row: float = 0.003
    ds2_tail_fixed: float = 0.85
    ds2_tail_slot: float = 0.18
    ds2_tail_sync: float = 0.15
    ds2_tail_rdma: float = 0.22
    ds2_agree_rdma: float = 0.18
    ds2_hybrid_rdma: float = 0.20
    ds2_split_frac: float = 0.55
    # DFly2 draft
    df_backbone_fixed: float = 8.5
    df_backbone_row: float = 0.10
    df_project_base: float = 0.50
    df_anchors_rdma: float = 0.35
    df_shortlist_head: float = 1.20
    df_full_head_depth: float = 1.70
    df_cand_dense_fixed: float = 0.04
    df_cand_dense_slot: float = 0.010
    df_proj_fixed: float = 0.55
    df_proj_slot: float = 0.05
    df_attn_fixed: float = 0.25
    df_attn_slot: float = 0.020
    df_down_rdma_fixed: float = 0.42
    df_down_rdma_slot: float = 0.022
    df_embed_rdma_fixed: float = 0.42
    df_embed_rdma_slot: float = 0.022
    df_host_dist_slot: float = 0.10
    df_greedy_sync: float = 0.10
    df_greedy_pick_rdma: float = 0.14
    df_sampled_sync: float = 0.24
    df_sampled_rdma: float = 0.36
    df_split_frac: float = 0.55


@dataclasses.dataclass(frozen=True)
class Profile:
    name: str
    p_depth: tuple[float, ...]  # target top1 prob by depth
    sam_pmf: tuple[tuple[int, float], ...]
    sam_copy_p: float = 0.94
    tree_second_factor: float = 0.72
    dfly_skill: tuple[float, ...] = (0.85, 0.55, 0.50, 0.48, 0.46, 0.45, 0.44, 0.43)
    ds2_skill: float = 0.98


PROFILES: dict[str, Profile] = {
    "unfamiliar_code": Profile(
        "unfamiliar_code",
        (0.88, 0.80, 0.73, 0.67, 0.62, 0.57, 0.53, 0.50),
        ((0, 0.72), (1, 0.08), (2, 0.07), (3, 0.05), (6, 0.05), (12, 0.02), (24, 0.01)),
        sam_copy_p=0.95,
    ),
    "prose_chat": Profile(
        "prose_chat",
        (0.55, 0.42, 0.33, 0.27, 0.23, 0.20, 0.18, 0.16),
        ((0, 0.92), (1, 0.04), (2, 0.03), (4, 0.01)),
        sam_copy_p=0.92,
        dfly_skill=(0.68, 0.42, 0.38, 0.36, 0.35, 0.34, 0.33, 0.32),
    ),
    "math_reasoning": Profile(
        "math_reasoning",
        (0.74, 0.64, 0.56, 0.50, 0.45, 0.41, 0.38, 0.35),
        ((0, 0.86), (1, 0.05), (2, 0.04), (3, 0.03), (4, 0.02)),
        sam_copy_p=0.93,
    ),
    "debug_agentic": Profile(
        "debug_agentic",
        (0.76, 0.66, 0.58, 0.52, 0.47, 0.43, 0.40, 0.37),
        ((0, 0.58), (1, 0.10), (2, 0.08), (3, 0.07), (5, 0.07), (9, 0.06), (18, 0.04)),
        sam_copy_p=0.95,
    ),
    "repetitive_edit": Profile(
        "repetitive_edit",
        (0.92, 0.88, 0.84, 0.80, 0.77, 0.74, 0.71, 0.68),
        ((0, 0.12), (2, 0.06), (4, 0.10), (8, 0.22), (16, 0.30), (32, 0.20)),
        sam_copy_p=0.96,
    ),
}


def draw_sam_len(profile: Profile, rng: random.Random) -> int:
    r = rng.random()
    acc = 0.0
    for length, prob in profile.sam_pmf:
        acc += prob
        if r <= acc:
            return length
    return profile.sam_pmf[-1][0]


@dataclasses.dataclass
class ArmSpec:
    name: str
    engine: str = "none"  # none|dspine2|dfly
    policy: str = "current"  # current|adaptive
    sam: bool = False
    sam_min_len: int = 1
    sam_prefer_whole: bool = False
    hybrid_cap: int = 16  # total rows across group (current) or per-slot if sam_per_slot
    sam_per_slot_cap: int = 15
    tree: bool = False
    shortlist_fix: bool = False
    sampled_shortlist: bool = False
    unified_groups: bool = True
    zero_sync: bool = False
    pass1_shortlist: bool = False
    full_head_depth1: bool = False


ARMS: dict[str, ArmSpec] = {
    "base": ArmSpec("base", engine="none"),
    # DSpine2
    "ds2_cur": ArmSpec("ds2_cur", engine="dspine2", policy="current"),
    "ds2_adaptive": ArmSpec("ds2_adaptive", engine="dspine2", policy="adaptive"),
    "ds2_adaptive_sam": ArmSpec("ds2_adaptive_sam", engine="dspine2", policy="adaptive",
                                sam=True, sam_min_len=1, sam_prefer_whole=True,
                                hybrid_cap=10**9, sam_per_slot_cap=15),
    "ds2_full": ArmSpec("ds2_full", engine="dspine2", policy="adaptive",
                        sam=True, sam_min_len=1, sam_prefer_whole=True,
                        hybrid_cap=10**9, sam_per_slot_cap=15, tree=True,
                        unified_groups=True, zero_sync=True, pass1_shortlist=True),
    # DFly2
    "dfly_cur": ArmSpec("dfly_cur", engine="dfly", policy="current"),
    "dfly_adaptive": ArmSpec("dfly_adaptive", engine="dfly", policy="adaptive"),
    "dfly_fix": ArmSpec("dfly_fix", engine="dfly", policy="adaptive",
                        sam=True, sam_min_len=2, sam_prefer_whole=True,
                        hybrid_cap=10**9, sam_per_slot_cap=15, shortlist_fix=True,
                        sampled_shortlist=True, unified_groups=True,
                        zero_sync=True, full_head_depth1=False),
    "dfly_full": ArmSpec("dfly_full", engine="dfly", policy="adaptive",
                         sam=True, sam_min_len=2, sam_prefer_whole=True,
                         hybrid_cap=10**9, sam_per_slot_cap=15, tree=True,
                         shortlist_fix=True, sampled_shortlist=True,
                         unified_groups=True, zero_sync=True),
}


# --------------------------------------------------------------------------
# Accounting
# --------------------------------------------------------------------------

@dataclasses.dataclass
class StepAccounting:
    step: int
    active: int
    greedy: bool
    rows: int = 0
    committed: int = 0
    accepted_drafts: int = 0
    waste_rows: int = 0
    # draft buckets
    d_layer: float = 0.0
    d_head: float = 0.0
    d_tail: float = 0.0
    d_sync: float = 0.0
    d_rdma: float = 0.0
    d_other: float = 0.0
    # verify / rollback
    verify_fixed: float = 0.0
    verify_rows_ms: float = 0.0
    rollback_ms: float = 0.0
    rollback_slots: int = 0
    rollback_rows: int = 0
    host_syncs: int = 0
    rdma_roundtrips: int = 0
    suffix_steps: int = 0
    tree_steps: int = 0
    max_k: int = 0
    engine_linear: bool = True

    @property
    def draft_ms(self) -> float:
        return self.d_layer + self.d_head + self.d_tail + self.d_sync + self.d_rdma + self.d_other

    @property
    def verify_ms(self) -> float:
        return self.verify_fixed + self.verify_rows_ms

    @property
    def total_ms(self) -> float:
        return self.draft_ms + self.verify_ms + self.rollback_ms

    @property
    def waste_ms(self) -> float:
        return self.verify_rows_ms * (self.waste_rows / self.rows) if self.rows else 0.0

    @property
    def tok_per_ms(self) -> float:
        return self.committed / self.total_ms if self.total_ms > 0 else 0.0

    def check(self) -> None:
        comps = (self.d_layer, self.d_head, self.d_tail, self.d_sync, self.d_rdma, self.d_other,
                 self.verify_fixed, self.verify_rows_ms, self.rollback_ms)
        assert all(c >= -1e-12 for c in comps), f"negative cost bucket: {comps}"
        assert abs(self.total_ms - (self.draft_ms + self.verify_ms + self.rollback_ms)) < 1e-9
        assert 0 <= self.waste_rows <= self.rows
        assert self.waste_ms <= self.verify_ms + 1e-9
        if self.engine_linear:
            assert self.committed == self.rows - self.waste_rows


@dataclasses.dataclass
class SimResult:
    steps: int
    committed: int
    total_ms: float
    details: list[StepAccounting]

    @property
    def tok_per_ms(self) -> float:
        return self.committed / self.total_ms if self.total_ms else 0.0

    @property
    def tok_per_s(self) -> float:
        return 1000.0 * self.tok_per_ms

    @property
    def commits_per_step(self) -> float:
        return self.committed / self.steps if self.steps else 0.0

    @property
    def accepted_per_step(self) -> float:
        return (self.committed - self.steps) / self.steps if self.steps else 0.0

    @property
    def rows_per_step(self) -> float:
        return sum(d.rows for d in self.details) / self.steps if self.steps else 0.0

    @property
    def waste_per_step(self) -> float:
        return sum(d.waste_rows for d in self.details) / self.steps if self.steps else 0.0

    @property
    def draft_ms_per_step(self) -> float:
        return sum(d.draft_ms for d in self.details) / self.steps if self.steps else 0.0

    @property
    def verify_ms_per_step(self) -> float:
        return sum(d.verify_ms for d in self.details) / self.steps if self.steps else 0.0

    @property
    def rollback_ms_per_step(self) -> float:
        return sum(d.rollback_ms for d in self.details) / self.steps if self.steps else 0.0

    @property
    def sync_per_step(self) -> float:
        return sum(d.host_syncs for d in self.details) / self.steps if self.steps else 0.0

    @property
    def rdma_per_step(self) -> float:
        return sum(d.rdma_roundtrips for d in self.details) / self.steps if self.steps else 0.0

    def bucket_share(self) -> tuple[float, float, float]:
        d = sum(x.draft_ms for x in self.details) / self.total_ms
        v = sum(x.verify_ms for x in self.details) / self.total_ms
        r = sum(x.rollback_ms for x in self.details) / self.total_ms
        return d, v, r



# --------------------------------------------------------------------------
# Proposal + step simulator
# --------------------------------------------------------------------------

class SessionState:
    def __init__(self) -> None:
        self.ctrl = SeqCtrl()
        self.history: list[int] = []
        self.sam: SuffixAutomaton | None = None
        self.sel_ema: list[float] = [0.5] * 8  # draft top1 prob proxy per depth
        self.sam_queue: deque[int] = deque()

    def ensure_sam(self) -> SuffixAutomaton:
        if self.sam is None:
            self.sam = SuffixAutomaton()
        return self.sam

    def append(self, token: int) -> None:
        self.history.append(token)
        if len(self.history) > 65536:
            self.history = self.history[-65536:]
        self.ensure_sam().extend(token)


def ev_linear(k: int, h: Sequence[float]) -> float:
    surv = 1.0
    ev = 1.0
    for d in range(k):
        surv *= h[d]
        ev += surv
    return ev


class Simulator:
    def __init__(self, cm: CostModel | None = None) -> None:
        self.cm = cm or CostModel()
        self.max_active = 8
        self.multi_k = 2
        self.min_cum_prob = 0.30
        self.dspine2_k = 8

    # ---- target verify cost ----
    def verify_cost(self, active: int, rows: int, tree: bool = False) -> tuple[float, float]:
        cm = self.cm
        fixed = cm.target_fixed_ms + cm.target_seq_ms * max(0, active - 1)
        if tree:
            fixed += 0.30  # tree-mask attention build/branch row overhead
        return fixed, cm.target_row_ms * rows

    # ---- DSpine2 draft cost ----
    def ds2_draft_cost(self, arm: ArmSpec, ks: Sequence[int], greedy: bool,
                       hybrid_ext: Sequence[int]) -> dict[str, float]:
        cm = self.cm
        active_bs = sum(1 for k in ks if k > 0)
        if active_bs == 0:
            return {"layer": 0.0, "head": 0.0, "tail": 0.0, "sync": 0.0, "rdma": 0.0,
                    "other": 0.0, "syncs": 0.0, "rdma_n": 0.0}
        bs = active_bs
        rows = 8 * bs
        out = {"layer": 0.0, "head": 0.0, "tail": 0.0, "sync": 0.0, "rdma": 0.0, "other": 0.0,
               "syncs": 0.0, "rdma_n": 0.0}
        # backbone layers + entry fusion
        layer = cm.ds2_backbone_fixed + cm.ds2_backbone_row * rows
        head_row = cm.ds2_pass1_head_row_shortlist if arm.pass1_shortlist else cm.ds2_pass1_head_row
        out["layer"] += layer + cm.ds2_entry_rdma
        out["rdma_n"] += 1
        out["rdma"] += cm.ds2_entry_rdma
        # 2 spine hops: each host sync + allgather + H2D top16
        out["sync"] += 2 * cm.ds2_spine_sync
        out["syncs"] += 2
        out["rdma"] += 2 * cm.ds2_spine_rdma
        out["rdma_n"] += 2
        out["other"] += 2 * cm.ds2_spine_host + 0.0002 * rows
        # pass1 full head (8 rows/slot)
        out["head"] += rows * head_row
        out["sync"] += cm.ds2_pass1_sync
        out["syncs"] += 1
        out["rdma"] += cm.ds2_pass1_rdma
        out["rdma_n"] += 1
        out["other"] += rows * cm.ds2_pass1_merge_row
        live = [0] * 8
        active_depths = 0
        for k in ks:
            for d in range(k):
                live[d] += 1
            active_depths = max(active_depths, k)
        # tail depths j=1..maxk-1: each active depth does down_proj + score + select + agree
        for j in range(1, active_depths):
            l = live[j]
            if l == 0:
                continue
            tail = cm.ds2_tail_fixed + cm.ds2_tail_slot * l
            out["tail"] += tail
            if arm.zero_sync:
                # keep one final D2H/agreement at end; per-depth sync/agree removed
                pass
            else:
                out["sync"] += cm.ds2_tail_sync
                out["syncs"] += 1
                out["rdma"] += cm.ds2_tail_rdma + cm.ds2_agree_rdma
                out["rdma_n"] += 2
        if arm.zero_sync and active_depths > 1:
            out["sync"] += cm.ds2_tail_sync
            out["syncs"] += 1
            out["rdma"] += cm.ds2_agree_rdma
            out["rdma_n"] += 1
        # slot0 agreement + tiering agreement when min_cum active (greedy/sampled current)
        if arm.policy == "current":
            out["rdma"] += cm.ds2_agree_rdma  # slot0
            out["rdma_n"] += 1
            if not greedy:
                out["rdma"] += cm.ds2_agree_rdma  # tiering pass1 agreement
                out["rdma_n"] += 1
        # hybrid suffix exchange always runs when suffix_limit nonzero
        if any(hybrid_ext) or arm.policy == "current":
            out["rdma"] += cm.ds2_hybrid_rdma
            out["rdma_n"] += 1
        out["other"] += 0.05 * bs
        return out

    # ---- DFly2 draft cost ----
    def dfly_draft_cost(self, arm: ArmSpec, ks: Sequence[int], greedy: bool,
                        hybrid_ext: Sequence[int] | None = None) -> dict[str, float]:
        cm = self.cm
        active_bs = sum(1 for k in ks if k > 0)
        if active_bs == 0:
            return {"layer": 0.0, "head": 0.0, "tail": 0.0, "sync": 0.0, "rdma": 0.0,
                    "other": 0.0, "syncs": 0.0, "rdma_n": 0.0}
        bs = active_bs
        rows = 6 * bs
        out = {"layer": 0.0, "head": 0.0, "tail": 0.0, "sync": 0.0, "rdma": 0.0, "other": 0.0,
               "syncs": 0.0, "rdma_n": 0.0}
        out["layer"] += cm.df_backbone_fixed + cm.df_backbone_row * rows + cm.df_project_base
        out["rdma"] += cm.df_anchors_rdma
        out["rdma_n"] += 1
        live = [0] * 6
        maxk = 0
        for k in ks:
            for d in range(k):
                live[d] += 1
            maxk = max(maxk, k)
        if greedy:
            out["head"] += cm.df_shortlist_head
        else:
            if arm.sampled_shortlist:
                out["head"] += cm.df_shortlist_head
            # else full head computed per depth in tail loop
        for j in range(maxk):
            l = live[j]
            if l == 0:
                continue
            proj = cm.df_proj_fixed + cm.df_proj_slot * l
            attn = cm.df_attn_fixed + cm.df_attn_slot * l
            down = cm.df_down_rdma_fixed + cm.df_down_rdma_slot * l
            embed = (cm.df_embed_rdma_fixed + cm.df_embed_rdma_slot * l) if j >= 1 else 0.0
            out["tail"] += proj + attn
            out["rdma"] += down + embed
            out["rdma_n"] += 1 + (1 if j >= 1 else 0)
            if greedy:
                out["head"] += cm.df_cand_dense_fixed + cm.df_cand_dense_slot * l
                if arm.zero_sync:
                    # keep pick exchange, drop readback D2H sync; H2D prev-token copy removed
                    out["rdma"] += cm.df_greedy_pick_rdma
                    out["rdma_n"] += 1
                else:
                    out["head"] += 0.0
                    out["sync"] += cm.df_greedy_sync
                    out["syncs"] += 1
                    out["rdma"] += cm.df_greedy_pick_rdma
                    out["rdma_n"] += 1
            else:
                if arm.sampled_shortlist:
                    out["head"] += cm.df_cand_dense_fixed + cm.df_cand_dense_slot * l
                else:
                    out["head"] += cm.df_full_head_depth
                out["other"] += cm.df_host_dist_slot * l
                if arm.zero_sync:
                    out["rdma"] += cm.df_sampled_rdma
                    out["rdma_n"] += 2
                else:
                    out["sync"] += cm.df_sampled_sync
                    out["syncs"] += 2
                    out["rdma"] += cm.df_sampled_rdma
                    out["rdma_n"] += 2
        # sampled full-head gather/exp per live row: host distribution already above
        out["other"] += 0.04 * bs
        return out

    def draft_cost(self, arm: ArmSpec, ks: Sequence[int], greedy: bool,
                   hybrid_ext: Sequence[int]) -> dict[str, float]:
        if arm.engine == "dspine2":
            return self.ds2_draft_cost(arm, ks, greedy, hybrid_ext)
        if arm.engine == "dfly":
            return self.dfly_draft_cost(arm, ks, greedy, hybrid_ext)
        return {"layer": 0.0, "head": 0.0, "tail": 0.0, "sync": 0.0, "rdma": 0.0,
                "other": 0.0, "syncs": 0.0, "rdma_n": 0.0}

    # ---- per-step sampling of hazards and SAM match ----
    def draw_step(self, profile: Profile, rng: random.Random, engine: str,
                  arm: ArmSpec | None = None) -> dict:
        jitter = 0.75 + 0.5 * rng.random()
        p = [min(0.97, max(0.02, x * jitter)) for x in profile.p_depth]
        skills: list[float] = []
        for d in range(8):
            if engine == "dfly":
                sk = profile.dfly_skill[min(d, len(profile.dfly_skill) - 1)]
                if arm is not None and arm.shortlist_fix and d == 0:
                    sk = max(sk, 0.90)
                elif arm is not None and arm.shortlist_fix:
                    sk = min(0.95, sk + 0.15)
            else:
                sk = profile.ds2_skill
            skills.append(sk)
        match_len = draw_sam_len(profile, rng)
        u = [rng.random() for _ in range(32)]
        u_branch = rng.random()
        u_child = [rng.random() for _ in range(16)]
        return {"p": p, "skills": skills, "match_len": match_len, "u": u,
                "u_branch": u_branch, "u_child": u_child, "copy_p": profile.sam_copy_p}

    # ---- current proposal path (suffix whole OR neural + hybrid extension) ----
    def propose_current(self, arm: ArmSpec, st: SessionState, active: int, draw: dict,
                        p_est: list[float], rng: random.Random, greedy: bool) -> dict:
        eng = arm.engine
        prof_h = [min(0.97, draw["p"][d] * draw["skills"][d]) for d in range(8)]
        ctrl = st.ctrl
        match_len = draw["match_len"]
        # current ngram_draft: min 4 (suffix_min), max 12 matched / cap 24..512
        ngram_min = 4
        # suffix whole branch in plan_drafts
        if match_len >= ngram_min:
            cap_ng = 512 if match_len >= 10 else (48 if match_len >= 6 else 24)
            n = min(128, cap_ng, match_len)  # suffix_limit default 128
            # suffix trigger: n>=6 or n>=4 and ema_accept<n
            if n >= 6 or (n >= 4 and ctrl.ema_accept < float(n)):
                ctrl.suffix_hit = True
                cap = ctrl.draft_cap(active, True, self.max_active, self.multi_k,
                                     engine_k=8 if eng == "dspine2" else 5,
                                     block=8 if eng == "dspine2" else 5)
                k_suf = min(n, cap)
                if k_suf > 0:
                    return {"kind": "suffix", "k": k_suf, "ext": [0] * k_suf,
                            "suf_haz": [min(0.97, draw["p"][d] * 0.95) for d in range(8)]}
                ctrl.suffix_hit = False
        ctrl.suffix_hit = False
        k_cap = min(8 if eng == "dspine2" else 5,
                    ctrl.draft_cap(active, True, self.max_active, self.multi_k,
                                   engine_k=8 if eng == "dspine2" else 5,
                                   block=8 if eng == "dspine2" else 5))
        if eng == "dspine2":
            k_cap = min(k_cap, self.dspine2_k)
            if k_cap > 0:
                thr = stream_min_cum_prob(self.min_cum_prob, active) if active > 0 else self.min_cum_prob
                k = current_prefix_k(k_cap, draw["p"], thr)
            else:
                k = 0
        else:
            k = k_cap
        # hybrid extension (DSpine2 only has extended; DFly only whole suffix)
        ext = 0
        if eng == "dspine2" and match_len >= 4 and k > 0:
            # ngram_draft_extended agrees midblock; current cap total rows 16
            raw = min(12, match_len)
            if raw > k and rng.random() < 0.55:
                room = max(0, 16 - sum_rows_hint(self, k))  # placeholder replaced by caller
                ext = 0  # computed in step from batch rows
        return {"kind": "neural", "k": k, "ext": ext, "haz": prof_h, "match_len": match_len}

    # ---- adaptive EV allocation ----
    def choose_adaptive_dual(self, arm: ArmSpec, states: list[SessionState], draws: list[dict],
                             greedy: bool, active: int, match_infos: list[dict]) -> tuple[list[int], list[int]]:
        """Greedy incremental allocation maximizing sum EV / exact step ms.

        Returns (ks, hybrid_exts). Suffix whole chains handled via match_infos:
        each entry has sam_ext_len / suffix_chain with own near-free requirement.
        """
        bs = len(states)
        max_k = 8 if arm.engine == "dspine2" else 5
        # Hazard estimate: draft top1 p prior (pass1 max_p / head top1) fused with
        # online hit EMA and floored so a cold streak never disables drafting forever.
        hhat: list[list[float]] = []
        for st, dr in zip(states, draws):
            hs = []
            for d in range(max_k):
                prior = min(0.96, dr["p"][d] * (0.80 if arm.engine == "dfly" else 0.985))
                if d < len(st.ctrl.hit_ema) and st.ctrl.hit_n[d] >= 4:
                    w = min(0.60, 0.35 + 0.05 * (st.ctrl.hit_n[d] - 4))
                    h = w * st.ctrl.hit_ema[d] + (1.0 - w) * prior
                    h = max(h, 0.78 * prior)
                    hs.append(max(0.02, min(0.98, h)))
                else:
                    hs.append(prior)
            hhat.append(hs)
        ks = [0] * bs
        # Option A: suffix whole chains for slots with SAM hit, zero draft compute
        # handled outside by compare; here allocate neural ks.
        def total_ev(kvec: Sequence[int]) -> float:
            return sum(ev_linear(k, hhat[i]) for i, k in enumerate(kvec))

        def step_ms(kvec: Sequence[int], hext: Sequence[int]) -> float:
            rows = sum(1 + k + e for k, e in zip(kvec, hext))
            vf, vr = self.verify_cost(active, rows, tree=False)
            dc = self.draft_cost(arm, kvec, greedy, hext)
            dms = dc["layer"] + dc["head"] + dc["tail"] + dc["sync"] + dc["rdma"] + dc["other"]
            # expected rollback
            rb = 0.0
            for i, k in enumerate(kvec):
                if k + hext[i] > 0:
                    ev = ev_linear(k, hhat[i])
                    rej = max(0.0, (1 + k + hext[i]) - ev)
                    if (1 + k + hext[i]) - ev > 0.01:
                        rb += self.cm.rollback_fixed_ms + self.cm.rollback_row_ms * rej
            return vf + vr + dms + rb

        def ratio(kvec: Sequence[int], hext: Sequence[int]) -> float:
            return total_ev(kvec) / step_ms(kvec, hext)

        # evaluate uniform k sweep (amortizes shared draft backbone fixed cost)
        hext0 = [0] * bs
        best_r = ratio([0] * bs, hext0)
        for kc in range(1, max_k + 1):
            kvec = [kc] * bs
            r = ratio(kvec, hext0)
            if r > best_r * 1.0005:
                best_r = r
                ks = kvec
        # coordinate descent +/-1 per slot
        improved = True
        while improved:
            improved = False
            for i in range(bs):
                for delta in (1, -1):
                    nk = ks[i] + delta
                    if nk < 0 or nk > max_k:
                        continue
                    kvec = list(ks)
                    kvec[i] = nk
                    r = ratio(kvec, hext0)
                    if r > best_r * 1.0005:
                        best_r = r
                        ks = kvec
                        improved = True
        # hybrid SAM extension: append up to cap per slot while ratio improves
        hext = [0] * bs
        if arm.sam:
            for i in range(bs):
                mi = match_infos[i]
                ext_len = mi["sam_ext_len"]
                if ext_len <= 0:
                    continue
                # extension only helps if its EMAs / copy accuracy beat verify marginal
                cap = arm.sam_per_slot_cap - ks[i]
                cap = max(0, min(cap, ext_len))
                while hext[i] < cap:
                    hv = list(hext)
                    hv[i] += 1
                    r = ratio(ks, hv)
                    if r > best_r * 1.0005:
                        best_r = r
                        hext = hv
                    else:
                        break
        return ks, hext

    # ---- one step ----
    def run_step(self, arm: ArmSpec, states: list[SessionState], draws: list[dict],
                 greedy: bool, step_idx: int, rng: random.Random,
                 match_infos: list[dict] | None = None) -> StepAccounting:
        bs = len(states)
        active = bs
        acc = StepAccounting(step=step_idx, active=active, greedy=greedy)
        if arm.engine == "none":
            rows = bs
            vf, vr = self.verify_cost(active, rows)
            acc.rows = rows
            acc.verify_fixed, acc.verify_rows_ms = vf, vr
            acc.committed = bs
            acc.check()
            return acc
        prof_h = []
        for dr in draws:
            prof_h.append([min(0.97, dr["p"][d] * dr["skills"][d]) for d in range(8)])
        # ---- choose proposals ----
        ks = [0] * bs
        hext = [0] * bs
        suffix_chain = [None] * bs  # if whole suffix chosen: (k, haz list)
        if arm.policy == "current":
            for i in range(bs):
                pr = self.propose_current(arm, states[i], active, draws[i], draws[i]["p"], rng, greedy)
                if pr["kind"] == "suffix":
                    suffix_chain[i] = (pr["k"], pr["suf_haz"])
                else:
                    ks[i] = pr["k"]
            # current DSpine2 hybrid extended after neural, total rows cap 16 per group
            if arm.engine == "dspine2":
                total_rows = sum(1 + k for k in ks)
                for i in range(bs):
                    ml = draws[i]["match_len"]
                    if ks[i] == 0 or ml < 4:
                        continue
                    room = max(0, 16 - total_rows)
                    if room <= 0:
                        break
                    raw = min(12, ml)
                    if raw > ks[i] and rng.random() < 0.55:
                        e = min(room, raw - ks[i], 15 - ks[i])
                        hext[i] = max(0, e)
                        total_rows += hext[i]
        else:
            # adaptive: suffix whole chain near-zero draft cost option, else neural EV + SAM ext
            # Compare per-slot suffix option vs neural: build two candidate vectors?
            # Heuristic EV-optimal: suffix whole if its expected EV / (verify only) beats
            # neural EV / (draft + verify) and match length >= threshold.
            mi_list = match_infos or []
            # first compute neural allocation for all slots
            ks_neural, hext_neural = self.choose_adaptive_dual(
                arm, states, draws, greedy, active, mi_list)
            # evaluate suffix whole per slot using exact step ms delta
            for i in range(bs):
                ml = draws[i]["match_len"]
                sam_min = arm.sam_min_len if arm.sam else 4
                if not arm.sam and ml < 4:
                    continue
                if arm.sam and ml < sam_min:
                    continue
                n = ml
                if n <= 0:
                    continue
                cap = min(n, 128 if (not arm.tree) else 64)
                if cap <= 0:
                    continue
                # save neural proposal for slot i and test suffix k
                old_k, old_e = ks_neural[i], hext_neural[i]
                best_k, best_e, best_suf, best_suf_k = old_k, old_e, None, 0
                # suffix chain skips neural draft for slot i; choose cap (copy hazard high)
                copy_p = draws[i].get("copy_p", 0.94)
                h_suf = [min(0.97, max(copy_p * (0.98 ** d), 0.9 * copy_p)) if arm.sam else
                         min(0.97, max(0.05, max(draws[i]["p"][min(d, 7)] * 0.95,
                                                0.9 * copy_p)))
                         for d in range(cap)]
                ks_alt = list(ks_neural)
                ks_alt[i] = 0
                he_alt = list(hext_neural)
                he_alt[i] = 0
                rows_neural = sum(1 + k + e for k, e in zip(ks_alt, he_alt))
                rows_suf = rows_neural + 1 + cap
                dc_s = self.draft_cost(arm, ks_alt, greedy, he_alt)
                dc_n_all = self.draft_cost(arm, ks_neural, greedy, hext_neural)
                vf, vr = self.verify_cost(active, rows_suf)
                vf2, vr2 = self.verify_cost(active, rows_neural)
                ms_s = vf + vr + sum(dc_s[k] for k in ("layer", "head", "tail", "sync", "rdma", "other"))
                ms_n = vf2 + vr2 + sum(dc_n_all[k] for k in ("layer", "head", "tail", "sync", "rdma", "other"))
                ev_other = sum(ev_linear(k, [min(0.95, draws[j]["p"][d] * 0.8) for d in range(k)])
                               for j, k in enumerate(ks_alt))
                ev_tot_s = ev_other + ev_linear(cap, h_suf)
                ev_tot_n = sum(ev_linear(k, [min(0.95, draws[j]["p"][d] * 0.8) for d in range(k)])
                               for j, k in enumerate(ks_neural))
                if ev_tot_s / ms_s > ev_tot_n / ms_n:
                    best_suf, best_suf_k = h_suf, cap
                if best_suf is not None:
                    ks_neural[i] = 0
                    hext_neural[i] = 0
                    suffix_chain[i] = (best_suf_k, best_suf)
            ks, hext = ks_neural, hext_neural
        # tree decision for adaptive/tree arms
        use_tree = [False] * bs
        tree_k = list(ks)
        if arm.tree:
            for i in range(bs):
                if suffix_chain[i] is not None:
                    continue
                k = ks[i]
                if k < 1:
                    continue
                # low-margin branch: compare exact total EV/ms with and without beam-2
                p1 = draws[i]["p"][0]
                if 0.14 <= p1 <= 0.80:
                    h0 = min(0.97, p1 * draws[i]["skills"][0])
                    h_second = min(0.95, h0 * 0.72)
                    p_any = min(0.98, 1.0 - (1.0 - h0) * (1.0 - h_second))
                    h2 = max(0.05, min(0.95, p1 * draws[i]["skills"][1] if len(draws[i]["skills"]) > 1 else p1 * 0.7))
                    ev_lin = ev_linear(k, [h0 * (0.85 ** d) for d in range(k)])
                    ev_tree = 1.0 + p_any + (p_any * h2 if k >= 2 else 0.0)
                    # per-slot marginal compare using total step fixed share
                    share_fixed = (self.cm.target_fixed_ms + self.cm.target_seq_ms * max(0, active - 1)) / max(1, active)
                    base_ms = share_fixed + self.cm.target_row_ms * (1 + k)
                    tree_ms = share_fixed + self.cm.target_row_ms * (1 + 2 * k)
                    if ev_tree / tree_ms > ev_lin / base_ms * 1.02:
                        use_tree[i] = True
        # ---- draw match outcomes per slot ----
        n_rows = 0
        n_commits = 0
        rejected_total = 0
        rollback_slots = 0
        rollback_rows = 0
        for i in range(bs):
            st = states[i]
            dr = draws[i]
            u = dr["u"]
            if suffix_chain[i] is not None:
                k_s, haz_s = suffix_chain[i]
                A = 0
                for d in range(k_s):
                    p_hit = min(0.98, haz_s[d] if d < len(haz_s) else 0.9 * dr["copy_p"])
                    if u[d] < p_hit:
                        A += 1
                    else:
                        break
                rows = 1 + k_s
                committed = 1 + A
                acc.suffix_steps += 1
            else:
                k = ks[i]
                ext = hext[i]
                kt = k + ext
                if kt == 0:
                    rows = 1
                    committed = 1
                elif use_tree[i]:
                    acc.tree_steps += 1
                    h0a = min(0.97, prof_h[i][0])
                    h0b = min(0.95, h0a * PROFILE_TREE_SECOND[arm.engine])
                    p_any = min(0.98, 1.0 - (1.0 - h0a) * (1.0 - h0b))
                    rows = 1 + 2 * kt
                    if dr["u_branch"] < p_any:
                        Achild = 0
                        for d in range(1, kt):
                            hd = prof_h[i][d] if d < 8 else prof_h[i][-1] * 0.9
                            if dr["u_child"][min(d, 15)] < hd:
                                Achild += 1
                            else:
                                break
                        committed = 1 + 1 + Achild
                        accepted = 1 + Achild
                    else:
                        committed = 1
                        accepted = 0
                else:
                    A = 0
                    for d in range(kt):
                        if d < k:
                            hd = prof_h[i][d]
                        else:
                            # suffix extension tokens: high copy hazard, capped
                            hd = min(0.96, max(0.05, dr["p"][min(d, 7)]) * 0.9 + 0.08)
                        if u[d] < hd:
                            A += 1
                        else:
                            break
                    rows = 1 + kt
                    committed = 1 + A
                if kt == 0:
                    accepted = 0
                elif not (use_tree[i]):
                    accepted = committed - 1
                else:
                    accepted = committed - 1
            n_rows += rows
            n_commits += committed
            acc.max_k = max(acc.max_k, ks[i] + hext[i] if suffix_chain[i] is None else suffix_chain[i][0])
            # update session online state
            if suffix_chain[i] is not None:
                st.ctrl.observe(rows, committed)
                st.ctrl.suffix_hit = True
            else:
                st.ctrl.observe(rows, committed)
            st.ctrl.suffix_hit = False
            rej = rows - committed
            if rej > 0 and not use_tree[i]:
                rejected_total += rej
                rollback_slots += 1
                rollback_rows += rej
            elif rej > 0 and use_tree[i]:
                rejected_total += rej
                rollback_slots += 1
                rollback_rows += rej
            # update selector EMA from observed draft top1 proxy
            for d in range(8):
                val = dr["p"][d] * dr["skills"][d]
                if len(st.sel_ema) <= d:
                    st.sel_ema.append(val)
                else:
                    st.sel_ema[d] = 0.7 * st.sel_ema[d] + 0.3 * val
        acc.rows = n_rows
        acc.committed = n_commits
        acc.accepted_drafts = n_commits - bs
        acc.waste_rows = n_rows - n_commits
        acc.engine_linear = not any(use_tree)
        # ---- draft cost ----
        # effective ks for cost: suffix slots skip neural draft
        eff_ks = [0 if suffix_chain[i] is not None else (ks[i]) for i in range(bs)]
        eff_ext = [0 if suffix_chain[i] is not None else hext[i] for i in range(bs)]
        # current arms split greedy/sampled groups which doubles backbone when mixed;
        # model as cost_extra in caller via cost_mult flag below.
        cost = self.draft_cost(arm, eff_ks, greedy, eff_ext)
        acc.d_layer = cost["layer"]
        acc.d_head = cost["head"]
        acc.d_tail = cost["tail"]
        acc.d_sync = cost["sync"]
        acc.d_rdma = cost["rdma"]
        acc.d_other = cost["other"]
        acc.host_syncs = int(round(cost["syncs"]))
        acc.rdma_roundtrips = int(round(cost["rdma_n"]))
        # mixed group penalty applied by scenario runner (not here)
        # ---- verify + rollback ----
        vf, vr = self.verify_cost(active, n_rows, tree=any(use_tree))
        acc.verify_fixed = vf
        acc.verify_rows_ms = vr
        acc.rollback_slots = rollback_slots
        acc.rollback_rows = rollback_rows
        if rollback_slots:
            acc.rollback_ms = (self.cm.rollback_fixed_ms * rollback_slots +
                               self.cm.rollback_row_ms * rollback_rows)
        acc.check()
        return acc


PROFILE_SAM_COPY = {"dspine2": 1.0, "dfly": 1.0}
PROFILE_TREE_SECOND = {"dspine2": 0.72, "dfly": 0.72}


def sum_rows_hint(sim: Simulator, k: int) -> int:
    # unused placeholder kept for clarity; hybrid cap computed per batch in run_step
    return 1 + k


def run_scenario(arm: ArmSpec, profile_name: str, streams: int, greedy: bool, steps: int = 240,
                 seed: int = 12345, cm: CostModel | None = None,
                 max_active: int = 8, multi_k: int = 2, min_cum_prob: float = 0.30,
                 sim: Simulator | None = None, mixed_fraction: float = 0.0) -> SimResult:
    profile = PROFILES[profile_name]
    sim = sim or Simulator(cm)
    sim.max_active = max_active
    sim.multi_k = multi_k
    sim.min_cum_prob = min_cum_prob
    sim.dspine2_k = 8
    rng = random.Random(seed)
    states = [SessionState() for _ in range(streams)]
    # warm histories with synthetic tokens
    for st in states:
        for t in range(256):
            st.append(rng.randrange(0, 512))
    details: list[StepAccounting] = []
    for step in range(steps):
        draws = [sim.draw_step(profile, rng, arm.engine, arm) for _ in range(streams)]
        # SAM / prompt-tree match info
        match_infos = []
        for i, st in enumerate(states):
            ml = draws[i]["match_len"]
            if arm.sam and ml >= 1:
                # copy quality
                ext = ml if ml <= 64 else 64
            else:
                ext = min(12, ml) if ml >= 4 else 0
            match_infos.append({"sam_ext_len": ext})
        # mixed greedy/sampled simulation: when mixed_fraction>0, run subgroup separately?
        step_greedy = greedy if (mixed_fraction <= 0 or rng.random() >= mixed_fraction) else (not greedy)
        acc = sim.run_step(arm, states, draws, step_greedy, step, rng, match_infos)
        # current arms split greedy/sampled groups: if bs>=2 and mixed batch simulate penalty
        if (arm.policy == "current" and arm.engine != "none" and streams >= 2 and mixed_fraction > 0):
            # average split penalty fraction times backbone fixed+row
            frac = arm_split_frac(arm, sim.cm)
            if arm.engine == "dspine2":
                extra = frac * (sim.cm.ds2_backbone_fixed + sim.cm.ds2_backbone_row * 8 * streams)
            else:
                extra = frac * (sim.cm.df_backbone_fixed + sim.cm.df_backbone_row * 6 * streams)
            acc.d_layer += extra
        # append committed synthetic tokens (token identity irrelevant for histogram)
        commits_this = acc.committed
        for i, st in enumerate(states):
            # each stream commits avg proportional; append at least 1 every step
            ntok = 1 + (1 if (step + i) % streams < commits_this - streams else 0)
            # distribute accepted tokens round-robin deterministically
            st.append(rng.randrange(0, 512))
            if commits_this > streams and (step * streams + i) % max(1, commits_this - streams) == 0:
                st.append(rng.randrange(0, 512))
        details.append(acc)
    total_ms = sum(a.total_ms for a in details)
    committed = sum(a.committed for a in details)
    return SimResult(steps=steps, committed=committed, total_ms=total_ms, details=details)


def arm_split_frac(arm: ArmSpec, cm: CostModel) -> float:
    return cm.ds2_split_frac if arm.engine == "dspine2" else cm.df_split_frac


# --------------------------------------------------------------------------
# Report driver
# --------------------------------------------------------------------------

def run_matrix(steps: int = 240) -> dict:
    cm = CostModel()
    sim = Simulator(cm)
    scenarios = [
        ("unfamiliar_code", 1), ("unfamiliar_code", 8),
        ("prose_chat", 1), ("prose_chat", 8),
        ("math_reasoning", 1), ("math_reasoning", 8),
        ("debug_agentic", 1), ("debug_agentic", 8),
        ("repetitive_edit", 1), ("repetitive_edit", 8),
    ]
    arms_order = ["base", "ds2_cur", "ds2_adaptive", "ds2_adaptive_sam", "ds2_full",
                  "dfly_cur", "dfly_adaptive", "dfly_fix", "dfly_full"]
    results = {}
    for prof, s in scenarios:
        for greedy in (True, False):
            base = run_scenario(ARMS["base"], prof, s, greedy, steps, seed=700 + s, cm=cm, sim=sim)
            for aname in arms_order:
                arm = ARMS[aname]
                if arm.engine == "none" and aname != "base":
                    continue
                res = run_scenario(arm, prof, s, greedy, steps, seed=700 + s, cm=cm, sim=sim,
                                   max_active=8, multi_k=2, min_cum_prob=0.30,
                                   mixed_fraction=0.35 if s > 1 else 0.0)
                results[(prof, s, greedy, aname)] = (res, base)
    return results


def print_report(results: dict) -> None:
    profiles = ["unfamiliar_code", "prose_chat", "math_reasoning", "debug_agentic",
                "repetitive_edit"]
    arms = ["ds2_cur", "ds2_adaptive", "ds2_adaptive_sam", "ds2_full",
            "dfly_cur", "dfly_adaptive", "dfly_fix", "dfly_full"]
    print("=== Committed tok/s relative to no-spec base (same profile/S/mode) ===")
    for greedy, mode in ((True, "greedy"), (False, "sampled")):
        print(f"\n-- {mode} --")
        hdr = f"{'scenario':30s} " + " ".join(f"{a:>15s}" for a in arms)
        print(hdr)
        for s in (1, 8):
            for prof in profiles:
                row = [f"{prof + '/S' + str(s):30s}"]
                for a in arms:
                    res, base = results[(prof, s, greedy, a)]
                    rel = res.tok_per_ms / base.tok_per_ms
                    row.append(f"{rel:8.3f}x {res.commits_per_step:4.2f}c")
                print(" ".join(row))
    print("\n=== Component detail, S=8, greedy vs sampled ===")
    print(f"{'scenario':36s} {'arm':16s} {'c/step':>6s} {'rows':>5s} {'waste':>5s} "
          f"{'draft':>6s} {'verify':>6s} {'roll':>5s} {'sync':>5s} {'rdma':>5s} {'tok/s':>7s}")
    for prof in ("unfamiliar_code", "prose_chat", "debug_agentic"):
        for greedy in (True, False):
            for a in ("base", "ds2_cur", "ds2_adaptive_sam", "ds2_full", "dfly_cur", "dfly_fix"):
                res, _ = results[(prof, 8, greedy, a)]
                tag = f"{prof}/S8/{'g' if greedy else 's'}"
                print(f"{tag:36s} {a:16s} {res.commits_per_step:6.2f} {res.rows_per_step:5.1f} "
                      f"{res.waste_per_step:5.2f} {res.draft_ms_per_step:6.1f} "
                      f"{res.verify_ms_per_step:6.1f} {res.rollback_ms_per_step:5.2f} "
                      f"{res.sync_per_step:5.1f} {res.rdma_per_step:5.1f} {res.tok_per_s:7.1f}")
    # DFly prose S8 regression headline
    print("\n=== DFly2 prose S=8 regression check (MAX_ACTIVE=8, multi_k=2) ===")
    for greedy, mode in ((True, "greedy"), (False, "sampled")):
        base = results[("prose_chat", 8, greedy, "base")][0]
        cur = results[("prose_chat", 8, greedy, "dfly_cur")][0]
        fix = results[("prose_chat", 8, greedy, "dfly_fix")][0]
        print(f"{mode:8s} base {base.tok_per_ms*1000:6.2f} tok/s | cur {cur.tok_per_ms*1000:6.2f} "
              f"({(cur.tok_per_ms/base.tok_per_ms-1)*100:+5.1f}%) c/step {cur.commits_per_step:.2f} | "
              f"fix {fix.tok_per_ms*1000:6.2f} ({(fix.tok_per_ms/base.tok_per_ms-1)*100:+5.1f}%)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    results = run_matrix(args.steps)
    print_report(results)


if __name__ == "__main__":
    main()
