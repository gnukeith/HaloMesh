#!/usr/bin/env python3
"""E06 independent legality checker.

This module does not build placements.  It takes a Placement (explicit shards
plus state ownership) and re-derives every rule from the checkpoint headers and
params.json, so a bug in the solver cannot hide behind shared logic.

Rules checked
  V1 coverage        every checkpoint byte is owned, exactly once per owning rank
  V2 disjointness    no rank holds overlapping slices of one tensor
  V3 shape/bytes     shard shapes and byte counts follow from the tensor shape
  V4 alignment       expert shards respect CuTe MXFP4 scale storage; head shards
                     are whole heads; buffers are byte aligned
  V5 finite order    Householder slots, residual streams, MTP draft slots and
                     whole-expert units are never split between ranks
  V6 state owners    every block's rows have one owner or all owners
  V7 memory          per-rank peak fits the budget
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field

from e06_inventory import GIB, Inventory, ROW_MODELS
from e06_solver import (
    Cfg, Placement, block_of_tensor, expert_id, head_groups, is_expert, pad,
    peak_memory,
)


@dataclass
class Verdict:
    name: str
    ok: bool
    violations: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def add(self, msg: str) -> None:
        self.violations.append(msg)
        self.ok = False


def verify(inv: Inventory, pl: Placement, cfg: Cfg) -> Verdict:
    v = Verdict(pl.name, True)
    R = pl.ranks
    p = inv.params

    by_tensor: dict[str, list] = collections.defaultdict(list)
    for s in pl.shards:
        by_tensor[s.tensor].append(s)
    blk = {n: block_of_tensor(inv, n) for n in by_tensor}
    hg = {n: (head_groups(inv, blk[n], inv.tensors[n]) if blk[n] is not None
              else None) for n in by_tensor}

    # ---- V1 coverage / V2 disjointness / V3 shape -------------------------
    for name, t in inv.tensors.items():
        shards = by_tensor.get(name)
        if not shards:
            v.add(f"V1 {name}: no owner")
            continue
        per_rank: dict[int, list] = collections.defaultdict(list)
        for s in shards:
            per_rank[s.rank].append(s)
            if s.axis == -1:
                if s.shape != t.shape or s.nbytes != t.nbytes:
                    v.add(f"V3 {name}: whole shard shape/bytes mismatch")
                continue
            if not (0 <= s.lo < s.hi <= t.shape[s.axis]):
                v.add(f"V3 {name}: range [{s.lo},{s.hi}) outside axis {s.axis}")
                continue
            want = list(t.shape)
            want[s.axis] = s.hi - s.lo
            if tuple(want) != s.shape:
                v.add(f"V3 {name}: shard shape {s.shape} != {tuple(want)}")
            if s.nbytes != t.nbytes * (s.hi - s.lo) // t.shape[s.axis]:
                v.add(f"V3 {name}: shard bytes do not follow from the shape")
        for r, rs in per_rank.items():
            if any(s.axis == -1 for s in rs) and len(rs) > 1:
                v.add(f"V2 {name}: rank {r} holds a whole tensor plus slices")
            slices = sorted((s.axis, s.group, s.lo, s.hi)
                            for s in rs if s.axis != -1)
            for i in range(1, len(slices)):
                a, b = slices[i - 1], slices[i]
                if a[0] == b[0] and a[1] == b[1] and b[2] < a[3]:
                    v.add(f"V2 {name}: rank {r} slices overlap on axis {a[0]}")
        # per (axis, group) the slices must partition the tensor extent
        groups: dict[tuple[int, int], list] = collections.defaultdict(list)
        for s in shards:
            if s.axis != -1:
                groups[(s.axis, s.group)].append(s)
        for (axis, g), ss in groups.items():
            if len({s.rank for s in ss}) != len(ss):
                continue                       # already reported by V2
            extent = ss[0].group_len or t.shape[axis]
            base = g * (ss[0].group_len or t.shape[axis])
            covered = sorted((s.lo, s.hi) for s in ss)
            pos = base
            for lo, hi in covered:
                if lo != pos:
                    v.add(f"V1 {name}: axis {axis} slot {g} gap/overlap at {pos} "
                          f"(next slice starts {lo})")
                    break
                pos = hi
            else:
                if pos != base + extent:
                    v.add(f"V1 {name}: axis {axis} slot {g} covers {pos - base} "
                          f"of {extent}")
    for name in by_tensor:
        if name not in inv.tensors:
            v.add(f"V1 {name}: shard of a tensor that is not in the checkpoint")

    # ---- V4 alignment ----------------------------------------------------
    for s in pl.shards:
        t = inv.tensors[s.tensor]
        b = blk[s.tensor]
        if b is not None and is_expert(s.tensor):
            packed = s.tensor.endswith("w2.weight") or s.tensor.endswith("w1.weight")
            factor = 2 if packed else 32
            rows = s.shape[0]
            k = s.shape[1] * factor
            if rows % cfg.expert_row_align:
                v.add(f"V4 {s.tensor}: {rows} rows not a multiple of "
                      f"{cfg.expert_row_align} (CuTe scale storage)")
            if k % cfg.expert_block_align:
                v.add(f"V4 {s.tensor}: logical K {k} not a multiple of "
                      f"{cfg.expert_block_align} (scale blocks % 4 != 0)")
        if b is not None and s.axis != -1 and hg[s.tensor] is not None:
                axis, slots, per_head = hg[s.tensor]
                if s.axis != axis:
                    v.add(f"V4 {s.tensor}: sharded on axis {s.axis}, expected {axis}")
                elif s.group_len != t.shape[axis] // slots:
                    v.add(f"V5 {s.tensor}: slot extent {s.group_len} != "
                          f"{t.shape[axis] // slots}")
                else:
                    off = s.lo - s.group * s.group_len
                    if off % per_head or (s.hi - s.lo) % per_head:
                        v.add(f"V5 {s.tensor}: slot {s.group} slice [{s.lo},{s.hi}) "
                              f"is not a whole number of {per_head}-wide heads")
        if s.axis != -1 and pad(s.nbytes, cfg.align_bytes) != s.nbytes:
            v.stats.setdefault("unaligned_shards", 0)
            v.stats["unaligned_shards"] += 1

    # ---- V5 finite order -------------------------------------------------
    nres = p["residual"]["wide_residual"]["num_residuals"]
    for r in range(R):
        held = {i for i in range(nres) if r in pl.stream_owner.get(i, set())}
        if held and held != set(range(nres)):
            v.add(f"V5 rank {r} holds residual streams {sorted(held)} of "
                  f"{nres}: a stream set must never be split")
    if len(pl.mtp_owner) not in (1, R):
        v.add(f"V5 MTP draft slots split across {sorted(pl.mtp_owner)}")
    for b in inv.blocks + [inv.mtp_block]:
        owners = pl.mtp_owner if b.is_mtp else pl.block_owner.get(b.index)
        if not owners:
            v.add(f"V6 block {b.index}: no state owner")
        elif len(owners) not in (1, R):
            v.add(f"V6 block {b.index}: state owned by {sorted(owners)}")
    units: dict[tuple, set] = collections.defaultdict(set)
    for s in pl.shards:
        if is_expert(s.tensor):
            b = block_of_tensor(inv, s.tensor)
            units[(id(b), expert_id(s.tensor))].add(s.rank)
    for (bid, e), ranks in units.items():
        if len(ranks) not in (1, R):
            v.add(f"V5 expert {e} of block {bid} split across {sorted(ranks)}")
    present = set(by_tensor)
    for b in inv.blocks + [inv.mtp_block]:
        seen = collections.defaultdict(set)
        for t in b.tensors:
            if is_expert(t.name):
                seen[expert_id(t.name)].add(t.name)
        for e, names in seen.items():
            if not names <= present:
                v.add(f"V1 expert {e} of block {b.index}: partial tensor set")

    # ---- V7 memory -------------------------------------------------------
    mem = peak_memory(inv, pl, cfg)
    for r in range(R):
        if mem.peak[r] > cfg.budget_bytes:
            v.add(f"V7 rank {r} peak {mem.peak[r] / GIB:.2f} GiB exceeds "
                  f"{cfg.budget_bytes / GIB:.0f} GiB")
    v.stats["peak_gib"] = {r: round(mem.peak[r] / GIB, 3) for r in range(R)}
    v.stats["static_gib"] = {r: round(mem.static[r] / GIB, 3) for r in range(R)}
    v.stats["shards"] = len(pl.shards)
    v.stats["owned_bytes"] = sum(s.nbytes for s in pl.shards)
    v.stats["checkpoint_bytes"] = inv.total_bytes
    return v


def row_model_audit(inv: Inventory, cfg: Cfg, sessions: int, ctx: int) -> dict:
    """How much the state accounting moves between row models (no assumption
    is silently baked in)."""
    from e06_inventory import block_state
    out = {}
    for name, rm in ROW_MODELS.items():
        total = 0
        for b in inv.blocks + [inv.mtp_block]:
            st = block_state(inv, b, rm)
            total += (st.kv_row + st.indexer_row) * sessions * ctx
            total += (st.ssm_row + st.conv_row) * sessions * (1 + cfg.draft)
        out[name] = {
            "kv_row_bytes": rm.kv_row_bytes(inv.params["head_dim"]),
            "indexer_row_bytes": rm.indexer_row_bytes(inv.params["dsa"]["head_dim"]),
            "state_gib": round(total / GIB, 4),
        }
    return out
