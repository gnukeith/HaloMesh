#!/usr/bin/env python3
"""E06 layout families: the concrete placements the solver chooses between.

Each builder returns a Placement holding explicit per-tensor shards, per-block
state ownership, per-rank scratch and per-link bytes per token.  The builders
never decide legality; e06_verify.py does that independently.
"""
from __future__ import annotations

from e06_inventory import Inventory
from e06_solver import (
    Cfg, Placement, Shard, activation_scratch, head_groups, is_expert,
    is_shared, expert_id, ragged_split,
)


def _whole(pl: Placement, t, rank: int) -> None:
    pl.shards.append(Shard(t.name, rank, -1, 0, 0, t.shape, t.nbytes))


def _repl(pl: Placement, t, ranks) -> None:
    for r in ranks:
        _whole(pl, t, r)


def _slice(pl: Placement, t, axis: int, lo: int, hi: int, rank: int,
           group: int = 0, group_len: int = 0) -> None:
    shape = list(t.shape)
    shape[axis] = hi - lo
    nbytes = t.nbytes * (hi - lo) // t.shape[axis]
    pl.shards.append(Shard(t.name, rank, axis, lo, hi, tuple(shape), nbytes,
                           group, group_len))


def _ragged_axis(pl: Placement, t, axis: int, sizes: list[int], ranks) -> None:
    lo = 0
    for size, r in zip(sizes, ranks):
        _slice(pl, t, axis, lo, lo + size, r)
        lo += size


def _head_ragged(pl: Placement, t, axis: int, slots: int, per_head: int,
                 head_counts: list[int], ranks) -> None:
    """Whole heads per Householder slot; no slot or head is ever split."""
    group_len = slots and t.shape[axis] // slots
    for g in range(slots):
        base = g * group_len
        off = 0
        for h, r in zip(head_counts, ranks):
            if h:
                _slice(pl, t, axis, base + off * per_head,
                       base + (off + h) * per_head, r, g, group_len)
            off += h


def _naive_split(n: int, R: int, align: int | None, drop: bool,
                   legal: int = 1) -> list[int]:
    """align=None keeps the legal alignment; an explicit align reproduces the
    naive control (optionally dropping the remainder, exactly as an unguarded
    TP implementation would)."""
    if align is None:
        return ragged_split(n, R, legal)
    base = n // R
    sizes = [base] * R
    if not drop:
        sizes[-1] += n - base * R
    return sizes


def _stage_map(n_blocks: int, cuts: list[int], ranks: int) -> list[int]:
    """cuts = last block index of stages 0..ranks-2."""
    stage = []
    for b in range(n_blocks):
        s = 0
        for c in cuts:
            if b > c:
                s += 1
        stage.append(min(s, ranks - 1))
    return stage


# ---------------------------------------------------------------------------
# Family 1: layer pipeline
# ---------------------------------------------------------------------------


def layout_pipeline(inv: Inventory, cfg: Cfg, cuts: list[int],
                    mtp_rank: int, embed_mode: str = "replicate") -> Placement:
    p = inv.params
    R = cfg.ranks
    e = cfg.residual_elem_bytes
    dim, nres = p["dim"], p["residual"]["wide_residual"]["num_residuals"]
    stage = _stage_map(len(inv.blocks), cuts, R)
    pl = Placement(f"pipeline{R}[{','.join(map(str, cuts))}]+mtp{mtp_rank}"
                   f"/{embed_mode}", R, [], {}, {mtp_rank},
                   {i: set(range(R)) for i in range(nres)}, {}, {}, R - 1)

    for b in inv.blocks:
        pl.block_owner[b.index] = {stage[b.index]}
        for t in b.tensors:
            _whole(pl, t, stage[b.index])
    for t in inv.mtp_block.tensors:
        _whole(pl, t, mtp_rank)

    for name, t in inv.globals_.items():
        if name == "tok_embeddings.weight":
            _whole(pl, t, 0)
            if embed_mode == "replicate" and mtp_rank != 0:
                _whole(pl, t, mtp_rank)
        elif name in ("output.weight", "norm.weight",
                      "wide_residual_readout.read_logit"):
            _whole(pl, t, R - 1)
        else:                                   # mtp_linear / mtp_norm*
            _whole(pl, t, mtp_rank)
    for t in inv.vision.values():
        _whole(pl, t, 0)

    for r in range(R):
        blocks = [b for b in inv.blocks if stage[b.index] == r]
        if r == mtp_rank:
            blocks = blocks + [inv.mtp_block]
        pl.scratch[r] = activation_scratch(inv, cfg, blocks)

    stream = nres * dim * e
    for s in range(R - 1):
        pl.links[(s, s + 1)] = stream
    if mtp_rank != R - 1:
        pl.links[(R - 1, mtp_rank)] = pl.links.get((R - 1, mtp_rank), 0) + stream
        pl.links[(mtp_rank, R - 1)] = (pl.links.get((mtp_rank, R - 1), 0)
                                        + cfg.draft * dim * e)
        pl.serial_hops += 2
    if mtp_rank != 0:
        if embed_mode == "stream":
            pl.links[(mtp_rank, 0)] = pl.links.get((mtp_rank, 0), 0) + cfg.draft * 4
            pl.links[(0, mtp_rank)] = (pl.links.get((0, mtp_rank), 0)
                                       + cfg.draft * dim * e)
            pl.serial_hops += 1
        else:
            pl.notes.append("tok_embeddings replicated on the MTP rank "
                            f"({inv.globals_['tok_embeddings.weight'].nbytes} B)")
    pl.notes.append("boundary carries all %d residual streams together" % nres)
    return pl


# ---------------------------------------------------------------------------
# Family 2: whole-expert assignment
# ---------------------------------------------------------------------------


def _expert_owner(e: int, R: int) -> int:
    return e % R


def layout_ep(inv: Inventory, cfg: Cfg, cuts: list[int] | None,
              mtp_rank: int) -> Placement:
    """Whole-expert EP.  cuts=None replicates the trunk on every rank;
    otherwise the trunk is pipelined and every rank serves every MoE block."""
    p = inv.params
    R = cfg.ranks
    e = cfg.residual_elem_bytes
    dim, nres = p["dim"], p["residual"]["wide_residual"]["num_residuals"]
    topk = p["moe"]["num_experts_per_tok"]
    lat = p["moe"]["expert_latent_dim"]
    pipelined = cuts is not None
    stage = _stage_map(len(inv.blocks), cuts or [], R) if pipelined         else [0] * len(inv.blocks)
    tag = "ep_pipelined_trunk" if pipelined else "ep_replicated_trunk"
    pl = Placement(f"{tag}{R}", R, [], {}, {mtp_rank},
                   {i: set(range(R)) for i in range(nres)}, {}, {}, R - 1)

    moe_blocks = 0
    for b in inv.blocks + [inv.mtp_block]:
        owner_trunk = stage[b.index] if (pipelined and not b.is_mtp) else None
        for t in b.tensors:
            if is_expert(t.name):
                _whole(pl, t, _expert_owner(expert_id(t.name), R))
            elif owner_trunk is None:
                _repl(pl, t, range(R))
            else:
                _whole(pl, t, owner_trunk)
        if b.ffn == "moe":
            moe_blocks += 1
        if b.is_mtp:
            continue
        pl.block_owner[b.index] = {stage[b.index]} if pipelined else set(range(R))

    for name, t in inv.globals_.items():
        if name == "tok_embeddings.weight":
            _whole(pl, t, 0)
            if mtp_rank != 0:
                _whole(pl, t, mtp_rank)
        elif name in ("output.weight", "norm.weight",
                      "wide_residual_readout.read_logit"):
            _whole(pl, t, R - 1)
        else:
            _whole(pl, t, mtp_rank)
    for t in inv.vision.values():
        _repl(pl, t, range(R)) if not pipelined else _whole(pl, t, 0)

    for r in range(R):
        blocks = [b for b in inv.blocks
                  if (stage[b.index] == r if pipelined else True)]
        pl.scratch[r] = activation_scratch(inv, cfg, blocks)

    if pipelined:
        stream = nres * dim * e
        for s in range(R - 1):
            pl.links[(s, s + 1)] = stream
    per_block = 2 * (topk / R) * lat * e           # dispatch + combine
    for a in range(R):
        for b in range(R):
            if a != b:
                pl.links[(a, b)] = pl.links.get((a, b), 0) + int(per_block * moe_blocks)
    pl.serial_hops += 2 * moe_blocks
    pl.notes.append(f"{moe_blocks} MoE blocks need an all-to-all on every rank")
    return pl


# ---------------------------------------------------------------------------
# Family 3: tensor parallel (aligned ragged, and the invalid equal control)
# ---------------------------------------------------------------------------


def layout_tp(inv: Inventory, cfg: Cfg, align: int | None = None,
              drop_remainder: bool = False) -> Placement:
    """Ragged TP over every block.  align=None means "use the legal alignment";
    an explicit align reproduces the naive equal-split control."""
    p = inv.params
    R = cfg.ranks
    ranks = list(range(R))
    e = cfg.residual_elem_bytes
    dim = p["dim"]
    exp_align = align if align is not None else cfg.expert_row_align
    head_align_ok = align is None
    pl = Placement(f"tp{R}_{'ragged' if align is None else f'align{align}'}"
                   f"{'_drop' if drop_remainder else ''}",
                   R, [], {}, set(ranks),
                   {i: set(ranks) for i in
                    range(p["residual"]["wide_residual"]["num_residuals"])},
                   {}, {}, 0)
    n_allreduce = 0

    for b in inv.blocks + [inv.mtp_block]:
        if not b.is_mtp:
            pl.block_owner[b.index] = set(ranks)
        for t in b.tensors:
            if is_expert(t.name):
                axis = 0 if "w1." in t.name else 1
                if align is None and axis == 1:
                    # derive the packed/scale K split from one logical K split so
                    # w2 and w2_scale stay consistent
                    logical = t.shape[1] * (2 if t.name.endswith("w2.weight") else 32)
                    factor = t.shape[1] / logical
                    sizes = [int(round(s * factor))
                             for s in ragged_split(logical, R, exp_align)]
                    if sum(sizes) != t.shape[1]:
                        raise ValueError(f"{t.name}: ragged K split mismatch")
                else:
                    sizes = _naive_split(t.shape[axis], R, align,
                                         drop_remainder, exp_align)
                _ragged_axis(pl, t, axis, sizes, ranks)
                continue
            if is_shared(t.name):
                axis = 0 if t.name.endswith("w1.weight") else 1
                sizes = _naive_split(t.shape[axis], R, align, drop_remainder,
                                     exp_align)
                _ragged_axis(pl, t, axis, sizes, ranks)
                n_allreduce += 1
                continue
            hg = head_groups(inv, b, t)
            if hg is not None:
                axis, slots, per_head = hg
                heads = t.shape[axis] // (slots * per_head)
                counts = _naive_split(heads, R, None if head_align_ok else 1,
                                       drop_remainder, 1)
                _head_ragged(pl, t, axis, slots, per_head, counts, ranks)
                if axis == 1:
                    n_allreduce += 1
                continue
            if ".ffn.ffn.w1." in t.name:
                _ragged_axis(pl, t, 0, _naive_split(
                    t.shape[0], R, align, drop_remainder, exp_align), ranks)
                continue
            if ".ffn.ffn.w2." in t.name:
                _ragged_axis(pl, t, 1, _naive_split(
                    t.shape[1], R, align, drop_remainder, exp_align), ranks)
                n_allreduce += 1
                continue
            _repl(pl, t, ranks)                       # router / latent / indexer
        if b.ffn == "moe":
            n_allreduce += 1                          # routed partial sums
        if b.ffn == "dense":
            n_allreduce += 0                          # counted on w2 above

    for name, t in inv.globals_.items():
        if name in ("tok_embeddings.weight", "output.weight"):
            _ragged_axis(pl, t, 0, _naive_split(
                t.shape[0], R, align, drop_remainder, exp_align), ranks)
        elif name == "mtp_linear.weight":
            _ragged_axis(pl, t, 1, _naive_split(
                t.shape[1], R, align, drop_remainder, exp_align), ranks)
        else:
            _repl(pl, t, ranks)
    for t in inv.vision.values():
        _repl(pl, t, ranks)

    for r in ranks:
        pl.scratch[r] = activation_scratch(inv, cfg, inv.blocks)
    per_ar = 2 * (R - 1) * dim * e // R               # ring all-reduce per link
    for a in ranks:
        for bb in ranks:
            if a != bb:
                pl.links[(a, bb)] = per_ar * n_allreduce
    pl.serial_hops = n_allreduce
    pl.notes.append(f"{n_allreduce} sequential all-reduces per token; "
                    "KV and indexer rows replicated on every rank")
    return pl


# ---------------------------------------------------------------------------
# Family 4: pipeline with the 3 residual streams split one per rank
# ---------------------------------------------------------------------------


def layout_pipeline_stream_split(inv: Inventory, cfg: Cfg, cuts: list[int],
                                 mtp_rank: int) -> Placement:
    """Finite-order-aligned variant: rank r owns residual stream r."""
    p = inv.params
    pl = layout_pipeline(inv, cfg, cuts, mtp_rank)
    pl.name += "+streamsplit"
    R, e, dim = cfg.ranks, cfg.residual_elem_bytes, p["dim"]
    nres = p["residual"]["wide_residual"]["num_residuals"]
    if nres != R:
        pl.notes.append(f"stream split needs num_residuals == ranks "
                        f"({nres} != {R}); streams stay replicated")
        return pl
    pl.stream_owner = {i: {i} for i in range(nres)}
    reads = 2 * len(inv.blocks)                        # attention read + ffn read
    for a in range(R):
        for b in range(R):
            if a != b:
                pl.links[(a, b)] = pl.links.get((a, b), 0) + dim * e * reads
    pl.serial_hops += reads
    pl.notes.append("every wide-residual read becomes a 3-way gather")
    return pl
